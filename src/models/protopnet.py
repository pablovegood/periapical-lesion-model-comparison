"""Model 4/5 - interpretable-by-design: ProtoPNet (Chen et al., 2019).

Matches the architecture already described in Background: a convolutional
backbone produces a latent feature map, a prototype layer scores how
strongly each of a fixed set of per-class prototypes is matched anywhere in
that map, and a linear layer combines those similarity scores into class
logits. The explanation is not an approximation added after the fact - it
*is* the computation that produces the prediction.

Training follows the three alternating stages from the original paper:
  1. Joint training of the backbone + prototype layer + last layer, with
     cross-entropy plus a cluster cost (pulls each patch toward a prototype
     of its own class) and a separation cost (pushes it away from other
     classes' prototypes).
  2. Push/projection: periodically replace each prototype vector with the
     nearest real training patch of its own class, so every prototype can be
     visualised as an actual image region.
  3. Last-layer convex optimisation (backbone and prototypes frozen, L1 on
     non-class connections) to encourage each class to rely on a sparse set
     of its own prototypes.

Class-imbalance note: the cross-entropy term is weighted identically to the
other models (see ``src.class_balance``), but the cluster/separation costs
are NOT reweighted by default, matching the original formulation - this
means PAI 5 prototypes get fewer effective updates per epoch than PAI 3
ones purely from class frequency. Pass ``--weight-cluster-sep`` to enable a
per-class reweighting of these two costs as well, for an ablation.
"""

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34
from tqdm import tqdm

from src.class_balance import effective_number_weights
from src.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    LOGS_DIR,
    PAI_LABELS,
    PREDICTIONS_DIR,
    RANDOM_SEED,
)
from src.datasets import build_dataloaders, load_manifest
from src.training import CsvLogger, evaluate_and_report, get_device, set_seed
from src.transforms import eval_transform, train_transform

MODEL_NAME = "protopnet"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class ProtoPNet(nn.Module):
    def __init__(
        self,
        num_classes: int = len(PAI_LABELS),
        prototypes_per_class: int = 10,
        prototype_depth: int = 128,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.prototypes_per_class = prototypes_per_class
        num_prototypes = num_classes * prototypes_per_class

        backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-2])  # [B, 512, H, W]
        self.add_on_layers = nn.Sequential(
            nn.Conv2d(512, prototype_depth, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(prototype_depth, prototype_depth, kernel_size=1),
            nn.Sigmoid(),
        )

        self.prototype_depth = prototype_depth
        self.prototype_vectors = nn.Parameter(torch.rand(num_prototypes, prototype_depth))

        # prototype_class_identity[p, c] = 1 iff prototype p belongs to class c.
        identity = torch.zeros(num_prototypes, num_classes)
        for p in range(num_prototypes):
            identity[p, p // prototypes_per_class] = 1.0
        self.register_buffer("prototype_class_identity", identity)

        self.last_layer = nn.Linear(num_prototypes, num_classes, bias=False)
        self._init_last_layer()

    def _init_last_layer(self) -> None:
        positive = self.prototype_class_identity.t()  # [num_classes, num_prototypes]
        with torch.no_grad():
            self.last_layer.weight.copy_(positive * 1.0 + (1 - positive) * (-0.5))

    def conv_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_on_layers(self.features(x))

    def prototype_distances(self, x: torch.Tensor):
        """Returns (conv_feats [B,D,H,W], sq_l2_distances [B,P,H,W])."""
        conv_feats = self.conv_features(x)
        b, d, h, w = conv_feats.shape
        feats_flat = conv_feats.permute(0, 2, 3, 1).reshape(b, h * w, d)
        distances = torch.cdist(feats_flat, self.prototype_vectors.unsqueeze(0).expand(b, -1, -1)) ** 2
        distances = distances.permute(0, 2, 1).reshape(b, -1, h, w)
        return conv_feats, distances

    def distance_to_similarity(self, distances: torch.Tensor) -> torch.Tensor:
        return torch.log((distances + 1) / (distances + 1e-4))

    def forward_full(self, x: torch.Tensor):
        conv_feats, distances = self.prototype_distances(x)
        b, p = distances.shape[:2]
        min_distances = distances.view(b, p, -1).min(dim=2).values  # [B, P]
        prototype_activations = self.distance_to_similarity(min_distances)
        logits = self.last_layer(prototype_activations)
        return logits, min_distances, conv_feats, distances

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, *_ = self.forward_full(x)
        return logits


def cluster_and_separation_cost(min_distances: torch.Tensor, labels: torch.Tensor, identity: torch.Tensor):
    same_class_mask = identity[:, labels].t().bool()  # [B, P]
    same = min_distances.masked_fill(~same_class_mask, float("inf"))
    other = min_distances.masked_fill(same_class_mask, float("inf"))
    cluster_cost = same.min(dim=1).values.mean()
    separation_cost = other.min(dim=1).values.mean()
    return cluster_cost, separation_cost


def last_layer_l1(model: ProtoPNet) -> torch.Tensor:
    non_class_mask = 1.0 - model.prototype_class_identity.t()
    return (model.last_layer.weight * non_class_mask).abs().sum()


@torch.no_grad()
def push_prototypes(model: ProtoPNet, loader, device, max_batches: int | None = None) -> None:
    """Projects every prototype onto the nearest real training patch of its own class."""
    model.eval()
    num_prototypes = model.prototype_vectors.shape[0]
    best_distance = torch.full((num_prototypes,), float("inf"))
    best_vector = model.prototype_vectors.detach().clone()

    total_batches = max_batches if max_batches is not None else len(loader)
    progress = tqdm(loader, desc="push prototypes", unit="batch", total=total_batches, leave=False)
    for batch_idx, (images, labels) in enumerate(progress):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        conv_feats, distances = model.prototype_distances(images)
        b, d, h, w = conv_feats.shape
        feats_flat = conv_feats.permute(0, 2, 3, 1).reshape(b, h * w, d).cpu()
        distances_flat = distances.view(b, -1, h * w).cpu()  # [B, P, HW]

        for i in range(b):
            label = labels[i].item()
            for p in range(num_prototypes):
                if model.prototype_class_identity[p, label].item() != 1.0:
                    continue
                local_min = distances_flat[i, p].min()
                if local_min < best_distance[p]:
                    best_distance[p] = local_min
                    best_vector[p] = feats_flat[i, distances_flat[i, p].argmin()]

    model.prototype_vectors.data.copy_(best_vector.to(model.prototype_vectors.device))
    logger.info("Pushed prototypes; mean distance to nearest same-class patch = %.4f", best_distance.mean().item())


def train_joint_epoch(model, loader, optimizer, device, class_weights, coefs, weight_cluster_sep: bool, desc: str = "joint train") -> dict:
    model.train()
    totals = {"ce": 0.0, "cluster": 0.0, "separation": 0.0, "l1": 0.0, "n": 0}
    progress = tqdm(loader, desc=desc, unit="batch", leave=False)
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits, min_distances, _, _ = model.forward_full(images)
        ce = F.cross_entropy(logits, labels, weight=class_weights)
        cluster_cost, separation_cost = cluster_and_separation_cost(
            min_distances, labels, model.prototype_class_identity
        )
        if weight_cluster_sep:
            sample_weights = class_weights[labels]
            cluster_cost = cluster_cost * sample_weights.mean()
            separation_cost = separation_cost * sample_weights.mean()
        l1 = last_layer_l1(model)

        loss = (
            coefs["ce"] * ce
            + coefs["cluster"] * cluster_cost
            - coefs["separation"] * separation_cost
            + coefs["l1"] * l1
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        totals["ce"] += ce.item()
        totals["cluster"] += cluster_cost.item()
        totals["separation"] += separation_cost.item()
        totals["l1"] += l1.item()
        totals["n"] += 1
        progress.set_postfix(ce=f"{totals['ce']/totals['n']:.4f}", cluster=f"{totals['cluster']/totals['n']:.4f}")

    return {k: v / totals["n"] for k, v in totals.items() if k != "n"}


@torch.no_grad()
def eval_epoch(model, loader, device, class_weights, desc: str = "val") -> dict:
    from src.metrics import compute_metrics
    import numpy as np

    model.eval()
    all_preds, all_labels, total_ce = [], [], 0.0
    for images, labels in tqdm(loader, desc=desc, unit="batch", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_ce += F.cross_entropy(logits, labels, weight=class_weights).item()
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    metrics["ce_loss"] = total_ce / len(loader)
    return metrics


def last_layer_only_optimization(model: ProtoPNet, loader, device, class_weights, steps: int, l1_coef: float) -> None:
    for param in model.parameters():
        param.requires_grad = False
    model.last_layer.weight.requires_grad = True
    optimizer = torch.optim.Adam([model.last_layer.weight], lr=1e-3)

    model.train()
    step = 0
    progress = tqdm(total=steps, desc="last-layer optimization", unit="step", leave=False)
    while step < steps:
        for images, labels in loader:
            if step >= steps:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = F.cross_entropy(logits, labels, weight=class_weights) + l1_coef * last_layer_l1(model)
            loss.backward()
            optimizer.step()
            step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{loss.item():.4f}")
    progress.close()

    for param in model.parameters():
        param.requires_grad = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--push-every", type=int, default=5, help="Epochs between prototype projection steps")
    parser.add_argument("--last-layer-steps", type=int, default=20, help="Steps of stage-3 optimization after each push")
    parser.add_argument("--prototypes-per-class", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--weight-cluster-sep", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None, help="Debug: cap batches/epoch")
    parser.add_argument("--max-push-batches", type=int, default=None, help="Debug: cap batches scanned during push")
    parser.add_argument("--patience", type=int, default=7, help="Epochs without val macro-F1 improvement before stopping")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    logging.info("Training %s on %s", MODEL_NAME, device)

    manifest = load_manifest()
    loaders = build_dataloaders(train_transform, eval_transform, batch_size=args.batch_size)
    # Prototype projection needs un-augmented, eval-style crops so the
    # projected prototype corresponds to a clean, inspectable image region.
    push_loader = build_dataloaders(eval_transform, eval_transform, batch_size=args.batch_size)["train"]

    model = ProtoPNet(prototypes_per_class=args.prototypes_per_class).to(device)
    class_weights = effective_number_weights(manifest[manifest["split"] == "train"]).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.add_on_layers.parameters(), "lr": 1e-3},
            {"params": [model.prototype_vectors], "lr": 1e-3},
        ]
    )
    coefs = {"ce": 1.0, "cluster": 0.8, "separation": 0.08, "l1": 1e-4}

    csv_logger = CsvLogger(
        LOGS_DIR / f"{MODEL_NAME}.csv",
        fieldnames=["epoch", "train_ce", "train_cluster", "train_separation", "val_macro_f1", "val_qwk", "pushed"],
    )
    checkpoint_path = CHECKPOINTS_DIR / f"{MODEL_NAME}.pt"
    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    start_epoch = 0

    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])
            if "optimizer_state" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch = checkpoint["epoch"] + 1
            best_macro_f1 = checkpoint["best_metric"]
            logger.info("Resumed %s from epoch %d (best val macro-F1 so far: %.4f)", MODEL_NAME, start_epoch, best_macro_f1)
        except Exception as exc:  # noqa: BLE001 - an incompatible/corrupt checkpoint should not block a fresh run
            logger.warning("Could not resume from %s (%s); starting fresh.", checkpoint_path, exc)

    train_loader = loaders["train"]
    if args.max_train_batches is not None:
        from itertools import islice

        class _Capped:
            def __init__(self, loader, n):
                self.loader, self.n = loader, n

            def __iter__(self):
                return islice(iter(self.loader), self.n)

            def __len__(self):
                return min(self.n, len(self.loader))

        train_loader = _Capped(train_loader, args.max_train_batches)

    for epoch in range(start_epoch, args.max_epochs):
        train_stats = train_joint_epoch(
            model, train_loader, optimizer, device, class_weights, coefs, args.weight_cluster_sep,
            desc=f"{MODEL_NAME} epoch {epoch} [joint train]",
        )
        pushed = False
        if (epoch + 1) % args.push_every == 0:
            push_prototypes(model, push_loader, device, max_batches=args.max_push_batches)
            last_layer_only_optimization(model, train_loader, device, class_weights, args.last_layer_steps, coefs["l1"])
            pushed = True

        val_metrics = eval_epoch(model, loaders["val"], device, class_weights, desc=f"{MODEL_NAME} epoch {epoch} [val]")
        csv_logger.log(
            {
                "epoch": epoch,
                "train_ce": train_stats["ce"],
                "train_cluster": train_stats["cluster"],
                "train_separation": train_stats["separation"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_qwk": val_metrics["quadratic_weighted_kappa"],
                "pushed": pushed,
            }
        )
        logger.info(
            "[%s] epoch %d  ce=%.4f  cluster=%.4f  sep=%.4f  val_macro_f1=%.4f  pushed=%s",
            MODEL_NAME, epoch, train_stats["ce"], train_stats["cluster"], train_stats["separation"],
            val_metrics["macro_f1"], pushed,
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_metric": best_macro_f1,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            logger.info("Early stopping %s at epoch %d (patience=%d)", MODEL_NAME, epoch, args.patience)
            break

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])

    evaluate_and_report(model, loaders["test"], device, MODEL_NAME, PREDICTIONS_DIR)


if __name__ == "__main__":
    main()
