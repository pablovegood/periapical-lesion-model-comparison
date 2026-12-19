"""Model 6/5 (bonus) - interpretable-by-design: XProtoNet (Kim et al., 2021).

Addresses a specific weakness of ProtoPNet for medical imaging that this
thesis's own data exploration independently surfaced: ProtoPNet's prototypes
match a fixed-size 1x1 patch of the latent feature map, but annotated lesion
size varies roughly 5x between PAI 3 and PAI 5 (Materials). A fixed-size
patch is a poor fit for a pattern whose spatial extent is itself diagnostic.

XProtoNet replaces the fixed patch with a learned "occurrence map" per
prototype: a spatial softmax over the feature map, predicted from the image
itself, that says where (and how broadly) that prototype's pattern occurs.
The prototype's representative feature vector is the occurrence-map-weighted
average of the feature map, so its effective receptive field adapts to each
image rather than being fixed by the backbone's stride. This also means the
occurrence map is directly visualisable as a heatmap, without needing a
separate upsampling/masking step the way a ProtoPNet patch index does.

Simplifications versus the original paper (disclosed, not hidden): this is a
single-label multi-class adaptation of a method designed for multi-label
chest X-ray diagnosis, and training is single-stage and fully differentiable
- there is no ProtoPNet-style periodic projection of prototypes onto a real
training patch, so prototypes are not guaranteed to correspond to an exact
real image region the way ProtoPNet's are after a push step. The occurrence
maps themselves remain genuine, inspectable explanations regardless.
"""

import argparse
import logging

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34
from tqdm import tqdm

from src.class_balance import effective_number_weights
from src.config import BATCH_SIZE, CHECKPOINTS_DIR, LOGS_DIR, PAI_LABELS, PREDICTIONS_DIR, RANDOM_SEED
from src.datasets import build_dataloaders, load_manifest
from src.training import CsvLogger, evaluate_and_report, get_device, set_seed
from src.transforms import eval_transform, train_transform

MODEL_NAME = "xprotonet"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class XProtoNet(nn.Module):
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
        # One occurrence map per prototype: where that prototype's pattern
        # is predicted to occur in THIS image, not a fixed location.
        self.occurrence_head = nn.Conv2d(prototype_depth, num_prototypes, kernel_size=1)

        self.prototype_vectors = nn.Parameter(torch.rand(num_prototypes, prototype_depth))

        identity = torch.zeros(num_prototypes, num_classes)
        for p in range(num_prototypes):
            identity[p, p // prototypes_per_class] = 1.0
        self.register_buffer("prototype_class_identity", identity)

        self.last_layer = nn.Linear(num_prototypes, num_classes, bias=False)
        with torch.no_grad():
            positive = identity.t()
            self.last_layer.weight.copy_(positive * 1.0 + (1 - positive) * (-0.5))

    def conv_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_on_layers(self.features(x))

    def forward_full(self, x: torch.Tensor):
        feat_map = self.conv_features(x)  # [B, D, H, W]
        b, d, h, w = feat_map.shape

        occ_logits = self.occurrence_head(feat_map)  # [B, P, H, W]
        occ_maps = torch.softmax(occ_logits.flatten(2), dim=-1).view(b, -1, h, w)  # sums to 1 over H*W

        # Occurrence-weighted pooled feature per prototype: [B, P, D].
        pooled = torch.einsum("bphw,bdhw->bpd", occ_maps, feat_map)

        distances = ((pooled - self.prototype_vectors.unsqueeze(0)) ** 2).sum(dim=-1)  # [B, P]
        similarity = torch.log((distances + 1) / (distances + 1e-4))
        logits = self.last_layer(similarity)
        return logits, distances, occ_maps, feat_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, *_ = self.forward_full(x)
        return logits

    @torch.no_grad()
    def occurrence_maps(self, x: torch.Tensor) -> torch.Tensor:
        """[B, P, H, W] occurrence maps, for visualising a prototype's evidence region."""
        _, _, occ_maps, _ = self.forward_full(x)
        return occ_maps


def cluster_and_separation_cost(distances: torch.Tensor, labels: torch.Tensor, identity: torch.Tensor):
    same_class_mask = identity[:, labels].t().bool()  # [B, P]
    same = distances.masked_fill(~same_class_mask, float("inf"))
    other = distances.masked_fill(same_class_mask, float("inf"))
    return same.min(dim=1).values.mean(), other.min(dim=1).values.mean()


def occurrence_compactness_cost(occ_maps: torch.Tensor) -> torch.Tensor:
    """Mean entropy of each prototype's occurrence map: low entropy = a
    concentrated, legible region; high entropy = spread over the whole
    image, which is not a useful explanation even if it fits the data."""
    b, p, h, w = occ_maps.shape
    flat = occ_maps.view(b, p, h * w).clamp_min(1e-8)
    entropy = -(flat * flat.log()).sum(dim=-1)  # [B, P]
    return entropy.mean()


def last_layer_l1(model: XProtoNet) -> torch.Tensor:
    non_class_mask = 1.0 - model.prototype_class_identity.t()
    return (model.last_layer.weight * non_class_mask).abs().sum()


def train_epoch(model, loader, optimizer, device, class_weights, coefs, desc: str = "train") -> dict:
    model.train()
    totals = {"ce": 0.0, "cluster": 0.0, "separation": 0.0, "occurrence": 0.0, "n": 0}
    progress = tqdm(loader, desc=desc, unit="batch", leave=False)
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits, distances, occ_maps, _ = model.forward_full(images)
        ce = F.cross_entropy(logits, labels, weight=class_weights)
        cluster_cost, separation_cost = cluster_and_separation_cost(distances, labels, model.prototype_class_identity)
        occurrence_cost = occurrence_compactness_cost(occ_maps)
        l1 = last_layer_l1(model)

        loss = (
            coefs["ce"] * ce
            + coefs["cluster"] * cluster_cost
            - coefs["separation"] * separation_cost
            + coefs["occurrence"] * occurrence_cost
            + coefs["l1"] * l1
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        totals["ce"] += ce.item()
        totals["cluster"] += cluster_cost.item()
        totals["separation"] += separation_cost.item()
        totals["occurrence"] += occurrence_cost.item()
        totals["n"] += 1
        progress.set_postfix(ce=f"{totals['ce']/totals['n']:.4f}", occ=f"{totals['occurrence']/totals['n']:.2f}")

    return {k: v / totals["n"] for k, v in totals.items() if k != "n"}


@torch.no_grad()
def eval_epoch(model, loader, device, class_weights, desc: str = "val") -> dict:
    from src.metrics import compute_metrics
    import numpy as np

    model.eval()
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc=desc, unit="batch", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return compute_metrics(np.array(all_labels), np.array(all_preds))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--prototypes-per-class", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    logging.info("Training %s on %s", MODEL_NAME, device)

    manifest = load_manifest()
    loaders = build_dataloaders(train_transform, eval_transform, batch_size=args.batch_size)

    model = XProtoNet(prototypes_per_class=args.prototypes_per_class).to(device)
    class_weights = effective_number_weights(manifest[manifest["split"] == "train"]).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.add_on_layers.parameters(), "lr": 1e-3},
            {"params": model.occurrence_head.parameters(), "lr": 1e-3},
            {"params": [model.prototype_vectors], "lr": 1e-3},
        ]
    )
    coefs = {"ce": 1.0, "cluster": 0.8, "separation": 0.08, "occurrence": 0.01, "l1": 1e-4}

    csv_logger = CsvLogger(
        LOGS_DIR / f"{MODEL_NAME}.csv",
        fieldnames=["epoch", "train_ce", "train_cluster", "train_separation", "train_occurrence", "val_macro_f1", "val_qwk"],
    )
    checkpoint_path = CHECKPOINTS_DIR / f"{MODEL_NAME}.pt"
    best_macro_f1, epochs_without_improvement, start_epoch = -1.0, 0, 0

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

    for epoch in range(start_epoch, args.max_epochs):
        train_stats = train_epoch(model, loaders["train"], optimizer, device, class_weights, coefs, desc=f"{MODEL_NAME} epoch {epoch} [train]")
        val_metrics = eval_epoch(model, loaders["val"], device, class_weights, desc=f"{MODEL_NAME} epoch {epoch} [val]")

        csv_logger.log(
            {
                "epoch": epoch,
                "train_ce": train_stats["ce"],
                "train_cluster": train_stats["cluster"],
                "train_separation": train_stats["separation"],
                "train_occurrence": train_stats["occurrence"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_qwk": val_metrics["quadratic_weighted_kappa"],
            }
        )
        logger.info(
            "[%s] epoch %d  ce=%.4f  cluster=%.4f  sep=%.4f  occ=%.3f  val_macro_f1=%.4f",
            MODEL_NAME, epoch, train_stats["ce"], train_stats["cluster"], train_stats["separation"],
            train_stats["occurrence"], val_metrics["macro_f1"],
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
