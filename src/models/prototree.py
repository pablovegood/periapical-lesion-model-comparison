"""Model 5/5 - interpretable-by-design: ProtoTree (Nauta et al., 2021).

Shares ProtoPNet's prototype mechanism (a backbone feature map scored against
learned prototype vectors by squared L2 distance) but replaces its linear
last layer with a soft binary decision tree: each internal node owns one
prototype, and the probability of "prototype present" routes the sample
left/right, down to a leaf holding a class distribution. Unlike ProtoPNet's
fixed, class-balanced bank of prototypes-per-class, a tree lets different
branches specialise in different numbers of prototypes per class and gives a
single, auditable root-to-leaf decision path per prediction - a natural fit
for an ordinal scale like PAI, where severity could plausibly correspond to
depth in the tree, though that correspondence is not enforced here and would
need to be verified rather than assumed.

Each leaf's class distribution is a directly learned parameter (softmax over
per-leaf logits), trained jointly with the backbone and prototypes by
maximizing the log-likelihood of the true class under the path-weighted
mixture of leaf distributions - a standard, directly-optimised soft decision
tree, rather than the paper's derived closed-form leaf updates.
"""

import argparse
import logging

import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34
from tqdm import tqdm

from src.class_balance import effective_number_weights
from src.config import BATCH_SIZE, CHECKPOINTS_DIR, LOGS_DIR, PAI_LABELS, PREDICTIONS_DIR, RANDOM_SEED
from src.datasets import build_dataloaders, load_manifest
from src.training import CsvLogger, evaluate_and_report, get_device, set_seed
from src.transforms import eval_transform, train_transform

MODEL_NAME = "prototree"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


class ProtoTree(nn.Module):
    def __init__(self, num_classes: int = len(PAI_LABELS), depth: int = 4, prototype_depth: int = 128):
        super().__init__()
        self.depth = depth
        self.num_internal = 2**depth - 1
        self.num_leaves = 2**depth
        self.num_classes = num_classes

        backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.add_on_layers = nn.Sequential(
            nn.Conv2d(512, prototype_depth, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(prototype_depth, prototype_depth, kernel_size=1),
            nn.Sigmoid(),
        )
        self.prototype_vectors = nn.Parameter(torch.rand(self.num_internal, prototype_depth))
        self.leaf_logits = nn.Parameter(torch.zeros(self.num_leaves, num_classes))

        # The raw similarity (below) ranges up to ~9.2, which saturates a
        # sigmoid from the very first step and leaves almost no usable
        # gradient - every sample would then collapse onto the same route
        # regardless of its content. A small learnable scale (initialised
        # well inside the sigmoid's sensitive range) plus bias recalibrates
        # it, the same role ProtoPNet's trainable last layer plays for its
        # own (unbounded) similarity scores.
        self.routing_scale = nn.Parameter(torch.full((self.num_internal,), 0.1))
        self.routing_bias = nn.Parameter(torch.zeros(self.num_internal))

        # Root-to-leaf paths, fixed by the (balanced) tree structure: for
        # leaf l, path[l] is a list of (internal_node_idx, goes_right) pairs.
        self.paths: list[list[tuple[int, bool]]] = []
        for leaf in range(self.num_leaves):
            bits = format(leaf, f"0{depth}b")
            path, position = [], 1  # 1-indexed heap position, root = 1
            for bit in bits:
                goes_right = bit == "1"
                path.append((position - 1, goes_right))  # 0-indexed into prototype_vectors
                position = 2 * position + (1 if goes_right else 0)
            self.paths.append(path)

    def conv_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_on_layers(self.features(x))

    def node_presence_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Returns g[:, node] = P(prototype `node` is present in x), shape [B, num_internal]."""
        conv_feats = self.conv_features(x)
        b, d, h, w = conv_feats.shape
        feats_flat = conv_feats.permute(0, 2, 3, 1).reshape(b, h * w, d)
        distances = torch.cdist(feats_flat, self.prototype_vectors.unsqueeze(0).expand(b, -1, -1)) ** 2
        min_distances = distances.min(dim=1).values  # [B, num_internal]
        similarity = torch.log((min_distances + 1) / (min_distances + 1e-4))
        return torch.sigmoid(similarity * self.routing_scale + self.routing_bias)

    def leaf_path_probabilities(self, presence: torch.Tensor) -> torch.Tensor:
        """[B, num_leaves]: probability of reaching each leaf, given node presence probs."""
        batch_size = presence.shape[0]
        leaf_probs = presence.new_ones(batch_size, self.num_leaves)
        for leaf, path in enumerate(self.paths):
            prob = presence.new_ones(batch_size)
            for node_idx, goes_right in path:
                prob = prob * (presence[:, node_idx] if goes_right else (1 - presence[:, node_idx]))
            leaf_probs[:, leaf] = prob
        return leaf_probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns class probabilities (a valid distribution per row), NOT raw logits."""
        presence = self.node_presence_probabilities(x)
        leaf_probs = self.leaf_path_probabilities(presence)  # [B, L]
        leaf_dist = torch.softmax(self.leaf_logits, dim=-1)  # [L, C]
        return leaf_probs @ leaf_dist  # [B, C]

    @torch.no_grad()
    def explain(self, x: torch.Tensor) -> list[dict]:
        """Greedy (max-probability) root-to-leaf path for each sample, for reporting."""
        presence = self.node_presence_probabilities(x)
        explanations = []
        for i in range(x.shape[0]):
            position = 1
            steps = []
            for _ in range(self.depth):
                node_idx = position - 1
                p_present = presence[i, node_idx].item()
                goes_right = p_present >= 0.5
                steps.append({"node": node_idx, "p_prototype_present": p_present, "decision": "present" if goes_right else "absent"})
                position = 2 * position + (1 if goes_right else 0)
            leaf = position - (2**self.depth)
            leaf_dist = torch.softmax(self.leaf_logits[leaf], dim=-1).tolist()
            explanations.append({"path": steps, "leaf": leaf, "leaf_class_distribution": dict(zip(PAI_LABELS, leaf_dist))})
        return explanations


def weighted_nll_loss(class_probs: torch.Tensor, labels: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log(class_probs.gather(1, labels.unsqueeze(1)).squeeze(1) + 1e-8)
    weights = class_weights[labels]
    return -(log_probs * weights).sum() / weights.sum()


def train_epoch(model, loader, optimizer, device, class_weights, desc: str = "train") -> float:
    model.train()
    total_loss, n = 0.0, 0
    progress = tqdm(loader, desc=desc, unit="batch", leave=False)
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        class_probs = model(images)
        loss = weighted_nll_loss(class_probs, labels, class_weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
        progress.set_postfix(loss=f"{total_loss / n:.4f}")
    return total_loss / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, device, class_weights, desc: str = "val") -> dict:
    from src.metrics import compute_metrics
    import numpy as np

    model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0
    for images, labels in tqdm(loader, desc=desc, unit="batch", leave=False):
        images, labels = images.to(device), labels.to(device)
        class_probs = model(images)
        total_loss += weighted_nll_loss(class_probs, labels, class_weights).item()
        all_preds.extend(class_probs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    metrics["loss"] = total_loss / len(loader)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    logging.info("Training %s (depth=%d) on %s", MODEL_NAME, args.depth, device)

    manifest = load_manifest()
    loaders = build_dataloaders(train_transform, eval_transform, batch_size=args.batch_size)

    model = ProtoTree(depth=args.depth).to(device)
    class_weights = effective_number_weights(manifest[manifest["split"] == "train"]).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.add_on_layers.parameters(), "lr": 1e-3},
            {"params": [model.prototype_vectors, model.leaf_logits], "lr": 1e-3},
            {"params": [model.routing_scale, model.routing_bias], "lr": 1e-3},
        ]
    )

    csv_logger = CsvLogger(LOGS_DIR / f"{MODEL_NAME}.csv", fieldnames=["epoch", "train_loss", "val_macro_f1", "val_qwk"])
    checkpoint_path = CHECKPOINTS_DIR / f"{MODEL_NAME}.pt"
    best_macro_f1, epochs_without_improvement = -1.0, 0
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

    for epoch in range(start_epoch, args.max_epochs):
        train_loss = train_epoch(model, loaders["train"], optimizer, device, class_weights, desc=f"{MODEL_NAME} epoch {epoch} [train]")
        val_metrics = eval_epoch(model, loaders["val"], device, class_weights, desc=f"{MODEL_NAME} epoch {epoch} [val]")
        csv_logger.log(
            {"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_metrics["macro_f1"], "val_qwk": val_metrics["quadratic_weighted_kappa"]}
        )
        logger.info("[%s] epoch %d  train_loss=%.4f  val_macro_f1=%.4f", MODEL_NAME, epoch, train_loss, val_metrics["macro_f1"])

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
            logger.info("Early stopping %s at epoch %d", MODEL_NAME, epoch)
            break

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])

    evaluate_and_report(model, loaders["test"], device, MODEL_NAME, PREDICTIONS_DIR)


if __name__ == "__main__":
    main()
