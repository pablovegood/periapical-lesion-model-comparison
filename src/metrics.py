"""Evaluation protocol shared by every model.

Plain accuracy is misleading on this dataset (always predicting PAI 3 would
already score ~63%), so every model is scored the same way: per-class
precision/recall/F1, macro-F1, balanced accuracy, and quadratic weighted
kappa (QWK), which accounts for PAI being an ordinal scale by penalizing a
3-vs-5 confusion more than a 3-vs-4 one.
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import PAI_LABELS


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(PAI_LABELS))), zero_division=0
    )

    per_class = {
        PAI_LABELS[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(len(PAI_LABELS))
    }

    return {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(PAI_LABELS)))
        ).tolist(),
    }


def format_metrics_report(metrics: dict, title: str = "") -> str:
    lines = [f"=== {title} ===" if title else "=== Metrics ==="]
    lines.append(f"Accuracy:                 {metrics['accuracy']:.4f}")
    lines.append(f"Balanced accuracy:        {metrics['balanced_accuracy']:.4f}")
    lines.append(f"Macro F1:                 {metrics['macro_f1']:.4f}")
    lines.append(f"Quadratic weighted kappa: {metrics['quadratic_weighted_kappa']:.4f}")
    lines.append("")
    lines.append(f"{'PAI':>4}  {'precision':>9}  {'recall':>7}  {'f1':>6}  {'support':>7}")
    for label, stats in metrics["per_class"].items():
        lines.append(
            f"{label:>4}  {stats['precision']:>9.4f}  {stats['recall']:>7.4f}  "
            f"{stats['f1']:>6.4f}  {stats['support']:>7d}"
        )
    lines.append("")
    lines.append("Confusion matrix (rows=true, cols=pred), order " + str(PAI_LABELS) + ":")
    for row in metrics["confusion_matrix"]:
        lines.append("  " + " ".join(f"{v:5d}" for v in row))
    return "\n".join(lines)


def plot_confusion_matrix(metrics: dict, out_path: Path, title: str = "") -> None:
    import matplotlib.pyplot as plt

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(PAI_LABELS)))
    ax.set_yticks(range(len(PAI_LABELS)))
    ax.set_xticklabels(PAI_LABELS)
    ax.set_yticklabels(PAI_LABELS)
    ax.set_xlabel("Predicted PAI")
    ax.set_ylabel("True PAI")
    ax.set_title(title or "Confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
