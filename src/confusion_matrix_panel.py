"""Consolidated confusion-matrix panel for the seven primary models, instead of
seven separate full-page figures in Experiments and results.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from src.config import FIGURES_DIR, PAI_LABELS, PREDICTIONS_DIR

MODEL_ORDER = [
    ("ProtoTree", "prototree"),
    ("Attention CNN", "attention_cnn"),
    ("ResNet-50", "resnet50_blackbox"),
    ("XProtoNet", "xprotonet"),
    ("GBT radiomics", "gbt_radiomics_glassbox"),
    ("ProtoPNet", "protopnet"),
    ("EBM radiomics", "ebm_radiomics_glassbox"),
]


def main() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.flatten()

    for ax, (display_name, model_key) in zip(axes, MODEL_ORDER):
        with open(PREDICTIONS_DIR / f"{model_key}_test_metrics.json") as f:
            metrics = json.load(f)
        cm = np.array(metrics["confusion_matrix"])
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(PAI_LABELS)))
        ax.set_yticks(range(len(PAI_LABELS)))
        ax.set_xticklabels(PAI_LABELS, fontsize=9)
        ax.set_yticklabels(PAI_LABELS, fontsize=9)
        ax.set_title(f"{display_name}\nQWK={metrics['quadratic_weighted_kappa']:.3f}", fontsize=10)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9, color=color)

    axes[-1].axis("off")

    fig.supxlabel("Predicted PAI", fontsize=11)
    fig.supylabel("True PAI", fontsize=11)
    fig.suptitle("Confusion matrices on the held-out test set", fontsize=13)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "confusion_matrix_panel.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
