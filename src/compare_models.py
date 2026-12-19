"""Aggregates every model's outputs/predictions/*_test_metrics.json into one
comparison table and figure, so Experiments and results can cite a single
source instead of five separate files.
"""

import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import PAI_LABELS, PREDICTIONS_DIR, FIGURES_DIR

MODEL_DISPLAY_NAMES = {
    "resnet50_blackbox": "ResNet-50 (black box)",
    "attention_cnn": "Attention CNN (ante-hoc, contested faithfulness)",
    "gbt_radiomics_glassbox": "GBT radiomics (grey box)",
    "protopnet": "ProtoPNet (interpretable-by-design)",
    "prototree": "ProtoTree (interpretable-by-design)",
    "xprotonet": "XProtoNet (interpretable-by-design)",
    "ebm_radiomics_glassbox": "EBM radiomics (true glass box)",
}


def load_all_metrics() -> pd.DataFrame:
    rows = []
    for json_path in sorted(PREDICTIONS_DIR.glob("*_test_metrics.json")):
        model_key = json_path.stem.replace("_test_metrics", "")
        if "extended" in model_key:
            # Ablation runs (richer radiomics feature set) - kept out of the
            # primary, identical-conditions comparison on purpose; see the
            # separate feature-richness ablation instead.
            continue
        with open(json_path) as f:
            metrics = json.load(f)
        row = {
            "model": MODEL_DISPLAY_NAMES.get(model_key, model_key),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "qwk": metrics["quadratic_weighted_kappa"],
        }
        for label in PAI_LABELS:
            row[f"f1_pai{label}"] = metrics["per_class"][label]["f1"]
            row[f"recall_pai{label}"] = metrics["per_class"][label]["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_comparison(df: pd.DataFrame) -> None:
    df = df.sort_values("qwk", ascending=False).reset_index(drop=True)
    metrics_to_plot = ["accuracy", "balanced_accuracy", "macro_f1", "qwk"]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = range(len(df))
    width = 0.2
    for i, metric in enumerate(metrics_to_plot):
        ax.bar([xi + i * width for xi in x], df[metric], width=width, label=metric, color=colors[i])
    ax.set_xticks([xi + 1.5 * width for xi in x])
    ax.set_xticklabels(df["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ax.set_title("Model comparison on the held-out test set")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load_all_metrics()
    out_csv = PREDICTIONS_DIR / "model_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved table to {out_csv}")
    plot_comparison(df)
    print(f"Saved figure to {FIGURES_DIR / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
