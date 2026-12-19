"""Feature-richness ablation: GBT and EBM with the original 16 radiomics
features vs. the extended 23-feature set (src.radiomics_features.EXTENDED_FEATURE_NAMES).

Kept separate from compare_models.py on purpose: these four runs are not part
of the primary, identical-conditions comparison - they isolate one factor
(how many hand-crafted features the tabular models see) while the model class
and everything else stays fixed. See src/models/ebm_radiomics.py --extended
and src/models/gbt_radiomics.py --extended for how each variant was produced.
"""

import json

import matplotlib.pyplot as plt
import pandas as pd

from src.config import PREDICTIONS_DIR, FIGURES_DIR

RUNS = [
    ("GBT (16 features)", "gbt_radiomics_glassbox"),
    ("GBT (23 features)", "gbt_radiomics_glassbox_extended"),
    ("EBM (16 features)", "ebm_radiomics_glassbox"),
    ("EBM (23 features)", "ebm_radiomics_glassbox_extended"),
]


def load_ablation_metrics() -> pd.DataFrame:
    rows = []
    for display_name, model_key in RUNS:
        with open(PREDICTIONS_DIR / f"{model_key}_test_metrics.json") as f:
            metrics = json.load(f)
        rows.append(
            {
                "model": display_name,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "qwk": metrics["quadratic_weighted_kappa"],
            }
        )
    return pd.DataFrame(rows)


def plot_ablation(df: pd.DataFrame) -> None:
    metrics_to_plot = ["accuracy", "balanced_accuracy", "macro_f1", "qwk"]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = range(len(df))
    width = 0.2
    for i, metric in enumerate(metrics_to_plot):
        ax.bar([xi + i * width for xi in x], df[metric], width=width, label=metric, color=colors[i])
    ax.set_xticks([xi + 1.5 * width for xi in x])
    ax.set_xticklabels(df["model"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    ax.set_title("Feature-richness ablation: 16 vs. 23 radiomics features")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "feature_ablation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load_ablation_metrics()
    out_csv = PREDICTIONS_DIR / "feature_ablation_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved table to {out_csv}")
    plot_ablation(df)
    print(f"Saved figure to {FIGURES_DIR / 'feature_ablation_comparison.png'}")


if __name__ == "__main__":
    main()
