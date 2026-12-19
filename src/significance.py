"""Bootstrap confidence intervals for each model's test-set metrics.

Several models sit within ~0.01-0.02 QWK of each other (see
outputs/predictions/model_comparison.csv) - too close to rank at face value
without knowing how much that could move on a different sample of the same
size. This resamples (true, pred) pairs reconstructed from each model's saved
confusion matrix (every cell count becomes that many identical rows) and
recomputes accuracy/macro-F1/QWK many times to get a 95% interval per model.

Caveat worth stating alongside any result from this: it is a per-model
marginal bootstrap, not a paired test. Raw per-image predictions were not
persisted during training, so this cannot match predictions example-by-example
across models the way McNemar's test would; two models' intervals overlapping
or not is informative but not a formal paired significance result.
"""

import json

import numpy as np
import pandas as pd

from src.compare_models import MODEL_DISPLAY_NAMES
from src.config import FIGURES_DIR, PREDICTIONS_DIR
from src.metrics import compute_metrics

N_BOOTSTRAP = 2000
SEED = 42


def reconstruct_predictions(confusion_matrix: list) -> tuple[np.ndarray, np.ndarray]:
    cm = np.array(confusion_matrix)
    y_true, y_pred = [], []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            y_true.extend([i] * count)
            y_pred.extend([j] * count)
    return np.array(y_true), np.array(y_pred)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, f1s, qwks = np.empty(n_bootstrap), np.empty(n_bootstrap), np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        m = compute_metrics(y_true[idx], y_pred[idx])
        accs[b] = m["accuracy"]
        f1s[b] = m["macro_f1"]
        qwks[b] = m["quadratic_weighted_kappa"]

    def ci(values: np.ndarray) -> tuple[float, float]:
        return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))

    return {"accuracy_ci": ci(accs), "macro_f1_ci": ci(f1s), "qwk_ci": ci(qwks)}


def build_table() -> pd.DataFrame:
    rows = []
    for json_path in sorted(PREDICTIONS_DIR.glob("*_test_metrics.json")):
        model_key = json_path.stem.replace("_test_metrics", "")
        if "extended" in model_key:
            continue  # ablation runs, kept out of the primary comparison
        with open(json_path) as f:
            metrics = json.load(f)

        y_true, y_pred = reconstruct_predictions(metrics["confusion_matrix"])
        ci = bootstrap_ci(y_true, y_pred)

        rows.append(
            {
                "model": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                "qwk": metrics["quadratic_weighted_kappa"],
                "qwk_lo": ci["qwk_ci"][0],
                "qwk_hi": ci["qwk_ci"][1],
                "macro_f1": metrics["macro_f1"],
                "macro_f1_lo": ci["macro_f1_ci"][0],
                "macro_f1_hi": ci["macro_f1_ci"][1],
                "accuracy": metrics["accuracy"],
                "accuracy_lo": ci["accuracy_ci"][0],
                "accuracy_hi": ci["accuracy_ci"][1],
            }
        )
    return pd.DataFrame(rows).sort_values("qwk", ascending=False).reset_index(drop=True)


def plot_qwk_intervals(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(df) + 1.5))
    y_pos = list(range(len(df)))
    lower_err = (df["qwk"] - df["qwk_lo"]).to_numpy()
    upper_err = (df["qwk_hi"] - df["qwk"]).to_numpy()
    ax.errorbar(df["qwk"], y_pos, xerr=[lower_err, upper_err], fmt="o", capsize=4, color="#2563eb")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["model"])
    ax.invert_yaxis()
    ax.set_xlabel("Quadratic Weighted Kappa (95% bootstrap CI)")
    ax.set_title(f"Model QWK with bootstrap 95% CI (n={N_BOOTSTRAP} resamples)")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "qwk_significance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = build_table()
    out_csv = PREDICTIONS_DIR / "significance.csv"
    df.to_csv(out_csv, index=False)

    with pd.option_context("display.float_format", "{:.4f}".format):
        print(df.to_string(index=False))
    print(f"\nSaved table to {out_csv}")

    plot_qwk_intervals(df)
    print(f"Saved figure to {FIGURES_DIR / 'qwk_significance.png'}")


if __name__ == "__main__":
    main()
