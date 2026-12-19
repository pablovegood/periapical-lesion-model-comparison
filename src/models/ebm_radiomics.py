"""Model (true glass box): Explainable Boosting Machine on radiomics features.

The GBT model (``src/models/gbt_radiomics.py``) gives exact feature
importances, but it is still an ensemble of a few hundred boosted trees -
nobody can trace the full decision for one prediction by hand, which is
exactly the property Rudin (2019, already cited in Background) uses to
separate genuinely "glass box" models from merely feature-attributable ones.

An Explainable Boosting Machine (Lou, Caruana & Gehrke, 2012; Nori et al.,
2019, InterpretML) is a Generalized Additive Model: the prediction is the
SUM of one independently-learned, independently-plottable function per
feature (plus a small number of pairwise interaction terms), with no
cross-feature entanglement otherwise. That makes it traceable by hand in a
way a boosted-tree ensemble is not, while - on tabular data like these 16
radiomics features - it typically comes close to GBT-level accuracy. It
reuses the exact same cached features as the GBT model, so this is the
"how much accuracy does true transparency actually cost here" counterpart
to it.
"""

import argparse
import json

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier

from src.class_balance import per_sample_weights
from src.config import PREDICTIONS_DIR, RANDOM_SEED
from src.metrics import compute_metrics, format_metrics_report, plot_confusion_matrix
from src.models.gbt_radiomics import get_or_build_extended_features, get_or_build_features
from src.radiomics_features import EXTENDED_FEATURE_NAMES, FEATURE_NAMES

MODEL_NAME = "ebm_radiomics_glassbox"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interactions",
        type=int,
        default=0,
        help="Pairwise interaction terms. 0 by default: interpret cannot graph multiclass "
        "interaction terms (they get silently dropped from the explanation), so 0 keeps "
        "every term in the model genuinely inspectable - a pure additive model.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Use the extended 23-feature set (adds a coarser-scale GLCM, LBP texture, and "
        "intensity-asymmetry features) instead of the original 16, to test whether the "
        "glass-box/black-box gap is an input-richness limit rather than an interpretability one. "
        "Saves under a separate model name so the original 16-feature result stays reproducible.",
    )
    args = parser.parse_args()

    model_name = MODEL_NAME + "_extended" if args.extended else MODEL_NAME
    feature_names = EXTENDED_FEATURE_NAMES if args.extended else FEATURE_NAMES
    load_features = get_or_build_extended_features if args.extended else get_or_build_features

    train_df = load_features("train")
    test_df = load_features("test")

    X_train, y_train = train_df[feature_names].values, train_df["label"].values.astype(int)
    X_test, y_test = test_df[feature_names].values, test_df["label"].values.astype(int)

    sample_weight = per_sample_weights(y_train)

    ebm = ExplainableBoostingClassifier(
        feature_names=feature_names,
        interactions=args.interactions,
        random_state=args.seed,
        n_jobs=-1,
    )
    try:
        ebm.fit(X_train, y_train, sample_weight=sample_weight)
    except TypeError:
        # Older interpret releases don't accept sample_weight; fall back to
        # unweighted fitting rather than failing outright.
        print("Installed `interpret` version has no sample_weight support in fit(); training unweighted.")
        ebm.fit(X_train, y_train)

    test_preds = ebm.predict(X_test)
    metrics = compute_metrics(y_test, test_preds)
    print(format_metrics_report(metrics, title=f"{model_name} - test set"))

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREDICTIONS_DIR / f"{model_name}_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    plot_confusion_matrix(metrics, PREDICTIONS_DIR / f"{model_name}_confusion_matrix.png", title=model_name)

    try:
        global_explanation = ebm.explain_global()
        term_names = global_explanation.data()["names"]
        term_scores = global_explanation.data()["scores"]
        importances = {name: float(np.mean(np.abs(score))) for name, score in zip(term_names, term_scores)}
        with open(PREDICTIONS_DIR / f"{model_name}_feature_importance.json", "w") as f:
            json.dump(dict(sorted(importances.items(), key=lambda kv: -kv[1])), f, indent=2)
    except Exception as exc:  # noqa: BLE001 - explanation export is a bonus, not critical to the result
        print(f"Could not export EBM global explanation ({exc}); test metrics are still saved.")


if __name__ == "__main__":
    main()
