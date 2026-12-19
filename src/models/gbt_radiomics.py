"""Model 3/5 - glass box: Gradient Boosted Trees on handcrafted features.

No deep learning at all: LightGBM trained on the radiomics-style features
from ``src.radiomics_features`` (intensity statistics, edge density, GLCM
texture, crop geometry). Every split in every tree is on a named, auditable
feature, and feature importances / SHAP values are exact rather than an
approximation - this is the thesis's non-deep, fully transparent pole of the
spectrum, answering whether deep learning is even necessary for this task.
"""

import argparse
import json

import lightgbm as lgb
import numpy as np

from src.class_balance import per_sample_weights
from src.config import LOGS_DIR, PAI_LABELS, PREDICTIONS_DIR, RANDOM_SEED
from src.metrics import compute_metrics, format_metrics_report, plot_confusion_matrix
from src.radiomics_features import EXTENDED_FEATURE_NAMES, FEATURE_NAMES, build_feature_table, extract_extended_features

MODEL_NAME = "gbt_radiomics_glassbox"
FEATURES_CACHE_DIR = LOGS_DIR.parent / "features"
EXTENDED_FEATURES_CACHE_DIR = LOGS_DIR.parent / "features_extended"


def get_or_build_features(split: str):
    cache_path = FEATURES_CACHE_DIR / f"{split}.csv"
    if cache_path.exists():
        import pandas as pd

        return pd.read_csv(cache_path)

    frame = build_feature_table(split)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache_path, index=False)
    return frame


def get_or_build_extended_features(split: str):
    cache_path = EXTENDED_FEATURES_CACHE_DIR / f"{split}.csv"
    if cache_path.exists():
        import pandas as pd

        return pd.read_csv(cache_path)

    frame = build_feature_table(split, feature_fn=extract_extended_features, feature_names=EXTENDED_FEATURE_NAMES)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache_path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-boost-round", type=int, default=500)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Use the extended 23-feature set instead of the original 16 (see "
        "src.radiomics_features.EXTENDED_FEATURE_NAMES). Saves under a separate model name so "
        "the original 16-feature result stays reproducible.",
    )
    args = parser.parse_args()

    model_name = MODEL_NAME + "_extended" if args.extended else MODEL_NAME
    feature_names = EXTENDED_FEATURE_NAMES if args.extended else FEATURE_NAMES
    load_features = get_or_build_extended_features if args.extended else get_or_build_features

    train_df = load_features("train")
    val_df = load_features("val")
    test_df = load_features("test")

    X_train, y_train = train_df[feature_names].values, train_df["label"].values.astype(int)
    X_val, y_val = val_df[feature_names].values, val_df["label"].values.astype(int)
    X_test, y_test = test_df[feature_names].values, test_df["label"].values.astype(int)

    train_weights = per_sample_weights(y_train)

    train_set = lgb.Dataset(X_train, label=y_train, weight=train_weights, feature_name=feature_names)
    val_set = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=train_set)

    params = {
        "objective": "multiclass",
        "num_class": len(PAI_LABELS),
        "metric": "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "seed": args.seed,
        "verbosity": -1,
    }

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=args.num_boost_round,
        valid_sets=[val_set],
        callbacks=[
            lgb.early_stopping(stopping_rounds=args.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=50),
        ],
    )

    test_probs = booster.predict(X_test, num_iteration=booster.best_iteration)
    test_preds = np.argmax(test_probs, axis=1)

    metrics = compute_metrics(y_test, test_preds)
    print(format_metrics_report(metrics, title=f"{model_name} - test set"))

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PREDICTIONS_DIR / f"{model_name}_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    plot_confusion_matrix(metrics, PREDICTIONS_DIR / f"{model_name}_confusion_matrix.png", title=model_name)

    importances = dict(zip(feature_names, booster.feature_importance(importance_type="gain").tolist()))
    with open(PREDICTIONS_DIR / f"{model_name}_feature_importance.json", "w") as f:
        json.dump(dict(sorted(importances.items(), key=lambda kv: -kv[1])), f, indent=2)

    booster.save_model(str(PREDICTIONS_DIR / f"{model_name}.txt"))


if __name__ == "__main__":
    main()
