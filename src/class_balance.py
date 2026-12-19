"""Class-imbalance handling, applied identically to every deep model.

Uses the "effective number of samples" re-weighting of Cui et al. (2019,
CVPR), which softens the correction compared to plain inverse-frequency
weighting when classes overlap in feature space - appropriate here since
PAI 3/4/5 crops sit on a continuum of severity rather than being cleanly
separable categories.
"""

import numpy as np
import pandas as pd
import torch

from src.datasets import LABEL_TO_IDX


def class_counts(train_frame: pd.DataFrame) -> np.ndarray:
    counts = train_frame["label"].value_counts()
    return np.array([counts.get(label, 0) for label in LABEL_TO_IDX], dtype=np.float64)


def effective_number_weights_from_counts(counts: np.ndarray, beta: float = 0.999) -> np.ndarray:
    if (counts == 0).any():
        raise ValueError(f"At least one class has zero training samples: {counts}")

    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    return weights / weights.sum() * len(weights)  # normalize to mean 1


def effective_number_weights(train_frame: pd.DataFrame, beta: float = 0.999) -> torch.Tensor:
    weights = effective_number_weights_from_counts(class_counts(train_frame), beta)
    return torch.tensor(weights, dtype=torch.float32)


def per_sample_weights(y: np.ndarray, beta: float = 0.999) -> np.ndarray:
    """Per-sample weights for libraries (e.g. LightGBM) that take ``sample_weight``
    instead of a per-class loss weight. ``y`` holds integer class indices."""
    num_classes = int(y.max()) + 1
    counts = np.array([(y == c).sum() for c in range(num_classes)], dtype=np.float64)
    class_weights = effective_number_weights_from_counts(counts, beta)
    return class_weights[y]
