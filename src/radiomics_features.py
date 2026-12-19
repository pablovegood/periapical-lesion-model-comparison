"""Handcrafted, fully transparent features for the glass-box GBT model.

Every feature here has a direct, statable meaning (an intensity statistic, a
texture descriptor, an edge or darkness ratio) - the point of this model is
that its decisions can be audited feature-by-feature, unlike a CNN's learned
filters. Features are computed purely from the crop itself (no access to the
original radiograph's bounding-box metadata), so this module only depends on
``src.build_dataset`` having produced the crop images.
"""

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from tqdm import tqdm

from src.config import OUTPUT_DIR
from src.datasets import LABEL_TO_IDX, load_manifest

FEATURE_NAMES = [
    "aspect_ratio",
    "width_px",
    "height_px",
    "mean_intensity",
    "std_intensity",
    "median_intensity",
    "skewness",
    "kurtosis",
    "p10_intensity",
    "p90_intensity",
    "dark_fraction",  # proxy for radiolucent (darker) area within the crop
    "edge_density",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]

# Extended set: adds a second GLCM scale, a second texture family (LBP), and
# simple spatial-asymmetry features - a test of whether the glass-box models'
# accuracy gap vs. the deep models comes from limited input richness rather
# than from being additive/transparent per se. Kept separate from
# FEATURE_NAMES/extract_features so the original 16-feature GBT/EBM results
# (already reported) stay reproducible and unaffected.
EXTENDED_FEATURE_NAMES = FEATURE_NAMES + [
    "glcm_dissimilarity",
    "glcm_contrast_d3",
    "glcm_homogeneity_d3",
    "lbp_entropy",
    "lbp_uniformity",
    "intensity_asymmetry_v",
    "intensity_asymmetry_h",
]


def extract_features(image: Image.Image) -> dict[str, float]:
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    height, width = gray.shape

    mean = gray.mean()
    std = gray.std() + 1e-8
    centered = gray - mean
    skewness = float(np.mean(centered**3) / std**3)
    kurtosis = float(np.mean(centered**4) / std**4 - 3.0)

    # Sobel gradient magnitude for a simple, dependency-free edge density.
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    gradient_magnitude = np.hypot(gx, gy)
    edge_density = float((gradient_magnitude > gradient_magnitude.mean() + gradient_magnitude.std()).mean())

    gray_u8 = gray.astype(np.uint8)
    glcm = graycomatrix(
        gray_u8, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], symmetric=True, normed=True
    )

    return {
        "aspect_ratio": float(width / height),
        "width_px": float(width),
        "height_px": float(height),
        "mean_intensity": float(mean),
        "std_intensity": float(std),
        "median_intensity": float(np.median(gray)),
        "skewness": skewness,
        "kurtosis": kurtosis,
        "p10_intensity": float(np.percentile(gray, 10)),
        "p90_intensity": float(np.percentile(gray, 90)),
        "dark_fraction": float((gray < np.percentile(gray, 25)).mean()),
        "edge_density": edge_density,
        "glcm_contrast": float(graycoprops(glcm, "contrast").mean()),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
        "glcm_energy": float(graycoprops(glcm, "energy").mean()),
        "glcm_correlation": float(graycoprops(glcm, "correlation").mean()),
    }


def extract_extended_features(image: Image.Image) -> dict[str, float]:
    features = extract_features(image)

    gray = np.asarray(image.convert("L"), dtype=np.float64)
    height, width = gray.shape
    gray_u8 = gray.astype(np.uint8)

    glcm_d1 = graycomatrix(gray_u8, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], symmetric=True, normed=True)
    glcm_d3 = graycomatrix(gray_u8, distances=[3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], symmetric=True, normed=True)
    features["glcm_dissimilarity"] = float(graycoprops(glcm_d1, "dissimilarity").mean())
    features["glcm_contrast_d3"] = float(graycoprops(glcm_d3, "contrast").mean())
    features["glcm_homogeneity_d3"] = float(graycoprops(glcm_d3, "homogeneity").mean())

    lbp = local_binary_pattern(gray_u8, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10))
    lbp_probs = lbp_hist / lbp_hist.sum()
    nonzero = lbp_probs[lbp_probs > 0]
    features["lbp_entropy"] = float(-np.sum(nonzero * np.log2(nonzero)))
    features["lbp_uniformity"] = float(lbp_probs.max())

    mid_h, mid_w = height // 2, width // 2
    top, bottom = gray[:mid_h, :], gray[mid_h:, :]
    left, right = gray[:, :mid_w], gray[:, mid_w:]
    features["intensity_asymmetry_v"] = float(abs(top.mean() - bottom.mean()))
    features["intensity_asymmetry_h"] = float(abs(left.mean() - right.mean()))

    return features


def build_feature_table(split: str, feature_fn=extract_features, feature_names: list[str] | None = None) -> pd.DataFrame:
    feature_names = feature_names if feature_names is not None else FEATURE_NAMES
    manifest = load_manifest()
    frame = manifest.loc[manifest["split"] == split].reset_index(drop=True)

    rows = []
    for _, row in tqdm(frame.iterrows(), total=len(frame), desc=f"Extracting radiomics features ({split})"):
        path = OUTPUT_DIR / row["crop_path"]
        try:
            with Image.open(path) as img:
                features = feature_fn(img)
        except Exception as exc:  # noqa: BLE001 - one bad crop must not abort feature extraction
            print(f"Skipping unreadable crop {path}: {exc}")
            continue
        features["label"] = LABEL_TO_IDX[row["label"]]
        rows.append(features)

    return pd.DataFrame(rows, columns=feature_names + ["label"])
