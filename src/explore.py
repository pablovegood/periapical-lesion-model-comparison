"""Exploratory analysis of the periapical lesion dataset.

Produces the figures and summary statistics referenced in the Materials
section: class balance, how small the annotated lesions are relative to the
full radiograph, how often a single radiograph mixes several PAI scores, and
a visual sample of the crops each model will actually be trained on. Also
sanity-checks the train/val/test split built by ``src.build_dataset`` for
source-radiograph leakage.
"""

import random

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.annotations import parse_all_annotations
from src.config import CROPS_DIR, FIGURES_DIR, MANIFEST_PATH, PAI_LABELS


def _raw_box_frame() -> pd.DataFrame:
    boxes = parse_all_annotations()
    rows = []
    for box in boxes:
        xmin, xmax = sorted((box.xmin, box.xmax))
        ymin, ymax = sorted((box.ymin, box.ymax))
        rows.append(
            {
                "source_filename": box.source_filename,
                "label": box.label,
                "width": xmax - xmin,
                "height": ymax - ymin,
                "img_width": box.img_width,
                "img_height": box.img_height,
            }
        )
    df = pd.DataFrame(rows)
    df["rel_area_pct"] = (
        100 * (df["width"] * df["height"]) / (df["img_width"] * df["img_height"])
    )
    return df


def _plot_label_distribution(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts().reindex(PAI_LABELS)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(counts.index, counts.values, color=["#4c72b0", "#dd8452", "#c44e52"])
    ax.set_ylim(top=counts.max() * 1.18)
    for label, count in zip(counts.index, counts.values):
        ax.text(label, count, f"{count}\n({count / counts.sum():.0%})", ha="center", va="bottom")
    ax.set_xlabel("PAI score")
    ax.set_ylabel("Annotated lesions (bounding boxes)")
    ax.set_title("Class balance across all annotated lesions")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "label_distribution.png", dpi=150)
    plt.close(fig)


def _plot_split_label_distribution(manifest: pd.DataFrame) -> None:
    pivot = manifest.groupby(["split", "label"]).size().unstack(fill_value=0)
    pivot = pivot.reindex(columns=PAI_LABELS, index=["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(6, 4))
    pivot.plot(kind="bar", ax=ax, color=["#4c72b0", "#dd8452", "#c44e52"])
    ax.set_xlabel("Split")
    ax.set_ylabel("Crops")
    ax.set_title("Crops per split and PAI label")
    ax.legend(title="PAI score")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "split_label_distribution.png", dpi=150)
    plt.close(fig)


def _plot_relative_lesion_size(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    data = [df.loc[df["label"] == label, "rel_area_pct"] for label in PAI_LABELS]
    ax.boxplot(data, tick_labels=PAI_LABELS, showfliers=False)
    ax.set_xlabel("PAI score")
    ax.set_ylabel("Lesion area as % of full radiograph")
    ax.set_title("Annotated lesion size relative to the full image")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lesion_relative_size.png", dpi=150)
    plt.close(fig)


def _plot_sample_crops(seed: int = 0, n_per_label: int = 5) -> None:
    rng = random.Random(seed)
    fig, axes = plt.subplots(len(PAI_LABELS), n_per_label, figsize=(2.2 * n_per_label, 2.2 * len(PAI_LABELS)))
    for row, label in enumerate(PAI_LABELS):
        label_dir = CROPS_DIR / "train" / label
        paths = sorted(label_dir.glob("*.jpg"))
        sample = rng.sample(paths, min(n_per_label, len(paths)))
        for col in range(n_per_label):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(sample):
                with Image.open(sample[col]) as img:
                    ax.imshow(img)
            if col == 0:
                ax.set_ylabel(f"PAI {label}")
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle("Sample lesion crops per PAI score (train split)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sample_crops.png", dpi=150)
    plt.close(fig)


def _check_split_leakage(manifest: pd.DataFrame) -> None:
    groups_per_split = manifest.groupby("split")["source_filename"].apply(set)
    splits = list(groups_per_split.index)
    for i, split_a in enumerate(splits):
        for split_b in splits[i + 1 :]:
            overlap = groups_per_split[split_a] & groups_per_split[split_b]
            assert not overlap, f"Leakage: {len(overlap)} source radiographs in both {split_a} and {split_b}"
    print("Leakage check passed: no source radiograph appears in more than one split.")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = _raw_box_frame()
    manifest = pd.read_csv(MANIFEST_PATH, dtype={"label": str})

    n_sources = df["source_filename"].nunique()
    labels_per_source = df.groupby("source_filename")["label"].nunique()
    multi_label_pct = 100 * (labels_per_source > 1).mean()

    print(f"Unique source radiographs: {n_sources}")
    print(f"Total annotated lesions (boxes): {len(df)}")
    print(f"Radiographs with more than one distinct PAI score among their lesions: {multi_label_pct:.1f}%")
    print()
    print("Label distribution (all boxes):")
    print(df["label"].value_counts().reindex(PAI_LABELS))
    print()
    print("Median lesion size as % of full radiograph, by label:")
    print(df.groupby("label")["rel_area_pct"].median().reindex(PAI_LABELS))
    print()

    _check_split_leakage(manifest)

    _plot_label_distribution(df)
    _plot_split_label_distribution(manifest)
    _plot_relative_lesion_size(df)
    _plot_sample_crops()
    print(f"\nFigures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
