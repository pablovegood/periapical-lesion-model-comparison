"""Builds the lesion-crop classification dataset used by every model.

Turns the detection-style annotations (one or more PAI-labelled bounding
boxes per radiograph) into a flat set of single-lesion image crops with a
train/val/test split, so that ProtoPNet and the black-box baseline can be
trained and compared as ordinary image classifiers on the same data.

Splitting is grouped by source radiograph (the VOC ``<filename>`` tag), not
by local file, because each radiograph was duplicated 3-4 times via scaling/
mirroring/flipping augmentation; splitting by local file would leak
near-identical copies of a training image into validation/test. Validation
and test are further restricted to the original (non-augmented) copy of each
radiograph, so evaluation metrics are computed on real, non-redundant images.
"""

import argparse
import shutil

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from PIL import Image

from src.annotations import LesionBox, parse_all_annotations
from src.config import (
    CROPS_DIR,
    MANIFEST_PATH,
    ORIGINAL_IMAGES_DIR,
    RANDOM_SEED,
    TEST_FRACTION,
    VAL_FRACTION,
    BBOX_CONTEXT_MARGIN,
)


def _assign_groups_to_splits(boxes: list[LesionBox]) -> dict[str, str]:
    source_filenames = [box.source_filename for box in boxes]

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=VAL_FRACTION + TEST_FRACTION, random_state=RANDOM_SEED
    )
    train_idx, rest_idx = next(splitter.split(boxes, groups=source_filenames))
    train_groups = {source_filenames[i] for i in train_idx}

    rest_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_FRACTION / (VAL_FRACTION + TEST_FRACTION),
        random_state=RANDOM_SEED,
    )
    rest_source_filenames = [source_filenames[i] for i in rest_idx]
    val_pos, test_pos = next(
        rest_splitter.split(rest_idx, groups=rest_source_filenames)
    )
    val_groups = {rest_source_filenames[i] for i in val_pos}
    test_groups = {rest_source_filenames[i] for i in test_pos}

    group_to_split = {g: "train" for g in train_groups}
    group_to_split.update({g: "val" for g in val_groups})
    group_to_split.update({g: "test" for g in test_groups})
    return group_to_split


def _expand_and_clamp_bbox(
    box: LesionBox, actual_width: int, actual_height: int
) -> tuple[int, int, int, int] | None:
    # A few source annotations have swapped min/max coordinates, and a few
    # others were recorded against a <size> that doesn't match the actual
    # on-disk image; normalize against the real image size so the margin
    # and clamping can never produce an inverted or empty box.
    box_xmin, box_xmax = sorted((box.xmin, box.xmax))
    box_ymin, box_ymax = sorted((box.ymin, box.ymax))

    margin_x = max(1, int((box_xmax - box_xmin) * BBOX_CONTEXT_MARGIN))
    margin_y = max(1, int((box_ymax - box_ymin) * BBOX_CONTEXT_MARGIN))

    xmin = min(max(0, box_xmin - margin_x), actual_width - 1)
    ymin = min(max(0, box_ymin - margin_y), actual_height - 1)
    xmax = max(min(actual_width, box_xmax + margin_x), xmin + 1)
    ymax = max(min(actual_height, box_ymax + margin_y), ymin + 1)

    if box_xmin >= actual_width or box_ymin >= actual_height:
        # The annotated box falls entirely outside the real image: the
        # <size>/bndbox metadata for this entry is not trustworthy.
        return None
    return xmin, ymin, xmax, ymax


def build_dataset(limit: int | None = None) -> pd.DataFrame:
    boxes = parse_all_annotations()
    if limit is not None:
        boxes = boxes[:limit]

    group_to_split = _assign_groups_to_splits(boxes)

    if CROPS_DIR.exists():
        shutil.rmtree(CROPS_DIR)

    records = []
    skipped = 0
    for box in boxes:
        split = group_to_split[box.source_filename]
        is_original = box.image_path.parent == ORIGINAL_IMAGES_DIR

        # Keep validation/test free of augmented duplicates: only the
        # original copy of each held-out radiograph is evaluated on.
        if split in ("val", "test") and not is_original:
            continue

        with Image.open(box.image_path) as img:
            crop_box = _expand_and_clamp_bbox(box, img.width, img.height)
            if crop_box is None:
                skipped += 1
                continue

            crop_dir = CROPS_DIR / split / box.label
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_path = crop_dir / f"{box.xml_stem}_{box.object_index}.jpg"
            img.crop(crop_box).convert("RGB").save(crop_path, "JPEG")

        records.append(
            {
                "crop_path": str(crop_path.relative_to(CROPS_DIR.parent)),
                "split": split,
                "label": box.label,
                "source_filename": box.source_filename,
                "xml_stem": box.xml_stem,
                "object_index": box.object_index,
                "is_original": is_original,
            }
        )

    if skipped:
        print(f"Skipped {skipped} boxes with coordinates outside the actual image bounds")

    manifest = pd.DataFrame.from_records(records)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST_PATH, index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N annotation boxes (for a quick smoke test).",
    )
    args = parser.parse_args()

    manifest = build_dataset(limit=args.limit)

    print(f"Wrote {len(manifest)} crops to {CROPS_DIR}")
    print(f"Manifest: {MANIFEST_PATH}")
    print()
    print("Rows per split:")
    print(manifest["split"].value_counts())
    print()
    print("Rows per split x label:")
    print(manifest.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
