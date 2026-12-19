"""PyTorch ``Dataset``/``DataLoader`` construction from the crop manifest.

Every deep model in ``src/models`` is trained and evaluated through this
module so that data loading, splitting and label encoding are identical
across models - a prerequisite for a fair comparison.
"""

import logging

import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from src.config import BATCH_SIZE, MANIFEST_PATH, NUM_WORKERS, OUTPUT_DIR, PAI_LABELS

logger = logging.getLogger(__name__)

LABEL_TO_IDX = {label: i for i, label in enumerate(PAI_LABELS)}
IDX_TO_LABEL = {i: label for label, i in LABEL_TO_IDX.items()}


def load_manifest() -> pd.DataFrame:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} not found. Run `python -m src.build_dataset` first."
        )
    return pd.read_csv(MANIFEST_PATH, dtype={"label": str})


class LesionCropDataset(Dataset):
    """One sample = one lesion crop (see ``src.build_dataset``)."""

    def __init__(self, split: str, transform=None, manifest: pd.DataFrame | None = None):
        if manifest is None:
            manifest = load_manifest()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}, expected train/val/test")

        self.frame = manifest.loc[manifest["split"] == split].reset_index(drop=True)
        if len(self.frame) == 0:
            raise ValueError(f"No rows found for split={split!r} in {MANIFEST_PATH}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def _load_image(self, index: int) -> Image.Image:
        row = self.frame.iloc[index]
        path = OUTPUT_DIR / row["crop_path"]
        with Image.open(path) as img:
            return img.convert("RGB")

    def __getitem__(self, index: int):
        # A handful of crops can be unreadable (truncated JPEG, zero bytes).
        # Try a bounded number of alternative samples rather than crashing a
        # whole epoch over one bad file, or recursing unboundedly if many
        # consecutive files happen to be bad.
        max_attempts = min(len(self), 50)
        for attempt in range(max_attempts):
            candidate = (index + attempt) % len(self)
            try:
                image = self._load_image(candidate)
            except (OSError, UnidentifiedImageError) as exc:
                row = self.frame.iloc[candidate]
                logger.warning("Could not read %s (%s); trying next sample.", row["crop_path"], exc)
                continue

            if self.transform is not None:
                image = self.transform(image)
            label = LABEL_TO_IDX[self.frame.iloc[candidate]["label"]]
            return image, label

        raise RuntimeError(f"Could not read {max_attempts} consecutive crops starting at index {index}")

    @property
    def labels(self) -> list[int]:
        return [LABEL_TO_IDX[label] for label in self.frame["label"]]


def build_dataloaders(
    train_transform,
    eval_transform,
    batch_size: int = BATCH_SIZE,
    train_sampler=None,
) -> dict[str, DataLoader]:
    manifest = load_manifest()

    train_ds = LesionCropDataset("train", transform=train_transform, manifest=manifest)
    val_ds = LesionCropDataset("val", transform=eval_transform, manifest=manifest)
    test_ds = LesionCropDataset("test", transform=eval_transform, manifest=manifest)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    return {"train": train_loader, "val": val_loader, "test": test_loader}
