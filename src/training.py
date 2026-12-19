"""Generic, checkpointed training loop shared by the standard deep models.

ProtoPNet and ProtoTree have their own multi-stage training procedures (see
``src/models/protopnet.py`` and ``src/models/prototree.py``) and do not use
this loop directly, but they reuse its seeding, checkpointing and metrics
logging helpers so that every model is trained under the same bookkeeping.
"""

import csv
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.config import GRAD_CLIP_NORM
from src.metrics import compute_metrics, format_metrics_report

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CsvLogger:
    """Appends one row per epoch so progress survives a crash mid-run."""

    def __init__(self, path: Path, fieldnames: list[str]):
        self.path = path
        self.fieldnames = fieldnames
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fieldnames).writerow(row)


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_metric: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_metric": best_metric,
        },
        tmp_path,
    )
    tmp_path.replace(path)  # atomic on the same filesystem: never leaves a half-written checkpoint


def load_checkpoint(path: Path, model, optimizer=None, device=None) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def run_one_epoch(model, loader, criterion, device, optimizer=None, desc: str = "") -> tuple[float, dict]:
    """Runs a train epoch if ``optimizer`` is given, otherwise an eval epoch."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, n_batches = 0.0, 0
    all_preds, all_labels = [], []

    progress = tqdm(loader, desc=desc or ("train" if is_train else "val"), unit="batch", leave=False)
    with torch.set_grad_enabled(is_train):
        for images, labels in progress:
            images, labels = images.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            all_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())
            progress.set_postfix(loss=f"{total_loss / n_batches:.4f}")

    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    return total_loss / max(n_batches, 1), metrics


def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    max_epochs: int,
    patience: int,
    checkpoint_path: Path,
    log_path: Path,
    model_name: str,
) -> dict:
    """Trains with early stopping on validation macro-F1, logging every epoch.

    Resumes automatically if a checkpoint already exists at ``checkpoint_path``.
    """
    model.to(device)
    csv_logger = CsvLogger(
        log_path, fieldnames=["epoch", "train_loss", "val_loss", "val_macro_f1", "val_qwk", "seconds"]
    )

    start_epoch = 0
    best_macro_f1 = -1.0
    epochs_without_improvement = 0

    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, model, optimizer, device)
        start_epoch = checkpoint["epoch"] + 1
        best_macro_f1 = checkpoint["best_metric"]
        logger.info("Resumed %s from epoch %d (best macro-F1 so far: %.4f)", model_name, start_epoch, best_macro_f1)

    for epoch in range(start_epoch, max_epochs):
        t0 = time.time()
        try:
            train_loss, _ = run_one_epoch(
                model, train_loader, criterion, device, optimizer, desc=f"{model_name} epoch {epoch} [train]"
            )
            val_loss, val_metrics = run_one_epoch(
                model, val_loader, criterion, device, optimizer=None, desc=f"{model_name} epoch {epoch} [val]"
            )
        except RuntimeError as exc:
            # Most commonly a CUDA OOM; log it clearly and stop instead of
            # silently losing all progress - the last checkpoint is intact.
            logger.error("Training interrupted at epoch %d for %s: %s", epoch, model_name, exc)
            raise

        elapsed = time.time() - t0
        csv_logger.log(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_qwk": val_metrics["quadratic_weighted_kappa"],
                "seconds": round(elapsed, 1),
            }
        )
        logger.info(
            "[%s] epoch %d  train_loss=%.4f  val_loss=%.4f  val_macro_f1=%.4f  (%.1fs)",
            model_name, epoch, train_loss, val_loss, val_metrics["macro_f1"], elapsed,
        )

        improved = val_metrics["macro_f1"] > best_macro_f1
        if improved:
            best_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            save_checkpoint(checkpoint_path, model, optimizer, epoch, best_macro_f1)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            logger.info("Early stopping %s at epoch %d (patience=%d)", model_name, epoch, patience)
            break

    # Restore the best checkpoint before returning, in case training ended
    # on a worse epoch than the best one seen.
    if checkpoint_path.exists():
        load_checkpoint(checkpoint_path, model, device=device)

    return {"best_val_macro_f1": best_macro_f1}


def evaluate_and_report(model, loader, device, model_name: str, out_dir: Path) -> dict:
    model.to(device)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=f"{model_name} [test]", unit="batch", leave=False):
            images = images.to(device)
            logits = model(images)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.numpy())

    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    report = format_metrics_report(metrics, title=f"{model_name} - test set")
    print(report)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{model_name}_test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    from src.metrics import plot_confusion_matrix

    plot_confusion_matrix(metrics, out_dir / f"{model_name}_confusion_matrix.png", title=model_name)
    return metrics
