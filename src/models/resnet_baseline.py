"""Model 1/5 - black box: ResNet-50 fine-tuned end-to-end.

No interpretability mechanism of any kind: this is the opaque reference
point every other model in this thesis is compared against. Any post-hoc
explanation (Grad-CAM, SHAP, ...) added later is an approximation layered on
top, not part of how the model actually computes its prediction.
"""

import argparse
import logging

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from src.class_balance import effective_number_weights
from src.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    LEARNING_RATE,
    LOGS_DIR,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    PAI_LABELS,
    PREDICTIONS_DIR,
    WEIGHT_DECAY,
)
from src.datasets import build_dataloaders, load_manifest
from src.training import evaluate_and_report, fit, get_device, set_seed
from src.transforms import eval_transform, train_transform

MODEL_NAME = "resnet50_blackbox"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def build_model(num_classes: int = len(PAI_LABELS)) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    logging.info("Training %s on %s", MODEL_NAME, device)

    manifest = load_manifest()
    loaders = build_dataloaders(train_transform, eval_transform, batch_size=args.batch_size)

    model = build_model()
    class_weights = effective_number_weights(manifest[manifest["split"] == "train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    fit(
        model,
        loaders["train"],
        loaders["val"],
        optimizer,
        criterion,
        device,
        max_epochs=args.max_epochs,
        patience=EARLY_STOPPING_PATIENCE,
        checkpoint_path=CHECKPOINTS_DIR / f"{MODEL_NAME}.pt",
        log_path=LOGS_DIR / f"{MODEL_NAME}.csv",
        model_name=MODEL_NAME,
    )

    evaluate_and_report(model, loaders["test"], device, MODEL_NAME, PREDICTIONS_DIR)


if __name__ == "__main__":
    main()
