"""Model 2/5 - ante-hoc attention, contested faithfulness: CNN with an attention head trained end-to-end.

A ResNet-34 backbone feeds a learned spatial attention map that gates the
feature map before pooling and classification. Unlike Grad-CAM, the
attention map is not a post-hoc approximation: it is read directly off the
computation that produced the prediction. Whether that makes it a faithful
explanation is contested in the literature (attention weights do not always
track what actually drives the output - see the Hoffmann et al. (2021)
caveat already discussed for ProtoPNet in Background) - this model exists
precisely to let the thesis test that question empirically, by comparing its
attention maps against ProtoPNet's prototype activations on the same cases.
"""

import argparse
import logging

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

from src.class_balance import effective_number_weights
from src.config import (
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    LOGS_DIR,
    MAX_EPOCHS,
    PAI_LABELS,
    PREDICTIONS_DIR,
    WEIGHT_DECAY,
)
from src.datasets import build_dataloaders, load_manifest
from src.training import evaluate_and_report, fit, get_device, set_seed
from src.transforms import eval_transform, train_transform

MODEL_NAME = "attention_cnn"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


class AttentionCNN(nn.Module):
    def __init__(self, num_classes: int = len(PAI_LABELS)):
        super().__init__()
        backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        # Keep every conv stage, drop the global pool + fc: output is a
        # [B, 512, H, W] feature map for a 224x224 input (H=W=7).
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.attention = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        feature_map = self.features(x)
        attention_map = self.attention(feature_map)
        gated = feature_map * attention_map
        pooled = F.adaptive_avg_pool2d(gated, 1).flatten(1)
        logits = self.classifier(pooled)
        if return_attention:
            return logits, attention_map
        return logits


def build_model(num_classes: int = len(PAI_LABELS)) -> nn.Module:
    return AttentionCNN(num_classes)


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
