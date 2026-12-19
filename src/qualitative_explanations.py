"""Qualitative faithfulness check: does each model's explanation actually land
on the lesion, or on healthy bone / an imaging artifact?

This is the question the accuracy numbers can't answer by themselves - a model
can be accurate while "looking" at the wrong thing (see the Jain & Wallace vs.
Wiegreffe & Pinter attention debate, and Hoffmann et al.'s prototype-fragility
finding, both already cited in Background). For a handful of representative
test crops (first two per true PAI class, picked deterministically rather than
cherry-picked), this overlays:
  - ResNet-50's Grad-CAM (Selvaraju et al., 2017) - a POST-HOC approximation,
    the only way to get any spatial explanation at all out of a black box,
    included specifically to contrast against the four ante-hoc/by-design
    explanations below (same contrast the model's own docstring predicts)
  - AttentionCNN's attention map
  - ProtoPNet's / ProtoTree's / XProtoNet's most active prototype for the
    predicted class, as a spatial heatmap

on the crop the model actually saw (post-resize, pre-normalize), for visual
inspection.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import CHECKPOINTS_DIR, FIGURES_DIR, IMAGE_SIZE, OUTPUT_DIR, PAI_LABELS
from src.datasets import IDX_TO_LABEL, load_manifest
from src.models.attention_cnn import AttentionCNN
from src.models.protopnet import ProtoPNet
from src.models.prototree import ProtoTree
from src.models.resnet_baseline import build_model as build_resnet50
from src.models.xprotonet import XProtoNet
from src.transforms import eval_transform

N_PER_CLASS = 2


def pick_examples() -> list[dict]:
    manifest = load_manifest()
    test = manifest[manifest["split"] == "test"].sort_values("crop_path")
    examples = []
    for label in PAI_LABELS:
        rows = test[test["label"] == label].head(N_PER_CLASS)
        examples.extend(rows.to_dict("records"))
    return examples


def load_crop(row: dict):
    path = OUTPUT_DIR / row["crop_path"]
    img = Image.open(path).convert("RGB")
    display_img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    input_tensor = eval_transform(img).unsqueeze(0)
    return display_img, input_tensor


def upsample(heatmap: torch.Tensor, size: int = IMAGE_SIZE) -> np.ndarray:
    h = heatmap.detach().reshape(1, 1, *heatmap.shape[-2:])
    h = F.interpolate(h, size=(size, size), mode="bilinear", align_corners=False)
    h = h.squeeze().numpy()
    return (h - h.min()) / (h.max() - h.min() + 1e-8)


def overlay(ax, display_img, heatmap: np.ndarray, title: str) -> None:
    ax.imshow(display_img)
    ax.imshow(heatmap, cmap="jet", alpha=0.45)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def resnet_gradcam_overlay(model, input_tensor: torch.Tensor, target_layer):
    """Grad-CAM (Selvaraju et al., 2017): weight the last conv layer's activation
    maps by the gradient of the predicted class w.r.t. them. This is computed
    AFTER the forward pass that already produced the prediction - an
    approximation of what mattered, not a read-out of the computation itself,
    unlike every other overlay in this script."""
    activations, gradients = {}, {}

    def forward_hook(_module, _inp, out):
        activations["value"] = out

    def backward_hook(_module, _grad_in, grad_out):
        gradients["value"] = grad_out[0]

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad()
        logits = model(input_tensor)
        pred = logits.argmax(dim=1).item()
        logits[0, pred].backward()
    finally:
        h1.remove()
        h2.remove()

    act = activations["value"][0]  # [C, H, W]
    grad = gradients["value"][0]  # [C, H, W]
    weights = grad.mean(dim=(1, 2))  # [C]
    cam = F.relu((weights[:, None, None] * act).sum(dim=0))
    return upsample(cam.detach()), pred


@torch.no_grad()
def attention_overlay(model: AttentionCNN, input_tensor: torch.Tensor):
    logits, attn = model(input_tensor, return_attention=True)
    pred = logits.argmax(dim=1).item()
    return upsample(attn[0, 0]), pred


@torch.no_grad()
def protopnet_overlay(model: ProtoPNet, input_tensor: torch.Tensor):
    logits, min_distances, _, distances = model.forward_full(input_tensor)
    pred = logits.argmax(dim=1).item()
    class_proto_idx = model.prototype_class_identity[:, pred].bool().nonzero(as_tuple=True)[0]
    best_p = class_proto_idx[min_distances[0, class_proto_idx].argmin()].item()
    sim_map = model.distance_to_similarity(distances[0, best_p])
    return upsample(sim_map), pred


@torch.no_grad()
def prototree_overlay(model: ProtoTree, input_tensor: torch.Tensor):
    probs = model(input_tensor)
    pred = probs.argmax(dim=1).item()
    node_idx = model.explain(input_tensor)[0]["path"][-1]["node"]

    conv_feats = model.conv_features(input_tensor)
    _, d, h, w = conv_feats.shape
    feats_flat = conv_feats.permute(0, 2, 3, 1).reshape(h * w, d)
    proto = model.prototype_vectors[node_idx]
    dist_map = ((feats_flat - proto) ** 2).sum(-1).reshape(h, w)
    sim_map = torch.log((dist_map + 1) / (dist_map + 1e-4))
    return upsample(sim_map), pred


@torch.no_grad()
def xprotonet_overlay(model: XProtoNet, input_tensor: torch.Tensor):
    logits, distances, occ_maps, _ = model.forward_full(input_tensor)
    pred = logits.argmax(dim=1).item()
    class_proto_idx = model.prototype_class_identity[:, pred].bool().nonzero(as_tuple=True)[0]
    best_p = class_proto_idx[distances[0, class_proto_idx].argmin()].item()
    return upsample(occ_maps[0, best_p]), pred


def load_model(cls, filename: str):
    model = cls().eval()
    checkpoint = torch.load(CHECKPOINTS_DIR / filename, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model


def main() -> None:
    examples = pick_examples()

    resnet_model = build_resnet50().eval()
    resnet_checkpoint = torch.load(CHECKPOINTS_DIR / "resnet50_blackbox.pt", map_location="cpu", weights_only=False)
    resnet_model.load_state_dict(resnet_checkpoint["model_state"])
    resnet_target_layer = resnet_model.layer4

    attention_model = load_model(AttentionCNN, "attention_cnn.pt")
    protopnet_model = load_model(ProtoPNet, "protopnet.pt")
    prototree_model = load_model(ProtoTree, "prototree.pt")
    xprotonet_model = load_model(XProtoNet, "xprotonet.pt")

    n = len(examples)
    fig, axes = plt.subplots(n, 6, figsize=(15.5, 2.5 * n))

    col_titles = [
        "Crop (model input)",
        "ResNet-50\n(Grad-CAM, post-hoc)",
        "AttentionCNN\n(attention map)",
        "ProtoPNet\n(top prototype)",
        "ProtoTree\n(last path node)",
        "XProtoNet\n(top occurrence map)",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=9, fontweight="bold")

    for row, example in enumerate(examples):
        display_img, input_tensor = load_crop(example)
        true_label = example["label"]

        axes[row, 0].imshow(display_img)
        axes[row, 0].set_ylabel(f"true=PAI{true_label}", fontsize=9)
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

        heatmap, pred = resnet_gradcam_overlay(resnet_model, input_tensor, resnet_target_layer)
        overlay(axes[row, 1], display_img, heatmap, f"pred=PAI{IDX_TO_LABEL[pred]}")

        heatmap, pred = attention_overlay(attention_model, input_tensor)
        overlay(axes[row, 2], display_img, heatmap, f"pred=PAI{IDX_TO_LABEL[pred]}")

        heatmap, pred = protopnet_overlay(protopnet_model, input_tensor)
        overlay(axes[row, 3], display_img, heatmap, f"pred=PAI{IDX_TO_LABEL[pred]}")

        heatmap, pred = prototree_overlay(prototree_model, input_tensor)
        overlay(axes[row, 4], display_img, heatmap, f"pred=PAI{IDX_TO_LABEL[pred]}")

        heatmap, pred = xprotonet_overlay(xprotonet_model, input_tensor)
        overlay(axes[row, 5], display_img, heatmap, f"pred=PAI{IDX_TO_LABEL[pred]}")

        if row != 0:
            axes[row, 0].set_title("")

    fig.suptitle("Qualitative check: does each model's explanation land on the lesion?", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "qualitative_explanations.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved to {out_path}")
    print("Examples used:", [(e["crop_path"], e["label"]) for e in examples])


if __name__ == "__main__":
    main()
