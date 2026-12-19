"""Image transform pipelines shared by every deep model.

Using the same preprocessing for every model is part of what makes the
comparison fair: differences in reported metrics should come from the model,
not from one architecture getting better-prepared inputs than another.
"""

from torchvision import transforms

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

_NORMALIZE = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

# Mild runtime augmentation only: the dataset already contains pre-generated
# scale/mirror/flip duplicates (used as separate training crops), so this
# only adds small amounts of rotation/brightness jitter for extra robustness
# without duplicating what the dataset-level augmentation already covers.
train_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        _NORMALIZE,
    ]
)

eval_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        _NORMALIZE,
    ]
)
