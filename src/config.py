from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "Panoramic radiographs with periapical lesions Dataset"
    / "Periapical Dataset"
    / "Periapical Lesions"
)
ORIGINAL_IMAGES_DIR = DATASET_ROOT / "Original JPG Images"
AUGMENTED_IMAGES_DIR = DATASET_ROOT / "Augmentation JPG Images"
ANNOTATIONS_DIR = DATASET_ROOT / "Image Annots"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CROPS_DIR = OUTPUT_DIR / "crops"
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"
FIGURES_DIR = OUTPUT_DIR / "figures"

# PAI scores present in the dataset (Do et al., 2024): 3, 4, 5.
PAI_LABELS = ["3", "4", "5"]

# Extra context around each annotated bounding box before resizing, as a
# fraction of the box's own width/height. Lesion boxes are small relative to
# the full radiograph, so some margin gives the classifier surrounding
# anatomical context instead of a near-blank crop.
BBOX_CONTEXT_MARGIN = 0.6

# Split fractions, applied by grouping on the source radiograph identity
# (the <filename> tag in the VOC annotations), never by individual crop.
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
RANDOM_SEED = 42

# --- Training (shared across every model, for a fair comparison) ---
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
LOGS_DIR = OUTPUT_DIR / "logs"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"

IMAGE_SIZE = 224  # standard ImageNet-pretrained backbone input size
BATCH_SIZE = 32
NUM_WORKERS = 2
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 7  # epochs without macro-F1 improvement on val
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 5.0

# ImageNet normalization stats: every deep model here starts from
# ImageNet-pretrained weights, so inputs must match what those weights expect.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
