# From Black Boxes to Glass Boxes

Code for the Master's Thesis *"From Black Boxes to Glass Boxes: A Faithful and Fair Comparison of Deep and Interpretable-by-Design Models"* (Pablo García Alvarado, ETSIIT, University of Granada).

Seven models spanning the black-box-to-interpretable-by-design spectrum are trained and evaluated under an identical protocol, to classify periapical lesion severity (PAI 3-5) from panoramic radiograph crops.

| Model | Category | Entry point |
|---|---|---|
| ResNet-50 | Black box | `src/models/resnet_baseline.py` |
| Attention CNN | Ante-hoc, contested faithfulness | `src/models/attention_cnn.py` |
| GBT (radiomics) | Grey box | `src/models/gbt_radiomics.py` |
| EBM (radiomics) | True glass box | `src/models/ebm_radiomics.py` |
| ProtoPNet | Interpretable-by-design | `src/models/protopnet.py` |
| ProtoTree | Interpretable-by-design | `src/models/prototree.py` |
| XProtoNet | Interpretable-by-design | `src/models/xprotonet.py` |

## Dataset

This project uses the panoramic radiograph dataset of Do et al. (2024), *"A dataset of apical periodontitis lesions in panoramic radiographs for deep-learning-based classification and detection,"* Data in Brief, 54, 110486. DOI: [10.1016/j.dib.2024.110486](https://doi.org/10.1016/j.dib.2024.110486).

The dataset itself (~8 GB) is not included in this repository. Download it from Mendeley Data ([data.mendeley.com/datasets/kx52tk2ddj](https://data.mendeley.com/datasets/kx52tk2ddj/3), version 3, DOI 10.17632/kx52tk2ddj.3) and place it at the repository root so this structure exists:

```
Panoramic radiographs with periapical lesions Dataset/
  Periapical Dataset/
    Periapical Lesions/
      Original JPG Images/
      Augmentation JPG Images/
      Image Annots/
```

## Environment

Every result in the thesis was produced on CPU only (no GPU), Python 3.13, with the exact package versions pinned in [requirements.txt](requirements.txt). Two ways to reproduce that environment:

### Option A: Docker (recommended)

```powershell
docker build -t periapical-lesion-comparison .
```

Run it with the dataset and an outputs folder mounted from the host, so results persist outside the container:

```powershell
docker run -it `
  -v "${PWD}\Panoramic radiographs with periapical lesions Dataset:/app/Panoramic radiographs with periapical lesions Dataset" `
  -v "${PWD}\outputs:/app/outputs" `
  periapical-lesion-comparison
```

This opens a shell inside the container with the exact pinned environment. Run the pipeline commands below from there.

### Option B: Local virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproducing the pipeline

Run from the repository root (or the container shell from Option A), in order:

```powershell
# 1. Build the lesion-crop dataset from the raw radiographs + annotations
python -m src.build_dataset

# 2. Exploratory analysis (Figures 1-4: lesion size by severity, sample crops, split/class balance)
python -m src.explore

# 3. Train each of the 7 models (checkpoints + per-model test metrics under outputs/)
python -m src.models.resnet_baseline
python -m src.models.attention_cnn
python -m src.models.gbt_radiomics
python -m src.models.ebm_radiomics
python -m src.models.protopnet
python -m src.models.prototree
python -m src.models.xprotonet

# 4. Feature-richness ablation: retrain GBT and EBM on the extended 23-feature set (Table 10, Figure 8)
python -m src.models.gbt_radiomics --extended
python -m src.models.ebm_radiomics --extended

# 5. Cross-model comparison and statistics
python -m src.compare_models              # Table 8, Figure 5
python -m src.significance                # Table 9 bootstrap CIs, Figure 6
python -m src.confusion_matrix_panel      # Figure 7
python -m src.compare_feature_ablation    # Table 10, Figure 8

# 6. Qualitative explanation overlays (Figure 9)
python -m src.qualitative_explanations
```

Training and splitting are seeded (`RANDOM_SEED = 42` in [src/config.py](src/config.py)), so re-running the pipeline from scratch reproduces the same train/val/test split and, modulo floating-point nondeterminism in the underlying libraries, the same results reported in the thesis.

Generated figures land in `outputs/figures/`, per-model test metrics in `outputs/predictions/`, both of which are already tracked in this repository so the thesis's exact numbers can be inspected without re-running anything.

## Repository structure

```
src/
  config.py                  Paths, split fractions, shared hyperparameters
  annotations.py             Pascal VOC annotation parsing
  build_dataset.py           Dataset -> lesion crops + manifest
  explore.py                 Exploratory data analysis
  datasets.py, transforms.py PyTorch Dataset/DataLoader and augmentations
  class_balance.py           Effective-number-of-samples re-weighting (Cui et al.)
  radiomics_features.py      Handcrafted feature extraction (16/23 features)
  training.py                Shared training loop, checkpointing, metrics logging
  metrics.py                 Metric computation and confusion-matrix plotting
  models/                    The 7 compared models, each independently runnable
  compare_models.py          Table 8 / Figure 5
  significance.py            Table 9 / Figure 6 (bootstrap confidence intervals)
  confusion_matrix_panel.py  Figure 7
  compare_feature_ablation.py  Table 10 / Figure 8
  qualitative_explanations.py  Figure 9
```
