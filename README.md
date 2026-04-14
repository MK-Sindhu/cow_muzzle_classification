# Cattle Muzzle Classification Pipeline

A reproducible machine learning pipeline for cattle breed classification using muzzle images. Built with DVC for full experiment tracking and reproducibility.

## Problem

Cattle muzzles have unique patterns similar to human fingerprints. This project builds a classification system that identifies cattle breeds based on muzzle images using three distinct model families, all tracked via DVC pipelines.

## Dataset

Source: [Google Drive](https://drive.google.com/drive/u/4/folders/19VlsQWjrBxTXxigJFQadBsjt9XwjBVwW)

The dataset contains muzzle images organized into folders by breed. Each folder name serves as the class label. Folders with fewer than 3 images are excluded per assignment requirements.

**Dataset characteristics:**
- 19 valid breed classes (after excluding "Cattle photos" as a non-breed category)
- Highly imbalanced: ranges from 4 images (Merithan Cross) to 267 images (Brindavan)
- Split: 90% train/val, 10% test (golden split)
- Processed versions: v1 (resize), v2 (resize + CLAHE), v3 (resize + CLAHE + offline augmentation)

## Repository Structure

```
cattle-biometrics/
├── data/
│   ├── raw/                        # Original dataset (tracked by DVC via raw.dvc)
│   ├── raw.dvc                     # DVC tracking file for raw data
│   ├── processed/                  # Preprocessed images (pipeline output)
│   └── splits/
│       ├── split.csv               # Train/val/test split manifest
│       ├── label_map.json          # Class name → label ID mapping
│       ├── class_counts.json       # Per-class image counts
│       └── split_summary.json      # Split statistics
├── artifacts/
│   ├── features/                   # HOG/LBP numpy arrays (traditional/MLP)
│   └── train_dataset/              # Split CSV for transfer learning
├── models/
│   └── model/                      # Trained model artifacts (pipeline output)
│       ├── ensemble_meta.pt        # Ensemble configuration
│       ├── model_0_resnet50.pt     # ResNet50 checkpoint
│       ├── model_1_vit_b_16.pt     # ViT-B/16 checkpoint
│       └── model.pt                # Ensemble metadata
├── reports/
│   ├── metrics.json                # Test macro F1, accuracy (DVC metrics)
│   ├── train_metrics.json          # Validation macro F1 (DVC metrics)
│   ├── history.csv                 # Training loss and val F1 per epoch (DVC plots)
│   ├── per_class_f1.csv            # Per-class F1 breakdown (DVC plots)
│   ├── confusion_matrix.csv        # Confusion matrix
│   ├── predictions.csv             # Raw predictions
│   └── dvc_metrics_diff.txt        # DVC metrics diff output
├── src/
│   ├── prepare.py                  # Data preprocessing, splitting, augmentation
│   ├── transform.py                # Feature extraction (HOG/LBP or passthrough)
│   ├── train.py                    # Model training (SVM, MLP, or ensemble)
│   ├── evaluate.py                 # Evaluation with optional TTA
│   └── utils.py                    # Shared utilities
├── params.yaml                     # All hyperparameters and configuration
├── dvc.yaml                        # Pipeline definition (4 stages)
├── dvc.lock                        # Locked pipeline state for reproducibility
├── requirements.txt                # Python dependencies
├── Experiment_Report.pdf           # Experiment journey report
└── README.md
```

## Pipeline Stages

Defined in `dvc.yaml` with four stages:

1. **prepare** — Loads raw images, applies preprocessing (resize, CLAHE, center crop), performs train/val/test split, optionally generates offline augmented images for minority classes.

2. **transform** — For traditional/MLP: extracts HOG and LBP features. For transfer learning: passes through split CSV for image-based training.

3. **train** — Trains the selected model family. Supports SVM, MLP, single CNN/ViT, or multi-model ensemble with TTA.

4. **evaluate** — Computes macro F1 score on the held-out test set. Supports Test-Time Augmentation (TTA) and ensemble averaging.

DVC tracks parameter dependencies so changing a training hyperparameter in `params.yaml` only reruns train + evaluate (not prepare or transform).

## Three Model Families

### 1. Traditional ML: HOG + SVM
- HOG (Histogram of Oriented Gradients) feature extraction on grayscale images
- SVM with RBF kernel and balanced class weights
- Feature dimensionality: 26,244
- Tag: `traditional-hog-svm`

### 2. Shallow Neural Network: MLP on HOG + LBP
- HOG + LBP (Local Binary Pattern) concatenated features (26,262 dimensions)
- Scikit-learn MLPClassifier with early stopping
- Tag: `mlp-hoglbp`

### 3. Transfer Learning: ResNet50 + ViT-B/16 Ensemble
- **Best result: Macro F1 = 0.6526**
- Ensemble of pretrained ResNet50 and Vision Transformer (ViT-B/16)
- Partial backbone unfreezing (ResNet50 layer4 + ViT last 3 encoder blocks)
- CLAHE preprocessing + center crop (85%) + offline augmentation (100 images/class min)
- Weighted sampling for class imbalance
- Strong online augmentation (rotation, color jitter, random erasing)
- Test-Time Augmentation (15 augmented views + 1 clean, averaged across both models = 32 views per image)
- Tag: `ensemble-19class-best`

## Key Experiment Results

| Experiment | Model | Classes | Test Macro F1 | Test Accuracy |
|-----------|-------|---------|---------------|---------------|
| Traditional ML | HOG + SVM | 19 | 0.068 | 0.306 |
| Shallow NN | MLP on HOG+LBP | 19 | 0.067 | 0.216 |
| Transfer (single) | ResNet50 | 16 | 0.522 | 0.684 |
| Transfer (single) | ViT-B/16 | 13 | 0.555 | 0.602 |
| **Transfer (ensemble)** | **ResNet50 + ViT-B/16** | **15** | **0.653** | **0.689** |

## Reproducing Results

### Setup

```bash
git clone <repo-url>
cd cattle-biometrics
pip install -r requirements.txt
dvc pull   # if remote storage is configured
```

### Run the full pipeline

```bash
dvc repro
```

### View metrics

```bash
dvc metrics show
dvc metrics show -T          # across all tags
dvc metrics diff             # compare workspace vs last commit
dvc metrics diff tag1 tag2   # compare two experiments
dvc plots show               # visualize training history
dvc plots diff tag1 tag2     # compare plots across experiments
```

### Reproduce a specific experiment

```bash
git checkout ensemble-19class-best
dvc repro
```

### Switch between model families

Edit `params.yaml`:

```yaml
# For Traditional ML (HOG + SVM):
transform:
  family: "traditional"
train:
  family: "traditional"

# For MLP (HOG + LBP):
transform:
  family: "mlp"
train:
  family: "mlp"

# For Transfer Learning (ensemble):
transform:
  family: "transfer"
train:
  family: "transfer"
```

Then run `dvc repro` — only affected stages will rerun.

## Technical Details

### Preprocessing (prepare.py)
- Center crop (85%) to reduce background noise (rope, barn, ears)
- CLAHE (Contrast Limited Adaptive Histogram Equalization) to enhance muzzle texture patterns
- Offline augmentation for minority classes: rotation, brightness/contrast jitter, scale, translate, Gaussian noise
- Configurable class exclusion list for removing problematic classes

### Training (train.py)
- **Ensemble training**: trains ResNet50 and ViT-B/16 sequentially, saves both checkpoints
- **Partial unfreezing**: ResNet50 layer4 only; ViT last 3 encoder blocks only — prevents overfitting on small dataset
- **Weighted sampling**: inverse class frequency sampling to handle imbalance
- **ReduceLROnPlateau** scheduler with patience-based LR reduction
- **Dropout head** (0.3) for regularization
- **Gradient clipping** (max_norm=1.0) for training stability

### Evaluation (evaluate.py)
- **Test-Time Augmentation (TTA)**: 15 augmented views + 1 clean per model
- **Ensemble averaging**: softmax probabilities averaged across all models × all TTA views
- Per-class F1 breakdown with class names for diagnosis

## Challenges and Learnings

1. **Severe class imbalance**: Classes range from 4 to 267 images. Classes with 1-2 test images produce unstable F1 scores (0.0 or 1.0 randomly).

2. **Visual similarity between breeds**: Indian cattle breeds (Sahiwal, Red Sindhi, HF) look very similar in muzzle patterns, making them inherently hard to distinguish.

3. **Overfitting**: With only ~800 real training images, neural networks memorize quickly. Offline augmentation created near-duplicates that models memorized. Strong online augmentation + partial freezing + dropout were critical for generalization.

4. **Ensemble benefit**: Combining CNN (ResNet50) with Transformer (ViT-B/16) gave the best results because they make different types of errors — CNNs focus on local textures while ViTs capture global patterns.

## DVC Data & Model Versioning

### Raw Data Versioning

The raw dataset is tracked using `dvc add`:

```bash
dvc add data/raw
```

This creates `data/raw.dvc` which stores the hash of the dataset. The actual image files are excluded from Git via `.gitignore` and can be restored with `dvc pull`.

### Processed Data Versions

Three versions of the processed dataset, each tagged in Git:

| Version | Description | Git Tag |
|---------|-------------|---------|
| v1 | Resize to 224x224 only | `data-v1` |
| v2 | Resize + CLAHE contrast enhancement | `data-v2` |
| v3 | Resize + CLAHE + offline augmentation for minority classes | `data-v3` |

Switching between versions:
```bash
# Change processed_version in params.yaml, then:
dvc repro    # only prepare + downstream stages rerun
```

### Model Versioning

Models are tracked as pipeline outputs (`outs:` in `dvc.yaml`). DVC automatically versions them in `dvc.lock` at each commit. Every experiment is tagged:

```bash
git tag -l           # view all experiment tags
git checkout <tag>   # checkout specific experiment
dvc repro            # restores exact model and metrics
```

### All Experiment Tags

| Tag | Test F1 | Description |
|-----|---------|-------------|
| ensemble-19class-best | 0.653 | Best: ResNet50 + ViT ensemble |
| ensemble-13class | 0.594 | Ensemble on 13 classes |
| vit-aug-best | 0.555 | ViT-B/16 + augmentation |
| multiseed-19class | 0.527 | 6-model multi-seed ensemble |
| resnet50-v3-ce-min10 | 0.522 | Best single ResNet50 |
| resnet50-v3-plateau-min10 | 0.514 | ResNet50 + plateau scheduler |
| no-offline-aug-online-only | 0.507 | Online augmentation only |
| resnet50-384px-overfit | 0.475 | 384px resolution (overfit) |
| frozen-backbone-min10 | 0.369 | Frozen backbone + dropout |
| resnet50-rgb-sampler-ls01 | 0.363 | Label smoothing 0.1 |
| resnet50-rgb-sampler | 0.347 | Initial ResNet50 baseline |
| deep-svm-overfit | 0.304 | Frozen features + SVM |
| effb2-v3-focal | 0.296 | EfficientNet-B2 + focal loss |
| traditional-hog-svm | 0.068 | HOG + SVM baseline |
| mlp-hoglbp | 0.067 | MLP on HOG + LBP baseline |
| data-v1 | 0.075 | Data version 1 baseline |
| data-v2 | 0.080 | Data version 2 baseline |

### DVC Metrics Commands

```bash
dvc metrics show              # current experiment metrics
dvc metrics show -T           # metrics across ALL tags
dvc metrics diff tag1 tag2    # compare two experiments
dvc plots show                # training curves
dvc plots diff tag1 tag2      # compare plots across experiments
```

## Tools and Technologies

- **DVC** — Data versioning, pipeline orchestration, experiment tracking
- **PyTorch** — Deep learning (ResNet50, ViT-B/16)
- **torchvision** — Pretrained models and transforms
- **scikit-learn** — SVM, MLP, evaluation metrics
- **scikit-image** — HOG, LBP, CLAHE
- **Git** — Version control with experiment tags

## AI Assistance

All AI-assisted code blocks are marked with `# Assisted by Claude` or `# Assisted by ChatGPT` comments as required by the assignment's code of conduct. The DVC pipeline configuration (dvc.yaml) and branching logic were designed by me and I have added the AI promts used as .pdf file as well.
```
cattle-biometrics/
├── promts.pdf
```
And I have used Claud for the structuring of this README and report as well but all the data is provided by me.
INSTRUCTIONS.sh is completely made by Claude (tried a new practice)