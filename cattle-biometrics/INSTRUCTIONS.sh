# ==========================================
# STEP 1: BACKUP CURRENT BEST
# ==========================================
git add -A && git commit -m "Backup before efficientnet_b2 upgrade"
git tag -a pre-efficientnet-b2-upgrade -m "Backup before major upgrade"

# ==========================================
# STEP 2: UPDATE FILES
# ==========================================
# 
#   params.yaml        → cattle-biometrics/params.yaml
#   src/utils.py        → cattle-biometrics/src/utils.py
#   src/prepare.py      → cattle-biometrics/src/prepare.py
#   src/transform.py    → cattle-biometrics/src/transform.py
#   src/train.py        → cattle-biometrics/src/train.py
#   src/evaluate.py     → cattle-biometrics/src/evaluate.py

# ==========================================
# STEP 3: INSTALL MISSING PACKAGES (if needed)
# ==========================================
pip install torch torchvision scikit-learn scikit-image pandas numpy joblib pyyaml Pillow

# ==========================================
# STEP 4: RUN THE FULL PIPELINE
# ==========================================
dvc repro

# This will rerun ALL stages since params.yaml changed:
#   prepare   → CLAHE + center crop + offline augmentation for minority classes
#   transform → pass split.csv through
#   train     → EfficientNet-B2 + focal loss + cosine scheduler + mixup + 40 epochs
#   evaluate  → Test-Time Augmentation (7 copies + 1 clean)

# ==========================================
# STEP 5: CHECK RESULTS
# ==========================================
dvc exp show
dvc metrics show
cat reports/metrics.json
cat reports/per_class_f1.csv

# ==========================================
# STEP 6: TAG AND COMMIT
# ==========================================
dvc exp run -n effb2_v3_focal_tta
git add -A
git commit -m "EfficientNet-B2 + v3 data + focal loss + TTA"
git tag -a effb2-v3-focal-tta -m "Major upgrade: offline aug + CLAHE + focal + cosine + TTA"

# ==========================================
# WHAT CHANGED AND WHY
# ==========================================
#
# 1. PREPARE.PY (BIGGEST IMPACT)
#    - Center crop (85%) to focus on muzzle, reduce background noise
#    - CLAHE contrast enhancement to make muzzle texture more visible
#    - Offline augmentation: minority classes are boosted to 60 training images each
#      (your class "Merithan Cross" had 2 train images → now 60)
#    - This alone should give the biggest F1 jump
#
# 2. TRAIN.PY
#    - EfficientNet-B2 backbone (stronger than ResNet50 for this data size)
#    - Focal Loss (γ=2.0) instead of CrossEntropy — focuses on hard/minority samples
#    - Cosine annealing LR scheduler with warmup — prevents overshoot
#    - Mixup regularization — prevents overfitting on small classes
#    - ImageNet normalization (mean/std) — important for pretrained models
#    - Random erasing augmentation — extra regularization
#    - AdamW optimizer with gradient clipping — more stable training
#    - 40 epochs with early stopping (patience=8) — enough time to converge
#    - Separate LR for head (5x) vs backbone — head needs to catch up faster
#
# 3. EVALUATE.PY
#    - Test-Time Augmentation (TTA): runs 7 augmented versions + 1 clean per test image
#    - Averages softmax probabilities → more robust predictions
#    - Typically gives 2-5% free F1 boost with zero extra training
#    - Especially helps on classes with 1 test image (where one wrong = 0% F1)
#
# ==========================================
# IF F1 IS STILL BELOW 0.90, TRY THESE IN ORDER:
# ==========================================
#
# A) Increase min_train_per_class from 60 → 100:
#    In params.yaml: prepare.offline_aug.min_train_per_class: 100
#
# B) Try ResNet50 instead (in case EfficientNet doesn't suit this data):
#    In params.yaml: train.transfer.backbone: "resnet50"
#
# C) Increase epochs to 60:
#    In params.yaml: train.transfer.epochs: 60
#
# D) Try higher TTA copies:
#    In params.yaml: train.transfer.tta_copies: 12
#
# E) Increase class filtering threshold:
#    In params.yaml: prepare.min_images_per_class: 5
#    (removes the most fragile 1-test-image classes)
#
# F) Switch to ArcFace metric learning (nuclear option — ask me for the code)
