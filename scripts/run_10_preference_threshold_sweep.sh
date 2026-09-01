#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_10_preference_threshold_sweep.sh
#
# ISIC SCORE training: CE + (GradientxActivation) LRP block3 penalty on only spurious-specialized neurons
# for different Preference Score Thresholds
#
# How selective can the suppression become while maintaining SCORE-level shortcut mitigation?
# ---------------------------------------------------------------------------
set -euo pipefail

# --- Path to the training script -------------------------------------------
SCRIPT="src/shortcut_mitigation/experiments/10_preference_threshold_sweep.py"

# --- Required arguments ----------------------------------------------------
DATA_PATH_ORG="data/processed/org_images"
DATA_PATH_MASKS_SPUR="data/processed/spur_pos_masks"
DATA_PATH_MASKS_CORE="data/processed/core_pos_masks"

# --- Optional arguments ----------------------------------------------------
CONFIG_FILE="configs/resnet50.yaml"
ALPHA=1.0
SAMPLES_PER_CLASS=250
SAVE_PATH="models/SCORE/"
SEED=5555
BATCH_SIZE_FINE_TUNING=64
EPOCHS_TOTAL=45
EPOCHS_REGULARIZATION=20
LR=1e-3
BEST_WGA=0.0
NUM_WORKERS=4
PREFERENCE_THRESHOLDS=(0.2 0.33 0.5)

python "$SCRIPT" \
    --config_file "$CONFIG_FILE" \
    --alpha "$ALPHA" \
    --samples_per_class "$SAMPLES_PER_CLASS" \
    --save_path "$SAVE_PATH" \
    --seed "$SEED" \
    --data_path_org "$DATA_PATH_ORG" \
    --data_path_masks_spur "$DATA_PATH_MASKS_SPUR" \
    --data_path_masks_core "$DATA_PATH_MASKS_CORE" \
    --batch_size_fine_tuning "$BATCH_SIZE_FINE_TUNING" \
    --epochs_total "$EPOCHS_TOTAL" \
    --epochs_regularization "$EPOCHS_REGULARIZATION" \
    --lr "$LR" \
    --best_wga "$BEST_WGA" \
    --num_workers "$NUM_WORKERS" \
    --preference_thresholds "${PREFERENCE_THRESHOLDS[@]}"