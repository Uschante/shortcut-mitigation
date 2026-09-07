#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_11_do_spur_l1_and_core_l1_act_on_the_same_neurons.sh
#
# ISIC SCORE training: CE + (GradientxActivation) LRP block3 penalty on spurious-positive samples.
#
# The combined objective may be ineffective because the two terms act on many of the same neurons,
# pushing shared prepresentations in opposing directions.
# ---------------------------------------------------------------------------
set -euo pipefail

# --- Path to the training script -------------------------------------------
SCRIPT="src/shortcut_mitigation/experiments/11_do_spur_l1_and_core_l1_act_on_the_same_neurons.py"

# --- Required arguments ----------------------------------------------------
DATA_PATH_ORG="data/processed/org_images"
DATA_PATH_MASKS_SPUR="data/processed/spur_pos_masks"
DATA_PATH_MASKS_CORE="data/processed/core_pos_masks"

# --- Optional arguments ----------------------------------------------------
CONFIG_FILE="configs/resnet50.yaml"
ALPHA=1.0
BETA=1.0
SAMPLES_PER_CLASS=250
SAVE_PATH="models/SCORE/"
SEED=5555
BATCH_SIZE_FINE_TUNING=64
EPOCHS_TOTAL=45
EPOCHS_REGULARIZATION=20
LR=1e-3
BEST_WGA=0.55
NUM_WORKERS=4

python "$SCRIPT" \
    --config_file "$CONFIG_FILE" \
    --alpha "$ALPHA" \
    --beta "$BETA" \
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
    --num_workers "$NUM_WORKERS"