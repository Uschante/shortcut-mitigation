#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_03_isic_added_core_reg_term_l1_and_l2.sh
#
# Launcher for the ISIC SCORE training script (CE + LRP block3 penalty on
# spurious- and core-positive masks).
#
# In this experiment, first `penalty_epochs` epochs the shortcut features learning is penalized. 
# After that, next `encourage_epochs` epochs the core features learning is encouraged 
# via both -L1-term and +L2-term to avoid the explosion in the value
# ---------------------------------------------------------------------------
set -euo pipefail

# --- Path to the training script -------------------------------------------
SCRIPT="src/shortcut_mitigation/experiments/03_isic_added_core_reg_term_l1_and_l2.py"

# --- Required arguments ----------------------------------------------------
SPUR_POS_SAMPLES_ORIG="outputs/spur_pos/org"
SPUR_POS_SAMPLES_MASKS="outputs/spur_pos/spu_masks"
CORE_POS_SAMPLES_ORIG="outputs/core_pos/org"
CORE_POS_SAMPLES_MASKS="outputs/core_pos/core_masks"

# --- Optional arguments (defaults shown match the python argparse defaults) -
CONFIG_FILE="configs/resnet50.yaml"
ALPHA=1.0
BETA=1.0
SAMPLES_PER_CLASS=250
SPUR_POSITIVE=20
CORE_POSITIVE=60
SAVE_PATH="models/SCORE/"
SEED=5555
SPUR_POS_BATCH_SIZE=50
CORE_POS_BATCH_SIZE=60
FINE_TUNING_BATCH_SIZE=64
EPOCHS=55
PENALTY_EPOCHS=20
ENCOURAGE_EPOCHS=25
LR=1e-3
BEST_WGA=0.65
NUM_WORKERS=4

# --- (Optional) activate a virtual environment ------------------------------
# source /path/to/venv/bin/activate

python "$SCRIPT" \
    --config_file "$CONFIG_FILE" \
    --alpha "$ALPHA" \
    --beta "$BETA" \
    --samples_per_class "$SAMPLES_PER_CLASS" \
    --spur_positive "$SPUR_POSITIVE" \
    --core_positive "$CORE_POSITIVE" \
    --save_path "$SAVE_PATH" \
    --seed "$SEED" \
    --spur_pos_samples_orig "$SPUR_POS_SAMPLES_ORIG" \
    --spur_pos_samples_masks "$SPUR_POS_SAMPLES_MASKS" \
    --core_pos_samples_orig "$CORE_POS_SAMPLES_ORIG" \
    --core_pos_samples_masks "$CORE_POS_SAMPLES_MASKS" \
    --spur_pos_batch_size "$SPUR_POS_BATCH_SIZE" \
    --core_pos_batch_size "$CORE_POS_BATCH_SIZE" \
    --fine_tuning_batch_size "$FINE_TUNING_BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --penalty_epochs "$PENALTY_EPOCHS" \
    --encourage_epochs "$ENCOURAGE_EPOCHS" \
    --lr "$LR" \
    --best_wga "$BEST_WGA" \
    --num_workers "$NUM_WORKERS"