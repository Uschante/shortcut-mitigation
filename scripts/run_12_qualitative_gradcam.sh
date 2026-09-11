#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_12_qualitative_gradcam.sh
#
# Compare block_3 Grad-CAM maps for the ERM ResNet50 baseline, original SCORE,
# and Selective SCORE (tau=0.20) on shortcut-conflicting ISIC test samples.
# Produces both ground-truth-targeted and predicted-class-targeted figures.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT="src/shortcut_mitigation/experiments/analysis/qualitative_gradcam.py"

# Repository inputs
CONFIG_FILE="configs/resnet50.yaml"
DATA_DIR="data/raw/isic"
BASELINE_CHECKPOINT="models/isic_resnet50_a1_in1k_lr0.001_balance-none.pt"
SCORE_CHECKPOINT="models/SCORE/09_what_score_suppresses.pt"
SELECTIVE_SCORE_CHECKPOINT="models/SCORE/10_preference_threshold_sweep_0.2_threshold.pt"

# Analysis settings. The Python script refuses to overwrite this directory.
OUTPUT_DIR="outputs/qualitative_gradcam"
BATCH_SIZE=64
NUM_WORKERS=4
SEED=5555
OVERLAY_IMAGE_WEIGHT=0.55

python "$SCRIPT" \
    --config-file "$CONFIG_FILE" \
    --data-dir "$DATA_DIR" \
    --baseline-checkpoint "$BASELINE_CHECKPOINT" \
    --score-checkpoint "$SCORE_CHECKPOINT" \
    --selective-score-checkpoint "$SELECTIVE_SCORE_CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --seed "$SEED" \
    --overlay-image-weight "$OVERLAY_IMAGE_WEIGHT"
