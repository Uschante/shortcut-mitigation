#!/bin/bash

# Script to run spurious correlation detection pipeline
# This script runs Step 1: Spurious Correlation Detection
#
# Usage: ./scripts/run_spurious_detection.sh [config_file] [split] [layer_name] [n_ref_start] [save_dir]
#   config_file: Path to config file (default: configs/resnet50_timm.yaml)
#   split: Dataset split to use (default: train)
#   layer_name: Layer name for feature computation (default: fc)
#               Options: fc, block_3, block_2, block_1
#   n_ref_start: Start index for reference images (default: 0)
#   save_dir: Directory to save output masks (required for Step 3)

# Default configuration
CONFIG_FILE="${1:-configs/resnet50.yaml}"
SPLIT="${2:-train}"
LAYER_NAME="${3:-fc}"
N_REF_START="${4:-0}"
SAVE_DIR="${5:-}"

# Valid layer name options
VALID_LAYERS=("fc" "block_3" "block_2" "block_1")

# Validate layer_name
if [[ ! " ${VALID_LAYERS[@]} " =~ " ${LAYER_NAME} " ]]; then
    echo "Error: Invalid layer_name '$LAYER_NAME'"
    echo "Valid options are: ${VALID_LAYERS[*]}"
    exit 1
fi

echo "=========================================="
echo "Running Spurious Correlation Detection"
echo "=========================================="
echo "Config file: $CONFIG_FILE"
echo "Split: $SPLIT"
echo "Layer name: $LAYER_NAME"
echo "N ref start: $N_REF_START"
echo "Save dir: $SAVE_DIR"
echo ""

# Step 1: Run concept relevance propagation
echo "Step 1/3: Running concept relevance propagation..."
python src/shortcut_mitigation/spurious_detection/run_crp.py --config_file "$CONFIG_FILE"

if [ $? -ne 0 ]; then
    echo "Error: Concept relevance propagation failed"
    exit 1
fi

echo "=========================================="

# Step 2: Compute latent features
echo "Step 2/3: Computing latent features..."
python src/shortcut_mitigation/spurious_detection/compute_latent_features.py \
    --config_file "$CONFIG_FILE" \
    --split "$SPLIT" \
    --layer_name "$LAYER_NAME"

if [ $? -ne 0 ]; then
    echo "Error: Latent feature computation failed"
    exit 1
fi

echo "=========================================="

# Step 3: Visualize 100 LRP masks
if [ -z "$SAVE_DIR" ]; then
    echo "Warning: SAVE_DIR not provided. Skipping Step 3 (LRP mask extraction)."
    echo "To run Step 3, provide save_dir as the 5th argument."
else
    echo "Step 3/3: Extracting LRP masks..."
    python src/shortcut_mitigation/spurious_detection/extract_lrp_masks.py \
        --n_ref_start "$N_REF_START" \
        --save_dir "$SAVE_DIR"
    
    if [ $? -ne 0 ]; then
        echo "Error: LRP mask extraction failed"
        exit 1
    fi
fi

echo "=========================================="