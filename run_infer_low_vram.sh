#!/bin/bash
set -euo pipefail

# =====================================================================
# BluePixel 4-step inference — Mode 2: Low-VRAM NVIDIA GPU
#
# Uses:
#   - Quantized DiT: BluePixel-Turbo-INT8 (Triton W8A16 kernel on CUDA)
#   - Quantized Qwen3-8B Text Encoder: qwen_3_8b_fp8mixed.safetensors
#   - VAE Tiling (tile_min=1024, tile_stride=896)
#   - CPU/GPU Offload (stage offload + optional sequential TE/DiT offload)
#
# Usage (16GB NVIDIA GPU default):
#   MODEL_DIR=/path/to/BluePixel-Turbo-INT8 \
#   BASE_MODEL_DIR=/path/to/BluePixel-Turbo \
#   TEXT_ENCODER_PATH=/path/to/qwen_3_8b_fp8mixed.safetensors \
#   bash run_infer_low_vram.sh
#
# Tighter VRAM (<=12GB GPU): set TRANSFORMER_RESIDENT=0 (or TRANSFORMER_SEQ_OFFLOAD=1)
# =====================================================================

MODEL_DIR="${MODEL_DIR:-/path/to/BluePixel-Turbo-INT8}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-/path/to/BluePixel-Turbo}"
TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-/path/to/qwen_3_8b_fp8mixed.safetensors}"

JSONL="${JSONL:-assets/test_examples.jsonl}"
OUT_DIR="${OUT_DIR:-./output/infer_low_vram}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BUCKET_AREA="${BUCKET_AREA:-16777216}"
BUCKET_MULTIPLE="${BUCKET_MULTIPLE:-64}"
STEPS="${STEPS:-4}"
CPS_ETA="${CPS_ETA:-0.9}"
SEED="${SEED:-42}"
SEEDS="${SEEDS:-}"
MU_MODE="${MU_MODE:-training}"
DTYPE="${DTYPE:-bf16}"
INT8_COMPUTE_DTYPE="${INT8_COMPUTE_DTYPE:-bf16}"

# Memory optimization options (tiling + offload)
VAE_TILING="${VAE_TILING:-1}"
VAE_TILE_MIN="${VAE_TILE_MIN:-1024}"
VAE_TILE_STRIDE="${VAE_TILE_STRIDE:-896}"
OFFLOAD="${OFFLOAD:-1}"
TE_SEQ_OFFLOAD="${TE_SEQ_OFFLOAD:-1}"
TRANSFORMER_RESIDENT="${TRANSFORMER_RESIDENT:-1}"
TRANSFORMER_SEQ_OFFLOAD="${TRANSFORMER_SEQ_OFFLOAD:-0}"

START_IDX="${START_IDX:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-}"
LIMIT="${LIMIT:-}"
INSTRUCTION_FIELD="${INSTRUCTION_FIELD:-edit_prompt}"
IMAGE_FIELD="${IMAGE_FIELD:-image_name}"

export TOKENIZERS_PARALLELISM=false

echo "===== BluePixel inference (Low-VRAM NVIDIA Quantized) ====="
echo "MODEL_DIR             : ${MODEL_DIR}"
echo "BASE_MODEL_DIR        : ${BASE_MODEL_DIR}"
echo "TEXT_ENCODER_PATH     : ${TEXT_ENCODER_PATH}"
echo "JSONL                 : ${JSONL}"
echo "OUT_DIR               : ${OUT_DIR}"
echo "CUDA_VISIBLE_DEVICES  : ${CUDA_VISIBLE_DEVICES}"
echo "BUCKET_AREA           : ${BUCKET_AREA} (multiple=${BUCKET_MULTIPLE})"
echo "STEPS / ETA           : ${STEPS} / ${CPS_ETA}"
echo "MU_MODE               : ${MU_MODE}"
echo "INT8_COMPUTE_DTYPE    : ${INT8_COMPUTE_DTYPE}"
echo "VAE_TILING            : ${VAE_TILING} (tile=${VAE_TILE_MIN}/${VAE_TILE_STRIDE})"
echo "OFFLOAD               : ${OFFLOAD} (te_seq=${TE_SEQ_OFFLOAD}, dit_resident=${TRANSFORMER_RESIDENT}, dit_seq=${TRANSFORMER_SEQ_OFFLOAD})"
echo "==========================================================="

ARGS=(
    --model-dir "${MODEL_DIR}"
    --base-model-dir "${BASE_MODEL_DIR}"
    --jsonl "${JSONL}"
    --out-dir "${OUT_DIR}"
    --device cuda
    --bucket-area "${BUCKET_AREA}"
    --bucket-multiple "${BUCKET_MULTIPLE}"
    --steps "${STEPS}"
    --cps-eta "${CPS_ETA}"
    --seed "${SEED}"
    --mu-mode "${MU_MODE}"
    --dtype "${DTYPE}"
    --int8-compute-dtype "${INT8_COMPUTE_DTYPE}"
    --vae-tile-min "${VAE_TILE_MIN}"
    --vae-tile-stride "${VAE_TILE_STRIDE}"
    --instruction-field "${INSTRUCTION_FIELD}"
    --image-field "${IMAGE_FIELD}"
    --start-idx "${START_IDX}"
)

[ -n "${TEXT_ENCODER_PATH}" ] && ARGS+=(--text-encoder-path "${TEXT_ENCODER_PATH}")
[ -n "${SEEDS}" ] && ARGS+=(--seeds "${SEEDS}")
[ -n "${NUM_SAMPLES}" ] && ARGS+=(--num-samples "${NUM_SAMPLES}")
[ -n "${LIMIT}" ] && ARGS+=(--limit "${LIMIT}")
[ "${VAE_TILING}" = "1" ] && ARGS+=(--vae-tiling)
if [ "${OFFLOAD}" = "1" ]; then
    ARGS+=(--offload)
    if [ "${TE_SEQ_OFFLOAD}" = "1" ]; then
        ARGS+=(--te-seq-offload)
    else
        ARGS+=(--no-te-seq-offload)
    fi
    if [ "${TRANSFORMER_RESIDENT}" = "1" ]; then
        ARGS+=(--transformer-resident)
    else
        ARGS+=(--no-transformer-resident)
    fi
    [ "${TRANSFORMER_SEQ_OFFLOAD}" = "1" ] && ARGS+=(--transformer-seq-offload)
fi

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} python vins_infer.py "${ARGS[@]}"

echo ""
echo "Done. Output: ${OUT_DIR}"
