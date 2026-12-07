#!/bin/bash
set -euo pipefail

# =====================================================================
# BluePixel 4-step inference — Mode 1: Full-resident single card (H20 / P800)
#
# Holds transformer, VAE (fp32), and Qwen3-8B text encoder (bf16) in device
# memory without offload or tiling by default.
#
# NVIDIA H20 (CUDA):
#   MODEL_DIR=/path/to/BluePixel-Turbo bash run_infer.sh
#   MODEL_DIR=/path/to/BluePixel-Turbo TRANSFORMER_DTYPE=bf16 bash run_infer.sh
#
# Kunlunxin P800 (XPU CUDA-compatibility layer):
#   PLATFORM=p800 XPU_ID=0 MODEL_DIR=/path/to/BluePixel-Turbo bash run_infer.sh
#   PLATFORM=p800 XPU_ID=0 TRANSFORMER_DTYPE=bf16 MODEL_DIR=/path/to/BluePixel-Turbo bash run_infer.sh
#
# For low-VRAM NVIDIA GPUs (12GB-24GB, INT8 DiT + fp8mixed TE + tiling + offload),
# use: bash run_infer_low_vram.sh
# =====================================================================

MODEL_DIR="${MODEL_DIR:-/path/to/BluePixel-Turbo}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-}"
TEXT_ENCODER_PATH="${TEXT_ENCODER_PATH:-}"

JSONL="${JSONL:-assets/test_examples.jsonl}"
OUT_DIR="${OUT_DIR:-./output/infer}"

PLATFORM="${PLATFORM:-auto}" # auto | cuda | p800
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES="${XPU_ID:-0}"
fi
DEVICE="${DEVICE:-cuda}"

BUCKET_AREA="${BUCKET_AREA:-16777216}"
BUCKET_MULTIPLE="${BUCKET_MULTIPLE:-64}"
STEPS="${STEPS:-4}"
CPS_ETA="${CPS_ETA:-0.9}"
SEED="${SEED:-42}"
SEEDS="${SEEDS:-}"
MU_MODE="${MU_MODE:-training}"
DTYPE="${DTYPE:-bf16}"
TRANSFORMER_DTYPE="${TRANSFORMER_DTYPE:-auto}" # auto (fp32) | fp32 | bf16
INT8_COMPUTE_DTYPE="${INT8_COMPUTE_DTYPE:-bf16}"
VAE_TILING="${VAE_TILING:-0}"
OFFLOAD="${OFFLOAD:-0}"
START_IDX="${START_IDX:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-}"
LIMIT="${LIMIT:-}"
INSTRUCTION_FIELD="${INSTRUCTION_FIELD:-edit_prompt}"
IMAGE_FIELD="${IMAGE_FIELD:-image_name}"

# Detect / configure Kunlunxin P800 XPU CUDA-compatibility runtime
IS_P800=0
if [ "${PLATFORM}" = "p800" ] || [ "${PLATFORM}" = "xpu" ]; then
    IS_P800=1
elif [ "${PLATFORM}" = "auto" ] && { [ -n "${XPU_ID:-}" ] || command -v xpu-smi >/dev/null 2>&1; }; then
    IS_P800=1
fi

if [ "${IS_P800}" = "1" ]; then
    export TF_ENABLE_ONEDNN_OPTS="${TF_ENABLE_ONEDNN_OPTS:-0}"
    export XPU_FORCE_SHARED_DEVICE_CONTEXT="${XPU_FORCE_SHARED_DEVICE_CONTEXT:-1}"
    export XMLIR_CUDNN_ENABLED="${XMLIR_CUDNN_ENABLED:-true}"
    export XMLIR_DIST_SINGLETON_STREAM="${XMLIR_DIST_SINGLETON_STREAM:-true}"
    export DISABLE_CAST_CACHE="${DISABLE_CAST_CACHE:-true}"
    export XMLIR_ENABLE_FAST_FC="${XMLIR_ENABLE_FAST_FC:-true}"
    export XDNN_USE_FAST_SWISH="${XDNN_USE_FAST_SWISH:-true}"
    export XDNN_USE_FAST_GELU="${XDNN_USE_FAST_GELU:-1}"
    export XPUAPI_SDNN_BF16_ROUND_MODE="${XPUAPI_SDNN_BF16_ROUND_MODE:-3}"
    export XPU_PCIE_SPEED_MODE="${XPU_PCIE_SPEED_MODE:-1}"
fi

echo "===== BluePixel inference (Full-Resident Single Card) ====="
echo "PLATFORM          : $([ "${IS_P800}" = "1" ] && echo "p800 (XPU CUDA-compat)" || echo "cuda (NVIDIA)")"
echo "MODEL_DIR         : ${MODEL_DIR}"
echo "BASE_MODEL_DIR    : ${BASE_MODEL_DIR:-<same as MODEL_DIR>}"
echo "TEXT_ENCODER_PATH : ${TEXT_ENCODER_PATH:-<base_model/text_encoder>}"
echo "JSONL             : ${JSONL}"
echo "OUT_DIR           : ${OUT_DIR}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "BUCKET_AREA       : ${BUCKET_AREA} (multiple=${BUCKET_MULTIPLE})"
echo "STEPS / ETA       : ${STEPS} / ${CPS_ETA}"
echo "MU_MODE           : ${MU_MODE}"
echo "TRANSFORMER_DTYPE : ${TRANSFORMER_DTYPE}"
echo "VAE_TILING/OFFLOAD: ${VAE_TILING} / ${OFFLOAD}"
echo "==========================================================="

ARGS=(
    --model-dir "${MODEL_DIR}"
    --jsonl "${JSONL}"
    --out-dir "${OUT_DIR}"
    --device "${DEVICE}"
    --bucket-area "${BUCKET_AREA}"
    --bucket-multiple "${BUCKET_MULTIPLE}"
    --steps "${STEPS}"
    --cps-eta "${CPS_ETA}"
    --seed "${SEED}"
    --mu-mode "${MU_MODE}"
    --dtype "${DTYPE}"
    --transformer-dtype "${TRANSFORMER_DTYPE}"
    --int8-compute-dtype "${INT8_COMPUTE_DTYPE}"
    --instruction-field "${INSTRUCTION_FIELD}"
    --image-field "${IMAGE_FIELD}"
    --start-idx "${START_IDX}"
)

[ -n "${BASE_MODEL_DIR}" ] && ARGS+=(--base-model-dir "${BASE_MODEL_DIR}")
[ -n "${TEXT_ENCODER_PATH}" ] && ARGS+=(--text-encoder-path "${TEXT_ENCODER_PATH}")
[ -n "${SEEDS}" ] && ARGS+=(--seeds "${SEEDS}")
[ -n "${NUM_SAMPLES}" ] && ARGS+=(--num-samples "${NUM_SAMPLES}")
[ -n "${LIMIT}" ] && ARGS+=(--limit "${LIMIT}")
[ "${VAE_TILING}" = "1" ] && ARGS+=(--vae-tiling)
[ "${OFFLOAD}" = "1" ] && ARGS+=(--offload)

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} python vins_infer.py "${ARGS[@]}"

echo ""
echo "Done. Output: ${OUT_DIR}"
