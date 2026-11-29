#!/usr/bin/env bash
# Download MJHQ metadata only, build a balanced prompt manifest, and profile MPS.

set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash evaluation/run_mjhq_performance_evaluation.sh \
    --model-path /path/to/hart-0.7b-1024px/llm \
    --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
    --dataset-dir /shared/MJHQ-30K-metadata \
    --output-dir evaluation-results/mjhq-performance

Downloads only MJHQ meta_data.json; it never downloads mjhq30k_imgs.zip.

Options:
  --model-path PATH       HART checkpoint llm directory (required).
  --text-model-path PATH  Qwen text-model directory (required).
  --dataset-dir PATH      Persistent cache for Hugging Face metadata (required).
  --output-dir PATH       Empty/new result directory (required).
  --per-category N        MJHQ prompts per category (default: 10).
  --batch-sizes LIST      Comma-separated batch sizes (default: 1,2,4,8).
  --warmup N              Warm-up generations per matrix cell (default: 2).
  --trials N              Timed generations per matrix cell (default: 10).
  --python PATH           Python executable (default: python3 or $PYTHON_BIN).
  -h, --help              Show this help.
EOF
}

MODEL_PATH=""
TEXT_MODEL_PATH=""
DATASET_DIR=""
OUTPUT_DIR=""
PER_CATEGORY=10
BATCH_SIZES="1,2,4,8"
WARMUP=2
TRIALS=10
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH=${2:?missing value}; shift 2 ;;
    --text-model-path) TEXT_MODEL_PATH=${2:?missing value}; shift 2 ;;
    --dataset-dir) DATASET_DIR=${2:?missing value}; shift 2 ;;
    --output-dir) OUTPUT_DIR=${2:?missing value}; shift 2 ;;
    --per-category) PER_CATEGORY=${2:?missing value}; shift 2 ;;
    --batch-sizes) BATCH_SIZES=${2:?missing value}; shift 2 ;;
    --warmup) WARMUP=${2:?missing value}; shift 2 ;;
    --trials) TRIALS=${2:?missing value}; shift 2 ;;
    --python) PYTHON_BIN=${2:?missing value}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$MODEL_PATH" && -n "$TEXT_MODEL_PATH" && -n "$DATASET_DIR" && -n "$OUTPUT_DIR" ]] || {
  usage >&2; exit 2;
}
[[ ! -e "$OUTPUT_DIR" || -z "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" ]] || {
  echo "Output directory must be empty or absent: $OUTPUT_DIR" >&2; exit 2;
}

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"
command -v "$PYTHON_BIN" >/dev/null || { echo "Python executable not found: $PYTHON_BIN" >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "HART model path does not exist: $MODEL_PATH" >&2; exit 1; }
[[ -d "$TEXT_MODEL_PATH" ]] || { echo "Text model path does not exist: $TEXT_MODEL_PATH" >&2; exit 1; }

case "${PYTORCH_ENABLE_MPS_FALLBACK:-}" in
  ""|0|false|FALSE|False) ;;
  *)
    echo "Unset PYTORCH_ENABLE_MPS_FALLBACK before benchmarking; silent CPU fallback invalidates MPS results." >&2
    exit 1
    ;;
esac

mkdir -p "$OUTPUT_DIR"
MANIFEST="$OUTPUT_DIR/mjhq-performance-prompts.jsonl"

"$PYTHON_BIN" -m evaluation.mjhq_subset \
  --download-dir "$DATASET_DIR" \
  --per-category "$PER_CATEGORY" \
  --seed 1 \
  --output "$MANIFEST"

"$PYTHON_BIN" -m evaluation.profile_mps_matrix \
  --model-path "$MODEL_PATH" \
  --text-model-path "$TEXT_MODEL_PATH" \
  --prompts "$MANIFEST" \
  --prompt-schedule cycle \
  --precisions float16 \
  --ema-modes no-ema,ema \
  --batch-sizes "$BATCH_SIZES" \
  --warmup "$WARMUP" \
  --trials "$TRIALS" \
  --output-dir "$OUTPUT_DIR/matrix"

echo "MJHQ performance evaluation completed: $OUTPUT_DIR"
