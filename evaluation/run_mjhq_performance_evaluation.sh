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
  --dataset-dir PATH      Persistent cache for MJHQ metadata (required unless --prompts is given).
  --output-dir PATH       Empty/new result directory (required).
  --prompts PATH          Existing MJHQ JSONL manifest; bypass metadata download/selection.
  --clip                  Report mean CLIP image/prompt cosine on the timed images.
  --fid                   Report generation FID against references for the timed IDs.
  --reference-dir PATH    Extracted MJHQ JPEGs/PNGs named by ID (required for --fid).
  --clip-model PATH       CLIP checkpoint (default: checkpoints/clip-vit-base-patch32).
  --per-category N        MJHQ prompts per category (default: 10).
  --batch-sizes LIST      Comma-separated batch sizes (default: 1 with optimized, otherwise 1,2).
  --ema-modes LIST        no-ema (default), ema, or both comma-separated.
  --optimized             Run only optimized HART on MPS (batch 1, FP16, non-EMA).
  --model-modes LIST      baseline, finalist, or optimized. Default: baseline,finalist.
                          Use baseline,optimized to time both on the same prompts.
  --warmup N              Warm-up generations per matrix cell (default: 2).
  --trials N              Timed batches per configuration (default: 10).
  --profile               Record stage and fallback timings during each generation.
  --python PATH           Python executable (default: $PYTHON_BIN, then .venv/bin/python, then python3).
  -h, --help              Show this help.
EOF
}

MODEL_PATH=""
TEXT_MODEL_PATH=""
DATASET_DIR=""
OUTPUT_DIR=""
PROMPTS=""
CLIP_MODEL="checkpoints/clip-vit-base-patch32"
MATRIX_ARGS=()
PER_CATEGORY=10
BATCH_SIZES=""
EMA_MODES="no-ema"
MODEL_MODES=""
OPTIMIZED=0
WARMUP=2
TRIALS=10
PYTHON_BIN="${PYTHON_BIN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH=${2:?missing value}; shift 2 ;;
    --text-model-path) TEXT_MODEL_PATH=${2:?missing value}; shift 2 ;;
    --dataset-dir) DATASET_DIR=${2:?missing value}; shift 2 ;;
    --output-dir) OUTPUT_DIR=${2:?missing value}; shift 2 ;;
    --prompts) PROMPTS=${2:?missing value}; shift 2 ;;
    --clip|--fid|--profile) MATRIX_ARGS+=("$1"); shift ;;
    --reference-dir) MATRIX_ARGS+=("$1" "${2:?missing value}"); shift 2 ;;
    --clip-model) CLIP_MODEL=${2:?missing value}; shift 2 ;;
    --per-category) PER_CATEGORY=${2:?missing value}; shift 2 ;;
    --ema-modes) EMA_MODES=${2:?missing value}; shift 2 ;;
    --optimized) OPTIMIZED=1; shift ;;
    --model-modes) MODEL_MODES=${2:?missing value}; shift 2 ;;
    --batch-sizes) BATCH_SIZES=${2:?missing value}; shift 2 ;;
    --warmup) WARMUP=${2:?missing value}; shift 2 ;;
    --trials) TRIALS=${2:?missing value}; shift 2 ;;
    --python) PYTHON_BIN=${2:?missing value}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if (( OPTIMIZED )); then
  if [[ -n "$MODEL_MODES" ]]; then
    echo "Choose either --optimized or --model-modes." >&2
    exit 2
  fi
  MODEL_MODES=optimized
fi
MODEL_MODES=${MODEL_MODES:-baseline,finalist}
case ",${MODEL_MODES//[[:space:]]/}," in
  *,optimized,*)
    BATCH_SIZES=${BATCH_SIZES:-1}
    if [[ "${BATCH_SIZES//[[:space:]]/}" != 1 || "${EMA_MODES//[[:space:]]/}" != no-ema ]]; then
      echo "Optimized inference requires --batch-sizes 1 and --ema-modes no-ema." >&2
      exit 2
    fi
    ;;
  *) BATCH_SIZES=${BATCH_SIZES:-1,2} ;;
esac

[[ -n "$MODEL_PATH" && -n "$TEXT_MODEL_PATH" && ( -n "$DATASET_DIR" || -n "$PROMPTS" ) && -n "$OUTPUT_DIR" ]] || {
  usage >&2; exit 2;
}
REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"
[[ ! -e "$OUTPUT_DIR" || -z "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" ]] || {
  echo "Output directory must be empty or absent: $OUTPUT_DIR" >&2; exit 2;
}

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON_BIN=.venv/bin/python; else PYTHON_BIN=python3; fi
fi
command -v "$PYTHON_BIN" >/dev/null || { echo "Python executable not found: $PYTHON_BIN" >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "HART model path does not exist: $MODEL_PATH" >&2; exit 1; }
[[ -d "$TEXT_MODEL_PATH" ]] || { echo "Text model path does not exist: $TEXT_MODEL_PATH" >&2; exit 1; }

if [[ ",${EMA_MODES//[[:space:]]/}," == *,ema,* && ! -f "$MODEL_PATH/ema_model.bin" ]]; then
  echo "EMA requested but $MODEL_PATH/ema_model.bin is missing. Use --ema-modes no-ema." >&2
  exit 2
fi

case "${PYTORCH_ENABLE_MPS_FALLBACK:-}" in
  ""|0|false|FALSE|False) ;;
  *)
    echo "Unset PYTORCH_ENABLE_MPS_FALLBACK before benchmarking; silent CPU fallback invalidates MPS results." >&2
    exit 1
    ;;
esac

mkdir -p "$OUTPUT_DIR"
MANIFEST="$OUTPUT_DIR/mjhq-performance-prompts.jsonl"

if [[ -n "$PROMPTS" ]]; then
  cp "$PROMPTS" "$MANIFEST"
else
  "$PYTHON_BIN" -m evaluation.mjhq_subset \
    --download-dir "$DATASET_DIR" \
    --per-category "$PER_CATEGORY" \
    --seed 1 \
    --output "$MANIFEST"
fi

MATRIX_ARGS+=(--clip-model "$CLIP_MODEL")

"$PYTHON_BIN" -m evaluation.profile_mps_matrix \
  --model-path "$MODEL_PATH" \
  --text-model-path "$TEXT_MODEL_PATH" \
  --prompts "$MANIFEST" \
  --prompt-schedule cycle \
  --precisions float16 \
  --ema-modes "$EMA_MODES" \
  --model-modes "$MODEL_MODES" \
  --batch-sizes "$BATCH_SIZES" \
  --warmup "$WARMUP" \
  --trials "$TRIALS" \
  "${MATRIX_ARGS[@]}" \
  --output-dir "$OUTPUT_DIR/matrix"

echo "MJHQ performance evaluation completed: $OUTPUT_DIR"
