#!/usr/bin/env bash
# Run the pre-optimization MPS evaluation suite on an Apple Silicon Mac.
# This script measures existing behavior only; it makes no model-code changes.

set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash evaluation/run_mps_evaluation_suite.sh \
    --model-path /path/to/hart-0.7b-1024px/llm \
    --text-model-path /path/to/Qwen2-VL-1.5B-Instruct

Options:
  --model-path PATH       HART checkpoint's llm directory (required).
  --text-model-path PATH  Qwen2-VL-1.5B-Instruct directory (required).
  --output-root PATH      Parent directory for results (default: evaluation-results).
  --warmup N              Profile warm-up generations (default: 2).
  --trials N              Timed generations per profile (default: 10).
  --python PATH           Python executable (default: python3, or $PYTHON_BIN).
  -h, --help              Show this help.

The suite writes one timestamped directory containing environment metadata,
smoke manifests/images, synchronized profiles, and an FP16-vs-FP32 image
regression report. It intentionally unsets PYTORCH_ENABLE_MPS_FALLBACK so
unsupported PyTorch operations cannot silently execute on CPU.
EOF
}

MODEL_PATH=""
TEXT_MODEL_PATH=""
OUTPUT_ROOT="evaluation-results"
WARMUP=2
TRIALS=10
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH=${2:?missing value for --model-path}; shift 2 ;;
    --text-model-path) TEXT_MODEL_PATH=${2:?missing value for --text-model-path}; shift 2 ;;
    --output-root) OUTPUT_ROOT=${2:?missing value for --output-root}; shift 2 ;;
    --warmup) WARMUP=${2:?missing value for --warmup}; shift 2 ;;
    --trials) TRIALS=${2:?missing value for --trials}; shift 2 ;;
    --python) PYTHON_BIN=${2:?missing value for --python}; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$MODEL_PATH" && -n "$TEXT_MODEL_PATH" ]] || { usage >&2; exit 2; }
[[ "$WARMUP" =~ ^[0-9]+$ && "$TRIALS" =~ ^[1-9][0-9]*$ ]] || {
  echo "--warmup must be non-negative and --trials must be positive integers." >&2
  exit 2
}

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"
command -v "$PYTHON_BIN" >/dev/null || { echo "Python executable not found: $PYTHON_BIN" >&2; exit 1; }
[[ -d "$MODEL_PATH" ]] || { echo "HART model path does not exist: $MODEL_PATH" >&2; exit 1; }
[[ -d "$TEXT_MODEL_PATH" ]] || { echo "Text model path does not exist: $TEXT_MODEL_PATH" >&2; exit 1; }

ORIGINAL_MPS_FALLBACK=${PYTORCH_ENABLE_MPS_FALLBACK-}
unset PYTORCH_ENABLE_MPS_FALLBACK
"$PYTHON_BIN" - <<'PY'
import torch
if not torch.backends.mps.is_available():
    raise SystemExit("MPS is unavailable. Run this suite on an Apple Silicon Mac with MPS-enabled PyTorch.")
print(f"PyTorch {torch.__version__}; MPS available: {torch.backends.mps.is_available()}")
PY

mkdir -p "$OUTPUT_ROOT"
RUN_ID="mps-preoptimization-$(date +%Y%m%d-%H%M%S)"
OUTPUT_DIR="$(cd "$OUTPUT_ROOT" && pwd)/$RUN_ID"
mkdir -p "$OUTPUT_DIR/metadata" "$OUTPUT_DIR/smoke" "$OUTPUT_DIR/profiles" "$OUTPUT_DIR/comparisons"

cleanup() {
  local status=$?
  if [[ $status -ne 0 ]]; then
    echo "Suite stopped with status $status. Partial results are in: $OUTPUT_DIR" >&2
  fi
  exit "$status"
}
trap cleanup EXIT

git rev-parse HEAD > "$OUTPUT_DIR/metadata/git-commit.txt"
git status --short > "$OUTPUT_DIR/metadata/git-status.txt"
git diff --stat > "$OUTPUT_DIR/metadata/git-diff-stat.txt"
printf '%s\n' "$ORIGINAL_MPS_FALLBACK" > "$OUTPUT_DIR/metadata/original-pytorch-enable-mps-fallback.txt"
{
  echo "PYTORCH_ENABLE_MPS_FALLBACK was unset by this suite."
  echo "Repository: $REPO_ROOT"
  echo "Model path: $MODEL_PATH"
  echo "Text model path: $TEXT_MODEL_PATH"
  echo "Warmup: $WARMUP"
  echo "Trials: $TRIALS"
} > "$OUTPUT_DIR/metadata/run-configuration.txt"
sw_vers > "$OUTPUT_DIR/metadata/macos-version.txt"
system_profiler SPHardwareDataType SPDisplaysDataType > "$OUTPUT_DIR/metadata/mac-hardware.txt"
"$PYTHON_BIN" - <<'PY' > "$OUTPUT_DIR/metadata/python-packages.txt"
import platform
import sys
import torch
import transformers
print(f"Python: {sys.version}")
print(f"Platform: {platform.platform()}")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"MPS built: {torch.backends.mps.is_built()}")
print(f"MPS available: {torch.backends.mps.is_available()}")
PY

validate_manifest() {
  local manifest=$1
  local precision=$2
  local expected_ema=$3
  "$PYTHON_BIN" - "$manifest" "$precision" "$expected_ema" <<'PY'
import json
import sys

manifest_path, precision, expected_ema = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    manifest = json.load(handle)
assert manifest["device"] == "mps", manifest["device"]
assert manifest["configuration"]["precision"] == precision
assert manifest["configuration"]["use_ema"] == (expected_ema == "true")
assert manifest["deterministic_within_backend"], "same-backend generation was not deterministic"
assert manifest["samples"], "manifest contains no samples"
for sample in manifest["samples"]:
    assert sample["checks"]["finite"], f"non-finite image: {sample['id']}"
    assert sample["checks"]["height"] == 1024 and sample["checks"]["width"] == 1024
    assert sample["fallback_events"], f"fallback instrumentation missing: {sample['id']}"
print(f"Validated {len(manifest['samples'])} samples: {manifest_path}")
PY
}

run_configuration() {
  local name=$1
  local precision=$2
  local use_ema=$3
  local ema_arg=()
  if [[ "$use_ema" == "false" ]]; then
    ema_arg=(--no-use-ema)
  fi

  echo "=== $name: smoke test ==="
  "$PYTHON_BIN" -m evaluation.run_smoke \
    --device mps \
    --model-path "$MODEL_PATH" \
    --text-model-path "$TEXT_MODEL_PATH" \
    --precision "$precision" \
    --repeat 2 \
    "${ema_arg[@]}" \
    --output-dir "$OUTPUT_DIR/smoke/$name"
  validate_manifest "$OUTPUT_DIR/smoke/$name/manifest.json" "$precision" "$use_ema"

  echo "=== $name: synchronized profile ==="
  "$PYTHON_BIN" -m evaluation.profile_mps \
    --model-path "$MODEL_PATH" \
    --text-model-path "$TEXT_MODEL_PATH" \
    --precision "$precision" \
    --warmup "$WARMUP" \
    --trials "$TRIALS" \
    "${ema_arg[@]}" \
    --output "$OUTPUT_DIR/profiles/$name.json"
}

# Establish the current non-EMA behavior, then compare EMA and precision while
# holding every other generation parameter constant.
run_configuration "fp16-noema" "float16" "false"
run_configuration "fp16-ema" "float16" "true"
run_configuration "fp32-ema" "float32" "true"

"$PYTHON_BIN" -m evaluation.compare_runs \
  --reference "$OUTPUT_DIR/smoke/fp32-ema/manifest.json" \
  --candidate "$OUTPUT_DIR/smoke/fp16-ema/manifest.json" \
  --output "$OUTPUT_DIR/comparisons/fp16-vs-fp32-ema.json"

"$PYTHON_BIN" - "$OUTPUT_DIR" <<'PY' > "$OUTPUT_DIR/summary.md"
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("# MPS pre-optimization evaluation summary\n")
for name in ("fp16-noema", "fp16-ema", "fp32-ema"):
    with (root / "profiles" / f"{name}.json").open() as handle:
        profile = json.load(handle)
    metrics = profile["summary_seconds"]
    final_memory = profile["trials"][-1]["mps_memory"]
    print(f"## {name}")
    print(f"- Median end-to-end: {metrics['end_to_end']['median']:.3f} s")
    print(f"- Median generation: {metrics['generation']['median']:.3f} s")
    print(f"- P95 end-to-end: {metrics['end_to_end']['p95']:.3f} s")
    print(f"- Median CPU area fallback: {metrics['cpu_area_fallback']['median']:.3f} s")
    print(f"- Fallback / generation: {100 * metrics['cpu_area_fallback']['median'] / metrics['generation']['median']:.1f}%")
    print(f"- MPS driver allocation: {final_memory['driver_allocated_bytes'] / 2**30:.2f} GiB\n")
print("FP16-vs-FP32 image regression metrics are in `comparisons/fp16-vs-fp32-ema.json`.")
PY

echo
echo "Suite completed successfully. Results: $OUTPUT_DIR"
echo "Read: $OUTPUT_DIR/summary.md"
