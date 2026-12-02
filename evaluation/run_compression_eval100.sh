#!/usr/bin/env bash
# Evaluate the final compression configurations on the 100 held-out MJHQ prompts.

set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash evaluation/run_compression_eval100.sh --output-dir evaluation-results/compression-eval100-m3max

Runs each configuration in its own process on the same prompts and seeds, then
writes a paired comparison against dense (comparison.md / comparison.json).
Re-running with the same --output-dir skips configurations that already finished.
Keeps the Mac awake while it runs; keep it on AC power.

Configurations (dense always runs first, as the baseline):
  dense       FP16 HART + FP16 text encoder, no speed flags
  fast        dense weights + guidance truncation (last 3 scales, head),
              skip blocks 19,20,21,23 at scales >= 36, 4 diffusion-head steps,
              exact Metal fusions (fused-rope + fused RMSNorm)
  fast-small  fast + W4 g64 AWQ-clip HART + W4 g128 AWQ-clip text encoder (incl. embeddings)
  smallest    truncation only + W4 g128 AWQ-clip HART + W3 g128 AWQ-clip text encoder

Options:
  --output-dir PATH       Result directory (required).
  --configs LIST          Comma-separated subset (default: dense,fast,fast-small,smallest).
  --prompts PATH          Prompt manifest (default: evaluation/prompts/mjhq-eval100.jsonl).
  --limit N               Only the first N prompts (smoke test; default: all).
  --model-path PATH       HART llm directory (default: checkpoints/hart-0.7b-1024px/llm).
  --text-model-path PATH  Qwen directory (default: checkpoints/Qwen2-VL-1.5B-Instruct).
  --reference-dir PATH    MJHQ reference images named by ID, for FID (default: samples/mjhq-reference).
                          FID is skipped with a warning if the directory does not exist.
  --calibration PATH      HART calibration statistics (default: checkpoints/calibration/calib20.pt).
                          Created from evaluation/prompts/calib20.jsonl if missing.
  --python PATH           Python executable (default: $PYTHON_BIN, then .venv/bin/python, then python3).
  -h, --help              Show this help.
EOF
}

OUT=""
CONFIGS="dense,fast,fast-small,smallest"
PROMPTS="evaluation/prompts/mjhq-eval100.jsonl"
LIMIT=0
MODEL="checkpoints/hart-0.7b-1024px/llm"
TEXT_MODEL="checkpoints/Qwen2-VL-1.5B-Instruct"
REFS="samples/mjhq-reference"
CALIB="checkpoints/calibration/calib20.pt"
PY="${PYTHON_BIN:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) OUT="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --model-path) MODEL="$2"; shift 2 ;;
    --text-model-path) TEXT_MODEL="$2"; shift 2 ;;
    --reference-dir) REFS="$2"; shift 2 ;;
    --calibration) CALIB="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$OUT" ]] || { usage >&2; exit 2; }
cd "$(dirname "$0")/.."
if [[ -z "$PY" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
fi
mkdir -p "$OUT"
LOG="$OUT/run.log"
exec > >(tee -a "$LOG") 2>&1

# The four configurations. Flags shared by every configuration come from compression_eval defaults
# (release final KV, free the text encoder after encoding, clear the MPS cache between images).
FAST_FLAGS=(--cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36
            --diffusion-steps 4 --mps-experiment fused-rope --fused-rmsnorm)
config_args() {
  case "$1" in
    dense)      echo "--recipes dense" ;;
    fast)       echo "--recipes dense ${FAST_FLAGS[*]}" ;;
    fast-small) echo "--recipes w=4,g=64,awq_clip=1 ${FAST_FLAGS[*]} --text-quant w=4,g=128,awq=1,clip=1,emb=1" ;;
    smallest)   echo "--recipes w=4,g=128,awq_clip=1 --cfg-truncate-last 3 --cfg-truncate-head --text-quant w=3,g=128,awq=1,clip=1,emb=1" ;;
    *) echo "unknown configuration: $1" >&2; return 1 ;;
  esac
}

IFS=, read -r -a WANTED <<< "$CONFIGS"
for c in "${WANTED[@]}"; do config_args "$c" > /dev/null; done
# dense first: it is the baseline for pixel and paired-CLIP comparisons.
ORDER=(dense)
for c in "${WANTED[@]}"; do [[ "$c" == dense ]] || ORDER+=("$c"); done

caffeinate -dimsu -w $$ &

echo "=== $(date '+%Y-%m-%d %H:%M:%S') compression eval -> $OUT"
"$PY" - "$OUT/machine.json" "$CALIB" <<'EOF'
import json, platform, subprocess, sys, torch
def sh(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e: return f"unavailable ({e.__class__.__name__})"
info = {
    "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
    "model": sh("sysctl", "-n", "hw.model"),
    "memory_gib": int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30,
    "macos": platform.mac_ver()[0],
    "python": platform.python_version(),
    "torch": torch.__version__,
    "git_revision": sh("git", "rev-parse", "HEAD"),
    "git_dirty_files": [l.strip() for l in sh("git", "status", "--porcelain", "--untracked-files=no").splitlines() if l.strip()],
    "power": sh("pmset", "-g", "batt").splitlines()[0] if sh("pmset", "-g", "batt") else "",
}
json.dump(info, open(sys.argv[1], "w"), indent=1)
print(json.dumps(info, indent=1))
EOF
if ! pmset -g batt | head -1 | grep -q "AC Power"; then
  echo "WARNING: not on AC power; latency will not be comparable." >&2
fi

FID_ARGS=()
if [[ -d "$REFS" ]]; then
  FID_ARGS=(--fid --reference-dir "$REFS")
else
  echo "WARNING: $REFS not found; skipping FID (CLIP and latency still run)." >&2
fi

needs_calibration=0
for c in "${ORDER[@]}"; do [[ "$c" == dense || "$c" == fast ]] || needs_calibration=1; done
if [[ $needs_calibration == 1 && ! -f "$CALIB" ]]; then
  echo "=== creating calibration statistics $CALIB"
  "$PY" -m hart.compression.calibrate --model-path "$MODEL" --text-model-path "$TEXT_MODEL" \
    --prompts evaluation/prompts/calib20.jsonl --output "$CALIB"
fi
CAL_ARGS=()
if [[ -f "$CALIB" ]]; then
  shasum -a 256 "$CALIB" | tee "$OUT/calibration.sha256"
  CAL_ARGS=(--calibration "$CALIB")
fi

result_dir() {  # the recipe directory that holds results.json for a configuration, if finished
  local f
  f=$(find "$OUT/$1" -mindepth 2 -maxdepth 2 -name results.json 2>/dev/null | head -1)
  [[ -n "$f" ]] && dirname "$f"
}

for c in "${ORDER[@]}"; do
  if result_dir "$c" > /dev/null; then
    echo "=== $c already finished, skipping"
    continue
  fi
  echo "=== $(date '+%H:%M:%S') $c: $(config_args "$c")"
  # shellcheck disable=SC2046  # config_args output is a flat list of flags without spaces in values
  "$PY" -m evaluation.compression_eval --prompts "$PROMPTS" --limit "$LIMIT" \
    --model-path "$MODEL" --text-model-path "$TEXT_MODEL" \
    --output-dir "$OUT/$c" --baseline-dir "$OUT/dense/dense" \
    ${CAL_ARGS[@]+"${CAL_ARGS[@]}"} --clip ${FID_ARGS[@]+"${FID_ARGS[@]}"} $(config_args "$c")
done

RUNS=()
for c in "${ORDER[@]}"; do RUNS+=(--run "$c=$(result_dir "$c")"); done
echo "=== $(date '+%H:%M:%S') paired comparison"
"$PY" -m evaluation.compare_compression_runs --baseline dense "${RUNS[@]}" --output "$OUT/comparison"
echo "=== done: $OUT/comparison.md"
