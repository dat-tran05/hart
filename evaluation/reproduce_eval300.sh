#!/usr/bin/env bash
# Run from the repository root after completing the Mac setup in evaluation/README.md.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash evaluation/reproduce_eval300.sh --reference-dir DIR [--limit N] [--output-dir DIR]

Compare dense, runtime-only and combined HART on the same MJHQ prompts.
DIR for references must contain the extracted MJHQ images named by ID.
--limit selects the first 2 to 300 prompts (default 300).
--output-dir must be empty or new (default a fresh directory under evaluation-results/).
Set HART_MODELS_DIR to use weights and calibration outside checkpoints/.
EOF
}

fail() {
  echo "$1" >&2
  exit 2
}

limit=300
references=
output=
while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --reference-dir) references=${2:?Missing reference directory} ;;
    --limit) limit=${2:?Missing prompt count} ;;
    --output-dir) output=${2:?Missing output directory} ;;
    *) usage >&2; fail "Unknown argument: $1" ;;
  esac
  shift 2
done

manifest=evaluation/prompts/mjhq-eval300.jsonl
[[ -f "$manifest" ]] || fail "Run this script from the HART repository root."
[[ -d "$references" ]] || fail "Pass --reference-dir with the extracted MJHQ images."
[[ "$limit" =~ ^[1-9][0-9]{0,2}$ ]] && (( limit >= 2 && limit <= 300 )) || fail "--limit must be between 2 and 300."
models=${HART_MODELS_DIR:-checkpoints}
for asset in hart-0.7b-1024px/llm/config.json hart-0.7b-1024px/tokenizer/config.json \
             Qwen2-VL-1.5B-Instruct/config.json clip-vit-base-patch32/config.json calibration/calib20.pt; do
  [[ -f "$models/$asset" ]] || fail "Missing $models/$asset. See evaluation/README.md for setup."
done

python=python
if [[ -x .venv/bin/python ]]; then
  python=.venv/bin/python
fi
if [[ -z "$output" ]]; then
  mkdir -p evaluation-results
  output=$(mktemp -d evaluation-results/eval300-XXXXXX)
else
  [[ "$output" != *,* ]] || fail "Choose an output path without commas (reserved for pooled comparisons)."
  mkdir -p "$output"
  [[ -z "$(ls -A "$output")" ]] || fail "Choose an empty output directory: $output"
fi
echo "Running $limit prompts per configuration in $output"

evaluate_hart() {
  "$python" -m evaluation.evaluate --prompts "$manifest" --limit "$limit" \
    --batch-size 1 --warmup 1 --cfg 4.5 --clip --fid --reference-dir "$references" "$@"
}

evaluate_hart --base --output-dir "$output/dense"
evaluate_hart --optimized --compare-to "$output/dense" --output-dir "$output/runtime"
evaluate_hart --optimized --w4a16 --reduced-sampling \
  --compare-to "$output/dense" --output-dir "$output/combined"

"$python" -m evaluation.evaluate compare --baseline dense \
  --run "dense=$output/dense" --run "runtime=$output/runtime" --run "combined=$output/combined" \
  --output "$output/comparison"
echo "Saved $output/comparison.md and $output/comparison.json"
