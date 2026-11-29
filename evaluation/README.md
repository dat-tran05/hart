# Apple Silicon evaluation tools

These tools implement the first three deployment-evaluation gates: smoke correctness, FP16/FP32 comparison, and auditing the known MPS-to-CPU interpolation fallback. They assume the HART model and Qwen text-model directories have already been downloaded.

Run these commands from the repository root on an Apple Silicon Mac.

## One-command pre-optimization suite

To collect the complete pre-optimization MPS baseline, use the Bash runner. It
records hardware/software metadata and Git state, runs FP16/no-EMA, FP16/EMA,
and FP32/EMA smoke/profile configurations, validates each smoke manifest, and
creates a concise `summary.md`.

```bash
bash evaluation/run_mps_evaluation_suite.sh \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct
```

It creates a timestamped directory under `evaluation-results/`, which is ignored
by Git. It deliberately unsets `PYTORCH_ENABLE_MPS_FALLBACK` so unsupported
operations are not silently evaluated on CPU. Use `--help` to adjust warm-up,
trial count, output location, or Python executable.

## 1. Smoke correctness

Run every prompt twice. `manifest.json` records dimensions, finite/range checks, image hashes, synchronized text/generation timings, fallback events, and MPS memory. A `false` `deterministic_within_backend` result is a regression to investigate.

```bash
python -m evaluation.run_smoke \
  --device mps \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precision float16 --repeat 2 \
  --output-dir runs/mps-fp16-smoke
```

The supplied `prompts/smoke.jsonl` covers a landscape, portrait, object composition, text, and a longer prompt. Add project-specific cases as JSON Lines records with `id`, `prompt`, and `seed` fields.

To compare a known-good CUDA manifest with MPS, use the included image-regression helper. It reports resized RGB cosine similarity, MSE, and PSNR; inspect the paired images too, because exact cross-device pixels are not expected.

```bash
python -m evaluation.compare_runs \
  --reference runs/cuda-smoke/manifest.json \
  --candidate runs/mps-fp16-smoke/manifest.json \
  --output runs/cuda-vs-mps.json
```

## 2. Precision comparison

Run the exact same prompt/seed file once in FP16 and once in FP32. Keep EMA, CFG, token limit, and `more_smooth` unchanged. `more_smooth` defaults to `false`, matching the HART implementation's FID/IS benchmark path.

```bash
python -m evaluation.run_smoke --device mps --precision float16 --repeat 2 \
  --model-path /path/to/model --text-model-path /path/to/qwen --output-dir runs/mps-fp16
python -m evaluation.run_smoke --device mps --precision float32 --repeat 2 \
  --model-path /path/to/model --text-model-path /path/to/qwen --output-dir runs/mps-fp32
```

Compare `manifest.json` files for success rate, `end_to_end_seconds`, `mps_memory`, and saved image grids. A CUDA run of the same command can later supply a reference set, but exact cross-device pixels are not expected.

## 3. MPS fallback and stage profile

This profile uses `torch.mps.synchronize()` around every measured stage. It reports warm text-encoding and model-generation time separately, MPS allocated/driver memory, and the time/count of `mps_cpu_area_interpolate` events.

```bash
python -m evaluation.profile_mps \
  --model-path /path/to/model \
  --text-model-path /path/to/qwen \
  --precision float16 --warmup 2 --trials 10 \
  --output runs/mps-fp16-profile.json
```

The primary deployment number is end-to-end time including fallback. The fallback field identifies work to eliminate before claiming a fully MPS-resident path.

## Scope

These are development gates, not paper-comparable FID measurements. PNG files are not written inside the timed inference interval. For a later quality benchmark, reuse the manifest schema and lock the checkpoint, EMA choice, precision, CFG, token length, resolution, seeds, and prompt file.

## Graph-ready performance matrix

`profile_mps_matrix.py` runs each precision/EMA/batch-size cell in a fresh Python
process, records out-of-memory cells without stopping the matrix, and writes:

- `trials.csv`: one row per timed generation;
- `summary.csv`: median/p95 latency, throughput, memory, and fallback share;
- `fallback_events.csv`: one row per MPS-to-CPU interpolation fallback;
- `metadata.json`: the complete raw results and matrix configuration.

Run the main FP16 laptop matrix:

```bash
python3 -m evaluation.profile_mps_matrix \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precisions float16 \
  --ema-modes no-ema,ema \
  --batch-sizes 1,2,4,8 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mps-fp16-matrix
```

For a batch-one FP32 comparison, run a separate smaller matrix:

```bash
python3 -m evaluation.profile_mps_matrix \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precisions float32 \
  --ema-modes no-ema,ema \
  --batch-sizes 1 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mps-fp32-batch1
```

Use `summary.csv` for latency, throughput, memory, and fallback-share graphs;
use `trials.csv` for error bars; and use `fallback_events.csv` for the
per-resolution fallback-breakdown graph.

## MJHQ prompts in the performance profiler

The profiler needs prompts, not MJHQ reference JPEGs. The manifest builder can
download the official metadata itself and create a deterministic,
category-balanced JSONL manifest. Every row contains the MJHQ ID, category,
prompt, and a stable per-image seed.

```bash
python3 -m evaluation.mjhq_subset \
  --download-dir /shared/MJHQ-30K \
  --per-category 10 --seed 1 \
  --output evaluation/prompts/mjhq-per-category-10.jsonl
```

This downloads only `meta_data.json`, which is all performance profiling needs.
For the later full FID evaluation, explicitly opt in to the large reference
archive:

```bash
python3 -m evaluation.mjhq_subset \
  --download-dir /shared/MJHQ-30K \
  --download-reference-images \
  --per-category 3000 --seed 1 \
  --output /shared/MJHQ-30K/full30k.jsonl
```

Pin `--dataset-revision` to a Hugging Face commit before a final reported run;
the default `main` is convenient for setup but can change over time.

Use this small 100-prompt manifest for performance profiling. `cycle` rotates
through its records across trials and writes the exact prompt IDs/categories to
`trials.csv`, making every latency point auditable. HART accepts one generation
seed per batch, so the profiler uses the first manifest record's seed for the
entire batch and records both that seed and all selected manifest seeds. This is
appropriate for performance work; the later one-image-per-prompt quality runner
will use every record's own seed.

The manifest builder interleaves categories, so the first ten batch-one trials
cover all ten MJHQ categories once rather than repeatedly measuring one category.

```bash
python3 -m evaluation.profile_mps_matrix \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --prompts evaluation/prompts/mjhq-per-category-10.jsonl \
  --prompt-schedule cycle \
  --precisions float16 --ema-modes no-ema,ema --batch-sizes 1,2,4,8 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mjhq-performance-matrix
```

Do not use the 30,000-prompt manifest for this latency matrix: only a limited,
fixed sample is needed for stable performance measurements. The full manifest
and reference JPEGs are for the later resumable generation, CLIP, and Clean-FID
quality evaluation.

### One-command Bash runner

The following command downloads **only** MJHQ `meta_data.json`, creates an
interleaved category-balanced manifest, and runs the complete FP16 EMA/no-EMA
performance matrix. No MJHQ reference-image archive is involved.

```bash
bash evaluation/run_mjhq_performance_evaluation.sh \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --dataset-dir /shared/MJHQ-30K-metadata \
  --output-dir evaluation-results/mjhq-performance \
  --per-category 10 --batch-sizes 1,2,4,8 --warmup 2 --trials 10
```

Results are written under the supplied output directory:

```text
mjhq-performance-prompts.jsonl  # MJHQ IDs/categories/prompts/seeds used
matrix/summary.csv              # graph-ready aggregate metrics
matrix/trials.csv               # raw trials and prompt IDs/categories
matrix/fallback_events.csv      # detailed MPS fallback timing
```
