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

For the local checkpoint, pass `--no-use-ema` when it has no separate EMA file.
Use `--prompt-count 5 --warmup 2 --trials 3` for three paired trials per
smoke prompt at batch 1. Each pair uses the same seed, alternates run order,
and includes one generation without internal profiling barriers.
Use `untraced_end_to_end` for latency comparisons.

The traced breakdown measures the transformer blocks at each grid scale,
the residual diffusion sampler and the VAE image decoder. The rest of the
generation interval includes sampling, heads, conditioning, resize and stage
timing overhead. CPU resize fallback is part of this remainder. Text encoding
is separate. The sections sum per trial; separate medians need not sum.

## Scope

These are development gates, not paper-comparable FID measurements. PNG files are not written inside the timed inference interval. For a later quality benchmark, reuse the manifest schema and lock the checkpoint, EMA choice, precision, CFG, token length, resolution, seeds, and prompt file.

## Small MJHQ inference experiments

`evaluation/prompts/mjhq-dev20.jsonl` contains two prompts per category, sampled
from the [official MJHQ-30K metadata](https://huggingface.co/datasets/playgroundai/MJHQ-30K/blob/main/meta_data.json).
The source image IDs let the dataset team exclude these prompts from the final
held-out evaluation. Only the metadata is needed to reproduce the selection:

```bash
python -m evaluation.mjhq_subset meta_data.json --selection development --per-category 2 --seed 1 > dev20.jsonl
```

Start with batch 1. Both runs use identical prompts and generation seeds.
Each configuration warms up once, samples Metal driver allocation during that
first batch, then times generation separately. PNG writes and scoring are outside the timer.

```bash
for mode in baseline resize; do
  python benchmark_batches.py --prompts evaluation/prompts/mjhq-dev20.jsonl \
    --batch-sizes 1 --decoder-chunks 1 --trials 3 --experiment "$mode" || break
done
```

Each sweep prints its output directory. Compare `median_single_image_seconds`,
`images_per_second`, and the larger of the two `sampled_peak_driver_gib` values
in `results.json`. Batch sizes must divide the prompt count. A 40-prompt
manifest (four per category) supports batches 1, 2, 4 and 8. HART uses the
first record's seed for each batch, so use identical batching for paired image comparisons.

Score each completed configuration offline with the same CLIP checkpoint:

```bash
python -m evaluation.score_sweep samples/batch-sweep-EXAMPLE/b1-decode1
```

`clip.json` reports raw image/text cosine similarity and its mean using CLIP
ViT-B/32 by default. Keep the scoring convention and checkpoint fixed.
Compute generation FID on the larger held-out set against its MJHQ reference
images and report the sample count alongside the score.

## Graph-ready performance matrix

`profile_mps_matrix.py` runs each precision/EMA/batch-size cell in a fresh Python
process, records out-of-memory cells without stopping the matrix, and writes:

- `trials.csv`: one row per matched untraced/traced trial;
- `summary.csv`: median/p95 latency, throughput, memory, and fallback share;
- `fallback_events.csv`: one row per MPS-to-CPU interpolation fallback;
- `metadata.json`: the complete raw results and matrix configuration.

Compare the baseline and finalist at FP16 on this Mac:

```bash
python3 -m evaluation.profile_mps_matrix \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precisions float16 \
  --ema-modes no-ema \
  --model-modes baseline,finalist --batch-sizes 1,2 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mps-fp16-matrix
```

For a batch-one FP32 comparison, run a separate smaller matrix:

```bash
python3 -m evaluation.profile_mps_matrix \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precisions float32 \
  --ema-modes no-ema \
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
  --precisions float16 --ema-modes no-ema --batch-sizes 1,2 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mjhq-performance-matrix
```

Do not use the 30,000-prompt manifest for this latency matrix: only a limited,
fixed sample is needed for stable performance measurements. The full manifest
and reference JPEGs are for the later resumable generation, CLIP, and Clean-FID
quality evaluation.

### One-command Bash runner

The wrapper defaults to FP16, the stored checkpoint weights, baseline and finalist, and batch sizes 1 and 2. It downloads the MJHQ metadata and builds a 100-prompt manifest. The finalist enables fused rotary and the fused RMSNorm tail. Both modes use the original CPU resize and decoder. From the checkout on this Mac:

```bash
bash evaluation/run_mjhq_performance_evaluation.sh \
  --model-path checkpoints/hart-0.7b-1024px/llm \
  --text-model-path checkpoints/Qwen2-VL-1.5B-Instruct \
  --dataset-dir samples/mjhq-metadata \
  --output-dir evaluation-results/mjhq-performance \
  --per-category 10 --batch-sizes 1,2 --trials 10
```

Select `--model-modes baseline` for a baseline-only run. Use `--ema-modes no-ema,ema` only with an `ema_model.bin` in the HART model directory. Larger batches are opt-in. With ten trials, batch 1 times ten distinct prompts and batch 2 times twenty. Each mode uses the same IDs and generation seeds at a given batch size.

Each configuration starts in a fresh process. After warmup, one extra untraced generation samples Metal driver memory every 10 ms and at the decoder boundary. Use `sampled_peak_driver_bytes` for peak-memory comparisons. The other allocation columns are post-generation snapshots. Each trial runs its batch twice at the same seed, alternating order. The untraced pass supplies latency and throughput. The traced pass drains earlier GPU work before timing each CPU resize and reports the fallback share of traced generation time. Historical fallback intervals collected before this change can include queued GPU work. A failed configuration appears in the summary and makes the command exit nonzero after the remaining configurations finish.

Results are written under the supplied output directory:

```text
mjhq-performance-prompts.jsonl  # MJHQ IDs/categories/prompts/seeds used
matrix/summary.csv              # graph-ready aggregate metrics
matrix/trials.csv               # raw trials and prompt IDs/categories
matrix/fallback_events.csv      # detailed MPS fallback timing
```
