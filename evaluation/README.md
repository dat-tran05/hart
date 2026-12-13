# Apple Silicon evaluation tools

## Mac setup

Use an Apple Silicon Mac with an arm64 terminal (`uname -m` should print `arm64`). The pinned PyTorch wheel requires macOS 14 or later. The specialized late-grid attention kernel additionally requires macOS 26.2 or later and a passing on-device check. The evaluator can use native attention when that check fails. The reference environment used an M3 Max, macOS 26.6.2, Python 3.11.12 and PyTorch 2.15.0 (`d0f2af8`).

**1. Get the fork and create the environment.** Install `uv` using Homebrew (`brew install uv`) or the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). Clone the project:

```bash
git clone https://github.com/dat-tran05/hart.git
cd hart
```

Create the environment once from the repository root:

```bash
uv venv --python 3.11.12 .venv
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple -r evaluation/requirements-mac.txt
```

Run the evaluator from the repository root. The Mac requirements include inference and quality-scoring dependencies. The root `pyproject.toml` pins the upstream CUDA environment.

**2. Check the GPU before downloading weights.** This compiles and runs a tiny Metal kernel on the active device:

```bash
.venv/bin/python - <<'PYTHON'
import torch

assert torch.backends.mps.is_available(), "PyTorch cannot access Metal in this process"
x = torch.zeros(1, device="mps")
lib = torch.mps.compile_shader("kernel void probe(device float* x) { x[0] = 1.0f; }")
lib.probe(x, threads=1)
assert x.item() == 1.0
print(torch.backends.mps.get_name(), torch.__version__, torch.version.git_version)
PYTHON
```

**3. Download the original checkpoints once.** These revisions match the evaluation environment. HART expects `llm/` and `tokenizer/` side by side, and the optimized loader reads Qwen’s original safetensors shards.

```bash
.venv/bin/hf download mit-han-lab/hart-0.7b-1024px \
  llm/config.json llm/pytorch_model.bin tokenizer/config.json tokenizer/pytorch_model.bin \
  --revision b1521ff1449d6817c685b08614c554e7a5b5b8eb --local-dir checkpoints/hart-0.7b-1024px
.venv/bin/hf download mit-han-lab/Qwen2-VL-1.5B-Instruct \
  --revision 6e5b5399a390528a3b2c9f5109fb795553d3db71 --local-dir checkpoints/Qwen2-VL-1.5B-Instruct
```

**4. Run one prompt.** This uses one warmup and one timed image. Read the timing and sampled Metal memory in `evaluation-results/mac-smoke/results.json`.

```bash
.venv/bin/python -m evaluation.evaluate --base --limit 1 --output-dir evaluation-results/mac-smoke
```

For CLIP scoring, download the local model once.

```bash
.venv/bin/hf download openai/clip-vit-base-patch32 \
  config.json preprocessor_config.json merges.txt vocab.json tokenizer.json tokenizer_config.json special_tokens_map.json pytorch_model.bin \
  --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 --local-dir checkpoints/clip-vit-base-patch32
```

## Reproduce the 300-prompt comparison

Complete [Mac setup](#mac-setup), including the CLIP download. The commands below
use the default `checkpoints/` directory. If the models already live elsewhere,
set `HART_MODELS_DIR` to the directory containing the HART, Qwen and CLIP folders.

**Prepare calibration once.** The reported W4A16 configuration used statistics
from HART transformer blocks, with up to 512 activation rows per layer input.
The calibration command defaults to all layers, so specify `--scope blocks`.
Skip this step if you already have the matching file. Qwen uses the checked-in
calibration prompts at startup.

```bash
models="${HART_MODELS_DIR:-checkpoints}"
.venv/bin/python -m hart.compression.calibrate \
  --model-path "$models/hart-0.7b-1024px/llm" \
  --text-model-path "$models/Qwen2-VL-1.5B-Instruct" \
  --prompts evaluation/prompts/calib20.jsonl --scope blocks --max-samples 512 \
  --output "$models/calibration/calib20.pt"
```

**Prepare reference images.** If you already have the extracted MJHQ images,
point `MJHQ_REF` at their root. Otherwise, download and extract the large
[official MJHQ-30K archive](https://huggingface.co/datasets/playgroundai/MJHQ-30K/tree/main) once.

```bash
.venv/bin/hf download playgroundai/MJHQ-30K mjhq30k_imgs.zip \
  --repo-type dataset --local-dir samples/mjhq
unzip -q samples/mjhq/mjhq30k_imgs.zip -d samples/mjhq/images
export MJHQ_REF="$PWD/samples/mjhq/images"
```

The evaluator searches subdirectories and requires one JPEG or PNG named by ID
for each selected prompt. Extra IDs are ignored. The first FID run may download
Inception weights.

**Run the comparison.** The script uses the first N rows of the
[fixed manifest](prompts/mjhq-eval300.jsonl) for `--limit N` (2–300). A short run
checks the workflow. Use the full set for the reported quality comparison.

```bash
# Smoke test
bash evaluation/reproduce_eval300.sh --reference-dir "$MJHQ_REF" --limit 3
```

```bash
# Full evaluation
bash evaluation/reproduce_eval300.sh --reference-dir "$MJHQ_REF"
```

The full run generates 900 measured images plus one warmup per configuration.
Each configuration uses batch size 1, CFG 4.5 and the same 300 prompt/seed pairs
(30 per category). The script creates a new folder under `evaluation-results/`
or accepts an empty or new directory via `--output-dir PATH`.

| Output folder | Configuration |
| --- | --- |
| `dense/` | Dense FP16 baseline |
| `runtime/` | Dense FP16 with `--optimized` |
| `combined/` | `--optimized --w4a16 --reduced-sampling` |

The top-level `comparison.md` and `comparison.json` summarize latency, throughput,
peak memory, estimated weights and compute, CLIP and generation FID.
For pixel matches against dense, see `identical_images` and `matched_prompts`
in `runtime/comparison.json` and `combined/comparison.json`. Both comparisons
read the same saved baseline.

## Run an experiment

Use `python -m evaluation.evaluate` for one named configuration per output directory. By default it generates each of the 20 checked-in MJHQ prompts once at batch 1, FP16, non-EMA and CFG 4.5. Use `--prompts PATH` to supply another manifest or `--dataset-dir DIR --per-category N` to build a balanced one from MJHQ metadata.

| What changes | Flags |
| --- | --- |
| Compression and pruning | `--hart-recipe 'w=4,g=64,awq_clip=1'`, `--text-quant`, `--calibration`, `--text-calibration`. HART's recipe also accepts `ffn`, `sparse`, `gptq` and per-layer schedules. |
| Generation | `--cfg`, `--cfg-truncate-last`, `--cfg-truncate-head`, `--skip-blocks`, `--skip-from-pn`, `--diffusion-steps` |
| Runtime | `--optimized` enables the full runtime. Individual switches include `--fused-rope`, `--fused-rmsnorm`, `--late-attention`, `--cache-conditioning`, `--optimize-diffusion`, `--optimize-vae` and `--optimize-generation`. |
| Memory | `--stream-text-weights`, `--generation-only-load`, `--compact-kv`, `--park-kv` |
| Measurement | `--warmup`, `--profile`, `--clip`, `--fid --reference-dir PATH`, `--compare-to PATH`, `--output-dir PATH` |

The demo, sampler and dataset evaluator share `--optimized` (Metal runtime), `--w4a16` (HART and Qwen weight quantization) and `--reduced-sampling` (four diffusion steps, late guidance truncation and block skipping). Set `HART_MODELS_DIR` once or use `--models-dir` to select the folder containing the model weights and `calibration/calib20.pt`. Explicit switches override recipe and runtime defaults in either argument order. For example, `--optimized --w4a16 --reduced-sampling --no-park-kv` disables cache parking for an ablation. The `fast-small` preset already includes both fusions, four diffusion steps, late guidance truncation, four skipped blocks and simulated W4 weights for HART and Qwen. Packed sizes are estimates. Use the measured live and driver peaks for GPU memory.

```bash
# Use the calibration file prepared above, or supply --calibration PATH.
# Save one fast-small reference run.
.venv/bin/python -m evaluation.evaluate --preset fast-small \
  --clip --fid --reference-dir samples/mjhq-dev20-reference --output-dir evaluation-results/fast-small

# Generate only the candidate, then compare its saved pixels, metrics and timings.
.venv/bin/python -m evaluation.evaluate --optimized --w4a16 --reduced-sampling \
  --clip --fid --reference-dir samples/mjhq-dev20-reference \
  --compare-to evaluation-results/fast-small --output-dir evaluation-results/fast-small-optimized
```

Each directory contains the selected manifest, ID-named PNGs, resolved flags and per-image measurements in `results.json`, and a `summary.csv`. Every dataset run pre-encodes prompts and frees Qwen before generation. Latency includes each prompt’s encoding time and its synchronized image request. Memory sampling covers generation. HART releases each layer’s KV cache after its final use, and the evaluator clears unused MPS allocations between images, outside the timer. `--profile` adds synchronization within that same generation. Use the same profiling and memory settings for both timing runs. `--compare-to` reads existing outputs, checks IDs and seeds, and reports pixel matches and paired metrics in `comparison.json`. Earlier compression runs are accepted when you point to the directory containing their `results.json`.

The summary and comparison include estimated total weight storage for HART, Qwen and the loaded VAE. Quantized storage assumes packed weights. Spatial transformer MACs/image count QKV and output projections, both attention products and gated FFN projections on the spatial grids. The estimate accounts for guidance truncation and skipped blocks and excludes Qwen, the text stage, diffusion, decoding and kernel-specific sparsity.

For the 300-prompt evaluation use `--prompts evaluation/prompts/mjhq-eval300.jsonl` and reference images for the same 300 IDs. For the 100-prompt evaluation, add `--prompts evaluation/prompts/mjhq-eval100.jsonl` and use matching reference images for FID. For a full 500-prompt run, pass `--prompts evaluation/prompts/mjhq-eval500.jsonl` to the dataset evaluator. The [eval100 example](../hart/compression/README.md#final-configurations-on-another-mac) runs all four presets.

To compare completed experiments, pass their result directories to `compare`. The first run supplies the baseline unless you set `--baseline NAME`. The report includes latency, throughput, memory, and any recorded quality scores.

```bash
.venv/bin/python -m evaluation.evaluate compare \
  --run fast-small=evaluation-results/fast-small \
  --run optimized=evaluation-results/fast-small-optimized \
  --output evaluation-results/runtime-comparison
```

This writes `runtime-comparison.md` and `runtime-comparison.json` using saved dataset results. Repeated-trial benchmarks write their own configuration table in `summary.csv`.

### Other evaluation commands

| Command | Purpose |
| --- | --- |
| `evaluation.evaluate compare` | Compare saved dataset runs by ID and seed, with optional CLIP and FID scores |
| `evaluation.evaluate benchmark` | Repeated trials, multiple batch sizes across invocations, FP32/EMA studies, and base/optimized runtime matrices |
| `evaluation.profile_mps` | Stage and fallback profiling for one configuration |
| `evaluation.profile_mps diagnostics` | Baseline reproducibility, profiling, and FP16/FP32 image comparison on a Mac |

## Optimized MPS benchmark

`python -m evaluation.evaluate benchmark` requires a model selection. Use `--base` for original HART, `--optimized` for optimized HART, or `--base --optimized` to compare them on the same prompts and seeds. One positive integer `--batch-size` applies to every selected model and defaults to 1. Optimized inference currently supports batch 1, FP16 and non-EMA weights. Each optimized run records Metal kernel availability and fallback reasons in `metadata.json` under `metal_kernel_preflight`.

## MPS baseline diagnostics

Run this once to characterize a Mac across FP16 with the original weights, FP16 with EMA weights, and FP32 with EMA weights. The HART checkpoint must include `ema_model.bin` for the two EMA configurations.

```bash
python -m evaluation.profile_mps diagnostics \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct
```

For each configuration, diagnostics generates five smoke prompts twice to check seeded reproducibility, then profiles the first prompt. The defaults are two warmups and ten paired trials per configuration, for 96 generations overall. Use `--warmup` and `--trials` to adjust the profiling work. All workers use the invoking Python environment with automatic MPS-to-CPU fallback disabled.

Open `summary.md` in the printed results directory for timing and final driver allocation. The directory also contains hardware, package and Git metadata, smoke images and manifests, per-configuration profiles, and the FP16/FP32 EMA image comparison. Use `--output-root` to change the default parent directory, `evaluation-results/`.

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

`python -m evaluation.evaluate benchmark` runs each selected model, precision and EMA configuration at the requested batch size in a fresh Python
process, records out-of-memory cells without stopping the matrix, and writes:

- `trials.csv`: one row per timed batch, with optional fallback diagnostics;
- `summary.csv`: median/p95 latency, throughput, memory, and fallback share;
- `fallback_events.csv`: one row per MPS-to-CPU interpolation fallback;
- `metadata.json`: the complete raw results and matrix configuration.

Compare the baseline and optimized model at FP16 on this Mac:

```bash
python3 -m evaluation.evaluate benchmark \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precisions float16 \
  --ema-modes no-ema \
  --base --optimized --batch-size 1 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mps-fp16-matrix
```

For a batch-one FP32 comparison, run a separate smaller matrix:

```bash
python3 -m evaluation.evaluate benchmark \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --precisions float32 \
  --ema-modes no-ema \
  --base --batch-size 1 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mps-fp32-batch1
```

Use `summary.csv` for latency, throughput, and memory graphs. Add `--profile` for stage timings and fallback-share graphs;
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
also the batching policy for quality scoring. At batch 1 every image uses its own manifest seed.

The manifest builder interleaves categories, so the first ten batch-one trials
cover all ten MJHQ categories once rather than repeatedly measuring one category.

```bash
python3 -m evaluation.evaluate benchmark \
  --model-path /path/to/hart-0.7b-1024px/llm \
  --text-model-path /path/to/Qwen2-VL-1.5B-Instruct \
  --prompts evaluation/prompts/mjhq-per-category-10.jsonl \
  --prompt-schedule cycle \
  --base --precisions float16 --ema-modes no-ema --batch-size 1 \
  --warmup 2 --trials 10 \
  --output-dir evaluation-results/mjhq-performance-matrix
```

Do not use the 30,000-prompt manifest for this latency matrix: only a limited,
fixed sample is needed for stable performance measurements. The full manifest
and reference JPEGs are useful for a separate full-dataset evaluation.

### Benchmark directly from MJHQ metadata

The benchmark uses FP16 and defaults to the stored non-EMA weights. This example builds a 100-prompt manifest from MJHQ metadata and evaluates the baseline at batch 2.

```bash
.venv/bin/python -m evaluation.evaluate benchmark \
  --model-path checkpoints/hart-0.7b-1024px/llm \
  --text-model-path checkpoints/Qwen2-VL-1.5B-Instruct \
  --dataset-dir samples/mjhq-metadata \
  --output-dir evaluation-results/mjhq-performance \
  --base --per-category 10 --batch-size 2 --trials 10
```

With this manifest, ten trials time ten distinct prompts at batch 1 or twenty at batch 2. Larger batches are available with `--base` alone. To compare stored and EMA weights on the baseline, supply `--ema-modes no-ema,ema` and an `ema_model.bin` in the HART model directory.

Each configuration starts in a fresh process. After warmup, each trial generates its batch once. The runner samples Metal driver allocation every 10 ms and at the decoder boundary during that generation. The summary's `sampled_peak_driver_bytes` is the largest sampled value across all timed trials. The other allocation columns are post-generation snapshots.

For both models, `end_to_end_seconds` measures synchronized wall time around the full request, including seeding, text encoding, generation, and per-request setup and cleanup. Model loading, warmups, memory sampler setup, PNG writes and scoring fall outside the timer. The text and generation columns are inner stage measurements. Reports with `end_to_end_scope: synchronized_full_request` in `metadata.json` use this definition. Earlier reports summed the two stages. Use the same timing definition on both sides of a speedup comparison.

Add `--profile` to the same command to time transformer grid scales, residual diffusion, decoding, and CPU resize fallback during the generation that produces the scored images. See `stage_timings.csv` for stage durations and `fallback_events.csv` for individual resize events. The `profile` column identifies instrumented runs. GPU synchronization at stage boundaries can affect latency and throughput, so use the same setting for both models in a comparison. A failed configuration appears in the summary and makes the command exit nonzero after the remaining configurations finish.

Results are written under the supplied output directory:

```text
manifest.jsonl       # complete selected prompt manifest
summary.csv          # graph-ready aggregate metrics
trials.csv           # raw trials and prompt IDs/categories
fallback_events.csv  # detailed MPS fallback timing
```

### All five metrics on the same MJHQ prompts

From the HART checkout, this command compares the baseline and the full optimized configuration on the fixed 20 development prompts and uses the local matching reference JPEGs:

```bash
.venv/bin/python -m evaluation.evaluate benchmark \
  --model-path checkpoints/hart-0.7b-1024px/llm \
  --text-model-path checkpoints/Qwen2-VL-1.5B-Instruct \
  --prompts evaluation/prompts/mjhq-dev20.jsonl \
  --reference-dir samples/mjhq-dev20-reference \
  --output-dir evaluation-results/mjhq-dev20-all-metrics \
  --base --optimized --batch-size 1 --prompt-schedule cycle --trials 20 --clip --fid
```

Use a fresh output directory for each run. Read one row per configuration in `summary.csv`. The five columns are `median_end_to_end_seconds`, `median_throughput_images_per_second`, `sampled_peak_driver_bytes`, `mean_clip_cosine`, and `generation_fid`. With batch size 1, 20 prompts and two models, the run makes 40 measured generations. Default warmup adds two per model (44 total); `--warmup 0` gives exactly 40, including first-use costs. Report FID with `quality_sample_count` (here, **FID-20**). Small sets are useful for development; use more images for distribution-level quality claims.

- **Prompt coverage.** You can supply an existing manifest with `--prompts` or build one with `--dataset-dir` and `--per-category`. With the cyclic schedule, scoring uses the first **min(manifest length, trials × batch size)** records so every configuration times and scores the same IDs. Larger batches or repeated trials may revisit records. `quality/prompts.jsonl` records the selection in PNG index order.
- **Saved outputs.** Each configuration saves its own first timed image per ID after the timer ends, using HART's RGB-to-uint8 convention. Warmup images are excluded. Both selected models use identical batch ordering and seeds. HART uses one seed per batch, so changing batch size can change the image for a given ID.
- **CLIP only.** Use `--clip`. It needs no reference JPEGs and defaults to `checkpoints/clip-vit-base-patch32`. Use `--clip-model` to override the checkpoint. Per-image raw cosines are in `metadata.json`.
- **FID only.** Use `--fid --reference-dir PATH`. The CPU scorer uses Clean-FID (tested with `clean-fid==0.1.35`) in clean mode with Inception v3. Install it in the evaluation environment if needed. The reference root may contain a larger extracted MJHQ collection, with category subdirectories. It must contain exactly one JPEG or PNG named for each selected MJHQ ID. Extra IDs are ignored. Missing or ambiguous matches and sets smaller than two are rejected before generation.

Both flags together enable both scores. Omitting them keeps the performance-only workflow. Scoring runs on CPU after inference workers have exited. The benchmark downloads only missing MJHQ metadata.

Use the [block-run instructions](experiments/mjhq100/README.md) to reproduce the 100-prompt comparison with cooldowns and per-image checkpoints.
