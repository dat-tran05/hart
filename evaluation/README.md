# Apple Silicon evaluation tools

These tools implement the first three deployment-evaluation gates: smoke correctness, FP16/FP32 comparison, and auditing the known MPS-to-CPU interpolation fallback. They assume the HART model and Qwen text-model directories have already been downloaded.

Run these commands from the repository root on an Apple Silicon Mac.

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
python -m evaluation.mjhq_subset meta_data.json --per-category 2 --seed 1 > dev20.jsonl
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
