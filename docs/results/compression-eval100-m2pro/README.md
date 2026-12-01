# HART compression · eval100 on an M2 Pro (16 GiB)

The 100 held-out MJHQ prompts (`evaluation/prompts/mjhq-eval100.jsonl`, 10 per category, never used for tuning). Batch 1, 1024×1024, FP16 on MPS, PyTorch 2.15.0, CFG 4.5, the manifest seed for every prompt. Runs from December 1, 2026, at revision `031e5fe` plus that day's changes. Per-image cache clearing was on throughout.

Paired ΔCLIP compares each image with the dense image for the same prompt and seed. The interval is a 5,000-sample bootstrap over prompts. FID-100 is clean-FID against the 100 matching MJHQ references. Storage counts w + 20/g bits per quantized weight, with FP16 elsewhere, for HART plus the Qwen text encoder. Quantization is simulated in FP16, so it changes storage and quality but not speed.

| Configuration | Pipeline storage | Median s/image | p95 s/image | Peak GiB | Mean CLIP | Paired ΔCLIP [95% CI] | FID | Worst category |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| dense | 4,341 MiB | 12.72 | 12.77 | 8.0 | 0.3243 | — | 178.4 | — |
| truncation | 4,341 MiB | 8.12 (-36%) | 8.20 | 8.2 | 0.3227 | -0.0016 [-0.0033, +0.0001] | 177.6 | vehicles -0.005 |
| smallest | 1,019 MiB | 8.13 (-36%) | 8.19 | 8.2 | 0.3124 | -0.0119 [-0.0178, -0.0063] | 183.3 | vehicles -0.034 |
| smallest-gptq | 1,019 MiB | 8.15 (-36%) | 8.40 | 8.3 | 0.3117 | -0.0125 [-0.0182, -0.0074] | 182.6 | vehicles -0.029 |
| fast | 4,341 MiB | 6.71 (-47%) | 6.75 | 8.1 | 0.3223 | -0.0019 [-0.0039, +0.0000] | 174.9 | vehicles -0.006 |
| fast-small | 1,215 MiB | 6.74 (-47%) | 26.94 | 8.1 | 0.3200 | -0.0043 [-0.0089, +0.0002] | 179.9 | vehicles -0.018 |

In the fast-small run, images 62–72 took 17–43 s while the laptop lid was closed, so that row's p95 does not reflect the configuration.

| Name | Flags (`python -m evaluation.compression_eval …`) |
| --- | --- |
| dense | `--recipes dense` |
| truncation | `--recipes dense --cfg-truncate-last 3 --cfg-truncate-head` |
| smallest | `--recipes w=4,g=128,awq_clip=1 --cfg-truncate-last 3 --cfg-truncate-head --text-quant w=3,g=128,awq=1,clip=1,emb=1` |
| fast | `--recipes dense --cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4 --mps-experiment fused-rope --fused-rmsnorm` |
| fast-small | fast flags + `--recipes w=4,g=64,awq_clip=1 --text-quant w=4,g=128,awq=1,clip=1,emb=1` |
| smallest-gptq | smallest with `gptq=1` added to the recipe and the text spec, `--calibration …/calib20-hessian.pt` (no gain; see the log) |

`bash evaluation/run_compression_eval100.sh` reruns dense, fast, fast-small and smallest on another Mac and writes the same table.

## Files

- `comparison.md` and `comparison.json`: the table above, with per-category ΔCLIP, from `python -m evaluation.compare_compression_runs`.
- `runs/<name>.json`: the full `results.json` for each run, with per-image timing, memory and CLIP.
- `per-image-clip.json`: per-image CLIP for all five runs.
- `grid-fast.jpg`: dense, fast and fast-small for one prompt per category, plus the worst fast-small vehicle.
- `grid-eval100.jpg`: dense, truncation and smallest.
- `grid-dev20-speed-quant.jpg`: the dev20 speed and quantization sweep.

Every experiment, including the dead ends, is in [log.md](../../log.md): Overnight 01–26 and Morning.
