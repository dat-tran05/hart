# Optimized HART inference on Apple Silicon

The optimized evaluator uses the same HART and Qwen checkpoints as the baseline. It finished sooner on all 20 paired prompts and reproduced the eager FP16 tensors, RGB pixels and saved PNGs on every seed.

| Metric | Original eager HART | Optimized |
| --- | ---: | ---: |
| Median warm prompt-to-image latency | 7.871 s | 7.228 s |
| 95th-percentile latency | 8.247 s | 7.555 s |
| Aggregate throughput | 0.1264 images/s | 0.1390 images/s |
| Highest live Metal tensor allocation | 8.21 GiB | 3.24 GiB |
| Highest sampled Metal driver allocation | 11.84 GiB | 8.86 GiB |
| Highest sampled process footprint | 13.91 GiB | 9.40 GiB |

The ratio of medians gives a 1.089× speedup. The median within-prompt saving was 0.680 s (95% prompt-bootstrap interval 0.567–0.954 s). Each arm ran first on ten prompts. Warm timings include text encoding and generation. Loading, warmup, scoring and PNG writes fall outside the timer. The memory columns measure different, overlapping populations of allocations. [Paired measurements, seeds and hashes](paired-results.json)

![Original and optimized latency and peak live Metal allocation for each paired prompt](paired-results.png)

## Run the optimized evaluator

From the repository root, use a local HART 0.7B 1024px checkpoint, the Qwen text checkpoint and a PyTorch MPS build with Metal shader compilation support. Use the same command on each Apple Silicon Mac and compare against `--base` on that machine. Before timing, the evaluator tests the fused rotary/KV append against eager FP16 on the active GPU. The late-grid attention kernel requires macOS 26.2 or later, Metal 4 MPP support and compatible PyTorch attention sources (currently the revision below). It queries Metal for the GPU family, selects PyTorch's matching matrix layout, and checks its output against native attention. If either check fails, HART uses its ordinary implementation for that operation. Each optimized result in `matrix/metadata.json` records availability and any fallback reason under `metal_kernel_preflight`. Some VAE and diffusion fusions also check the PyTorch revision.

The reported 20-prompt comparison used a 36 GiB M3 Max, macOS 26.6.2, PyTorch 2.15.0 (d0f2af8), Transformers 4.42.2, FP16, batch one, non-EMA weights, CFG 4.5 and eight diffusion steps.

```bash
bash evaluation/run_mjhq_performance_evaluation.sh \
  --optimized \
  --model-path checkpoints/hart-0.7b-1024px/llm \
  --text-model-path checkpoints/Qwen2-VL-1.5B-Instruct \
  --prompts evaluation/prompts/mjhq-dev20.jsonl \
  --warmup 1 --trials 20 \
  --clip --fid --reference-dir samples/mjhq-dev20-reference \
  --output-dir evaluation-results/optimized-dev20
```

This runs one warmup followed by one measured generation for each of the 20 fixed prompts. For a fresh comparison, add `--base` to the command and choose a fresh output directory. Both models use the same batch size, which defaults to one. The optimized mode also accepts other evaluation manifests and balanced subsets selected with `--dataset-dir`. Add `--profile` to collect stage timings during those generations.

The scored run measured mean image–caption CLIP cosine of **0.328264** and generation FID-20 of **248.622067** against the 20 matching MJHQ references. Its per-ID hashes matched the eager archive. The measurements here come from the verified combined configuration before it was packaged under the `optimized` name. [Scores, image hashes and execution counters](quality.json)

## What changes during inference

The evaluator fuses rotary and RMSNorm operations, reuses the fixed text prefix and unconditional state, and releases each transformer layer’s final KV history after its last use. Qwen reads feed-forward weights from its checkpoint as needed. HART parks twelve layers’ KV histories on the CPU between its two largest grids and loads only the decoding portion of its VAE onto Metal. Optimized generation also reuses diffusion coefficients and handles eligible resizing and sampling operations on the GPU. After evaluation, each optimized cell in `matrix/metadata.json` records cache transfers, streamed projections and generation-operation counts.
