# HART inference experiment plan

**Objective.** Reduce the time from one new prompt to one 1024×1024 image on the M3 Max MacBook. Track how much unified memory each change uses and whether it changes image quality. Start at batch 1. Batch 2 is an optional throughput check after we select a configuration.

**Baseline.** Use PyTorch MPS, HART 0.7B and the Qwen text encoder, FP16 weights with autocast, the default checkpoint without an EMA override, CFG 4.5, a 300-token limit, and `more_smooth=false`. Keep model loading, PNG writes, and scoring outside timed inference. Keep FP32 as a numerical reference. The [experiment log](log.md) records the measurements behind these choices.

For commits on `dat/inference-sandbox`, credit the human contributors and omit ChatGPT or Codex co-author trailers.

The [overnight experiment plan](overnight-plan.md) sets the run limits and comparison protocol. The [morning report](morning-report.html) contains the November 28–29 development and held-out results. The 20 held-out IDs are disjoint from the 20 development IDs.

## Proposed dev20 compression-only comparison

**Question.** How much packed weight storage can we save with Chris’s HART and Qwen quantization, and how do those changes affect the same 20 images? This is a proposed M3 Max run for review. The compression code simulates low-bit weights and executes FP16 matrix multiplies. Report estimated packed MiB separately from measured Metal memory and latency.

| Run in a fresh process | HART recipe (`--hart-recipe`) | Qwen (`--text-quant`) | Comparison |
| --- | --- | --- | --- |
| Dense control | `dense` | omit | Paired reference for quality, latency and memory |
| HART W4 | `w=4,g=64,awq_clip=1` | omit | Effect of compressing HART transformer-block weights |
| HART W4 + Qwen W4 | `w=4,g=64,awq_clip=1` | `w=4,g=128,awq=1,clip=1,emb=1` | Incremental effect of compressing the text encoder, including embeddings |

These are the weight settings from Chris’s `fast-small` preset. Call `python -m evaluation.evaluate` directly so every arm uses baseline attention, full classifier-free guidance (CFG 4.5), all transformer blocks and eight diffusion steps. Use batch 1, FP16, non-EMA, seed offset 0 and one warmup per arm. The historical 36 GiB Mac comparison kept Qwen resident and retained the KV and allocator caches. New dataset evaluations use pre-encoded prompts, final-use KV release, and between-image allocator cleanup for every arm. Omit fused RMSNorm and runtime optimization flags. Structured pruning, W3, and Chris’s speed presets can be tested separately if this first comparison warrants it.

1. **Align the measurement before running.** The compression evaluator currently adds text and generation stage times. Apply the synchronized full-request timer around `run(record)` inside the memory samplers, preserving the stage columns and excluding PNG I/O and scoring. Run its shared text `encode()` helper under inference mode for calibration and evaluation. A small eval-mode fixture confirmed that the current helper can return a tensor with an autograd graph. Check these boundaries before collecting performance data. The fresh dense arm uses the same runner and memory hooks as both candidates.
2. **Calibrate once.** Use `python -m hart.compression.calibrate` with the original HART/Qwen paths, `--scope blocks --prompts evaluation/prompts/calib20.jsonl` and a local `--output` path. Reuse the resulting file with `--calibration` for both W4 runs. Qwen W4 also uses `--text-calibration evaluation/prompts/calib20.jsonl`. Both manifests have 20 unique IDs and two prompts per MJHQ category. The calibration IDs and captions are disjoint from dev20. The HART calibration file was absent from the local checkpoint directories at planning time.
3. **Generate once per ID per arm.** Use `--prompts evaluation/prompts/mjhq-dev20.jsonl --warmup 1 --clip --fid` with the same CLIP checkpoint and matching MJHQ reference folder. In this worktree, Python, checkpoints and references are under `../hart/.venv/bin/python`, `../hart/checkpoints/` and `../hart/samples/mjhq-dev20-reference/`. All 20 reference images were verified readable by ID. Give each arm its own subdirectory under a fresh `evaluation-results/compression-dev20-*/` directory. Point both candidates’ `--baseline-dir` at the dense arm’s inner `dense/` directory so pixel comparisons find its saved PNGs. Budget 60 measured images, three warmup images and 20 separate HART calibration images if calibration is built from scratch. Qwen calibration only encodes text.
4. **Review the trade-off.** Use `evaluation.evaluate compare` on the three directories containing `results.json`. Verify identical ID/seed schedules. Report median and p95 full-request latency, throughput (20 divided by total measured request seconds), maximum sampled live/driver GiB, mean CLIP cosine and paired CLIP changes, and generation FID-20 on the matched references. Show each arm’s estimated packed HART and Qwen MiB alongside those measurements. Inspect side-by-side PNGs for the largest paired CLIP drops. Record the machine, commit, checkpoint/calibration identity and flags with the results. FID-20 is a development signal. Use a repeated matched timing comparison if the apparent speed difference is small.

## How we iterate

1. **Profile the baseline.** Run the [stage profiler](../evaluation/profile_mps.py) on five smoke prompts with two warmups and three traced/untraced pairs per prompt. Record transformer time by grid size, residual diffusion, VAE decoding, and remaining generation work. Report text encoding separately. CPU resize fallback is already included in remaining generation work. Compute stage shares within each traced trial and use the paired untraced runs for end-to-end latency.
2. **Compare one change at a time.** Start with baseline versus GPU resize. Use the [fixed MJHQ development manifest](../evaluation/prompts/mjhq-dev20.jsonl) with two prompts from each of ten categories. Use the same prompt order and seeds for every configuration. Warm once, then run three full passes at batch 1. This gives 60 timed generations and 20 distinct images to score per configuration. Run serially, on AC power, with a quiet GPU and stable memory pressure.
3. **Score the saved images.** Match each generated image to its prompt ID using the run manifest. Score one image per ID with the same CLIP and Clean-FID settings each time. Inspect baseline/candidate pairs for lost objects, inaccurate lettering, or changes in texture. For a change intended to preserve the output, also check whether seeded images match and investigate differences.
4. **Decide what to keep.** Compare the latency change with run-to-run variation. If they are close, repeat in reverse configuration order. Record the raw results, quality changes, and decision in the log, including slowdowns. Combine improvements only after measuring them individually, then measure the combination against the original baseline.
5. **Confirm the finalists.** Compare the original FP16 baseline and selected candidate on a larger held-out MJHQ prompt set that excludes the 20 development IDs. Fix the sample count, seeds, reference images, and scorer settings before generating. Report generation FID with the sample count, alongside CLIP and the Mac latency/memory results.

## KPIs

| KPI | How we measure it | How we use it |
| --- | --- | --- |
| Warm latency ↓ | Median synchronized seconds per image across the 60 timed generations, including text encoding and image generation. Keep the three individual pass times. | Primary KPI. Report seconds saved and speedup (baseline median / candidate median). |
| Throughput ↑ | Images per second from the timed full-prompt passes. | Secondary at batch 1. Use for any later batch-size comparison. |
| Sampled peak Metal memory ↓ | In the separate warmup measurement, take the larger driver allocation sampled before and during VAE decoding, in GiB. | Compare memory costs with the same sampling method. A post-generation snapshot measures a different quantity. |
| CLIP cosine ↑ | Raw image/prompt cosine using CLIP ViT-B/32. Save each prompt's score and the 20-image mean. | Inspect the largest paired drops for failures hidden by the average. |
| Generation FID ↓ | Clean-FID in clean mode using Inception v3. Compare 20 generated images with the [20 matching MJHQ reference images](../samples/mjhq-dev20-reference/). Reuse reference statistics for the same IDs and preprocessing. | Log as **FID-20** on every development comparison. At 20 images, small changes are noisy. Use the larger held-out comparison for final quality claims. |

A completed development run should have 20 finite 1024×1024 RGB outputs with the expected IDs. The [evaluation guide](../evaluation/README.md) contains the profiler, sweep, and CLIP commands. MJHQ publishes the [generation FID protocol](https://huggingface.co/datasets/playgroundai/MJHQ-30K#measure-fid).

## Candidate experiments

| Candidate | Evidence and open questions |
| --- | --- |
| GPU resize (already implemented) | The tested Metal resize was slower and changed all 20 seeded images. Keep the CPU fallback. |
| Rotary position reuse | Sharing sine and cosine tables matched all block checks. The ten-pair comparison found no incremental speedup on top of fused rotary. |
| Final 64×64 indexing | The four measured indexing operations together took about 7 ms on one prompt. Preserve their sampling order. |
| Late VAE upsampling | Both exact layout changes slowed the decoder on two real latents. Reordering the convolution changed FP16 features. Keep the original decoder. |
| Residual diffusion steps | If refinement time is material, where do 6 or 4 steps land against the 8-step baseline on speed and quality? |
| Training-only attention mask | Dropping it after loading freed 184 MiB in the probe. The effect on peak memory during model loading remains unmeasured. |
| Final-grid attention caches | Releasing each layer’s cache after its last use lowered sampled peak live tensor allocation by 1.38 GiB. Speed varied across five prompts. |
| Metal matrix-multiply preference | The projection microbenchmark improved. The full-image comparison showed no reliable speedup across two orders. Keep the default. |
| RMSNorm alternatives | Combining the FP32 cast and square produced no reliable incremental saving. Both native variants that preserved the FP16 rounding slowed whole-image generation. Keep the fused tail. |
| Late-scale token pruning (stretch) | If the final scale dominates, try reusing earlier features for 10% and 25% of final positions. Check detail loss and whether selection overhead erases the time saved. |

Cross-scale speculative decoding stays exploratory until we have a way to verify multiple proposed scales more cheaply than generating them sequentially. Repeated-prompt caching has limited relevance to the new-prompt workload. Revisit static KV caching only with a specific change that could address the earlier reported slowdown.
