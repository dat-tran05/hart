# HART inference experiment plan

**Objective.** Reduce the time from one new prompt to one 1024×1024 image on the M3 Max MacBook. Track how much unified memory each change uses and whether it changes image quality. Start at batch 1. Batch 2 is an optional throughput check after we select a configuration.

**Baseline.** Use PyTorch MPS, HART 0.7B and the Qwen text encoder, FP16 weights with autocast, the default checkpoint without an EMA override, CFG 4.5, a 300-token limit, and `more_smooth=false`. Keep model loading, PNG writes, and scoring outside timed inference. Keep FP32 as a numerical reference. The [experiment log](log.md) records the measurements behind these choices.

For commits on `dat/inference-sandbox`, credit the human contributors and omit ChatGPT or Codex co-author trailers.

The [overnight experiment plan](overnight-plan.md) sets the run limits and comparison protocol. The [morning report](morning-report.html) contains the November 28–29 development and held-out results. The 20 held-out IDs are disjoint from the 20 development IDs.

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
