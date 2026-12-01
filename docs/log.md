# HART inference experiment log

[100-prompt comparison](results/mjhq100/README.md) · [Morning report](morning-report.html) · [Completed development and held-out comparisons](#november-29-2026--morning-confirmation-and-held-out-evaluation) · [Decoder measurements](#november-29-2026--decoder-on-real-hart-latents)

**Latest confirmed result · November 29.** Fused rotary and the fused RMSNorm tail saved a median of 0.352 s per development image and 0.370 s per held-out image. All 40 unique seeded PNGs matched eager HART. The optional layer-by-layer cache release on the final grid lowered sampled peak live tensor memory by 1.38 GiB. Raw measurements and the smaller follow-up screens appear in the dated entries below.

**Status as of November 28, 2026.** The FP16/FP32 smoke runs, preliminary timing, and a batch-size sweep are available. The five-prompt stage profile is complete. The AC-powered MJHQ-20 comparison favored baseline in both run orders. Keep the existing CPU resize fallback. The [experiment plan](plan.md) defines the comparison protocol.

## Results available at plan review

| Experiment | Setup | Measured result | Finding |
| --- | --- | --- | --- |
| Precision smoke test | Five prompts × two repeats in each precision, MPS, batch 1. Medians include the first run. | FP16 **8.77 s/image**, **11.22–11.23 GiB** driver memory after generation. FP32 **12.54 s/image**, **21.00–22.01 GiB**. Both produced finite images and repeated their own hashes on all five prompts. | Use FP16 for latency experiments. These memory readings are snapshots. |
| Precision and prompt alignment | CLIP ViT-B/32 on CPU, one image per unique smoke prompt and seed. | Mean raw cosine **0.3405 FP16**, **0.3443 FP32**. Four pairs differed by less than 0.004. The lighthouse prompt had the largest change (0.3286 vs. 0.3517). | Prompt alignment was similar on this small set. Generation FID was unmeasured. |
| Preliminary FP16 timing | One prompt, batch 1, two warm timed trials. | Median **7.95 s/image** overall, **0.21 s** text encoding, **7.74 s** generation. Nine CPU area-resize intervals totaled **1.50 s** per image at the median. | Start with GPU resize. The interval includes synchronization, so its length alone cannot predict the end-to-end saving. |
| Batch-size sweep | FP16, eight prompts, one timed pass per configuration. | Batch 1 reached **0.120 images/s** and a sampled **11.25 GiB** driver peak. Batch 2 reached **0.112 images/s** and **18.66 GiB** with full-batch decoding, or **0.109 images/s** and **16.16 GiB** decoding one at a time. | Batch 1 had the highest throughput in this sweep and fits the interactive workload. |

**Evidence.** The timing and memory figures come from the saved manifests and sweep. The five-prompt CLIP result was computed separately from the PNGs in the smoke runs and recorded in the planning chat. The eight-prompt sweep has its own CLIP report on a different prompt set. [FP16 smoke](../samples/mps-fp16-eval.EGsgK8/smoke/manifest.json) · [FP32 smoke](../samples/mps-fp32-eval.97fOXp/smoke/manifest.json) · [Warm profile](../samples/mps-fp16-eval.EGsgK8/profile-smoke.json) · [Batch sweep](../samples/batch-sweep-0d6n1g3e/results.json)

## November 28, 2026 · Batch-1 FP16 stage profile

**Setup.** M3 Max, 36 GiB unified memory, PyTorch 2.15.0 on MPS, revision `45a3d30`. HART 0.7B at 1024×1024, default checkpoint without EMA override, CFG 4.5. Five fixed smoke prompts, two warmups, three trials per prompt. Each trial paired a traced generation with an untraced generation at the same seed and alternated their order. On battery throughout. System memory pressure fluctuated between normal and warning and swap use rose by about 4 GiB around startup. Treat the absolute timings as specific to these conditions. [Raw measurements](../samples/b1-fp16-stages.json) · [Smoke prompts](../evaluation/prompts/smoke.jsonl)

**Untraced performance.** Median 8.900 s/image across 15 generations (range 8.096–15.541 s). Text encoding took 0.219 s and image generation took 8.567 s at the median. Aggregate throughput was 0.102 images/s across the untraced intervals. The three five-image passes totaled 43.08, 43.23, 60.60 seconds of untraced inference. The paired median difference (traced minus untraced) was +0.039 s.

| Traced stage | Median s/image | Median share of generation |
| --- | ---: | ---: |
| Autoregressive transformer blocks | 6.786 | 79.7% |
| VAE image decoder | 0.825 | 9.5% |
| Residual diffusion sampler | 0.780 | 9.3% |
| Other generation work | 0.135 | 1.6% |

Shares use each traced trial’s generation time as the denominator. The nine CPU resize fallback intervals are included under other generation work and totaled 0.030 s/image at the median. Their duration includes synchronization. Other generation work also includes heads, sampling, conditioning and measurement overhead. Stage medians and shares may round or sum differently because each is summarized independently.

| Transformer grid | Median transformer block time (s) | Median share of transformer |
| --- | ---: | ---: |
| 1×1 | 0.148 | 2.2% |
| 2×2 | 0.019 | 0.3% |
| 3×3 | 0.025 | 0.4% |
| 4×4 | 0.025 | 0.4% |
| 5×5 | 0.031 | 0.5% |
| 7×7 | 0.040 | 0.6% |
| 9×9 | 0.055 | 0.8% |
| 12×12 | 0.079 | 1.2% |
| 16×16 | 0.127 | 1.8% |
| 21×21 | 0.218 | 3.2% |
| 27×27 | 0.385 | 5.6% |
| 36×36 | 0.735 | 10.8% |
| 48×48 | 1.508 | 22.0% |
| 64×64 | 3.425 | 50.3% |

**Memory.** Metal driver allocation was 5.10 GiB after model load and 11.22–11.87 GiB after traced generations. These snapshots do not measure the within-generation peak.

**Interpretation.** The 36×36, 48×48 and 64×64 grids together consumed 83.2% of transformer time at the median. The 64×64 grid alone took 3.43 s. A 10% cut in that grid's transformer time would save about 0.34 s/image if everything else held constant. The synchronized resize intervals totaled 0.030 s, versus 1.50 s in the earlier coarse profile. Synchronizing after transformer blocks changes where the wait for earlier GPU work is charged. Only an untraced A/B measures the end-to-end resize benefit. The last five-prompt pass was slower than the first two, so repeat close comparisons under stable conditions.

**Decision.** Use the 20-prompt baseline/resize A/B to measure the end-to-end payoff from GPU resize under matched power and load. Use the measured late-grid transformer costs to prioritize follow-up work. This stage run did not save a development image set or produce CLIP or FID-20.

## Evaluation readiness

- The stage profiler is available on `dat/inference-sandbox` at `45a3d30`. It alternates traced and untraced run order for matched prompt/seed pairs. [Profiler](../evaluation/profile_mps.py)
- All 20 development reference JPEGs were pulled from the official MJHQ archive, matched to the prompt manifest by ID, and verified at 1024×1024. [Development prompts](../evaluation/prompts/mjhq-dev20.jsonl) · [Local reference images](../samples/mjhq-dev20-reference/)
- Clean-FID 0.1.35 ran locally on CPU. After warmup, five saved images took 0.305 s to produce five finite 2,048-dimensional Inception feature vectors with two CPU threads. This verified feature extraction. The MJHQ-20 comparison below uses this evaluator.

## November 28, 2026 · Baseline vs. GPU resize on MJHQ-20

**Decision.** Keep the baseline CPU area-resize fallback. The GPU variant increased pooled median latency by 0.271 s/image (3.1%) and gave essentially the same sampled peak driver allocation. Both run orders favored baseline. The absolute latency drifted over the evening, so the exact size of the difference is specific to these runs.

**Protocol.** HART revision `45a3d30`, M3 Max, MPS FP16, batch 1 at 1024×1024, default checkpoint without an EMA override, CFG 4.5. The 20 development prompts and seeds were identical across all runs. Each launch warmed once, then timed three full 20-image passes. We repeated in reverse order because the first comparison was close to the range of pass times. All 150 power samples showed AC. System memory pressure was normal in 104 samples and at warning in 46. PNG writes and scoring were outside the timing interval.

| KPI | Baseline | GPU resize |
| --- | ---: | ---: |
| Median s/image, baseline-first comparison | 8.877 | 9.326 |
| Median s/image, resize-first comparison | 8.281 | 8.515 |
| Pooled median s/image, 120 timed images each | 8.610 | 8.881 |
| Aggregate throughput, 120 / total timed seconds | 0.1156 images/s | 0.1110 images/s |
| Sampled peak Metal driver allocation in both warmups | 11.248 GiB | 11.250 GiB |
| Mean CLIP ViT-B/32 image/prompt cosine, 20 unique images | 0.3283 | 0.3307 |
| Clean-FID generation FID-20, same 20 MJHQ references | 248.62 | 248.02 |

**Pass totals (seconds, chronological).** Baseline 177.91, 172.73, 181.67. Resize 186.79, 192.73, 184.66. Reverse-order resize 178.24, 169.42, 168.94. Reverse-order baseline 162.37, 172.07, 171.47.

**Quality.** Each configuration reproduced all 20 PNG files byte-for-byte when repeated. Switching resize implementations changed pixels for all 20 seeds. The mean CLIP change was +0.0025. Individual changes ranged from −0.0310 to +0.0232. On the fashion prompt with the largest drop, the red gala backdrop and gold dress persisted, but details of the subject and the background figures changed. The FID-20 difference was −0.60. Twenty samples are too few to treat that as a general quality gain. Both FID results used Clean-FID 0.1.35 in clean mode with Inception v3 on CPU and were cross-checked with the equivalent low-rank covariance calculation.

[Baseline timings](../samples/batch-sweep-phxsn_jk/results.json) · [Resize timings](../samples/batch-sweep-14lgi1du/results.json) · [Reverse-order resize](../samples/batch-sweep-kiy04ynb/results.json) · [Reverse-order baseline](../samples/batch-sweep-tq6vl_k_/results.json) · [Scores and per-prompt deltas](../samples/mjhq-dev20-resize-v17bw418/comparison.json) · [Three largest CLIP drops, side by side](../samples/mjhq-dev20-resize-v17bw418/paired-images.jpg)

## November 28, 2026 · Inside the final 64×64 transformer grid

**Setup.** Baseline on AC, batch 1 FP16. After one warmup, three smoke prompts each ran once with timing only at the final grid boundary and once with synchronized timers around the components of all 24 final-grid blocks. The median final-grid time was 3.130 s with boundary timing and 3.246 s with detailed timing. Fine-grained barriers affect timing, so use this profile to choose targets and confirm speedups in untraced runs.

| Final-grid component | Median seconds | Median share of detailed grid |
| --- | ---: | ---: |
| Attention module, including the three subcomponents below | 2.115 | 64.9% |
| ↳ Scaled dot-product attention | 1.496 | 45.7% |
| ↳ Compute rotary sine/cosine tables | 0.020 | 0.6% |
| ↳ Apply rotary embeddings to queries and keys | 0.069 | 2.1% |
| Feed-forward network | 0.931 | 28.7% |

**Finding.** Computing the final-grid rotary tables took about 20 ms per image in this trace. Reusing them would still require applying the rotations. Scaled dot-product attention took about 1.5 s per image on the final grid alone. Prioritize attention or late-scale token-count experiments over final-grid rotary-table reuse. Any pruning experiment also needs the paired quality checks.

[Per-prompt timings and call counts](../samples/mjhq-dev20-resize-v17bw418/final-grid.json) · [Profiling script](../samples/mjhq-dev20-resize-v17bw418/profile_final_grid.py)

## November 28, 2026 · Output-preserving fusion probes

Synthetic FP16 MPS microbenchmarks on the M3 Max with AC attached. One final-grid feed-forward block used random input shaped (2, 4096, 1536), intermediate width 4096, seed 10, and matching random weights. Each comparison alternated execution order, synchronized MPS around the timed region, and excluded two warmups.

| Candidate | Eager median | Candidate median | Numerical check on this input |
| --- | ---: | ---: | --- |
| Pack gate and up weights once and run one wider projection, full MLP (10 timed calls each) | 34.32 ms | 34.29 ms | Identical FP16 output |
| Fuse SiLU and multiply in Metal, pointwise pair only (14 timed calls each) | 1.54 ms | 1.01 ms | Identical FP16 output |
| Same Metal fusion, full MLP including all three linear projections (14 timed calls each) | 34.67 ms | 34.10 ms | Identical FP16 output |

The custom kernel computed SiLU in float, cast its intermediate back to half, then multiplied by the half-precision up projection. It removed one intermediate write/read. Packed projection alone showed little benefit here. The next check for fusion is replay on real checkpoint activations, followed by seeded image hashes and untraced image latency. No change was applied to HART inference.

## November 28, 2026 · Fused SiLU/multiply on real HART inputs

**Decision.** Keep the FP16 Metal kernel opt-in via `--experiment fused-silu`. The kernel preserved the seeded outputs and ran faster in the isolated activation replay. The whole-image improvement was small relative to paired timing variation.

**Protocol.** M3 Max, PyTorch 2.15.0, checkpoint and sampling settings from the plan, batch 1 at 1024×1024. Starting revision `45a3d30` plus the local opt-in kernel. Both modes used the same resident checkpoint, baseline CPU resize, and ordinary KV cache. After a separate activation audit and one warmup per mode, each of the 20 MJHQ development prompts ran three times per mode. Adjacent runs used the same prompt and seed with alternating execution order (30 pairs in each order). Synchronized elapsed time covers text encoding through image generation. Hashing, CPU transfer for validation, and PNG writes ran after the timer. All 75 power samples showed AC. Memory pressure reached warning in 29 of those samples.

| End-to-end metric | Eager | Fused |
| --- | ---: | ---: |
| Median seconds per image (60 each) | 8.823 | 8.644 |
| Mean seconds per image | 9.116 | 9.035 |
| Aggregate images per second | 0.1097 | 0.1107 |
| Three 20-prompt pass totals (seconds) | 193.62, 181.65, 171.66 | 189.98, 181.75, 170.38 |

The ratio of the two median latencies was **1.021×**. Within matched pairs, the median saving was **0.093 s/image** and fused won 35/60. A 95% percentile bootstrap interval for the paired median ranged from **−0.044 to +0.155 s saved** (20,000 resamples of prompt IDs, keeping each prompt’s three trials together). This run supports exactness on the tested set and leaves the end-to-end speedup uncertain.

**Exactness.** On the landscape smoke prompt, the fused gate matched the eager gate bit-for-bit for all 336 calls (24 layers × 14 scales, 1,916,928,000 FP16 values). During timed generation, all 60 paired raw output tensor hashes matched, as did their RGB hashes. All 20 saved PNG pairs were byte-identical and matched the prior scored baseline PNGs. The prior mean CLIP **0.3283** and FID-20 **248.62** therefore apply to both. Scoring was reused after byte comparison.

**Real-activation replay.** Captured the input to transformer block 13 (zero-based index 12) during a separate landscape generation. Medians below use 16 synchronized calls per mode after two warmups, alternating order. Both the gate and full MLP outputs matched bit-for-bit at both grids.

| Grid | Component | Eager ms | Fused ms |
| --- | --- | ---: | ---: |
| 48×48 | SiLU and multiply | 0.976 | 0.686 |
| 48×48 | Full feed-forward layer | 22.350 | 22.068 |
| 64×64 | SiLU and multiply | 1.573 | 1.012 |
| 64×64 | Full feed-forward layer | 38.677 | 37.541 |

[Summary](../samples/mjhq-dev20-fused-silu-Cnw7pz4K/summary.json) · [Raw timings and hashes](../samples/mjhq-dev20-fused-silu-Cnw7pz4K/timings.jsonl) · [Activation audit](../samples/mjhq-dev20-fused-silu-Cnw7pz4K/activations.json) · [Real-input replay](../samples/mjhq-dev20-fused-silu-Cnw7pz4K/replay.json) · [Paired benchmark script](../samples/mjhq-dev20-fused-silu-Cnw7pz4K/benchmark.py) · [Replay script](../samples/mjhq-dev20-fused-silu-Cnw7pz4K/replay.py)

## November 28, 2026 · Query/key preparation and fused rotary embeddings

**Finding.** The local 0.7B checkpoint has `attn_l2_norm=false` in all 24 transformer blocks. The learned normalization/scale branch executed zero times. Scaled dot-product attention already receives the constant 0.03125 (0.25 / √64). There is no separate Q/K scale-multiply kernel in this baseline. The active optimization target was applying rotary embeddings to both Q and K. The experimental `--experiment fused-rope` mode reads the packed QKV projection and performs both rotations in one Metal dispatch. It preserves intermediate FP16 rounding and uses the existing cosine and sine tables. Both configurations used eager SiLU and baseline CPU resize.

**Component profile.** Three real smoke prompts after warmup, recording all 24 blocks at all 14 scales. Times below are medians in milliseconds per image. The combined row times the whole region with one pair of synchronization barriers per block. The detailed rows use separate barriers around table construction and application. These were separate runs, so the rows need not add up.

| Region | Eager, all scales | Fused, all scales | Eager, final 64×64 | Fused, final 64×64 |
| --- | ---: | ---: | ---: | ---: |
| Q/K preparation, combined | 358.1 | 195.9 | 99.5 | 53.0 |
| Build rotary tables | 161.7 | 166.4 | 35.5 | 34.6 |
| Apply rotations to Q and K | 247.3 | 100.6 | 70.8 | 17.6 |

Within matched component profiles, median savings were 137.9 ms/image for the combined region over all scales and 46.5 ms at the final grid. The corresponding rotary-application savings were 149.4 ms and 52.0 ms.

**End-to-end.** M3 Max, MPS FP16 on PyTorch 2.15.0, batch 1, 1024×1024, default checkpoint without an EMA override, CFG 4.5. The 20 MJHQ development prompt/seed pairs ran three times per mode in one resident model. Each mode warmed once, then ran first in 30 of the 60 adjacent pairs. Timing covered text encoding through image generation. Image transfer for verification, hashing, PNG writes, and profiling barriers were outside these measurements. All power samples showed AC. Memory pressure varied between normal and warning.

| Metric | Eager | Fused rotary |
| --- | ---: | ---: |
| Median seconds per image | 8.913 | 8.632 |
| Mean seconds per image | 9.088 | 8.870 |
| Aggregate images per second | 0.1100 | 0.1127 |
| Seconds per 20-prompt pass | 175.66, 184.32, 185.27 | 171.97, 184.10, 176.13 |

The pooled median speedup was 1.033×. The median **within-pair** saving was 0.184 s/image, with fused faster in 40/60 pairs. A 95% percentile bootstrap interval ranged from 0.059 to 0.287 s saved, resampling the 20 prompt IDs with their three trials together (20,000 resamples). The three individual pass medians of paired savings were +0.184, −0.110, and +0.340 s/image. Treat the exact gain as specific to this run.

**Exactness and decision.** All Q and K results agreed bit-for-bit for 336 calls on the landscape smoke prompt (1,437,696,000 combined FP16 elements). All 60 paired raw output tensors and RGB hashes matched. All 20 saved PNG pairs were byte-identical and matched the earlier baseline files, so the prior mean CLIP of 0.3283 and FID-20 of 248.62 apply to both. Keep fused rotary as a candidate for the held-out comparison. A separate test could reuse rotary tables across blocks within a scale; this experiment measured their construction cost only.

[Per-prompt timing summary](../samples/mjhq-dev20-qk-oTRyVqPR/summary.json) · [Raw timings and hashes](../samples/mjhq-dev20-qk-oTRyVqPR/timings.jsonl) · [Q/K equality audit](../samples/mjhq-dev20-qk-oTRyVqPR/activations.json) · [Component summary](../samples/mjhq-dev20-qk-oTRyVqPR/component-summary.json) · [Raw component timings](../samples/mjhq-dev20-qk-oTRyVqPR/components.json) · [Benchmark](../samples/mjhq-dev20-qk-oTRyVqPR/benchmark.py) · [Component profiler](../samples/mjhq-dev20-qk-oTRyVqPR/measure_components.py)

## New experiment entries

Append a dated entry for each comparison. Link the run directories so the result can be reproduced. Local sample artifacts are stored under `samples/` in the machine that ran the experiment.

| Field | Record |
| --- | --- |
| Date, revision, change | Commit or working-tree changes, candidate, baseline, and the question tested |
| Setup | Device, precision, checkpoint, prompt manifest and seeds, batch size, warmups, trials, and relevant background load |
| Runtime and memory | Baseline and candidate median s/image, speedup, individual pass times, images/s, sampled peak GiB, and relevant stage timings |
| Quality | Mean CLIP and largest per-prompt changes, generation FID with sample count and reference set, and paired-image observations |
| Evidence and decision | Paths to raw results, images and scores, interpretation, and whether to keep, repeat, or drop the change |

## November 28, 2026 · Within-scale rotary-table reuse

The first guarded burst audited the landscape smoke prompt, with separate conditional and unconditional rows. Independently computed FP16 sine and cosine tables matched the first block bit-for-bit for all 24 blocks at each of 14 scales (336 comparisons, including the text stage and masked final grid). The candidate reuses both the rotary tables and the corresponding position construction within a scale. The audit establishes that reuse is valid on this prompt. Paired image comparisons and speed measurements are recorded separately below as they become available.

[Per-block comparisons](../samples/overnight-exact-01/tables.jsonl) · [Paired raw and RGB hashes](../samples/overnight-exact-01/pairs.jsonl) · [Five-second machine readings](../samples/overnight-exact-01/conditions.jsonl) · [Supervisor decisions](../samples/overnight-exact-01/bursts.jsonl)

**Smoke screen.** On all five smoke prompts, eager and fused rotary with table reuse produced identical raw tensors and RGB bytes. Median prompt-to-image time was 8.419 s eager and 8.282 s with the candidate. The paired saving was 0.137 s (five-prompt bootstrap interval −0.045 to +0.316 s). Aggregate throughput was 0.1190 and 0.1208 images/s, with pass totals of 42.02 and 41.39 s. Sampled Metal peaks were 10.881 and 10.889 GiB. The burst took 121 s including model load, audit and warmups. AC held and thermal state stayed nominal. Two consecutive memory-warning samples cleared without triggering a pause. This screen establishes exactness on the smoke set. The development comparison isolates the incremental effect of reuse against fused rotary alone.

<!-- overnight-exact-01:screen-tables:10 -->
**screen-tables · rope vs. tables.** The timing interval includes zero. 10/10 paired raw tensors and RGB outputs matched across 5 unique prompts. Median prompt-to-image latency was 7.719 vs. 7.713 s, a 1.001× ratio. Median paired saving was -0.018 s (-0.070 to +0.005 s, prompt bootstrap 95%). Aggregate throughput was 0.1284 vs. 0.1278 images/s. Pass totals were 39.93, 37.96 vs. 40.15, 38.10 s. Sampled Metal peaks were 12.522 and 12.522 GiB. [Timing summary](../samples/overnight-exact-01/screen-tables-summary.json)

## November 28, 2026 · Final-grid attention layout and RMS normalization

On the landscape smoke prompt, replayed one real final-grid attention call (2 guidance rows, 24 heads, 4,096 queries, 9,750 keys, head width 64) and a block-13 RMSNorm input (2 × 4,096 × 1,536). Seven synchronized timings per implementation followed three warmups, rotating execution order. These figures apply to individual operations.

| Operation | Original | Alternative | Bit-identical on captured input |
| --- | ---: | ---: | --- |
| Scaled dot-product attention, make Q/K/V contiguous | 56.72 ms | 56.73 ms | Yes |
| Same attention, split queries into four 1,024-token calls | 56.72 ms | 61.79 ms | Yes |
| RMSNorm, PyTorch functional RMSNorm in FP32 and original FP16 weight multiply | 3.57 ms | 3.22 ms | Yes |
| RMSNorm, keep eager variance and reciprocal square root, fuse normalization, FP16 rounding and weight multiply | 3.57 ms | 1.41 ms | Yes |

The layout change broke even and tiling cost 5.08 ms per call. Keep the existing attention path. The RMSNorm kernel saved 2.16 ms on this input. HART calls the block norm 48 times at the final grid alone. The roughly 0.10 s saving implied by that multiplication is an estimate. Test the full generator with a separate incremental comparison before selecting the finalist. [Real-input measurements](../samples/overnight-exact-01/probes.jsonl) · [Probe implementation](../samples/overnight-exact-01/probe.py)

<!-- overnight-exact-01:smoke-silu:5 -->
**smoke-silu · baseline vs. rope-silu.** Seeded smoke check passed. 5/5 paired raw tensors and RGB outputs matched across 5 unique prompts. Median prompt-to-image latency was 8.138 vs. 7.965 s, a 1.022× ratio. Median paired saving was +0.119 s (+0.061 to +0.173 s, prompt bootstrap 95%). Aggregate throughput was 0.1252 vs. 0.1271 images/s. Pass totals were 39.93 vs. 39.33 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/overnight-exact-01/smoke-silu-summary.json)

<!-- overnight-exact-01:screen-silu:5 -->
**screen-silu · rope vs. rope-silu.** Partial comparison. 5 of 10 pairs completed. 5/5 paired raw tensors and RGB outputs matched across 5 unique prompts. Median prompt-to-image latency was 7.508 vs. 7.483 s, a 1.003× ratio. Median paired saving was +0.030 s (-0.071 to +0.074 s, prompt bootstrap 95%). Aggregate throughput was 0.1325 vs. 0.1328 images/s. Pass totals were 37.73 vs. 37.65 s. Sampled Metal peaks were 11.272 and 11.272 GiB. [Timing summary](../samples/overnight-exact-01/screen-silu-summary.json)

**First thermal pause.** macOS reported fair thermal state 228 seconds into the combined rotary/SiLU burst. AC remained connected and memory pressure was normal. The supervisor released the worker and retained all five smoke pairs and five completed development pairs. Recovery requires five continuous minutes at nominal thermal state and normal pressure. Following this observation, subsequent bursts are limited to three minutes with the original five-minute cooldown. Warmups run once per distinct mode in each new resident process. A second resource-triggered pause ends the session.

<!-- overnight-exact-01:screen-silu:10 -->
**screen-silu · rope vs. rope-silu.** The timing interval includes zero. 10/10 paired raw tensors and RGB outputs matched across 5 unique prompts. Median prompt-to-image latency was 7.628 vs. 7.644 s, a 0.998× ratio. Median paired saving was +0.040 s (-0.071 to +0.074 s, prompt bootstrap 95%). Aggregate throughput was 0.1297 vs. 0.1303 images/s. Pass totals were 37.73, 39.35 vs. 37.65, 39.13 s. Sampled Metal peaks were 11.272 and 11.272 GiB. [Timing summary](../samples/overnight-exact-01/screen-silu-summary.json)

**Whole-model RMSNorm audit.** On the landscape smoke prompt, the Metal tail matched the eager RMSNorm output bits on all 672 transformer calls, including both uses in each of 24 blocks at all 14 scales. The kernel retains the PyTorch FP32 variance reduction and reciprocal square root. It rounds the normalized value to FP16 before applying the learned weight. [Counts by sequence length](../samples/overnight-exact-01/rms-audit.json)

<!-- overnight-exact-01:smoke-rms:5 -->
**smoke-rms · baseline vs. rope-rms.** Seeded smoke check passed. 5/5 paired raw tensors and RGB outputs matched across 5 unique prompts. Median prompt-to-image latency was 8.241 vs. 7.868 s, a 1.047× ratio. Median paired saving was +0.374 s (+0.226 to +0.385 s, prompt bootstrap 95%). Aggregate throughput was 0.1225 vs. 0.1280 images/s. Pass totals were 40.81 vs. 39.07 s. Sampled Metal peaks were 10.874 and 10.874 GiB. [Timing summary](../samples/overnight-exact-01/smoke-rms-summary.json)

<!-- overnight-exact-01:screen-rms:3 -->
**screen-rms · rope vs. rope-rms.** Partial comparison. 3 of 10 pairs completed. 3/3 paired raw tensors and RGB outputs matched across 3 unique prompts. Median prompt-to-image latency was 7.619 vs. 7.497 s, a 1.016× ratio. Median paired saving was +0.320 s (+0.027 to +0.321 s, prompt bootstrap 95%). Aggregate throughput was 0.1306 vs. 0.1345 images/s. Pass totals were 22.97 vs. 22.31 s. Sampled Metal peaks were 11.506 and 10.874 GiB. [Timing summary](../samples/overnight-exact-01/screen-rms-summary.json)

<!-- overnight-exact-01:screen-rms:10 -->
**screen-rms · rope vs. rope-rms.** Timing favors the candidate on this sample. 10/10 paired raw tensors and RGB outputs matched across 5 unique prompts. Median prompt-to-image latency was 7.785 vs. 7.580 s, a 1.027× ratio. Median paired saving was +0.241 s (+0.156 to +0.257 s, prompt bootstrap 95%). Aggregate throughput was 0.1288 vs. 0.1321 images/s. Pass totals were 37.97, 39.68 vs. 37.11, 38.58 s. Sampled Metal peaks were 11.506 and 11.256 GiB. [Timing summary](../samples/overnight-exact-01/screen-rms-summary.json)

## November 29, 2026 · Eight-step diffusion replay and finalist selection

Replayed the landscape prompt’s real 8,192 × 1,536 conditioning tensor through the full eight-step sampler. Reset the MPS RNG to the same state for each mode, synchronized the sampler boundaries, and rotated mode order. After two warmups, three timed replays per mode gave 696.84 ms eager, 670.22 ms when reusing the conditioning projection across the eight steps, and 654.70 ms when also embedding only one timestep row and broadcasting it. The conditioning-only change preserved both output bytes and final RNG state in 3/3 replays. Its median 26.62 ms component saving is about 0.3% of an eight-second image. The one-row timestep variant changed the latent on all three replays despite identical final RNG state. Keep the original sampler for full-image confirmation. [Replay data](../samples/overnight-exact-01/diffusion-probe.json) · [Replay script](../samples/overnight-exact-01/diffusion_probe.py)

**Selected for confirmation.** Use `--experiment fused-rope --fused-rmsnorm`. RMSNorm saved a paired median of 0.241 s over fused rotary alone (95% prompt-bootstrap interval 0.156–0.257 s) on five fixed development prompts, twice each. All ten pairs matched the earlier eager archive at raw-tensor and RGB level. The same combination matched eager on all five separate smoke prompts. The two other additive changes, shared rotary tables and fused SiLU, had timing intervals spanning zero. The finalist uses the usual rotary tables and eager SiLU. [Selection](../samples/overnight-exact-01/finalist.json) · [Archive checks](../samples/overnight-exact-01/archive-check.json)

**Final-grid indexing profile.** Instrumented only the separate eager warmup on the first 20-prompt confirmation pass. At the default single MaskGIT iteration, allocating masks and orders took 0.74 ms, selecting positions and gathering the transformer input took 2.61 ms, the first masked rotary-position lookup took 3.13 ms, and scattering the output tokens took 0.62 ms. These synchronized intervals totaled 7.11 ms on one real prompt, about 0.09% of an eight-second image even if all four intervals disappeared. Leave the existing indexing and NumPy sampling order intact. [Stage intervals](../samples/overnight-exact-01/final-index.json) · [Warmup instrumentation](../samples/overnight-exact-01/final_index.py)

<!-- overnight-exact-01:confirm:9 -->
**confirm · baseline vs. rope-rms.** Partial comparison. 9 of 60 pairs completed. 9/9 paired raw tensors and RGB outputs matched across 9 unique prompts. Median prompt-to-image latency was 7.951 vs. 7.609 s, a 1.045× ratio. Median paired saving was +0.296 s (+0.197 to +0.397 s, prompt bootstrap 95%). Aggregate throughput was 0.1258 vs. 0.1313 images/s. Pass totals were 71.52 vs. 68.56 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/overnight-exact-01/confirm-summary.json)

<!-- overnight-exact-01:confirm:18 -->
**confirm · baseline vs. rope-rms.** Partial comparison. 18 of 60 pairs completed. 18/18 paired raw tensors and RGB outputs matched across 18 unique prompts. Median prompt-to-image latency was 7.912 vs. 7.581 s, a 1.044× ratio. Median paired saving was +0.332 s (+0.272 to +0.385 s, prompt bootstrap 95%). Aggregate throughput was 0.1266 vs. 0.1320 images/s. Pass totals were 142.17 vs. 136.35 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/overnight-exact-01/confirm-summary.json)

**First complete finalist pass.** All 20 raw output tensors and RGB buffers matched eager in the first pass. All 20 candidate PNG files and all 20 newly generated eager PNG files matched the originally scored baseline files byte-for-byte. The development mean CLIP cosine 0.3283 and generation FID-20 248.62 therefore apply to the finalist. Eager took 7.912 s/image versus 7.546 s/image for the candidate (median latencies, 1.048×). The paired saving was 0.332 s/image, with the candidate faster on 20/20 prompts. The prompt-level bootstrap interval was 0.275–0.385 s saved on this pass. [PNG and tensor verification](../samples/overnight-exact-01/archive-check.json)

<!-- overnight-exact-01:confirm:27 -->
**confirm · baseline vs. rope-rms.** Partial comparison. 27 of 60 pairs completed. 27/27 paired raw tensors and RGB outputs matched across 20 unique prompts. Median prompt-to-image latency was 7.951 vs. 7.591 s, a 1.047× ratio. Median paired saving was +0.345 s. Aggregate throughput was 0.1264 vs. 0.1321 images/s. Pass totals were 157.81, 55.87 vs. 151.04, 53.38 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/overnight-exact-01/confirm-summary.json)

<!-- overnight-exact-01:confirm:36 -->
**confirm · baseline vs. rope-rms.** Partial comparison. 36 of 60 pairs completed. 36/36 paired raw tensors and RGB outputs matched across 20 unique prompts. Median prompt-to-image latency was 7.948 vs. 7.572 s, a 1.050× ratio. Median paired saving was +0.331 s. Aggregate throughput was 0.1264 vs. 0.1322 images/s. Pass totals were 157.81, 126.93 vs. 151.04, 121.30 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/overnight-exact-01/confirm-summary.json)

<!-- overnight-exact-01:confirm:45 -->
**confirm · baseline vs. rope-rms.** Partial comparison. 45 of 60 pairs completed. 45/45 paired raw tensors and RGB outputs matched across 20 unique prompts. Median prompt-to-image latency was 7.951 vs. 7.591 s, a 1.047× ratio. Median paired saving was +0.345 s. Aggregate throughput was 0.1262 vs. 0.1320 images/s. Pass totals were 157.81, 158.89, 39.84 vs. 151.04, 152.15, 37.82 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/overnight-exact-01/confirm-summary.json)

## November 29, 2026 · Overnight result

[Read the standalone morning report](morning-report.html) · [Session summary](../samples/overnight-exact-01/session-summary.json) · [Balanced pass statistics](../samples/overnight-exact-01/completed-passes.json)

**Fastest tested configuration.** FP16 batch 1, fused rotary plus the fused RMSNorm tail, eager SiLU, CPU resize and eight diffusion steps. The 2 complete 20-prompt passes covered 40 matched pairs. Eager had median latency 7.948 s and the finalist 7.600 s, a 1.046× ratio. Median paired saving was 0.331 s/image (95% prompt-level bootstrap interval 0.297–0.366 s), with the finalist faster in 39/40 pairs. Throughput was 0.1263 vs. 0.1319 images/s on the complete passes.

**Exactness.** Across all 45 completed confirmation pairs the raw tensors and RGB buffers matched, including comparison with the archived eager hashes. All 20 saved candidate and eager PNG pairs also matched the scored baseline byte-for-byte. The development CLIP cosine of 0.3283 and generation FID-20 of 248.62 carry forward from those identical files. The remaining window could not accommodate the next cooldown, warmups and complete timing pair. The finalist completed 45/60 development pairs. The fresh held-out prompts and reference images are ready; no held-out score was produced.

**MacBook.** 30.89 cumulative benchmark-load minutes in 11 bursts, 84.52 minutes wall time. Active thermal samples were {'nominal': 355, 'fair': 1}. AC was present in 964/964 monitor samples. There were 4 warning and 0 critical memory samples. The first fair thermal reading under load stopped the worker. Subsequent bursts used a three-minute ceiling and at least five minutes idle. The session stopped within the approved 90-minute window. Recorded supervisor outcome: `insufficient time for cooldown, warmups and a complete pair`. Full active readings, pause history and timing pairs remain available in the linked raw files.

## November 29, 2026 · Sensitivity to run order

The median saving was 0.357 s when eager ran first and 0.313 s when fused rotary plus RMSNorm ran first. Each order covered all 20 prompts. Averaging the two runs for each prompt, the finalist saved time on all 20, from 0.171 to 0.551 s/image. Each of the ten MJHQ categories also had a positive paired median across its four comparisons. With only two prompts per category, the category figures are descriptive. The analysis uses the two complete passes and the original timing records. [Results by order, pass, category and prompt](../samples/overnight-exact-01/run-order-check.json)

**Decoder opportunity from source inspection.** The image decoder took 0.825 s/image in the earlier traced profile. Its four nearest-neighbor upsampling operations each feed a 3×3 convolution. At batch 1 and FP16, the four upsampled tensors have logical sizes of 20, 40, 160 and 320 MiB. The final two account for 480 of the 540 MiB. Actual memory traffic and time saved require measurement. In a future GPU window, time the last two upsample/convolution pairs on a real decoder latent and compare the resulting FP16 activations byte-for-byte before trialing a fused implementation. [Decoder and upsampling code](../hart/modules/networks/basic_vae.py) · [Checkpoint configuration](../checkpoints/hart-0.7b-1024px/tokenizer/config.json)

**Held-out scoring recovery.** A stop after saving the last image pair could leave the CPU scoring step unfinished. The experiment runner can now resume CLIP and FID directly from the saved PNGs under the resource guard. Three simulated cases covered incomplete generation, complete generation with scores pending, and an already scored set. The score file is published by atomic rename after both metrics finish. No new images or scores were produced by this check. [Comparison driver](../samples/overnight-exact-01/continue.py) · [Scorer](../samples/overnight-exact-01/quality.py)

## November 29, 2026 · Morning confirmation and held-out evaluation

Resumed from 45 completed development pairs on AC, at nominal thermal state and normal memory pressure. The new session uses three-minute bursts, at least five minutes of cooldown, and the original resource stop rules. The [morning measurements](../samples/morning-exact-02/pairs.jsonl) include the earlier records so that each completed pair is counted once.

<!-- morning-exact-02:confirm:54 -->
**confirm · baseline vs. rope-rms.** Partial comparison. 54 of 60 pairs completed. 54/54 paired raw tensors and RGB outputs matched across 20 unique prompts. Median prompt-to-image latency was 7.948 vs. 7.600 s, a 1.046× ratio. Median paired saving was +0.352 s. Aggregate throughput was 0.1260 vs. 0.1319 images/s. Pass totals were 157.81, 158.89, 111.95 vs. 151.04, 152.15, 106.25 s. Sampled Metal peaks were 11.248 and 11.256 GiB. [Timing summary](../samples/morning-exact-02/confirm-summary.json)

<!-- morning-exact-02:confirm:60 -->
**confirm · baseline vs. rope-rms.** Timing favors the candidate on this sample. 60/60 paired raw tensors and RGB outputs matched across 20 unique prompts. Median prompt-to-image latency was 7.959 vs. 7.618 s, a 1.045× ratio. Median paired saving was +0.352 s (+0.324 to +0.389 s, prompt bootstrap 95%). Aggregate throughput was 0.1258 vs. 0.1317 images/s. Pass totals were 157.81, 158.89, 160.28 vs. 151.04, 152.15, 152.47 s. Sampled Metal peaks were 11.248 and 11.256 GiB. [Timing summary](../samples/morning-exact-02/confirm-summary.json)

<!-- morning-exact-02:held:12 -->
**held · baseline vs. rope-rms.** Partial comparison. 12 of 20 pairs completed. 12/12 paired raw tensors and RGB outputs matched across 12 unique prompts. Median prompt-to-image latency was 7.802 vs. 7.616 s, a 1.024× ratio. Median paired saving was +0.370 s (+0.279 to +0.409 s, prompt bootstrap 95%). Aggregate throughput was 0.1272 vs. 0.1327 images/s. Pass totals were 94.32 vs. 90.42 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/morning-exact-02/held-summary.json)

<!-- morning-exact-02:held:20 -->
**held · baseline vs. rope-rms.** Timing favors the candidate on this sample. 20/20 paired raw tensors and RGB outputs matched across 20 unique prompts. Median prompt-to-image latency was 7.852 vs. 7.616 s, a 1.031× ratio. Median paired saving was +0.370 s (+0.305 to +0.384 s, prompt bootstrap 95%). Aggregate throughput was 0.1266 vs. 0.1324 images/s. Pass totals were 158.00 vs. 151.06 s. Sampled Metal peaks were 11.248 and 11.249 GiB. [Timing summary](../samples/morning-exact-02/held-summary.json)

**Quality confirmation.** Verified the 60 development pairs against the archived eager tensor/RGB hashes and all 20 development PNG pairs against the originally scored files. The 20 held-out MJHQ IDs were disjoint from development and all 20 new raw tensors, RGB buffers and saved PNGs matched. CPU CLIP ViT-B/32 gave a held-out mean cosine of **0.3429**. Clean-FID Inception v3 gave **generation FID-20 of 262.59** against the 20 matching held-out reference images. Both modes share those measured scores because their images were byte-identical. The development scores remain CLIP **0.3283** and FID-20 **248.62**. The 15 newly completed development pairs all favored the finalist, with a median paired saving of 0.385 s. [Verified counts and paired results](../samples/morning-exact-02/validated.json) · [Held-out quality and individual CLIP scores](../samples/morning-exact-02/held-quality.json)

## November 29, 2026 · Decoder on real HART latents

Captured the input to the VAE from one development prompt and one held-out prompt. Standalone eager decoding reproduced each original FP16 image hash. Each decoder layout had three warmups and six timed replays per latent, rotating the order. Values below are whole-decoder medians in milliseconds.

| Decoder layout | Development latent | Held-out latent | Same FP16 output on both? |
| --- | ---: | ---: | --- |
| Original | 749.3 | 752.4 | Yes |
| Expand spatial dimensions in NHWC order at the last two resizes | 814.8 | 810.4 | Yes |
| Channels-last decoder weights and input | 824.6 | 829.9 | Yes |

**Keep the original decoder.** Isolated median times on the two latents were 2.2–2.3 ms for nearest-neighbor resize to 512² and 4.0–4.1 ms to 1024². The following convolutions took 36.8–36.9 ms and 37.4–37.5 ms. Rewriting each resize/convolution as four equivalent coarse filters changed 38–44% of FP16 values on the tested activation patches. That candidate failed the exactness check before image timing. [Raw decoder measurements](../samples/morning-exact-02/decoder.json)

## November 29, 2026 · Attention-cache lifetime and Metal projection replay

**Memory.** During the final 64×64 pass, each transformer layer can release its keys and values as soon as its attention calculation finishes. In separate warmups with the allocator cache cleared, the sampled peak live tensor allocation fell from **8.174 to 6.789 GiB**. The driver peak fell from **11.248 to 10.873 GiB**. The peaks were sampled every 10 ms on one prompt per configuration. Five paired development images matched the eager FP16 and RGB hashes. The paired time savings ranged from −0.325 to +0.391 s and the median was +0.049 s, with 3/5 faster. This supports an optional memory optimization. In a separate check, dropping the training-only 9750×9750 attention mask freed 184 MiB of live allocations and preserved one image. The mask was removed only in the probe. [Cache measurements and individual pairs](../samples/morning-exact-02/cache-probe.json)

**Linear backend screen.** A real feed-forward gate projection from transformer block 13 used activations of shape 2×4096×1536. On a six-replay median, the default took 12.31 ms and the Metal-preference process took 11.21 ms. The entire projection output matched bit-for-bit. Differences between processes and the limited workload make the full prompt-to-image timing decisive. [Raw projection replays](../samples/morning-exact-02/matmul.json)

**Full-image backend comparison.** Timed the same five development prompts twice in fresh processes, reversing which process-level backend ran first. Each process warmed up before timing. All ten comparisons matched the archived FP16 and RGB hashes. The isolated projection saving did not carry through to the full model. Forcing `PYTORCH_MPS_PREFER_METAL=1` won 5/10 comparisons and had a median paired saving of −0.025 s (95% prompt bootstrap −0.035 to +0.019 s). Keep the default backend. [Whole-image samples](../samples/morning-exact-02/backend-rows.jsonl)

**Implementation check.** The Mac sampler now accepts `--release-final-kv`. Its normal argument parser, model loader and generator reproduced the archived FP16/RGB outputs on two consecutive held-out prompts, and all layers had cleared their key/value tensors after each image. The default retains the original cache lifetime. [Held-out checks](../samples/morning-exact-02/release-cli-check.json)

## November 29, 2026 · Further normalization experiments

**Fuse the FP16 cast and square.** A Metal kernel reading FP16 and writing the squared FP32 value removed one intermediate tensor while keeping the original mean reduction. All 672 intermediate normalization outputs on one real image matched the finalist, and all ten timed development pairs matched the archived raw and RGB hashes. It won five comparisons. The median paired saving was −0.010 s/image (95% prompt bootstrap −0.085 to +0.150 s). Keep the existing fused RMSNorm tail. [Activation audit](../samples/morning-exact-02/norm-audit.json) · [Full-image measurements](../samples/morning-exact-02/norm-pairs.jsonl)

**Native RMSNorm and rounding.** The built-in weighted operation took 0.437 ms versus 1.382 ms for the finalist on a 2×4096×1536 final-grid activation. It changed 3,206,156 of 12,582,912 FP16 values. Running unweighted RMSNorm, casting to FP16, and then applying the learned weight reproduced all 672 reference outputs in a prompt. Both native input variants (FP16 and explicit FP32) passed that check. [Weighted replay](../samples/morning-exact-02/native-rms.json) · [Intermediate checks](../samples/morning-exact-02/native-rms-rounding.json)

**Whole-image native RMSNorm result.** Both variants matched all ten development comparisons (five prompts in opposite orders) and two fresh held-out warmup prompts. Applying the FP16 weight separately made both alternatives slower than the fused-tail finalist. With native FP16 input, the median paired time **increased by 0.173 s** (95% prompt bootstrap 0.118–0.288 s slower). With explicit FP32 input it **increased by 0.216 s** (0.208–0.254 s slower). Each alternative won 2/10 comparisons. Retain fused rotary plus the existing fused RMSNorm tail. [Full-image normalization comparisons](../samples/morning-exact-02/native-summary.json)

**Morning closeout.** Stopped at 9:07 a.m. ET after 27.26 minutes of supervised load over 87.41 minutes wall time. The guard launched 13 bursts, including one decoder setup attempt whose reference lookup selected the wrong experiment record. After correcting the lookup, both real latents reproduced their recorded eager hashes before timing. AC was present in all 994 readings. All 310 active thermal readings were nominal. The 37 fair readings occurred during idle monitoring. There were ten memory-warning readings and zero critical readings. No resource pause or serious/critical thermal event occurred in this window. All workers exited. [Session totals](../samples/morning-exact-02/session-summary.json) · [Final morning report](morning-report.html)

## November 29, 2026 · Merged performance runner smoke test

Ran the MJHQ shell wrapper on the M3 Max at revision `02a4fc7` with FP16, batch 1, and the stored checkpoint weights. The first attempt completed two baseline trials and stopped during the finalist run after 30 seconds of elevated memory pressure. The thermal state was nominal. After five minutes of normal conditions, the retry completed both modes and exited successfully.

The retry built a ten-category manifest and timed its first prompt at the same seed in both modes. Each mode ran one untimed peak-memory generation, one untraced timed pass, and one traced diagnostic pass. Baseline took 7.727 s end to end (7.405 s generation), and fused rotary plus the fused RMSNorm tail took 7.301 s (7.106 s generation). Both sampled driver peaks were 11.217 GiB. Verified both summary rows, matching prompt IDs and seeds, and nine resize fallback events per diagnostic pass. This single timing pair checks runner functionality. Image equality, FID and CLIP were outside this run. [Summary CSV](../evaluation-results/partial-b1-20261129-110905-retry/matrix/summary.csv) · [Raw trials](../evaluation-results/partial-b1-20261129-110905-retry/matrix/trials.csv)

## November 29, 2026 · 100-prompt MJHQ evaluation attempt

Prepared 100 MJHQ prompts, ten per category, with seed 1 and the interleaved selector. All IDs were disjoint from the earlier development and held-out sets. Verified the 100 matching 1024×1024 reference JPEGs against their official ZIP entries. The intended comparison used batch 1, FP16, no EMA, two warmups per model, and one timed generation per prompt per model.

The first attempt saved two baseline images and stopped after 30 seconds of continuous macOS memory warning. After five minutes of normal readings, a retry allowed two minutes of continuous memory warning. It saved 14 readable baseline images before the thermal state reached fair, about 51 seconds into the final memory warning. The two attempts began with the same prompt IDs. AC power remained connected. Neither attempt reached the finalist or scoring, so this run has no paired latency, peak-memory comparison, CLIP, or FID-100 result.

[Prompt manifest](../samples/mjhq-eval100-inputs/prompts.jsonl) · [Resource readings](../samples/mjhq-eval100-inputs/conditions.jsonl) · [Saved baseline images](../evaluation-results/mjhq100-b1-retry/matrix/quality/00-baseline-float16-no-ema-b1/)

## November 29, 2026 · Completed 100-prompt MJHQ comparison

Evaluated all 100 prompts from the interrupted attempt in ten-prompt blocks at batch 1 on the M3 Max. Each model received the same prompt and seed, with two untimed warmups per worker. The fused rotary + RMSNorm configuration reproduced all 100 baseline RGB images pixel-for-pixel. Each model scored mean CLIP cosine 0.32553 and generation FID-100 178.057 against the 100 matching references.

Median end-to-end latency fell from 8.841 s to 8.202 s (1.078×), and p95 fell from 10.022 s to 9.619 s. The finalist won 87/100 prompt comparisons with a median paired saving of 0.588 s (95% prompt-bootstrap interval 0.459–0.717 s). Aggregate throughput rose from 0.1114 to 0.1197 images/s. Both sampled peak Metal allocations rounded to 12.483 GiB. The blocked run took 84.5 minutes including model reloads, warmups, cooldowns and CPU scoring. AC stayed connected and no block required a resource-triggered interruption.

[Evaluation digest](results/mjhq100/README.md) · [Per-prompt results](results/mjhq100/trials.csv) · [Machine-readable summary](results/mjhq100/summary.json)

## November 30, 2026 · Compression tooling and MPS integer kernels

**Setup.** Apple M2 Pro, 16 GiB unified memory, PyTorch 2.15.0 on MPS, FP16. Branch `chris/compression` from `dd79f4c`, uncommitted. Goal: apply Lab 2 pruning and Lab 4 quantization to HART and measure size, quality and latency on the 20-prompt development set before using the 100-prompt evaluation set.

**Tooling.** [`hart/compression/`](../hart/compression/) holds calibration hooks, magnitude/Wanda unstructured pruning, structured SwiGLU channel pruning with optional bias compensation, the Lab 4 group quantizer, and a per-Linear AWQ scale search. Recipes are strings such as `ffn=0.25,w=4,g=128`. [`evaluation/compression_eval.py`](../evaluation/compression_eval.py) runs recipes on a manifest with CLIP and clean-FID. [`profile_mps_matrix.py`](../evaluation/profile_mps_matrix.py) and the MJHQ wrapper accept `--compression`, `--calibration` and `--release-final-kv`. Calibration uses 20 hand-written prompts, two per MJHQ category, disjoint from dev20 and eval100. [Calibration prompts](../evaluation/prompts/calib20.jsonl)

**Inventory.** The 24 transformer blocks hold 680M of HART's 732M parameters. The FFNs hold 453M (62%). `qkv_proj` is applied through `F.linear` on its weight, so its input is captured with a pre-hook on the attention module.

**Integer kernels on MPS.** Microbenchmark of one 1536→4096 projection, FP16 activations:

| Tokens M | FP16 | `_weight_int8pack_mm` | `_weight_int4pack_mm` | FP16, half the output channels |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.161 ms | 0.095 ms | 0.094 ms | 0.054 ms |
| 512 | 1.159 ms | 1.458 ms | 9.539 ms | 0.628 ms |
| 8192 | 17.359 ms | 23.066 ms | 158.654 ms | 9.225 ms |

**Decision.** HART runs thousands of tokens per projection (8,192 rows at the final grid with CFG), where the integer kernels are slower than FP16. Treat quantization as a storage and quality result, simulated in FP16 as in Lab 4. Use structured pruning for latency, since halving a projection's width nearly halved its time.

## November 30, 2026 · Memory on a 16 GiB Mac

**Problem.** Dense HART took 72–83 s per image in a multi-image run, and the first calibration attempt took 97 s and about 500 s for two images. Swap reached 5.6 of 6 GiB. The Metal driver held 11.5 GiB after generation.

**Single image, `sample_mps.py`.** One bicycle prompt, no warmup. `--release-final-kv` lowered the sampled peak before the decoder from 11.25 to 9.25 GiB, and the overall peak from 11.25 to 10.87 GiB because the decoder then set the peak. The two PNGs were pixel-identical. Swap still grew from 2.4 to 6.0 GiB.

**Multi-image runs.** Dense HART, first four dev20 prompts, each configuration in a fresh process:

| Configuration | Median s/image | Per-image s | Sampled peak | Swap | Text encoding | Pixels vs. C |
| --- | ---: | --- | ---: | ---: | --- | --- |
| C: original | 36.5 | 28, 38, 43, 35 | 11.22 GiB | ~5.5 GiB | 5–9 s | reference |
| A: KV release only | 53.7 | 23, 44, 75, 63 | 11.47–12.47 GiB | up to 7.1 GiB | 4–20 s | 4/4 identical |
| B: KV release, text encoder freed | **12.6** | 12.6, 12.6, 12.6, 13.0 | **8.44 GiB** | ~4.0 GiB, falling | 0.27 s | 4/4 identical |

**Interpretation.** With Qwen2-VL resident, macOS swapped its weights out during HART generation and back in for the next prompt, which explains the 5–20 s text encoding and the slowdown across images. B encodes every prompt first, deletes the text encoder, and then generates. Its text time is measured before generation starts and is still counted in end-to-end latency. KV release alone did not help in multi-image runs. One run per configuration, so treat A's growth as unconfirmed.

**Decision.** `compression_eval.py` and calibration now default to configuration B. On this M2 Pro the dense dev20 baseline is 12.8 s/image; it is not comparable with the M3 Max's 8.8 s.

## November 30, 2026 · Weight-only quantization on dev20

**Setup.** Configuration B, batch 1, all 20 dev prompts with their manifest seeds, one warmup. Quantization covered every Linear in the 24 blocks (`qkv_proj`, `proj`, `gate_proj`, `up_proj`, `down_proj`), simulated in FP16. AWQ searched 20 exponents per layer on 512 calibration rows. Storage counts quantized weights at w + 20/128 bits, as in Lab 4. [Summary](../samples/dev20-quant/summary.csv) · [Image grid](../samples/dev20-quant/grid.png)

| Recipe | HART storage | Mean CLIP | ΔCLIP vs. dense (95% bootstrap) | FID-20 | Median s/image |
| --- | ---: | ---: | --- | ---: | ---: |
| dense | 1,397 MiB | 0.3331 | n/a | 238 | 12.84 |
| W8 AWQ, g128 | 762 MiB | 0.3281 | −0.005 [−0.011, +0.000] | 252 | 12.93 |
| W8 RTN, g128 | 762 MiB | 0.3321 | −0.001 [−0.007, +0.005] | 256 | 13.25 |
| W4 AWQ, g128 | **438 MiB** | 0.3265 | −0.007 [−0.017, +0.004] | 258 | 13.43 |
| W4 RTN, g128 | 438 MiB | 0.3276 | −0.006 [−0.017, +0.004] | 241 | 12.94 |

**Interpretation.** No setting differed measurably from dense on CLIP. FID-20 varies by tens of points between configurations with similar images, so it cannot rank them. AWQ lowered the median per-layer W4 output error from 5.8×10⁻³ to 4.6×10⁻³ (median exponent 0.3). In the grid, W4 AWQ kept dense compositions more often than W4 RTN, which turned the panda into a cartoon and the gala scene into a close-up. CLIP does not measure faithfulness to the dense image. Simulated quantization does not reduce latency or runtime memory; quantized runs peaked about 1 GiB higher than dense.

**Decision.** Carry W4 AWQ g128 forward. Measure faithfulness with an image-to-image metric if the report needs AWQ vs. RTN.

## November 30, 2026 · FFN pruning sensitivity and a failed schedule

**Smoke test.** Uniform 25% Wanda channel pruning in every block, calibrated on two prompts, lost the subject of both test prompts (the Pokémon became abstract streaks, and the panda became another animal). [Grid](../samples/smoke-compression-grid.png)

**Scan.** For each block and each ratio in steps of 1/32, pruned only that block's FFN and measured the relative change of its output on 512 calibration rows. The scan took 14 s and its error matched the real pruner (0.0277 at block 0, 25%). At 25% the mean block error was 0.187 for Wanda with bias compensation, 0.194 for Wanda, and 0.426 for magnitude. Middle blocks 8–14 were most sensitive, with block 12 the worst at 0.32. Blocks 0–1 appeared safest. [Scan](../samples/sensitivity/sensitivity.json)

**Failed schedules.** Schedules that equalized this error pruned blocks 0–1 at about 50%. On dev20 they failed:

| Recipe | HART storage | Mean CLIP | FID-20 | Median s/image |
| --- | ---: | ---: | ---: | ---: |
| 10% average schedule | 1,310 MiB | 0.210 | 373 | 12.98 |
| 20% average schedule | 1,224 MiB | 0.196 | 371 | 13.70 |

**Ablation.** First four dev prompts; dense mean CLIP 0.329. [Grid](../samples/diagnose/grid.png)

| Variant | Mean CLIP | Images |
| --- | ---: | --- |
| Only blocks 0–1 at 50%, all others dense | 0.202 | destroyed |
| 10% schedule with blocks 0–1 dense | 0.310 | coherent |
| Uniform 10% | 0.305 | coherent |
| 10% schedule, bias compensation off | 0.284 | mostly coherent |

**Cause.** Blocks 0–1 contain a few massive-activation tokens. In 512 sampled rows, the top 5 carried 36–44% of FFN output energy, with output norms up to 607 against a median of 21–44. Later blocks had no such tokens (2–3%). Bias compensation adds the mean removed-channel output to every token, and that mean is dominated by these tokens. Switching to a mean per-token error did not fix the scan: it still rated block 0 the most tolerant block (0.048 at 25%). A local FFN error therefore cannot measure the importance of the first blocks. One explanation, still untested, is that the residual stream is small there and those blocks create the tokens later layers depend on.

**Decision.** The scan now defaults to mean per-token error and `--protect 0,1`, which keeps those blocks dense and redistributes the target ratio across blocks 2–23. [Updated scan and schedules](../samples/sensitivity-token/) · [Scan code](../hart/compression/sensitivity.py)

## November 30, 2026 · Protected-block pruning schedules on dev20 (in progress)

**Setup.** Configuration B, all 20 dev prompts, compared with the dense run from the quantization sweep.

| Recipe | HART storage | Mean CLIP | FID-20 | Median s/image | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| dense | 1,397 MiB | 0.3331 | 238 | 12.84 | complete |
| 10% schedule, blocks 0–1 dense | 1,310 MiB | **0.3268** | **242** | 12.92 | complete |
| 20% schedule, blocks 0–1 dense | 1,224 MiB | 0.3089 | 274 | 13.11 | complete |
| 20% schedule + W4 AWQ g128 | | | | | stopped before scoring (swap reached 8 GiB, images took up to 58 s) |

**Interpretation so far.** Protecting blocks 0–1 restored quality: CLIP changed by −0.006, comparable to W4 quantization, against −0.12 for the failed schedule. The 10% schedule showed no measurable latency gain, consistent with removing only about 6% of HART weights. The 20% schedule (mean FFN width 3,275 of 4,096) cost more: CLIP −0.024 and FID-20 +36, still with no latency gain (13.11 s). The 20% + W4 run was stopped partway; memory pressure, not compute, set its speed.

**Memory growth within a run.** The sampled peak rose from 7.8 GiB on the first prompt to 11.1 GiB by the seventeenth. Swap grew from 3.9 to 7.0 GiB, and the last three images took 22, 31 and 49 s instead of about 12.5 s. The quantization sweep showed a smaller climb (9.1 to 10.1 GiB). The cause is unconfirmed; a likely one is the MPS caching allocator retaining blocks as prompt shapes change. Next, test `torch.mps.empty_cache()` between images before running eval100.

[Run output](../samples/dev20-prune-v2/)
