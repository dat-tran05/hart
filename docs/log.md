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

## December 1, 2026 · Overnight 01: clearing the MPS cache between images

**Setup.** Queue item 1. `evaluation/compression_eval.py` now runs `gc.collect()` and `torch.mps.empty_cache()` after every image (`--empty-cache-between-images`, on by default; `--no-empty-cache-between-images` restores the old behaviour). Dense recipe, all 20 dev prompts, configuration B, compared pixel by pixel with `samples/dev20-quant/dense`. M2 Pro, 16 GiB, code at `031e5fe` plus this change.

| Run | Peak driver memory | Swap during run | Median s/image | Images identical to earlier dense | CLIP | FID-20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier dense (no clearing) | 8.5 → 9.1 GiB, rising | not recorded | 12.84 | — | 0.3331 | 238 |
| With clearing | 6.8–7.8 GiB, flat | 3.9 → 3.6 GiB, falling | **12.71** | **20 / 20** | 0.3331 | 238 |

**Interpretation.** After clearing, the driver allocation returns to the same 2,158 MiB after every image, so nothing is retained between prompts. The climb seen earlier was allocator caching, not a leak. The output is unchanged, as expected for a cache release. The worst growth before (7.8 → 11.1 GiB) happened with pruned recipes; the next pruned run will confirm the fix there too.

**Decision.** Keep it on by default. Timing comparisons from now on use this setting; the earlier 12.84 s dense figure should be compared with 12.71 s.

[Run output](../samples/overnight/01-memfix/) · [Log](../samples/overnight/01-memfix.log)

## December 1, 2026 · Overnight 02: where HART's time goes

**Setup.** Queue item 2. New `hart/compression/profile_stages.py`: dense model, 2 dev prompts after one warm-up, configuration B with per-image cache clearing. Stage pass uses HART's own `stage_timer` (synchronized at stage boundaries only, 12.50 s/image, close to the 12.71 s untimed median). Component pass also synchronizes around every block's attention and FFN (12.85 s/image), used only for shares.

| Stage | s/image | Share of total |
| --- | ---: | ---: |
| Transformer, all 14 scales | 10.03 | 80% |
| · 64×64 (last scale) | 5.01 | 40% |
| · 48×48 | 2.24 | 18% |
| · 36×36 | 1.09 | 9% |
| · 27×27 and below (11 scales) | 1.69 | 14% |
| Residual diffusion head | 1.10 | 9% |
| VAE decoder | 1.21 | 10% |

| Inside the transformer | Attention | FFN | Other |
| --- | ---: | ---: | ---: |
| All scales | 61% | 31% | 9% |
| 64×64 scale | 3.42 s | 1.27 s | — |
| 48×48 scale | 1.37 s | 0.71 s | — |

**Interpretation.** Two thirds of the time is the last three scales, and there attention costs about twice the FFN, because each of the 2×4,096 queries at 64×64 attends to every earlier token (about 9,800 keys). FFN channel pruning can save at most 31% × 80% ≈ 25% even at 100%; the 20% schedule could save at most ~5%, and the measured gain was nil. Speed has to come from the last scales and from attention: fewer queries (guidance truncation, token reduction), fewer keys (scale-window attention, KV pruning), or skipping work at the last scales. Pruning and quantization remain the storage track.

The text-padding trim (queue item 3) was based on the assumption that padded text tokens were masked out. They are not: at inference `attn_bias` is `None`, so padded tokens are ordinary keys and removing them changes the output, while saving at most 300 of ~9,800 keys (~3% of attention). Dropped.

**Decision.** Reorder the queue: guidance truncation at late scales (V-e) and scale-window attention (K-c) move ahead of the remaining quality work.

[Profile](../samples/overnight/02-profile/dense.json) · [Log](../samples/overnight/02-profile.log)

## December 1, 2026 · Overnight 03: AWQ clipping search

**Setup.** Queue item 3. New recipe key `awq_clip=1`: after AWQ scaling, search a clipping ratio r ∈ [0.5, 1] for every (output row, input group), minimizing that group's contribution to the output error on the 512 calibration rows (AWQ's clipping step, Lin et al., Lec 13; omitted in Lab 4). The clipped weights are kept only if they lower the layer's error. Dev20, configuration B with per-image cache clearing, compared with the dense run from Overnight 01 and the W4 AWQ run from November 30.

| Recipe | HART storage | Mean layer error (relative) | Mean CLIP | FID-20 | Median s/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 1,397 MiB | 0 | 0.3331 | 238 | 12.71 |
| `w=4,g=128` (Nov 30) | 438 MiB | 0.0046 | 0.3265 | 258 | — |
| `w=4,g=128,awq_clip=1` | 438 MiB | **0.0032** | 0.3266 | 261 | 12.70 |
| `w=3,g=128` | 357 MiB | 0.0212 | 0.2693 | 310 | 12.72 |
| `w=3,g=128,awq_clip=1` | 357 MiB | **0.0120** | **0.3084** | **266** | 12.70 |

**Interpretation.** Clipping cuts layer error by 31% at W4 and 43% at W3. At W4 the images were already close to dense, and the gain does not show in CLIP or FID-20 (both within noise of W4 without clipping). At W3 it recovers most of the damage: CLIP −0.064 → −0.025 relative to dense, FID-20 310 → 266. Mean clip ratios were 0.95–0.96. Latency is unchanged, as expected for simulated quantization.

**Decision.** Use `awq_clip=1` for all sub-4-bit recipes. W3 + clip (357 MiB, 3.9× smaller than dense) is a candidate for the storage–quality curve; mixed precision (queue item 9) should start from W3 + clip.

[Run output](../samples/overnight/03-awqclip/) · [Log](../samples/overnight/03-awqclip.log)

## December 1, 2026 · Overnight 04–05: guidance truncation and scale-window attention

**Setup.** Queue items 4 and 5, the two speed ideas the profile pointed to. Both are hooks in `hart/compression/` (no model-code edits) and runtime flags of `compression_eval.py`, off by default.

* `--cfg-truncate-last K` (`guidance.py`, tag **new**; Lec 17 classifier-free guidance): at the last K scales, run only the conditional half of the CFG batch and drop the unconditional half of the KV cache. Those scales then get no guidance. HART's guidance weight grows with scale (t = 4.5 · si / 13), so this removes the strongest guidance.
* `--attn-window W` (`attention_window.py`, tag **new**; Lec 15 StreamingLLM sinks and window attention, Lec 18 Radial Attention): from the 36×36 scale on, the KV cache keeps only the 300 text tokens and the previous W scales; older scales are evicted permanently.

Gate: 4 dev prompts, CLIP within 0.01 of dense (all four passed). Then all 20 dev prompts with FID, configuration B with cache clearing, PSNR against the Overnight 01 dense images. Dense reference: 12.71 s, CLIP 0.3331, FID-20 238.

| Setting | Median s/image | vs dense | Mean CLIP | FID-20 | Mean PSNR vs dense | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 12.71 | — | 0.3331 | 238 | identical | 7.83 GiB |
| `--cfg-truncate-last 1` | **10.28** | **−19%** | 0.3324 | 240 | 31.8 dB | 7.89 GiB |
| `--cfg-truncate-last 2` | **9.18** | **−28%** | 0.3335 | 245 | 25.2 dB | 7.28 GiB |
| `--attn-window 1` | 11.50 | −10% | 0.3187 | 276 | 18.7 dB | 7.83 GiB |
| `--attn-window 2` | 12.02 | −5% | 0.3235 | 263 | 19.1 dB | 7.83 GiB |

**Interpretation.** Guidance truncation is the first optimization in this project that makes HART substantially faster. Dropping guidance at the 64×64 scale costs nothing measurable: CLIP −0.0007, FID-20 +2, and the images stay very close to dense (31.8 dB, where pruned or quantized recipes are near 10–12 dB because sampling diverges). Truncating the last two scales is 28% faster at the same CLIP and FID-20 +7 (within FID-20 noise). The late scales mostly add texture on a layout that guidance has already fixed at the coarse scales, so guidance there matters little despite its large weight.

The scale window hurts quality for small speed gains: evicting the coarse scales removes the global layout context the last scales attend to, and the saving is smaller than the attention share suggests because the window still keeps the 36×36 and 48×48 tokens (or the current scale's own 4,096 keys dominate).

**Decision.** Keep guidance truncation; next measure K = 3 and 4 and the diffusion-head variant (`--cfg-truncate-head`) to find the limit, then combine the best K with W4 AWQ and pruning. Drop the scale window as a speed method (catalogue K-c); head-wise windows (K-d) are also dropped since they would save less.

[Gate output](../samples/overnight/04-speed-gate/) · [Dev20 output](../samples/overnight/05-speed-dev20/) · [Log](../samples/overnight/05-speed-dev20.log)

## December 1, 2026 · Overnight 06: how far guidance truncation can go

**Setup.** Follow-up to Overnight 04–05. Dev20, configuration B with cache clearing, dense recipe, FID and PSNR against the Overnight 01 dense run. `--cfg-truncate-head` also runs the residual diffusion head on the conditional half (cfg = 1); it draws fewer random numbers per step, so its images differ slightly from truncation without it.

| Setting | Median s/image | vs dense | Mean CLIP | FID-20 | Mean PSNR vs dense |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 12.71 | — | 0.3331 | 238 | identical |
| last 2 scales | 9.18 | −28% | 0.3335 | 245 | 25.2 dB |
| last 2 scales + head | 8.66 | −32% | 0.3320 | **238** | 23.5 dB |
| last 3 scales | 8.65 | −32% | 0.3324 | 241 | 22.0 dB |
| last 4 scales | 8.40 | −34% | 0.3287 | 252 | 20.0 dB |

**Interpretation.** Each truncated scale saves time in proportion to its size, so the gain flattens after three scales (36×36, 48×48, 64×64): the fourth (27×27) saves 0.25 s and is the first setting where CLIP drops (−0.004) and FID-20 rises noticeably. Running the diffusion head on half the batch saves another ~0.5 s with no quality cost.

**Decision.** Use `--cfg-truncate-last 3 --cfg-truncate-head` as the speed setting for the combined recipes (expected ~8.1 s). Keep K = 2 + head as the conservative alternative.

[Output](../samples/overnight/06-cfg-limit/) · [Log](../samples/overnight/06-cfg-limit.log)

## December 1, 2026 · Overnight 07: combined speed + storage recipes

**Setup.** Queue item 5. All recipes run with `--cfg-truncate-last 3 --cfg-truncate-head` (Overnight 06). Dev20, configuration B with cache clearing, PSNR against the Overnight 01 dense images (no truncation).

| Recipe (all with truncation) | HART storage | Median s/image | vs dense 12.71 s | Mean CLIP | FID-20 | Mean PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense, no truncation (reference) | 1,397 MiB | 12.71 | — | 0.3331 | 238 | identical |
| `dense` | 1,397 MiB | 8.14 | −36% | 0.3322 | 241 | 21.3 dB |
| `w=4,g=128,awq_clip=1` | **438 MiB** | **8.13** | **−36%** | **0.3286** | 261 | 12.1 dB |
| `schedule=…ffn10.json,w=4,g=128,awq_clip=1` | 415 MiB | 7.96 | −37% | 0.3245 | 272 | 10.8 dB |
| `w=3,g=128,awq_clip=1` | 357 MiB | 8.13 | −36% | 0.3090 | 267 | 10.4 dB |

**Interpretation.** Speed and storage combine independently: quantization is simulated and does not change latency, so every recipe runs at ~8.1 s, and truncation does not change the quality cost of quantization (W4 + clip: CLIP −0.004 with or without truncation). The 10% pruning schedule saves 23 MiB and 0.17 s but costs another 0.004 CLIP and 11 FID-20; W3 saves 81 MiB at a larger quality cost. The best trade-off is W4 + clip with truncation: 3.2× smaller and 36% faster than dense, CLIP 0.3286 vs 0.3331.

**Decision.** Candidate final recipes for eval100: dense (reference), `w=4,g=128,awq_clip=1` + truncation, and one of 10%-pruned + W4 or W3 for the storage end of the curve. Next: quantize the text encoder (the largest remaining storage).

[Output](../samples/overnight/07-combined/) · [Log](../samples/overnight/07-combined.log)

## December 1, 2026 · Overnight 08: quantizing the Qwen text encoder

**Setup.** Queue item 5 (catalogue QX-a; Lec 13 AWQ for visual language models). New `hart/compression/text_encoder.py` and `--text-quant` flag: AWQ (W4, g128, with clipping search) on all 196 Linears of the Qwen2 text encoder (1.31B of its 1.54B parameters), calibrated on input rows recorded while encoding the 20 calibration prompts (`evaluation/prompts/calib20.jsonl`, disjoint from dev/eval). The 233M-parameter token embedding stays FP16 here. Dev20 with `--cfg-truncate-last 3 --cfg-truncate-head`; storage counts w + 20/g bits per quantized weight.

| Recipe (all with truncation) | Text encoder | HART | Pipeline total | Mean CLIP | FID-20 | Median s/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense, FP16 text (Overnight 07) | 2,944 MiB | 1,397 MiB | 4,341 MiB | 0.3322 | 241 | 8.14 |
| dense, W4 text | 1,095 MiB | 1,397 MiB | 2,492 MiB | 0.3298 | 240 | 8.13 |
| W4 + clip HART, FP16 text (Overnight 07) | 2,944 MiB | 438 MiB | 3,382 MiB | 0.3286 | 261 | 8.13 |
| **W4 + clip HART, W4 text** | **1,095 MiB** | **438 MiB** | **1,533 MiB** | **0.3315** | **260** | **8.13** |

**Interpretation.** The text encoder tolerates W4 AWQ: mean layer error 0.49%, and CLIP and FID-20 move within noise in both directions (−0.002 on dense HART, +0.003 on W4 HART). Text encoding takes ~0.27 s per prompt either way (simulated quantization). The full pipeline is now 2.8× smaller than the FP16 pipeline, and 36% faster, at dense-level CLIP.

**Decision.** Include W4 text quantization in the final pipeline. Next: quantize the embedding table too (`emb=1`, saves ~330 MiB more) and test W3 text.

[Output](../samples/overnight/08-textquant/) · [Log](../samples/overnight/08-textquant.log)

## December 1, 2026 · Overnight 09: text-encoder embeddings and 3-bit text encoder

**Setup.** Follow-up to Overnight 08. HART `w=4,g=128,awq_clip=1` with `--cfg-truncate-last 3 --cfg-truncate-head`; text encoder quantized with AWQ + clipping, and its 233M-parameter token embedding table also quantized with RTN at the same bits and group size (`emb=1`). Dev20.

| Text encoder | Text storage | Pipeline total | Mean text-layer error | Mean CLIP | FID-20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 (Overnight 07) | 2,944 MiB | 3,382 MiB | 0 | 0.3286 | 261 |
| W4, FP16 embeddings (Overnight 08) | 1,095 MiB | 1,533 MiB | 0.49% | 0.3315 | 260 |
| `w=4,g=128,awq=1,clip=1,emb=1` | 765 MiB | 1,203 MiB | 0.49% | 0.3306 | 276 |
| `w=3,g=128,awq=1,clip=1,emb=1` | **581 MiB** | **1,019 MiB** | 1.85% | **0.3339** | 249 |

**Interpretation.** Quantizing the embedding table and going to W3 both leave CLIP at the dense level (0.3331). FID-20 moves by ±15 between these runs in no consistent direction (276 for W4 + embeddings, 249 for W3 + embeddings), which is the noise level of a 20-image FID; it cannot separate them. The text encoder is far more robust to quantization than HART: W3 HART lost 0.024 CLIP, W3 text lost none. Conditioning features pass through HART's context projection and normalization, which likely absorbs small errors.

**Decision.** Final pipeline candidate: W4 + clip HART, W3 + clip + embeddings text encoder, truncation K = 3 + head: 1,019 MiB vs 4,341 MiB FP16 (4.3× smaller), 8.1 s vs 12.7 s (−36%). Confirm on eval100.

[Output](../samples/overnight/09-textquant2/) · [Log](../samples/overnight/09-textquant2.log)

## December 1, 2026 · Overnight 10: mixed 3/4-bit HART and least-squares refit after pruning

**Setup.** Queue items 5a and 6, dev20, all with `--cfg-truncate-last 3 --cfg-truncate-head`.

* Mixed precision (Lec 6 HAQ, simplified): new recipe key `bits=<json>` sets bits per layer. The assignment upgrades layers from W3 to W4 in order of (W3 error − W4 error) per parameter, from the per-layer AWQ errors recorded in Overnight 03, until half the parameters are W4 ([assignment](../samples/overnight/bits-w3w4-greedy.json); 67 of 120 layers, all `qkv_proj` stay W3).
* Refit (Lec 4 channel pruning with reconstruction): new recipe key `ffn_refit=1` solves each pruned block's `down_proj` and bias by ridge regression on the 512 calibration rows of its input, toward the bias-compensated weights, with the ridge strength chosen on a 20% held-out split. CPU check before the run: on independent rows, FFN error at 25% pruning fell 0.210 → 0.179 (block 4), 0.301 → 0.288 (block 12), 0.131 → 0.107 (block 20).

| Recipe | HART storage | Mean CLIP | FID-20 | Median s/image |
| --- | ---: | ---: | ---: | ---: |
| `w=4,g=128,awq_clip=1` (Overnight 07) | 438 MiB | 0.3286 | 261 | 8.13 |
| `bits=…greedy.json,w=3,g=128,awq_clip=1` (3.66 bits incl. scales) | 397 MiB | 0.3182 | 282 | 8.13 |
| `w=3,g=128,awq_clip=1` (Overnight 07) | 357 MiB | 0.3090 | 267 | 8.13 |
| `schedule=…ffn20.json` | 1,224 MiB | 0.3133 | 275 | 7.77 |
| `schedule=…ffn20.json,ffn_refit=1` | 1,224 MiB | 0.3131 | 273 | 7.78 |

**Interpretation.** The mixed assignment lands where linear interpolation between W3 and W4 would put it (CLIP 0.318 at the halfway storage point); ranking layers by their own reconstruction error does not find layers whose precision matters more for the images. The refit lowers the held-out FFN error of the pruned blocks (mean 0.172 → 0.150) but changes neither CLIP nor FID-20: as with the failed first schedules, a smaller local error does not translate into image quality, because sampling diverges anyway and the pruning loss is dominated by a few sensitive blocks. 20% pruning saves 0.36 s per image on top of truncation (−4%).

**Decision.** Neither enters the final recipe. A quality-aware mixed assignment would need an end-to-end sensitivity signal (e.g. 4-prompt CLIP per block group), which is too slow for tonight. Drop the refit as a quality fix; keep the code (off by default).

[Output](../samples/overnight/10-mixed-refit/) · [Log](../samples/overnight/10-mixed-refit.log)

## December 1, 2026 · Overnight 11: eval100 for the final configurations

**Setup.** The 100 held-out MJHQ prompts (`evaluation/prompts/mjhq-eval100.jsonl`, 10 per category, never used for tuning), configuration B with per-image cache clearing, M2 Pro 16 GiB, code at `031e5fe` plus tonight's uncommitted changes. CLIP ViT-B/32 cosine and clean-FID against the 100 matching MJHQ reference images. Paired CLIP differences use the same prompt and seed; the interval is a 5,000-sample bootstrap over prompts. Storage counts w + 20/g bits per quantized weight (FP16 elsewhere) for HART plus the Qwen text encoder.

| Configuration | HART | Text encoder | Pipeline | Median s/image | p95 s/image | Mean CLIP | Paired ΔCLIP vs dense [95% CI] | FID-100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 1,397 MiB | 2,944 MiB | 4,341 MiB | 12.72 | 12.77 | 0.3243 | — | 178.4 |
| `dense` + `--cfg-truncate-last 3 --cfg-truncate-head` | 1,397 MiB | 2,944 MiB | 4,341 MiB | **8.12** | 8.20 | 0.3227 | −0.0016 [−0.0033, +0.0002] | **177.6** |
| `w=4,g=128,awq_clip=1` + truncation + `--text-quant w=3,g=128,awq=1,clip=1,emb=1` | 438 MiB | 581 MiB | **1,019 MiB** | **8.13** | 8.19 | 0.3124 | −0.0119 [−0.0179, −0.0065] | 183.3 |

Peak sampled driver memory stayed 7.9–8.2 GiB throughout, and latency was flat across all 100 prompts (p95 within 0.1 s of the median).

**Interpretation.**

* Guidance truncation at the last three scales is a 36% latency reduction with no measurable quality cost on held-out prompts: the CLIP interval includes zero and FID-100 is unchanged (177.6 vs 178.4). This is the main speed result.
* The full pipeline is 4.3× smaller and equally fast, at a small but real quality cost: CLIP −0.012 (−3.7%) and FID-100 +5. The loss is largest for vehicles (−0.034) and people (−0.019), smallest for logos and animals (−0.001, −0.003). Dev20 suggested a smaller CLIP cost (−0.003 to +0.001 for the same components); the 20-prompt set was too small to see it.
* This run does not separate the HART and text-encoder contributions to the quality loss. On dev20, W4 HART cost −0.004 CLIP and the W3 text encoder looked free; a W4 text encoder (1,203 MiB pipeline) is the safer choice if the loss matters.

**Decision.** Report three points: dense; truncation (speed, free); full pipeline (speed + 4.3× storage, −0.012 CLIP). The eval100 limit for tonight is used; attributing the loss (W4 HART + FP16 text vs FP16 HART + W3 text on eval100) is left for the morning.

[Dense](../samples/eval100/dense/) · [Truncation](../samples/eval100/trunc/) · [Full pipeline](../samples/eval100/full/) · [Log](../samples/eval100.log)

## December 1, 2026 · Overnight 12–14: group size 64, fewer diffusion-head steps, block importance

**Setup.** Dev20 with `--cfg-truncate-last 3 --cfg-truncate-head` unless noted.

* Group size (lab 4 granularity): W4 and W3 with `g=64` and clipping.
* Diffusion-head steps (catalogue V-c; Lec 17 DDPM sampling): `--diffusion-steps 4` instead of the model's 8.
* Block importance (`python -m hart.compression.depth`, 4 calibration prompts): mean per-token relative change of the residual stream, ||block(x) − x|| / ||x||, per block and scale.

| Recipe | HART storage | Mean CLIP | FID-20 | Median s/image |
| --- | ---: | ---: | ---: | ---: |
| `w=4,g=128,awq_clip=1` (Overnight 07) | 438 MiB | 0.3286 | 261 | 8.13 |
| `w=4,g=64,awq_clip=1` | 450 MiB | 0.3370 | 260 | 8.12 |
| `w=3,g=128,awq_clip=1` (Overnight 07) | 357 MiB | 0.3090 | 267 | 8.13 |
| `w=3,g=64,awq_clip=1` | 369 MiB | 0.3081 | 264 | 8.12 |
| `dense` (Overnight 07) | 1,397 MiB | 0.3322 | 241 | 8.14 |
| `dense` + `--diffusion-steps 4` | 1,397 MiB | 0.3323 | 247 | 7.84 |

Block importance at scales ≥ 36 (smaller = changes the residual stream less): blocks 19 (0.163), 20 (0.186), 23 (0.226), 21 (0.227), 22 (0.247) are the most skippable; blocks 0 (0.571), 1 (0.504), 2 (0.414) and 15 (0.381) the least, consistent with the pruning failure on blocks 0–1.

**Interpretation.** Halving the group size costs 12 MiB; at W4 CLIP rose by 0.008, which is within the spread seen between repeated dev20 runs, and at W3 it changed nothing, so the W3 loss is not a group-granularity problem. Four diffusion-head steps save 0.30 s (−4% on top of truncation) at unchanged CLIP; FID-20 +6 is within noise.

**Decision.** Keep g128 as the default. `--diffusion-steps 4` is a cheap optional extra for the speed setting (7.84 s, −38% vs dense). Gate depth pruning on the late-scale ranking: skip blocks 19; 19 + 20; 19 + 20 + 21 + 23 at scales ≥ 36.

[Group 64](../samples/overnight/13-group64/) · [Diffusion steps](../samples/overnight/14-diffsteps4/) · [Block importance](../samples/overnight/12-block-importance.json) · [Log](../samples/overnight/12-14.log)

## December 1, 2026 · Overnight 15–16: depth pruning at the last scales and KV-cache quantization

**Setup.** Dev20 (gate: first 4 prompts), dense weights, all with `--cfg-truncate-last 3 --cfg-truncate-head` (reference: 8.14 s, CLIP 0.3322, FID-20 241).

* Depth pruning (Lec 4 structured pruning at block granularity; scale-adaptive variant is catalogue N-c, **new**): `--skip-blocks I,J --skip-from-pn 36` makes the listed blocks return their input unchanged at the 36×36, 48×48 and 64×64 scales only (new `hart/compression/depth.py`). Blocks chosen from the late-scale importance ranking of Overnight 12–14.
* KV-cache quantization (Lec 13 QServe KV4; Lec 15): `--kv-bits N` fake-quantizes the cache after every attention call, asymmetric per (token, head), group 64 (new `kv_quant.py`). Simulation overhead makes these runs slower (9.8 s); their latency is not meaningful. Each scale still attends to its own new keys in FP16 before they are quantized, so this slightly underestimates the error of a real KV kernel.

Gate (4 prompts, dense CLIP 0.3289): skipping block 19 / 19,20 / 19,20,21,23 gave CLIP 0.336 / 0.335 / 0.334 at 7.97 / 7.77 / 7.42 s. All passed.

| Setting (with truncation) | Median s/image | vs dense 12.71 s | Mean CLIP | FID-20 | Mean PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| truncation only (Overnight 07) | 8.14 | −36% | 0.3322 | 241 | 21.3 dB |
| skip 19,20,21,23 at scales ≥ 36 | **7.43** | **−42%** | **0.3327** | 245 | 20.9 dB |
| skip 19,20,21,22,23,14 at scales ≥ 36 | 7.08 | −44% | 0.3307 | 249 | 18.8 dB |
| `--kv-bits 8` | (simulated) | — | 0.3331 | 238 | 15.5 dB |
| `--kv-bits 4` | (simulated) | — | 0.3234 | 257 | 12.6 dB |

**Interpretation.** Skipping the four least-changing blocks only at the last three scales saves 0.71 s (another −9% of the truncated time) with CLIP unchanged; six blocks start to cost quality (CLIP −0.0015, FID-20 +8) for 0.35 s more. The probe's ranking was right: the most skippable blocks are late in the network, the least skippable are blocks 0–2, which matches the earlier pruning failure. This is the first pruning in the project that buys real speed, because it removes attention as well as FFN work at the scales that dominate.

An 8-bit KV cache is free in quality; 4 bits costs ~0.009 CLIP and +16 FID-20. By count, with truncation the cache holds ~11,800 token-rows × 24 blocks × K and V × 1,536 channels at the last scale, about 1.7 GB in FP16, so KV8 would save roughly 0.9 GB of peak memory with a real kernel (estimate, not measured).

**Decision.** Add `--skip-blocks 19,20,21,23 --skip-from-pn 36` to the speed setting. Report KV8 as a free memory saving that needs a kernel to realize; drop KV4.

[Gate](../samples/overnight/15-depth-gate/) · [Dev20](../samples/overnight/16-depth-kv/) · [Log](../samples/overnight/16-depth-kv.log)

## December 1, 2026 · Overnight 17: the fastest configuration

**Setup.** Every speed method that was free on its own, combined: `--cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4`. Dev20, with dense weights and with the compressed pipeline (`w=4,g=128,awq_clip=1` HART, `--text-quant w=4,g=128,awq=1,clip=1,emb=1`).

| Configuration | Pipeline storage | Median s/image | vs dense | Mean CLIP | FID-20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 4,341 MiB | 12.71 | — | 0.3331 | 238 |
| fastest, dense weights | 4,341 MiB | **7.13** | **−44%** | 0.3320 | 247 |
| fastest, W4 HART + W4 text (+ embeddings) | **1,203 MiB** | **7.13** | **−44%** | 0.3329 | 285 |

**Interpretation.** The savings add almost exactly: truncation −4.57 s, block skipping −0.71 s, four head steps −0.30 s, giving 7.13 s. CLIP is unchanged on dev20 with either weight set. FID-20 for the compressed pipeline (285) is the highest seen; across five dev20 runs with W4 HART and different text settings it ranged 249–285 with no consistent ordering, so this is within the noise of a 20-image FID, but it should be checked on eval100 before being reported as free.

**Decision.** Two final operating points for the report: **fast** (7.1 s, −44%, dense weights) and **fast + small** (7.1 s, 1.2 GB, 3.6× smaller). The eval100 runs tonight used the K = 3 truncation setting only; eval100 for these two is a morning item.

[Output](../samples/overnight/17-fastest/) · [Log](../samples/overnight/17-fastest.log)

## December 1, 2026 · Overnight 18: where the time goes in the fastest configuration

**Setup.** `hart.compression.profile_stages` (now accepts the speed flags) on 2 dev prompts with `--cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4`, dense weights. Stage pass, synchronized at stage boundaries.

| Stage | Dense (Overnight 02) | Fastest | Change |
| --- | ---: | ---: | ---: |
| 64×64 scale | 5.01 s | 2.12 s | −58% |
| 48×48 scale | 2.24 s | 0.94 s | −58% |
| 36×36 scale | 1.09 s | 0.47 s | −57% |
| 27×27 and below (11 scales) | 1.69 s | 1.69 s | 0 |
| Residual diffusion head | 1.10 s | 0.29 s | −74% |
| VAE decoder | 1.21 s | 1.15 s | −5% |
| Total (stage pass) | 12.50 s | 6.82 s | −45% |

**Interpretation.** The three scales that were two thirds of the time are now 52%. The untouched parts are now a large share: the eleven small scales (25%), where kernels are tiny and launch overhead dominates (the 1×1 scale alone takes 0.21 s because it processes the 300 text tokens), and the VAE decoder (17%). Neither responds to pruning or weight quantization; they would need kernel-level work (fusion, graph capture: lab 1 §4.3–4.4), which is out of scope for this branch and overlaps with the Mac inference branch's Metal fusions.

[Profile](../samples/overnight/18-profile-fastest.json) · [Log](../samples/overnight/18-profile-fastest.log)

## December 1, 2026 · Overnight 19: how noisy are dev20 CLIP and FID-20?

**Setup.** Dense recipe on dev20, configuration B with cache clearing, repeated with every manifest seed shifted by 1,000 and by 2,000 (new `--seed-offset` flag). Same prompts, same model, different samples.

| Seeds | Mean CLIP | FID-20 | Median s/image |
| --- | ---: | ---: | ---: |
| manifest (Overnight 01) | 0.3331 | 238.1 | 12.71 |
| manifest + 1,000 | 0.3349 | 252.7 | 12.69 |
| manifest + 2,000 | 0.3330 | 245.3 | 12.69 |

**Interpretation.** Sampling alone moves mean CLIP by up to 0.002 and FID-20 by up to 15 on the 20 dev prompts. Every dev20 comparison tonight should be read against this: CLIP differences under ~0.003 and FID-20 differences under ~15 are not evidence of a change. By this standard truncation (K ≤ 3), depth skipping of four blocks, four head steps, KV8, W4 HART and the W3/W4 text encoder were all indistinguishable from dense on dev20, while W3 HART (−0.024 CLIP), KV4 (−0.009), the scale window (−0.010 to −0.014) and 20% FFN pruning (−0.019) were real losses. The eval100 run (Overnight 11) found a real −0.012 for the full pipeline that dev20 could not see, so eval100 remains the test for anything reported as free.

[Output](../samples/overnight/19-seed-noise/) · [Log](../samples/overnight/19-seed-noise.log)

## December 1, 2026 · Overnight 20: stacking the Mac branch's Metal fusions

**Setup.** Catalogue L1-c (lab 1 kernel fusion). New opt-in flags `--mps-experiment fused-rope --fused-rmsnorm` call the Mac inference branch's own `sample_mps.configure_mps_model` (its best exact-output setting, November 29 entry), without changing that file. Fastest configuration from Overnight 17 (dense weights, truncation K = 3 + head, skip 19,20,21,23 at scales ≥ 36, four head steps), dev20, compared pixel by pixel with the unfused Overnight 17 images.

| Configuration | Median s/image | vs dense 12.71 s | Images identical to unfused |
| --- | ---: | ---: | ---: |
| fastest, unfused (Overnight 17) | 7.13 | −44% | — |
| fastest + `--mps-experiment fused-rope --fused-rmsnorm` | **6.69** | **−47%** | **20 / 20** |

**Interpretation.** The fusions save 0.44 s per image on top of this branch's optimizations (0.35 s on the M3 Max dense baseline in the Mac branch's log) and stay exact, so the two branches' optimizations are independent and additive: truncation, block skipping and head steps change what is computed; the fusions change how it is computed. The hooks in `hart/compression/` work unchanged with the fused attention path.

**Decision.** Use the fusions in the final fast configurations.

[Output](../samples/overnight/20-fused/) · [Log](../samples/overnight/20-fused.log)

## December 1, 2026 · Overnight 21–22: final fast + small configuration, and a last-scale-only skip

**Setup.** Dev20. Overnight 21: `w=4,g=128,awq_clip=1` HART, `--text-quant w=4,g=128,awq=1,clip=1,emb=1`, truncation K = 3 + head, skip 19,20,21,23 at scales ≥ 36, four head steps, Mac branch fusions. Overnight 22 (4-prompt gate): dense weights, same speed flags but skipping six blocks (19,20,21,22,23,14) at the 64×64 scale only.

| Configuration | Pipeline storage | Median s/image | vs dense | Mean CLIP | FID-20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 4,341 MiB | 12.71 | — | 0.3331 | 238 |
| fast (Overnight 20, dense weights) | 4,341 MiB | 6.69 | −47% | 0.3320 | 247 |
| **fast + small** | **1,203 MiB** | **6.69** | **−47%** | 0.3329 | 285 |
| skip 6 blocks at 64×64 only (4 prompts) | 4,341 MiB | 6.74 | −47% | 0.3332 (4 prompts) | — |

**Interpretation.** The fast + small configuration reproduces Overnight 17's quality exactly (the fusions are exact), at 6.69 s and 3.6× less storage. Skipping six blocks only at the last scale is no faster than skipping four from 36×36 on, so the four-block setting stays.

[Final small](../samples/overnight/21-final-small/) · [Gate](../samples/overnight/22-skip64-gate/) · [Log](../samples/overnight/21-22.log)

## December 1, 2026 · Overnight 23: which component costs the full pipeline its CLIP?

**Setup.** On eval100 the full pipeline (W4 HART + W3 text) lost 0.012 CLIP, which single-seed dev20 runs did not show. To attribute it without using more eval100 runs, each component was run alone on dev20 with three seed sets (manifest, +1,000, +2,000; 60 paired images per configuration), all with `--cfg-truncate-last 3 --cfg-truncate-head` and the exact Mac branch fusions. Paired differences are per prompt and seed against dense with the same flags; intervals are a 5,000-sample bootstrap.

| Configuration | ΔCLIP vs dense [95% CI], 60 images | Mean CLIP per seed set | FID-20 per seed set | Median s/image |
| --- | ---: | --- | --- | ---: |
| dense | — | 0.3322 / 0.3338 / 0.3310 | 241 / 251 / 247 | 7.62 |
| `w=4,g=128,awq_clip=1` HART, FP16 text | −0.0050 [−0.0111, +0.0007] | 0.3286 / 0.3250 / 0.3283 | 261 / 262 / 267 | 7.62 |
| FP16 HART, `--text-quant w=3,g=128,awq=1,clip=1,emb=1` | −0.0064 [−0.0121, −0.0008] | 0.3260 / 0.3249 / 0.3268 | 254 / 243 / 266 | 7.63 |

**Interpretation.** The two components contribute about equally, and their sum (−0.011) matches the eval100 loss of the combination (−0.012), so the costs add. The W3 text encoder looked free on a single dev20 seed set (Overnight 09) but costs CLIP on 60 images; W4 HART is the one that raises FID-20 consistently (+16 on average, beyond the ±7 seed spread). With truncation and the fusions, dense weights run at 7.62 s.

**Decision.** Test a W4 text encoder (with embeddings) the same way; if it is free, the recommended small configuration becomes W4 HART + W4 text (1,203 MiB) with an expected cost of about −0.005 CLIP.

[Output](../samples/overnight/23-attribution/) · [Log](../samples/overnight/23-attribution.log)

## December 1, 2026 · Overnight 24: is a W4 text encoder free?

**Setup.** As Overnight 23: FP16 HART with `--text-quant w=4,g=128,awq=1,clip=1,emb=1`, dev20 × 3 seed sets, paired against the same dense runs.

| Text encoder (FP16 HART) | Text storage | ΔCLIP vs dense [95% CI], 60 images | FID-20 per seed set |
| --- | ---: | ---: | --- |
| FP16 | 2,944 MiB | — | 241 / 251 / 247 |
| W3 + clip + embeddings (Overnight 23) | 581 MiB | −0.0064 [−0.0121, −0.0008] | 254 / 243 / 266 |
| **W4 + clip + embeddings** | **765 MiB** | −0.0044 [−0.0096, +0.0009] | **240 / 247 / 240** |

**Interpretation.** At W4 the text encoder's CLIP change is not distinguishable from zero on 60 images and FID-20 matches dense; W3 saves another 184 MiB at a measurable cost. The recommended small configuration is therefore W4 HART + W4 text (1,203 MiB pipeline), with an expected cost near −0.005 CLIP and the FID-20 rise that comes from W4 HART.

[Output](../samples/overnight/23-attribution/) · [Log](../samples/overnight/23-attribution-w4.log)

## December 1, 2026 · Overnight 25: W4 HART with group size 64

**Setup.** As Overnight 23: `w=4,g=64,awq_clip=1` HART, FP16 text, dev20 × 3 seed sets, paired against the same dense runs (truncation K = 3 + head, fusions).

| HART (FP16 text) | HART storage | ΔCLIP vs dense [95% CI], 60 images | FID-20 per seed set |
| --- | ---: | ---: | --- |
| FP16 | 1,397 MiB | — | 241 / 251 / 247 |
| `w=4,g=128,awq_clip=1` (Overnight 23) | 438 MiB | −0.0050 [−0.0111, +0.0007] | 261 / 262 / 267 |
| **`w=4,g=64,awq_clip=1`** | **450 MiB** | **−0.0008 [−0.0055, +0.0041]** | 260 / 250 / 263 |

**Interpretation.** Halving the group size removes most of W4 HART's CLIP cost for 12 MiB (one single-seed run in Overnight 12–14 had hinted at this, within noise). FID-20 stays about 11 above dense on average, so W4 HART still changes the image distribution slightly even when prompt alignment is preserved.

**Decision.** Recommended small configuration: `w=4,g=64,awq_clip=1` HART + `--text-quant w=4,g=128,awq=1,clip=1,emb=1` = 450 + 765 = **1,215 MiB** (3.6× smaller), expected ΔCLIP ≈ −0.005 (sum of components) and FID about +10. Needs eval100 confirmation.

[Output](../samples/overnight/23-attribution/) · [Log](../samples/overnight/23-attribution-g64.log)

## December 1, 2026 · Overnight 26: are the extra speed flags free?

**Setup.** Dense weights, dev20 × 3 seed sets, `--skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4` added on top of truncation (K = 3 + head) and the fusions, paired against the Overnight 23 dense runs that have truncation and fusions only.

| Configuration | Median s/image | ΔCLIP vs truncation only [95% CI], 60 images | FID-20 per seed set |
| --- | ---: | ---: | --- |
| truncation + fusions (Overnight 23 dense) | 7.62 | — | 241 / 251 / 247 |
| + skip 4 blocks at scales ≥ 36 + 4 head steps | **6.69** | −0.0006 [−0.0026, +0.0014] | 247 / 249 / 246 |

**Interpretation.** The two extra speed methods cost nothing measurable on 60 paired images (interval within ±0.003, FID-20 inside the seed spread) and save 0.93 s. With the eval100 result for truncation (Overnight 11), the fast configuration's quality is supported on both sets, but its own eval100 run is still to do.

[Output](../samples/overnight/23-attribution/) · [Log](../samples/overnight/23-attribution-fastest.log)

## December 1, 2026 · Morning: eval100 for the fast and fast + small configurations

**Setup.** Same as Overnight 11: the 100 held-out prompts with the same seeds, calibration and per-image cache clearing, M2 Pro 16 GiB. Both configurations use `--cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4 --mps-experiment fused-rope --fused-rmsnorm`. Per-image CLIP was rescored for all five eval100 runs with the same CLIP ViT-B/32 (`samples/eval100/per-image-clip.json`). The paired intervals are a 5,000-sample bootstrap over prompts, and the truncation and full-pipeline rows reproduce Overnight 11 exactly.

| Configuration | HART | Text encoder | Pipeline | Median s/image | Mean CLIP | Paired ΔCLIP vs dense [95% CI] | FID-100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 1,397 MiB | 2,944 MiB | 4,341 MiB | 12.72 | 0.3243 | — | 178.4 |
| truncation only (Overnight 11) | 1,397 MiB | 2,944 MiB | 4,341 MiB | 8.12 | 0.3227 | −0.0016 [−0.0033, +0.0002] | 177.6 |
| W4 g128 HART + W3 text (Overnight 11) | 438 MiB | 581 MiB | 1,019 MiB | 8.13 | 0.3124 | −0.0119 [−0.0179, −0.0065] | 183.3 |
| **fast**: recipe `dense` | 1,397 MiB | 2,944 MiB | 4,341 MiB | **6.71 (−47%)** | 0.3223 | −0.0019 [−0.0039, +0.0001] | **174.9** |
| **fast + small**: `w=4,g=64,awq_clip=1` + `--text-quant w=4,g=128,awq=1,clip=1,emb=1` | 450 MiB | 765 MiB | **1,215 MiB (3.6×)** | **6.74 (−47%)** | 0.3200 | −0.0043 [−0.0089, +0.0002] | 179.9 |

Peak sampled driver memory was 7.3–8.1 GiB in both runs. The fast run's p95 latency was 6.75 s. In fast + small, images 62–72 took 17–43 s while the laptop lid was closed, with swap steady at about 2.7 GiB. The median is unaffected, but the p95 (26.9 s) is not meaningful.

**Interpretation.**

* **Fast** confirms the dev20 result on held-out prompts. It is 47% faster than dense, its CLIP interval includes zero, and FID-100 is lower than dense (174.9 vs 178.4, within noise). The extra methods on top of truncation (block skipping, 4 head steps, fusions) cost −0.0003 CLIP against truncation alone and save 1.41 s.
* **Fast + small** gets the expected quality cost. The dev20 estimate was −0.005, and eval100 gives −0.0043, an interval that just touches zero. FID is +1.5 against dense. That is a third of the loss of last night's 1,019 MiB pipeline (−0.0119, +4.9 FID) for 196 MiB more storage. Vehicles lose the most (−0.018), followed by landscape and people (−0.010 each).

**Decision.** Report four operating points: dense, fast (6.7 s, free), fast + small (6.7 s, 3.6× smaller, −0.004 CLIP), and the 1,019 MiB pipeline as the smallest point (4.3×, −0.012 CLIP).

[Fast](../samples/eval100/fast/) · [Fast + small](../samples/eval100/fast-small/) · [Per-image CLIP](../samples/eval100/per-image-clip.json) · [Log](../samples/eval100-morning.log)

**For the M3 Max.** `bash evaluation/run_compression_eval100.sh --output-dir …` reruns dense, fast, fast-small and smallest. Each configuration runs in its own process, then the script writes the paired comparison (`evaluation/compare_compression_runs.py`). It records the chip, revision and power source, and keeps the Mac awake. A 2-prompt smoke test of all four configurations passed on the M2 Pro in 8 minutes. The M2 Pro results, with the per-run JSON, the table and the image grids, are copied into [results/compression-eval100-m2pro](results/compression-eval100-m2pro/README.md) so the links work without `samples/`.

## December 1, 2026 · GPTQ error compensation for HART and the text encoder

**Method.** GPTQ (Frantar et al., ICLR 2023; Lec 13) quantizes one input column at a time. It spreads each column's rounding error over the columns not yet quantized, using the inverse of the input Hessian H = XᵀX, so the layer's output stays close rather than each weight. The implementation is `gptq_quantize_weight` in `hart/compression/quantization.py`. It uses the same group-wise asymmetric format and storage as the AWQ runs (w + 20/g bits). Each group's scale and zero are fixed when GPTQ reaches that group, from the error-updated weights. Damping is 1% of the mean diagonal, and the blocks are 128 columns. With `awq=1`, GPTQ runs on the AWQ-scaled weights with H / (s sᵀ). With `awq_clip=1`, each group's clip ratio is searched to minimize the H-diagonal-weighted rounding error. Two checks on a synthetic layer: with H = I the result equals round-to-nearest exactly, and at W3 GPTQ cut held-out output error from 0.046 to 0.011.

* **HART:** `calibrate --hessian` accumulates XᵀX for every block input over the 20 calibration prompts. That's a 2.57 GB file, and calibration took 20 minutes because the 2.3 GB of Hessians on the GPU pushed the 16 GiB Mac into swap. Recipe key `gptq=1`.
* **Text encoder:** `--text-quant …,gptq=1`. This version is sequential, as in the paper: one decoder layer at a time, re-encoding the calibration prompts through the already-quantized earlier layers. It adds about 1 minute.

**Setup.** Same as Overnight 23: dev20 with three seed sets (60 paired images per configuration), `--cfg-truncate-last 3 --cfg-truncate-head` and the Mac branch fusions, paired against Overnight 23's dense runs. The AWQ rows for W4 HART and the W3 text encoder are Overnight 23's runs. W3 HART with AWQ + clip was rerun here on three seed sets. Pooled with `python -m evaluation.compare_compression_runs`, with comma-separated seed sets. Default check: with every option off, 2 dev20 prompts reproduced the Overnight 01 dense images pixel for pixel.

| Configuration | HART / text storage | ΔCLIP vs dense [95% CI], 60 images | Mean CLIP per seed set | FID-20 (mean of 3) | Worst category |
| --- | ---: | ---: | --- | ---: | --- |
| dense | 1,397 / 2,944 MiB | — | 0.3322 / 0.3338 / 0.3310 | 246 | — |
| W4 g128 HART, AWQ + clip | 438 MiB | −0.0050 [−0.0110, +0.0008] | 0.3286 / 0.3250 / 0.3283 | 264 | fashion −0.033 |
| **W4 g128 HART, AWQ + clip + GPTQ** | 438 MiB | **−0.0015 [−0.0064, +0.0032]** | 0.3324 / 0.3280 / 0.3321 | 258 | art −0.017 |
| W3 g128 HART, AWQ + clip | 357 MiB | −0.0251 [−0.0310, −0.0190] | 0.3090 / 0.3046 / 0.3081 | 283 | fashion −0.043 |
| **W3 g128 HART, AWQ + clip + GPTQ** | 357 MiB | **−0.0139 [−0.0202, −0.0075]** | 0.3238 / 0.3190 / 0.3125 | 257 | logo −0.027 |
| W3 text encoder (with embeddings), AWQ + clip | 581 MiB | −0.0064 [−0.0119, −0.0008] | 0.3260 / 0.3249 / 0.3268 | 254 | fashion −0.017 |
| W3 text encoder, AWQ + clip + GPTQ (sequential) | 581 MiB | −0.0054 [−0.0104, −0.0005] | — | 254 | fashion −0.020 |

Latency is unchanged (7.6–7.7 s/image), since quantization is simulated and GPTQ only changes the stored values.

**Interpretation.**

* **HART:** GPTQ is the strongest quantizer tried. At W4 it removes most of AWQ + clip's loss (−0.0050 → −0.0015, an interval centered near zero), and FID-20 drops from 264 to 258. That is as good as W4 with groups of 64 (−0.0008 in Overnight 25) while 12 MiB smaller. At W3 it halves the CLIP loss (−0.025 → −0.014) and removes the FID penalty (283 → 257). W3 HART is still a real loss, but it is now in the same range as the 1,019 MiB pipeline was.
* **Text encoder:** GPTQ makes no clear difference at W3 (−0.0064 → −0.0054, overlapping intervals). Qwen's activations have a few very large outlier channels, which AWQ's scaling already handles, and the 20 calibration prompts give only about 6,000 rows per layer for an 8,960-dimensional down projection, so the Hessian is poorly estimated there.
* **Expected pipelines, assuming the costs add as in Overnight 23:** W4 GPTQ HART + W3 GPTQ text is 1,019 MiB at about −0.007 CLIP, compared with −0.012 measured on eval100 for the current smallest configuration. W4 GPTQ HART + W4 text is 1,203 MiB at about −0.006.

**Decision.** Use GPTQ for HART weights in the small configurations. Keep GPTQ for the text encoder as an option; it is cheap but not shown to help. Next: confirm a GPTQ "smallest" (W4 GPTQ HART + W3 GPTQ text, 1,019 MiB) on eval100. The M3 Max script still runs the AWQ versions, because GPTQ needs the 2.57 GB Hessian calibration file.

[Output](../samples/gptq/) · [Comparison](../samples/gptq/comparison.md) · [Log](../samples/gptq/runs.log) · [Calibration log](../samples/gptq/calibrate.log)

## December 1, 2026 · GPTQ on eval100: no gain for the smallest pipeline

**Setup.** Same as Overnight 11's smallest configuration (`w=4,g=128,awq_clip=1` HART, `--text-quant w=3,g=128,awq=1,clip=1,emb=1`, `--cfg-truncate-last 3 --cfg-truncate-head`), with `gptq=1` added to both the HART recipe and the text spec, and `--calibration checkpoints/calibration/calib20-hessian.pt`. The 100 held-out prompts, with the same seeds, paired against the eval100 dense run.

| Configuration | Pipeline | Median s/image | Mean CLIP | Paired ΔCLIP vs dense [95% CI] | FID-100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 4,341 MiB | 12.72 | 0.3243 | — | 178.4 |
| smallest, AWQ + clip (Overnight 11) | 1,019 MiB | 8.13 | 0.3124 | −0.0119 [−0.0178, −0.0063] | 183.3 |
| **smallest, AWQ + clip + GPTQ** | 1,019 MiB | 8.15 | 0.3117 | −0.0125 [−0.0182, −0.0074] | 182.6 |

Directly paired, GPTQ against AWQ + clip is −0.0007 [−0.0060, +0.0045]. By category, GPTQ was better for landscape (−0.013 against −0.022) and fashion, and worse for art (−0.021 against −0.006) and logos (−0.015 against −0.001).

**Interpretation.**

* **The dev20 prediction failed.** Dev20 predicted about −0.007, but eval100 shows no gain at all. The W4 HART improvement on dev20 (−0.0050 → −0.0015) had overlapping intervals, so it was within noise. This repeats Overnight 11's lesson: only eval100 is conclusive for differences under about 0.005.
* **GPTQ's layer-level gains don't reach the images.** Mean relative output error per layer was 2.6× lower for HART (0.0032 → 0.0012) and 6× lower for the text encoder (0.018 → 0.003), with no change in image quality. Those errors are measured on calibration rows that also went into GPTQ's Hessian, so GPTQ fits the 20 calibration prompts' activations closely without generalizing beyond them. With 20 prompts the Hessians are a narrow sample, especially the 4,096- and 8,960-wide down projections. More, and more varied, calibration prompts would be the fair next test. A held-out layer error, like the one the refit used, would show whether that helps before spending image runs.
* **The W3 HART improvement from dev20 (−0.025 → −0.014) has non-overlapping intervals and is the robust part of the GPTQ result.** It was not tested on eval100.

**Decision.** Keep `gptq` as an option, documented and off by default. The reported configurations stay as they are: fast, fast-small, and the AWQ smallest. Use GPTQ only for a W3 HART point, if one is ever reported.

[Output](../samples/eval100/smallest-gptq/) · [Comparison](../samples/eval100/comparison.md) · [Log](../samples/eval100-gptq.log)

## December 1, 2026 · Where the peak memory comes from

**Setup.** New `hart/compression/profile_memory.py`. It records two peaks per stage of a generation. *Tensors* is `torch.mps.current_allocated_memory()`, the bytes held by live tensors, read before and after every module call. *Driver* is `torch.mps.driver_allocated_memory()`, everything Metal holds for the process, including the allocator's cache of freed blocks, polled every 5 ms. Configuration B (encode all prompts, free the text encoder, then generate), 3 dev20 prompts after a warm-up, the cache emptied before each image, M2 Pro 16 GiB. Fast = `--cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4` plus the Mac branch fusions. The module hooks slow generation slightly, so seconds here are only for comparing runs with each other.

**Weights and text encoding.** HART occupies 1.54 GiB on the GPU, including the VAE, and the Qwen text encoder 3.31 GiB. While prompts are encoded with both loaded, tensors peak at 5.13 GiB, the largest live-tensor peak of the whole pipeline. Configuration B frees the encoder afterwards, leaving 1.75 GiB resident before generation.

| Stage | Dense: tensors / driver | Fast: tensors / driver |
| --- | ---: | ---: |
| Transformer, scales 1–21 | 1.9–2.2 / 2.1–2.6 GiB | 1.9–2.2 / 2.1–2.6 GiB |
| Transformer, 27×27 | 2.41 / 3.56 GiB | 2.42 / 3.59 GiB |
| Transformer, 36×36 | 2.83 / 4.56 GiB | 2.41 / 3.59 GiB |
| Transformer, 48×48 | 3.52 / 5.56 GiB | 2.64 / 3.59 GiB |
| Transformer, 64×64 | **3.68** / 5.56 GiB | 2.75 / 3.59 GiB |
| Residual diffusion head | 2.12 / 5.56 GiB | 2.04 / 3.59 GiB |
| VAE decoder | 3.51 / **7.81** GiB | **3.51** / **7.22** GiB |

**Releasing the cache inside the decoder** (new `hart/compression/vae_memory.py`). `torch.mps.empty_cache()` runs before the decoder and after each of its upsampling ResNet blocks. Fast configuration, same 3 prompts:

| Decoder cache handling | Peak tensors | Peak driver | Decoder time | Output |
| --- | ---: | ---: | ---: | --- |
| none (fast as reported) | 3.51 GiB | 6.84 GiB | 1.16 s | reference |
| emptied before the decoder only | 3.51 GiB | 6.72 GiB | — | — |
| emptied before the decoder and after every upsampling block | 3.51 GiB | **6.08 GiB** | 1.38 s | bit-identical |

**Interpretation.**

* **The transformer.** Guidance truncation cuts its live-tensor peak by 0.93 GiB (3.68 → 2.75) and its driver peak by 2 GiB (5.56 → 3.59). Truncated scales hold the KV cache and activations for one batch instead of two.
* **The decoder now sets both peaks,** and nothing in the project changed it. It needs 1.76 GiB of activations on top of the resident weights, since its largest tensors are 128–256 channels at 512² and 1024². Its driver allocation runs to about twice its live tensors, because each ResNet block frees and reallocates tensors of a few hundred MiB and the allocator keeps the freed blocks. That's why the earlier eval100 runs showed the same overall peak, about 8 GiB, for every configuration.
* **Releasing the cache inside the decoder** lowers the driver peak by 0.76 GiB (−11%) with bit-identical output, at a cost of 0.22 s per image (+19% decoder time, about +3% end to end). The live-tensor peak is a property of the decoder itself. Lowering it would need tiled decoding, which is not exact here: the decoder uses GroupNorm, whose statistics are computed over the whole image, and a self-attention layer over the whole 64×64 latent.

**Decision.** Report the per-stage memory: truncation lowers the transformer's peak, while the decoder sets the overall peak. Keep the in-decoder cache release as an option for 16 GiB machines, off by default (`vae_memory.py`, `profile_memory --empty-cache-in-decoder`). It is not yet a `compression_eval` flag. The M3 Max (36 GiB) has no use for it.

[Profiles](results/memory-m2pro/) · [Log](results/memory-m2pro/profile.log) · [Decoder test log](results/memory-m2pro/profile2.log)
