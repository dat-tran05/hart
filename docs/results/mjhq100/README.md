# HART on the M3 Max · 100-prompt evaluation

The fused model produced pixel-identical 1024×1024 images on **100/100** seeded comparisons. Median latency was **8.841 s** for the baseline and **8.202 s** for the fused model (1.078×).

| Metric | Baseline | Fused rotary + RMSNorm |
|---|---:|---:|
| Median latency | 8.841 s | 8.202 s |
| 95th percentile latency | 10.022 s | 9.619 s |
| Aggregate throughput | 0.1114 images/s | 0.1197 images/s |
| Sampled peak Metal memory | 12.483 GiB | 12.483 GiB |
| Mean CLIP cosine | 0.32553 | 0.32553 |
| Generation FID-100 | 178.057 | 178.057 |

The fused model finished faster on **87/100** prompts. The median paired saving was **0.588 s per image** (95% prompt-bootstrap interval 0.459 to 0.717 s).

## How to read the numbers

- The run used 100 distinct MJHQ prompts, ten per category, disjoint from the previous development and held-out sets. Each model received the same prompt and seed. The benchmark used FP16, batch 1, the non-EMA checkpoint, and CFG 4.5.
- Each process handled up to ten prompts in one model configuration, with two untimed warmups per launch. Each ten-prompt group ran on both models. Model order alternated between groups. Model loading, cooldowns, PNG writes, and CPU scoring are outside the latency and throughput figures.
- Peak memory is the largest sampled Metal driver allocation during timed inference. CLIP is the mean image–prompt cosine. Clean-FID compares each entire 100-image set with the same 100 official references. The score describes this sample.
- Readings spanned 84.5 minutes, including cooldowns and scoring. There were 0 resource-triggered pauses. The new baseline reproduced all 14 saved baseline images from the earlier attempt.

[Per-prompt timings and peak memory](trials.csv) · [Machine-readable summary](summary.json) · [Mac resource readings](conditions.jsonl) · [Prompt manifest](../../../evaluation/prompts/mjhq-eval100.jsonl)

[Block-run instructions](../../../evaluation/experiments/mjhq100/README.md) · [Baseline per-image CLIP scores](quality-baseline.json) · [Optimized per-image CLIP scores](quality-finalist.json)
