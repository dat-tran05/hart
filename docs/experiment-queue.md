# HART compression experiment queue

Working queue for the pruning + quantization project on `chris/compression`.
Results go in [log.md](log.md); this file only tracks what to run next and why.

## Morning summary

_(written at the end of each overnight run)_

**December 1, 2026 (overnight 02:51–08:00).** 26 experiments, all in [log.md](log.md) as "Overnight 01–26". Nothing committed; `git diff 031e5fe` shows every change. Stopped at 08:00 because the remaining queue items (token reduction, end-to-end mixed precision) would not finish by 09:00 and the eval100 budget was used.

**Final numbers on eval100 (100 held-out prompts, M2 Pro 16 GiB):**

| Configuration | Pipeline storage | s/image | ΔCLIP vs dense [95% CI] | FID-100 |
| --- | ---: | ---: | ---: | ---: |
| dense | 4,341 MiB | 12.72 | — (0.3243) | 178.4 |
| guidance truncation `--cfg-truncate-last 3 --cfg-truncate-head` | 4,341 MiB | **8.12 (−36%)** | −0.0016 [−0.0033, +0.0002] | **177.6** |
| + `w=4,g=128,awq_clip=1` HART + `--text-quant w=3,g=128,awq=1,clip=1,emb=1` | **1,019 MiB (4.3×)** | 8.13 (−36%) | −0.0119 [−0.0179, −0.0065] | 183.3 |
| **fast** (morning run; flags below) | 4,341 MiB | **6.71 (−47%)** | −0.0019 [−0.0039, +0.0001] | **174.9** |
| **fast + small** (morning run) | **1,215 MiB (3.6×)** | **6.74 (−47%)** | −0.0043 [−0.0089, +0.0002] | 179.9 |

**Recommended configurations (built on dev20 × 3 seeds, then confirmed on eval100 the next morning; see the table above):**

| Name | Flags / recipe | Pipeline storage | s/image | Expected quality cost |
| --- | --- | ---: | ---: | --- |
| **fast** | `--cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4 --mps-experiment fused-rope --fused-rmsnorm`, recipe `dense` | 4,341 MiB | **6.69 (−47%)** | none measurable (truncation −0.0016 on eval100; extras −0.0006 [−0.003, +0.001]) |
| **fast + small** | same flags, recipe `w=4,g=64,awq_clip=1`, `--text-quant w=4,g=128,awq=1,clip=1,emb=1` | **1,215 MiB (3.6×)** | **6.69 (−47%)** | ΔCLIP ≈ −0.005 (HART g64 −0.0008, text W4 −0.0044), FID +~10 |

**What worked:** guidance truncation at the last 3 scales (largest win; those scales are two thirds of the time), skipping 4 late blocks only at the last 3 scales, 4 diffusion-head steps, the Mac branch's exact fusions stacked on top (−0.44 s, pixel-identical), AWQ clipping search (W3 CLIP 0.269 → 0.308), W4 group-64 HART, W4 text-encoder quantization, and clearing the MPS cache per image (memory flat ≤ 8.2 GiB).

**What did not:** scale-window attention (blurs), FFN channel pruning for speed (attention dominates; 20% saves 0.36 s at −0.019 CLIP), greedy mixed W3/W4, least-squares refit after pruning, KV4 (KV8 is free but needs a kernel to save memory), trimming text padding (not exact).

**Default check:** with every new option at its default, the current code reproduces the Overnight 01 dense images pixel for pixel (2 prompts, `samples/overnight/27-default-check/`).

**Method notes:** dev20 sampling noise is ~0.002 CLIP and ~15 FID-20 (Overnight 19), so single-seed dev20 can hide losses of ~0.005; three seed sets were used for the final attributions.

**Decisions for you:**
1. ~~Run eval100 for fast and fast + small.~~ Done the next morning: both confirmed (log entry "Morning: eval100 for the fast and fast + small configurations").
2. Commit tonight's work. New, all off by default and documented in [hart/compression/README.md](../hart/compression/README.md): `guidance.py`, `depth.py`, `attention_window.py`, `kv_quant.py`, `text_encoder.py`, `profile_stages.py`, AWQ clipping (`awq_clip`), `bits`, `ffn_refit`, and eval flags (`--cfg-truncate-last/-head`, `--skip-blocks`, `--diffusion-steps`, `--text-quant`, `--kv-bits`, `--attn-window`, `--mps-experiment`, `--seed-offset`, `--empty-cache-between-images`).
3. Copy the key result files into `docs/results/` if others should be able to follow the log links (`samples/` is gitignored).

**Update (December 1, afternoon).** GPTQ (recipe key `gptq=1`, text spec `gptq=1`) helped on dev20 × 3 seed sets: W4 HART went from −0.0050 to −0.0015 CLIP and W3 HART from −0.025 to −0.014. On eval100, though, the GPTQ smallest pipeline was no better than AWQ + clip (−0.0125 against −0.0119; paired difference −0.0007 [−0.006, +0.005]). It cuts layer error on the calibration rows but does not generalize beyond the 20 calibration prompts. The reported configurations are unchanged. See the log entries "GPTQ error compensation" and "GPTQ on eval100".

**Images:** `samples/overnight/grid-speed-quant.jpg` (dev20) and `samples/eval100/grid-eval100.jpg` (eval100).

## Scope

Methods must be reasonably within the scope of MIT 6.5940 (EfficientML): pruning and
sparsity, quantization, distillation, efficient attention and tokens, efficient
generative-model inference. Each result is labelled with its source:

- **lab**: from Lab 2 (pruning) or Lab 4 (quantization / AWQ)
- **lecture**: covered in a course lecture
- **adapted**: a course idea adapted to HART
- **related**: from a paper outside the course, in the same spirit
- **new**: an original recipe proposed during this project

New recipes are encouraged. Each one needs a stated hypothesis grounded in a measured result
(profile, sensitivity scan, or an earlier run), a cheap test first (4 dev prompts), and a
success criterion written down before it runs. Promote it to a full dev20 run only if the
4-prompt test passes.

Out of scope: neural architecture search, full quantization-aware training or full
fine-tuning (too much compute for a 16 GiB Mac), and writing new Metal kernels (the
fusion work on the Mac inference branch covers kernels).

## Reference point (dev20, configuration B)

| Recipe | Storage | CLIP | FID-20 | s/image |
| --- | ---: | ---: | ---: | ---: |
| dense | 1,397 MiB | 0.3331 | 238 | 12.84 |
| 10% FFN schedule | 1,310 MiB | 0.3268 | 242 | 12.92 |
| 20% FFN schedule | 1,224 MiB | 0.3089 | 274 | 13.11 |

FID-20 is noisy. Treat CLIP changes under about 0.005 and FID-20 changes under about 10 as noise.

## Rules for unattended runs

1. One model on the GPU at a time (16 GiB unified memory). Never start a second run while one is going.
2. Explore on dev20. Run eval100 only for a recipe that beats the current best dev20 trade-off; at most 3 eval100 recipes per night.
3. Edit only `hart/compression/`, `evaluation/compression_eval.py`, `evaluation/prompts/calib*.jsonl`, `docs/log.md` and this file. Do not change files that are part of the existing evaluation tooling or the Mac inference branch.
4. No commits, no pushes, no package installs, no downloads.
5. New code must leave the dense output pixel-identical (check one prompt against `samples/dev20-quant/dense`).
6. If an experiment fails twice, log the failure, move it to Dropped, and continue.
7. Stop if free disk space is under 10 GiB, or swap stays above 10 GiB for a whole run.
8. Stop at 09:00 local time and write the morning summary at the top of this file.
9. Every optimization must be switchable: a recipe key that is off by default, or a runtime flag that keeps the old behaviour reachable. Document it in [hart/compression/README.md](../hart/compression/README.md) in the same step that adds it, and log the exact recipe string with each result.
10. When Next is empty before 09:00, keep going with the Recipe catalogue: all of its pruning, quantization and other course-derived proposals are approved for overnight work. Pick by expected value given the results so far (the profile decides which speed ideas are worth it), cheapest first, and move each one into Next before starting it. The other rules still apply, including the 4-prompt gate for new ideas and the eval100 limit.
11. After each result: log it, add follow-ups for wins, drop the related ideas for dead ends, and promote from the Recipe catalogue when Next is empty.

## Next

1. **eval100 for the two recommended configurations** (fast; fast + small). Needs a new night's eval100 budget or the user's go-ahead.
2. **Token reduction at the last scale** (catalogue V-a/V-b; Lec 15 SpAtten, Lec 16 SparseViT). The 64×64 scale is still the largest single cost (2.1 s).
3. **End-to-end mixed precision** (Lec 6 HAQ) by block group with 3-seed CLIP, now that g64 W4 is near-free: may allow W3 for robust blocks.
4. **Kernel-level work for what pruning cannot reach**: small scales (25% of the fast configuration) and the VAE decoder (17%); belongs with the Mac inference branch.

## Recipe catalogue

Ordered within each group by expected value. IDs are stable so the log can cite them.
Sources: the six lab notebooks and the slides of lectures 4, 6, 9, 13, 15, 16, 17 and 18
(Fall 2026, saved with extracted text in `~/Documents/courses/fa26/6.5940/lectures/`) were
read directly. "Lec N" means the method appears on that lecture's slides. Lecture 16
covers VAR and HART itself. Proposed recipe keys and flags
are not implemented until they appear in [hart/compression/README.md](../hart/compression/README.md).

### Lab 1: GPU basics (latency, MACs, I/O, roofline, profiling, fusion, attention)

- **L1-a Roofline of HART per scale** (lab 1). MACs and bytes moved per layer type and per scale, against the M2 Pro's measured fp16 throughput and bandwidth. Says which scales are memory-bound (early, small M) and which are compute-bound (late), which decides whether pruning, quantization or token reduction can help where. Analysis only; do with Next #2.
- **L1-b MACs vs latency for every pruning recipe** (lab 2 Q10). Report MAC reduction next to measured latency reduction, explaining any gap with the profile.
- **L1-c Compression stacked with the Mac branch's opt-in Metal fusions** (lab 1 kernel fusion). Run the best compressed recipe with the existing fusion flags in `configure_mps_model`. No new kernels; checks whether the two kinds of optimization add.
- **L1-d `torch.compile` on MPS** (lab 1 §4.4), flag `--compile`. Try on the FFN and attention only. Likely partly unsupported on MPS; one 2-prompt test, then drop if it fails.
- **L1-e Memory-efficient attention at the last scales** (lab 1 §5). Check that attention uses fused SDPA at 64×64; if it materializes the full score matrix, chunk queries to cap peak memory. Flag `--attn-chunk N`; exact output.

### Lab 2: pruning

- **L2-a Sensitivity-selected unstructured sparsity** (lab 2 Q4–Q5). Add a `sparse` sensitivity scan per block and per layer type, then build `sparse` schedules (e.g. 30%, 50% average). Storage only on MPS.
- **L2-b Automatic schedule search** (lab 2 exploration: grid search). Search the per-block ratio list under a storage budget, scored by the local error proxy and confirmed on 4 prompts. Feeds L3-a.
- **L2-c Recovery after pruning, closed form** (lab 2 finetuning, done without training). Same as Next #3: least-squares refit of `down_proj`, recipe key `ffn_refit=1`.
- **L2-d Recovery after pruning, light finetune** (lab 2 finetuning). Tune only biases and norm scales of pruned blocks to match dense block outputs on calibration rows. Key `recover=bias`. Check memory on 2 blocks first.
- **L2-e Channel ranking ablation** (lab 2 Q8–Q9). Frobenius norm (lab's criterion) vs Wanda vs Wanda + compensation, end to end on dev20 at the same schedule.
- **L2-f Fine-grained vs channel pruning at equal storage** (lab 2 Q11). Same storage budget, compare quality and latency. Answers the lab question for HART.
- **L2-g Attention head pruning** (Lec 4 structured pruning). Score heads by output norm × activation (Wanda-style) and drop the weakest heads per block. Key `heads=0.125`.
- **L2-h Depth pruning** (adapted). Next #7. Key `drop_blocks=12-17`.
- **L2-i Wanda 50% + W4** (lab 2 + lab 4). Fine-grained pruning followed by quantization, with masks kept: the Deep Compression pipeline order.

### Lab 3: neural architecture search, applied to compression policies

- **L3-a Evolutionary search over compression policies** (lab 3 Q7–Q9; Lec 4 AMC, Lec 6 HAQ). Genome = per-block FFN ratio + per-layer bit width. Efficiency predictor = analytic storage (and latency from L1-a). Accuracy predictor = a small regressor trained on local errors and a few 4-prompt CLIP scores (lab 3 Q3–Q4). Search under constraints like "≤ 400 MiB" (lab 3 Q9). Produces schedule JSONs.
- **L3-b Random-search baseline** (lab 3 Q5), to show evolution beats random.
- **L3-c Scale-adaptive width** (lab 3 elastic-width supernet; **new** for HART). Full FFN width at early scales, a top-ranked slice at the 48×48 and 64×64 scales; same weights, no extra memory. Key `late_ffn=0.5`.

### Lab 4: quantization

- **L4-a Group size sweep**: W4 with g32, g64, g128, g256, and per-channel (lab 4 Part A). Storage vs quality curve.
- **L4-b Bit-width sweep**: W8, W6, W5, W4, W3, W2-g64 with AWQ (lab 4).
- **L4-c Symmetric vs asymmetric** (lab 4 Q2 zero point). Key `sym=1`.
- **L4-d Keep 1% salient channels in fp16** (lab 4 Q5.1) vs **random 1%** (Q5.2) vs **AWQ scaling** (Q6.3), at W3 where differences are largest. Key `keep_salient=0.01`, `keep_random=0.01`.
- **L4-e Fixed scale factors s = 1, 2, 3, 4** (lab 4 Q6.2) vs searched α. Key `awq_s=2`.
- **L4-f AWQ grid density and calibration size** (lab 4 Q6.3): `n_grid` 10/20/40 and 128/512 calibration rows.
- **L4-g Mixed precision** (Lec 6 HAQ). Next #6. Key `bits_file=<json>`.
- **L4-h Quantize the diffusion head** (`q_scope=all`).

### Lab 5: deployment on a laptop

- **L5-a Packed int4 checkpoint on disk** (lab 5 / TinyChat). Real file size and load time.
- **L5-b Roofline-guided kernel choice** (lab 5 + lab 1; **new**). The int4 MPS kernel lost to fp16 at large M, but early scales have small M and are memory-bound. Use `_weight_int4pack_mm` only for scales below a token threshold and dequantize to fp16 for the rest. Flag `--int4-below-tokens N`. Check memory: it must not keep two weight copies.

### Lectures: pruning II (Lec 4), quantization II (Lec 6)

- **P-c NetAdapt-style latency-driven pruning** (Lec 4 NetAdapt). Each round, try pruning one more step in each block, measure real latency on MPS from a lookup table, and keep the block that gives the best latency saving per unit of error. Uses measured latency instead of MACs, which matters because MACs have not predicted MPS latency so far.
- **P-d Iterative pruning with recovery** (Lec 4 iterative pruning). Prune in 2–3 steps to the target with a refit (L2-c) after each step, vs one shot.
- **Q-c Bias correction for quantization error** (Lec 6 data-free quantization, Nagel et al.). Add `(W - Q(W)) · E[x]` to each layer's bias so the expected output is unchanged. Nearly free. Key `qbias=1`.
- **Q-d Adaptive rounding, light** (Lec 6 AdaRound). Choose round-up vs round-down per weight to minimize layer output error on calibration rows, at W3/W4, for the layers with the largest AWQ error first.
- **Q-e Two-level scales** (Lec 6 VS-Quant). Integer per-group scales under one fp16 scale per channel, to cut the 20/g bit overhead at small group sizes (makes g32/g64 cheaper).
- **Q-f Activation range calibration** for the simulated W8A8 run (Lec 6 dynamic range / clipping): min-max vs percentile clipping.

- **P-a Dynamic activation sparsity in the FFN** (Lec 4 activation sparsity; Lec 13 contextual sparsity). Zero the smallest |h| entries per token before `down_proj` (threshold from calibration). Quality only on MPS; shows how much the FFN could skip. Key `act_sparse=0.5`.
- **P-b M:N (2:4) sparsity, simulated** (Lec 4 M:N sparsity). Quality only.
- **Q-a K-means (codebook) quantization** at 4 and 3 bits (Lec 6 k-means quantization; Deep Compression). Key `kmeans=1`.
- **Q-b Deep Compression storage**: pruning + k-means + Huffman-coded indices, reported as one storage number.

### More pruning recipes

- **K-c Scale-window attention**: `--attn-window 1` −10% time but CLIP 0.319, FID-20 276; `--attn-window 2` −5%, CLIP 0.324. Coarse scales carry layout the last scales need. K-d dropped with it. See Dec 1 · Overnight 04–05.
- **L2-c Least-squares refit** (`ffn_refit=1`): lowers FFN error but not image quality (Overnight 10). Code kept, off by default.
- **PR-a Trim padded text tokens** (exact; Lec 15 KV-cache optimization). Prompts are padded to 300 tokens and masked, yet every scale attends over all 300. Drop the masked positions from the context and KV cache. Output should be identical or within fp16 noise, with less attention work and memory at every scale.
- **PR-b Prune the diffusion head** (Lec 4 channel pruning). The residual diffusion MLP runs on every token at every diffusion step. Wanda channel pruning of its `res_blocks` MLPs, and dropping res blocks. Profile first (Next #2).
- **PR-c Residual-stream width pruning** (Lec 9 Minitron: width pruning + distillation). Remove the least active of the 1,536 hidden channels from every block at once. The largest structured cut, so the riskiest; needs L2-c refit and probably D-a.
- **PR-d Attention head-dimension pruning** (Lec 4 structured pruning). Shrink each head's q/k and v dimensions (e.g. 64 → 48) instead of removing whole heads.
- **PR-e Merge instead of drop** (Lec 4 weight sharing idea). Fold each removed FFN channel into its most similar kept channel (adding its `down_proj` column) instead of discarding it.
- **PR-f Activation-aware low-rank factorization** (related: ASVD; Lec 18 SVDQuant uses low rank). Replace `qkv`/`proj`/FFN weights with rank-r factors chosen on calibration activations. A structured cut that can speed up dense fp16 matmuls.
- **PR-g SparseGPT-style unstructured pruning with weight updates** (related: Optimal Brain Surgeon / SparseGPT). Prune and update the remaining weights to compensate, using the calibration covariance. Compare with Wanda at 50%.
- **PR-h Global vs per-layer thresholds** (Lec 4 / lab 2). Unstructured pruning with one global threshold instead of a fixed ratio per layer.
- **PR-i Prune before vs after quantization, and sparsity-aware ranges** (Lec 6 Deep Compression pipeline). Ordering ablation, and excluding pruned zeros when computing quantization ranges.

### More quantization recipes

- **QX-a Quantize the Qwen text encoder** (Lec 13 AWQ for visual language models). At 1.5B parameters (~3 GB fp16), it is more than twice HART's size. W4 AWQ would cut total system storage far more than any HART recipe and could let it stay resident (no pre-encode needed). Measure CLIP/FID with the quantized encoder.
- **QX-b Quantize the VAE decoder** (Lec 6 linear quantization). W8 then W4 on its convolutions; quality-sensitive, so check PSNR of decoded images against dense latents.
- **QX-c AWQ weight clipping search** (Lec 13 AWQ). The full AWQ method also searches a clipping ratio per group after scaling; the lab version omits it. Usually helps most at W3. Key `awq_clip=1`.
- **QX-d FP4, NF4 and FP8 formats** (Lec 18 FP4 precision; related: NF4 from QLoRA). Simulated E2M1 FP4 with small-group scales (MXFP4/NVFP4 style), NF4, and FP8 E4M3, against INT4/INT8 at the same bits.
- **QX-e GPTQ** (related; the standard error-compensating PTQ method). Quantize columns one at a time and push the error onto remaining columns using the calibration covariance. Compare with AWQ at W3 and W4.
- **QX-f Hadamard rotation before quantization** (related: QuaRot/QuIP incoherence processing). Rotate the FFN `down_proj` input to spread HART's outlier channels before W3/W4 quantization, folding the rotation into the weights where possible.
- **QX-g Per-layer group size** (Lec 6 granularity). Smaller groups only for the layers with the largest AWQ error, larger elsewhere, at a fixed storage budget.
- **QX-h Entropy coding of quantized weights** (Lec 6 Deep Compression Huffman stage). Report the Huffman-coded size of the W4/W3 checkpoints.
- **QX-i Per-group k-means codebooks** (Lec 6 k-means quantization). A 16-entry codebook per group instead of a uniform grid, at W4.

### Lectures: distillation (Lec 9)

- **D-a Block-wise distillation of a pruned/quantized model** with LoRA on pruned blocks (Lec 9 KD; Lec 9 cites Minitron, pruning + KD for compact LMs). Only if L2-c and L2-d leave a gap; memory check first.
- **D-b Feature and attention-map matching** (Lec 9 FitNets, attention transfer). The loss for D-a: match intermediate block outputs and attention maps of the dense teacher, not only the final logits.

### Lectures: LLM deployment (Lec 13), long context (Lec 15)

- **K-a KV-cache quantization to 8 and 4 bits**, per head and per token group (Lec 13 QServe; Lec 15 DuoAttention + KV quantization; Lec 18 Quant VideoGen smooth-then-quantize). Simulated; targets peak memory on 16 GiB. Try plain per-token, then smoothing first as in Quant VideoGen.
- **K-b SmoothQuant W8A8, simulated** (Lec 13), with the migration strength α sweep from the slides. Activation quantization cost, for hardware with int8 GEMM.
- **K-c Scale-window attention with text sinks** (Lec 15 StreamingLLM attention sinks and window attention; Lec 18 Radial Attention decaying density; **new** for HART). At late scales, attend only to the text tokens, the first scales (as sinks) and the previous 1–2 scales instead of all earlier tokens. Cuts KV memory and attention cost at the biggest scales. Flag `--attn-window K`.
- **K-d Head-wise windows** (Lec 15 DuoAttention retrieval vs streaming heads; Lec 18 Sparse VideoGen head classification by online profiling). Measure per head how much attention mass goes to distant scales on calibration prompts; give the window only to local heads, full attention to the rest.

- **K-e Cumulative-attention KV token pruning** (Lec 15 SpAtten, H2O). Drop earlier-scale KV tokens that received little attention so far; keep text tokens.
- **K-f Query-aware KV page selection** (Lec 15 Quest). Group earlier-scale KV into pages and attend only to the top pages per query block. Quality test first; speed would need kernels.

### Lectures: vision transformers (Lec 16), diffusion models (Lec 17, 18)

- **V-a Token merging at the last scales** (Lec 15 SpAtten token pruning; ToMe is related). Next #8.
- **V-b Sparse refinement at the last scale** (Lec 16 SparseViT window activation pruning). Run the last scale's blocks only on tokens whose prediction changed most from the upsampled previous scale; copy the rest. Key `late_tokens=0.5`.
- **V-c Fewer residual-diffusion-head steps** (Lec 17 DDPM sampling; Lec 18 AnyFlow few-step). Steps 8 → 6 → 4. Flag `--diffusion-steps N`.
- **V-d Cross-scale feature caching** (related: DeepCache; Lec 18 DeltaQuant also exploits similarity between steps). Reuse deep-block outputs from the previous scale (upsampled) at the last scales.
- **V-e Guidance truncation at late scales** (Lec 17 classifier-free guidance; **new** for HART). Drop the unconditional CFG branch at the last 1–2 scales. Flag `--cfg-until-scale N`.
- **V-f SVDQuant-style low-rank branch** (Lec 18 SVDQuant). Rank-16 fp16 part plus W3/W4 remainder. Key `lowrank=16`.
- **V-g Scale-aware calibration** (related: Q-Diffusion timestep-aware calibration, mapped to scales). Separate AWQ scales or calibration weighting per scale band. Key `calib_weight=compute`.
- **V-i Cross-scale delta quantization** (Lec 18 DeltaQuant). Quantize the change in activations from the upsampled previous scale instead of the activation itself; simulated, quality only, for activation quantization.
- **V-j Semantic clustering for attention** (Lec 18 Sparse VideoGen2). Cluster earlier-scale keys and attend to the top-p clusters. Quality test only.
- **V-h Tiled VAE decoding** (MCUNetV2 patch-based inference from the MCUNet lecture; slides not downloaded). Decode the 1024px latent in overlapping tiles to cut decoder peak memory. Flag `--vae-tiles 2`; measure seam error.

### Other new HART-specific ideas

- **N-a Outlier-token-aware quantization.** Keep the massive-activation tokens from blocks 0–1 on a high-precision path; quantize everything else harder.
- **N-b Residual-normalized sensitivity scan.** Divide FFN error by the residual-stream norm so blocks 0–1 score correctly; rebuild schedules.
- **N-c Scale-adaptive depth.** Skip the least important blocks only at the last scales.
- **N-d Throughput mode.** Batch 2 prompts per call with the freed memory from the best recipe; report images per minute next to latency (Lec 13 batching).

### Out of scope

Full QAT or full finetuning, NAS that trains a supernet, binary/ternary networks, distributed
training and multi-device inference (DistriFusion), replacing the VAE (Lec 17 DC-AE needs
retraining), speculative decoding (Lec 13; no draft model for HART), and new hand-written
Metal kernels.

## Done

_(one line per experiment: name, exact recipe string or flag, result, link to its log entry)_

- **01 Memory fix**: `--empty-cache-between-images` (default on). Peak flat at ≤7.8 GiB (was rising to 9.1), 12.71 s/image, 20/20 images identical. Log: Dec 1 · Overnight 01.
- **02 Profile**: `python -m hart.compression.profile_stages`. Transformer 80% (64×64 scale alone 40%), attention 61% of transformer, FFN 31%, diffusion head 9%, VAE 10%. Log: Dec 1 · Overnight 02.
- **03 AWQ clipping**: `awq_clip=1`. W3 g128: CLIP 0.269 → 0.308, FID-20 310 → 266 at 357 MiB; W4: layer error −31%, images unchanged within noise. Log: Dec 1 · Overnight 03.
- **04–05 Guidance truncation**: `--cfg-truncate-last 1`: 10.28 s (−19%), CLIP 0.3324, FID-20 240; `--cfg-truncate-last 2`: 9.18 s (−28%), CLIP 0.3335, FID-20 245. Log: Dec 1 · Overnight 04–05.
- **06 Truncation limit**: K = 2 + head 8.66 s (−32%), FID-20 238; K = 3 8.65 s, CLIP 0.3324; K = 4 8.40 s but CLIP 0.3287, FID-20 252. Use K = 3 + head. Log: Dec 1 · Overnight 06.
- **07 Combined**: with K = 3 + head, W4 g128 + clip: 438 MiB, 8.13 s (−36%), CLIP 0.3286, FID-20 261; 10% + W4: 415 MiB, 7.96 s, CLIP 0.3245; W3: 357 MiB, CLIP 0.309. Log: Dec 1 · Overnight 07.
- **08 Text encoder W4 AWQ**: `--text-quant w=4,g=128,awq=1,clip=1`: text 2,944 → 1,095 MiB; with W4 HART the pipeline is 1,533 MiB (2.8× smaller), CLIP 0.3315, FID-20 260. Log: Dec 1 · Overnight 08.
- **09 Text encoder W3 + embeddings**: `--text-quant w=3,g=128,awq=1,clip=1,emb=1`: text 581 MiB, pipeline 1,019 MiB (4.3× smaller), CLIP 0.3339, FID-20 249. W4 + `emb=1`: 765 MiB, CLIP 0.3306. Log: Dec 1 · Overnight 09.
- **10 Mixed precision + refit**: greedy W3/W4 (397 MiB) CLIP 0.318, on the W3–W4 line; `ffn_refit=1` lowers FFN error 0.172 → 0.150 but CLIP 0.3131 vs 0.3133. Neither kept. Log: Dec 1 · Overnight 10.
- **11 eval100**: dense 12.72 s, CLIP 0.3243, FID-100 178.4, 4,341 MiB; truncation 8.12 s, ΔCLIP −0.0016 [−0.0033, +0.0002], FID-100 177.6; full pipeline 1,019 MiB, 8.13 s, ΔCLIP −0.012 [−0.018, −0.007], FID-100 183.3. Log: Dec 1 · Overnight 11.
- **12–14 Group 64, diffusion steps, block importance**: W4 g64 450 MiB CLIP 0.337; W3 g64 no better than g128; `--diffusion-steps 4` 7.84 s at CLIP 0.3323; most skippable late blocks 19, 20, 23, 21. Log: Dec 1 · Overnight 12–14.
- **15–16 Depth pruning + KV cache**: skip 19,20,21,23 at scales ≥ 36: 7.43 s (−42%), CLIP 0.3327, FID-20 245; 6 blocks 7.08 s, CLIP 0.3307. KV8 free (CLIP 0.3331), KV4 CLIP 0.3234. Log: Dec 1 · Overnight 15–16.
- **17 Fastest**: truncation + skip 4 blocks + 4 head steps: 7.13 s (−44%), CLIP 0.3320 (dense weights); with W4 HART + W4 text: 1,203 MiB, CLIP 0.3329, FID-20 285 (noisy). Log: Dec 1 · Overnight 17.
- **18 Fastest profile**: last three scales −58%, head −74%; small scales (1.69 s, 25%) and VAE decoder (1.15 s, 17%) are now the untouched remainder. Log: Dec 1 · Overnight 18.
- **19 Noise baseline**: dense with seed offsets 1,000 / 2,000: CLIP 0.3349 / 0.3330, FID-20 253 / 245 (vs 0.3331 / 238). Dev20 noise ≈ 0.002 CLIP, 15 FID-20. Log: Dec 1 · Overnight 19.
- **20 Metal fusions stacked**: `--mps-experiment fused-rope --fused-rmsnorm` on the fastest configuration: 6.69 s (−47% vs dense), 20/20 images identical to unfused. Log: Dec 1 · Overnight 20.
- **21–22 Final fast + small**: 6.69 s (−47%), 1,203 MiB, CLIP 0.3329. Skipping 6 blocks at 64×64 only: 6.74 s, no gain. Log: Dec 1 · Overnight 21–22.
- **23 Attribution**: 60 paired images each: W4 HART ΔCLIP −0.0050 [−0.011, +0.001], FID-20 +16; W3 text −0.0064 [−0.012, −0.001]. Costs add up to the eval100 −0.012. Log: Dec 1 · Overnight 23.
- **24 W4 text encoder**: ΔCLIP −0.0044 [−0.0096, +0.0009], FID-20 240 / 247 / 240 (dense-level), 765 MiB. Recommended over W3 text. Log: Dec 1 · Overnight 24.
- **25 W4 g64 HART**: ΔCLIP −0.0008 [−0.0055, +0.0041] vs −0.0050 for g128, +12 MiB; FID-20 still ~+11. Recommended. Log: Dec 1 · Overnight 25.
- **26 Fastest flags × 3 seeds**: skip 4 blocks + 4 head steps on top of truncation: 6.69 s, ΔCLIP −0.0006 [−0.0026, +0.0014], FID-20 unchanged. Log: Dec 1 · Overnight 26.

## Dropped

_(experiment, reason)_

- **PR-a Trim padded text tokens**: padded tokens are not masked at inference (`attn_bias=None`), so trimming is not exact, and it would remove at most ~3% of attention keys. See Dec 1 · Overnight 02.
