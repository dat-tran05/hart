# Turning optimizations on and off

Every compression technique in this package is a **recipe key** that is off by default.
A recipe is a comma-separated `key=value` string. Keys you leave out keep their
defaults, so a model is only changed by what the recipe string names, and `dense`
(or an empty recipe) is the unmodified model.

```bash
# dense baseline (nothing applied)
.venv/bin/python -m evaluation.evaluate --output-dir samples/dense --hart-recipe dense

# turn things on by naming them; mix and match freely
.venv/bin/python -m evaluation.evaluate --output-dir samples/pruned-w4 \
    --calibration checkpoints/calibration/calib20.pt \
    --hart-recipe "ffn=0.1,w=4,g=128" --compare-to samples/dense

# the "fast" configuration: dense weights plus the speed options below
.venv/bin/python -m evaluation.evaluate --output-dir samples/fast --hart-recipe dense \
    --cfg-truncate-last 3 --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 \
    --diffusion-steps 4 --mps-experiment fused-rope --fused-rmsnorm
```

To leave one optimization out of a combined recipe, delete its key (or set it to its
default). To reproduce a run, copy the `recipe` column from that run's `summary.csv`.

Recipes with `w<16`, `ffn`, `sparse` or `gptq` need activation statistics from
calibration prompts (disjoint from the evaluation prompts):

```bash
# Reproduce the reported HART transformer-block calibration.
.venv/bin/python -m hart.compression.calibrate --scope blocks --max-samples 512 \
  --output checkpoints/calibration/calib20.pt
```

For recipes that also target layers outside the transformer blocks, use `--scope all`
and save the statistics to a separate file. See [the full comparison](../../evaluation/README.md#reproduce-the-300-prompt-comparison) for the report commands.

## Recipe keys

Defaults are in brackets; the default means "off".

| Key | What it does | Off / default | Source |
| --- | --- | --- | --- |
| `ffn` | Structured FFN channel pruning ratio, same in every block | `0` | lecture |
| `schedule` | JSON file of per-block ratios (`{"ffn": [...24...], "sparse": [...]}`); overrides `ffn` and `sparse` | `""` | lab 2 (sensitivity) |
| `ffn_crit` | Channel ranking: `wanda` or `magnitude` | `wanda` | lab 2 |
| `ffn_comp` | Fold removed channels' mean output into a `down_proj` bias | `1` (only acts when pruning) | related (FLAP) |
| `ffn_refit` | Least-squares refit of `down_proj` (and its bias) on calibration rows after channel removal, ridge toward the bias-compensated weights | `0` | Lec 4 channel pruning with reconstruction |
| `ffn_skip` | Blocks kept dense, dash-separated, e.g. `0-1` | `""` | adapted |
| `sparse` | Unstructured pruning ratio per Linear | `0` | lab 2 |
| `sparse_crit` | `wanda` or `magnitude` | `wanda` | lab 2 |
| `sparse_on` | Which Linears get unstructured pruning: `all`, `attn`, `ffn` | `all` | lab 2 |
| `w` | Weight bits; `16` = no quantization | `16` | lab 4 |
| `g` | Quantization group size; `-1` = per output channel | `128` (only acts when `w<16`) | lab 4 |
| `awq` | `1` = AWQ scale search, `0` = plain round-to-nearest | `1` (only acts when `w<16`) | lab 4 |
| `bits` | JSON file `{"layer name": bits}` overriding `w` per layer (mixed precision); `16` keeps a layer FP16. Layer names as in `hart.compression.calibration.target_layers` | `""` | Lec 6 HAQ |
| `awq_clip` | `1` = after AWQ scaling, search a clipping ratio per (output row, group) that minimizes output error; kept only if it lowers the layer's error | `0` | Lec 13 AWQ (step omitted in lab 4) |
| `gptq` | `1` = GPTQ error compensation instead of rounding each weight on its own (on the AWQ-scaled weights when `awq=1`; `awq_clip=1` adds its clip search). Needs a calibration file made with `python -m hart.compression.calibrate --hessian --output checkpoints/calibration/calib20-hessian.pt` (2.6 GB, about 20 min on 16 GiB) | `0` | Lec 13 GPTQ |
| `q_scope` | `blocks`, or `all` to also quantize the diffusion-head MLPs | `blocks` | lab 4 |

Keys that only refine another technique (`ffn_crit`, `ffn_comp`, `g`, `awq`, ...)
do nothing unless that technique is turned on.

Order of application: structured pruning, unstructured pruning, then quantization.

## Runtime options (not part of the recipe)

The dataset evaluator pre-encodes prompts, frees Qwen before image generation, releases each layer’s KV cache after its final use, and clears unused MPS memory between images. All presets share these settings.

| Flag | Default | Turn off with |
| --- | --- | --- |
| Guidance truncation: no CFG at the last K scales (changes the images; see `speed.py`) | off (`--cfg-truncate-last 0`) | `--cfg-truncate-last 0` |
| With guidance truncation, also run the residual diffusion head on the conditional half only | off | omit `--cfg-truncate-head` |
| Residual diffusion head sampling steps (model default 8; fewer steps changes the images) | `--diffusion-steps 0` (default) | `--diffusion-steps 0` |
| Quantize the Qwen text encoder's Linears (and optionally embeddings), e.g. `--text-quant w=4,g=128,awq=1,clip=1`; add `gptq=1` for sequential layer-by-layer GPTQ; AWQ calibrates on `--text-calibration` prompts (changes the images) | off | omit `--text-quant` |
| Depth pruning: skip transformer blocks `--skip-blocks I,J`, only at scales with patch size ≥ `--skip-from-pn` (changes the images; `python -m hart.compression.speed --output block-importance.json` ranks blocks by how little they change the residual stream) | off | omit `--skip-blocks` |
| Add an offset to every manifest seed, to measure sampling noise (`--seed-offset 1000`) | `0` | `--seed-offset 0` |
| Mac inference branch's Metal fusions, `--mps-experiment fused-rope --fused-rmsnorm` (exact output per that branch's log) | `baseline` | `--mps-experiment baseline` |
| CLIP / FID scoring | off | (omit `--clip` / `--fid`) |

## Memory

`evaluation.evaluate` records two peaks for every image, in `rows[].peak_live_gib` / `peak_driver_gib` and the summary's `max_peak_live_gib` / `max_peak_driver_gib`:

* **live**: bytes held by live tensors (`torch.mps.current_allocated_memory()`), read every 5 ms and after every transformer block and VAE decoder block. This is the MPS counterpart of Lab 1's `torch.cuda.max_memory_allocated()`; it can miss a spike inside one block, so it is a lower bound.
* **driver**: `torch.mps.driver_allocated_memory()` polled every 10 ms, which also counts the allocator's cache of freed blocks (like CUDA's reserved memory). This is the "Sampled peak Metal memory" of the Mac inference branch.

Both cover generation only: in the default pipeline the prompts are encoded and the text encoder freed before any image is generated.

## Final configurations on another Mac

After preparing calibration, run each preset on the same eval100 manifest and save it to its own fresh directory. Set `MJHQ_REFS` to the directory containing the matching reference images.

```bash
for preset in dense fast fast-small smallest; do
  .venv/bin/python -m evaluation.evaluate --preset "$preset" \
    --prompts evaluation/prompts/mjhq-eval100.jsonl \
    --clip --fid --reference-dir "${MJHQ_REFS:?Set MJHQ_REFS to the MJHQ image directory}" \
    --output-dir "evaluation-results/eval100/$preset" || break
done
```

Once all four runs have finished, generate the paired report from their saved results.

```bash
.venv/bin/python -m evaluation.evaluate compare --baseline dense \
  --run dense=evaluation-results/eval100/dense --run fast=evaluation-results/eval100/fast \
  --run fast-small=evaluation-results/eval100/fast-small --run smallest=evaluation-results/eval100/smallest \
  --output evaluation-results/eval100/comparison
```

## Rules for adding an optimization

1. Add a key to `DEFAULTS` in `recipe.py` whose default leaves the model unchanged.
2. Add a row to the table above (what it does, how to turn it off, its source tag).
3. A runtime-only change gets an `argparse.BooleanOptionalAction` flag instead, with the old behaviour reachable.
4. With every new key at its default, the dense output must stay pixel-identical to the unmodified model's.
5. Record the exact recipe string with every result.
