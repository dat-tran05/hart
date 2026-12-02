# Turning optimizations on and off

Every compression technique in this package is a **recipe key** that is off by default.
A recipe is a comma-separated `key=value` string. Keys you leave out keep their
defaults, so a model is only changed by what the recipe string names, and `dense`
(or an empty recipe) is the unmodified model.

```bash
# dense baseline (nothing applied)
.venv/bin/python -m evaluation.compression_eval --output-dir samples/my-run --recipes dense

# turn things on by naming them; mix and match freely
.venv/bin/python -m evaluation.compression_eval --output-dir samples/my-run \
    --calibration checkpoints/calibration/calib20.pt \
    --recipes dense "w=4,g=128" "schedule=samples/sensitivity-token/schedule-ffn10.json,w=4,g=128"
```

To leave one optimization out of a combined recipe, delete its key (or set it to its
default). To reproduce any logged result, copy the `recipe` column from that run's
`summary.csv` or the recipe named in `docs/log.md`.

The same strings work in the integrated profiler:
`evaluation/run_mjhq_performance_evaluation.sh --compression "<recipe>" --calibration <file>`.

## Recipe keys

Defaults are in brackets; the default means "off".

| Key | What it does | Off / default | Source |
| --- | --- | --- | --- |
| `ffn` | Structured FFN channel pruning ratio, same in every block | `0` | lecture |
| `schedule` | JSON file of per-block ratios (`{"ffn": [...24...], "sparse": [...]}`), e.g. from the sensitivity scan; overrides `ffn` and `sparse` | `""` | lab 2 (sensitivity) |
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

These are flags of `python -m evaluation.compression_eval`, not recipe keys. The
first three only change memory behaviour and never change the generated pixels;
the others change the sampling or the text encoder and are marked as such.

| Flag | Default | Turn off with |
| --- | --- | --- |
| Release each layer's attention cache after its last use | on | `--no-release-final-kv` |
| Pre-encode prompts, then free the Qwen text encoder | on | `--keep-text-encoder` |
| Clear the MPS allocator cache after every image | on | `--no-empty-cache-between-images` |
| Guidance truncation: no CFG at the last K scales (changes the images; see `guidance.py`) | off (`--cfg-truncate-last 0`) | `--cfg-truncate-last 0` |
| With guidance truncation, also run the residual diffusion head on the conditional half only | off | omit `--cfg-truncate-head` |
| Residual diffusion head sampling steps (model default 8; fewer steps changes the images) | `--diffusion-steps 0` (default) | `--diffusion-steps 0` |
| Quantize the Qwen text encoder's Linears (and optionally embeddings), e.g. `--text-quant w=4,g=128,awq=1,clip=1`; add `gptq=1` for sequential layer-by-layer GPTQ; AWQ calibrates on `--text-calibration` prompts (changes the images) | off | omit `--text-quant` |
| Depth pruning: skip transformer blocks `--skip-blocks I,J`, only at scales with patch size ≥ `--skip-from-pn` (changes the images; `depth.py`, which also ranks blocks with `python -m hart.compression.depth`) | off | omit `--skip-blocks` |
| Simulated N-bit KV cache, asymmetric per (token, head), `--kv-bits 8` or `4` (changes the images; `kv_quant.py`) | off (`--kv-bits 0`) | `--kv-bits 0` |
| Scale-window attention: from scale size `--attn-window-min-pn` (36) on, keep only text, `--attn-sink-scales` first scales and the previous W scales in the KV cache (changes the images; see `attention_window.py`) | off (`--attn-window 0`) | `--attn-window 0` |
| Add an offset to every manifest seed, to measure sampling noise (`--seed-offset 1000`) | `0` | `--seed-offset 0` |
| Mac inference branch's Metal fusions, `--mps-experiment fused-rope --fused-rmsnorm` (exact output per that branch's log) | `baseline` | `--mps-experiment baseline` |
| CLIP / FID scoring | off | (omit `--clip` / `--fid`) |

## Memory

`compression_eval` records two peaks for every image, in `rows[].peak_live_gib` / `peak_driver_gib` and the summary's `max_peak_live_gib` / `max_peak_driver_gib`:

* **live**: bytes held by live tensors (`torch.mps.current_allocated_memory()`), read every 5 ms and after every transformer block and VAE decoder block. This is the MPS counterpart of Lab 1's `torch.cuda.max_memory_allocated()`; it can miss a spike inside one block, so it is a lower bound.
* **driver**: `torch.mps.driver_allocated_memory()` polled every 10 ms, which also counts the allocator's cache of freed blocks (like CUDA's reserved memory). This is the "Sampled peak Metal memory" of the Mac inference branch.

Both cover generation only: in the default pipeline the prompts are encoded and the text encoder freed before any image is generated. Runs made before the live peak was added show "—" in `compare_compression_runs`.

`python -m hart.compression.profile_memory --output … [speed flags]` records the peak live-tensor memory and the peak Metal driver memory per stage: text encoding, each transformer scale, the diffusion head and the decoder. `--empty-cache-in-decoder` (`vae_memory.py`) releases the allocator cache after every upsampling block of the VAE decoder. That lowers the driver peak by about 0.8 GiB with bit-identical output, at about 0.2 s per image. It is off by default and is not used in any reported configuration.

## Final configurations on another Mac

`evaluation/run_compression_eval100.sh` runs the four reported configurations (dense, fast, fast-small and smallest) on eval100. Each configuration runs in its own process, with the same prompts and seeds. The script then writes a paired comparison against dense to `<output-dir>/comparison.md`. It also records the chip, macOS, torch version, git revision and power source in `machine.json`, and keeps the Mac awake. A finished configuration is skipped when the script is re-run.

```bash
bash evaluation/run_compression_eval100.sh --output-dir evaluation-results/compression-eval100-m3max
bash evaluation/run_compression_eval100.sh --limit 2 --output-dir /tmp/smoke   # about 10 min check
```

`python -m evaluation.compare_compression_runs` makes the same table for any set of `compression_eval` runs.

## Rules for adding an optimization

1. Add a key to `DEFAULTS` in `recipe.py` whose default leaves the model unchanged.
2. Add a row to the table above (what it does, how to turn it off, its source tag).
3. A runtime-only change gets an `argparse.BooleanOptionalAction` flag instead, with the old behaviour reachable.
4. With every new key at its default, the dense output must stay pixel-identical to `samples/dev20-quant/dense`.
5. Log the exact recipe string with every result.
