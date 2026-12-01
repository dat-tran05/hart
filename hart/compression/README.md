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
| `ffn_skip` | Blocks kept dense, dash-separated, e.g. `0-1` | `""` | adapted |
| `sparse` | Unstructured pruning ratio per Linear | `0` | lab 2 |
| `sparse_crit` | `wanda` or `magnitude` | `wanda` | lab 2 |
| `sparse_on` | Which Linears get unstructured pruning: `all`, `attn`, `ffn` | `all` | lab 2 |
| `w` | Weight bits; `16` = no quantization | `16` | lab 4 |
| `g` | Quantization group size; `-1` = per output channel | `128` (only acts when `w<16`) | lab 4 |
| `awq` | `1` = AWQ scale search, `0` = plain round-to-nearest | `1` (only acts when `w<16`) | lab 4 |
| `q_scope` | `blocks`, or `all` to also quantize the diffusion-head MLPs | `blocks` | lab 4 |

Keys that only refine another technique (`ffn_crit`, `ffn_comp`, `g`, `awq`, ...)
do nothing unless that technique is turned on.

Order of application: structured pruning, unstructured pruning, then quantization.

## Runtime options (not part of the recipe)

These change memory or timing behaviour, not the model weights, and never change
the generated pixels. Flags of `python -m evaluation.compression_eval`:

| Flag | Default | Turn off with |
| --- | --- | --- |
| Release each layer's attention cache after its last use | on | `--no-release-final-kv` |
| Pre-encode prompts, then free the Qwen text encoder | on | `--keep-text-encoder` |
| CLIP / FID scoring | off | (omit `--clip` / `--fid`) |

## Rules for adding an optimization

1. Add a key to `DEFAULTS` in `recipe.py` whose default leaves the model unchanged.
2. Add a row to the table above (what it does, how to turn it off, its source tag).
3. A runtime-only change gets an `argparse.BooleanOptionalAction` flag instead, with the old behaviour reachable.
4. With every new key at its default, the dense output must stay pixel-identical to `samples/dev20-quant/dense`.
5. Log the exact recipe string with every result.
