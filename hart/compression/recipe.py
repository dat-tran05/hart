"""Apply a pruning + quantization recipe to a loaded HART model.

A recipe is a comma-separated ``key=value`` string so it fits on a command line
and in a CSV column, for example::

    ffn=0.25                         # structured: drop 25% of FFN channels (real speedup)
    sparse=0.5                       # unstructured Wanda 50% in every block Linear
    w=4,g=128                        # AWQ W4A16, group 128
    ffn=0.25,w=4,g=128               # prune, then quantize what is left
    sparse=0.5,sparse_crit=magnitude,w=8,awq=0

Keys (defaults in brackets):

  ffn         structured FFN channel pruning ratio [0]
  ffn_crit    wanda | magnitude [wanda]
  ffn_comp    1 = fold removed channels' mean output into a down_proj bias [1]
  ffn_refit   1 = least-squares refit of down_proj on calibration rows (replaces ffn_comp) [0]
  ffn_skip    dash-separated block indices to keep dense, e.g. 0-1-23 []
  sparse      unstructured sparsity per Linear [0]
  sparse_crit wanda | magnitude [wanda]
  sparse_on   all | attn | ffn: which block Linears get unstructured pruning [all]
  w           weight bits; 16 = no quantization [16]
  g           quantization group size along the input dim; -1 = per channel [128]
  awq         1 = AWQ scale search, 0 = round-to-nearest [1]
  bits        JSON file {"layer name": bits} overriding w per layer (mixed precision, Lec 6 HAQ);
              16 leaves a layer unquantized []
  awq_clip    1 = also search a per-group clipping ratio after AWQ scaling [0]
  gptq        1 = GPTQ error compensation instead of rounding each weight independently; needs a
              calibration file made with ``calibrate --hessian``. With awq=1 it runs on the AWQ-scaled
              weights; awq_clip=1 adds GPTQ's per-group clip search [0]
  q_scope     blocks | all (all adds the diffusion-head MLPs) [blocks]
  schedule    JSON file {"ffn": [24 ratios], "sparse": [24 ratios]} overriding the
              uniform ratios per block (e.g. from the sensitivity scan)

Order matches Deep Compression: structured prune, unstructured prune, quantize.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import nn

from .calibration import input_keys, target_layers
from .pruning import prune_ffn_channels_, unstructured_prune_
from .quantization import awq_quantize_, gptq_quantize_, rtn_quantize_

DEFAULTS = {
    "ffn": 0.0, "ffn_crit": "wanda", "ffn_comp": 1, "ffn_refit": 0, "ffn_skip": "",
    "sparse": 0.0, "sparse_crit": "wanda", "sparse_on": "all",
    "w": 16, "g": 128, "awq": 1, "awq_clip": 0, "gptq": 0, "bits": "", "q_scope": "blocks", "schedule": "",
}


def parse_recipe(spec: str | None) -> dict:
    recipe = dict(DEFAULTS)
    if not spec or spec in {"none", "dense"}:
        return recipe
    for item in spec.split(","):
        key, sep, value = item.strip().partition("=")
        if not sep or key not in DEFAULTS:
            raise ValueError(f"bad recipe item {item!r}; known keys: {', '.join(DEFAULTS)}")
        recipe[key] = type(DEFAULTS[key])(value)
    if not 0 <= recipe["ffn"] < 1 or not 0 <= recipe["sparse"] < 1:
        raise ValueError("pruning ratios must be in [0, 1)")
    if recipe["w"] not in {2, 3, 4, 5, 6, 8, 16}:
        raise ValueError("w must be one of 2, 3, 4, 5, 6, 8, 16")
    return recipe


def recipe_needs_calibration(recipe: dict) -> bool:
    wanda = (recipe["ffn"] > 0 and recipe["ffn_crit"] == "wanda") or (recipe["sparse"] > 0 and recipe["sparse_crit"] == "wanda")
    return wanda or (recipe["ffn"] > 0 and (recipe["ffn_comp"] or recipe["ffn_refit"])) or bool(recipe["schedule"]) or (recipe["w"] < 16 and (recipe["awq"] or recipe["gptq"]))


def load_calibration(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _block_index(name: str) -> int | None:
    match = re.match(r"blocks\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def compress_model(model: nn.Module, spec: str | dict | None, calibration: dict | str | Path | None = None) -> dict:
    """Compress ``model`` in place and return a report (ratios, AWQ alphas, model size)."""
    recipe = parse_recipe(spec) if not isinstance(spec, dict) else spec
    if isinstance(calibration, (str, Path)):
        calibration = load_calibration(calibration)
    if recipe_needs_calibration(recipe) and calibration is None:
        raise ValueError("this recipe needs a calibration file (python -m hart.compression.calibrate)")
    stats = calibration["stats"] if calibration else {}
    depth = len(model.blocks)

    schedule = json.loads(Path(recipe["schedule"]).read_text()) if recipe["schedule"] else {}
    skip = {int(i) for i in recipe["ffn_skip"].split("-") if i != ""}
    ffn_ratios = schedule.get("ffn", [recipe["ffn"]] * depth)
    ffn_ratios = [0.0 if i in skip else float(r) for i, r in enumerate(ffn_ratios)]
    sparse_ratios = [float(r) for r in schedule.get("sparse", [recipe["sparse"]] * depth)]

    report: dict = {"recipe": recipe, "ffn_hidden": [], "awq": {}}

    # Structured FFN pruning. Statistics of the down_proj input must be re-indexed afterwards.
    kept_channels: dict[int, torch.Tensor] = {}
    for i, block in enumerate(model.blocks):
        ratio = ffn_ratios[i]
        if ratio > 0:
            record = stats.get(f"blocks.{i}.ffn.down_proj")
            kept_channels[i] = prune_ffn_channels_(
                block.ffn, ratio,
                act_norm=record["l2_norm"] if record else None,
                act_mean=record["mean"] if record else None,
                criterion=recipe["ffn_crit"], bias_compensation=bool(recipe["ffn_comp"]),
                refit_samples=record["samples"] if recipe["ffn_refit"] and record else None,
            )
        report["ffn_hidden"].append(block.ffn.down_proj.in_features)
        if getattr(block.ffn, "refit_info", None):
            report.setdefault("ffn_refit", {})[i] = block.ffn.refit_info

    q_scope = recipe["q_scope"] if recipe["w"] < 16 else "blocks"
    layers = target_layers(model, q_scope)
    keys = input_keys(layers)

    def layer_stats(name: str) -> dict | None:
        record = stats.get(keys[name])
        block = _block_index(name)
        if record is None or not name.endswith("ffn.down_proj") or block not in kept_channels:
            return record
        index = kept_channels[block]
        return {**record, "mean": record["mean"][index], "mean_abs": record["mean_abs"][index],
                "l2_norm": record["l2_norm"][index], "samples": record["samples"][:, index],
                **({"hessian": record["hessian"][index][:, index]} if "hessian" in record else {})}

    # Unstructured pruning.
    masks = {}
    for name, (linear, _) in layers.items():
        block = _block_index(name)
        if block is None or sparse_ratios[block] <= 0:
            continue
        kind = "attn" if ".attn." in name else "ffn"
        if recipe["sparse_on"] not in {"all", kind}:
            continue
        record = layer_stats(name)
        masks[name] = unstructured_prune_(linear, sparse_ratios[block],
                                          record["l2_norm"] if record else None, recipe["sparse_crit"])

    # Weight-only quantization (optionally mixed precision per layer).
    layer_bits = json.loads(Path(recipe["bits"]).read_text()) if recipe["bits"] else {}
    unknown = set(layer_bits) - set(layers)
    if unknown:
        raise ValueError(f"bits file names unknown layers: {sorted(unknown)[:3]}")
    report["layer_bits"] = {name: int(layer_bits.get(name, recipe["w"])) for name in layers}
    if recipe["w"] < 16 or layer_bits:
        for name, (linear, _) in layers.items():
            bits = report["layer_bits"][name]
            if bits >= 16:
                continue
            if recipe["gptq"]:
                record = layer_stats(name)
                if record is None or "hessian" not in record:
                    raise ValueError("gptq=1 needs a calibration file made with `calibrate --hessian`")
                report["awq"][name] = gptq_quantize_(
                    linear, record["hessian"], bits, recipe["g"],
                    record["mean_abs"] if recipe["awq"] else None, record["samples"],
                    clip=bool(recipe["awq_clip"]))
            elif recipe["awq"]:
                record = layer_stats(name)
                report["awq"][name] = awq_quantize_(linear, bits, recipe["g"],
                                                    record["mean_abs"], record["samples"],
                                                    clip=bool(recipe["awq_clip"]))
            else:
                rtn_quantize_(linear, bits, recipe["g"])
            if name in masks:  # quantization must not resurrect pruned weights
                linear.weight.data.mul_(masks[name])

    report["size"] = model_size(model, layers, recipe, report["layer_bits"])
    return report


def model_size(model: nn.Module, layers: dict, recipe: dict, layer_bits: dict | None = None) -> dict:
    """Storage estimate in the convention of the labs.

    Unquantized weights cost 16 bits. Quantized weights cost w + 20/g bits (an FP16
    scale and a 4-bit zero point per group, as in Lab 4). The sparse figure counts
    only nonzero weights, ignoring index overhead, as in Lab 2.
    """
    def bits_for(w):
        return w + (20 / recipe["g"] if recipe["g"] > 0 else 20 / 1536) if w < 16 else 16

    layer_bits = layer_bits or {name: recipe["w"] for name in layers}
    bits_by_param = {id(linear.weight): bits_for(layer_bits[name]) for name, (linear, _) in layers.items()}
    compressed_ids = set(bits_by_param)
    total_params = dense_bits = sparse_bits = 0
    block_params = block_nonzero = 0
    for name, param in model.named_parameters():
        numel = param.numel()
        total_params += numel
        if id(param) in compressed_ids:
            weight_bits = bits_by_param[id(param)]
            nonzero = int(torch.count_nonzero(param).item())
            dense_bits += numel * weight_bits
            sparse_bits += nonzero * weight_bits
            block_params += numel
            block_nonzero += nonzero
        else:
            dense_bits += numel * 16
            sparse_bits += numel * 16
    mib = 8 * 1024 * 1024
    return {
        "params": total_params,
        "compressed_layer_params": block_params,
        "compressed_layer_nonzero": block_nonzero,
        "bits_per_compressed_weight": sum(bits_by_param[id(l.weight)] * l.weight.numel() for l, _ in layers.values())
                                      / max(1, block_params),
        "dense_storage_mib": dense_bits / mib,
        "sparse_storage_mib": sparse_bits / mib,
    }
