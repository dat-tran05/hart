"""Weight-only quantization of the Qwen2 text encoder (Lec 13: AWQ for vision-language models).

The text encoder (Qwen2-VL-1.5B's language model, ~1.5B parameters, ~3 GB in FP16)
is more than twice the size of HART itself, so it dominates the storage of the
whole text-to-image pipeline. This applies the same simulated W{n}A16 quantizers
as the HART recipes to every Linear in the encoder:

* ``method="rtn"``: round-to-nearest per group, no calibration;
* ``method="awq"``: AWQ scale search (+ optional clipping search) per Linear, on
  input rows recorded while encoding calibration prompts (disjoint from dev/eval).

The token embedding table (~233M parameters) is quantized with RTN only when
``embeddings=True``; an embedding lookup needs no activation statistics.

    spec = "w=4,g=128,awq=1,clip=1,emb=1"
"""

from __future__ import annotations

from functools import partial

import torch
from torch import nn

from .quantization import awq_quantize_, pseudo_quantize_tensor, rtn_quantize_

DEFAULTS = {"w": 16, "g": 128, "awq": 1, "clip": 1, "emb": 0}


def parse_text_spec(spec: str | None) -> dict:
    out = dict(DEFAULTS)
    if not spec or spec in {"none", "fp16"}:
        return out
    for item in spec.split(","):
        key, _, value = item.partition("=")
        if key not in DEFAULTS:
            raise ValueError(f"bad text-encoder quantization item {item!r}; keys: {', '.join(DEFAULTS)}")
        out[key] = int(value)
    return out


def _linears(text_model: nn.Module) -> dict[str, nn.Linear]:
    return {name: m for name, m in text_model.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def quantize_text_encoder_(text_model: nn.Module, spec: dict, encode_prompt, calibration_prompts: list[str],
                           max_samples: int = 512, seed: int = 0) -> dict:
    """Quantize ``text_model`` in place. ``encode_prompt(prompt)`` must run the encoder once."""
    linears = _linears(text_model)
    params_total = sum(p.numel() for p in text_model.parameters())
    report = {"spec": spec, "linears": len(linears), "params": params_total}
    if spec["w"] >= 16:
        report["storage_mib"] = params_total * 16 / 8 / 2**20
        return report

    stats: dict[str, dict] = {}
    if spec["awq"]:
        generator = torch.Generator().manual_seed(seed)

        def hook(name, module, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            record = stats.setdefault(name, {"sum_abs": torch.zeros(x.shape[-1], device=x.device), "count": 0,
                                             "samples": None, "priorities": None})
            record["sum_abs"] += x.float().abs().sum(0)
            record["count"] += x.shape[0]
            priorities = torch.rand(x.shape[0], generator=generator)
            top = priorities.topk(min(max_samples, x.shape[0]))
            rows = x[top.indices.to(x.device)].to("cpu", torch.float16)
            if record["samples"] is not None:
                rows = torch.cat((record["samples"], rows))
                priorities = torch.cat((record["priorities"], top.values))
                keep = priorities.topk(min(max_samples, rows.shape[0])).indices
                record["samples"], record["priorities"] = rows[keep], priorities[keep]
            else:
                record["samples"], record["priorities"] = rows, top.values

        handles = [m.register_forward_pre_hook(partial(hook, n)) for n, m in linears.items()]
        try:
            for prompt in calibration_prompts:
                encode_prompt(prompt)
        finally:
            for h in handles:
                h.remove()

    errors = []
    for name, linear in linears.items():
        if spec["awq"] and name in stats:
            record = stats[name]
            result = awq_quantize_(linear, spec["w"], spec["g"], record["sum_abs"] / record["count"],
                                   record["samples"], clip=bool(spec["clip"]))
            errors.append(min(result["relative_error"], result.get("clip_relative_error", float("inf"))))
        else:
            rtn_quantize_(linear, spec["w"], spec["g"])
    del stats

    linear_params = sum(m.weight.numel() for m in linears.values())
    weight_bits = spec["w"] + 20 / spec["g"]
    embedding_params = 0
    if spec["emb"]:
        for module in text_model.modules():
            if isinstance(module, nn.Embedding):
                w = module.weight
                module.weight.copy_(pseudo_quantize_tensor(w.float(), spec["w"], spec["g"]).to(w.dtype))
                embedding_params += w.numel()
    other = params_total - linear_params - embedding_params
    bits = (linear_params + embedding_params) * weight_bits + other * 16
    report.update(storage_mib=bits / 8 / 2**20, fp16_storage_mib=params_total * 2 / 2**20,
                  quantized_linear_params=linear_params, quantized_embedding_params=embedding_params,
                  mean_awq_relative_error=sum(errors) / len(errors) if errors else None)
    return report
