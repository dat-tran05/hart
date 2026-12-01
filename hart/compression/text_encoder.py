"""Weight-only quantization of the Qwen2 text encoder (Lec 13: AWQ for vision-language models).

The text encoder (Qwen2-VL-1.5B's language model, ~1.5B parameters, ~3 GB in FP16)
is more than twice the size of HART itself, so it dominates the storage of the
whole text-to-image pipeline. This applies the same simulated W{n}A16 quantizers
as the HART recipes to every Linear in the encoder:

* ``method="rtn"``: round-to-nearest per group, no calibration;
* ``method="awq"``: AWQ scale search (+ optional clipping search) per Linear, on
  input rows recorded while encoding calibration prompts (disjoint from dev/eval).

* ``gptq=1``: GPTQ error compensation (Lec 13), applied sequentially one decoder
  layer at a time, as in the GPTQ paper: each layer's input Hessians X^T X are
  collected by re-encoding the calibration prompts through the already quantized
  earlier layers, so later layers also compensate for earlier layers' error. With
  ``awq=1`` GPTQ runs on the AWQ-scaled weights; ``clip=1`` adds its clip search.

The token embedding table (~233M parameters) is quantized with RTN only when
``embeddings=True``; an embedding lookup needs no activation statistics.

    spec = "w=4,g=128,awq=1,clip=1,emb=1"            # AWQ + clip (the reported configurations)
    spec = "w=3,g=128,awq=1,clip=1,emb=1,gptq=1"     # AWQ scaling + GPTQ
"""

from __future__ import annotations

from functools import partial

import re

import torch
from torch import nn

from .quantization import awq_quantize_, gptq_quantize_, pseudo_quantize_tensor, rtn_quantize_

DEFAULTS = {"w": 16, "g": 128, "awq": 1, "clip": 1, "emb": 0, "gptq": 0}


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


class _InputRecorder:
    """Pre-hooks accumulating X^T X, mean |x| and a random row sample for each Linear's input."""

    def __init__(self, linears: dict[str, nn.Linear], max_samples: int, generator: torch.Generator):
        self.max_samples, self.generator, self.records = max_samples, generator, {}
        self.handles = [m.register_forward_pre_hook(partial(self._hook, n)) for n, m in linears.items()]

    @torch.no_grad()
    def _hook(self, name, module, args):
        x = args[0].detach().reshape(-1, args[0].shape[-1])
        xf = x.float()
        r = self.records.get(name)
        if r is None:
            d = x.shape[-1]
            r = self.records[name] = {"h": torch.zeros(d, d, device=x.device), "sum_abs": torch.zeros(d, device=x.device),
                                      "count": 0, "samples": None, "priorities": None}
        r["h"].addmm_(xf.T, xf)
        r["sum_abs"] += xf.abs().sum(0)
        r["count"] += x.shape[0]
        priorities = torch.rand(x.shape[0], generator=self.generator)
        top = priorities.topk(min(self.max_samples, x.shape[0]))
        rows = x[top.indices.to(x.device)].to("cpu", torch.float16)
        if r["samples"] is not None:
            rows, priorities = torch.cat((r["samples"], rows)), torch.cat((r["priorities"], top.values))
            keep = priorities.topk(min(self.max_samples, rows.shape[0])).indices
            r["samples"], r["priorities"] = rows[keep], priorities[keep]
        else:
            r["samples"], r["priorities"] = rows, top.values

    def remove(self):
        for h in self.handles:
            h.remove()


def _gptq_sequential(linears, spec, encode_prompt, prompts, max_samples, seed) -> list[float]:
    """Quantize decoder layer by layer; Linears outside ``layers.N.`` are done last in one pass."""
    groups: dict[int, dict[str, nn.Linear]] = {}
    for name, linear in linears.items():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        groups.setdefault(int(match.group(1)) if match else 10**9, {})[name] = linear
    generator = torch.Generator().manual_seed(seed)
    errors = []
    for index in sorted(groups):
        recorder = _InputRecorder(groups[index], max_samples, generator)
        try:
            for prompt in prompts:
                encode_prompt(prompt)
        finally:
            recorder.remove()
        for name, linear in groups[index].items():
            r = recorder.records.get(name)
            if r is None:  # never called while encoding: plain rounding
                rtn_quantize_(linear, spec["w"], spec["g"])
                continue
            result = gptq_quantize_(linear, r["h"] / r["count"], spec["w"], spec["g"],
                                    (r["sum_abs"] / r["count"]) if spec["awq"] else None, r["samples"],
                                    clip=bool(spec["clip"]))
            errors.append(result["relative_error"])
        del recorder
    return errors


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

    errors = []
    if spec["gptq"]:
        errors = _gptq_sequential(linears, spec, encode_prompt, calibration_prompts, max_samples, seed)
    stats: dict[str, dict] = {}
    if spec["awq"] and not spec["gptq"]:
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

    for name, linear in linears.items():
        if spec["gptq"]:
            continue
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
