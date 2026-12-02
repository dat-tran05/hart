"""Collect per-layer input activation statistics while HART generates images.

The statistics feed both compression methods from the course labs:

* Wanda pruning (Lab 2) scores weight W[i, j] by |W[i, j]| * ||X[:, j]||_2, so it
  needs the per-input-channel L2 norm of every pruned layer's input.
* AWQ (Lab 4) scales salient input channels before quantization. It needs the
  per-channel mean |x| and a small sample of real input rows on which to search
  the scaling exponent.
* GPTQ (Lec 13) spreads rounding error using the input Hessian H = X^T X, which
  ``hessian=True`` accumulates per input (FP32, ~2.3 GB for the 24 blocks).

HART calls ``qkv_proj`` through ``F.linear(weight=...)`` instead of the module,
so its input is captured with a pre-hook on the attention module. ``gate_proj``
and ``up_proj`` see the same tensor, so they share one statistics record.
"""

from __future__ import annotations

from functools import partial

import torch
from torch import nn


def target_layers(model: nn.Module, scope: str = "blocks") -> dict[str, tuple[nn.Linear, nn.Module]]:
    """Map each compressible Linear's name to (linear, module whose input it receives).

    ``scope='blocks'`` covers the 24 transformer blocks (680M of 732M parameters).
    ``scope='all'`` also covers the MLPs of the residual diffusion head.
    """
    layers: dict[str, tuple[nn.Linear, nn.Module]] = {}
    for i, block in enumerate(model.blocks):
        attn, ffn = block.attn, block.ffn
        layers[f"blocks.{i}.attn.qkv_proj"] = (attn.qkv_proj, attn)
        layers[f"blocks.{i}.attn.proj"] = (attn.proj, attn.proj)
        layers[f"blocks.{i}.ffn.gate_proj"] = (ffn.gate_proj, ffn.gate_proj)
        layers[f"blocks.{i}.ffn.up_proj"] = (ffn.up_proj, ffn.gate_proj)
        layers[f"blocks.{i}.ffn.down_proj"] = (ffn.down_proj, ffn.down_proj)
    if scope == "all":
        for j, res_block in enumerate(model.diffloss.net.res_blocks):
            for k in (0, 2):
                linear = res_block.mlp[k]
                layers[f"diffloss.net.res_blocks.{j}.mlp.{k}"] = (linear, linear)
    elif scope != "blocks":
        raise ValueError(f"unknown scope {scope!r}; use 'blocks' or 'all'")
    return layers


def input_keys(layers: dict[str, tuple[nn.Linear, nn.Module]]) -> dict[str, str]:
    """Name of the statistics record each layer reads (shared inputs share a record)."""
    owner: dict[int, str] = {}
    return {name: owner.setdefault(id(hook_module), name) for name, (_, hook_module) in layers.items()}


class ActivationCollector:
    """Forward pre-hooks that accumulate input statistics during generation.

    For each input record: token count, per-channel sum, sum |x| and sum x^2 (FP32),
    plus a uniform reservoir sample of ``max_samples`` input rows kept on the CPU.
    Every token of every scale (and both CFG branches) is equally likely to be
    sampled, so the large late grids that dominate compute also dominate the sample.
    """

    def __init__(self, model: nn.Module, scope: str = "blocks", max_samples: int = 512, seed: int = 0,
                 hessian: bool = False):
        self.hessian = hessian
        self.layers = target_layers(model, scope)
        self.keys = input_keys(self.layers)
        self.max_samples = max_samples
        self.generator = torch.Generator().manual_seed(seed)
        self.stats: dict[str, dict] = {}
        self.handles = []
        for name, (_, hook_module) in self.layers.items():
            if self.keys[name] == name:
                self.handles.append(hook_module.register_forward_pre_hook(partial(self._hook, name)))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.no_grad()
    def _hook(self, key: str, module: nn.Module, args: tuple) -> None:
        x = args[0].detach()
        x = x.reshape(-1, x.shape[-1])
        xf = x.float()
        record = self.stats.get(key)
        if record is None:
            zeros = torch.zeros(x.shape[-1], device=x.device, dtype=torch.float32)
            record = self.stats[key] = {
                "count": 0, "sum": zeros.clone(), "sum_abs": zeros.clone(), "sum_sq": zeros.clone(),
                "samples": None, "priorities": None,
            }
        if self.hessian:
            if "hessian" not in record:
                record["hessian"] = torch.zeros(x.shape[-1], x.shape[-1], device=x.device, dtype=torch.float32)
            record["hessian"].addmm_(xf.T, xf)
        # One FP32 copy, updated in place, keeps peak memory low on 16 GB Macs.
        record["count"] += x.shape[0]
        record["sum"] += xf.sum(0)
        xf.abs_()
        record["sum_abs"] += xf.sum(0)
        record["sum_sq"] += xf.square_().sum(0)
        del xf

        # Reservoir sampling by random priority: keep the rows with the largest keys.
        priorities = torch.rand(x.shape[0], generator=self.generator)
        top = priorities.topk(min(self.max_samples, x.shape[0]))
        rows = x[top.indices.to(x.device)].to("cpu", torch.float16)
        if record["samples"] is not None:
            rows = torch.cat((record["samples"], rows))
            priorities = torch.cat((record["priorities"], top.values))
            keep = priorities.topk(min(self.max_samples, rows.shape[0])).indices
            record["samples"], record["priorities"] = rows[keep], priorities[keep]
        else:
            record["samples"], record["priorities"] = rows, top.values

    def export(self) -> dict:
        """Plain CPU tensors, ready for ``torch.save``."""
        stats = {}
        for key, record in self.stats.items():
            count = record["count"]
            stats[key] = {
                "count": count,
                "mean": (record["sum"] / count).cpu(),
                "mean_abs": (record["sum_abs"] / count).cpu(),
                "l2_norm": record["sum_sq"].sqrt().cpu(),
                "samples": record["samples"],
            }
            if "hessian" in record:
                stats[key]["hessian"] = (record["hessian"] / count).cpu()
        return {"input_keys": self.keys, "stats": stats}
