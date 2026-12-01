"""Guidance truncation: skip the unconditional CFG branch at HART's last scales.

HART runs classifier-free guidance by doubling the batch at every scale (the
second half sees an all-zero text context) and mixing the two predictions with
weight t = cfg * si / 13. The last three scales are about two thirds of the run
time (see the Dec 1 profile), so dropping the unconditional half there roughly
halves the work of those scales, at the cost of no guidance at those scales.

Implemented with module hooks so the model code is unchanged:

* the first block's pre-hook keeps only the conditional half of the input at a
  truncated scale, and every block's pre-hook slices the other per-sample
  arguments (AdaLN condition, context positions and mask, maskgit indices) and
  drops the unconditional half of its attention cache, which is no longer needed;
* the last block's hook duplicates the output back to the full batch, so the CFG
  mix ``(1 + t) * cond - t * uncond`` reduces to the conditional prediction, and
  the residual diffusion head sees identical halves (also no guidance, same RNG
  draws as before).

``install(model, last_scales=K)`` truncates the last K scales; K = 0 does nothing.

``head=True`` (requires K >= 1) also runs the residual diffusion head, which is
only used at the last scale, on the conditional half with cfg = 1. With identical
halves the guided noise prediction already equals the conditional one, so this is
the same sampler on half the batch; it draws fewer random numbers per step, so
the images differ slightly from ``head=False`` while being an equally valid sample.
"""

from __future__ import annotations

import torch
from torch import nn


def _slice(value, half: int):
    if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == 2 * half:
        return value[:half]
    if isinstance(value, tuple) and value and all(torch.is_tensor(v) for v in value):
        rows = value[0]
        if rows.dim() == 1 and rows.numel() and int(rows.max()) == 2 * half - 1:  # nonzero(as_tuple=True)
            keep = rows < half
            return tuple(v[keep] for v in value)
    return value


class GuidanceTruncation:
    def __init__(self, model: nn.Module, last_scales: int, head: bool = False):
        self.model = model
        n_scales = len(model.patch_nums)
        self.first_truncated_si = n_scales - last_scales
        self.half = None
        self.handles = []
        self.diffloss = None
        if last_scales <= 0:
            return
        blocks = list(model.blocks)
        for block in blocks:
            if getattr(block.attn, "use_static_cache", False):
                raise ValueError("guidance truncation does not support the static KV cache experiment")
        for index, block in enumerate(blocks):
            self.handles.append(block.register_forward_pre_hook(self._pre(index), with_kwargs=True))
        self.handles.append(blocks[-1].register_forward_hook(self._post))
        if head:
            self.diffloss = model.diffloss
            original = model.diffloss.sample

            def sample(z, temperature=1.0, cfg=1.5, sampler=None):
                half = z.shape[0] // 2
                out = original(z[:half], temperature=temperature, cfg=1.0, sampler=sampler)
                return torch.cat((out, out), dim=0)

            model.diffloss.sample = sample

    def active(self, kwargs) -> bool:
        return kwargs.get("si", -1) >= self.first_truncated_si

    def _pre(self, index):
        def hook(block, args, kwargs):
            if not self.active(kwargs):
                return None
            if index == 0:
                self.half = kwargs["x"].shape[0] // 2
            half = self.half
            kwargs = {k: (v if k == "scale_tables" else _slice(v, half)) for k, v in kwargs.items()}
            attn = block.attn
            if attn.cached_k is not None and attn.cached_k.shape[0] == 2 * half:
                attn.cached_k, attn.cached_v = attn.cached_k[:half], attn.cached_v[:half]
            return args, kwargs
        return hook

    def _post(self, block, args, output):
        if self.half is None or output.shape[0] != self.half:
            return None
        return torch.cat((output, output), dim=0)

    def remove(self) -> None:
        if self.diffloss is not None:
            del self.diffloss.sample  # restore the class method
            self.diffloss = None
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def install(model: nn.Module, last_scales: int, head: bool = False) -> GuidanceTruncation:
    if head and last_scales < 1:
        raise ValueError("--cfg-truncate-head needs --cfg-truncate-last >= 1")
    return GuidanceTruncation(model, last_scales, head)
