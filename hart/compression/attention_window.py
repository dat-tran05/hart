"""Scale-window attention: at HART's last scales, attend only to recent scales.

At the 64x64 scale each of the 2 x 4,096 queries attends to every earlier token
(~9,800 keys), and attention is 61% of transformer time (Dec 1 profile). Following
StreamingLLM (Lec 15: keep the initial "attention sink" tokens plus a recent
window) and Radial Attention (Lec 18: attention density decays with distance),
from a chosen scale on the KV cache keeps only

* the text context entry (the 300 context tokens, which act as sinks),
* the first ``sink_scales`` image scales (tiny, coarse layout), and
* the previous ``window`` scales,

and evicts everything else. Eviction is permanent, as in StreamingLLM: once a
scale leaves the window it is never attended again, which also frees its cache.
Keys are cached after rotary embedding, so evicting entries leaves the positions
of the remaining keys correct.

Hooks only; the model code is unchanged. ``window=0`` disables it.
"""

from __future__ import annotations

import torch
from torch import nn


class ScaleWindowAttention:
    def __init__(self, model: nn.Module, window: int, min_patch_num: int = 36, sink_scales: int = 0):
        self.window, self.sink_scales = window, sink_scales
        self.patch_nums = list(model.patch_nums)
        self.context_token = model.context_token
        self.first_si = next((i for i, pn in enumerate(self.patch_nums) if pn >= min_patch_num), len(self.patch_nums))
        self.present: dict[int, list[int]] = {}
        self.handles = []
        if window <= 0:
            return
        for block in model.blocks:
            if getattr(block.attn, "use_static_cache", False):
                raise ValueError("scale-window attention does not support the static KV cache experiment")
            self.handles.append(block.attn.register_forward_pre_hook(self._pre, with_kwargs=True))
            self.handles.append(block.attn.register_forward_hook(self._post, with_kwargs=True))

    def entry_length(self, si: int) -> int:
        return self.context_token if si == 0 else self.patch_nums[si] ** 2

    def _pre(self, attn, args, kwargs):
        si = kwargs.get("si", -1)
        if attn.cached_k is None:
            self.present[id(attn)] = []
            return None
        if si < self.first_si:
            return None
        present = self.present[id(attn)]
        keep_entries = {0, *range(1, 1 + self.sink_scales), *range(max(1, si - self.window), si)}
        lengths = [self.entry_length(e) for e in present]
        total = sum(lengths)
        dim = 2 if attn.cached_k.shape[2] == total else 1
        assert attn.cached_k.shape[dim] == total, (attn.cached_k.shape, total)
        pieces, kept, offset = [], [], 0
        for entry, length in zip(present, lengths):
            if entry in keep_entries:
                pieces.append((offset, length))
                kept.append(entry)
            offset += length
        if kept != present:
            index = torch.cat([torch.arange(o, o + n, device=attn.cached_k.device) for o, n in pieces])
            attn.cached_k = attn.cached_k.index_select(dim, index)
            attn.cached_v = attn.cached_v.index_select(dim, index)
            self.present[id(attn)] = kept
        return None

    def _post(self, attn, args, kwargs, output):
        if attn.caching:
            self.present.setdefault(id(attn), []).append(kwargs.get("si", -1))
        return None

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def install(model: nn.Module, window: int, min_patch_num: int = 36, sink_scales: int = 0) -> ScaleWindowAttention:
    return ScaleWindowAttention(model, window, min_patch_num, sink_scales)
