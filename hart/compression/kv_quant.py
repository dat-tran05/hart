"""Simulated KV-cache quantization for HART (Lec 13 QServe KV4; Lec 15 DuoAttention + KV quantization).

HART's attention cache grows to ~9,800 tokens x 24 blocks x 2 (K and V) x 1,536
channels by the last scale. With CFG doubling the batch this is ~1.4 GiB in FP16,
a large share of peak memory on a 16 GiB Mac. This hook quantizes and
dequantizes the cache after every attention call, asymmetric per (token, head)
with group = head_dim (64), the granularity QServe uses for KV4. It measures the
quality cost; a real kernel would store the integers and scales instead.

Re-quantizing already quantized entries with the same per-token groups returns
them unchanged, so quantizing the whole cache after each append only affects the
newly added tokens.

    install(model, bits=4)   # 0 or 16 = off
"""

from __future__ import annotations

import torch
from torch import nn

from .quantization import pseudo_quantize_tensor


def _fake_quant(cache: torch.Tensor, bits: int, head_dim: int) -> torch.Tensor:
    return pseudo_quantize_tensor(cache.float(), bits, head_dim if cache.shape[-1] % head_dim == 0 else -1
                                  ).to(cache.dtype)


class KVQuant:
    def __init__(self, model: nn.Module, bits: int):
        self.bits = bits
        self.handles = []
        if not bits or bits >= 16:
            return
        for block in model.blocks:
            if getattr(block.attn, "use_static_cache", False):
                raise ValueError("KV quantization does not support the static KV cache experiment")
            self.handles.append(block.attn.register_forward_hook(self._post))

    def _post(self, attn, args, output):
        if attn.caching and attn.cached_k is not None:
            head_dim = attn.head_dim
            # Cache layout is B,H,L,c (SDPA path) or B,L,H,c; the last dim is head_dim in both.
            attn.cached_k = _fake_quant(attn.cached_k, self.bits, head_dim)
            attn.cached_v = _fake_quant(attn.cached_v, self.bits, head_dim)
        return None

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def install(model: nn.Module, bits: int) -> KVQuant:
    return KVQuant(model, bits)
