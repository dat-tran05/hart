"""FP16 rotary embedding for HART's packed QKV projection on Metal."""
from functools import cache

import torch


@cache
def _shader():
    return torch.mps.compile_shader("""
        #pragma clang fp contract(off)
        kernel void rotate_qk(device half* q, device half* k, const device half* qkv,
                              const device half* cosines, const device half* sines,
                              constant uint& heads, uint i [[thread_position_in_grid]]) {
            // One lane handles channels d and d + 32 of the same 64-wide head.
            uint row = i / 32, d = i % 32, head = row % heads, token = row / heads;
            uint src = (token * 3 * heads + head) * 64 + d;
            uint dst = row * 64 + d, pos = token * 64 + d;
            half q0 = qkv[src], q1 = qkv[src + 32];
            half k0 = qkv[src + heads * 64], k1 = qkv[src + heads * 64 + 32];
            // Eager PyTorch rounds both FP16 products before their addition.
            q[dst]      = half(q0 * cosines[pos])      + half(-q1 * sines[pos]);
            q[dst + 32] = half(q1 * cosines[pos + 32]) + half( q0 * sines[pos + 32]);
            k[dst]      = half(k0 * cosines[pos])      + half(-k1 * sines[pos]);
            k[dst + 32] = half(k1 * cosines[pos + 32]) + half( k0 * sines[pos + 32]);
        }
    """)


def apply_packed_rotary(qkv, cosines, sines):
    batch, length, _, heads, width = qkv.shape
    q = qkv.new_empty((batch, length, heads, width))
    k = torch.empty_like(q)
    _shader().rotate_qk(q, k, qkv.contiguous(), cosines.contiguous(), sines.contiguous(),
                        heads, threads=q.numel() // 2)
    return q.transpose(1, 2), k.transpose(1, 2)
