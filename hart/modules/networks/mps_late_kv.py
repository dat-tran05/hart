"""Fused rotary and KV append for HART's last two FP16 image scales."""

from functools import cache

import torch


_PAST_LENGTH = {2304: 3350, 4096: 5654}
_FINAL_CAPACITY = 9750


def _shader():
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;
        #pragma clang fp contract(off)

        inline void write_rotary_tail(
            device half* q, device half* k, device half* v,
            const device half* packed, const device half* cosines, const device half* sines,
            uint heads, uint length, uint past, uint capacity, uint lane) {
            uint row = lane / 32, channel = lane % 32;
            uint head = row % heads, token = row / heads;
            uint src = (token * 3 * heads + head) * 64 + channel;
            uint pos = token * 64 + channel, qdst = row * 64 + channel;
            uint head_batch = (token / length) * heads + head;
            uint dst = (head_batch * capacity + past + token % length) * 64 + channel;
            half q0 = packed[src], q1 = packed[src + 32];
            half k0 = packed[src + heads * 64], k1 = packed[src + heads * 64 + 32];
            q[qdst]      = half(q0 * cosines[pos])      + half(-q1 * sines[pos]);
            q[qdst + 32] = half(q1 * cosines[pos + 32]) + half( q0 * sines[pos + 32]);
            k[dst]       = half(k0 * cosines[pos])      + half(-k1 * sines[pos]);
            k[dst + 32]  = half(k1 * cosines[pos + 32]) + half( k0 * sines[pos + 32]);
            v[dst]      = packed[src + 2 * heads * 64];
            v[dst + 32] = packed[src + 2 * heads * 64 + 32];
        }

        kernel void copy_and_append(
            device half* q, device half* k, device half* v,
            const device uint4* old_k, const device uint4* old_v,
            const device half* packed, const device half* cosines, const device half* sines,
            constant uint& heads, constant uint& length, constant uint& past,
            constant uint& capacity, constant uint& prefix_lanes, uint lane [[thread_position_in_grid]]) {
            if (lane < prefix_lanes) {
                // Eight FP16 values per aligned lane, in [batch, head, token, channel] order.
                uint head_batch = lane / (past * 8);
                uint dst = head_batch * capacity * 8 + lane % (past * 8);
                reinterpret_cast<device uint4*>(k)[dst] = old_k[lane];
                reinterpret_cast<device uint4*>(v)[dst] = old_v[lane];
            } else {
                write_rotary_tail(q, k, v, packed, cosines, sines, heads, length,
                                  past, capacity, lane - prefix_lanes);
            }
        }

        kernel void append_in_place(
            device half* q, device half* k, device half* v,
            const device half* packed, const device half* cosines, const device half* sines,
            constant uint& heads, constant uint& length, constant uint& past,
            constant uint& capacity, uint lane [[thread_position_in_grid]]) {
            write_rotary_tail(q, k, v, packed, cosines, sines, heads, length, past, capacity, lane);
        }
    """)


def _can_expand(prefix, capacity):
    b, h, _, d = prefix.shape
    return (prefix.storage_offset() == 0
            and prefix.stride() == (h * capacity * d, capacity * d, d, 1)
            and prefix.untyped_storage().nbytes() >= b * h * capacity * d * prefix.element_size())


def try_append(mode, packed, cosines, sines, old_k, old_v):
    """Return Q and the logical K/V views, or None to use ordinary rotary/append."""
    if mode not in ("compact", "delayed") or packed.ndim != 5 or old_k is None or old_v is None:
        return None
    batch, length, projections, heads, width = packed.shape
    past = _PAST_LENGTH.get(length)
    if (past is None or batch not in (1, 2) or (projections, heads, width) != (3, 24, 64)
            or old_k.shape != (batch, heads, past, width) or old_v.shape != old_k.shape):
        return None
    if (packed.device.type != "mps" or not torch.is_inference_mode_enabled()
            or any(t.dtype != torch.float16 or t.device != packed.device
                   for t in (packed, cosines, sines, old_k, old_v))):
        return None
    if cosines.shape != sines.shape or cosines.numel() != batch * length * width:
        return None
    library, _ = load_kernels()
    if library is None:
        return None
    logical = past + length
    capacity = _FINAL_CAPACITY if mode == "delayed" else logical
    return _append(library, packed, cosines, sines, old_k, old_v, capacity,
                   in_place=mode == "delayed" and logical == capacity)


def _append(library, packed, cosines, sines, old_k, old_v, capacity, in_place):
    batch, length, _, heads, width = packed.shape
    past = old_k.size(2)
    logical = past + length
    if in_place:
        if not all(_can_expand(t, capacity) for t in (old_k, old_v)):
            return None
        shape = (batch, heads, capacity, width)
        k = old_k.as_strided(shape, old_k.stride())
        v = old_v.as_strided(shape, old_v.stride())
    else:
        if any(t.storage_offset() or not t.is_contiguous() for t in (old_k, old_v)):
            return None
        k = packed.new_empty((batch, heads, capacity, width))
        v = torch.empty_like(k)
    q = packed.new_empty((batch, length, heads, width))
    inputs = (packed.contiguous(), cosines.contiguous(), sines.contiguous(), heads, length, past, capacity)
    pairs = q.numel() // 2
    if in_place:
        library.append_in_place(q, k, v, *inputs, threads=pairs)
    else:
        prefix_lanes = old_k.numel() // 8
        library.copy_and_append(q, k, v, old_k, old_v, *inputs, prefix_lanes,
                                threads=prefix_lanes + pairs)
    return q.transpose(1, 2), k[:, :, :logical], v[:, :, :logical]


@cache
@torch.inference_mode()
def load_kernels():
    """Check both entry points on the active MPS device once per process."""
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return None, "MPS shader compilation unavailable"
    try:
        library = _shader()
        # Two appends exercise copying a prefix and then extending that same storage.
        generator = torch.Generator().manual_seed(719)

        def sample(*shape):
            return torch.randn(shape, generator=generator, dtype=torch.float16).to("mps")

        packed = sample(2, 3, 3, 2, 64)
        cos, sin = sample(2, 3, 1, 64), sample(2, 3, 1, 64)

        def rotate(x):
            lo, hi = x.chunk(2, dim=-1)
            return (x * cos + torch.cat((-hi, lo), dim=-1) * sin).transpose(1, 2)

        query, key = rotate(packed[:, :, 0]), rotate(packed[:, :, 1])
        value = packed[:, :, 2].transpose(1, 2)
        k, v = sample(2, 2, 5, 64), sample(2, 2, 5, 64)
        for in_place in (False, True):
            expected_k, expected_v = torch.cat((k, key), dim=2), torch.cat((v, value), dim=2)
            appended = _append(library, packed, cos, sin, k, v, 11, in_place)
            if appended is None:
                return None, "rotary/KV cache layout unsupported"
            q, k, v = appended
            if not (torch.equal(q, query) and torch.equal(k, expected_k) and torch.equal(v, expected_v)):
                return None, "rotary/KV output differed from eager FP16"
        return library, None
    except (AttributeError, OSError, RuntimeError) as error:
        return None, f"Metal rotary/KV preflight failed: {error}"
