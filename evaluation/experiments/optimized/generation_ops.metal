#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

// Divide a normal binary32 value by a small positive integer, round to
// nearest even. A nonzero sum of FP16 inputs here stays in normal FP32 range.
inline float div_rn(float value, uint den) {
    uint bits = as_type<uint>(value);
    uint e = (bits >> 23) & 255u, sign = bits & 0x80000000u;
    if (e == 0 || e == 255) return value / float(den);
    uint mant = (bits & 0x7fffffu) | 0x800000u;
    uint shift = 31u - clz(den);
    if ((mant << shift) < (den << 23)) shift++;
    uint num = mant << shift, q = num / den, r = num - q*den;
    if (2*r > den || (2*r == den && (q & 1u))) q++;
    if (q == 0x1000000u) { q >>= 1; e++; }
    return as_type<float>(sign | ((e-shift)<<23) | (q & 0x7fffffu));
}
kernel void pool(device half* out, const device half* x, constant uint& side,
                 uint id [[thread_position_in_grid]]) {
    uint shape = side * side, channel = id / shape, pos = id % shape;
    uint y = pos / side, col = pos % side;
    uint y0 = y * 64 / side, y1 = ((y + 1) * 64 + side - 1) / side;
    uint x0 = col * 64 / side, x1 = ((col + 1) * 64 + side - 1) / side;
    float sum = 0.0f;
    for (uint h=y0; h<y1; ++h)
        for (uint w=x0; w<x1; ++w)
            sum += float(x[channel*4096+h*64+w]);
    uint height = y1 - y0, width = x1 - x0;
    float result = div_rn(div_rn(sum, height), width);
    out[id] = half(result);
}

// This maps finite floats to unsigned integers in ascending numerical order.
inline uint ordered(float x) {
    uint b = as_type<uint>(x);
    return b ^ (b & 0x80000000u ? 0xffffffffu : 0x80000000u);
}

kernel void select_mask(device float* rows, constant uint& width, constant uint& k,
                        uint lane [[thread_index_in_threadgroup]],
                        uint row [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint sub [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint freq[256], nan_seen;
    threadgroup uint totals[8], selected, rank;
    device float* scores = rows + row * width;
    if (lane == 0) {
        selected = 0;
        rank = k - 1;
        atomic_store_explicit(&nan_seen, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prevmask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        uint prefix = selected, want = rank;
        atomic_store_explicit(freq + lane, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool nan_in_lane = false;
        for (uint i = lane; i < width; i += 256) {
            float value = scores[i];
            uint bits = ordered(value);
            nan_in_lane = nan_in_lane || (shift == 24 && ((as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u));
            if ((bits & prevmask) == prefix)
                atomic_fetch_add_explicit(freq + ((bits >> shift) & 255), 1u, memory_order_relaxed);
        }
        if (shift == 24 && simd_any(nan_in_lane) && sub == 0)
            atomic_store_explicit(&nan_seen, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shift == 24 && atomic_load_explicit(&nan_seen, memory_order_relaxed)) return;
        uint n = atomic_load_explicit(freq + lane, memory_order_relaxed);
        uint within = simd_prefix_inclusive_sum(n);
        uint group_total = simd_sum(n);
        if (sub == 0) totals[simd] = group_total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint higher = group_total - within;
        for (uint g = simd+1; g < 8; ++g) higher += totals[g];
        if (higher <= want && want < higher+n) {
            selected = prefix | (lane << shift);
            rank = want - higher;
        }
        prevmask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint bits = selected;
    float cutoff = as_type<float>(bits ^ ((bits & 0x80000000u) ? 0x80000000u : 0xffffffffu));
    for (uint i = lane; i < width; i += 256) {
        if (scores[i] < cutoff) scores[i] = -INFINITY;
    }
}
