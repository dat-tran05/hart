"""Exact-zero probability tiles in the last five HART attention blocks on eligible Metal devices."""

from contextlib import ExitStack, contextmanager
from functools import cache, wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import struct
import subprocess
from unittest.mock import patch

import torch


_TORCH_REVISION = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
_HEADERS = {
    "PrefillAttention.h": "2aa9d742853715421cbbd977bc18aaa4f8a1e1995c7e919fe9c8fe7500abb637",
    "MppAttention.h": "5ec66e344bfd8d6c7fa14a144671e1e93fbbedf63664a6c7abad71d4f9d54956",
}
_KEY_LENGTHS = {2304: 5654, 4096: 9750}
_SCALE = 0.25 / 8.0  # HART's 0.25 / sqrt(64)


def _source(directory, apple10):
    # Keep the wheel's native dot products, score reductions, exp2 and output
    # rounding. Only the pinned source has been validated on real model inputs.
    headers = {}
    for name, digest in _HEADERS.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unsupported PyTorch attention header {name}")
        headers[name] = data.decode()
    prefill = headers["PrefillAttention.h"].split("#define instantiate_attn(", 1)[0] + "\n#endif\n"
    mpp = headers["MppAttention.h"].split("#define instantiate_mpp_attn_arch(", 1)[0]
    mpp = mpp.replace("#include <ATen/native/mps/kernels/PrefillAttention.h>", "")
    mpp = mpp.replace(
        "    uint simd_group_id [[simdgroup_index_in_threadgroup]],",
        "    const device uint* nonfinite [[buffer(7)]],\n"
        "    uint simd_group_id [[simdgroup_index_in_threadgroup]],",
    )
    mpp = mpp.replace(
        "  for (int kb = 0; kb < kb_lim; kb++) {",
        "  const bool dense = *nonfinite != 0u;\n" "  for (int kb = 0; kb < kb_lim; kb++) {",
    )
    begin = mpp.index("    // If new_max is -inf")
    end = mpp.index("    Stile.template row_reduce<SumOp>(sum_score);", begin)
    mpp = (
        mpp[:begin]
        + """
    const bool rescale = dense || simd_any(metal::any(new_max != max_score) || !metal::all(metal::isfinite(new_max)));
    if (rescale) {
"""
        + mpp[begin:end]
        + "    }\n"
        + mpp[end:]
    )
    mpp = mpp.replace(
        "    Otile.template row_bin_op<MulOp>(factor);",
        "    if (rescale) Otile.template row_bin_op<MulOp>(factor);",
    )
    begin = mpp.index("    // O += P @ V.")
    end = mpp.index("    K += BK * k_seq_stride;", begin)
    mpp = (
        mpp[:begin]
        + """
    static_assert(BD == 64, "PV loop contains a threadgroup rendezvous at dimension 128");
    bool nonzero = false;
    MPP_PRAGMA_UNROLL
    for (short j = 0; j < stile_t::kElemsPerTile; ++j)
      nonzero = nonzero || Stile.elems()[j] != 0.0f;
    if (dense || simd_any(nonzero)) {
"""
        + mpp[begin:end]
        + "    }\n"
        + mpp[end:]
    )
    return (
        f"#define HART_APPLE10 {str(apple10).lower()}\n"
        """#include <metal_stdlib>
#include <metal_simdgroup>
#include <c10/metal/utils.h>
using namespace metal;
"""
        + prefill
        + mpp
        + """
instantiate_kernel("hart_exact_pv", prefill_attention_mpp, half,64,32,64,4,1,false,false,HART_APPLE10,half);
#endif
#endif

// Q's supported layouts are both dense. K/V may have spare capacity between
// heads; inspect only their logical rows so unused storage cannot trigger fallback.
kernel void mark_nonfinite(const device ushort4* q, const device ushort4* k,
    const device ushort4* v, device atomic_uint* flag, constant uint& q_vectors,
    constant uint& kv_vectors, constant uint& vectors_per_head, constant uint& kv_head_stride,
    uint lane [[thread_index_in_simdgroup]], uint gid [[thread_position_in_grid]]) {
    bool bad = false;
    for (uint step = 0; step < 8; ++step) {
        uint index = (gid >> 5)*256 + step*32 + lane;
        ushort4 values(0);
        if (index < q_vectors) {
            values = q[index];
        } else if (index < q_vectors + 2 * kv_vectors) {
            uint offset = index-q_vectors;
            bool is_value = offset >= kv_vectors;
            if (is_value) offset -= kv_vectors;
            uint address = (offset/vectors_per_head)*kv_head_stride + offset%vectors_per_head;
            values = is_value ? v[address] : k[address];
        }
        bad = bad || any((values & ushort4(0x7c00)) == ushort4(0x7c00));
    }
    if (simd_any(bad) && lane == 0)
        atomic_store_explicit(flag, 1u, memory_order_relaxed);
}
"""
    )


# Match PyTorch's Metal 4 MPP dispatch and cooperative-tensor layout.
# MTLGPUFamilyApple7 and MTLGPUFamilyApple10 are Metal API enum values.
_METAL_FAMILIES = """
ObjC.import("Metal");
const device = $.MTLCreateSystemDefaultDevice();
JSON.stringify([ObjC.unwrap(device.name), device.supportsFamily(1007), device.supportsFamily(1010)]);
"""


@cache
@torch.inference_mode()
def load_kernels():
    if os.environ.get("PYTORCH_MPS_DISABLE_PREFILL_ATTENTION") not in (None, "0"):
        return None, "PyTorch prefill attention disabled"
    if torch.version.git_version != _TORCH_REVISION:
        return None, "unsupported PyTorch attention revision"
    if not torch.backends.mps.is_available() or not torch.backends.mps.is_macos_or_newer(26, 2):
        return None, "MPP attention requires MPS and macOS 26.2 or later"
    try:
        name, apple7, apple10 = json.loads(subprocess.check_output(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", _METAL_FAMILIES],
            text=True, stderr=subprocess.PIPE, timeout=5,
        ))
        if name != torch.backends.mps.get_name() or not apple7:
            return None, "could not confirm Apple GPU family 7 or later on the active MPS device"
        directory = Path(torch.__file__).parent / "include/ATen/native/mps/kernels"
        library = torch.mps.compile_shader(_source(directory, apple10))
        kernels = library.hart_exact_pv, library.mark_nonfinite
        if not _matches_native(kernels):
            return None, "Metal attention output differed from native PyTorch SDPA"
        return kernels, None
    except (OSError, ValueError, RuntimeError, AttributeError, subprocess.SubprocessError) as error:
        return None, f"Metal attention preflight failed: {error}"


def _eligible(q, k, v, options):
    if (
        set(options) - {"scale", "attn_mask", "dropout_p", "is_causal"}
        or options.get("attn_mask") is not None
        or options.get("dropout_p", 0.0)
        or options.get("is_causal")
        or options.get("scale") != _SCALE
    ):
        return False
    if (
        q.ndim != 4
        or q.shape[:2] not in ((1, 24), (2, 24))
        or q.size(-1) != 64
        or q.device.type != "mps"
        or not torch.is_inference_mode_enabled()
    ):
        return False
    b, h, length, d = q.shape
    past = _KEY_LENGTHS.get(length)
    if (
        past is None
        or k.shape != (b, h, past, d)
        or v.shape != k.shape
        or any(t.dtype != torch.float16 or t.device != q.device or t.storage_offset() for t in (q, k, v))
    ):
        return False
    if not (q.is_contiguous() or q.stride() == (length * h * d, d, h * d, 1)):
        return False
    head_stride = k.stride(1)
    return (
        k.stride() == v.stride() == (h * head_stride, head_stride, d, 1)
        and head_stride >= past * d
        and head_stride % 4 == 0
    )


@cache
def _params(batch, length, past, strides):
    # PrefillAttnParams, pinned Attention.mm: 6 int32, 2 FP32, 12 int64.
    packed = struct.pack("<6i2f12q", batch, 24, 64, length, past, 1, _SCALE, 1.0, *strides)
    return struct.unpack("<16q", packed)


def _nonfinite_flag(scan, q, k, v):
    flag = torch.zeros(1, dtype=torch.int32, device=q.device)
    nq, nk = q.numel() // 4, k.numel() // 4
    groups = (nq + 2 * nk + 255) // 256
    scan(q, k, v, flag, nq, nk, k.size(2) * 64 // 4, k.stride(1) // 4, threads=32 * groups, group_size=32)
    return flag


def _prefill(kernels, q, k, v):
    prefill, scan = kernels
    # GPU-side decision keeps the normal path asynchronous. A nonfinite input
    # enables the original dense MPP arithmetic for the entire invocation.
    flag = _nonfinite_flag(scan, q, k, v)
    b, h, length, d = q.shape
    output = q.new_empty((b, length, h, d)).transpose(1, 2)
    strides = tuple(s for t in (q, k, v, output) for s in t.stride()[:3])
    prefill(
        q,
        k,
        v,
        output,
        _params(b, length, k.size(2), strides),
        0,
        0,
        flag,
        threads=(32 * (length // 64), 4 * h, b),
        group_size=(32, 4, 1),
    )
    return output, flag


def _matches_native(kernels):
    # Keep the model's RNG untouched. Include full and partial key tiles,
    # dense probabilities, and a high-contrast row group that underflows to zero.
    generator = torch.Generator().manual_seed(719)

    def sample(length):
        return torch.randn(2, 24, length, 64, generator=generator, dtype=torch.float16).to("mps")

    q, k, v = sample(128), sample(97), sample(97)
    q[1, :, :, 0] = 64
    k[1, :, :32, 0] = 64
    k[1, :, 32:, 0] = -64
    for batch in (1, 2):
        inputs = q[:batch], k[:batch], v[:batch]
        actual, _ = _prefill(kernels, *inputs)
        expected = torch.nn.functional.scaled_dot_product_attention(*inputs, scale=_SCALE)
        if not torch.equal(actual, expected):
            return False
    return True


def _dispatch(kernels, native, block, witness, flags, q, k, v, options):
    if not _eligible(q, k, v, options):
        return native(query=q, key=k, value=v, **options)
    output, flag = _prefill(kernels, q, k, v)
    length = q.size(2)
    key = f"{block}/{48 if length==2304 else 64}"
    witness["calls"][key] = witness["calls"].get(key, 0) + 1
    flags.append(flag)
    return output


@contextmanager
def install(model):
    """Enable the experimental SDPA on blocks 19–23 for eligible single-step images."""
    from hart.modules.networks import basic_hart

    witness = {
        "calls": {},
        "eligible_images": 0,
        "complete_images": 0,
        "nonfinite_fallbacks": 0,
        "unavailable": None,
    }
    if len(model.blocks) != 24:
        witness["unavailable"] = "different model depth"
        yield witness
        return
    kernels, reason = load_kernels()
    if kernels is None:
        witness["unavailable"] = reason
        yield witness
        return
    original = model.autoregressive_infer_cfg
    signature = inspect.signature(original)
    if not {"B", "num_maskgit_iters", "final_stage"}.issubset(signature.parameters):
        witness["unavailable"] = "unsupported inference call signature"
        yield witness
        return
    flags = []

    def layer_dispatch(index, native):
        def selected(query, key, value, **options):
            return _dispatch(kernels, native, index, witness, flags, query, key, value, options)

        return selected

    @wraps(original)
    def inference(*args, **kwargs):
        params = signature.bind(*args, **kwargs)
        params.apply_defaults()
        values = params.arguments
        if (
            values["B"] != 1
            or values["num_maskgit_iters"] != 1
            or values["final_stage"] != 0
            or model.training
            or not torch.is_inference_mode_enabled()
        ):
            return original(*args, **kwargs)
        previous = witness["calls"].copy()
        with ExitStack() as stack:
            for index in range(19, 24):
                layer = model.blocks[index].attn
                native = getattr(layer, "mps_sdpa", basic_hart.slow_attn)
                stack.enter_context(
                    patch.object(layer, "mps_sdpa", layer_dispatch(index, native), create=True)
                )
            result = original(*args, **kwargs)
        witness["eligible_images"] += 1
        sites = (f"{block}/{grid}" for block in range(19, 24) for grid in (48, 64))
        if all(witness["calls"].get(site, 0) == previous.get(site, 0) + 1 for site in sites):
            witness["complete_images"] += 1
        return result

    with patch.object(model, "autoregressive_infer_cfg", inference):
        try:
            yield witness
        finally:
            if flags:
                # Read back the numerical fallback witness once, after generation.
                witness["nonfinite_fallbacks"] = int(torch.cat(flags).sum().item())
