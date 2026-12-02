"""Opt-in exact reuse in HART's fixed IDDPM residual sampler on Apple Silicon."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import cache
import os
from weakref import ref

import torch

from hart.modules.diffusion.diffloss import DiffLoss, FinalLayer, ResBlock, SimpleMLPAdaLN
from hart.modules.diffusion.respace import SpacedDiffusion


class TimestepCache:
    """Bounded model-local storage. Pass the same instance across paired runs."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._owner = None
        self._signature = None
        self._rows = {}

    @property
    def resident_bytes(self):
        return sum(row.numel() * row.element_size() for row in self._rows.values() if row is not None)

    def bind(self, loss, z):
        embed = loss.net.time_embed
        # Normal parameters carry mutation counters. Inference tensors constructed
        # inside inference_mode require the caller to clear() after weight changes.
        weights = tuple(
            (p.data_ptr(), None if p.is_inference() else p._version, p.dtype, p.device)
            for p in embed.parameters()
        )
        signature = (tuple(loss.gen_diffusion.timestep_map), z.shape[0], z.device, z.dtype,
                     torch.get_autocast_dtype(z.device.type), weights)
        if self._owner is None or self._owner() is not embed or signature != self._signature:
            self._owner = ref(embed)
            self._signature = signature
            self._rows = {}
        return self._rows


class _Sample:
    """Projected conditioning belongs to one image, the SiLU result to one step."""

    def __init__(self, loss, z, cache, mode):
        self.z = z
        self.projected = loss.net.cond_embed(z)
        self.schedule = iter(reversed(loss.gen_diffusion.timestep_map))
        self.rows = cache.bind(loss, z)
        self.mode = mode

    def time_embedding(self, module, t):
        # DiffLoss.sample uses SpacedDiffusion.p_sample_loop, which always visits
        # every respaced index once in reverse. A fresh cursor belongs to each call.
        timestep = next(self.schedule)
        if timestep in self.rows:
            row = self.rows[timestep]
            if row is not None:
                return row.expand(t.shape[0], -1)
            return module(t)

        output = module(t)
        if t.shape != (self.z.shape[0],) or not torch.equal(t, torch.full_like(t, timestep)):
            raise RuntimeError("Unexpected timestep sequence for fixed IDDPM inference")
        row = output[:1].clone()
        # A one-row input GEMM can round differently. Only compress the output
        # after observing byte equality across all rows of the original GEMM.
        bits = {torch.float16: torch.int16, torch.float32: torch.int32}[output.dtype]
        identical = torch.equal(output.view(bits), row.view(bits).expand_as(output))
        self.rows[timestep] = row if identical else None
        return output

    def denoise(self, net, x, t):
        x = net.input_proj(x)
        y = net.final_layer.adaLN_modulation[0](self.time_embedding(net.time_embed, t) + self.projected)
        for block in net.res_blocks:
            shift, scale, gate = block.adaLN_modulation[1](y).chunk(3, dim=-1)
            h = _norm_and_modulate(x, block.in_ln, shift, scale, block.mlp[0], self.mode)
            x = x + gate * block.mlp(h)
        final = net.final_layer
        shift, scale = final.adaLN_modulation[1](y).chunk(2, dim=-1)
        return final.linear(_norm_and_modulate(x, final.norm_final, shift, scale, final.linear, self.mode))


def _supported(loss, z, sampler):
    return (
        type(loss) is DiffLoss and type(loss.net) is SimpleMLPAdaLN and not loss.training
        and type(loss.gen_diffusion) is SpacedDiffusion and (sampler or loss.sampler) == "iddpm"
        and torch.is_inference_mode_enabled() and z.device.type == "mps" and z.dtype == torch.float16
        and torch.is_autocast_enabled("mps") and torch.get_autocast_dtype("mps") == torch.float16
        and loss.net.cond_embed.weight.dtype == torch.float16
    )


@contextmanager
def _override(instance, name, value):
    previous = vars(instance).get(name)
    setattr(instance, name, value)
    try:
        yield
    finally:
        if previous is None:
            delattr(instance, name)
        else:
            setattr(instance, name, previous)


@contextmanager
def install(model, variant="condition+shared_silu+timestep+ada_mod_half", *, time_cache=None):
    """Select accelerated inference on one resident checkpoint; restore on exit.

    Pass TimestepCache() across context entries to reuse its verified rows.
    Call clear() when explicitly changing weights on an immutable inference model.
    Configure contexts serially around the worker that owns the model.
    """
    modes = {
        "condition+shared_silu+timestep": "reuse",
        "condition+shared_silu+timestep+ada_mod": "modulate",
        "condition+shared_silu+timestep+ada_mod_half": "modulate_fp16",
        "condition+shared_silu+timestep+norm_mod_half": "norm_modulate_fp16",
    }
    if variant not in modes:
        raise ValueError(f"Unknown residual inference variant {variant!r}")
    if time_cache is None:
        time_cache = TimestepCache()
    if not isinstance(time_cache, TimestepCache):
        raise TypeError("Expected a TimestepCache")
    loss = model.diffloss
    net = loss.net
    layers = [*net.res_blocks, net.final_layer]
    if (not all(type(b) is ResBlock for b in net.res_blocks) or type(net.final_layer) is not FinalLayer
            or not all(type(b.adaLN_modulation[0]) is torch.nn.SiLU and not b.adaLN_modulation[0].inplace
                       for b in layers)):
        yield
        return
    # Install only at configuration boundaries. The original sampler still owns
    # the noise, guidance, schedule, temperature and full RNG sequence.
    current = ContextVar("hart_diffusion_sample", default=None)
    original_sample = loss.sample
    original_forward = net.forward

    def sample(z, temperature=1.0, cfg=1.5, sampler=None):
        if not _supported(loss, z, sampler):
            return original_sample(z, temperature=temperature, cfg=cfg, sampler=sampler)
        # Guidance truncation can slice z before the denoiser sees it.
        token = current.set([])
        try:
            return original_sample(z, temperature=temperature, cfg=cfg, sampler=sampler)
        finally:
            current.reset(token)

    def forward(x, t, c):
        state = current.get()
        if state is None:
            return original_forward(x, t, c)
        if not state:
            state.append(_Sample(loss, c, time_cache, modes[variant]))
        if c is not state[0].z:
            return original_forward(x, t, c)
        return state[0].denoise(net, x, t)

    with ExitStack() as stack:
        stack.enter_context(_override(loss, "sample", sample))
        stack.enter_context(_override(net, "forward", forward))
        yield


@cache
def _shader(output_half):
    out_type = "half" if output_half else "float"
    return torch.mps.compile_shader(f"""
        #pragma clang fp contract(off)
        kernel void modulate(device {out_type} *out, const device float *x,
                             const device half *packed, constant uint &width,
                             constant uint &stride, constant uint &shift0,
                             constant uint &scale0, uint i [[thread_position_in_grid]]) {{
            uint j = i / width * stride + i % width;
            half factor = half(1.0f + float(packed[scale0 + j]));
            float product = x[i] * float(factor);
            out[i] = {out_type}(product + float(packed[shift0 + j]));
        }}
    """)


def modulate_linear_input(x, shift, scale, consumer, mode):
    """Fuse the observed FP32 norm and FP16 packed projection on its way to Linear."""
    if (mode == "reuse" or x.device.type != "mps" or x.dtype != torch.float32
            or shift.dtype != torch.float16 or scale.dtype != shift.dtype
            or shift.device != x.device or scale.device != x.device
            or x.ndim != 2 or x.shape != shift.shape or x.shape != scale.shape
            or not x.is_contiguous() or x.storage_offset() != 0 or x.numel() == 0
            or shift.stride(1) != 1 or shift.stride() != scale.stride()
            or shift.untyped_storage().data_ptr() != scale.untyped_storage().data_ptr()):
        return x * (1 + scale) + shift

    half = (mode == "modulate_fp16" and type(consumer) is torch.nn.Linear
            and consumer.weight.dtype == torch.float16 and consumer.weight.device == x.device
            and torch.is_autocast_enabled("mps") and torch.get_autocast_dtype("mps") == torch.float16)
    # Binding a zero-offset storage view lets Metal index both strided siblings.
    base = shift.as_strided((shift.untyped_storage().nbytes() // shift.element_size(),), (1,), 0)
    output = torch.empty_like(x, dtype=torch.float16 if half else x.dtype)
    _shader(half).modulate(output, x, base, x.shape[1], shift.stride(0),
                           shift.storage_offset(), scale.storage_offset(), threads=x.numel())
    return output

# PyTorch's native 1024-wide LayerNorm reduction and contraction policy at this
# revision were audited against the seven real MPS Linear inputs in one step.
_LAYER_NORM_TORCH_REVISION = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"


@cache
def _norm_shader(affine):
    affine_ops = "u *= float(gamma[col]); u += float(beta[col]);" if affine else ""
    return torch.mps.compile_shader(f"""
#include <c10/metal/reduction_utils.h>
        using namespace metal;
        inline half modulation(float u, half shift, half scale) {{
            #pragma clang fp contract(off)
            half factor = half(1.0f + float(scale));
            float product = u * float(factor);
            return half(product + float(shift));
        }}
        kernel void norm_mod(device half *out, const device half *x, const device half *packed,
                             const device half *gamma, const device half *beta, constant float &eps,
                             constant uint &stride, constant uint &shift0, constant uint &scale0,
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {{

            threadgroup float sums[32], squares[32];
            float v[4], delta[4];
            uint first = tid * 4;
            float sum = 0.0f;
            #pragma unroll
            for (uint k=0; k<4; ++k) {{
                v[k] = float(x[row*1024+first+k]);
                sum += v[k];
            }}
            float mean = c10::metal::threadgroup_sum(sums, sum, tid, 256u) / 1024.0f;
            float ss = 0.0f;
            #pragma unroll
            for (uint k=0; k<4; ++k) {{
                delta[k] = v[k] - mean;
                ss += delta[k] * delta[k];
            }}
            float variance = c10::metal::threadgroup_sum(squares, ss, tid, 256u) / 1024.0f;
            float invstd = metal::precise::rsqrt(variance + eps);
            #pragma unroll
            for (uint k=0; k<4; ++k) {{
                uint col = first+k;
                float u = delta[k] * invstd;
                {affine_ops}
                uint j = row*stride+col;
                out[row*1024+col] = modulation(u, packed[j+shift0], packed[j+scale0]);
            }}
        }}
    """)


def _norm_and_modulate(x, norm, shift, scale, linear, mode):
    if mode != "norm_modulate_fp16":
        return modulate_linear_input(norm(x), shift, scale, linear, mode)
    if not _supports_norm_fusion(x, norm, shift, scale, linear):
        return modulate_linear_input(norm(x), shift, scale, linear, "modulate_fp16")

    base = shift.as_strided((shift.untyped_storage().nbytes() // shift.element_size(),), (1,), 0)
    out = torch.empty_like(x)
    # The compiled non-affine specialization never reads the last two tensors.
    gamma = norm.weight if norm.elementwise_affine else x
    beta = norm.bias if norm.elementwise_affine else x
    _norm_shader(norm.elementwise_affine).norm_mod(
        out, x, base, gamma, beta, norm.eps, shift.stride(0), shift.storage_offset(),
        scale.storage_offset(), threads=x.shape[0] * 256, group_size=256,
    )
    return out


def _supports_norm_fusion(x, norm, shift, scale, linear):
    if (torch.version.git_version != _LAYER_NORM_TORCH_REVISION
            or os.environ.get("PYTORCH_MPS_FAST_MATH", "0") != "0"
            or type(norm) is not torch.nn.LayerNorm or norm.normalized_shape != (1024,)
            or norm.eps != 1e-6 or norm.training or type(linear) is not torch.nn.Linear
            or not torch.is_inference_mode_enabled() or x.device.type != "mps"
            or not torch.is_autocast_enabled("mps") or torch.get_autocast_dtype("mps") != torch.float16
            or x.dtype != torch.float16 or x.shape not in ((4096, 1024), (8192, 1024))
            or not x.is_contiguous() or x.storage_offset() != 0
            or linear.weight.dtype != torch.float16 or linear.weight.device != x.device
            or shift.shape != x.shape or scale.shape != x.shape
            or shift.device != x.device or scale.device != x.device
            or shift.dtype != torch.float16 or scale.dtype != torch.float16
            or shift.stride() != scale.stride() or shift.stride(1) != 1
            or shift.untyped_storage().data_ptr() != scale.untyped_storage().data_ptr()):
        return False
    if norm.elementwise_affine:
        return all(p is not None and p.dtype == torch.float16 and p.device == x.device
                   and p.shape == (1024,) and p.is_contiguous() and p.storage_offset() == 0
                   for p in (norm.weight, norm.bias))
    return True
