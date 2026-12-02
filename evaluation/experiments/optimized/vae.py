"""Optional high-resolution VAE fusions for HART's batch-one MPS evaluator.

The arithmetic follows the installed PyTorch MPS sources at revision d0f2af8.
https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/aten/src/ATen/native/mps/kernels/GroupNorm.metal
https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/aten/src/ATen/native/mps/kernels/ActivationKernel.metal
"""
from contextlib import ExitStack, contextmanager
from functools import cache, partial
from types import MethodType

import torch
import torch.nn.functional as F

from hart.modules.networks.basic_vae import Decoder, ResnetBlock


_AUDITED_TORCH_REVISION = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"


@cache
def _shader():
    return torch.mps.compile_shader("""
        #pragma clang fp contract(off)
        inline half silu_half(float value) {
            return half(value / (1.0f + metal::precise::exp(-value)));
        }
        kernel void silu_to_half(device half* out, const device float* x,
                                 uint i [[thread_position_in_grid]]) {
            out[i] = silu_half(x[i]);
        }
        kernel void norm_silu(device half* out, const device half* x,
                              const device float* mean, const device float* rstd,
                              const device half* weight, const device half* bias,
                              constant uint& spatial, constant uint& channels,
                              constant uint& group_size, uint i [[thread_position_in_grid]]) {
            uint c = (i / spatial) % channels, g = i / group_size;
            float normalized = (float(x[i]) - mean[g]) * rstd[g];
            out[i] = silu_half(metal::fma(normalized, float(weight[c]), float(bias[c])));
        }
    """)


@cache
def _stats_shader():
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;
        #pragma clang fp contract(off)

        // Retain ATen's 1024 logical lanes per group and four adjacent values
        // per lane. The first dispatch runs the simdgroups independently.
        kernel void partials(const device half* x, device float2* partial,
                             constant uint& size, uint tid [[thread_position_in_grid]]) {
            uint group = tid / 1024, lane = tid % 1024;
            float sum = 0.f, squares = 0.f;
            for (uint i = lane * 4; i < size; i += 4096) {
                #pragma unroll
                for (uint j = 0; j != 4; ++j) {
                    float v = float(x[group * size + i + j]);
                    sum += v;
                    squares = metal::fma(v, v, squares);
                }
            }
            float2 pair = float2(simd_sum(sum), simd_sum(squares));
            if (tid % 32 == 0) partial[tid / 32] = pair;
        }

        kernel void finish(const device float2* partial, device float* means, device float* invs,
                           constant uint& size, constant float& eps, uint tid [[thread_position_in_grid]]) {
            float2 pair = partial[tid];
            float sum = simd_sum(pair.x), sq = simd_sum(pair.y);
            if (tid % 32 == 0) {
                float n = float(size), mean = sum / n;
                float residual = metal::fma(-(2.f * mean), sum, sq);
                float variance = metal::fma(mean, mean, residual / n);
                means[tid / 32] = mean;
                invs[tid / 32] = metal::precise::rsqrt(variance + eps);
            }
        }
    """)


def _supported_conv(x, conv):
    return (
        x.device.type == "mps"
        and x.ndim == 4
        and x.shape[-2:] in ((512, 512), (1024, 1024))
        and 0 < x.numel() < 2**32
        and x.is_contiguous()
        and torch.is_inference_mode_enabled()
        and type(conv) is torch.nn.Conv2d
        and not conv.training
        and conv.weight.device == x.device
        and conv.weight.dtype == torch.float16
        and torch.is_autocast_enabled("mps")
        and torch.get_autocast_dtype("mps") == torch.float16
        and hasattr(torch.mps, "compile_shader")
    )


def _silu_for_conv(norm, x, conv):
    normalized = norm(x)
    if normalized.dtype != torch.float32 or not _supported_conv(normalized, conv):
        return F.silu(normalized, inplace=True)
    out = torch.empty_like(normalized, dtype=torch.float16)
    _shader().silu_to_half(out, normalized, threads=normalized.numel())
    return out


def _norm_silu_for_conv(norm, x, conv, *, split_stats=False):
    if not (
        _supported_conv(x, conv)
        and x.dtype == torch.float16
        and x.size(0) == 1
        and x.size(1) in (160, 320)
        and type(norm) is torch.nn.GroupNorm
        and norm.num_groups == 32
        and norm.num_channels == x.size(1)
        and norm.affine
        and norm.weight.dtype == norm.bias.dtype == torch.float16
        and norm.weight.device == norm.bias.device == x.device
        and norm.weight.is_contiguous() and norm.bias.is_contiguous()
        and not norm._forward_hooks and not norm._forward_pre_hooks
    ):
        return F.silu(norm(x), inplace=True)

    n, c, h, w = x.shape
    spatial = h * w
    group_size = (c // norm.num_groups) * spatial
    if split_stats:
        if (torch.version.git_version != _AUDITED_TORCH_REVISION
                or (c, h, w) not in ((160, 512, 512), (320, 512, 512), (160, 1024, 1024))
                or x.stride() != (c * spatial, spatial, w, 1)
                or x.storage_offset() != 0
                or norm.eps != 1e-6):
            return F.silu(norm(x), inplace=True)
        mean = torch.empty((n, norm.num_groups), dtype=torch.float32, device=x.device)
        rstd = torch.empty_like(mean)
        partials = mean.new_empty((norm.num_groups, 32, 2))
        _stats_shader().partials(x, partials, group_size, threads=norm.num_groups * 1024, group_size=128)
        _stats_shader().finish(partials, mean, rstd, group_size, float(norm.eps),
                               threads=norm.num_groups * 32, group_size=32)
        out = torch.empty_like(x)
    else:
        # FP32 affine parameters select the mixed-input dispatch with FP32 statistics.
        # Its provisional half output is scratch for the final FP16 convolution input.
        with torch.autocast("mps", enabled=False):
            out, mean, rstd = torch.native_group_norm(
                x, norm.weight.float(), norm.bias.float(), n, c, spatial, norm.num_groups, norm.eps
            )
        if not (out.dtype == torch.float16 and out.is_contiguous()
                and mean.dtype == rstd.dtype == torch.float32
                and mean.is_contiguous() and rstd.is_contiguous()):
            return F.silu(norm(x), inplace=True)
    _shader().norm_silu(out, x, mean, rstd, norm.weight, norm.bias, spatial, c, group_size, threads=x.numel())
    return out


def _residual(block, x, *, activate):
    h = block.conv1(activate(block.norm1, x, block.conv1))
    if type(block.dropout) is torch.nn.Identity or (
        type(block.dropout) is torch.nn.Dropout and not block.dropout.training
    ):
        activated = activate(block.norm2, h, block.conv2)
    else:
        activated = F.silu(block.norm2(h), inplace=True)
    h = block.conv2(block.dropout(activated))
    return block.nin_shortcut(x) + h


def _decode(decoder, z, *, activate):
    h = decoder.mid.block_2(decoder.mid.attn_1(decoder.mid.block_1(decoder.conv_in(z))))
    for index in reversed(range(decoder.num_resolutions)):
        level = decoder.up[index]
        for j, block in enumerate(level.block):
            h = block(h)
            if level.attn:
                h = level.attn[j](h)
        if index:
            h = level.upsample(h)
    return decoder.conv_out(activate(decoder.norm_out, h, decoder.conv_out))


@contextmanager
def install(model, mode="vae-silu-cast"):
    """Enable the selected fusion on a resident decoder for the context's lifetime."""
    modes = {
        "vae-silu-cast": _silu_for_conv,
        "vae-norm-fma": _norm_silu_for_conv,
        "vae-stats-split": partial(_norm_silu_for_conv, split_stats=True),
    }
    if mode not in modes:
        raise ValueError(mode)
    vae = model.vae_proxy[0] if hasattr(model, "vae_proxy") else model
    decoder = getattr(vae, "decoder", None)
    if type(decoder) is not Decoder or decoder.training:
        yield
        return
    with ExitStack() as restore:
        for block in decoder.modules():
            if block is decoder:
                replacement = _decode
            elif type(block) is ResnetBlock:
                replacement = _residual
            else:
                continue
            previous = vars(block).get("forward")
            if previous is None:
                restore.callback(delattr, block, "forward")
            else:
                restore.callback(setattr, block, "forward", previous)
            block.forward = MethodType(partial(replacement, activate=modes[mode]), block)
        yield
