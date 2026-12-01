"""Weight-only quantization (Lab 4): round-to-nearest and AWQ, simulated in FP16.

``pseudo_quantize_tensor`` is the lab's asymmetric group quantizer: it quantizes
and immediately dequantizes, so the model keeps running FP16 matmuls but sees
exactly the rounding error a W{n}A16 kernel would.

AWQ protects salient input channels by scaling them up before quantization,
W' = Q(W * s) / s with s = mean|x|^alpha, and grid-searches alpha. The lab
searches alpha per transformer block; HART's blocks need KV caches and rotary
tables to replay, so this searches per Linear instead, minimizing
||X W'^T - X W^T||^2 on real calibration rows X. In a real deployment the 1/s
is folded into the preceding op (or applied as one elementwise scale), so the
simulated output is exactly what the quantized kernel would compute.

A zero weight quantizes to exactly zero when its group contains both signs (or
zero), so quantizing after unstructured pruning preserves the sparsity mask.
"""

from __future__ import annotations

import torch
from torch import nn


def pseudo_quantize_tensor(w: torch.Tensor, n_bit: int = 4, q_group_size: int = 128) -> torch.Tensor:
    shape = w.shape
    if q_group_size > 0:
        if shape[-1] % q_group_size:
            raise ValueError(f"input dim {shape[-1]} is not divisible by group size {q_group_size}")
        w = w.reshape(-1, q_group_size)
    else:
        w = w.reshape(-1, shape[-1])
    max_val = w.amax(dim=1, keepdim=True)
    min_val = w.amin(dim=1, keepdim=True)
    max_int = 2 ** n_bit - 1
    scales = (max_val - min_val).clamp(min=1e-5) / max_int
    zeros = (-torch.round(min_val / scales)).clamp_(0, max_int)
    w = (torch.clamp(torch.round(w / scales) + zeros, 0, max_int) - zeros) * scales
    return w.reshape(shape)


@torch.no_grad()
def rtn_quantize_(linear: nn.Linear, n_bit: int, group: int) -> None:
    linear.weight.copy_(pseudo_quantize_tensor(linear.weight.float(), n_bit, group).to(linear.weight.dtype))


@torch.no_grad()
def awq_quantize_(linear: nn.Linear, n_bit: int, group: int, mean_abs: torch.Tensor,
                  samples: torch.Tensor, n_grid: int = 20) -> dict:
    """Search the AWQ exponent for one Linear, then write the simulated weights in place."""
    weight = linear.weight.float()
    device = weight.device
    x = samples.to(device, torch.float32)
    reference = x @ weight.T
    s_x = mean_abs.to(device, torch.float32).clamp(min=1e-5)

    best = (float("inf"), 0.0, None)
    errors = []
    for step in range(n_grid):
        alpha = step / n_grid
        scales = s_x.pow(alpha)
        scales = scales / (scales.max() * scales.min()).sqrt()
        candidate = pseudo_quantize_tensor(weight * scales.view(1, -1), n_bit, group) / scales.view(1, -1)
        error = (x @ candidate.T - reference).pow(2).mean().item()
        errors.append(error)
        if error < best[0]:
            best = (error, alpha, candidate)
    linear.weight.copy_(best[2].to(linear.weight.dtype))
    reference_power = reference.pow(2).mean().item()
    return {"alpha": best[1], "relative_error": best[0] / max(reference_power, 1e-12),
            "rtn_relative_error": errors[0] / max(reference_power, 1e-12)}
