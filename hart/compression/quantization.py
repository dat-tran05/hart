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


def pseudo_quantize_tensor(w: torch.Tensor, n_bit: int = 4, q_group_size: int = 128,
                           clip: torch.Tensor | None = None) -> torch.Tensor:
    """``clip`` (optional, one ratio per group row) shrinks each group's range before rounding."""
    shape = w.shape
    if q_group_size > 0:
        if shape[-1] % q_group_size:
            raise ValueError(f"input dim {shape[-1]} is not divisible by group size {q_group_size}")
        w = w.reshape(-1, q_group_size)
    else:
        w = w.reshape(-1, shape[-1])
    max_val = w.amax(dim=1, keepdim=True)
    min_val = w.amin(dim=1, keepdim=True)
    if clip is not None:
        clip = clip.reshape(-1, 1)
        max_val, min_val = max_val * clip, min_val * clip
        w = torch.maximum(torch.minimum(w, max_val), min_val)
    max_int = 2 ** n_bit - 1
    scales = (max_val - min_val).clamp(min=1e-5) / max_int
    zeros = (-torch.round(min_val / scales)).clamp_(0, max_int)
    w = (torch.clamp(torch.round(w / scales) + zeros, 0, max_int) - zeros) * scales
    return w.reshape(shape)


@torch.no_grad()
def rtn_quantize_(linear: nn.Linear, n_bit: int, group: int) -> None:
    linear.weight.copy_(pseudo_quantize_tensor(linear.weight.float(), n_bit, group).to(linear.weight.dtype))


@torch.no_grad()
def search_clip(weight: torch.Tensor, x: torch.Tensor, n_bit: int, group: int, n_grid: int = 20,
                max_shrink: float = 0.5, out_chunk: int = 512) -> torch.Tensor:
    """AWQ's clipping step (Lin et al., MLSys 2024; omitted in Lab 4).

    For every (output row, input group) pick the ratio r in [1 - max_shrink, 1] that
    clips the group's range to r * [min, max] and minimizes that group's contribution
    to the output error on the calibration rows: sum_n (x_ng . (w_g - Q(w_g)))^2.
    Returns the ratios, shaped [out, n_groups].
    """
    out_features, in_features = weight.shape
    g = group if group > 0 else in_features
    n_groups = in_features // g
    xg = x.reshape(x.shape[0], n_groups, g)
    best_ratio = torch.ones(out_features, n_groups, device=weight.device)
    for start in range(0, out_features, out_chunk):
        w = weight[start:start + out_chunk]
        wg = w.reshape(w.shape[0], n_groups, g)
        best_err = torch.full((w.shape[0], n_groups), float("inf"), device=weight.device)
        best_r = torch.ones(w.shape[0], n_groups, device=weight.device)
        for step in range(int(max_shrink * n_grid) + 1):
            r = 1 - step / n_grid
            ratio = torch.full((w.shape[0] * n_groups,), r, device=weight.device)
            q = pseudo_quantize_tensor(w, n_bit, group, ratio).reshape(w.shape[0], n_groups, g)
            err = torch.einsum("ngk,ogk->nog", xg, wg - q).pow(2).sum(0)  # [rows, groups]
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_r = torch.where(better, torch.full_like(best_r, r), best_r)
        best_ratio[start:start + out_chunk] = best_r
    return best_ratio


@torch.no_grad()
def awq_quantize_(linear: nn.Linear, n_bit: int, group: int, mean_abs: torch.Tensor,
                  samples: torch.Tensor, n_grid: int = 20, clip: bool = False) -> dict:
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
    reference_power = reference.pow(2).mean().item()
    result = {"alpha": best[1], "relative_error": best[0] / max(reference_power, 1e-12),
              "rtn_relative_error": errors[0] / max(reference_power, 1e-12)}
    candidate = best[2]
    if clip:
        scales = s_x.pow(best[1])
        scales = scales / (scales.max() * scales.min()).sqrt()
        scaled = weight * scales.view(1, -1)
        ratios = search_clip(scaled, x / scales.view(1, -1), n_bit, group)
        clipped = pseudo_quantize_tensor(scaled, n_bit, group, ratios) / scales.view(1, -1)
        clip_error = (x @ clipped.T - reference).pow(2).mean().item()
        result.update(clip_relative_error=clip_error / max(reference_power, 1e-12),
                      mean_clip_ratio=ratios.mean().item())
        if clip_error < best[0]:
            candidate = clipped
    linear.weight.copy_(candidate.to(linear.weight.dtype))
    return result


def awq_scales(mean_abs: torch.Tensor, alpha: float) -> torch.Tensor:
    """AWQ per-input-channel scale s = mean|x|^alpha, normalized as in awq_quantize_."""
    s = mean_abs.float().clamp(min=1e-5).pow(alpha)
    return s / (s.max() * s.min()).sqrt()


@torch.no_grad()
def awq_search_alpha(weight: torch.Tensor, mean_abs: torch.Tensor, samples: torch.Tensor, n_bit: int,
                     group: int, n_grid: int = 20) -> float:
    """AWQ's exponent search alone (round-to-nearest error on the calibration rows)."""
    weight = weight.float()
    x = samples.to(weight.device, torch.float32)
    reference = x @ weight.T
    best = (float("inf"), 0.0)
    for step in range(n_grid):
        s = awq_scales(mean_abs.to(weight.device), step / n_grid).view(1, -1)
        error = (x @ (pseudo_quantize_tensor(weight * s, n_bit, group) / s).T - reference).pow(2).mean().item()
        if error < best[0]:
            best = (error, step / n_grid)
    return best[1]


def _group_params(w: torch.Tensor, n_bit: int, weight_h: torch.Tensor | None, clip_search: bool,
                  n_grid: int = 20, max_shrink: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric scale and zero per row of one group ``w`` [out, g]; optional clip-ratio search
    minimizing the H-diagonal-weighted rounding error (GPTQ's 'mse' quantizer)."""
    max_int = 2 ** n_bit - 1
    hi, lo = w.amax(dim=1, keepdim=True), w.amin(dim=1, keepdim=True)

    def params(r):
        scale = ((hi - lo) * r).clamp(min=1e-5) / max_int
        return scale, (-torch.round(lo * r / scale)).clamp(0, max_int)

    best_scale, best_zero = params(1.0)
    if not clip_search:
        return best_scale, best_zero
    weights = weight_h.view(1, -1) if weight_h is not None else 1.0
    best_err = torch.full_like(hi, float("inf"))
    for step in range(int(max_shrink * n_grid) + 1):
        scale, zero = params(1 - step / n_grid)
        q = (torch.clamp(torch.round(w / scale) + zero, 0, max_int) - zero) * scale
        err = ((w - q).pow(2) * weights).sum(1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
        best_zero = torch.where(better, zero, best_zero)
    return best_scale, best_zero


@torch.no_grad()
def gptq_quantize_weight(weight: torch.Tensor, hessian: torch.Tensor, n_bit: int, group: int,
                         damp: float = 0.01, block: int = 128, clip_search: bool = False) -> torch.Tensor:
    """GPTQ (Frantar et al., ICLR 2023; Lec 13): quantize one column at a time and spread its rounding
    error over the not-yet-quantized columns through the inverse Hessian H = X^T X, so the layer
    output X W^T (rather than the weights themselves) stays close.

    Group-wise asymmetric quantization with the same storage as ``pseudo_quantize_tensor``: each
    group's scale and zero are fixed when the group is reached, from the error-updated weights.
    Runs on the CPU in FP32. Returns the dequantized weight, same shape and device as ``weight``.
    """
    device, dtype = weight.device, weight.dtype
    W = weight.detach().float().cpu().clone()
    H = hessian.detach().float().cpu().clone()
    columns = W.shape[1]
    g = group if group > 0 else columns
    if columns % g:
        raise ValueError(f"input dim {columns} is not divisible by group size {g}")
    block = max(g, block - block % g) if block >= g else g
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H.diagonal().add_(damp * torch.diag(H).mean())
    h_diag = torch.diag(H).clone()
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    del H
    max_int = 2 ** n_bit - 1
    Q = torch.zeros_like(W)
    for i1 in range(0, columns, block):
        i2 = min(i1 + block, columns)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        E1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            if i % g == 0:
                scale, zero = _group_params(W1[:, i:i + g], n_bit, h_diag[i1 + i:i1 + i + g], clip_search)
                scale, zero = scale.squeeze(1), zero.squeeze(1)
            w = W1[:, i]
            q = (torch.clamp(torch.round(w / scale) + zero, 0, max_int) - zero) * scale
            Q[:, i1 + i] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q.to(device, dtype)


@torch.no_grad()
def gptq_quantize_(linear: nn.Linear, hessian: torch.Tensor, n_bit: int, group: int,
                   mean_abs: torch.Tensor | None = None, samples: torch.Tensor | None = None,
                   clip: bool = False, damp: float = 0.01) -> dict:
    """GPTQ for one Linear, optionally after AWQ scaling (``mean_abs`` and ``samples`` given).

    With AWQ scales s the layer computes (x / s)(W s)^T, so GPTQ runs on W s with the
    Hessian of x / s, i.e. H / (s s^T), and the result is divided by s again.
    Reports the relative output error on ``samples`` next to plain RTN, when given.
    """
    weight = linear.weight.float()
    alpha = 0.0
    s = torch.ones(weight.shape[1], device=weight.device)
    if mean_abs is not None and samples is not None:
        alpha = awq_search_alpha(weight, mean_abs, samples, n_bit, group)
        s = awq_scales(mean_abs.to(weight.device), alpha)
    h = hessian.to(weight.device, torch.float32) / (s.view(-1, 1) * s.view(1, -1))
    q = gptq_quantize_weight(weight * s.view(1, -1), h, n_bit, group, damp=damp, clip_search=clip) / s.view(1, -1)
    result = {"alpha": alpha}
    if samples is not None:
        x = samples.to(weight.device, torch.float32)
        reference = x @ weight.T
        power = max(reference.pow(2).mean().item(), 1e-12)
        result["relative_error"] = (x @ q.T - reference).pow(2).mean().item() / power
        result["rtn_relative_error"] = (x @ pseudo_quantize_tensor(weight, n_bit, group).T - reference
                                        ).pow(2).mean().item() / power
    linear.weight.copy_(q.to(linear.weight.dtype))
    return result
