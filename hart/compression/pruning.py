"""Pruning for HART's transformer blocks.

Two families, following Lab 2:

* Unstructured (fine-grained) pruning by magnitude or Wanda. It zeroes weights
  inside each Linear; the dense MPS matmuls do not get faster, but the model
  becomes compressible (sparse storage) and it composes with quantization.
* Structured FFN channel pruning. It removes whole intermediate channels of the
  SwiGLU MLP (rows of gate/up, columns of down), so the matrices physically
  shrink and every FFN matmul gets proportionally cheaper on MPS. Channels are
  ranked with a Wanda-style structured score, ||W_down[:, j]||_2 * ||h_j||_2,
  and the mean contribution of removed channels can be folded into a new bias
  for down_proj (as in FLAP), which recovers much of the lost output.
"""

from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def unstructured_prune_(linear: nn.Linear, sparsity: float, act_norm: torch.Tensor | None = None,
                        criterion: str = "wanda") -> torch.Tensor:
    """Zero the ``sparsity`` fraction of each output row's weights in place. Returns the mask.

    Wanda compares weights within each output row (the comparison group used in
    the Wanda paper and Lab 2); magnitude pruning uses the same grouping so the
    two criteria differ only in the score.
    """
    weight = linear.weight.data
    score = weight.abs().float()
    if criterion == "wanda":
        if act_norm is None:
            raise ValueError("Wanda pruning needs calibration activation norms")
        score = score * act_norm.to(score.device, torch.float32).view(1, -1)
    elif criterion != "magnitude":
        raise ValueError(f"unknown pruning criterion {criterion!r}")
    num_pruned = int(round(weight.shape[1] * sparsity))
    mask = torch.ones_like(weight, dtype=torch.bool)
    if num_pruned > 0:
        pruned = score.topk(num_pruned, dim=1, largest=False).indices
        mask.scatter_(1, pruned, False)
    weight.mul_(mask)
    return mask


def _new_linear(in_features: int, out_features: int, bias: bool, like: torch.Tensor) -> nn.Linear:
    return nn.Linear(in_features, out_features, bias=bias, device=like.device, dtype=like.dtype)


@torch.no_grad()
def prune_ffn_channels_(ffn: nn.Module, ratio: float, act_norm: torch.Tensor | None = None,
                        act_mean: torch.Tensor | None = None, criterion: str = "wanda",
                        bias_compensation: bool = True, multiple: int = 128) -> torch.Tensor:
    """Remove ``ratio`` of a LlamaMLP's intermediate channels in place. Returns kept indices.

    The kept width is rounded to ``multiple`` so group quantization (group 128)
    and Metal matmul tiling stay aligned.
    """
    hidden = ffn.down_proj.in_features
    keep = int(round(hidden * (1.0 - ratio) / multiple)) * multiple
    keep = min(hidden, max(multiple, keep))
    if keep == hidden:
        return torch.arange(hidden)

    down = ffn.down_proj.weight.float()
    if criterion == "wanda":
        if act_norm is None:
            raise ValueError("Wanda channel pruning needs calibration activation norms")
        score = down.norm(dim=0) * act_norm.to(down.device, torch.float32)
    elif criterion == "magnitude":
        score = down.norm(dim=0) * ffn.gate_proj.weight.float().norm(dim=1) * ffn.up_proj.weight.float().norm(dim=1)
    else:
        raise ValueError(f"unknown pruning criterion {criterion!r}")
    kept = score.topk(keep).indices.sort().values
    removed_mask = torch.ones(hidden, dtype=torch.bool, device=down.device)
    removed_mask[kept] = False

    compensation = None
    if bias_compensation:
        if act_mean is None:
            raise ValueError("bias compensation needs the calibration mean of the down_proj input")
        mean = act_mean.to(down.device, torch.float32)
        compensation = down[:, removed_mask] @ mean[removed_mask]

    weight = ffn.gate_proj.weight
    gate = _new_linear(weight.shape[1], keep, ffn.gate_proj.bias is not None, weight)
    up = _new_linear(weight.shape[1], keep, ffn.up_proj.bias is not None, weight)
    gate.weight.copy_(ffn.gate_proj.weight[kept])
    up.weight.copy_(ffn.up_proj.weight[kept])
    if ffn.gate_proj.bias is not None:
        gate.bias.copy_(ffn.gate_proj.bias[kept])
    if ffn.up_proj.bias is not None:
        up.bias.copy_(ffn.up_proj.bias[kept])

    old_down = ffn.down_proj
    has_bias = old_down.bias is not None or compensation is not None
    new_down = _new_linear(keep, old_down.out_features, has_bias, old_down.weight)
    new_down.weight.copy_(old_down.weight[:, kept])
    if has_bias:
        bias = torch.zeros(old_down.out_features, device=down.device, dtype=torch.float32)
        if old_down.bias is not None:
            bias += old_down.bias.float()
        if compensation is not None:
            bias += compensation
        new_down.bias.copy_(bias)

    ffn.gate_proj, ffn.up_proj, ffn.down_proj = gate, up, new_down
    ffn.hidden_features = keep
    return kept.cpu()
