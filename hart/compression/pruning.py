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
                        bias_compensation: bool = True, multiple: int = 128,
                        refit_samples: torch.Tensor | None = None) -> torch.Tensor:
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

    if refit_samples is not None:
        weight_fit, bias_fit, info = refit_down(old_down.weight.float(), old_down.bias, kept,
                                                refit_samples.to(down.device, torch.float32))
        if not has_bias:
            new_down = _new_linear(keep, old_down.out_features, True, old_down.weight)
        new_down.weight.copy_(weight_fit)
        new_down.bias.copy_(bias_fit)
        ffn.refit_info = info

    ffn.gate_proj, ffn.up_proj, ffn.down_proj = gate, up, new_down
    ffn.hidden_features = keep
    return kept.cpu()


@torch.no_grad()
def refit_down(weight: torch.Tensor, bias: torch.Tensor | None, kept: torch.Tensor, h: torch.Tensor,
               ridges=(0.03, 0.1, 0.3, 1.0, 3.0, 10.0), holdout: float = 0.2):
    """Least-squares reconstruction of ``down_proj`` after channel pruning (Lec 4).

    Channel pruning with reconstruction refits the next layer so the pruned block
    reproduces the dense output on calibration data. With h = real down_proj inputs
    (calibration rows) and Y = h W^T + b the dense output, solve for the kept
    columns W' and a new bias b' by ridge regression toward the original kept
    weights (so few rows cannot overfit):

        min ||[h_k, 1] [W', b']^T - Y||^2 + lam ||[W', b'] - [W_k, b + W_r mean(h_r)]||^2

    lam is lam_rel * trace(A^T A) / dim, with lam_rel chosen on a held-out split.
    The bias-compensation solution is the prior, so lam -> infinity reduces to it.
    """
    n = h.shape[0]
    generator = torch.Generator().manual_seed(0)
    order = torch.randperm(n, generator=generator).to(h.device)
    n_val = max(1, int(n * holdout))
    val, train = order[:n_val], order[n_val:]
    b0 = bias.float() if bias is not None else torch.zeros(weight.shape[0], device=h.device)
    removed = torch.ones(weight.shape[1], dtype=torch.bool, device=h.device)
    removed[kept.to(h.device)] = False
    prior_bias = b0 + weight[:, removed] @ h[:, removed].mean(0)
    prior = torch.cat((weight[:, kept], prior_bias[:, None]), dim=1)  # [out, k + 1]
    target = h @ weight.T + b0  # dense output

    def design(rows):
        return torch.cat((h[rows][:, kept], torch.ones(len(rows), 1, device=h.device)), dim=1)

    def solve(rows, lam_rel):
        a = design(rows)
        gram = a.T @ a
        lam = lam_rel * gram.diagonal().mean()
        rhs = a.T @ target[rows] + lam * prior.T
        gram.diagonal().add_(lam)
        return torch.linalg.solve(gram.cpu(), rhs.cpu()).to(h.device).T  # [out, k + 1]

    def error(solution, rows):
        a = design(rows)
        return ((a @ solution.T - target[rows]).norm(dim=1) / target[rows].norm(dim=1).clamp(min=1e-6)).mean().item()

    prior_error = error(prior, val)
    scores = {lam: error(solve(train, lam), val) for lam in ridges}
    best = min(scores, key=scores.get)
    if scores[best] >= prior_error:  # never worse than bias compensation on held-out rows
        solution, best = prior, float("inf")
    else:
        solution = solve(order, best)
    info = {"lambda_rel": best, "val_error_prior": prior_error, "val_error_refit": min(scores[b] for b in scores),
            "rows": n}
    return solution[:, :-1].contiguous(), solution[:, -1].contiguous(), info
