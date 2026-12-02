"""Speed options for HART: guidance truncation and late-scale block skipping.

Both work through hooks on the loaded model, so HART's code is unchanged, and
both are off unless installed with a non-zero setting.

Guidance truncation (``install_guidance_truncation``)
-----------------------------------------------------

HART runs classifier-free guidance by doubling the batch at every scale (the
second half sees an all-zero text context) and mixing the two predictions with
weight t = cfg * si / 13. The last three scales are about two thirds of the run
time, so dropping the unconditional half there roughly
halves the work of those scales, at the cost of no guidance at those scales.

Implemented with module hooks so the model code is unchanged:

* the first block's pre-hook keeps only the conditional half of the input at a
  truncated scale, and every block's pre-hook slices the other per-sample
  arguments (AdaLN condition, context positions and mask, maskgit indices) and
  drops the unconditional half of its attention cache, which is no longer needed;
* the last block's hook duplicates the output back to the full batch, so the CFG
  mix ``(1 + t) * cond - t * uncond`` reduces to the conditional prediction, and
  the residual diffusion head sees identical halves (also no guidance, same RNG
  draws as before).

``install_guidance_truncation(model, last_scales=K)`` truncates the last K scales; K = 0 does nothing.

``head=True`` (requires K >= 1) also runs the residual diffusion head, which is
only used at the last scale, on the conditional half with cfg = 1. With identical
halves the guided noise prediction already equals the conditional one, so this is
the same sampler on half the batch; it draws fewer random numbers per step, so
the images differ slightly from ``head=False`` while being an equally valid sample.

Block skipping (``install_block_skip``)
---------------------------------------

Structured pruning at block granularity (Lec 4) removes all of a block's work,
attention included, which FFN channel pruning cannot touch. Because HART reuses
the same blocks at all 14 scales and two thirds of the time is the last three
scales, blocks can also be skipped only at scales with patch size >= ``min_pn``
(scale-adaptive depth), keeping full depth for the coarse layout.

A skipped block returns its input unchanged. Its KV cache is never read at the
skipped scales, and at earlier (unskipped) scales it behaves normally; once a
block is skipped from scale s on, it is skipped for all later scales too, so its
cache never needs the missing entries.

Block importance (``python -m hart.compression.speed``) is measured on real
generations: for each block and each scale, the mean per-token relative change
||block(x) - x|| / ||x|| of the residual stream (smaller = more skippable), the
signal used by layer-dropping work on LLMs.

    python -m hart.compression.speed --output block-importance.json
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from torch import nn


def _slice(value, half: int):
    if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == 2 * half:
        return value[:half]
    if isinstance(value, tuple) and value and all(torch.is_tensor(v) for v in value):
        rows = value[0]
        if rows.dim() == 1 and rows.numel() and int(rows.max()) == 2 * half - 1:  # nonzero(as_tuple=True)
            keep = rows < half
            return tuple(v[keep] for v in value)
    return value


class GuidanceTruncation:
    def __init__(self, model: nn.Module, last_scales: int, head: bool = False):
        self.model = model
        n_scales = len(model.patch_nums)
        self.first_truncated_si = n_scales - last_scales
        self.half = None
        self.handles = []
        self.diffloss = None
        if last_scales <= 0:
            return
        blocks = list(model.blocks)
        for block in blocks:
            if getattr(block.attn, "use_static_cache", False):
                raise ValueError("guidance truncation does not support the static KV cache experiment")
        for index, block in enumerate(blocks):
            self.handles.append(block.register_forward_pre_hook(self._pre(index), with_kwargs=True))
        self.handles.append(blocks[-1].register_forward_hook(self._post))
        if head:
            self.diffloss = model.diffloss
            original = model.diffloss.sample

            def sample(z, temperature=1.0, cfg=1.5, sampler=None):
                half = z.shape[0] // 2
                out = original(z[:half], temperature=temperature, cfg=1.0, sampler=sampler)
                return torch.cat((out, out), dim=0)

            model.diffloss.sample = sample

    def active(self, kwargs) -> bool:
        return kwargs.get("si", -1) >= self.first_truncated_si

    def _pre(self, index):
        def hook(block, args, kwargs):
            if not self.active(kwargs):
                return None
            if index == 0:
                self.half = kwargs["x"].shape[0] // 2
            half = self.half
            kwargs = {k: (v if k == "scale_tables" else _slice(v, half)) for k, v in kwargs.items()}
            attn = block.attn
            if attn.cached_k is not None and attn.cached_k.shape[0] == 2 * half:
                attn.cached_k, attn.cached_v = attn.cached_k[:half], attn.cached_v[:half]
            return args, kwargs
        return hook

    def _post(self, block, args, output):
        if self.half is None or output.shape[0] != self.half:
            return None
        return torch.cat((output, output), dim=0)

    def remove(self) -> None:
        if self.diffloss is not None:
            del self.diffloss.sample  # restore the class method
            self.diffloss = None
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def install_guidance_truncation(model: nn.Module, last_scales: int, head: bool = False) -> GuidanceTruncation:
    if head and last_scales < 1:
        raise ValueError("--cfg-truncate-head needs --cfg-truncate-last >= 1")
    return GuidanceTruncation(model, last_scales, head)


class BlockSkip:
    def __init__(self, model: nn.Module, blocks: list[int], min_pn: int = 0):
        self.handles = []
        self.originals = {}
        patch_nums = list(model.patch_nums)
        first_si = next((i for i, pn in enumerate(patch_nums) if pn >= min_pn), len(patch_nums))
        for index in blocks:
            block = model.blocks[index]
            original = block.forward
            self.originals[index] = (block, original)

            def forward(*args, _original=original, **kwargs):
                if kwargs.get("si", -1) >= first_si:
                    return kwargs["x"] if "x" in kwargs else args[0]
                return _original(*args, **kwargs)

            block.forward = forward

    def remove(self) -> None:
        for block, _ in self.originals.values():
            del block.forward
        self.originals.clear()


def install_block_skip(model: nn.Module, spec: str, min_pn: int = 0) -> BlockSkip:
    blocks = [int(b) for b in spec.split(",") if b.strip()] if spec else []
    return BlockSkip(model, blocks, min_pn)


def main() -> int:
    from evaluation.dataset.inference import encode, generate_from_context
    from evaluation.runner import load_models

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/calib20.jsonl"))
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = [json.loads(l) for l in args.prompts.read_text().splitlines() if l.strip()][: args.limit]
    device, dtype = torch.device("mps"), torch.float16
    model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, False)
    contexts = [encode(text_model, tokenizer, r["prompt"], device, dtype, 300)[0] for r in records]
    del text_model, tokenizer
    gc.collect()
    torch.mps.empty_cache()
    model.release_final_kv = True

    sums: dict[tuple[int, int], list[float]] = {}
    inputs: dict[int, torch.Tensor] = {}

    def pre(index):
        def hook(block, args, kwargs):
            inputs[index] = kwargs["x"]
        return hook

    def post(index):
        def hook(block, args, kwargs, output):
            x = inputs.pop(index).float()
            change = ((output.float() - x).norm(dim=-1) / x.norm(dim=-1).clamp(min=1e-6)).mean().item()
            entry = sums.setdefault((index, kwargs.get("si", -1)), [0.0, 0])
            entry[0] += change
            entry[1] += 1
        return hook

    handles = []
    for index, block in enumerate(model.blocks):
        handles.append(block.register_forward_pre_hook(pre(index), with_kwargs=True))
        handles.append(block.register_forward_hook(post(index), with_kwargs=True))
    for record, context in zip(records, contexts):
        image, _ = generate_from_context(model, context, int(record["seed"]), device, dtype, 4.5)
        del image
    for h in handles:
        h.remove()

    patch_nums = list(model.patch_nums)
    table = {f"block{b}": {str(patch_nums[si]): v[0] / v[1] for (bb, si), v in sorted(sums.items()) if bb == b}
             for b in range(len(model.blocks))}
    late = {b: sum(v for pn, v in table[f"block{b}"].items() if int(pn) >= 36) / 3 for b in range(len(model.blocks))}
    ranking = sorted(late, key=late.get)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"relative_change": table, "late_scale_mean": late,
                                       "most_skippable_at_late_scales": ranking}, indent=1))
    print("most skippable at scales >= 36:", [(b, round(late[b], 3)) for b in ranking[:8]])
    print("least skippable:", [(b, round(late[b], 3)) for b in ranking[-4:]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
