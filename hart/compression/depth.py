"""Depth pruning for HART: skip whole transformer blocks, optionally only at the last scales.

Structured pruning at block granularity (Lec 4) removes all of a block's work,
attention included, which FFN channel pruning cannot touch. Because HART reuses
the same blocks at all 14 scales and two thirds of the time is the last three
scales, blocks can also be skipped only at scales with patch size >= ``min_pn``
(catalogue N-c, scale-adaptive depth), keeping full depth for the coarse layout.

A skipped block returns its input unchanged. Its KV cache is never read at the
skipped scales, and at earlier (unskipped) scales it behaves normally; once a
block is skipped from scale s on, it is skipped for all later scales too, so its
cache never needs the missing entries.

Block importance (``python -m hart.compression.depth``) is measured on real
generations: for each block and each scale, the mean per-token relative change
||block(x) - x|| / ||x|| of the residual stream (smaller = more skippable), the
signal used by layer-dropping work on LLMs.

    python -m hart.compression.depth --output samples/overnight/block-importance.json
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from torch import nn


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


def install(model: nn.Module, spec: str, min_pn: int = 0) -> BlockSkip:
    blocks = [int(b) for b in spec.split(",") if b.strip()] if spec else []
    return BlockSkip(model, blocks, min_pn)


def main() -> int:
    from evaluation.compression_eval import encode, generate_from_context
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
