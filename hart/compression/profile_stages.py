"""Where does HART's time go? Per-scale, per-component latency on MPS.

Two passes per prompt, after one warm-up generation:

1. Stage pass: HART's own ``stage_timer`` hooks (transformer per scale, residual
   diffusion head, VAE decoder), synchronized at stage boundaries only. These
   totals are close to the untimed latency.
2. Component pass: additionally synchronizes around every block's attention and
   FFN, splitting each transformer stage into attention / FFN / other. The extra
   synchronization slows this pass, so use it for shares, not absolute times.

    python -m hart.compression.profile_stages --output samples/overnight/02-profile.json \
        [--recipe "w=4,g=128" --calibration checkpoints/calibration/calib20.pt]
"""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch

from evaluation.compression_eval import encode, generate_from_context
from evaluation.runner import load_models

from . import compress_model, load_calibration, parse_recipe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/mjhq-dev20.jsonl"))
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--recipe", default="dense")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--cfg-truncate-last", type=int, default=0)
    parser.add_argument("--cfg-truncate-head", action="store_true")
    parser.add_argument("--skip-blocks", default="")
    parser.add_argument("--skip-from-pn", type=int, default=0)
    parser.add_argument("--diffusion-steps", type=int, default=0)
    args = parser.parse_args()

    records = [json.loads(l) for l in args.prompts.read_text().splitlines() if l.strip()][: args.limit]
    device, dtype = torch.device("mps"), torch.float16
    model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, False)
    contexts = [encode(text_model, tokenizer, r["prompt"], device, dtype, 300)[0] for r in records]
    del text_model, tokenizer
    gc.collect()
    torch.mps.empty_cache()
    model.release_final_kv = True
    calibration = load_calibration(args.calibration) if args.calibration else None
    compress_model(model, parse_recipe(args.recipe), calibration)
    from .depth import install as install_block_skip
    from .guidance import install as install_guidance_truncation
    install_guidance_truncation(model, args.cfg_truncate_last, args.cfg_truncate_head)
    install_block_skip(model, args.skip_blocks, args.skip_from_pn)
    if args.diffusion_steps:
        from hart.modules.diffusion import create_diffusion
        model.diffloss.gen_diffusion = create_diffusion(timestep_respacing=str(args.diffusion_steps),
                                                        noise_schedule="cosine")

    current = {"stage": None}
    seconds: dict[str, float] = {}

    @contextmanager
    def stage_timer(name):
        torch.mps.synchronize()
        previous, current["stage"] = current["stage"], name
        started = perf_counter()
        yield
        torch.mps.synchronize()
        seconds[name] = seconds.get(name, 0.0) + perf_counter() - started
        current["stage"] = previous

    starts: dict[int, float] = {}

    def pre(module, _args):
        torch.mps.synchronize()
        starts[id(module)] = perf_counter()

    def post(kind):
        def hook(module, _args, _out):
            torch.mps.synchronize()
            key = f"{current['stage']}::{kind}"
            seconds[key] = seconds.get(key, 0.0) + perf_counter() - starts.pop(id(module))
        return hook

    generate_from_context(model, contexts[0], int(records[0]["seed"]), device, dtype, args.cfg)  # warm-up

    results = {"recipe": args.recipe, "flags": {k: v for k, v in vars(args).items() if k.startswith(("cfg_", "skip", "diffusion"))}, "prompts": [r["id"] for r in records], "patch_nums": list(model.patch_nums)}
    for phase in ("stage", "component"):
        handles = []
        if phase == "component":
            for block in model.blocks:
                for kind, module in (("attn", block.attn), ("ffn", block.ffn)):
                    handles += [module.register_forward_pre_hook(pre), module.register_forward_hook(post(kind))]
        seconds.clear()
        torch.mps.synchronize()
        started = perf_counter()
        for record, context in zip(records, contexts):
            image, _ = generate_from_context(model, context, int(record["seed"]), device, dtype, args.cfg,
                                             stage_timer=stage_timer)
            del image
        torch.mps.synchronize()
        total = perf_counter() - started
        for h in handles:
            h.remove()
        n = len(records)
        results[phase] = {"seconds_per_image": total / n, **{k: v / n for k, v in sorted(seconds.items())}}
        print(f"[{phase}] {total / n:.2f} s/image", flush=True)

    stage = results["stage"]
    transformer = sum(v for k, v in stage.items() if k.startswith("transformer/"))
    results["shares_of_stage_pass"] = {
        "transformer": transformer / stage["seconds_per_image"],
        "residual_diffusion": stage.get("residual_diffusion", 0) / stage["seconds_per_image"],
        "image_decoder": stage.get("image_decoder", 0) / stage["seconds_per_image"],
    }
    comp = results["component"]
    attn = sum(v for k, v in comp.items() if k.endswith("::attn"))
    ffn = sum(v for k, v in comp.items() if k.endswith("::ffn"))
    comp_transformer = sum(v for k, v in comp.items() if k.startswith("transformer/") and "::" not in k)
    results["transformer_split_component_pass"] = {
        "attn": attn / comp_transformer, "ffn": ffn / comp_transformer,
        "other": 1 - (attn + ffn) / comp_transformer,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1))
    print(json.dumps({k: results[k] for k in ("shares_of_stage_pass", "transformer_split_component_pass")}, indent=1))
    for k, v in stage.items():
        print(f"  {k:28s} {v:7.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
