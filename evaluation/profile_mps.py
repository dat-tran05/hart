"""Measure warm MPS latency, memory, and known CPU fallback cost."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch

from evaluation.run_smoke import read_jsonl
from evaluation.runner import generate, load_models, mps_stage_timer, mps_memory, resolve_device
from hart.utils.profiling import profile_events, reset_profile_events, set_profile_enabled


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"median": median(ordered), "minimum": ordered[0], "maximum": ordered[-1], "p95": ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]}


def main() -> None:
    if sys.argv[1:2] == ["diagnostics"]:
        from evaluation._mps_diagnostics import main as diagnostics
        diagnostics(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For baseline diagnostics across three configurations, run "
               "python -m evaluation.profile_mps diagnostics --help.",
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/smoke.jsonl"))
    parser.add_argument("--prompt-count", type=int, default=1, help="Number of distinct prompts from the file")
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--cfg", type=float, default=4.5)
    args = parser.parse_args()
    if args.warmup < 0 or args.trials < 1:
        parser.error("--warmup must be non-negative and --trials must be positive")

    prompts = read_jsonl(args.prompts)
    if not 1 <= args.prompt_count <= len(prompts):
        parser.error(f"--prompt-count must be between 1 and {len(prompts)}")
    prompts = prompts[:args.prompt_count]
    device = resolve_device("mps")
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    models = load_models(args.model_path, args.text_model_path, device, dtype, args.use_ema)
    memory_after_load = mps_memory()

    def run(prompt, timer=nullcontext):
        _, timings = generate(
            *models, [prompt["prompt"]], int(prompt["seed"]), device, dtype,
            args.max_token_length, args.cfg, False, stage_timer=timer,
        )
        return timings

    set_profile_enabled(False)
    for i in range(args.warmup):
        run(prompts[i % len(prompts)])

    trials = []
    try:
        for trial in range(args.trials):
            for i, prompt in enumerate(prompts):
                stage_times = defaultdict(float)

                for tracing in ((False, True) if (trial + i) % 2 == 0 else (True, False)):
                    set_profile_enabled(tracing)
                    reset_profile_events()
                    if tracing:
                        timings = run(prompt, mps_stage_timer(stage_times))
                        fallbacks = profile_events()
                        memory = mps_memory()
                    else:
                        control = run(prompt)

                scales = {name.split("/")[1]: seconds for name, seconds in stage_times.items()
                          if name.startswith("transformer/")}
                sections = {
                    "transformer_blocks": sum(scales.values()),
                    "residual_diffusion": stage_times["residual_diffusion"],
                    "image_decoder": stage_times["image_decoder"],
                }
                sections["other_generation"] = timings["generation_seconds"] - sum(sections.values())
                trials.append({
                    "trial": trial, "prompt_id": prompt["id"], "seed": prompt["seed"],
                    "timings": timings, "untraced_timings": control, "stage_seconds": sections,
                    "transformer_seconds_by_grid_side": scales, "fallback_events": fallbacks,
                    "fallback_seconds": sum(event["seconds"] for event in fallbacks),
                    "mps_memory": memory,
                })
    finally:
        set_profile_enabled(False)
        reset_profile_events()

    summaries = {name: summary([row["stage_seconds"][name] for row in trials])
                 for name in trials[0]["stage_seconds"]}
    for name in ("text_encoding", "generation", "end_to_end"):
        summaries[name] = summary([row["timings"][name + "_seconds"] for row in trials])
    summaries["cpu_area_fallback"] = summary([row["fallback_seconds"] for row in trials])
    summaries["untraced_end_to_end"] = summary([row["untraced_timings"]["end_to_end_seconds"] for row in trials])
    output = {
        "schema_version": 2, "configuration": vars(args) | {"output": str(args.output), "prompts": str(args.prompts)},
        "device": str(device), "batch_size": 1, "torch_version": str(torch.__version__),
        "memory_after_load": memory_after_load, "summary_seconds": summaries, "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    for name, stats in summaries.items():
        print(f"{name:24} {stats['median']:7.3f} s")
    print(f"Wrote synchronized MPS profile to {args.output}")


if __name__ == "__main__":
    main()
