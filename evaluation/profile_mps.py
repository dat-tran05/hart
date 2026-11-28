"""Measure warm MPS latency, memory, and known CPU fallback cost."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from evaluation.run_smoke import read_jsonl
from evaluation.runner import generate, load_models, mps_memory, resolve_device
from hart.utils.profiling import profile_events, reset_profile_events, set_profile_enabled


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"median": median(ordered), "minimum": ordered[0], "maximum": ordered[-1], "p95": ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/smoke.jsonl"))
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--cfg", type=float, default=4.5)
    args = parser.parse_args()
    if args.warmup < 0 or args.trials < 1:
        parser.error("--warmup must be non-negative and --trials must be positive")

    device = resolve_device("mps")
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    prompt = read_jsonl(args.prompts)[0]
    model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, args.use_ema)
    set_profile_enabled(True)
    memory_after_load = mps_memory()
    for _ in range(args.warmup):
        reset_profile_events()
        generate(model, text_model, tokenizer, [prompt["prompt"]], int(prompt["seed"]), device, dtype, args.max_token_length, args.cfg, False)

    trials = []
    for trial in range(args.trials):
        reset_profile_events()
        _, timings = generate(model, text_model, tokenizer, [prompt["prompt"]], int(prompt["seed"]), device, dtype, args.max_token_length, args.cfg, False)
        fallbacks = profile_events()
        trials.append({"trial": trial, "timings": timings, "fallback_events": fallbacks, "fallback_seconds": sum(event["seconds"] for event in fallbacks), "mps_memory": mps_memory()})

    output = {"schema_version": 1, "configuration": vars(args) | {"output": str(args.output), "prompts": str(args.prompts)}, "device": str(device), "memory_after_load": memory_after_load, "summary_seconds": {"text_encoding": summary([trial["timings"]["text_encoding_seconds"] for trial in trials]), "generation": summary([trial["timings"]["generation_seconds"] for trial in trials]), "end_to_end": summary([trial["timings"]["end_to_end_seconds"] for trial in trials]), "cpu_area_fallback": summary([trial["fallback_seconds"] for trial in trials])}, "trials": trials}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote synchronized MPS profile to {args.output}")


if __name__ == "__main__":
    main()
