"""Create graph-ready MPS performance data across precision, EMA, and batch size.

The parent process starts each matrix cell in a fresh Python subprocess. This
keeps PyTorch/MPS allocator state from one precision or batch size from
misleading the memory measurements of the next one.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

import torch

from evaluation.run_smoke import read_jsonl
from evaluation.runner import generate, load_models, mps_memory, resolve_device, sample_generation_peak
from sample_mps import configure_mps_model
from hart.utils.profiling import profile_events, reset_profile_events, set_profile_enabled


def csv_values(value: str, allowed: set[str], option: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    invalid = set(values) - allowed
    if not values or invalid:
        raise ValueError(f"{option} must contain only {', '.join(sorted(allowed))}; got {value!r}")
    return values


def batch_values(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError(f"--batch-sizes must be comma-separated positive integers; got {value!r}") from error
    if not values or any(item < 1 for item in values):
        raise ValueError("--batch-sizes must contain one or more positive integers")
    return values


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


def is_oom(error: BaseException) -> bool:
    text = str(error).lower()
    return "out of memory" in text or "not enough memory" in text


def records_for_batch(records: list[dict[str, Any]], batch_size: int, schedule: str, iteration: int) -> list[dict[str, Any]]:
    offset = 0 if schedule == "fixed" else (iteration * batch_size) % len(records)
    return [records[(offset + index) % len(records)] for index in range(batch_size)]


def worker(args: argparse.Namespace) -> int:
    """Measure one configuration in a fresh process and write a JSON payload."""
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    result: dict[str, Any] = {
        "configuration": {
            "model_mode": args.model_mode,
            "precision": args.precision,
            "use_ema": args.use_ema,
            "batch_size": args.batch_size,
            "warmup": args.warmup,
            "trials": args.trials,
            "seed": args.seed,
            "cfg": args.cfg,
            "max_token_length": args.max_token_length,
            "prompts": str(args.prompts),
            "prompt_schedule": args.prompt_schedule,
            "batch_seed_policy": "first_manifest_record",
        },
        "status": "success",
        "trials": [],
        "error": "",
    }
    try:
        device = resolve_device("mps")
        records = read_jsonl(Path(args.prompts))
        models = load_models(args.model_path, args.text_model_path, device, dtype, args.use_ema)
        finalist = args.model_mode == "finalist"
        configure_mps_model(models[0], dtype, "fused-rope" if finalist else "baseline", fused_rmsnorm=finalist)
        result["memory_after_load"] = mps_memory()

        def infer(batch):
            return generate(*models, [row["prompt"] for row in batch], int(batch[0].get("seed", args.seed)),
                            device, dtype, args.max_token_length, args.cfg, False)

        set_profile_enabled(False)
        for i in range(args.warmup):
            infer(records_for_batch(records, args.batch_size, args.prompt_schedule, i))

        first_batch = records_for_batch(records, args.batch_size, args.prompt_schedule, 0)
        result["sampled_peak_driver_bytes_by_stage"] = sample_generation_peak(models[0], lambda: infer(first_batch)[0])
        for trial in range(args.trials):
            prompt_records = records_for_batch(records, args.batch_size, args.prompt_schedule, trial)
            generation_seed = int(prompt_records[0].get("seed", args.seed))
            reset_profile_events()
            # Same batch and RNG seed for both passes. Only the control supplies latency.
            for traced in ((False, True) if trial % 2 == 0 else (True, False)):
                set_profile_enabled(traced)
                image, elapsed = infer(prompt_records)
                del image
                if traced:
                    traced_timings = elapsed
                else:
                    timings = elapsed
            events = profile_events()
            result["trials"].append({
                "trial": trial,
                "timings": timings,
                "traced_timings": traced_timings,
                "fallback_events": events,
                "fallback_seconds": sum(event["seconds"] for event in events),
                "mps_memory": mps_memory(),
                "prompt_ids": [str(record["id"]) for record in prompt_records],
                "prompt_categories": [str(record.get("category", "")) for record in prompt_records],
                "prompt_seeds": [int(record.get("seed", args.seed)) for record in prompt_records],
                "generation_seed": generation_seed,
            })
    except RuntimeError as error:
        result["status"] = "oom" if is_oom(error) else "error"
        result["error"] = str(error)
    except Exception as error:  # Keep the matrix running and preserve diagnostics.
        result["status"] = "error"
        result["error"] = repr(error)
    finally:
        set_profile_enabled(False)
        reset_profile_events()

    Path(args.worker_output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def configuration_args(args: argparse.Namespace, model_mode: str, precision: str, use_ema: bool, batch_size: int, output: Path) -> list[str]:
    return [
        sys.executable, "-m", "evaluation.profile_mps_matrix", "--worker",
        "--worker-output", str(output), "--model-path", args.model_path,
        "--text-model-path", args.text_model_path, "--prompts", str(args.prompts),
        "--model-mode", model_mode, "--precision", precision, "--batch-size", str(batch_size),
        "--warmup", str(args.warmup), "--trials", str(args.trials),
        "--seed", str(args.seed), "--cfg", str(args.cfg),
        "--max-token-length", str(args.max_token_length),
        "--prompt-schedule", args.prompt_schedule,
        "--use-ema" if use_ema else "--no-use-ema",
    ]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parent(args: argparse.Namespace) -> int:
    precisions = csv_values(args.precisions, {"float16", "float32"}, "--precisions")
    ema_modes = csv_values(args.ema_modes, {"ema", "no-ema"}, "--ema-modes")
    batches = batch_values(args.batch_sizes)
    modes = csv_values(args.model_modes, {"baseline", "finalist"}, "--model-modes")
    if "ema" in ema_modes and not (Path(args.model_path) / "ema_model.bin").is_file():
        raise ValueError("EMA requested but ema_model.bin is missing; select --ema-modes no-ema or supply the EMA checkpoint")
    if "finalist" in modes and "float32" in precisions:
        raise ValueError("the finalist requires FP16; run the FP32 baseline separately")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix="hart-mps-matrix-", dir=output_dir))
    cells: list[dict[str, Any]] = []
    for i, (precision, ema_mode, batch_size, mode) in enumerate(product(precisions, ema_modes, batches, modes)):
        use_ema = ema_mode == "ema"
        config = dict(precision=precision, use_ema=use_ema, batch_size=batch_size, model_mode=mode)
        cell_path = temporary_dir / f"cell-{i}.json"
        print(f"Running {mode}, {precision}, {ema_mode}, batch {batch_size}...", flush=True)
        completed = subprocess.run(configuration_args(args, mode, precision, use_ema, batch_size, cell_path))
        if completed.returncode or not cell_path.exists():
            cell = dict(configuration=config, status="subprocess_error",
                        error=f"worker exited with status {completed.returncode}; no usable result", trials=[])
        else:
            cell = json.loads(cell_path.read_text(encoding="utf-8"))
        cells.append(cell)
        if cell["status"] != "success":
            print(f"{config}: {cell['status']} — {cell['error']}", file=sys.stderr, flush=True)

    trial_rows: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for cell in cells:
        config = cell["configuration"]
        base = {
            "model_mode": config["model_mode"],
            "precision": config["precision"],
            "use_ema": config["use_ema"],
            "batch_size": config["batch_size"],
            "status": cell["status"],
        }
        if cell["status"] != "success":
            summary_rows.append({**base, "error": cell["error"]})
            continue
        for trial in cell["trials"]:
            timings = trial["timings"]
            memory = trial["mps_memory"] or {}
            trial_rows.append({
                **base, "trial": trial["trial"],
                "text_encoding_seconds": timings["text_encoding_seconds"],
                "generation_seconds": timings["generation_seconds"],
                "end_to_end_seconds": timings["end_to_end_seconds"],
                "throughput_images_per_second": config["batch_size"] / timings["end_to_end_seconds"],
                "traced_generation_seconds": trial["traced_timings"]["generation_seconds"],
                "fallback_seconds": trial["fallback_seconds"],
                "fallback_count": len(trial["fallback_events"]),
                "current_allocated_bytes": memory.get("current_allocated_bytes", ""),
                "driver_allocated_bytes": memory.get("driver_allocated_bytes", ""),
                "prompt_ids": json.dumps(trial["prompt_ids"]),
                "prompt_categories": json.dumps(trial["prompt_categories"]),
                "prompt_seeds": json.dumps(trial["prompt_seeds"]),
                "generation_seed": trial["generation_seed"],
            })
            for event_index, event in enumerate(trial["fallback_events"]):
                fallback_rows.append({**base, "trial": trial["trial"], "event_index": event_index, **event})

        def values(name: str) -> list[float]:
            return [trial["timings"][name] for trial in cell["trials"]]

        end_to_end = values("end_to_end_seconds")
        generation = values("generation_seconds")
        text = values("text_encoding_seconds")
        fallbacks = [trial["fallback_seconds"] for trial in cell["trials"]]
        final_memory = cell["trials"][-1]["mps_memory"] or {}
        median_end_to_end = median(end_to_end)
        summary_rows.append({
            **base,
            "error": "",
            "trial_count": len(cell["trials"]),
            "median_text_encoding_seconds": median(text),
            "median_generation_seconds": median(generation),
            "median_end_to_end_seconds": median_end_to_end,
            "p95_end_to_end_seconds": percentile95(end_to_end),
            "median_throughput_images_per_second": config["batch_size"] / median_end_to_end,
            "median_fallback_seconds": median(fallbacks),
            "fallback_percent_of_generation": median(
                100 * t["fallback_seconds"] / t["traced_timings"]["generation_seconds"] for t in cell["trials"]
            ),
            "sampled_peak_driver_bytes": max(cell["sampled_peak_driver_bytes_by_stage"].values()),
            "current_allocated_bytes": final_memory.get("current_allocated_bytes", ""),
            "driver_allocated_bytes": final_memory.get("driver_allocated_bytes", ""),
        })

    write_csv(output_dir / "trials.csv", trial_rows, [
        "model_mode", "precision", "use_ema", "batch_size", "status", "trial",
        "text_encoding_seconds", "generation_seconds", "end_to_end_seconds",
        "throughput_images_per_second", "fallback_seconds", "fallback_count",
        "current_allocated_bytes", "driver_allocated_bytes",
        "traced_generation_seconds", "prompt_ids", "prompt_categories",
        "prompt_seeds", "generation_seed",
    ])
    write_csv(output_dir / "fallback_events.csv", fallback_rows, [
        "model_mode", "precision", "use_ema", "batch_size", "status", "trial", "event_index",
        "name", "seconds", "source_height", "source_width", "target_height", "target_width",
    ])
    write_csv(output_dir / "summary.csv", summary_rows, [
        "model_mode", "precision", "use_ema", "batch_size", "status", "error", "trial_count",
        "median_text_encoding_seconds", "median_generation_seconds",
        "median_end_to_end_seconds", "p95_end_to_end_seconds",
        "median_throughput_images_per_second", "median_fallback_seconds",
        "fallback_percent_of_generation", "sampled_peak_driver_bytes", "current_allocated_bytes", "driver_allocated_bytes",
    ])
    (output_dir / "metadata.json").write_text(json.dumps({
        "schema_version": 2,
        "matrix": {
            "model_modes": modes, "precisions": precisions, "ema_modes": ema_modes, "batch_sizes": batches,
            "warmup": args.warmup, "trials": args.trials, "seed": args.seed,
            "cfg": args.cfg, "max_token_length": args.max_token_length,
            "model_path": args.model_path, "text_model_path": args.text_model_path,
            "prompts": str(args.prompts),
            "prompt_schedule": args.prompt_schedule,
            "batch_seed_policy": "first_manifest_record",
            "prompts_sha256": hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
        },
        "torch_version": torch.__version__,
        "device": "mps",
        "cells": cells,
    }, indent=2), encoding="utf-8")
    shutil.rmtree(temporary_dir)
    print(f"Wrote graph-ready CSV files to {output_dir}")
    failed = sum(cell["status"] != "success" for cell in cells)
    if failed:
        print(f"{failed} of {len(cells)} configurations failed. See {output_dir / 'summary.csv'}.", file=sys.stderr)
    return int(failed > 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/smoke.jsonl"))
    parser.add_argument("--prompt-schedule", choices=("fixed", "cycle"), default="fixed", help="fixed reuses the first batch; cycle rotates through the manifest per trial")
    parser.add_argument("--model-modes", default="baseline", help="Comma-separated: baseline,finalist (fused rotary + RMSNorm tail)")
    parser.add_argument("--model-mode", choices=("baseline", "finalist"), default="baseline", help=argparse.SUPPRESS)
    parser.add_argument("--precisions", default="float16", help="Comma-separated: float16,float32")
    parser.add_argument("--ema-modes", default="no-ema", help="Comma-separated: no-ema,ema")
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--precision", choices=("float16", "float32"), help=argparse.SUPPRESS)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup < 0 or args.trials < 1:
        parser.error("--warmup must be non-negative and --trials must be positive")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").lower() not in {"", "0", "false"}:
        parser.error("unset PYTORCH_ENABLE_MPS_FALLBACK before benchmarking; silent CPU fallback invalidates MPS results")
    if args.worker:
        if not args.worker_output or not args.precision or not args.batch_size:
            parser.error("worker mode requires --worker-output, --precision, and --batch-size")
        return worker(args)
    if not args.output_dir:
        parser.error("--output-dir is required")
    try:
        return parent(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
