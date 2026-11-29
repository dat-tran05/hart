"""Create graph-ready MPS performance data across precision, EMA, and batch size.

The parent process starts each matrix cell in a fresh Python subprocess. This
keeps PyTorch/MPS allocator state from one precision or batch size from
misleading the memory measurements of the next one.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import hashlib
from pathlib import Path
from statistics import median
from typing import Any

import torch

from evaluation.run_smoke import read_jsonl
from evaluation.runner import generate, load_models, mps_memory, resolve_device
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
    device = resolve_device("mps")
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    records = read_jsonl(Path(args.prompts))
    set_profile_enabled(True)
    result: dict[str, Any] = {
        "configuration": {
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
        model, text_model, tokenizer = load_models(
            args.model_path, args.text_model_path, device, dtype, args.use_ema
        )
        result["memory_after_load"] = mps_memory()
        for warmup_index in range(args.warmup):
            reset_profile_events()
            prompt_records = records_for_batch(records, args.batch_size, args.prompt_schedule, warmup_index)
            generation_seed = int(prompt_records[0].get("seed", args.seed))
            generate(
                model, text_model, tokenizer, [record["prompt"] for record in prompt_records], generation_seed, device, dtype,
                args.max_token_length, args.cfg, False,
            )
        for trial in range(args.trials):
            reset_profile_events()
            prompt_records = records_for_batch(records, args.batch_size, args.prompt_schedule, trial)
            generation_seed = int(prompt_records[0].get("seed", args.seed))
            _, timings = generate(
                model, text_model, tokenizer, [record["prompt"] for record in prompt_records], generation_seed, device, dtype,
                args.max_token_length, args.cfg, False,
            )
            events = profile_events()
            result["trials"].append({
                "trial": trial,
                "timings": timings,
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

    Path(args.worker_output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def configuration_args(args: argparse.Namespace, precision: str, use_ema: bool, batch_size: int, output: Path) -> list[str]:
    return [
        sys.executable, "-m", "evaluation.profile_mps_matrix", "--worker",
        "--worker-output", str(output), "--model-path", args.model_path,
        "--text-model-path", args.text_model_path, "--prompts", str(args.prompts),
        "--precision", precision, "--batch-size", str(batch_size),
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
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix="hart-mps-matrix-", dir=output_dir))
    precisions = csv_values(args.precisions, {"float16", "float32"}, "--precisions")
    ema_modes = csv_values(args.ema_modes, {"ema", "no-ema"}, "--ema-modes")
    batches = batch_values(args.batch_sizes)
    cells: list[dict[str, Any]] = []

    for precision in precisions:
        for ema_mode in ema_modes:
            for batch_size in batches:
                use_ema = ema_mode == "ema"
                cell_path = temporary_dir / f"{precision}-{ema_mode}-bs{batch_size}.json"
                print(f"Running {precision}, {ema_mode}, batch {batch_size}...", flush=True)
                completed = subprocess.run(
                    configuration_args(args, precision, use_ema, batch_size, cell_path),
                    check=False,
                )
                if not cell_path.exists():
                    cells.append({
                        "configuration": {"precision": precision, "use_ema": use_ema, "batch_size": batch_size},
                        "status": "subprocess_error", "error": f"worker exited with status {completed.returncode}", "trials": [],
                    })
                else:
                    cells.append(json.loads(cell_path.read_text(encoding="utf-8")))

    trial_rows: list[dict[str, Any]] = []
    fallback_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for cell in cells:
        config = cell["configuration"]
        base = {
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
            "fallback_percent_of_generation": 100 * median(fallbacks) / median(generation),
            "current_allocated_bytes": final_memory.get("current_allocated_bytes", ""),
            "driver_allocated_bytes": final_memory.get("driver_allocated_bytes", ""),
        })

    write_csv(output_dir / "trials.csv", trial_rows, [
        "precision", "use_ema", "batch_size", "status", "trial",
        "text_encoding_seconds", "generation_seconds", "end_to_end_seconds",
        "throughput_images_per_second", "fallback_seconds", "fallback_count",
        "current_allocated_bytes", "driver_allocated_bytes",
        "prompt_ids", "prompt_categories",
        "prompt_seeds", "generation_seed",
    ])
    write_csv(output_dir / "fallback_events.csv", fallback_rows, [
        "precision", "use_ema", "batch_size", "status", "trial", "event_index",
        "name", "seconds", "source_height", "source_width", "target_height", "target_width",
    ])
    write_csv(output_dir / "summary.csv", summary_rows, [
        "precision", "use_ema", "batch_size", "status", "error", "trial_count",
        "median_text_encoding_seconds", "median_generation_seconds",
        "median_end_to_end_seconds", "p95_end_to_end_seconds",
        "median_throughput_images_per_second", "median_fallback_seconds",
        "fallback_percent_of_generation", "current_allocated_bytes", "driver_allocated_bytes",
    ])
    (output_dir / "metadata.json").write_text(json.dumps({
        "schema_version": 1,
        "matrix": {
            "precisions": precisions, "ema_modes": ema_modes, "batch_sizes": batches,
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
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/smoke.jsonl"))
    parser.add_argument("--prompt-schedule", choices=("fixed", "cycle"), default="fixed", help="fixed reuses the first batch; cycle rotates through the manifest per trial")
    parser.add_argument("--precisions", default="float16", help="Comma-separated: float16,float32")
    parser.add_argument("--ema-modes", default="no-ema,ema", help="Comma-separated: no-ema,ema")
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
    return parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
