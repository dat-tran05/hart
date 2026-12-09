"""Create graph-ready MPS performance data for selected models at one batch size.

The parent process starts each matrix cell in a fresh Python subprocess. This
isolates PyTorch/MPS allocator state between configurations.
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
from contextlib import nullcontext
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import torch

from evaluation.mjhq_subset import balanced_mjhq_records
from evaluation.quality import prepare_references, save_quality_image, score_images
from evaluation.run_smoke import read_jsonl
from evaluation.runner import (
    generate,
    load_models,
    mps_memory,
    mps_stage_timer,
    resolve_device,
    sampled_driver_memory,
    synchronize,
)
from hart.sampling import configure_mps_model
from hart.utils.profiling import profile_events, reset_profile_events, set_profile_enabled


def csv_values(value: str, allowed: set[str], option: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    invalid = set(values) - allowed
    if not values or invalid:
        raise ValueError(f"{option} must contain only {', '.join(sorted(allowed))}; got {value!r}")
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
            "model_mode": "optimized" if args.optimized else "baseline",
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
            "profile": args.profile,
            "batch_seed_policy": "first_manifest_record",
        },
        "status": "success",
        "trials": [],
        "error": "",
    }
    try:
        optimized = args.optimized
        if optimized and (args.batch_size != 1 or args.precision != "float16" or args.use_ema):
            raise ValueError("optimized inference requires batch 1, FP16 and non-EMA weights")
        if optimized and not hasattr(torch.mps, "compile_shader"):
            raise RuntimeError("optimized inference requires a PyTorch build with torch.mps.compile_shader")
        device = resolve_device("mps")
        records = read_jsonl(Path(args.prompts))
        if args.image_dir:
            args.image_dir.mkdir()
            pending = {str(record["id"]): i for i, record in enumerate(records)}
        loader = partial(load_models, optimized=True) if optimized else load_models
        models = loader(args.model_path, args.text_model_path, device, dtype, args.use_ema)
        configure_mps_model(models[0], dtype, "fused-rope" if optimized else "baseline",
                            fused_rmsnorm=optimized, release_final_kv=optimized)
        result["configuration"]["release_final_kv"] = optimized
        result["memory_after_load"] = mps_memory()

        request_context = nullcontext
        generate_batch = generate
        if optimized:
            from evaluation.experiments.optimized import OptimizedInference

            inference = OptimizedInference(models)
            request_context = inference.enabled
            generate_batch = partial(generate, text_encoder=inference.encode)

        def infer(batch, timer=nullcontext):
            with request_context():
                return generate_batch(*models, [row["prompt"] for row in batch],
                                      int(batch[0].get("seed", args.seed)), device, dtype,
                                      args.max_token_length, args.cfg, False, stage_timer=timer)

        set_profile_enabled(False)
        for i in range(args.warmup):
            infer(records_for_batch(records, args.batch_size, args.prompt_schedule, i))

        set_profile_enabled(args.profile)
        for trial in range(args.trials):
            prompt_records = records_for_batch(records, args.batch_size, args.prompt_schedule, trial)
            generation_seed = int(prompt_records[0].get("seed", args.seed))
            reset_profile_events()
            stage_seconds = {}
            timer = mps_stage_timer(stage_seconds) if args.profile else nullcontext
            with sampled_driver_memory(models[0]) as peaks:
                synchronize(device)
                started = perf_counter()
                image, timings = infer(prompt_records, timer)
                # Context exit can submit work after generate() records its stage timings.
                synchronize(device)
                timings["end_to_end_seconds"] = perf_counter() - started
            if args.image_dir:
                for offset, record in enumerate(prompt_records):
                    index = pending.pop(str(record["id"]), None)
                    if index is not None:
                        save_quality_image(image[offset], args.image_dir / f"{index:05d}.png")
            del image
            events = profile_events()
            result["trials"].append({
                "trial": trial,
                "timings": timings,
                "stage_seconds": stage_seconds,
                "sampled_peak_driver_bytes": max(peaks.values()),
                "fallback_events": events,
                "fallback_seconds": sum(event["seconds"] for event in events) if args.profile else None,
                "mps_memory": mps_memory(),
                "prompt_ids": [str(record["id"]) for record in prompt_records],
                "prompt_categories": [str(record.get("category", "")) for record in prompt_records],
                "prompt_seeds": [int(record.get("seed", args.seed)) for record in prompt_records],
                "generation_seed": generation_seed,
            })
        if optimized:
            result.update(inference.measurements())
        if args.image_dir and pending:
            raise ValueError(f"{len(pending)} quality prompts never appeared in a timed batch")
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


def configuration_args(args: argparse.Namespace, model_mode: str, precision: str, use_ema: bool, output: Path, prompts: Path) -> list[str]:
    return [
        sys.executable, "-m", "evaluation.evaluate", "benchmark", "--worker",
        "--worker-output", str(output), "--model-path", args.model_path,
        "--text-model-path", args.text_model_path, "--prompts", str(prompts),
        "--optimized" if model_mode == "optimized" else "--base",
        "--precision", precision, "--batch-size", str(args.batch_size),
        "--warmup", str(args.warmup), "--trials", str(args.trials),
        "--seed", str(args.seed), "--cfg", str(args.cfg),
        "--max-token-length", str(args.max_token_length),
        "--prompt-schedule", args.prompt_schedule,
        "--use-ema" if use_ema else "--no-use-ema",
        *(["--profile"] if args.profile else []),
    ]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parent(args: argparse.Namespace) -> int:
    precisions = csv_values(args.precisions, {"float16", "float32"}, "--precisions")
    ema_modes = csv_values(args.ema_modes, {"ema", "no-ema"}, "--ema-modes")
    modes = []
    if args.base:
        modes.append("baseline")
    if args.optimized:
        modes.append("optimized")
        if args.batch_size != 1 or precisions != ["float16"] or ema_modes != ["no-ema"]:
            raise ValueError("optimized inference requires --batch-size 1 --precisions float16 --ema-modes no-ema")
    if "ema" in ema_modes and not (Path(args.model_path) / "ema_model.bin").is_file():
        raise ValueError("EMA requested but ema_model.bin is missing; select --ema-modes no-ema or supply the EMA checkpoint")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    quality = args.clip or args.fid
    if any(output_dir.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output_dir}")
    if args.dataset_dir:
        records = balanced_mjhq_records(args.dataset_dir, args.per_category)
    else:
        records = read_jsonl(args.prompts)
    source_path = output_dir / "manifest.jsonl"
    with source_path.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    prompt_path = source_path
    if quality:
        # Every cell must time and score the same IDs. A cyclic schedule can
        # visit at most trials * batch_size records; a fixed one only one batch.
        limit = args.batch_size * (args.trials if args.prompt_schedule == "cycle" else 1)
        cohort = records[:limit]
        if len({str(row["id"]) for row in cohort}) != len(cohort):
            raise ValueError("quality scoring requires unique prompt IDs in the selected manifest")
        if args.fid:
            from importlib.util import find_spec
            if find_spec("cleanfid") is None:
                raise ValueError("Install clean-fid in the evaluation Python environment to use --fid")
        quality_dir = output_dir / "quality"
        quality_dir.mkdir(exist_ok=False)
        references = quality_dir / "references" if args.fid else None
        if args.fid:
            prepare_references(cohort, args.reference_dir, references)
        prompt_path = quality_dir / "prompts.jsonl"
        prompt_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cohort), encoding="utf-8")
        print(f"Timing and scoring {len(cohort)} unique prompts per configuration.", flush=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix="hart-mps-matrix-", dir=output_dir))
    cells: list[dict[str, Any]] = []
    batch_size = args.batch_size
    for i, (precision, ema_mode, mode) in enumerate(product(precisions, ema_modes, modes)):
        use_ema = ema_mode == "ema"
        config = dict(precision=precision, use_ema=use_ema, batch_size=batch_size, model_mode=mode)
        cell_path = temporary_dir / f"cell-{i}.json"
        print(f"Running {mode}, {precision}, {ema_mode}, batch {batch_size}...", flush=True)
        command = configuration_args(args, mode, precision, use_ema, cell_path, prompt_path)
        if quality:
            image_dir = quality_dir / f"{i:02d}-{mode}-{precision}-{ema_mode}-b{batch_size}"
            command.extend(["--image-dir", str(image_dir)])
        completed = subprocess.run(command)
        if completed.returncode or not cell_path.exists():
            cell = dict(configuration=config, status="subprocess_error",
                        error=f"worker exited with status {completed.returncode}; no usable result", trials=[])
        else:
            cell = json.loads(cell_path.read_text(encoding="utf-8"))
        if quality and cell["status"] == "success":
            cell["image_dir"] = str(image_dir)
        cells.append(cell)
        if cell["status"] != "success":
            print(f"{config}: {cell['status']} — {cell['error']}", file=sys.stderr, flush=True)

    trial_rows: list[dict[str, Any]] = []
    stage_rows = []
    fallback_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for cell in cells:
        config = cell["configuration"]
        base = {
            "model_mode": config["model_mode"],
            "profile": args.profile,
            "precision": config["precision"],
            "use_ema": config["use_ema"],
            "batch_size": config["batch_size"],
            "status": cell["status"],
        }
        if cell["status"] != "success":
            summary_rows.append({**base, "error": cell["error"]})
            continue
        quality_fields = {}
        if quality:
            try:
                cell["quality"] = score_images(cohort, Path(cell["image_dir"]),
                                               args.clip_model if args.clip else None, references)
                quality_fields = {k: v for k, v in cell["quality"].items() if k != "clip_samples"}
            except Exception as error:
                cell.update(status="quality_error", error=str(error))
                base["status"] = cell["status"]
                print(f"Scoring failed for {cell['image_dir']}: {error}", file=sys.stderr)
        for trial in cell["trials"]:
            timings = trial["timings"]
            memory = trial["mps_memory"] or {}
            trial_rows.append({
                **base, "trial": trial["trial"],
                "text_encoding_seconds": timings["text_encoding_seconds"],
                "generation_seconds": timings["generation_seconds"],
                "end_to_end_seconds": timings["end_to_end_seconds"],
                "throughput_images_per_second": config["batch_size"] / timings["end_to_end_seconds"],
                "sampled_peak_driver_bytes": trial["sampled_peak_driver_bytes"],
                "fallback_seconds": trial["fallback_seconds"],
                "fallback_count": len(trial["fallback_events"]) if args.profile else None,
                "current_allocated_bytes": memory.get("current_allocated_bytes", ""),
                "driver_allocated_bytes": memory.get("driver_allocated_bytes", ""),
                "prompt_ids": json.dumps(trial["prompt_ids"]),
                "prompt_categories": json.dumps(trial["prompt_categories"]),
                "prompt_seeds": json.dumps(trial["prompt_seeds"]),
                "generation_seed": trial["generation_seed"],
            })
            for name, seconds in trial["stage_seconds"].items():
                stage_rows.append({**base, "trial": trial["trial"], "stage": name, "seconds": seconds})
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
            **quality_fields,
            "error": cell["error"],
            "trial_count": len(cell["trials"]),
            "median_text_encoding_seconds": median(text),
            "median_generation_seconds": median(generation),
            "median_end_to_end_seconds": median_end_to_end,
            "p95_end_to_end_seconds": percentile95(end_to_end),
            "median_throughput_images_per_second": config["batch_size"] / median_end_to_end,
            "median_fallback_seconds": median(fallbacks) if args.profile else None,
            "fallback_percent_of_generation": median(
                100 * t["fallback_seconds"] / t["timings"]["generation_seconds"] for t in cell["trials"]
            ) if args.profile else None,
            "sampled_peak_driver_bytes": max(t["sampled_peak_driver_bytes"] for t in cell["trials"]),
            "current_allocated_bytes": final_memory.get("current_allocated_bytes", ""),
            "driver_allocated_bytes": final_memory.get("driver_allocated_bytes", ""),
        })

    write_csv(output_dir / "trials.csv", trial_rows, [
        "model_mode", "precision", "use_ema", "batch_size", "status", "profile", "trial",
        "text_encoding_seconds", "generation_seconds", "end_to_end_seconds",
        "throughput_images_per_second", "fallback_seconds", "fallback_count",
        "current_allocated_bytes", "driver_allocated_bytes",
        "sampled_peak_driver_bytes", "prompt_ids", "prompt_categories",
        "prompt_seeds", "generation_seed",
    ])
    if args.profile:
        write_csv(output_dir / "stage_timings.csv", stage_rows, [
            "model_mode", "precision", "use_ema", "batch_size", "status", "profile", "trial", "stage", "seconds",
        ])
    write_csv(output_dir / "fallback_events.csv", fallback_rows, [
        "model_mode", "precision", "use_ema", "batch_size", "status", "profile", "trial", "event_index",
        "name", "seconds", "source_height", "source_width", "target_height", "target_width",
    ])
    write_csv(output_dir / "summary.csv", summary_rows, [
        "model_mode", "precision", "use_ema", "batch_size", "status", "profile", "error", "trial_count",
        "median_text_encoding_seconds", "median_generation_seconds",
        "median_end_to_end_seconds", "p95_end_to_end_seconds",
        "median_throughput_images_per_second", "median_fallback_seconds",
        "fallback_percent_of_generation", "sampled_peak_driver_bytes", "current_allocated_bytes", "driver_allocated_bytes",
        *(["quality_sample_count"] if quality else []),
        *(["mean_clip_cosine"] if args.clip else []),
        *(["generation_fid"] if args.fid else []),
    ])
    (output_dir / "metadata.json").write_text(json.dumps({
        "schema_version": 4,
        "end_to_end_scope": "synchronized_full_request",
        "matrix": {
            "model_modes": modes, "precisions": precisions, "ema_modes": ema_modes, "batch_sizes": [batch_size],
            "warmup": args.warmup, "trials": args.trials, "seed": args.seed,
            "cfg": args.cfg, "max_token_length": args.max_token_length,
            "model_path": args.model_path, "text_model_path": args.text_model_path,
            "source_manifest": str(args.prompts or source_path),
            "dataset_dir": str(args.dataset_dir) if args.dataset_dir else None,
            "per_category": args.per_category,
            "prompts": str(prompt_path),
            "prompt_schedule": args.prompt_schedule,
            "profile": args.profile,
            "batch_seed_policy": "first_manifest_record",
            "prompts_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
            "clip_model": args.clip_model if args.clip else None,
            "fid_reference_dir": str(args.reference_dir) if args.fid else None,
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evaluation.evaluate benchmark", description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--output-dir", type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--prompts", type=Path, help="Existing JSONL prompt manifest")
    sources.add_argument("--dataset-dir", type=Path, help="Use cached MJHQ metadata, downloading it if missing")
    parser.add_argument("--per-category", type=int, help="MJHQ examples per category (default: 10 with --dataset-dir)")
    parser.add_argument("--prompt-schedule", choices=("fixed", "cycle"), help="fixed repeats the first batch; cycle rotates (default with --dataset-dir)")
    parser.add_argument("--base", action="store_true", help="Evaluate original HART; can be combined with --optimized")
    parser.add_argument("--optimized", action="store_true", help="Evaluate optimized HART at batch 1, FP16, non-EMA")
    parser.add_argument("--precisions", default="float16", help="Comma-separated: float16,float32")
    parser.add_argument("--ema-modes", default="no-ema", help="Comma-separated: no-ema,ema")
    parser.add_argument("--batch-size", type=int, default=1, help="Positive batch size shared by the selected models (default: 1)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--profile", action="store_true", help="Measure transformer scales, diffusion, decoding, and CPU fallback during each timed batch")
    parser.add_argument("--clip", action="store_true", help="Score saved timed images with CLIP on CPU")
    parser.add_argument("--fid", action="store_true", help="Compute clean-mode generation FID on CPU")
    parser.add_argument("--clip-model", default="checkpoints/clip-vit-base-patch32")
    parser.add_argument("--reference-dir", type=Path, help="MJHQ reference images named by prompt ID")
    parser.add_argument("--image-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--precision", choices=("float16", "float32"), help=argparse.SUPPRESS)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.per_category is not None and (args.dataset_dir is None or args.per_category < 1):
        parser.error("--per-category requires --dataset-dir and a positive count")
    if args.dataset_dir:
        args.per_category = args.per_category or 10
    elif args.prompts is None:
        args.prompts = Path("evaluation/prompts/smoke.jsonl")
    if args.prompt_schedule is None:
        args.prompt_schedule = "cycle" if args.dataset_dir else "fixed"
    if not (args.base or args.optimized):
        parser.error("Select --base, --optimized, or both.")
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    if args.warmup < 0 or args.trials < 1:
        parser.error("--warmup must be non-negative and --trials must be positive")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").lower() not in {"", "0", "false"}:
        parser.error("unset PYTORCH_ENABLE_MPS_FALLBACK before benchmarking; silent CPU fallback invalidates MPS results")
    if args.worker:
        if args.base and args.optimized:
            parser.error("a worker runs exactly one model")
        if not args.worker_output or not args.precision:
            parser.error("worker mode requires --worker-output and --precision")
        return worker(args)
    if not args.output_dir:
        parser.error("--output-dir is required")
    try:
        return parent(args)
    except ValueError as error:
        parser.error(str(error))
