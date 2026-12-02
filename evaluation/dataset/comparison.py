"""Pair saved dataset runs by prompt and seed, including older compression runs."""
import json

import numpy as np
from PIL import Image


def load_reference(path):
    path = path / "results.json" if path.is_dir() else path
    return path.parent, json.loads(path.read_text())


def check_pair(records, args, previous):
    rows = previous["rows"]
    wanted = {r["id"]: int(r["seed"]) + args.seed_offset for r in records}
    if len(rows) != len(wanted) or {r["id"]: r.get("seed") for r in rows} != wanted:
        raise ValueError("--compare-to requires the same unique prompt IDs and generation seeds")
    previous_prompts = {r["id"]: r["prompt"] for r in rows if "prompt" in r}
    if previous_prompts and previous_prompts != {r["id"]: r["prompt"] for r in records}:
        raise ValueError("--compare-to captions differ")
    previous_config = previous.get("configuration", {})
    old = previous["summary"]
    policies = {
        "text_encoder_freed": not args.keep_text_encoder,
        "empty_cache_between_images": args.empty_cache_between_images,
        "release_final_kv": args.release_final_kv,
    }
    scope = "synchronized_full_request" if args.keep_text_encoder else "preencoded_text_plus_synchronized_request"
    differences = [key for key, value in policies.items() if old.get(key) != value]
    if previous["report"].get("end_to_end_scope") != scope:
        differences.append("end_to_end_scope")
    for key in ("warmup", "profile", "batch_size"):
        if key in previous_config and previous_config[key] != getattr(args, key):
            differences.append(key)
    return differences


def compare(directory, data, reference_directory, previous, differences):
    earlier = {r["id"]: r for r in previous["rows"]}
    matches = wins = 0
    for row in data["rows"]:
        name = row["id"] + ".png"
        with Image.open(directory / name) as a, Image.open(reference_directory / name) as b:
            matches += int(np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))))
        wins += row["end_to_end_seconds"] < earlier[row["id"]]["end_to_end_seconds"]
    fields = ("median_end_to_end_s", "p95_end_to_end_s", "images_per_second", "max_peak_live_gib",
              "max_peak_driver_gib", "pipeline_storage_mib", "mean_clip_cosine", "generation_fid")
    metrics = {}
    for key in fields:
        metrics[key] = [run["summary"].get(key) for run in (previous, data)]
    for index, run in enumerate((previous, data)):
        summary = run["summary"]
        times = [r["end_to_end_seconds"] for r in run["rows"]]
        metrics["p95_end_to_end_s"][index] = float(np.percentile(times, 95, method="inverted_cdf"))
        metrics["images_per_second"][index] = len(times) / sum(times)
        if metrics["pipeline_storage_mib"][index] is None and summary.get("text_storage_mib") is not None:
            metrics["pipeline_storage_mib"][index] = summary["dense_storage_mib"] + summary["text_storage_mib"]
    return {
        "reference": str(reference_directory.resolve()), "columns": ["reference", "candidate"],
        "metrics": metrics, "matched_prompts": len(earlier), "identical_images": matches,
        "measurement_differences": differences, "reference_has_configuration": "configuration" in previous,
        "faster_prompts": None if differences else wins,
        "median_speedup": None if differences else metrics["median_end_to_end_s"][0] / metrics["median_end_to_end_s"][1],
    }
