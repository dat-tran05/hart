"""Pair saved dataset runs by prompt and seed, including older compression runs."""
import json

import numpy as np
from PIL import Image


def load_reference(path):
    path = path / "results.json" if path.is_dir() else path
    return path.parent, json.loads(path.read_text())


def check_rows(candidate, reference):
    if not candidate or candidate.keys() != reference.keys():
        raise ValueError("Paired comparison requires the same prompt IDs")
    for key, row in candidate.items():
        if row.get("seed") is None or row["seed"] != reference[key].get("seed"):
            raise ValueError(f"Missing or different generation seed for {key}")
        if "prompt" in row and "prompt" in reference[key] and row["prompt"] != reference[key]["prompt"]:
            raise ValueError(f"Different caption for {key}")


def indexed_rows(rows):
    indexed = {r["id"]: r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError("Duplicate prompt ID in result rows")
    return indexed


def measurement_settings(data):
    config = data.get("configuration", {})
    keys = ("warmup", "profile", "batch_size", "device", "macos", "torch_version")
    settings = {k: config[k] for k in keys if k in config}
    for k in ("text_encoder_freed", "empty_cache_between_images", "release_final_kv"):
        if k in data["summary"]:
            settings[k] = data["summary"][k]
    if "end_to_end_scope" in data["report"]:
        settings["end_to_end_scope"] = data["report"]["end_to_end_scope"]
    return settings


def measurement_differences(a, b):
    return sorted(k for k in a.keys() & b.keys() if a[k] != b[k])


def compare(directory, data, reference_directory, previous, differences):
    earlier = {r["id"]: r for r in previous["rows"]}
    matches = wins = 0
    for row in data["rows"]:
        name = row["id"] + ".png"
        with Image.open(directory / name) as a, Image.open(reference_directory / name) as b:
            matches += int(np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))))
        wins += row["end_to_end_seconds"] < earlier[row["id"]]["end_to_end_seconds"]
    fields = ("median_end_to_end_s", "p95_end_to_end_s", "images_per_second", "max_peak_live_gib",
              "max_peak_driver_gib", "pipeline_storage_mib", "total_weight_storage_mib", "spatial_transformer_macs_per_image",
              "mean_clip_cosine", "generation_fid")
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
