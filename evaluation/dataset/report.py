"""Compare saved dataset evaluations by prompt ID and seed. Writes Markdown and JSON."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, median

from evaluation.dataset.comparison import (check_rows, indexed_rows, load_reference,
                                           measurement_differences, measurement_settings)


def load_run(paths):
    """A comma-separated sequence represents repeated seed sets in corresponding order."""
    rows, scores, settings, fids = {}, {}, [], []
    first = None
    for index, path in enumerate(paths.split(",")):
        _, data = load_reference(Path(path))
        if first is None:
            first = data
        part = indexed_rows(data["rows"])
        if not part:
            raise ValueError(f"{path}: no measured images")
        clip = data["report"].get("quality", {}).get("clip_samples", [])
        if clip:
            indexed_clip = indexed_rows(clip)
            if indexed_clip.keys() != part.keys():
                raise ValueError(f"{path}: CLIP scores do not cover the measured prompt IDs")
            scores.update({(index, key): r["cosine"] for key, r in indexed_clip.items()})
        rows.update({(index, key): r for key, r in part.items()})
        settings.append(measurement_settings(data))
        fids.append(data["summary"].get("generation_fid"))
    return dict(rows=rows, clip=scores, settings=settings, fids=fids, summary=first["summary"],
                text=first["report"].get("text_encoder") or {})


def bootstrap(diffs, samples, seed):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[max(0, math.ceil(0.975 * samples) - 1)]


def summarize(run, base, is_baseline, args, dense_text_mib):
    rows = run["rows"]
    check_rows(rows, base["rows"])
    differences = sorted({key for a, b in zip(run["settings"], base["settings"])
                          for key in measurement_differences(a, b)})
    seconds = sorted(row["end_to_end_seconds"] for row in rows.values())
    summary = run["summary"]
    text = summary.get("text_storage_mib") or run["text"].get("storage_mib") or dense_text_mib
    hart = summary.get("dense_storage_mib")
    scores, reference = run["clip"], base["clip"]
    diffs, by_category = [], {}
    if scores.keys() == reference.keys() == rows.keys():
        for key in sorted(rows):
            delta = scores[key] - reference[key]
            diffs.append(delta)
            by_category.setdefault(base["rows"][key].get("category", "?"), []).append(delta)
    fids = run["fids"]
    return {
        "prompts": len(rows), "hart_storage_mib": hart, "text_storage_mib": text,
        "pipeline_storage_mib": hart + text if hart is not None and text is not None else None,
        "total_weight_storage_mib": summary.get("total_weight_storage_mib"),
        "spatial_transformer_macs_per_image": summary.get("spatial_transformer_macs_per_image"),
        "median_s": median(seconds), "p95_s": seconds[math.ceil(0.95 * len(seconds)) - 1],
        "images_per_second": len(seconds) / sum(seconds),
        "max_peak_driver_gib": max(row["peak_driver_gib"] for row in rows.values()),
        "max_peak_live_gib": max((r["peak_live_gib"] for r in rows.values() if r.get("peak_live_gib") is not None), default=None),
        "mean_clip": mean(scores.values()) if scores.keys() == rows.keys() else None,
        "delta_clip": mean(diffs) if diffs else None,
        "delta_clip_ci95": bootstrap(diffs, args.bootstrap, args.seed) if diffs and not is_baseline else None,
        "delta_clip_by_category": {k: mean(v) for k, v in by_category.items()},
        "fid": mean(fids) if all(x is not None for x in fids) else None,
        "fid_run_count": len(fids), "measurement_differences": differences,
        "settings": {k: summary.get(k) for k in ("recipe", "text_quant", "optimized", "cfg_truncate_last",
                                                 "cfg_truncate_head", "skip_blocks", "diffusion_steps", "mps_experiment")},
    }


def format_value(value, fmt):
    return "—" if value is None else format(value, fmt)


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m evaluation.evaluate compare", description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                        help="Repeat for each results.json or run directory. Comma-separated paths pool seed sets in order.")
    parser.add_argument("--baseline", help="Reference run name (default: first listed)")
    parser.add_argument("--output", type=Path, required=True, help="Write OUTPUT.md and OUTPUT.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    runs = {}
    for item in args.run:
        name, sep, path = item.partition("=")
        if not (sep and name and path) or name in runs:
            parser.error("Each --run needs a unique NAME=DIR")
        for part in path.split(","):
            source = Path(part)
            if source.is_dir():
                source = source / "results.json"
            if source.resolve() == args.output.with_suffix(".json").resolve():
                parser.error("--output would overwrite an input results.json")
        try:
            runs[name] = load_run(path)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    baseline = args.baseline or next(iter(runs))
    if baseline not in runs:
        parser.error(f"Unknown baseline {baseline!r}")
    dense_text_mib = next((r["text"]["params"] * 2 / 2**20 for r in runs.values() if r["text"].get("params")), None)
    try:
        results = {name: summarize(run, runs[baseline], name == baseline, args, dense_text_mib)
                   for name, run in runs.items()}
    except ValueError as exc:
        parser.error(str(exc))
    lines = ["| Run | HART + Qwen MiB | Total weights GiB (est.) | Spatial transformer T MACs/image (est.) | Median s/image | p95 s/image | Images/s | Peak live / driver GiB | Mean CLIP | Paired ΔCLIP [95% CI] | FID | Worst category ΔCLIP |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    notes = []
    for name, r in results.items():
        ci = r["delta_clip_ci95"]
        delta = f"{r['delta_clip']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "—"
        worst = "%s %+.3f" % min(r["delta_clip_by_category"].items(), key=lambda kv: kv[1]) if ci else "—"
        speed = ""
        if r["measurement_differences"]:
            notes.append(f"{name} differs from {baseline} in {', '.join(r['measurement_differences'])}.")
        elif name != baseline:
            speed = f" ({results[baseline]['median_s']/r['median_s']:.2f}×)"
        weight_mib = r["total_weight_storage_mib"]
        macs = r["spatial_transformer_macs_per_image"]
        lines.append(f"| {name} | {format_value(r['pipeline_storage_mib'], ',.0f')} | "
                     f"{format_value(weight_mib / 1024 if weight_mib is not None else None, '.2f')} | "
                     f"{format_value(macs / 1e12 if macs is not None else None, '.2f')} | "
                     f"{r['median_s']:.3f}{speed} | "
                     f"{r['p95_s']:.3f} | {r['images_per_second']:.3f} | {format_value(r['max_peak_live_gib'], '.2f')} / "
                     f"{r['max_peak_driver_gib']:.2f} | {format_value(r['mean_clip'], '.4f')} | {delta} | "
                     f"{format_value(r['fid'], '.2f')} | {worst} |")
    if any(r["fid_run_count"] > 1 for r in results.values()):
        notes.append("FID for pooled seed sets is the mean of the individual run scores.")
    table = "\n".join(lines) + "\n" + "".join("\n" + note + "\n" for note in notes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text(table)
    args.output.with_suffix(".json").write_text(json.dumps(results, indent=2))
    print(table)
    return 0
