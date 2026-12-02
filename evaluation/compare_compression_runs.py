"""Paired comparison of compression_eval runs against a dense baseline.

Reads ``results.json`` from each run (written by ``evaluation.compression_eval``
with ``--clip``), pairs images by prompt ID (same prompt and seed), and reports
per configuration: storage, median/p95 latency, peak memory (live tensors and
Metal driver), mean CLIP, the
paired CLIP difference against the baseline with a bootstrap interval over
prompts, per-category differences and FID.

    python -m evaluation.compare_compression_runs --baseline dense \
        --run dense=RUN/dense/dense --run fast=RUN/fast/dense ... \
        --output RUN/comparison
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean, median


def load_one(path: Path) -> dict:
    data = json.loads((path / "results.json").read_text())
    clip = {row["id"]: row["cosine"] for row in data["report"].get("quality", {}).get("clip_samples", [])}
    if not clip:
        raise SystemExit(f"{path}: no per-image CLIP scores (run compression_eval with --clip)")
    return {"summary": data["summary"], "rows": {r["id"]: r for r in data["rows"]}, "clip": clip,
            "text": data["report"].get("text_encoder") or {}}


def load(paths: str) -> dict:
    """One run, or several comma-separated runs (e.g. seed sets) pooled in the order given.

    Pooled runs are paired by (position, prompt ID), so the baseline must list its seed sets
    in the same order. FID is averaged over the runs.
    """
    parts = [load_one(Path(p)) for p in paths.split(",")]
    if len(parts) == 1:
        return parts[0]
    merged = {"summary": dict(parts[0]["summary"]), "rows": {}, "clip": {}, "text": parts[0]["text"]}
    for k, part in enumerate(parts):
        merged["rows"].update({f"{k}:{i}": r for i, r in part["rows"].items()})
        merged["clip"].update({f"{k}:{i}": c for i, c in part["clip"].items()})
    fids = [p["summary"].get("generation_fid") for p in parts]
    merged["summary"]["generation_fid"] = mean(fids) if all(f is not None for f in fids) else None
    return merged


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def bootstrap(diffs: list[float], samples: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                        help="a recipe directory containing results.json (or several, comma-separated, "
                             "to pool seed sets); repeat for each configuration")
    parser.add_argument("--baseline", default="dense", help="NAME of the reference run [dense]")
    parser.add_argument("--output", type=Path, required=True, help="writes OUTPUT.md and OUTPUT.json")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runs = {}
    for item in args.run:
        name, _, path = item.partition("=")
        runs[name] = load(path)
    if args.baseline not in runs:
        raise SystemExit(f"--baseline {args.baseline!r} is not one of the --run names")
    base = runs[args.baseline]

    results = {}
    for name, run in runs.items():
        ids = sorted(set(run["clip"]) & set(base["clip"]))
        if len(ids) != len(base["clip"]) or len(ids) != len(run["clip"]):
            raise SystemExit(f"{name}: prompt IDs differ from the baseline ({len(ids)} shared)")
        seconds = [run["rows"][i]["end_to_end_seconds"] for i in ids]
        diffs = [run["clip"][i] - base["clip"][i] for i in ids]
        by_category: dict[str, list[float]] = {}
        for i, d in zip(ids, diffs):
            by_category.setdefault(base["rows"][i].get("category", "?"), []).append(d)
        s = run["summary"]
        hart_mib = s.get("dense_storage_mib")  # quantized HART stored densely (sparse_storage_mib assumes a sparse format)
        text_mib = s.get("text_storage_mib") or run["text"].get("storage_mib") or base_text_mib(runs)
        results[name] = {
            "prompts": len(ids),
            "hart_storage_mib": hart_mib,
            "text_storage_mib": text_mib,
            "pipeline_storage_mib": (hart_mib or 0) + (text_mib or 0),
            "median_s": median(seconds),
            "p95_s": percentile(seconds, 0.95),
            "max_peak_driver_gib": max(run["rows"][i]["peak_driver_gib"] for i in ids),
            # live tensors (lab-style max_memory_allocated); absent in runs made before it was recorded
            "max_peak_live_gib": max((run["rows"][i].get("peak_live_gib") for i in ids), default=None, key=lambda v: v or 0),
            "mean_clip": mean(run["clip"][i] for i in ids),
            "delta_clip": mean(diffs),
            "delta_clip_ci95": None if name == args.baseline else bootstrap(diffs, args.bootstrap, args.seed),
            "delta_clip_by_category": {c: mean(v) for c, v in sorted(by_category.items())},
            "fid": s.get("generation_fid"),
            "settings": {k: s.get(k) for k in ("recipe", "text_quant", "cfg_truncate_last", "cfg_truncate_head",
                                               "skip_blocks", "diffusion_steps", "mps_experiment")},
        }

    base_s = results[args.baseline]["median_s"]
    lines = ["| Configuration | Pipeline storage | Median s/image | p95 s/image | Peak live / driver GiB | Mean CLIP "
             "| Paired ΔCLIP [95% CI] | FID | Worst category |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, r in results.items():
        speed = "" if name == args.baseline else f" ({(r['median_s'] / base_s - 1) * 100:+.0f}%)"
        ci = "—" if r["delta_clip_ci95"] is None else \
            f"{r['delta_clip']:+.4f} [{r['delta_clip_ci95'][0]:+.4f}, {r['delta_clip_ci95'][1]:+.4f}]"
        worst = "—" if name == args.baseline else "%s %+.3f" % min(r["delta_clip_by_category"].items(),
                                                                     key=lambda kv: kv[1])
        live = "—" if r["max_peak_live_gib"] is None else f"{r['max_peak_live_gib']:.2f}"
        fid = "—" if r["fid"] is None else f"{r['fid']:.1f}"
        lines.append(f"| {name} | {r['pipeline_storage_mib']:,.0f} MiB | {r['median_s']:.2f}{speed} | "
                     f"{r['p95_s']:.2f} | {live} / {r['max_peak_driver_gib']:.1f} | {r['mean_clip']:.4f} | {ci} | {fid} | {worst} |")
    table = "\n".join(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text(table + "\n")
    args.output.with_suffix(".json").write_text(json.dumps(results, indent=1))
    print(table)
    return 0


def base_text_mib(runs) -> float:
    """FP16 text-encoder size when a run did not quantize it (from any run that reports it)."""
    for run in runs.values():
        if run["text"].get("params"):
            return run["text"]["params"] * 2 / 2**20
    return 0.0


if __name__ == "__main__":
    raise SystemExit(main())
