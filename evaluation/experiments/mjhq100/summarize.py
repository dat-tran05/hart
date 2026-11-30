import csv
import os
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median
from PIL import Image, ImageChops

root = Path(
    os.environ.get("HART_BLOCK_OUTPUT", "evaluation-results/mjhq100-b1-blocks")
).resolve()
manifest = Path("evaluation/prompts/mjhq-eval100.jsonl")
references = Path(
    os.environ.get("MJHQ_REFERENCE_DIR", "samples/mjhq-eval100-inputs/references")
)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


rows = lines(manifest)
ids = [r["id"] for r in rows]
assert (
    len(set(ids)) == len(rows) == 100
    and list(Counter(r["category"] for r in rows).values()) == [10] * 10
)
assert {p.stem for p in references.glob("*.jpg")} == set(ids)
for earlier_manifest in [
    "evaluation/prompts/mjhq-dev20.jsonl",
    "samples/morning-exact-02/held.jsonl",
]:
    if Path(earlier_manifest).is_file():
        assert not set(ids).intersection(r["id"] for r in lines(Path(earlier_manifest)))
stats, times, quality, trial_rows = {}, {}, {}, []
for mode in ("baseline", "finalist"):
    results = [read(root / "records" / f"{mode}-{i:05}.json") for i in range(100)]
    assert all(
        (r["id"], r["seed"], r["mode"], r["index"]) == (row["id"], row["seed"], mode, i)
        for i, (r, row) in enumerate(zip(results, rows))
    )
    quality[mode] = q = read(root / f"quality-{mode}.json")
    assert [x["id"] for x in q["clip_samples"]] == ids and q[
        "quality_sample_count"
    ] == 100
    times[mode] = t = [r["timings"]["end_to_end_seconds"] for r in results]
    stats[mode] = dict(
        median_s=median(t),
        p95_s=sorted(t)[94],
        aggregate_images_s=len(t) / sum(t),
        peak_metal_gib=max(r["peak_driver_bytes"] for r in results) / 2**30,
        clip=q["mean_clip_cosine"],
        fid100=q["generation_fid"],
    )
    for r in results:
        trial_rows.append(
            {
                k: r[k]
                for k in (
                    "mode",
                    "index",
                    "id",
                    "seed",
                    "category",
                    "peak_driver_bytes",
                )
            }
            | r["timings"]
        )
mismatch = []
replayed = 0
old = Path(
    "evaluation-results/mjhq100-b1-retry/matrix/quality/00-baseline-float16-no-ema-b1"
)
for i, key in enumerate(ids):
    fn = f"{i:05}.png"
    with Image.open(root / "baseline" / fn) as a, Image.open(
        root / "finalist" / fn
    ) as b:
        assert a.size == b.size == (1024, 1024) and a.mode == b.mode == "RGB"
        if ImageChops.difference(a, b).getbbox():
            mismatch.append(key)
        if (old / fn).exists():
            with Image.open(old / fn) as prev:
                assert ImageChops.difference(a, prev).getbbox() is None
                replayed += 1
assert len(trial_rows) == 200
with (root / "trials.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=trial_rows[0])
    writer.writeheader()
    writer.writerows(trial_rows)
b, o = stats.values()
paired = [x - y for x, y in zip(times["baseline"], times["finalist"])]
rand = random.Random(2091)
boot = sorted(median(rand.choices(paired, k=100)) for _ in range(10000))
condition = lines(root / "conditions.jsonl")
wall = (condition[-1]["time"] - condition[0]["time"]) / 60
log = (root / "progress.log").read_text()
assert log.splitlines()[-1] == "Complete"
out = dict(
    modes=stats,
    median_speedup=b["median_s"] / o["median_s"],
    median_latency_reduction_percent=100 * (1 - o["median_s"] / b["median_s"]),
    paired_median_s=median(paired),
    paired_bootstrap_ci95=[boot[249], boot[9749]],
    finalist_wins=sum(a > 0 for a in paired),
    mismatch_ids=mismatch,
    pixel_exact=100 - len(mismatch),
    prior_pngs_verified=replayed,
    wall_minutes=wall,
    resource_pauses=log.count("resource pause"),
    thermal_readings=dict(Counter(str(r["thermal"]) for r in condition)),
    memory_readings=dict(Counter(str(r["pressure"]) for r in condition)),
    ac_all=all(r["ac"] for r in condition),
)
(root / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
metrics = [
    ("Median latency", "median_s", ".3f", " s"),
    ("95th percentile latency", "p95_s", ".3f", " s"),
    ("Aggregate throughput", "aggregate_images_s", ".4f", " images/s"),
    ("Sampled peak Metal memory", "peak_metal_gib", ".3f", " GiB"),
    ("Mean CLIP cosine", "clip", ".5f", ""),
    ("Generation FID-100", "fid100", ".3f", ""),
]
table = ["| Metric | Baseline | Fused rotary + RMSNorm |", "|---|---:|---:|"]
for label, key, fmt, unit in metrics:
    table.append(f"| {label} | {b[key]:{fmt}}{unit} | {o[key]:{fmt}}{unit} |")
report = f"""# HART on the M3 Max · 100-prompt evaluation

The fused model produced pixel-identical 1024×1024 images on **{out['pixel_exact']}/100** seeded comparisons. Median latency was **{b['median_s']:.3f} s** for the baseline and **{o['median_s']:.3f} s** for the fused model ({out['median_speedup']:.3f}×).

{chr(10).join(table)}

The fused model finished faster on **{out['finalist_wins']}/100** prompts. The median paired saving was **{median(paired):.3f} s per image** (95% prompt-bootstrap interval {boot[249]:.3f} to {boot[9749]:.3f} s).

## How to read the numbers

- The run used 100 distinct MJHQ prompts, ten per category, disjoint from the previous development and held-out sets. Each model received the same prompt and seed. The benchmark used FP16, batch 1, the non-EMA checkpoint, and CFG 4.5.
- Each process handled up to ten prompts in one model configuration, with two untimed warmups per launch. Each ten-prompt group ran on both models. Model order alternated between groups. Model loading, cooldowns, PNG writes, and CPU scoring are outside the latency and throughput figures.
- Peak memory is the largest sampled Metal driver allocation during timed inference. CLIP is the mean image–prompt cosine. Clean-FID compares each entire 100-image set with the same 100 official references. The score describes this sample.
- Readings spanned {wall:.1f} minutes, including cooldowns and scoring. There were {out['resource_pauses']} resource-triggered pauses. The new baseline reproduced all {replayed} saved baseline images from the earlier attempt.

[Per-prompt timings and peak memory](trials.csv) · [Machine-readable summary](summary.json) · [Mac resource readings](conditions.jsonl) · [Prompt manifest]({os.path.relpath(manifest, root)})
"""
(root / "digest.md").write_text(report)
print(json.dumps(out, indent=2))
