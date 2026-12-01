"""Evaluate pruning/quantization recipes on a fixed prompt set (default: MJHQ dev20).

For each recipe: load a fresh HART model, compress it, warm up once, generate
every prompt at batch 1 with its manifest seed, time each generation, save PNGs,
and compare each image with the dense baseline's image for the same prompt.

    python -m evaluation.compression_eval --output-dir runs/compress-dev20 \
        --calibration checkpoints/calibration/calib20.pt \
        --recipes dense "ffn=0.25" "w=4,g=128" "ffn=0.25,w=4,g=128"

Memory on 16 GB Macs. By default every prompt is encoded up front, the ~3 GB
Qwen text encoder is then freed, and each layer's attention cache is released
after its last use (--release-final-kv). Neither changes the generated pixels.
Text-encoding time is still measured per prompt and included in
end_to_end_seconds. Use --keep-text-encoder --no-release-final-kv to reproduce
the original memory behaviour.

``dense`` must come first (or pass --baseline-dir) so later recipes have reference
images. Results are appended to <output-dir>/summary.csv; per-recipe detail goes
to <output-dir>/<recipe>/results.json. Use the eval100 set only for final numbers.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import subprocess
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from evaluation.quality import prepare_references, save_quality_image, score_images
from evaluation.runner import (image_to_uint8, load_models, mps_memory, resolve_device,
                               sampled_driver_memory, set_seed, synchronize)
from hart.compression import compress_model, load_calibration, parse_recipe, recipe_needs_calibration
from hart.utils import encode_prompts, llm_system_prompt


def slug(recipe: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", recipe).strip("_") or "dense"


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def swap_used_mib() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    try:
        return float(out.split("used = ")[1].split("M")[0])
    except (IndexError, ValueError):
        return float("nan")


@torch.inference_mode()
def encode(text_model, tokenizer, prompt: str, device, dtype, max_token_length: int):
    """Same text path as evaluation.runner.generate, timed with MPS synchronization."""
    with torch.autocast(device_type=device.type, enabled=dtype == torch.float16, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        _, mask, position_ids, context = encode_prompts(
            [prompt], text_model, tokenizer, max_token_length, llm_system_prompt, True)
        synchronize(device)
    return (mask, position_ids, context.to(dtype)), perf_counter() - started


@torch.inference_mode()
def generate_from_context(model, encoded, seed: int, device, dtype, cfg: float):
    """Same image path as evaluation.runner.generate (seeded identically)."""
    mask, position_ids, context = encoded
    set_seed(seed)
    with torch.autocast(device_type=device.type, enabled=dtype == torch.float16, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        images = model.autoregressive_infer_cfg(
            B=context.size(0), label_B=context, cfg=cfg, g_seed=seed, more_smooth=False,
            context_position_ids=position_ids, context_mask=mask)
        synchronize(device)
    return images, perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/mjhq-dev20.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--recipes", nargs="+", required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, help="dense images from an earlier run (default: <output-dir>/dense)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--release-final-kv", action=argparse.BooleanOptionalAction, default=True,
                        help="free each layer's attention cache after its last use [on]")
    parser.add_argument("--keep-text-encoder", action="store_true",
                        help="keep Qwen resident instead of pre-encoding prompts and freeing it")
    parser.add_argument("--clip", action="store_true", help="score mean CLIP image/prompt cosine on CPU")
    parser.add_argument("--fid", action="store_true", help="score clean-FID against --reference-dir on CPU")
    parser.add_argument("--clip-model", default="checkpoints/clip-vit-base-patch32")
    parser.add_argument("--reference-dir", type=Path, default=Path("samples/mjhq-reference"))
    args = parser.parse_args()

    records = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]
    for spec in args.recipes:
        parse_recipe(spec)  # fail fast on typos
    calibration = load_calibration(args.calibration) if args.calibration else None
    baseline_dir = args.baseline_dir or args.output_dir / "dense"
    device = resolve_device("mps")
    dtype = torch.float16
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.csv"
    warmup_records = [records[i % len(records)] for i in range(args.warmup)]
    references = None
    if args.fid:
        references = args.output_dir / "references"
        if not references.exists():
            prepare_references(records, args.reference_dir, references)

    for spec in args.recipes:
        recipe = parse_recipe(spec)
        if recipe_needs_calibration(recipe) and calibration is None:
            raise SystemExit(f"recipe {spec!r} needs --calibration")
        out = args.output_dir / slug(spec)
        out.mkdir(parents=True, exist_ok=True)
        quality_dir = out / "quality"
        quality_dir.mkdir(exist_ok=True)
        print(f"=== {spec} -> {out}", flush=True)

        model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, False)
        model.release_final_kv = args.release_final_kv

        encoded: dict[str, tuple] = {}
        if not args.keep_text_encoder:
            for record in [*warmup_records, *records]:
                encoded[record["id"]] = encode(text_model, tokenizer, record["prompt"], device, dtype, args.max_token_length)
            del text_model
            text_model = None
            gc.collect()
            torch.mps.empty_cache()

        report = compress_model(model, recipe, calibration)
        gc.collect()
        torch.mps.empty_cache()

        def run(record):
            if args.keep_text_encoder:
                context, text_seconds = encode(text_model, tokenizer, record["prompt"], device, dtype, args.max_token_length)
            else:
                context, text_seconds = encoded[record["id"]]
            image, generation_seconds = generate_from_context(model, context, int(record["seed"]), device, dtype, args.cfg)
            return image, {"text_encoding_seconds": text_seconds, "generation_seconds": generation_seconds,
                           "end_to_end_seconds": text_seconds + generation_seconds}

        for record in warmup_records:
            run(record)

        rows = []
        for index, record in enumerate(records):
            with sampled_driver_memory(model) as peaks:
                image, timings = run(record)
            pixels = image_to_uint8(image[0])
            save_quality_image(image[0], quality_dir / f"{index:05d}.png")  # scorer's uint8 convention
            del image
            path = out / f"{record['id']}.png"
            Image.fromarray(pixels).save(path)
            row = {"id": record["id"], "category": record.get("category", ""), **timings,
                   "finite": True, "peak_driver_gib": max(peaks.values()) / 2**30, "swap_used_mib": swap_used_mib()}
            reference = baseline_dir / f"{record['id']}.png"
            if reference.exists() and reference.resolve() != path.resolve():
                ref = np.asarray(Image.open(reference).convert("RGB"))
                row["psnr_vs_dense"] = psnr(pixels, ref)
                row["identical_to_dense"] = bool(np.array_equal(pixels, ref))
            rows.append(row)
            print(f"  {record['id'][:10]} {timings['end_to_end_seconds']:6.2f}s  peak {row['peak_driver_gib']:.2f} GiB"
                  f"  swap {row['swap_used_mib']:.0f} MiB"
                  + (f"  PSNR {row['psnr_vs_dense']:.1f} dB" if "psnr_vs_dense" in row else ""), flush=True)

        latencies = [r["end_to_end_seconds"] for r in rows]
        psnrs = [r["psnr_vs_dense"] for r in rows if "psnr_vs_dense" in r and np.isfinite(r["psnr_vs_dense"])]
        summary = {
            "recipe": spec,
            "prompts": len(rows),
            "release_final_kv": args.release_final_kv,
            "text_encoder_freed": not args.keep_text_encoder,
            "median_end_to_end_s": median(latencies),
            "median_generation_s": median(r["generation_seconds"] for r in rows),
            "max_peak_driver_gib": max(r["peak_driver_gib"] for r in rows),
            "max_swap_used_mib": max(r["swap_used_mib"] for r in rows),
            "mean_psnr_vs_dense_db": mean(psnrs) if psnrs else None,
            "dense_storage_mib": report["size"]["dense_storage_mib"],
            "sparse_storage_mib": report["size"]["sparse_storage_mib"],
            "ffn_hidden_mean": mean(report["ffn_hidden"]),
            "driver_mib_after_run": (mps_memory() or {}).get("driver_allocated_bytes", 0) / 2**20,
        }
        del model, text_model, tokenizer, encoded
        gc.collect()
        torch.mps.empty_cache()
        if args.clip or args.fid:
            quality = score_images(records, quality_dir, args.clip_model if args.clip else None, references)
            summary["mean_clip_cosine"] = quality.get("mean_clip_cosine")
            summary["generation_fid"] = quality.get("generation_fid")
            report["quality"] = quality

        (out / "results.json").write_text(json.dumps({"summary": summary, "report": report, "rows": rows}, indent=2, default=str))
        new_file = not summary_path.exists()
        with summary_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary))
            if new_file:
                writer.writeheader()
            writer.writerow(summary)
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
