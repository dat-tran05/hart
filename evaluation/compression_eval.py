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
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event, Thread
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from evaluation.quality import prepare_references, save_quality_image, score_images
from evaluation.runner import (image_to_uint8, load_models, mps_memory, resolve_device,
                               sampled_driver_memory, set_seed, synchronize)
from hart.compression.speed import install_block_skip, install_guidance_truncation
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
@contextmanager
def sampled_live_memory(model, interval: float = 0.005):
    """Peak bytes held by live tensors (``torch.mps.current_allocated_memory()``) during the block.

    The MPS counterpart of ``torch.cuda.max_memory_allocated()`` (Lab 1), which MPS does not
    provide: it excludes the allocator's cache of freed blocks, which the driver number includes.
    Read every ``interval`` seconds and after every transformer block and VAE decoder block, so
    a short spike inside one block can still be missed and the value is a lower bound.
    """
    peak = {"bytes": torch.mps.current_allocated_memory()}
    stop = Event()

    def sample(*_):
        peak["bytes"] = max(peak["bytes"], torch.mps.current_allocated_memory())

    def poll():
        while not stop.wait(interval):
            sample()

    modules = list(model.blocks) + list(model.vae_proxy[0].decoder.modules())
    handles = [m.register_forward_hook(sample) for m in modules]
    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield peak
        sample()
    finally:
        stop.set()
        thread.join()
        for h in handles:
            h.remove()


@torch.inference_mode()
def encode(text_model, tokenizer, prompt: str, device, dtype, max_token_length: int, text_encoder=encode_prompts):
    """Same text path as evaluation.runner.generate, timed with MPS synchronization."""
    with torch.autocast(device_type=device.type, enabled=dtype == torch.float16, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        _, mask, position_ids, context = text_encoder(
            [prompt], text_model, tokenizer, max_token_length, llm_system_prompt, True)
        context = context.to(dtype)
        synchronize(device)
    return (mask, position_ids, context), perf_counter() - started


@torch.inference_mode()
def generate_from_context(model, encoded, seed: int, device, dtype, cfg: float, stage_timer=None):
    """Same image path as evaluation.runner.generate (seeded identically)."""
    extra = {"stage_timer": stage_timer} if stage_timer is not None else {}
    mask, position_ids, context = encoded
    set_seed(seed)
    with torch.autocast(device_type=device.type, enabled=dtype == torch.float16, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        images = model.autoregressive_infer_cfg(
            B=context.size(0), label_B=context, cfg=cfg, g_seed=seed, more_smooth=False,
            context_position_ids=position_ids, context_mask=mask, **extra)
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
    parser.add_argument("--empty-cache-between-images", action=argparse.BooleanOptionalAction, default=True,
                        help="gc.collect() + torch.mps.empty_cache() after every image, so cached "
                             "allocator blocks do not accumulate into swap over long runs [on]")
    parser.add_argument("--cfg-truncate-last", type=int, default=0, metavar="K",
                        help="run only the conditional half of the CFG batch at the last K scales "
                             "(no guidance there; hart.compression.speed) [0 = off]")
    parser.add_argument("--cfg-truncate-head", action="store_true",
                        help="with --cfg-truncate-last >= 1, also run the residual diffusion head on the "
                             "conditional half only (cfg = 1)")
    parser.add_argument("--text-quant", default="", metavar="SPEC",
                        help="quantize the Qwen text encoder, e.g. 'w=4,g=128,awq=1,clip=1,emb=0' "
                             "(hart.compression.text_encoder) [off]")
    parser.add_argument("--text-calibration", type=Path, default=Path("evaluation/prompts/calib20.jsonl"))
    parser.add_argument("--diffusion-steps", type=int, default=0, metavar="N",
                        help="residual diffusion head sampling steps (model default 8) [0 = default]")
    parser.add_argument("--skip-blocks", default="", metavar="I,J",
                        help="skip these transformer blocks (hart.compression.speed) [off]")
    parser.add_argument("--skip-from-pn", type=int, default=0,
                        help="skip them only at scales with patch size >= this (0 = all scales)")
    parser.add_argument("--mps-experiment", default="baseline",
                        help="opt-in Metal fusions from the Mac inference branch (sample_mps.configure_mps_model), "
                             "e.g. fused-rope; 'cache'/'both' are incompatible with the hooks here [baseline]")
    parser.add_argument("--optimized", action="store_true", help="use the full batch-one optimized MPS runtime with this recipe")
    parser.add_argument("--fused-rmsnorm", action="store_true", help="Mac branch fused RMSNorm tail")
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="add this to every manifest seed (to measure sampling noise) [0]")
    parser.add_argument("--keep-text-encoder", action="store_true",
                        help="keep Qwen resident instead of pre-encoding prompts and freeing it")
    parser.add_argument("--clip", action="store_true", help="score mean CLIP image/prompt cosine on CPU")
    parser.add_argument("--fid", action="store_true", help="score clean-FID against --reference-dir on CPU")
    parser.add_argument("--clip-model", default="checkpoints/clip-vit-base-patch32")
    parser.add_argument("--reference-dir", type=Path, default=Path("samples/mjhq-reference"))
    args = parser.parse_args()

    if args.optimized:
        if args.mps_experiment not in ("baseline", "fused-rope"):
            parser.error("--optimized provides its own MPS kernel configuration")
        args.mps_experiment = "fused-rope"
        args.fused_rmsnorm = True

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

        model, text_model, tokenizer = load_models(
            args.model_path, args.text_model_path, device, dtype, False, optimized=args.optimized,
            defer_text_streaming=bool(args.text_quant))
        model.release_final_kv = args.release_final_kv
        if args.mps_experiment != "baseline" or args.fused_rmsnorm:
            from sample_mps import configure_mps_model
            configure_mps_model(model, dtype, args.mps_experiment, fused_rmsnorm=args.fused_rmsnorm,
                                release_final_kv=args.release_final_kv)

        text_report = {"storage_mib": None}
        if args.text_quant:
            from hart.compression.text_encoder import parse_text_spec, quantize_text_encoder_
            calib_prompts = [json.loads(l)["prompt"] for l in args.text_calibration.read_text().splitlines() if l.strip()]
            text_report = quantize_text_encoder_(
                text_model, parse_text_spec(args.text_quant),
                lambda p: encode(text_model, tokenizer, p, device, dtype, args.max_token_length), calib_prompts)
            gc.collect()
            torch.mps.empty_cache()
            print(f"text encoder: {text_report}", flush=True)

        if args.diffusion_steps:
            from hart.modules.diffusion import create_diffusion
            model.diffloss.gen_diffusion = create_diffusion(timestep_respacing=str(args.diffusion_steps),
                                                            noise_schedule="cosine")
        inference = None
        text_encoder = encode_prompts
        request_context = nullcontext
        if args.optimized:
            from evaluation.experiments.optimized import OptimizedInference
            from evaluation.experiments.optimized.generation_memory import stream_compressed_text_model

            if args.text_quant:
                stream_compressed_text_model(text_model)
            skipped = ([int(i) for i in args.skip_blocks.split(",") if i.strip()]
                       if args.skip_from_pn <= model.patch_nums[-1] else [])
            inference = OptimizedInference((model, text_model, tokenizer), skipped_final_blocks=skipped)
            text_encoder = inference.encode
            request_context = inference.enabled

        encoded: dict[str, tuple] = {}
        if not args.keep_text_encoder:
            for record in [*warmup_records, *records]:
                encoded[record["id"]] = encode(text_model, tokenizer, record["prompt"], device, dtype, args.max_token_length, text_encoder)
            if inference is not None:
                inference.release_text_encoder()
                text_encoder = None
            del text_model
            text_model = None
            gc.collect()
            torch.mps.empty_cache()

        report = compress_model(model, recipe, calibration)
        guidance = install_guidance_truncation(model, args.cfg_truncate_last, args.cfg_truncate_head)
        skipper = install_block_skip(model, args.skip_blocks, args.skip_from_pn)
        gc.collect()
        torch.mps.empty_cache()

        def run(record):
            if args.keep_text_encoder:
                context, text_seconds = encode(text_model, tokenizer, record["prompt"], device, dtype, args.max_token_length, text_encoder)
            else:
                context, text_seconds = encoded[record["id"]]
            with request_context():
                image, generation_seconds = generate_from_context(model, context, int(record["seed"]) + args.seed_offset, device, dtype, args.cfg)
            return image, {"text_encoding_seconds": text_seconds, "generation_seconds": generation_seconds}

        for record in warmup_records:
            run(record)

        rows = []
        for index, record in enumerate(records):
            with sampled_driver_memory(model) as peaks, sampled_live_memory(model) as live:
                synchronize(device)
                started = perf_counter()
                image, timings = run(record)
                synchronize(device)
                elapsed = perf_counter() - started
                if not args.keep_text_encoder:
                    elapsed += timings["text_encoding_seconds"]
                timings["end_to_end_seconds"] = elapsed
            pixels = image_to_uint8(image[0])
            save_quality_image(image[0], quality_dir / f"{index:05d}.png")  # scorer's uint8 convention
            del image
            path = out / f"{record['id']}.png"
            Image.fromarray(pixels).save(path)
            row = {"id": record["id"], "category": record.get("category", ""),
                   "seed": int(record["seed"]) + args.seed_offset, **timings,
                   "finite": True, "peak_driver_gib": max(peaks.values()) / 2**30,
                   "peak_live_gib": live["bytes"] / 2**30, "swap_used_mib": swap_used_mib()}
            reference = baseline_dir / f"{record['id']}.png"
            if reference.exists() and reference.resolve() != path.resolve():
                ref = np.asarray(Image.open(reference).convert("RGB"))
                row["psnr_vs_dense"] = psnr(pixels, ref)
                row["identical_to_dense"] = bool(np.array_equal(pixels, ref))
            rows.append(row)
            if args.empty_cache_between_images:
                gc.collect()
                torch.mps.empty_cache()
                row["driver_mib_after_clear"] = (mps_memory() or {}).get("driver_allocated_bytes", 0) / 2**20
            print(f"  {record['id'][:10]} {timings['end_to_end_seconds']:6.2f}s  peak live {row['peak_live_gib']:.2f} / driver {row['peak_driver_gib']:.2f} GiB"
                  f"  swap {row['swap_used_mib']:.0f} MiB"
                  + (f"  PSNR {row['psnr_vs_dense']:.1f} dB" if "psnr_vs_dense" in row else ""), flush=True)

        latencies = [r["end_to_end_seconds"] for r in rows]
        psnrs = [r["psnr_vs_dense"] for r in rows if "psnr_vs_dense" in r and np.isfinite(r["psnr_vs_dense"])]
        summary = {
            "recipe": spec,
            "empty_cache_between_images": args.empty_cache_between_images,
            "text_quant": args.text_quant or "fp16",
            "text_storage_mib": text_report.get("storage_mib"),
            "cfg_truncate_last": args.cfg_truncate_last,
            "cfg_truncate_head": args.cfg_truncate_head,
            "seed_offset": args.seed_offset,
            "mps_experiment": args.mps_experiment + ("+fused-rmsnorm" if args.fused_rmsnorm else ""),
            "skip_blocks": f"{args.skip_blocks}@pn>={args.skip_from_pn}" if args.skip_blocks else "off",
            "diffusion_steps": args.diffusion_steps or "default",
            "prompts": len(rows),
            "release_final_kv": args.release_final_kv,
            "text_encoder_freed": not args.keep_text_encoder,
            "median_end_to_end_s": median(latencies),
            "median_generation_s": median(r["generation_seconds"] for r in rows),
            "max_peak_driver_gib": max(r["peak_driver_gib"] for r in rows),
            "max_peak_live_gib": max(r["peak_live_gib"] for r in rows),
            "max_swap_used_mib": max(r["swap_used_mib"] for r in rows),
            "mean_psnr_vs_dense_db": mean(psnrs) if psnrs else None,
            "dense_storage_mib": report["size"]["dense_storage_mib"],
            "sparse_storage_mib": report["size"]["sparse_storage_mib"],
            "ffn_hidden_mean": mean(report["ffn_hidden"]),
            "driver_mib_after_run": (mps_memory() or {}).get("driver_allocated_bytes", 0) / 2**20,
        }
        if inference is not None:
            report["optimized_runtime"] = inference.measurements()
            summary["optimized"] = True
        guidance.remove()
        skipper.remove()
        del model, text_model, tokenizer, encoded, request_context, text_encoder, inference, guidance, skipper
        gc.collect()
        torch.mps.empty_cache()
        if args.clip or args.fid:
            quality = score_images(records, quality_dir, args.clip_model if args.clip else None, references)
            summary["mean_clip_cosine"] = quality.get("mean_clip_cosine")
            summary["generation_fid"] = quality.get("generation_fid")
            report["quality"] = quality

        report["end_to_end_scope"] = ("synchronized_full_request" if args.keep_text_encoder
                                      else "preencoded_text_plus_synchronized_request")
        report["text_encoder"] = text_report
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
