"""Evaluate HART runtime, compression and generation experiments on Apple Silicon."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import platform
import subprocess
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from evaluation.mjhq_subset import balanced_mjhq_records
from evaluation.dataset.inference import encode, generate_from_context, sampled_live_memory, swap_used_mib
from evaluation.dataset.options import parse_args, runtime_options
from evaluation.dataset.comparison import (check_rows, compare, indexed_rows, load_reference,
                                           measurement_differences, measurement_settings)
from evaluation.run_smoke import read_jsonl
from hart.utils.profiling import profile_events, reset_profile_events, set_profile_enabled
from evaluation.quality import prepare_references, save_quality_image, score_images
from evaluation.runner import (image_to_uint8, load_models, mps_memory, mps_stage_timer, resolve_device,
                               sampled_driver_memory, synchronize)
from hart.compression.speed import install_block_skip, install_guidance_truncation
from hart.compression import compress_model, load_calibration, parse_recipe
from hart.utils import encode_prompts


def psnr(a: np.ndarray, b: np.ndarray) -> float | None:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return None if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def select_records(args):
    if args.dataset_dir:
        records = balanced_mjhq_records(args.dataset_dir, args.per_category or 2)
    else:
        records = read_jsonl(args.prompts)
    if args.limit:
        records = records[: args.limit]
    ids = [r["id"] for r in records]
    if not records or any(
        not isinstance(i, str) or not i or Path(i).name != i or i in (".", "..") for i in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("Prompt IDs must be unique, nonempty filenames")
    return records


def describe_run(args):
    configuration = dict(vars(args), precision="float16", use_ema=False,
                         torch_version=str(torch.__version__), macos=platform.mac_ver()[0],
                         device=torch.backends.mps.get_name(), git_revision=subprocess.run(
                             ["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
    configuration["git_dirty"] = bool(subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    if args.calibration:
        with args.calibration.open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
            configuration["calibration_sha256"] = digest.hexdigest()
    return configuration


def spatial_transformer_macs(model, ffn_widths, skipped_blocks, skip_from_pn, cfg_truncate_last):
    """Dense-equivalent MACs per image for HART spatial attention and gated FFNs."""
    width = model.C
    keys = model.context_token
    macs = 0
    for scale, side in enumerate(model.patch_nums[1:], start=1):
        tokens = side ** 2
        keys += tokens
        branches = 1 if scale >= len(model.patch_nums) - cfg_truncate_last else 2
        for block, ffn_width in enumerate(ffn_widths):
            if block in skipped_blocks and side >= skip_from_pn:
                continue
            projections = 4 * tokens * width ** 2
            attention = 2 * tokens * keys * width
            gated_ffn = 3 * tokens * width * ffn_width
            macs += branches * (projections + attention + gated_ffn)
    return macs


def prepare_models(args, device, dtype):
    """Load the models and configure shared generation paths before encoding prompts."""
    options = runtime_options(args)
    model, text_model, tokenizer = load_models(
        args.model_path, args.text_model_path, device, dtype, False, optimized=args.generation_only_load,
        stream_text_weights=args.stream_text_weights, defer_text_streaming=bool(args.text_quant))
    model.release_final_kv = True
    if args.mps_experiment != "baseline" or args.fused_rmsnorm:
        from hart.sampling import configure_mps_model
        configure_mps_model(model, dtype, args.mps_experiment, fused_rmsnorm=args.fused_rmsnorm,
                            release_final_kv=True)

    # Mapped weights have no registered parameters. Count their CPU tensors once.
    text_params = sum(p.numel() for p in text_model.parameters()) + sum(
        module._mapped_weight.numel() for module in text_model.modules() if hasattr(module, "_mapped_weight"))
    text_report = {"storage_mib": text_params * 2 / 2**20, "params": text_params}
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
    skipped_blocks = [int(i) for i in args.skip_blocks.split(",") if i.strip()]
    inference = None
    text_encoder = encode_prompts
    request_context = nullcontext
    if any(asdict(options).values()) or args.stream_text_weights or args.generation_only_load:
        from evaluation.experiments.optimized import OptimizedInference
        from evaluation.experiments.optimized.generation_memory import stream_compressed_text_model

        if args.text_quant and args.stream_text_weights:
            stream_compressed_text_model(text_model)
        skipped = skipped_blocks if args.skip_from_pn <= model.patch_nums[-1] else []
        inference = OptimizedInference((model, text_model, tokenizer), skipped_final_blocks=skipped, options=options,
                                       cache_text_stage=(args.cfg_truncate_last < len(model.patch_nums) and
                                                         not (skipped and args.skip_from_pn <= 1)))
        text_encoder = inference.encode
        request_context = inference.enabled

    return model, text_model, tokenizer, text_report, inference, text_encoder, request_context, skipped_blocks


def main(argv) -> int:
    args = parse_args(argv)
    records = select_records(args)
    reference = load_reference(args.compare_to) if args.compare_to else None
    if reference:
        requested = [dict(r, seed=int(r["seed"]) + args.seed_offset) for r in records]
        check_rows(indexed_rows(requested), indexed_rows(reference[1]["rows"]))
    calibration = load_calibration(args.calibration) if args.calibration else None
    baseline_dir = args.baseline_dir or args.output_dir / "dense"
    device = resolve_device("mps")
    dtype = torch.float16
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError(f"Choose an empty output directory: {args.output_dir}")
    # Exclusive create also prevents concurrent writers from using an empty directory.
    with (args.output_dir / "manifest.jsonl").open("x") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    configuration = describe_run(args)
    summary_path = args.output_dir / "summary.csv"
    warmup_records = [records[i % len(records)] for i in range(args.warmup)]
    references = None
    if args.fid:
        references = args.output_dir / "references"
        if not references.exists():
            prepare_references(records, args.reference_dir, references)

    out = args.output_dir
    quality_dir = out / "quality"
    quality_dir.mkdir(exist_ok=True)
    print(f"=== {args.hart_recipe} -> {out}", flush=True)

    (model, text_model, tokenizer, text_report, inference, text_encoder,
     request_context, skipped_blocks) = prepare_models(args, device, dtype)

    encoded: dict[str, tuple] = {}
    for record in [*warmup_records, *records]:
        encoded[record["id"]] = encode(text_model, tokenizer, record["prompt"], device, dtype,
                                       args.max_token_length, text_encoder)
    if inference is not None:
        inference.release_text_encoder()
    del text_model, text_encoder
    gc.collect()
    torch.mps.empty_cache()

    report = compress_model(model, parse_recipe(args.hart_recipe), calibration)
    guidance = install_guidance_truncation(model, args.cfg_truncate_last, args.cfg_truncate_head)
    skipper = install_block_skip(model, args.skip_blocks, args.skip_from_pn)
    gc.collect()
    torch.mps.empty_cache()

    def run(record, timer=None):
        context, text_seconds = encoded[record["id"]]
        with request_context():
            image, generation_seconds = generate_from_context(model, context, int(record["seed"]) + args.seed_offset, device, dtype, args.cfg, timer)
        return image, {"text_encoding_seconds": text_seconds, "generation_seconds": generation_seconds}

    for record in warmup_records:
        run(record)

    rows = []
    for index, record in enumerate(records):
        with sampled_driver_memory(model) as peaks, sampled_live_memory(model) as live:
            stage_seconds = {}
            timer = mps_stage_timer(stage_seconds) if args.profile else None
            reset_profile_events()
            set_profile_enabled(args.profile)
            synchronize(device)
            started = perf_counter()
            try:
                image, timings = run(record, timer)
            finally:
                set_profile_enabled(False)
            synchronize(device)
            elapsed = perf_counter() - started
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
        if args.profile:
            row.update(stage_seconds=stage_seconds, fallback_events=profile_events())
        row["prompt"] = record["prompt"]
        dense_image = baseline_dir / f"{record['id']}.png"
        similarity = ""
        if dense_image.exists() and dense_image.resolve() != path.resolve():
            with Image.open(dense_image) as baseline:
                score = psnr(pixels, np.asarray(baseline.convert("RGB")))
            row.update(psnr_vs_dense=score, identical_to_dense=score is None)
            similarity = "  identical pixels" if score is None else f"  PSNR {score:.1f} dB"
        rows.append(row)
        gc.collect()
        torch.mps.empty_cache()
        row["driver_mib_after_clear"] = (mps_memory() or {}).get("driver_allocated_bytes", 0) / 2**20
        print(f"  {record['id'][:10]} {timings['end_to_end_seconds']:6.2f}s  peak live {row['peak_live_gib']:.2f} / driver {row['peak_driver_gib']:.2f} GiB"
              f"  swap {row['swap_used_mib']:.0f} MiB{similarity}", flush=True)

    latencies = [r["end_to_end_seconds"] for r in rows]
    psnrs = [r["psnr_vs_dense"] for r in rows if r.get("psnr_vs_dense") is not None]
    pipeline_mib = report["size"]["dense_storage_mib"] + text_report["storage_mib"]
    # HART keeps its VAE outside the registered module tree used by model_size.
    vae_mib = sum(p.numel() * p.element_size() for p in model.vae_proxy[0].parameters()) / 2**20
    summary = {
        "recipe": args.hart_recipe,
        "optimized": args.optimized,
        "empty_cache_between_images": True,
        "text_quant": args.text_quant or "fp16",
        "text_storage_mib": text_report.get("storage_mib"),
        "cfg_truncate_last": args.cfg_truncate_last,
        "cfg_truncate_head": args.cfg_truncate_head,
        "seed_offset": args.seed_offset,
        "mps_experiment": args.mps_experiment + ("+fused-rmsnorm" if args.fused_rmsnorm else ""),
        "skip_blocks": f"{args.skip_blocks}@pn>={args.skip_from_pn}" if args.skip_blocks else "off",
        "diffusion_steps": args.diffusion_steps or "default",
        "prompts": len(rows),
        "release_final_kv": True,
        "text_encoder_freed": True,
        "median_end_to_end_s": median(latencies),
        "p95_end_to_end_s": float(np.percentile(latencies, 95, method="inverted_cdf")),
        "images_per_second": len(latencies) / sum(latencies),
        "pipeline_storage_mib": pipeline_mib,
        "total_weight_storage_mib": pipeline_mib + vae_mib,
        "spatial_transformer_macs_per_image": spatial_transformer_macs(
            model, report["ffn_hidden"], skipped_blocks, args.skip_from_pn, args.cfg_truncate_last),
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
    guidance.remove()
    skipper.remove()
    del model, tokenizer, encoded, request_context, inference, guidance, skipper
    gc.collect()
    torch.mps.empty_cache()
    if args.clip or args.fid:
        quality = score_images(records, quality_dir, args.clip_model if args.clip else None, references)
        summary["mean_clip_cosine"] = quality.get("mean_clip_cosine")
        summary["generation_fid"] = quality.get("generation_fid")
        report["quality"] = quality

    report["end_to_end_scope"] = "preencoded_text_plus_synchronized_request"
    report["text_encoder"] = text_report
    data = dict(configuration=configuration, summary=summary, report=report, rows=rows)
    if reference:
        differences = measurement_differences(measurement_settings(data), measurement_settings(reference[1]))
        paired = compare(out, data, *reference, differences)
        (out / "comparison.json").write_text(json.dumps(paired, indent=2))
        print(json.dumps(paired, indent=2))
    temporary = out / "results.json.tmp"
    temporary.write_text(json.dumps(data, indent=2, default=str))
    temporary.replace(out / "results.json")
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0
