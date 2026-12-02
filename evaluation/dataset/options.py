"""Resolve dataset evaluation flags into one reproducible configuration."""
import argparse
import os
from dataclasses import fields
from pathlib import Path

from evaluation.experiments.optimized import RuntimeOptions
from hart.compression import parse_recipe, recipe_needs_calibration
from hart.compression.text_encoder import parse_text_spec


FAST = dict(cfg_truncate_last=3, cfg_truncate_head=True, skip_blocks="19,20,21,23",
            skip_from_pn=36, diffusion_steps=4, fused_rope=True, fused_rmsnorm=True)
PRESETS = {
    "dense": {},
    "fast": FAST,
    "fast-small": dict(FAST, hart_recipe="w=4,g=64,awq_clip=1", text_quant="w=4,g=128,awq=1,clip=1,emb=1"),
    "smallest": dict(hart_recipe="w=4,g=128,awq_clip=1", text_quant="w=3,g=128,awq=1,clip=1,emb=1",
                     cfg_truncate_last=3, cfg_truncate_head=True),
}
RUNTIME_FLAGS = {
    "fused_rope": "Fuse rotary position embeddings on Metal",
    "fused_rmsnorm": "Fuse the RMSNorm tail on Metal",
    "late_attention": "Skip exact-zero probability tiles on supported late grids",
    "cache_conditioning": "Cache the Qwen system prefix and HART unconditional text stage",
    "optimize_diffusion": "Reuse timestep and conditioning work in residual denoising",
    "optimize_vae": "Fuse high-resolution VAE decoder operations",
    "optimize_generation": "Optimize area resize, sampling, scale embeddings and posterior updates",
    "stream_text_weights": "Stream Qwen embeddings and MLP matrices from CPU",
    "compact_kv": "Fuse rotary and late KV append where supported",
    "park_kv": "Park eligible late attention caches on CPU between grids",
    "generation_only_load": "Omit the training mask and VAE encoder and release scale logits",
}


def parse_args(argv, *, legacy=False):
    parser = argparse.ArgumentParser(description="Evaluate one HART experiment on a fixed manifest. "
                                     "Use the benchmark subcommand for repeated trials or larger batches.",
                                     allow_abbrev=False)
    workload = parser.add_argument_group("workload")
    sources = workload.add_mutually_exclusive_group()
    sources.add_argument("--prompts", type=Path)
    sources.add_argument("--dataset-dir", type=Path, help="Read meta_data.json or download the metadata once")
    workload.add_argument("--per-category", type=int, help="Examples per category when selecting from MJHQ")
    workload.add_argument("--limit", type=int, default=0, help="First N manifest rows for a smoke run")
    workload.add_argument("--batch-size", type=int, choices=[1], default=1)
    workload.add_argument("--warmup", type=int, default=1)
    workload.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    workload.add_argument("--text-model-path", default="checkpoints/Qwen2-VL-1.5B-Instruct")
    workload.add_argument("--seed-offset", type=int, default=0)
    workload.add_argument("--max-token-length", type=int, default=300)

    compression = parser.add_argument_group("weight compression and pruning")
    compression.add_argument("--preset", choices=PRESETS, default="dense")
    if legacy:
        compression.add_argument("--recipes", nargs="+", help="Historical multi-recipe sweep")
    else:
        compression.add_argument("--hart-recipe", help="HART quantization and pruning, e.g. w=4,g=64,awq_clip=1")
    compression.add_argument("--text-quant", help="Qwen quantization, e.g. w=4,g=128,awq=1,clip=1,emb=1")
    compression.add_argument("--calibration", type=Path)
    compression.add_argument("--text-calibration", type=Path, default=Path("evaluation/prompts/calib20.jsonl"))

    sampling = parser.add_argument_group("generation")
    sampling.add_argument("--cfg", type=float, default=4.5)
    sampling.add_argument("--cfg-truncate-last", type=int, default=0)
    sampling.add_argument("--cfg-truncate-head", action=argparse.BooleanOptionalAction)
    sampling.add_argument("--skip-blocks", default="")
    sampling.add_argument("--skip-from-pn", type=int, default=0)
    sampling.add_argument("--diffusion-steps", type=int, default=0, help="0 uses the checkpoint default")

    runtime = parser.add_argument_group("MPS runtime and memory")
    modes = runtime.add_mutually_exclusive_group()
    modes.add_argument("--base", action="store_true", help="Start with the standard runtime (default)")
    modes.add_argument("--optimized", action="store_true", help="Enable all runtime techniques before individual overrides")
    runtime.add_argument("--mps-experiment", choices=("baseline", "resize", "cache", "both", "fused-rope",
                         "fused-silu", "fused-rope-silu", "reuse-rope", "reuse-rope-silu"), default="baseline")
    for name, help_text in RUNTIME_FLAGS.items():
        runtime.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, help=help_text)
    runtime.add_argument("--keep-text-encoder", action=argparse.BooleanOptionalAction, default=False)
    runtime.add_argument("--release-final-kv", action=argparse.BooleanOptionalAction, default=True)
    runtime.add_argument("--empty-cache-between-images", action=argparse.BooleanOptionalAction, default=True)

    results = parser.add_argument_group("measurement and output")
    results.add_argument("--output-dir", required=True, type=Path)
    results.add_argument("--clip", action="store_true")
    results.add_argument("--fid", action="store_true")
    results.add_argument("--profile", action="store_true", help="Time stages inside each measured generation")
    results.add_argument("--clip-model", default="checkpoints/clip-vit-base-patch32")
    results.add_argument("--reference-dir", type=Path, default=Path("samples/mjhq-reference"))
    results.add_argument("--baseline-dir", type=Path, help="Legacy dense image directory for PSNR")
    results.add_argument("--compare-to", type=Path, help="Existing result directory or results.json for paired comparison")

    # Apply bundle defaults before parsing explicit flags so overrides are order independent.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--preset", choices=PRESETS, default="dense")
    selector.add_argument("--optimized", action="store_true")
    selected, _ = selector.parse_known_args(argv)
    defaults = dict.fromkeys(RUNTIME_FLAGS, selected.optimized)
    defaults.update(hart_recipe="dense", text_quant="", cfg_truncate_head=False)
    defaults.update(PRESETS[selected.preset])
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if legacy and not args.recipes and not any(v == "--preset" or v.startswith("--preset=") for v in argv):
        parser.error("Select --recipes or --preset")
    if not legacy or not args.recipes:
        args.recipes = [args.hart_recipe]
    if args.per_category is not None and (args.dataset_dir is None or args.per_category < 1):
        parser.error("--per-category requires --dataset-dir and a positive count")
    if args.prompts is None and args.dataset_dir is None:
        args.prompts = Path("evaluation/prompts/mjhq-dev20.jsonl")
    if args.limit < 0 or args.warmup < 0 or args.max_token_length <= 0:
        parser.error("Invalid prompt limit, warmup count or maximum token length")
    try:
        recipes = [parse_recipe(s) for s in args.recipes]
        parse_text_spec(args.text_quant)
        skipped = [int(i) for i in args.skip_blocks.split(",") if i.strip()]
    except ValueError as exc:
        parser.error(str(exc))
    if any(not 0 <= i < 24 for i in skipped) or len(set(skipped)) != len(skipped):
        parser.error("--skip-blocks requires unique block indices from 0 through 23")
    if not 0 <= args.cfg_truncate_last <= 14 or (args.cfg_truncate_head and not args.cfg_truncate_last):
        parser.error("Invalid guidance truncation schedule")
    if args.diffusion_steps < 0 or args.skip_from_pn < 0:
        parser.error("Diffusion steps and skip grid must be nonnegative")
    if any(recipe_needs_calibration(r) for r in recipes) and args.calibration is None:
        args.calibration = Path("checkpoints/calibration/calib20.pt")
    if args.calibration and not args.calibration.is_file():
        parser.error(f"Missing calibration statistics: {args.calibration}. Pass --calibration PATH.")
    if args.mps_experiment == "baseline" and args.fused_rope:
        args.mps_experiment = "fused-rope"
    elif args.mps_experiment != "baseline":
        provides_rope = "rope" in args.mps_experiment
        if (args.fused_rope and not provides_rope) or ("--no-fused-rope" in argv and provides_rope):
            parser.error("Conflicting rotary and --mps-experiment settings")
        args.fused_rope = provides_rope
    if args.compact_kv and not args.fused_rope:
        if "--no-fused-rope" in argv and "--compact-kv" not in argv:
            args.compact_kv = False
        elif "--no-fused-rope" in argv or args.mps_experiment != "baseline":
            parser.error("Compact KV requires fused rotary")
        else:
            args.mps_experiment, args.fused_rope = "fused-rope", True
    if args.mps_experiment in ("cache", "both") and (args.cfg_truncate_last or args.park_kv or args.compact_kv):
        parser.error("Static KV cache is incompatible with guidance truncation or compact/parked KV")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").lower() not in ("", "0", "false"):
        parser.error("Unset PYTORCH_ENABLE_MPS_FALLBACK for MPS evaluation")
    return args


def runtime_options(args):
    return RuntimeOptions(**{f.name: getattr(args, f.name) for f in fields(RuntimeOptions)})
