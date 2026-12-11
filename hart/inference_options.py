"""Shared HART inference switches, recipe defaults and local model paths."""
import argparse
import os
from pathlib import Path


W4A16 = dict(hart_recipe="w=4,g=64,awq_clip=1", text_quant="w=4,g=128,awq=1,clip=1,emb=1")
REDUCED_SAMPLING = dict(cfg_truncate_last=3, cfg_truncate_head=True, skip_blocks="19,20,21,23",
                        skip_from_pn=36, diffusion_steps=4)
# Historical presets included the two Metal fusions independently of --optimized.
FAST = dict(REDUCED_SAMPLING, fused_rope=True, fused_rmsnorm=True)
PRESETS = {
    "dense": {},
    "fast": FAST,
    "fast-small": dict(FAST, **W4A16),
    "smallest": dict(hart_recipe="w=4,g=128,awq_clip=1", text_quant="w=3,g=128,awq=1,clip=1,emb=1",
                     cfg_truncate_last=3, cfg_truncate_head=True),
}
TEXT_CALIBRATION = Path(__file__).resolve().parents[1] / "evaluation/prompts/calib20.jsonl"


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


def add_recipe_arguments(parser, *, runtime_group=None, mac_defaults=False, presets=PRESETS):
    parser.add_argument("--preset", choices=presets, default="fast-small" if mac_defaults else "dense",
                        help="Legacy combination of weight, sampling and runtime settings")
    (runtime_group or parser).add_argument("--optimized", action="store_true", default=mac_defaults,
                                          help="Enable the optimized Metal runtime")
    parser.add_argument("--w4a16", action="store_true", help="Apply the HART and Qwen W4 weight recipes with FP16 inference")
    parser.add_argument("--reduced-sampling", action="store_true",
                        help="Use four diffusion steps, truncate late guidance and skip four late blocks")


def add_asset_arguments(parser):
    parser.add_argument("--models-dir", "--checkpoints", type=Path,
                        help="Folder containing model weights (default: HART_MODELS_DIR or ./checkpoints)")
    parser.add_argument("--calibration", type=Path, help="Override the HART calibration statistics file")


def recipe_defaults(args):
    settings = dict.fromkeys(RUNTIME_FLAGS, args.optimized)
    settings.update(hart_recipe="dense", text_quant="", cfg_truncate_head=False, cfg_truncate_last=0,
                    skip_blocks="", skip_from_pn=0, diffusion_steps=0)
    settings.update(PRESETS[args.preset])
    if args.w4a16:
        settings.update(W4A16)
    if args.reduced_sampling:
        settings.update(REDUCED_SAMPLING)
    return settings


def resolve_assets(args, device, hart_recipe):
    configured = args.models_dir or os.environ.get("HART_MODELS_DIR")
    root = Path(configured or "checkpoints").expanduser()
    legacy_cuda = device == "cuda" and not configured and not (root / "hart-0.7b-1024px/llm").is_dir()
    args.models_dir = root
    if not args.model_path:
        args.model_path = "pretrained_models/HART-1024" if legacy_cuda else str(root / "hart-0.7b-1024px/llm")
    if not args.text_model_path:
        args.text_model_path = "Qwen2-VL-1.5B-Instruct" if legacy_cuda else str(root / "Qwen2-VL-1.5B-Instruct")
    if hart_recipe != "dense":
        from hart.compression import parse_recipe, recipe_needs_calibration

        if recipe_needs_calibration(parse_recipe(hart_recipe)) and args.calibration is None:
            args.calibration = root / "calibration/calib20.pt"
    if args.calibration:
        args.calibration = args.calibration.expanduser()
        if not args.calibration.is_file():
            raise ValueError(f"Missing HART calibration at {args.calibration}. Supply --calibration PATH "
                             "or prepare it once with python -m hart.compression.calibrate.")


def launcher_recipe(parser, args, device):
    """Resolve the demo/sampler recipe; the plain dense path keeps its backend-specific defaults."""
    settings = recipe_defaults(args)
    selected = args.optimized or args.w4a16 or args.reduced_sampling or args.preset != "dense"
    if selected and device.type != "mps":
        parser.error("these inference recipes require an available MPS device")
    if selected and (args.use_ema or args.more_smooth or not args.use_llm_system_prompt):
        parser.error("the Metal recipe uses non-EMA weights, standard sampling and the Qwen system prompt")
    if selected and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "").lower() not in ("", "0", "false"):
        parser.error("Unset PYTORCH_ENABLE_MPS_FALLBACK for MPS recipe inference")
    if args.calibration and settings["hart_recipe"] == "dense":
        parser.error("--calibration requires a quantized weight recipe")
    try:
        resolve_assets(args, device.type, settings["hart_recipe"])
    except ValueError as exc:
        parser.error(str(exc))
    if not selected:
        return None
    return argparse.Namespace(
        **settings, optimized=args.optimized, model_path=args.model_path, text_model_path=args.text_model_path,
        calibration=args.calibration, max_token_length=args.max_token_length, text_calibration=TEXT_CALIBRATION,
        mps_experiment="fused-rope" if settings["fused_rope"] else "baseline",
    )


def describe_recipe(args, device):
    return (f"{device} · {'optimized' if args.optimized else 'base'} · "
            f"HART {args.hart_recipe} · Qwen {args.text_quant or 'dense'} · "
            f"diffusion steps {args.diffusion_steps or 'checkpoint default'} · "
            f"late conditional-only grids {args.cfg_truncate_last} · skipped blocks {args.skip_blocks or 'none'}")
