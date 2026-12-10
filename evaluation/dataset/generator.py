"""Prepare a batch-one HART recipe for resident generation or dataset evaluation."""
import gc
import json
from contextlib import nullcontext
from dataclasses import asdict

import torch

from evaluation.dataset.inference import encode, generate_from_context
from evaluation.dataset.options import runtime_options
from evaluation.runner import load_models
from hart.compression import compress_model
from hart.compression.speed import install_block_skip, install_guidance_truncation
from hart.utils import encode_prompts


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


def apply_image_recipe(model, args, calibration):
    report = compress_model(model, args.hart_recipe, calibration)
    guidance = install_guidance_truncation(model, args.cfg_truncate_last, args.cfg_truncate_head)
    skipper = install_block_skip(model, args.skip_blocks, args.skip_from_pn)
    return report, guidance, skipper


def prepare_generator(recipe, device):
    dtype = torch.float16
    model, text, tokenizer, _, _, text_encoder, enabled, _ = prepare_models(recipe, device, dtype)
    apply_image_recipe(model, recipe, recipe.calibration)
    gc.collect()
    torch.mps.empty_cache()

    def generate(prompt, seed, cfg):
        context, _ = encode(text, tokenizer, prompt, device, dtype, recipe.max_token_length, text_encoder)
        with enabled():
            images, _ = generate_from_context(model, context, seed, device, dtype, cfg)
        return images

    return generate
