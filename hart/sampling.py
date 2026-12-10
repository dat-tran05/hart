import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.runner import load_models as load_evaluation_models, resolve_device
from hart.utils import encode_prompts, llm_system_prompt


def save_images(sample_imgs, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(sample_imgs):
        path = output
        if len(sample_imgs) > 1:
            path = output.with_name(f"{output.stem}-{index:02d}{output.suffix}")
        if image.dtype != torch.uint8:
            image = image.float().clamp(0, 1).mul(255).byte()
        pixels = image.permute(1, 2, 0).cpu().numpy()
        Image.fromarray(pixels).save(path)
        print(f"Image saved to {path}")


def load_models(args):
    device = resolve_device(getattr(args, "device", "mps"))
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # The original CUDA sampler keeps FP32 weights and uses FP16 autocast.
    model, text_model, text_tokenizer = load_evaluation_models(
        args.model_path, args.text_model_path, device,
        torch.float32 if device.type == "cuda" else dtype, args.use_ema
    )

    if device.type == "mps":
        configure_mps_model(model, dtype, args.experiment, fused_rmsnorm=getattr(args, "fused_rmsnorm", False),
                            release_final_kv=getattr(args, "release_final_kv", False))
    return model, text_tokenizer, text_model


def configure_mps_model(model, dtype, experiment, *, fused_rmsnorm=False, release_final_kv=False):
    fuse_rope = experiment in ("fused-rope", "fused-rope-silu", "reuse-rope", "reuse-rope-silu")
    fuse_silu = experiment in ("fused-silu", "fused-rope-silu", "reuse-rope-silu")
    reuse_tables = experiment in ("reuse-rope", "reuse-rope-silu")
    if (fuse_rope or fuse_silu or fused_rmsnorm) and dtype != torch.float16:
        raise ValueError(f"The {experiment} Metal experiment requires --precision float16")

    model.vae_quant_proxy[0].use_device_resize = experiment in ("resize", "both")
    if reuse_tables:
        # Each block must use the same text and image frequencies and grid geometry.
        first = model.blocks[0].attn
        for block in model.blocks[1:]:
            attn = block.attn
            if (attn.patch_nums != first.patch_nums or attn.context_token != first.context_token
                    or not torch.equal(first.rotary_emb.inv_freq, attn.rotary_emb.inv_freq)
                    or not torch.equal(first.context_rotary_emb.inv_freq, attn.context_rotary_emb.inv_freq)):
                raise ValueError("Shared rotary tables require matching frequencies and grids across blocks")
    model.reuse_rotary_tables = reuse_tables
    model.release_final_kv = release_final_kv
    for block in model.blocks:
        if hasattr(block.ln_wo_grad, "use_fused_mps_tail"):
            block.ln_wo_grad.use_fused_mps_tail = fused_rmsnorm
        elif fused_rmsnorm:
            raise ValueError("--fused-rmsnorm requires HART blocks with RMS normalization")

        block.attn.use_static_cache = experiment in ("cache", "both")
        if fuse_rope and (block.attn.attn_l2_norm or block.attn.head_dim != 64):
            raise ValueError("fused-rope requires 64-wide heads with Q/K normalization disabled")
        block.attn.use_fused_rope = fuse_rope
        block.ffn.use_fused_silu_mul = fuse_silu


@torch.inference_mode()
def generate_batch(models, prompts, args, seed, decoder_chunk_size=0, *, cfg=None):
    model, text_tokenizer, text_model = models
    weight = next(text_model.parameters())
    with torch.autocast(weight.device.type, enabled=args.precision == "float16", dtype=torch.float16):
        _, mask, position_ids, context = encode_prompts(
            prompts, text_model, text_tokenizer, args.max_token_length, llm_system_prompt,
            getattr(args, "use_llm_system_prompt", True),
        )
        if weight.device.type == "mps":
            context = context.to(weight.dtype)
        return model.autoregressive_infer_cfg(
            B=len(prompts), label_B=context, cfg=args.cfg if cfg is None else cfg, g_seed=seed,
            more_smooth=args.more_smooth, context_position_ids=position_ids,
            context_mask=mask, decoder_chunk_size=decoder_chunk_size,
        )


def boolean(value):
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def add_model_arguments(parser):
    parser.add_argument("--model-path", "--model_path", type=str, default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", "--text_model_path", type=str, default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--precision", choices=("float32", "float16"), default="float16")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--use-ema", "--use_ema", nargs="?", const=True, type=boolean, default=False)
    parser.add_argument("--max_token_length", type=int, default=300)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--fused-rmsnorm", action="store_true", help="Fuse the FP16 Metal RMSNorm output operations in transformer blocks")
    parser.add_argument("--release-final-kv", action="store_true", help="Release each layer's attention cache after its last use to reduce peak memory")
    parser.add_argument("--more-smooth", "--more_smooth", nargs="?", const=True, type=boolean, default=False)
    parser.add_argument("--experiment", choices=("baseline", "resize", "cache", "both", "fused-silu", "fused-rope", "fused-rope-silu", "reuse-rope", "reuse-rope-silu"), default="baseline")
    parser.add_argument("--use-llm-system-prompt", "--use_llm_system_prompt", nargs="?", const=True, type=boolean, default=True)
    parser.set_defaults(device="mps")


def load_shield(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return AutoTokenizer.from_pretrained(path), AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype
    ).to(device).eval()
