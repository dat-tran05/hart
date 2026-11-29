import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.runner import load_models as load_evaluation_models
from hart.utils import encode_prompts, llm_system_prompt


def save_images(sample_imgs, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(sample_imgs):
        path = output
        if len(sample_imgs) > 1:
            path = output.with_name(f"{output.stem}-{index:02d}{output.suffix}")
        pixels = image.float().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(pixels).save(path)
        print(f"Image saved to {path}")


def load_models(args):
    device = torch.device("mps")
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, text_model, text_tokenizer = load_evaluation_models(
        args.model_path, args.text_model_path, device, dtype, args.use_ema
    )

    configure_mps_model(model, dtype, args.experiment,
                        fused_rmsnorm=getattr(args, "fused_rmsnorm", False),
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
def generate_batch(models, prompts, args, seed, decoder_chunk_size=0):
    model, text_tokenizer, text_model = models
    dtype = next(text_model.parameters()).dtype
    with torch.autocast("mps", enabled=dtype == torch.float16, dtype=torch.float16):
        _, mask, position_ids, context = encode_prompts(
            prompts, text_model, text_tokenizer, args.max_token_length, llm_system_prompt, True
        )
        return model.autoregressive_infer_cfg(
            B=len(prompts), label_B=context.to(dtype), cfg=args.cfg, g_seed=seed,
            more_smooth=args.more_smooth, context_position_ids=position_ids,
            context_mask=mask, decoder_chunk_size=decoder_chunk_size,
        )


def main(args):
    models = load_models(args)
    prompts = [args.prompt] if isinstance(args.prompt, str) else args.prompt
    durations = []
    for trial in range(-args.warmup, args.trials):
        torch.mps.synchronize()
        start_time = time.perf_counter()
        output_imgs = generate_batch(models, prompts, args, args.seed, args.decoder_chunk_size)
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start_time
        if trial >= 0:
            durations.append(elapsed)
            if args.trials > 1:
                print(f"Trial {trial + 1}: {elapsed:.3f} s", flush=True)
    if args.trials == 1:
        print(f"Generate {len(prompts)} images take {durations[0]:2f}s.")
    elif len(prompts) == 1:
        print(f"{args.experiment}: median {statistics.median(durations):.3f} s/image")
    else:
        seconds = statistics.median(durations)
        print(f"{args.experiment}: {seconds:.3f} s/batch, {len(prompts) / seconds:.3f} images/s")
    if not torch.isfinite(output_imgs).all().item():
        raise ValueError("Generated image contains nonfinite values")
    save_images(output_imgs, args.output)


def add_model_arguments(parser):
    parser.add_argument("--model_path", type=str, default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text_model_path", type=str, default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--precision", choices=("float32", "float16"), default="float16")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--max_token_length", type=int, default=300)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--fused-rmsnorm", action="store_true", help="Fuse the FP16 Metal RMSNorm output operations in transformer blocks")
    parser.add_argument("--release-final-kv", action="store_true", help="Release each layer's attention cache after its last use to reduce peak memory")
    parser.add_argument("--more_smooth", action="store_true")
    parser.add_argument("--experiment", choices=("baseline", "resize", "cache", "both", "fused-silu", "fused-rope", "fused-rope-silu", "reuse-rope", "reuse-rope-silu"), default="baseline")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    parser.add_argument("--prompt", required=True, action="append", help="Repeat for a batch of prompts")
    parser.add_argument("--decoder-chunk-size", type=int, default=0)
    parser.add_argument("--output", default="sample_mps.png")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    if args.decoder_chunk_size < 0:
        parser.error("decoder chunk size must be nonnegative")
    if args.warmup < 0 or args.trials < 1:
        parser.error("warmup must be nonnegative and trials must be positive")

    main(args)
