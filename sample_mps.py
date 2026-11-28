import argparse
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from hart.modules.models.transformer import HARTForT2I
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

    model = AutoModel.from_pretrained(args.model_path)
    if args.use_ema:
        model.load_state_dict(
            torch.load(os.path.join(args.model_path, "ema_model.bin"), map_location="cpu", weights_only=False)
        )
    model = model.to(device=device, dtype=dtype)
    model.vae_proxy[0].to(device=device, dtype=dtype)  # VAE is in a tuple
    model.eval()

    text_tokenizer = AutoTokenizer.from_pretrained(args.text_model_path)
    text_model = AutoModel.from_pretrained(args.text_model_path).to(device=device, dtype=dtype)
    text_model.eval()

    model.vae_quant_proxy[0].use_device_resize = args.experiment in ("resize", "both")
    for block in model.blocks:
        block.attn.use_static_cache = args.experiment in ("cache", "both")

    return model, text_tokenizer, text_model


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
    parser.add_argument("--more_smooth", action="store_true")
    parser.add_argument("--experiment", choices=("baseline", "resize", "cache", "both"), default="baseline")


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
