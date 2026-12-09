"""Generate HART images on CUDA or Apple Silicon."""
import argparse
import os
import random
import statistics
import time

import numpy as np
import torch
import torchvision
from PIL import Image

from evaluation.runner import resolve_device, synchronize
from hart.sampling import add_model_arguments, generate_batch, load_models, load_shield, save_images
from hart.utils import default_prompts, safety_check


def save_folder(sample_imgs, sample_folder_dir, store_separately, prompts):
    if not store_separately and len(sample_imgs) > 1:
        grid = torchvision.utils.make_grid(sample_imgs, nrow=12)
        grid_np = grid.to(torch.float16).permute(1, 2, 0).mul_(255).cpu().numpy()

        os.makedirs(sample_folder_dir, exist_ok=True)
        grid_np = Image.fromarray(grid_np.astype(np.uint8))
        grid_np.save(os.path.join(sample_folder_dir, f"sample_images.png"))
        print(f"Example images are saved to {sample_folder_dir}")
    else:
        # bs, 3, r, r
        sample_imgs_np = sample_imgs.mul_(255).cpu().numpy()
        num_imgs = sample_imgs_np.shape[0]
        os.makedirs(sample_folder_dir, exist_ok=True)
        for img_idx in range(num_imgs):
            cur_img = sample_imgs_np[img_idx]
            cur_img = cur_img.transpose(1, 2, 0).astype(np.uint8)
            cur_img_store = Image.fromarray(cur_img)
            cur_img_store.save(os.path.join(sample_folder_dir, f"{img_idx:06d}.png"))
            print(f"Image {img_idx} saved.")

    with open(os.path.join(sample_folder_dir, "prompt.txt"), "w") as f:
        f.write("\n".join(prompts))


def sample(args, device):
    models = load_models(args)
    prompts = args.prompt or args.prompt_list or random.sample(default_prompts, 4)
    if args.shield_model_path:
        tokenizer, shield = load_shield(args.shield_model_path, device)
        for index, prompt in enumerate(prompts):
            if safety_check.is_dangerous(tokenizer, shield, prompt):
                prompts[index] = random.choice(default_prompts)
                print(f"Replaced unsafe prompt at index {index}.")
    durations = []
    for trial in range(-args.warmup, args.trials):
        synchronize(device)
        start_time = time.perf_counter()
        output_imgs = generate_batch(models, prompts, args, args.seed, args.decoder_chunk_size)
        synchronize(device)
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
    if args.output:
        save_images(output_imgs, args.output)
    else:
        save_folder(output_imgs, args.sample_folder_dir, args.store_separately, prompts)


def main(argv=None, *, mac_defaults=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="mps" if mac_defaults else "auto")
    parser.set_defaults(model_path=None, text_model_path=None, use_ema=None, more_smooth=None, precision=None)
    prompts = parser.add_mutually_exclusive_group(required=mac_defaults)
    prompts.add_argument("--prompt", action="append", help="Repeat to generate a batch")
    prompts.add_argument("--prompt_list", nargs="+", metavar="PROMPT")
    parser.add_argument("--shield-model-path", "--shield_model_path")
    parser.add_argument("--decoder-chunk-size", type=int, default=0)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", help="PNG path (batched outputs get numbered suffixes)")
    outputs.add_argument("--sample_folder_dir", help="Folder for prompt.txt and a grid or individual PNGs")
    parser.add_argument("--store_separately", "--store_seperately", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args(argv)
    if args.decoder_chunk_size < 0 or args.warmup < 0 or args.trials < 1:
        parser.error("decoder chunk size and warmup must be nonnegative and trials must be positive")
    device = resolve_device(args.device)
    cuda = device.type == "cuda"
    if device.type != "mps" and (args.experiment != "baseline" or args.fused_rmsnorm or args.release_final_kv):
        parser.error("Metal sampler options require --device mps")
    if device.type == "cpu" and args.precision == "float16":
        parser.error("CPU sampling requires float32")
    args.device = device.type
    args.model_path = args.model_path or ("pretrained_models/HART-1024" if cuda else "checkpoints/hart-0.7b-1024px/llm")
    args.text_model_path = args.text_model_path or ("Qwen2-VL-1.5B-Instruct" if cuda else "checkpoints/Qwen2-VL-1.5B-Instruct")
    args.precision = args.precision or ("float32" if device.type == "cpu" else "float16")
    if args.use_ema is None:
        args.use_ema = cuda
    if args.more_smooth is None:
        args.more_smooth = cuda
    if cuda and args.shield_model_path is None:
        args.shield_model_path = "pretrained_models/shieldgemma-2b"
    if mac_defaults and not args.sample_folder_dir:
        args.output = args.output or "sample_mps.png"
    args.sample_folder_dir = args.sample_folder_dir or "samples"
    sample(args, device)


if __name__ == "__main__":
    main()
