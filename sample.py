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
from hart.inference_options import add_asset_arguments, add_recipe_arguments, describe_recipe, launcher_recipe
from hart.sampling import add_model_arguments, generate_batch, load_models, load_shield, save_images
from hart.utils import default_prompts, safety_check


def save_folder(sample_imgs, sample_folder_dir, store_separately, prompts):
    if not store_separately and len(sample_imgs) > 1:
        grid = torchvision.utils.make_grid(sample_imgs, nrow=12)
        if grid.dtype != torch.uint8:
            grid = grid.to(torch.float16).mul(255)
        grid_np = grid.permute(1, 2, 0).cpu().numpy()

        os.makedirs(sample_folder_dir, exist_ok=True)
        grid_np = Image.fromarray(grid_np.astype(np.uint8))
        grid_np.save(os.path.join(sample_folder_dir, f"sample_images.png"))
        print(f"Example images are saved to {sample_folder_dir}")
    else:
        # bs, 3, r, r
        if sample_imgs.dtype != torch.uint8:
            sample_imgs = sample_imgs.mul(255)
        sample_imgs_np = sample_imgs.cpu().numpy()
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


def sample(args, device, recipe):
    if recipe is None:
        models = load_models(args)
    else:
        from evaluation.dataset.generator import prepare_generator
        infer_one = prepare_generator(recipe, device)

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
        if recipe is None:
            output_imgs = generate_batch(models, prompts, args, args.seed, args.decoder_chunk_size)
        else:
            # The optimized runtime works on one image at a time.
            output_imgs = torch.cat([infer_one(prompt, args.seed, args.cfg).cpu() for prompt in prompts])
        synchronize(device)
        elapsed = time.perf_counter() - start_time
        if trial >= 0:
            durations.append(elapsed)
            if args.trials > 1:
                print(f"Trial {trial + 1}: {elapsed:.3f} s", flush=True)
    if args.trials == 1:
        print(f"Generate {len(prompts)} images take {durations[0]:2f}s.")
    elif len(prompts) == 1:
        print(f"Median latency: {statistics.median(durations):.3f} s/image")
    else:
        seconds = statistics.median(durations)
        print(f"Median time for {len(prompts)} prompts: {seconds:.3f} s, {len(prompts) / seconds:.3f} images/s")
    if not torch.isfinite(output_imgs).all().item():
        raise ValueError("Generated image contains nonfinite values")
    if recipe is not None:
        output_imgs = output_imgs.float().clamp(0, 1).mul(255).round().byte()
    if args.output:
        save_images(output_imgs, args.output)
    else:
        save_folder(output_imgs, args.sample_folder_dir, args.store_separately, prompts)


def main(argv=None, *, mac_defaults=False):
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_asset_arguments(parser)
    add_recipe_arguments(parser, presets=("dense", "fast-small"))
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
    recipe = launcher_recipe(parser, args, device)
    if recipe is not None:
        if args.precision == "float32" or args.experiment != "baseline" or args.fused_rmsnorm or args.release_final_kv:
            parser.error("recipe sampling uses FP16 and manages its own Metal runtime flags")
        if args.decoder_chunk_size > 1:
            parser.error("recipe sampling decodes one image at a time")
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
    print(describe_recipe(recipe, device) if recipe else f"{device} · dense", flush=True)
    sample(args, device, recipe)


if __name__ == "__main__":
    main()
