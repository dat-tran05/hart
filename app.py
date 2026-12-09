"""Run a resident HART image generator locally, or launch the hosted Gradio UI."""
import argparse
import gc
import io
import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter

import torch
from PIL import Image

from evaluation.runner import image_to_uint8, load_models, resolve_device, set_seed, synchronize
from hart.sampling import boolean, generate_batch, load_shield
from hart.utils import safety_check


WARMUP_PROMPT = "a little baby panda wearing overall"
SEED = 758770
PAGE = Path(__file__).with_name("assets") / "demo.html"


def prepare_mps_recipe(args, device):
    from evaluation.dataset.inference import encode, generate_from_context
    from evaluation.dataset.options import parse_args
    from evaluation.dataset.run import prepare_models
    from hart.compression import compress_model
    from hart.compression.speed import install_block_skip, install_guidance_truncation

    options = ["--preset", args.preset, "--model-path", args.model_path,
               "--text-model-path", args.text_model_path, "--output-dir", "samples",
               "--max-token-length", str(args.max_token_length)]
    if args.optimized:
        options.append("--optimized")
    if args.calibration:
        options.extend(["--calibration", str(args.calibration)])
    recipe = parse_args(options)
    dtype = torch.float16
    model, text, tokenizer, _, _, text_encoder, enabled, _ = prepare_models(recipe, device, dtype)
    if recipe.hart_recipe != "dense":
        compress_model(model, recipe.hart_recipe, recipe.calibration)
    if recipe.cfg_truncate_last:
        install_guidance_truncation(model, recipe.cfg_truncate_last, recipe.cfg_truncate_head)
    if recipe.skip_blocks:
        install_block_skip(model, recipe.skip_blocks, recipe.skip_from_pn)
    gc.collect()
    torch.mps.empty_cache()

    def generate(prompt, seed, cfg):
        context, _ = encode(text, tokenizer, prompt, device, dtype, args.max_token_length, text_encoder)
        with enabled():
            images, _ = generate_from_context(model, context, seed, device, dtype, cfg)
        return images

    return generate


def prepare_generator(args, device):
    if args.optimized or args.preset == "fast-small":
        infer = prepare_mps_recipe(args, device)
    else:
        dtype = torch.float32 if device.type == "cpu" else torch.float16
        model, text, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, args.use_ema)

        def infer(prompt, seed, cfg):
            set_seed(seed)
            return generate_batch((model, tokenizer, text), [prompt], args, seed, cfg=cfg)

    shield = load_shield(args.shield_model_path, device) if args.shield_model_path else None

    def generate(prompt, seed, cfg):
        if shield and safety_check.is_dangerous(*shield, prompt):
            prompt = "A red heart."
        start = perf_counter()
        images = infer(prompt, seed, cfg)
        synchronize(device)
        seconds = perf_counter() - start
        # Preserve the original CUDA demo's truncation and the Mac demo's rounding.
        if device.type == "cuda":
            pixels = images[0].mul(255).byte().permute(1, 2, 0).cpu().numpy()
        else:
            pixels = image_to_uint8(images[0])
        del images
        if device.type == "mps":
            torch.mps.empty_cache()
        return Image.fromarray(pixels), seconds

    return generate


def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class DemoHandler(BaseHTTPRequestHandler):
    def respond(self, status, data, content_type, seconds=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if seconds is not None:
            self.send_header("X-Inference-Seconds", f"{seconds:.3f}")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.respond(200, self.server.page, "text/html; charset=utf-8")
        elif self.path == "/warmup.png":
            self.respond(200, self.server.warmup, "image/png")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        if (self.headers.get("Host") != self.server.address or
                self.headers.get("Origin") not in (None, "http://" + self.server.address)):
            return self.send_error(403)
        if self.headers.get_content_type() != "application/json":
            return self.send_error(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                return self.send_error(413)
            body = json.loads(self.rfile.read(length))
            prompt = body["prompt"].strip()
        except (ValueError, KeyError, AttributeError, TypeError):
            return self.send_error(400)
        if not prompt or len(prompt) > 4000:
            return self.send_error(400)
        if not self.server.gpu_lock.acquire(blocking=False):
            return self.send_error(409, "Already generating an image")
        try:
            image, seconds = self.server.generate(prompt)
            png = png_bytes(image)
        except RuntimeError:
            traceback.print_exc()
            return self.send_error(500, "Generation failed; see Terminal")
        finally:
            self.server.gpu_lock.release()
        self.respond(200, png, "image/png", seconds)


def main(argv=None, *, mac_defaults=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="mps" if mac_defaults else "auto")
    parser.add_argument("--checkpoints", type=Path, help="Parent directory of the HART and Qwen checkpoints")
    parser.add_argument("--model-path", "--model_path")
    parser.add_argument("--text-model-path", "--text_model_path")
    parser.add_argument("--shield-model-path", "--shield_model_path", help="ShieldGemma checkpoint for prompt screening")
    parser.add_argument("--preset", choices=("dense", "fast-small"), default="fast-small" if mac_defaults else "dense")
    parser.add_argument("--optimized", action="store_true", default=mac_defaults, help="Enable the optimized Metal runtime")
    parser.add_argument("--calibration", type=Path, help="HART compression calibration for fast-small")
    parser.add_argument("--hosted", action="store_true", default=bool(os.getenv("SPACE_ID")), help="Use the Gradio interface")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--max-token-length", "--max_token_length", type=int, default=300)
    parser.add_argument("--use-ema", "--use_ema", nargs="?", const=True, type=boolean)
    parser.add_argument("--more-smooth", "--more_smooth", nargs="?", const=True, type=boolean)
    parser.add_argument("--use-llm-system-prompt", "--use_llm_system_prompt", nargs="?", const=True, type=boolean, default=True)
    args = parser.parse_args(argv)
    if args.hosted:
        from hart.hosted_demo import launch
    device = resolve_device(args.device)
    recipe = args.optimized or args.preset != "dense"
    if recipe and device.type != "mps":
        parser.error("--optimized and fast-small require an available MPS device")
    if recipe and (args.use_ema or args.more_smooth or not args.use_llm_system_prompt):
        parser.error("the Metal recipe uses non-EMA weights, standard sampling, and the Qwen system prompt")
    if args.calibration and args.preset != "fast-small":
        parser.error("--calibration applies to --preset fast-small")
    if args.checkpoints is None and device.type == "cuda":
        args.model_path = args.model_path or "pretrained_models/HART-1024"
        args.text_model_path = args.text_model_path or "Qwen2-VL-1.5B-Instruct"
    else:
        root = args.checkpoints or Path("checkpoints")
        args.model_path = args.model_path or str(root / "hart-0.7b-1024px/llm")
        args.text_model_path = args.text_model_path or str(root / "Qwen2-VL-1.5B-Instruct")
    if args.use_ema is None:
        args.use_ema = device.type == "cuda"
    if args.more_smooth is None:
        args.more_smooth = device.type == "cuda"
    if args.seed is None:
        args.seed = 42 if args.hosted else SEED
    if args.hosted or device.type == "cuda":
        args.shield_model_path = args.shield_model_path or "google/shieldgemma-2b"
    args.precision = "float32" if device.type == "cpu" else "float16"
    if args.hosted:
        launch(args, device, prepare_generator(args, device))
        return

    label = f"{device.type.upper()} · {args.preset}" + (" + optimized" if args.optimized else "")
    with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        server.gpu_lock = Lock()
        server.address = f"127.0.0.1:{server.server_port}"
        server.page = PAGE.read_text().replace("{{runtime}}", label).encode()
        print(f"Preparing {label} and generating the warmup image…", flush=True)
        generate = prepare_generator(args, device)
        server.generate = lambda prompt: generate(prompt, args.seed, args.cfg)
        warmup, _ = server.generate(WARMUP_PROMPT)
        server.warmup = png_bytes(warmup)
        print(f"Ready at http://{server.address}  (Ctrl-C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
