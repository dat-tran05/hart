"""Local single-user prompt-to-image demo with a resident fast-small HART runtime."""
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

from evaluation.dataset.inference import encode, generate_from_context
from evaluation.dataset.options import parse_args
from evaluation.dataset.run import prepare_models
from evaluation.runner import image_to_uint8, resolve_device
from hart.compression import compress_model
from hart.compression.speed import install_block_skip, install_guidance_truncation


WARMUP_PROMPT = "a little baby panda wearing overall"
SEED = 758770
PAGE = Path(__file__).with_name("assets") / "demo_mps.html"


def prepare_generator(checkpoints, calibration):
    args = parse_args([
        "--preset", "fast-small", "--optimized", "--calibration", str(calibration),
        "--model-path", str(checkpoints / "hart-0.7b-1024px/llm"),
        "--text-model-path", str(checkpoints / "Qwen2-VL-1.5B-Instruct"),
        "--output-dir", "samples",
    ])
    device, dtype = resolve_device("mps"), torch.float16
    model, text, tokenizer, _, _, text_encoder, enabled, _ = prepare_models(args, device, dtype)
    compress_model(model, args.hart_recipe, args.calibration)
    install_guidance_truncation(model, args.cfg_truncate_last, args.cfg_truncate_head)
    install_block_skip(model, args.skip_blocks, args.skip_from_pn)
    gc.collect()
    torch.mps.empty_cache()

    def generate(prompt):
        start = perf_counter()
        context, _ = encode(text, tokenizer, prompt, device, dtype, args.max_token_length, text_encoder)
        with enabled():
            image, _ = generate_from_context(model, context, SEED, device, dtype, args.cfg)
        seconds = perf_counter() - start
        buf = io.BytesIO()
        Image.fromarray(image_to_uint8(image[0])).save(buf, format="PNG")
        del image, context
        torch.mps.empty_cache()
        return buf.getvalue(), seconds

    return generate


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
            self.respond(200, PAGE.read_bytes(), "text/html; charset=utf-8")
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
            png, seconds = self.server.generate(prompt)
        except RuntimeError:
            traceback.print_exc()
            return self.send_error(500, "Generation failed; see Terminal")
        finally:
            self.server.gpu_lock.release()
        self.respond(200, png, "image/png", seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        server.gpu_lock = Lock()
        server.address = f"127.0.0.1:{server.server_port}"
        print("Preparing fast-small weights and warming the Apple GPU…", flush=True)
        server.generate = prepare_generator(args.checkpoints, args.calibration)
        server.warmup, _ = server.generate(WARMUP_PROMPT)
        print(f"Ready at http://{server.address}  (Ctrl-C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
