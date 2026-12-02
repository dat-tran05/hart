"""Where does HART's peak memory come from? Per-stage memory on MPS.

For each stage of one generation (text encoding, the transformer at each scale,
the residual diffusion head, the VAE decoder) this records two peaks:

* tensors: ``torch.mps.current_allocated_memory()``, the bytes held by live
  tensors, read before and after every module's forward (so the high-water
  mark between two module calls is caught up to one module's temporaries);
* driver: ``torch.mps.driver_allocated_memory()``, everything the Metal driver
  holds for the process, including the allocator's cache of freed blocks,
  polled every 5 ms (what the system and swap actually see).

The weights of HART and of the text encoder are reported separately. Uses the
same pipeline as ``evaluation.compression_eval`` (configuration B: encode every
prompt, free the text encoder, generate). Accepts the same speed flags.

    python -m hart.compression.profile_memory --output samples/memory/dense.json
    python -m hart.compression.profile_memory --output samples/memory/fast.json --cfg-truncate-last 3 \
        --cfg-truncate-head --skip-blocks 19,20,21,23 --skip-from-pn 36 --diffusion-steps 4 \
        --mps-experiment fused-rope --fused-rmsnorm
"""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import torch

from evaluation.compression_eval import encode, generate_from_context
from evaluation.runner import load_models

from . import compress_model, load_calibration, parse_recipe

GIB = 2**30


class StageMemory:
    def __init__(self):
        self.stage = "idle"
        self.tensors: dict[str, int] = {}
        self.driver: dict[str, int] = {}
        self.seconds: dict[str, float] = {}
        self._stop = Event()
        self._thread = Thread(target=self._poll, daemon=True)

    def sample(self, *_):
        s = self.stage
        self.tensors[s] = max(self.tensors.get(s, 0), torch.mps.current_allocated_memory())
        self.driver[s] = max(self.driver.get(s, 0), torch.mps.driver_allocated_memory())

    def _poll(self):
        while not self._stop.wait(0.005):
            self.sample()

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()

    @contextmanager
    def __call__(self, name):
        torch.mps.synchronize()
        previous, self.stage = self.stage, name
        self.sample()
        started = perf_counter()
        yield
        torch.mps.synchronize()
        self.seconds[name] = self.seconds.get(name, 0.0) + perf_counter() - started
        self.sample()
        self.stage = previous

    def reset(self):
        self.tensors.clear()
        self.driver.clear()
        self.seconds.clear()


def module_bytes(module: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in module.parameters()) + \
        sum(b.numel() * b.element_size() for b in module.buffers())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/mjhq-dev20.jsonl"))
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--recipe", default="dense")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--cfg-truncate-last", type=int, default=0)
    parser.add_argument("--cfg-truncate-head", action="store_true")
    parser.add_argument("--skip-blocks", default="")
    parser.add_argument("--skip-from-pn", type=int, default=0)
    parser.add_argument("--diffusion-steps", type=int, default=0)
    parser.add_argument("--mps-experiment", default="baseline")
    parser.add_argument("--fused-rmsnorm", action="store_true")
    parser.add_argument("--release-final-kv", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--empty-cache-before-decoder", action="store_true",
                        help="release the allocator cache between the transformer and the VAE decoder")
    parser.add_argument("--empty-cache-in-decoder", action="store_true",
                        help="also release it after every ResNet block of the decoder (exact; see vae_memory.py)")
    parser.add_argument("--save-image", type=Path, help="save the last generated image (to check exactness)")
    args = parser.parse_args()

    records = [json.loads(l) for l in args.prompts.read_text().splitlines() if l.strip()][: args.limit]
    device, dtype = torch.device("mps"), torch.float16
    gc.collect()
    torch.mps.empty_cache()
    base = torch.mps.current_allocated_memory()
    model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, False)
    weights = {"hart_gib": module_bytes(model) / GIB, "text_encoder_gib": module_bytes(text_model) / GIB,
               "after_load_tensors_gib": (torch.mps.current_allocated_memory() - base) / GIB}

    mem = StageMemory()
    mem.start()
    mem.reset()
    with mem("text_encoding"):
        contexts = [encode(text_model, tokenizer, r["prompt"], device, dtype, 300)[0] for r in records]
    text_peaks = (mem.tensors["text_encoding"], mem.driver["text_encoding"])
    del text_model, tokenizer
    gc.collect()
    torch.mps.empty_cache()
    model.release_final_kv = args.release_final_kv
    if args.mps_experiment != "baseline" or args.fused_rmsnorm:
        from sample_mps import configure_mps_model
        configure_mps_model(model, dtype, args.mps_experiment, fused_rmsnorm=args.fused_rmsnorm,
                            release_final_kv=args.release_final_kv)
    calibration = load_calibration(args.calibration) if args.calibration else None
    compress_model(model, parse_recipe(args.recipe), calibration)
    del calibration
    from .depth import install as install_block_skip
    from .guidance import install as install_guidance_truncation
    install_guidance_truncation(model, args.cfg_truncate_last, args.cfg_truncate_head)
    install_block_skip(model, args.skip_blocks, args.skip_from_pn)
    if args.diffusion_steps:
        from hart.modules.diffusion import create_diffusion
        model.diffloss.gen_diffusion = create_diffusion(timestep_respacing=str(args.diffusion_steps),
                                                        noise_schedule="cosine")
    if args.empty_cache_before_decoder:
        original_decode = model.decode_latents

        def decode_latents(*a, **k):
            torch.mps.empty_cache()
            return original_decode(*a, **k)

        model.decode_latents = decode_latents

    if args.empty_cache_in_decoder:
        from .vae_memory import install as install_decoder_cache_release
        install_decoder_cache_release(model)

    handles = []
    for module in model.modules():
        handles.append(module.register_forward_pre_hook(mem.sample))
        handles.append(module.register_forward_hook(mem.sample))
    for module in model.vae_proxy[0].modules():
        handles.append(module.register_forward_pre_hook(mem.sample))
        handles.append(module.register_forward_hook(mem.sample))

    gc.collect()
    torch.mps.empty_cache()
    resident = torch.mps.current_allocated_memory()
    generate_from_context(model, contexts[0], int(records[0]["seed"]), device, dtype, args.cfg)  # warm-up
    per_prompt = []
    for record, context in zip(records, contexts):
        gc.collect()
        torch.mps.empty_cache()
        mem.reset()
        with mem("generation"):
            image, _ = generate_from_context(model, context, int(record["seed"]), device, dtype, args.cfg,
                                             stage_timer=mem)
        if args.save_image:
            torch.save(image.cpu(), args.save_image)
        del image
        per_prompt.append({"tensors": dict(mem.tensors), "driver": dict(mem.driver), "seconds": dict(mem.seconds)})
    mem.stop()
    for h in handles:
        h.remove()

    stages = [s for s in per_prompt[0]["tensors"] if s != "generation"]
    order = sorted(stages, key=lambda s: (s.startswith("image"), s.startswith("residual"),
                                          int(s.split("/")[1]) if s.startswith("transformer/") else 0))
    table = {s: {"tensors_gib": max(p["tensors"].get(s, 0) for p in per_prompt) / GIB,
                 "driver_gib": max(p["driver"].get(s, 0) for p in per_prompt) / GIB,
                 "seconds": sum(p["seconds"].get(s, 0) for p in per_prompt) / len(per_prompt)} for s in order}
    overall = {"tensors_gib": max(max(p["tensors"].values()) for p in per_prompt) / GIB,
               "driver_gib": max(max(p["driver"].values()) for p in per_prompt) / GIB}
    peak_stage = max(order, key=lambda s: table[s]["tensors_gib"])
    results = {
        "flags": {k: v for k, v in vars(args).items() if k not in {"output", "prompts"}},
        "prompts": [r["id"] for r in records],
        "weights": weights,
        "text_encoding": {"tensors_gib": text_peaks[0] / GIB, "driver_gib": text_peaks[1] / GIB},
        "resident_before_generation_gib": resident / GIB,
        "generation_peak": overall,
        "peak_stage_by_tensors": peak_stage,
        "stages": table,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1, default=str))
    print(f"weights: HART {weights['hart_gib']:.2f} GiB, text encoder {weights['text_encoder_gib']:.2f} GiB")
    print(f"text encoding (both models resident): tensors {text_peaks[0] / GIB:.2f}, driver {text_peaks[1] / GIB:.2f} GiB")
    print(f"resident before generation: {resident / GIB:.2f} GiB")
    print(f"{'stage':24s} {'tensors GiB':>12s} {'driver GiB':>11s} {'seconds':>8s}")
    for s in order:
        print(f"{s:24s} {table[s]['tensors_gib']:12.2f} {table[s]['driver_gib']:11.2f} {table[s]['seconds']:8.3f}")
    print(f"peak: tensors {overall['tensors_gib']:.2f} GiB ({peak_stage}), driver {overall['driver_gib']:.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
