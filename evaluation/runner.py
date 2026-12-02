"""Shared, synchronized inference helpers for HART deployment benchmarks."""

from __future__ import annotations

import hashlib
import os
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from threading import Event, Lock
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from hart.modules.models.transformer import HARTForT2I
from hart.utils import encode_prompts, llm_system_prompt


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Run on an Apple Silicon Mac with an MPS-enabled PyTorch build.")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable on this host.")
    return torch.device(name)


def load_models(model_path: str, text_model_path: str, device: torch.device, dtype: torch.dtype, use_ema: bool, *, optimized: bool = False, defer_text_streaming: bool = False, stream_text_weights: bool | None = None) -> tuple[Any, Any, Any]:
    model = HARTForT2I.from_pretrained(model_path)
    if use_ema:
        ema_path = os.path.join(model_path, "ema_model.bin")
        try:
            state_dict = torch.load(ema_path, map_location="cpu", weights_only=False)
        except TypeError:  # compatibility with older supported PyTorch releases
            state_dict = torch.load(ema_path, map_location="cpu")
        model.load_state_dict(state_dict)
    if optimized:
        model.attn_bias_for_masking = None
        model.release_scale_logits = True
        vae = model.vae_proxy[0]
        del vae.encoder, vae.quant_conv
    model = model.to(device=device, dtype=dtype)
    # vae_proxy is a tuple and is not moved by Module.to().
    model.vae_proxy[0].to(device=device, dtype=dtype)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(text_model_path)
    text_model = AutoModel.from_pretrained(text_model_path)
    if stream_text_weights is None:
        stream_text_weights = optimized
    if stream_text_weights and not defer_text_streaming:
        from evaluation.experiments.optimized.generation_memory import prepare_text_model, stream_mlp_weights

        prepare_text_model(text_model, text_model_path)
        stream_mlp_weights(text_model, text_model_path)
    text_model = text_model.to(device=device, dtype=dtype)
    text_model.eval()
    return model, text_model, tokenizer


def generate(model: Any, text_model: Any, tokenizer: Any, prompts: list[str], seed: int, device: torch.device, dtype: torch.dtype, max_token_length: int, cfg: float, more_smooth: bool, *, stage_timer=nullcontext, text_encoder=None) -> tuple[torch.Tensor, dict[str, float]]:
    """Generate images and synchronized stage timings, excluding PNG I/O."""
    set_seed(seed)
    autocast_enabled = device.type in {"cuda", "mps"} and dtype == torch.float16
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=autocast_enabled, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        encoder = encode_prompts if text_encoder is None else text_encoder
        _, context_mask, context_position_ids, context_tensor = encoder(
            prompts, text_model, tokenizer, max_token_length, llm_system_prompt, True
        )
        synchronize(device)
        text_seconds = perf_counter() - started
        started = perf_counter()
        output_images = model.autoregressive_infer_cfg(
            B=context_tensor.size(0), label_B=context_tensor.to(dtype), cfg=cfg,
            g_seed=seed, more_smooth=more_smooth, stage_timer=stage_timer,
            context_position_ids=context_position_ids, context_mask=context_mask,
        )
        synchronize(device)
        inference_seconds = perf_counter() - started
    return output_images, {"text_encoding_seconds": text_seconds, "generation_seconds": inference_seconds, "end_to_end_seconds": text_seconds + inference_seconds}


def image_to_uint8(image: torch.Tensor) -> np.ndarray:
    return image.detach().float().clamp(0, 1).mul(255).round().to("cpu").numpy().transpose(1, 2, 0).astype(np.uint8)


def save_image(image: torch.Tensor, path: Path) -> dict[str, Any]:
    floating_pixels = image.detach().float().to("cpu").numpy()
    finite = bool(np.isfinite(floating_pixels).all())
    if not finite:
        raise ValueError("Model output contains NaN or Inf values; image was not written.")
    pixels = image_to_uint8(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return {"sha256": hashlib.sha256(pixels.tobytes()).hexdigest(), "height": int(pixels.shape[0]), "width": int(pixels.shape[1]), "channels": int(pixels.shape[2]), "min": int(pixels.min()), "max": int(pixels.max()), "finite": finite}


def mps_memory() -> dict[str, int] | None:
    if not torch.backends.mps.is_available():
        return None
    return {"current_allocated_bytes": int(torch.mps.current_allocated_memory()), "driver_allocated_bytes": int(torch.mps.driver_allocated_memory())}


@contextmanager
def _measure_mps_stage(seconds, name):
    torch.mps.synchronize()
    started = perf_counter()
    yield
    torch.mps.synchronize()
    seconds[name] = seconds.get(name, 0.0) + (perf_counter() - started)


def mps_stage_timer(seconds):
    return partial(_measure_mps_stage, seconds)


@contextmanager
def sampled_driver_memory(model, *, synchronize_decoder=False):
    """Record sampled driver allocation around the caller's generation."""
    peaks = {"before_decoder": 0, "decoder": 0}
    phase = "before_decoder"
    stop = Event()
    peak_lock = Lock()

    def sample():
        with peak_lock:
            stage = phase
            peaks[stage] = max(peaks[stage], torch.mps.driver_allocated_memory())

    def poll():
        while not stop.wait(0.01):
            sample()

    def enter_decoder(module, inputs):
        nonlocal phase
        if phase != "decoder":
            if synchronize_decoder:
                torch.mps.synchronize()
            sample()
            phase = "decoder"

    with model.vae_proxy[0].decoder.register_forward_pre_hook(enter_decoder), ThreadPoolExecutor(max_workers=1) as pool:
        sample()
        monitor = pool.submit(poll)
        try:
            yield peaks
            sample()
        finally:
            stop.set()
            monitor.result()


def sample_generation_peak(model, generate_images):
    """Measure a separate warmup for the standalone batch benchmark."""
    with sampled_driver_memory(model, synchronize_decoder=True) as peaks:
        images = generate_images()
        torch.mps.synchronize()
    del images
    return peaks
