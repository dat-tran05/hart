"""Request timing and live-memory sampling for the dataset evaluator."""
import subprocess
from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter

import torch

from evaluation.runner import set_seed, synchronize
from hart.utils import encode_prompts, llm_system_prompt


def swap_used_mib() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    try:
        return float(out.split("used = ")[1].split("M")[0])
    except (IndexError, ValueError):
        return float("nan")


@torch.inference_mode()
@contextmanager
def sampled_live_memory(model, interval: float = 0.005):
    """Peak bytes held by live tensors (``torch.mps.current_allocated_memory()``) during the block.

    The MPS counterpart of ``torch.cuda.max_memory_allocated()`` (Lab 1), which MPS does not
    provide: it excludes the allocator's cache of freed blocks, which the driver number includes.
    Read every ``interval`` seconds and after every transformer block and VAE decoder block, so
    a short spike inside one block can still be missed and the value is a lower bound.
    """
    peak = {"bytes": torch.mps.current_allocated_memory()}
    stop = Event()

    def sample(*_):
        peak["bytes"] = max(peak["bytes"], torch.mps.current_allocated_memory())

    def poll():
        while not stop.wait(interval):
            sample()

    modules = list(model.blocks) + list(model.vae_proxy[0].decoder.modules())
    handles = [m.register_forward_hook(sample) for m in modules]
    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield peak
        sample()
    finally:
        stop.set()
        thread.join()
        for h in handles:
            h.remove()


@torch.inference_mode()
def encode(text_model, tokenizer, prompt: str, device, dtype, max_token_length: int, text_encoder=encode_prompts):
    """Same text path as evaluation.runner.generate, timed with MPS synchronization."""
    with torch.autocast(device_type=device.type, enabled=dtype == torch.float16, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        _, mask, position_ids, context = text_encoder(
            [prompt], text_model, tokenizer, max_token_length, llm_system_prompt, True)
        context = context.to(dtype)
        synchronize(device)
    return (mask, position_ids, context), perf_counter() - started


@torch.inference_mode()
def generate_from_context(model, encoded, seed: int, device, dtype, cfg: float, stage_timer=None):
    """Same image path as evaluation.runner.generate (seeded identically)."""
    extra = {"stage_timer": stage_timer} if stage_timer is not None else {}
    mask, position_ids, context = encoded
    set_seed(seed)
    with torch.autocast(device_type=device.type, enabled=dtype == torch.float16, dtype=torch.float16):
        synchronize(device)
        started = perf_counter()
        images = model.autoregressive_infer_cfg(
            B=context.size(0), label_B=context, cfg=cfg, g_seed=seed, more_smooth=False,
            context_position_ids=position_ids, context_mask=mask, **extra)
        synchronize(device)
    return images, perf_counter() - started
