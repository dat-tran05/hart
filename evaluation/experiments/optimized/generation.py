"""Four exact-output experiments measured together on the M3 Max HART evaluator."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from hart.modules.diffusion.gaussian_diffusion import ModelMeanType, ModelVarType
from hart.modules.models.autoencoder.quantize import hart_hybrid_quantize as quant
from hart.modules.models.transformer import hart_transformer_t2i as generator
from hart.modules.networks.utils import sample_with_top_k_top_p_


@cache
def _kernels():
    return torch.mps.compile_shader(Path(__file__).with_name("generation_ops.metal").read_text())


class ScaleRows:
    """The generator slices complete scales from the checkpoint's level embeddings."""

    def __init__(self, embeddings, lengths):
        chunks = embeddings.split(lengths, dim=1)
        for chunk in chunks:
            if not torch.equal(chunk.view(torch.int16), chunk[:, :1].expand_as(chunk).view(torch.int16)):
                raise ValueError("Scale embeddings differ within a grid")
        self.rows = torch.stack([chunk[:, 0] for chunk in chunks], dim=1)
        self.slices = {}
        start = 0
        for index, length in enumerate(lengths):
            self.slices[(start, start + length)] = index
            start += length

    def __getitem__(self, key):
        batch, span = key
        if batch != slice(None) or span.step is not None:
            raise ValueError("Expected a complete HART scale")
        start = span.start or 0
        index = self.slices[(start, span.stop)]
        return self.rows[:, index:index + 1].expand(-1, span.stop - start, -1)


class GenerationBundle:
    """One evaluator worker owns the model and its caches for its entire lifetime."""

    def __init__(self, model):
        self.model = model
        self.diffusion = model.diffloss.gen_diffusion
        self._original_loop = self.diffusion.p_sample_loop
        self.levels = None
        self.coefficients = None
        self.timesteps = None
        self.calls = Counter()
        if (tuple(model.patch_nums) != (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)
                or model.pos_1LC is not None or model.first_l != 300 or model.training
                or self.diffusion.num_timesteps != 8
                or self.diffusion.model_mean_type != ModelMeanType.EPSILON
                or self.diffusion.model_var_type != ModelVarType.LEARNED_RANGE):
            raise ValueError("Optimized inference requires the 1024px HART checkpoint")

    def _resize(self, x, side):
        if (tuple(x.shape[-2:]) != (64, 64) or x.dtype != torch.float16 or x.device.type != "mps"
                or not x.is_contiguous() or x.storage_offset() or side not in (3, 5, 7, 9, 12, 21, 27, 36, 48)):
            return F.interpolate(x.float().cpu(), size=(side, side), mode="area").to(device=x.device, dtype=x.dtype)
        out = x.new_empty((*x.shape[:2], side, side))
        _kernels().pool(out, x, side, threads=out.numel())
        self.calls["metal_area"] += 1
        return out

    def _sample(self, logits_BlV, top_k=0, top_p=0.0, rng=None, num_samples=1):
        if (logits_BlV.shape in ((1, 2304, 4096), (1, 4096, 4096)) and logits_BlV.dtype == torch.float32
                and logits_BlV.device.type == "mps" and logits_BlV.is_contiguous()
                and not logits_BlV.storage_offset() and top_k == 300 and top_p == 0):
            _kernels().select_mask(logits_BlV, 4096, top_k, threads=logits_BlV.size(1) * 256, group_size=256)
            top_k = 0
            self.calls["radix_top_k"] += 1
        return sample_with_top_k_top_p_(logits_BlV, rng=rng, top_k=top_k, top_p=top_p, num_samples=num_samples)

    def _posterior(self, denoise, shape, noise, *, clip_denoised, model_kwargs, progress, temperature):
        if not (tuple(shape) == tuple(noise.shape) and noise.ndim == 2 and shape[0] == 8192
                and clip_denoised and not progress and noise.device.type == "mps"
                and model_kwargs.get("cfg_scale", 1) != 1):
            return self._original_loop(denoise, shape, noise, clip_denoised=clip_denoised,
                                       model_kwargs=model_kwargs, progress=progress, temperature=temperature)
        gd = self.diffusion
        if self.coefficients is None:
            coefficients = np.stack((gd.posterior_log_variance_clipped, np.log(gd.betas),
                                     gd.sqrt_recip_alphas_cumprod, gd.sqrt_recipm1_alphas_cumprod,
                                     gd.posterior_mean_coef1, gd.posterior_mean_coef2), axis=1).astype(np.float32)
            self.coefficients = torch.from_numpy(coefficients).to(noise.device) + 0.0
            self.timesteps = [torch.full((shape[0],), t, dtype=torch.long, device=noise.device) for t in gd.timestep_map]
        self.calls["posterior"] += 1
        x = noise
        for step in reversed(range(gd.num_timesteps)):
            eps, values = denoise(x, self.timesteps[step], **model_kwargs).split(x.shape[1], dim=1)
            min_log, max_log, recip, recip_m1, coef1, coef2 = self.coefficients[step].view(6, 1, 1).unbind()
            frac = (values + 1) / 2
            log_variance = frac * max_log + (1 - frac) * min_log
            x0 = (recip * x - recip_m1 * eps).clamp(-1, 1)
            mean = coef1 * x0 + coef2 * x
            # The last draw still advances the generator, even with its zero weight.
            z = torch.randn_like(x)
            x = mean + float(step != 0) * torch.exp(0.5 * log_variance) * z * temperature
        return x

    @contextmanager
    def enabled(self):
        model = self.model
        original_embed = model.lvl_embed.forward

        def embed(ids):
            if ids is not model.lvl_1L or not torch.is_inference_mode_enabled():
                return original_embed(ids)
            if self.levels is None:
                values = original_embed(ids)
                if values.dtype != torch.float16:
                    raise ValueError("Expected FP16 level embeddings")
                self.levels = ScaleRows(values, [model.first_l, *(n * n for n in model.patch_nums[1:])])
            self.calls["level_rows"] += 1
            return self.levels

        with ExitStack() as restore:
            restore.enter_context(patch.object(model.lvl_embed, "forward", embed))
            restore.enter_context(patch.object(self.diffusion, "p_sample_loop", self._posterior))
            restore.enter_context(patch.object(generator, "sample_with_top_k_top_p_", self._sample))
            restore.enter_context(patch.object(quant, "area_resize_on_device", self._resize))
            restore.enter_context(patch.object(model.vae_quant_proxy[0], "use_device_resize", True))
            yield
