"""Batch-one FP16 inference on an evaluator-owned HART and Qwen checkpoint."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from hart.utils import encode_prompts

from hart.modules.networks import mps_late_kv

from . import attention, diffusion, vae
from .cfg import Snapshot
from .generation import GenerationBundle
from .generation_memory import CheckpointLinear
from .parked_cache import ParkedAttentionCaches
from .text import PrefixEncoder


@dataclass(frozen=True)
class RuntimeOptions:
    """Default to the validated full bundle for existing runtime callers."""
    late_attention: bool = True
    cache_conditioning: bool = True
    optimize_diffusion: bool = True
    optimize_vae: bool = True
    compact_kv: bool = True
    park_kv: bool = True
    optimize_generation: bool = True


class OptimizedInference:
    """Keep reusable conditioning and sampling state across one worker's requests."""

    def __init__(self, models, *, skipped_final_blocks=(), options=RuntimeOptions(), cache_text_stage=True):
        self.options = options
        self.model, self.text_model, tokenizer = models
        # Probe once before warmup or timing. Record each machine's selection.
        self.metal_kernels = {}
        for name, enabled, probe in (
            ("rotary_kv_append", options.compact_kv, mps_late_kv.load_kernels),
            ("late_attention", options.late_attention, attention.load_kernels),
        ):
            if enabled:
                kernels, reason = probe()
                self.metal_kernels[name] = {"available": kernels is not None, "reason": reason}
        self.encode = PrefixEncoder(self.text_model, tokenizer) if options.cache_conditioning else encode_prompts
        self.time_cache = diffusion.TimestepCache()
        self.snapshot = Snapshot(self.model, compact_rows=True) if options.cache_conditioning and cache_text_stage else None
        self.generation = GenerationBundle(self.model) if options.optimize_generation else None
        self.parked = ParkedAttentionCaches(self.model, skipped_final_blocks) if options.park_kv else None
        self.attention_calls = {}

    @contextmanager
    def enabled(self):
        with ExitStack() as stack:
            if self.options.optimize_diffusion:
                stack.enter_context(diffusion.install(
                    self.model, "condition+shared_silu+timestep+norm_mod_half", time_cache=self.time_cache
                ))
            if self.options.optimize_vae:
                stack.enter_context(vae.install(self.model, "vae-stats-split"))
            if self.options.compact_kv:
                stack.enter_context(patch.object(self.model, "mps_late_kv", "compact", create=True))
            attn = stack.enter_context(attention.install(self.model)) if self.options.late_attention else None
            for component in (self.snapshot, self.generation, self.parked):
                if component is not None:
                    stack.enter_context(component.enabled())
            yield
        for site, count in (attn["calls"] if attn else {}).items():
            self.attention_calls[site] = self.attention_calls.get(site, 0) + count

    def text_measurements(self):
        embeddings = self.text_model.get_input_embeddings()
        streamed = [m for m in self.text_model.modules() if isinstance(m, CheckpointLinear)]
        return {
            "qwen_embedding_parameter_bytes": sum(p.numel() * p.element_size() for p in embeddings.parameters()),
            "qwen_rotary_modules": len({id(layer.self_attn.rotary_emb) for layer in self.text_model.layers}),
            "qwen_mapped_matrices": len(streamed),
            "qwen_projection_calls": [m.calls for m in streamed],
        }

    def release_text_encoder(self):
        self._released_text = self.text_measurements()
        self.encode = self.text_model = None

    def measurements(self):
        vae_model = self.model.vae_proxy[0]
        return {
            "metal_kernel_preflight": self.metal_kernels,
            "attention_calls": dict(self.attention_calls),
            "diffusion_timestep_cache_bytes": self.time_cache.resident_bytes,
            "generation_memory": {
                **(self.text_measurements() if self.text_model is not None else self._released_text),
                "snapshot": self.snapshot.witness if self.snapshot else None,
                "training_mask_omitted": self.model.attn_bias_for_masking is None,
                "release_scale_logits": getattr(self.model, "release_scale_logits", False),
                "decode_only_vae": not hasattr(vae_model, "encoder") and not hasattr(vae_model, "quant_conv"),
                "parked_caches": {
                    "requests": self.parked.requests, "offloads": self.parked.offloads, "restores": self.parked.restores,
                } if self.parked else None,
            },
            "generation_bundle_calls_including_warmup": dict(self.generation.calls) if self.generation else {},
        }
