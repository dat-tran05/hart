"""Batch-one FP16 inference on an evaluator-owned HART and Qwen checkpoint."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from hart.modules.networks import mps_late_kv

from . import attention, diffusion, vae
from .cfg import Snapshot
from .generation import GenerationBundle
from .generation_memory import CheckpointLinear
from .parked_cache import ParkedAttentionCaches
from .text import PrefixEncoder


class OptimizedInference:
    """Keep reusable conditioning and sampling state across one worker's requests."""

    def __init__(self, models):
        self.model, self.text_model, tokenizer = models
        # Probe once before warmup or timing. Record each machine's selection.
        self.metal_kernels = {}
        for name, probe in (("rotary_kv_append", mps_late_kv.load_kernels),
                            ("late_attention", attention.load_kernels)):
            kernels, reason = probe()
            self.metal_kernels[name] = {"available": kernels is not None, "reason": reason}
        self.encode = PrefixEncoder(self.text_model, tokenizer)
        self.time_cache = diffusion.TimestepCache()
        self.snapshot = Snapshot(self.model, compact_rows=True)
        self.generation = GenerationBundle(self.model)
        self.parked = ParkedAttentionCaches(self.model)

    @contextmanager
    def enabled(self):
        with ExitStack() as stack:
            stack.enter_context(diffusion.install(
                self.model, "condition+shared_silu+timestep+norm_mod_half", time_cache=self.time_cache
            ))
            stack.enter_context(vae.install(self.model, "vae-stats-split"))
            stack.enter_context(patch.object(self.model, "mps_late_kv", "compact", create=True))
            stack.enter_context(attention.install(self.model))
            stack.enter_context(self.snapshot.enabled())
            stack.enter_context(self.generation.enabled())
            stack.enter_context(self.parked.enabled())
            yield

    def measurements(self):
        vae_model = self.model.vae_proxy[0]
        embeddings = self.text_model.get_input_embeddings()
        streamed = [m for m in self.text_model.modules() if isinstance(m, CheckpointLinear)]
        return {
            "metal_kernel_preflight": self.metal_kernels,
            "generation_memory": {
                "snapshot": self.snapshot.witness,
                "training_mask_omitted": self.model.attn_bias_for_masking is None,
                "release_scale_logits": self.model.release_scale_logits,
                "qwen_embedding_parameter_bytes": sum(p.numel() * p.element_size() for p in embeddings.parameters()),
                "qwen_rotary_modules": len({id(layer.self_attn.rotary_emb) for layer in self.text_model.layers}),
                "decode_only_vae": not hasattr(vae_model, "encoder") and not hasattr(vae_model, "quant_conv"),
                "parked_caches": {
                    "requests": self.parked.requests, "offloads": self.parked.offloads, "restores": self.parked.restores,
                },
                "qwen_mapped_matrices": len(streamed),
                "qwen_projection_calls": [m.calls for m in streamed],
            },
            "generation_bundle_calls_including_warmup": dict(self.generation.calls),
        }
