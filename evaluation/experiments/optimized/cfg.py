"""Reuse the unconditional 300-token HART transformer stage on one resident checkpoint."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from itertools import chain
from unittest.mock import patch

import torch


@dataclass(frozen=True)
class _Layer:
    key: torch.Tensor
    value: torch.Tensor
    key_stride: tuple
    value_stride: tuple


def _unconditional(tensor):
    return tensor[1:2].detach().clone(memory_format=torch.contiguous_format)


def _join(conditional, unconditional, stride):
    # Packed-QKV V uses a different layout from rotated K. Keep the layout
    # the next scale would receive after ordinary two-branch text processing.
    combined = torch.empty_strided(
        (2, *conditional.shape[1:]), stride, dtype=conditional.dtype, device=conditional.device
    )
    combined[:1].copy_(conditional)
    combined[1:].copy_(unconditional)
    return combined


class Snapshot:
    """A single evaluation worker owns this checkpoint's immutable unconditional state."""

    def __init__(self, model, *, compact_rows=False):
        self.compact_rows = compact_rows
        self.model = model
        self._enabled = False
        self.builds = 0
        self.hits = 0
        self.clear()

    def clear(self):
        self._signature = None
        self._layers = ()
        self._final = None

    @property
    def witness(self):
        tensors = [v for layer in self._layers for v in (layer.key, layer.value)]
        if self._final is not None:
            tensors.append(self._final)
        return {
            "builds": self.builds,
            "hits": self.hits,
            "stored_layers": len(self._layers),
            "resident_bytes": sum(v.untyped_storage().nbytes() for v in tensors),
        }

    def _compact_repeated_rows(self):
        tensors = [t for layer in self._layers for t in (layer.key, layer.value)] + [self._final]
        candidates = [t.narrow(-2, 0, 1).clone(memory_format=torch.contiguous_format).expand_as(t) for t in tensors]
        matches = torch.stack([
            (t.view(torch.int16) == row.view(torch.int16)).all() for t, row in zip(tensors, candidates)
        ]).cpu().tolist()
        kept = [row if match else t for row, t, match in zip(candidates, tensors, matches)]
        self._layers = tuple(replace(layer, key=kept[2 * i], value=kept[2 * i + 1])
                             for i, layer in enumerate(self._layers))
        self._final = kept[-1]

    def _supported(self, batch, labels):
        model = self.model
        return (
            batch == 1 and isinstance(labels, torch.Tensor)
            and labels.device.type == "mps" and labels.dtype == torch.float16
            and labels.shape == (1, 300, 1536) and getattr(model, "context_token", None) == 300
            and getattr(model, "attn_type", None) == "llama"
            and len(model.blocks) == 24 and not model.training
            and torch.is_inference_mode_enabled() and torch.is_autocast_enabled("mps")
            and torch.get_autocast_dtype("mps") == torch.float16
            and all(not b.training and b.disable_aln and not b.shared_aln and not b.use_cross_attn
                    and not b.attn.use_static_cache and not b.attn.training and not b.ffn.training
                    for b in model.blocks)
        )

    def _state_key(self):
        model = self.model
        # Inspect only tensor metadata, never transfer a weight or activation to the CPU.
        modules = (model.blocks, model.context_embed, model.context_norm, model.lvl_embed, model.shared_ada_lin)
        tensors = [p for m in modules for p in chain(m.parameters(), m.buffers())]
        tensors.extend(t for t in (model.pos_start, model.pos_1LC, model.lvl_1L) if t is not None)
        # Inference tensors have no version counter. Fall back if their mutations cannot be tracked.
        if any(t.is_inference() for t in tensors):
            return None
        weights = tuple((id(t), t.data_ptr(), t._version, t.dtype, t.device) for t in tensors)
        settings = tuple((b.attn.use_fused_rope, b.ffn.use_fused_silu_mul, b.ln_wo_grad.use_fused_mps_tail,
                          b.ln_wo_grad.variance_epsilon, b.attn.scale) for b in model.blocks)
        return weights, settings

    @contextmanager
    def enabled(self):
        """Build on the first supported generation and reuse on subsequent calls."""
        if self._enabled:
            yield
            return
        model = self.model
        generate = model.autoregressive_infer_cfg

        def run(B, label_B, *args, **kwargs):
            if not self._supported(B, label_B):
                return generate(B, label_B, *args, **kwargs)
            key = self._state_key()
            if key is None:
                self.clear()
                return generate(B, label_B, *args, **kwargs)
            if key != self._signature:
                self.clear()

            cold = not self._layers
            captures = []
            final = None
            visited = 0

            def wrap(i, block):
                original = block.forward

                def forward(*args, **kw):
                    nonlocal final, visited
                    if kw.get("si") != 0:
                        return original(*args, **kw)
                    # HART's generator calls blocks by keyword and resets their KV state first.
                    x = kw["x"]
                    a = block.attn
                    expected = 2 if cold or i == 0 else 1
                    if (visited != i or x.shape != (expected, 300, 1536) or kw["attn_bias"] is not None
                            or kw.get("m_maskgit") is not None or not a.caching
                            or a.cached_k is not None or a.cached_v is not None):
                        raise RuntimeError("Unexpected HART text-stage state")
                    visited += 1
                    if cold:
                        hidden = original(*args, **kw)
                        captures.append(_Layer(_unconditional(a.cached_k), _unconditional(a.cached_v),
                                               a.cached_k.stride(), a.cached_v.stride()))
                        if i == len(model.blocks) - 1:
                            final = _unconditional(hidden)
                        return hidden

                    kw = kw.copy()
                    for name in ("x", "cond_BD", "context_position_ids", "context_mask"):
                        kw[name] = kw[name][:1]
                    hidden = original(*args, **kw)
                    layer = self._layers[i]
                    a.cached_k = _join(a.cached_k, layer.key, layer.key_stride)
                    a.cached_v = _join(a.cached_v, layer.value, layer.value_stride)
                    if i == len(model.blocks) - 1:
                        hidden = torch.cat((hidden, self._final), dim=0)
                    return hidden
                return forward

            with ExitStack() as stack:
                for i, block in enumerate(model.blocks):
                    stack.enter_context(patch.object(block, "forward", wrap(i, block)))
                image = generate(B, label_B, *args, **kwargs)

            if visited == len(model.blocks):
                if cold:
                    self._layers, self._final, self._signature = tuple(captures), final, key
                    if self.compact_rows:
                        self._compact_repeated_rows()
                    self.builds += 1
                else:
                    self.hits += 1
            return image

        with patch.object(model, "autoregressive_infer_cfg", run):
            self._enabled = True
            try:
                yield
            finally:
                self._enabled = False
