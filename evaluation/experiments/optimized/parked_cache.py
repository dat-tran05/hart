"""Temporarily keep the last twelve HART attention histories on the CPU."""
from contextlib import ExitStack, contextmanager

import torch


class ParkedAttentionCaches:
    def __init__(self, model, skipped_final_blocks=()):
        if len(model.blocks) != 24 or tuple(model.patch_nums[-2:]) != (48, 64):
            raise ValueError("Cache parking requires the 24-block 1024px HART checkpoint")
        self.layers = [block.attn for i, block in enumerate(model.blocks) if i >= 12 and i not in skipped_final_blocks]
        self.last = len(model.patch_nums) - 1
        self.parked = {}
        self.offloads = 0
        self.restores = 0
        self.requests = 0

    def _offload(self, layer, args, kwargs, result):
        if kwargs.get("si") != self.last - 1:
            return
        tensors = (layer.cached_k, layer.cached_v)
        if layer in self.parked or any(
            t is None or t.device.type != "mps" or t.dtype != torch.float16
            or t.shape not in ((1, 24, 5654, 64), (2, 24, 5654, 64)) or not t.is_contiguous()
            for t in tensors
        ):
            raise RuntimeError("Unexpected penultimate-grid KV state")
        self.parked[layer] = tuple(t.to("cpu", non_blocking=True) for t in tensors)
        layer.cached_k = layer.cached_v = None
        self.offloads += 1

    def _restore(self, layer, args, kwargs):
        if kwargs.get("si") != self.last:
            return
        if layer is self.layers[0]:
            # The host buffers must be complete before Metal reads them back.
            torch.mps.synchronize()
        pair = self.parked.pop(layer)
        batch = (kwargs["x"] if "x" in kwargs else args[0]).shape[0]
        layer.cached_k, layer.cached_v = (t[:batch].to("mps", non_blocking=True) for t in pair)
        self.restores += 1

    @contextmanager
    def enabled(self):
        if self.parked:
            raise RuntimeError("Previous request retained KV tensors")
        before = (self.offloads, self.restores)
        try:
            with ExitStack() as hooks:
                for layer in self.layers:
                    hooks.enter_context(layer.register_forward_pre_hook(self._restore, with_kwargs=True))
                    hooks.enter_context(layer.register_forward_hook(self._offload, with_kwargs=True))
                yield
            if self.parked or (self.offloads-before[0], self.restores-before[1]) != (len(self.layers), len(self.layers)):
                raise RuntimeError("Request did not park and restore all active KV pairs")
            self.requests += 1
        except BaseException:
            try:
                torch.mps.synchronize()
            finally:
                self.parked.clear()
                for layer in self.layers:
                    layer.kv_caching(False)
            raise
