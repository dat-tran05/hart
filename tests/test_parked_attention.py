from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from evaluation.experiments.optimized.parked_cache import ParkedAttentionCaches


class CacheTensor:
    dtype = torch.float16
    shape = (2, 24, 5654, 64)

    def __init__(self, device, key):
        self.device = torch.device(device)
        self.key = key

    def is_contiguous(self):
        return True

    def to(self, device, *, non_blocking):
        assert non_blocking
        return CacheTensor(device, self.key)


class Attention(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index
        self.kv_caching(False)

    def kv_caching(self, enabled):
        self.cached_k = self.cached_v = None

    def forward(self, *, si):
        if si == 1:
            self.cached_k = CacheTensor("mps", (self.index, "key"))
            self.cached_v = CacheTensor("mps", (self.index, "value"))
        if si == 2:
            for tensor, name in ((self.cached_k, "key"), (self.cached_v, "value")):
                assert tensor.device.type == "mps" and tensor.key == (self.index, name)


class ParkedCacheTests(unittest.TestCase):
    def setUp(self):
        self.layers = [Attention(i) for i in range(24)]
        model = SimpleNamespace(blocks=[SimpleNamespace(attn=x) for x in self.layers], patch_nums=(36,48,64))
        self.cache = ParkedAttentionCaches(model)

    def check_hooks_removed(self):
        self.assertTrue(all(not l._forward_hooks and not l._forward_pre_hooks for l in self.layers))

    def test_repeated_requests_restore_the_correct_buffers(self):
        with patch("torch.mps.synchronize") as synchronize:
            for _ in range(2):
                with self.cache.enabled():
                    for layer in self.layers:
                        layer(si=1)
                    self.assertTrue(all(layer.cached_k is not None for layer in self.layers[:12]))
                    self.assertTrue(all(layer.cached_k is None for layer in self.layers[12:]))
                    for layer in self.layers:
                        layer(si=2)
                self.check_hooks_removed()
        self.assertEqual((self.cache.requests, self.cache.offloads, self.cache.restores), (2,24,24))
        self.assertEqual(synchronize.call_count, 2)

    def test_failure_after_a_partial_restore_releases_all_tensors(self):
        with patch("torch.mps.synchronize") as synchronize:
            with self.assertRaisesRegex(ValueError, "interrupted"):
                with self.cache.enabled():
                    for layer in self.layers:
                        layer(si=1)
                    self.layers[12](si=2)
                    raise ValueError("interrupted")
        self.assertEqual(synchronize.call_count, 2)
        self.assertFalse(self.cache.parked)
        self.assertTrue(all(layer.cached_k is layer.cached_v is None for layer in self.layers[12:]))
        self.check_hooks_removed()
