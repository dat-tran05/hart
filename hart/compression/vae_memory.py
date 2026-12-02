"""Lower the VAE decoder's peak driver memory on MPS by releasing the allocator cache inside it.

The decoder upsamples a 64x64 latent to 1024x1024 pixels; its largest activations
are 128-256 channels at 512x512 and 1024x1024 (hundreds of MiB each). Each ResNet
block allocates new tensors of these sizes and frees the old ones, and the MPS
caching allocator keeps the freed blocks, so the driver holds about twice the
live tensor memory by the end of the decoder (memory profile, December 1).

Calling ``torch.mps.empty_cache()`` after every ResNet block of the upsampling
path returns those cached blocks to the system. It changes no arithmetic, so the
output is bit-identical; the cost is the synchronization and re-allocation.

    install(model)   # hooks on model.vae_proxy[0].decoder.up[*].block[*]
"""

from __future__ import annotations

import torch
from torch import nn


class DecoderCacheRelease:
    def __init__(self, model: nn.Module):
        decoder = model.vae_proxy[0].decoder
        self.handles = [block.register_forward_hook(lambda *_: torch.mps.empty_cache())
                        for level in decoder.up for block in level.block]

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def install(model: nn.Module) -> DecoderCacheRelease:
    return DecoderCacheRelease(model)
