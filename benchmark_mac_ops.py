"""Compare two HART inference operations at batch size one using synthetic inputs."""
import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from hart.modules.models.autoencoder.quantize.hart_hybrid_quantize import area_resize_on_device
from hart.modules.networks.basic_hart import LlamaAttention


SCALES = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)


def compare_times(reference, candidate, device, repeats):
    samples = [[], []]
    for trial in range(repeats + 1):
        order = (0, 1) if trial % 2 == 0 else (1, 0)
        for i in order:
            if device.type == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            (reference, candidate)[i]()
            if device.type == "mps":
                torch.mps.synchronize()
            if trial:
                samples[i].append(1000 * (time.perf_counter() - start))
    return tuple(round(statistics.median(s), 3) for s in samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(1)
    sizes = [s for s in SCALES if 64 % s]
    def resize_ref(x, n):
        return F.interpolate(x.float().cpu(), (n, n), mode="area").to(x)

    worst = 0.0
    for _ in range(4):
        x = torch.randn(1, 32, 64, 64, dtype=torch.float16, device=device)
        for n in sizes:
            ref, opt = resize_ref(x, n), area_resize_on_device(x, n)
            torch.testing.assert_close(opt, ref, atol=0.001, rtol=0.001)
            worst = max(worst, (opt - ref).abs().max().item())
    print("Resize, 4 inputs x 9 sizes, max absolute FP16 error:", worst)
    print("Nine resizes, median ms (reference, candidate):", compare_times(
        lambda: [resize_ref(x, n) for n in sizes],
        lambda: [area_resize_on_device(x, n) for n in sizes], device, args.repeats))

    attn = LlamaAttention(0, SCALES, embed_dim=1536, num_heads=24,
                          context_token=300, flash_if_available=False)
    lengths = [300] + [s * s for s in SCALES[1:]]
    chunks = [(torch.randn(2, 24, n, 64, device=device, dtype=torch.float16),
               torch.randn(2, 24, n, 64, device=device, dtype=torch.float16)) for n in lengths]

    def append_all(static, check=False):
        attn.kv_caching(True)
        k = v = None
        offset = 0
        for next_k, next_v in chunks:
            if static:
                k, v = attn._append_static_kv(next_k, next_v, 2)
            elif k is None:
                k, v = next_k, next_v
            else:
                k = torch.cat((k, next_k), 2)
                v = torch.cat((v, next_v), 2)
            if check:
                for result, chunk in ((k, next_k), (v, next_v)):
                    assert torch.equal(result[:, :, offset:], chunk)
                assert k.size(2) == offset + next_k.size(2)
            offset += next_k.size(2)
        attn.kv_caching(False)
        return k, v

    reference = append_all(False)
    result = append_all(True, check=True)
    assert all(torch.equal(a, b) for a, b in zip(reference, result))
    del reference, result
    print("KV cache, all 14 stages of one layer: final keys and values identical")
    print("KV append only, median ms (concatenate, preallocate):", compare_times(
        lambda: append_all(False), lambda: append_all(True), device, args.repeats))


if __name__ == "__main__":
    main()
