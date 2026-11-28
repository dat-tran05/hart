"""Compare repeat-zero images from two smoke-evaluation manifests.

This is intentionally a regression signal, not a claim of pixel-identical
cross-backend output.  CUDA and MPS may legitimately diverge at FP16.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def samples_by_key(manifest: dict) -> dict[tuple[str, int], dict]:
    return {
        (sample["id"], int(sample["seed"])): sample
        for sample in manifest["samples"]
        if sample["repeat"] == 0
    }


def read_image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True, help="CUDA or known-good manifest.json")
    parser.add_argument("--candidate", type=Path, required=True, help="MPS manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = samples_by_key(json.loads(args.reference.read_text(encoding="utf-8")))
    candidate = samples_by_key(json.loads(args.candidate.read_text(encoding="utf-8")))
    common = sorted(reference.keys() & candidate.keys())
    if not common:
        raise ValueError("The manifests have no common (id, seed) repeat-zero samples.")

    comparisons = []
    for key in common:
        expected = read_image(reference[key]["image_path"])
        actual = read_image(candidate[key]["image_path"])
        difference = actual - expected
        mse = float(np.mean(difference**2))
        cosine = float(np.dot(expected.ravel(), actual.ravel()) / (np.linalg.norm(expected) * np.linalg.norm(actual)))
        comparisons.append({"id": key[0], "seed": key[1], "mse_256px": mse, "psnr_256px": float("inf") if mse == 0 else 10 * math.log10(1 / mse), "rgb_cosine_256px": cosine})

    summary = {
        "paired_samples": len(comparisons),
        "mean_mse_256px": float(np.mean([item["mse_256px"] for item in comparisons])),
        "mean_rgb_cosine_256px": float(np.mean([item["rgb_cosine_256px"] for item in comparisons])),
        "samples": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Compared {len(comparisons)} prompt/seed pairs in {args.output}")


if __name__ == "__main__":
    main()
