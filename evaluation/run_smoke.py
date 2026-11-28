"""Run correctness and FP16/FP32 smoke evaluations on MPS, CUDA, or CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from evaluation.runner import generate, load_models, mps_memory, resolve_device, save_image
from hart.utils.profiling import profile_events, reset_profile_events, set_profile_enabled


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            record = json.loads(line)
            if not {"id", "prompt", "seed"} <= record.keys():
                raise ValueError(f"{path}:{line_number} requires id, prompt, and seed")
            records.append(record)
    if not records:
        raise ValueError(f"No prompts found in {path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--text-model-path", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/smoke.jsonl"))
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16")
    parser.add_argument("--repeat", type=int, default=2, help="Runs per prompt; >=2 checks determinism.")
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--more-smooth", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    device = resolve_device(args.device)
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    prompts = read_jsonl(args.prompts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, args.use_ema)
    set_profile_enabled(True)

    rows: list[dict[str, Any]] = []
    first_hashes: dict[str, str] = {}
    for record in prompts:
        for repeat in range(args.repeat):
            reset_profile_events()
            images, timings = generate(model, text_model, tokenizer, [record["prompt"]], int(record["seed"]), device, dtype, args.max_token_length, args.cfg, args.more_smooth)
            image_path = args.output_dir / "images" / f"{record['id']}_seed{record['seed']}_run{repeat}.png"
            checks = save_image(images[0], image_path)
            if repeat == 0:
                first_hashes[record["id"]] = checks["sha256"]
            checks["matches_first_run"] = checks["sha256"] == first_hashes[record["id"]]
            rows.append({**record, "repeat": repeat, "image_path": str(image_path), "device": str(device), "precision": args.precision, "timings": timings, "checks": checks, "fallback_events": profile_events(), "mps_memory": mps_memory()})

    deterministic = all(row["checks"]["matches_first_run"] for row in rows)
    manifest = {"schema_version": 1, "configuration": vars(args) | {"output_dir": str(args.output_dir), "prompts": str(args.prompts)}, "device": str(device), "deterministic_within_backend": deterministic, "samples": rows}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} samples to {args.output_dir}. Same-backend deterministic: {deterministic}")


if __name__ == "__main__":
    main()
