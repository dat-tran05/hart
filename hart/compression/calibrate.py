r"""Record calibration statistics for pruning and AWQ.

    python -m hart.compression.calibrate --scope blocks --max-samples 512 \
        --model-path checkpoints/hart-0.7b-1024px/llm \
        --text-model-path checkpoints/Qwen2-VL-1.5B-Instruct \
        --prompts evaluation/prompts/calib20.jsonl \
        --output checkpoints/calibration/calib20.pt

The reported W4A16 runs used --scope blocks. The default is --scope all.
Keep calibration prompts separate from every evaluation set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.dataset.inference import encode, generate_from_context
from evaluation.runner import load_models, resolve_device

from .calibration import ActivationCollector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--text-model-path", default="checkpoints/Qwen2-VL-1.5B-Instruct")
    parser.add_argument("--prompts", type=Path, default=Path("evaluation/prompts/calib20.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/calibration/calib20.pt"))
    parser.add_argument("--scope", choices=("blocks", "all"), default="all")
    parser.add_argument("--max-samples", type=int, default=512, help="input rows kept per layer for the AWQ search")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N prompts")
    parser.add_argument("--cfg", type=float, default=4.5)
    parser.add_argument("--max-token-length", type=int, default=300)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--hessian", action="store_true",
                        help="also accumulate X^T X per layer input for GPTQ (adds ~2.3 GB to the file)")
    args = parser.parse_args()

    records = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]
    device = resolve_device("auto")
    dtype = torch.float16 if device.type != "cpu" else torch.float32
    model, text_model, tokenizer = load_models(args.model_path, args.text_model_path, device, dtype, args.use_ema)

    # Encode every prompt, then free the ~3 GB text encoder so HART does not swap on 16 GB Macs.
    contexts = [encode(text_model, tokenizer, r["prompt"], device, dtype, args.max_token_length)[0] for r in records]
    del text_model, tokenizer
    import gc
    gc.collect()
    torch.mps.empty_cache()
    model.release_final_kv = True

    collector = ActivationCollector(model, scope=args.scope, max_samples=args.max_samples, hessian=args.hessian)
    started = perf_counter()
    for i, record in enumerate(records):
        image, _ = generate_from_context(model, contexts[i], int(record.get("seed", 1)), device, dtype, args.cfg)
        del image
        print(f"[{i + 1}/{len(records)}] {record['id']} ({perf_counter() - started:.0f}s)", flush=True)
    collector.remove()

    payload = collector.export()
    payload["meta"] = {
        "prompts": str(args.prompts), "prompt_ids": [r["id"] for r in records], "scope": args.scope,
        "max_samples": args.max_samples, "hessian": args.hessian, "cfg": args.cfg, "dtype": str(dtype), "model_path": args.model_path,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved statistics for {len(payload['stats'])} layer inputs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
