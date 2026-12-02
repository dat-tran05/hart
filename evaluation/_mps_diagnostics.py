"""Baseline diagnostics used by the profile_mps command."""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import transformers


REPO = Path(__file__).resolve().parents[1]
CONFIGURATIONS = (
    ("fp16-noema", "float16", False),
    ("fp16-ema", "float16", True),
    ("fp32-ema", "float32", True),
)


def record_environment(directory, args):
    directory.mkdir()
    commands = {
        "git-commit": ["git", "rev-parse", "HEAD"],
        "git-status": ["git", "status", "--short"],
        "git-diff-stat": ["git", "diff", "--stat"],
        "macos-version": ["sw_vers"],
        "mac-hardware": ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType"],
    }
    for name, command in commands.items():
        with (directory / f"{name}.txt").open("w") as output:
            subprocess.run(command, cwd=REPO, stdout=output, check=True)
    (directory / "python-packages.txt").write_text(
        f"Python: {sys.version}\nPlatform: {platform.platform()}\nPyTorch: {torch.__version__}\n"
        f"Transformers: {transformers.__version__}\nMPS built: {torch.backends.mps.is_built()}\n"
        f"MPS available: {torch.backends.mps.is_available()}\n"
    )
    (directory / "original-pytorch-enable-mps-fallback.txt").write_text(
        os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "") + "\n"
    )
    (directory / "run-configuration.txt").write_text(
        f"Workers run with PYTORCH_ENABLE_MPS_FALLBACK unset.\nRepository: {REPO}\n"
        f"Model path: {args.model_path.resolve()}\nText model path: {args.text_model_path.resolve()}\n"
        f"Warmup: {args.warmup}\nTrials: {args.trials}\n"
    )


def validate_smoke(path, precision, use_ema):
    manifest = json.loads(path.read_text())
    config = manifest["configuration"]
    if (manifest["device"], config["precision"], config["use_ema"]) != ("mps", precision, use_ema):
        raise ValueError(f"Unexpected device, precision, or weights in {path}")
    if not manifest["samples"] or not manifest["deterministic_within_backend"]:
        raise ValueError(f"Missing or non-reproducible smoke samples in {path}")
    for sample in manifest["samples"]:
        checks = sample["checks"]
        if not checks["finite"] or (checks["width"], checks["height"]) != (1024, 1024):
            raise ValueError(f"Invalid smoke image for {sample['id']} in {path}")
        if not sample["fallback_events"]:
            raise ValueError(f"Missing fallback events for {sample['id']} in {path}")


def write_summary(root):
    lines = ["# MPS baseline diagnostics", ""]
    for name, _, _ in CONFIGURATIONS:
        profile = json.loads((root / "profiles" / f"{name}.json").read_text())
        metrics = profile["summary_seconds"]
        generation = metrics["generation"]["median"]
        fallback = metrics["cpu_area_fallback"]["median"]
        memory = profile["trials"][-1]["mps_memory"]["driver_allocated_bytes"]
        lines.extend([
            f"## {name}", "",
            f"- Median end-to-end (traced) {metrics['end_to_end']['median']:.3f} s",
            f"- Median generation {generation:.3f} s",
            f"- P95 end-to-end (traced) {metrics['end_to_end']['p95']:.3f} s",
            f"- Median CPU area fallback {fallback:.3f} s ({100 * fallback / generation:.1f}% of median generation)",
            f"- Final MPS driver allocation {memory / 2**30:.2f} GiB", "",
        ])
    lines.append("See `comparisons/fp16-vs-fp32-ema.json` for image regression metrics.")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv):
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.profile_mps diagnostics",
        description="Check baseline reproducibility and profile FP16/non-EMA, FP16/EMA and FP32/EMA on MPS.",
    )
    parser.add_argument("--model-path", required=True, type=Path, help="HART llm directory including ema_model.bin")
    parser.add_argument("--text-model-path", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("evaluation-results"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10, help="Paired profile trials per configuration")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.trials < 1:
        parser.error("--warmup must be non-negative and --trials must be positive")
    for path in (args.model_path, args.text_model_path):
        if not path.is_dir():
            parser.error(f"Checkpoint directory does not exist: {path}")
    if not (args.model_path / "ema_model.bin").is_file():
        parser.error("Diagnostics requires ema_model.bin in --model-path. For original weights alone, "
                     "run python -m evaluation.profile_mps with --no-use-ema.")
    if not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Use an Apple Silicon Mac with MPS-enabled PyTorch.")

    root = args.output_root.resolve() / datetime.now().strftime("mps-preoptimization-%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    print(f"Writing diagnostics to {root}", flush=True)
    record_environment(root / "metadata", args)
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)

    def run(module, *arguments):
        subprocess.run([sys.executable, "-m", module, *arguments], cwd=REPO, env=env, check=True)

    for name, precision, use_ema in CONFIGURATIONS:
        common = [
            "--model-path", args.model_path.resolve(),
            "--text-model-path", args.text_model_path.resolve(),
            "--precision", precision,
            "--use-ema" if use_ema else "--no-use-ema",
        ]
        smoke = root / "smoke" / name
        print(f"Checking reproducibility for {name}", flush=True)
        run("evaluation.run_smoke", *common, "--device", "mps", "--repeat", "2", "--output-dir", smoke)
        validate_smoke(smoke / "manifest.json", precision, use_ema)
        print(f"Profiling {name}", flush=True)
        run(
            "evaluation.profile_mps", *common,
            "--warmup", str(args.warmup), "--trials", str(args.trials),
            "--output", root / "profiles" / f"{name}.json",
        )

    run(
        "evaluation.compare_runs",
        "--reference", root / "smoke/fp32-ema/manifest.json",
        "--candidate", root / "smoke/fp16-ema/manifest.json",
        "--output", root / "comparisons/fp16-vs-fp32-ema.json",
    )
    write_summary(root)
    print(f"Read {root / 'summary.md'}")
