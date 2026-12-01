"""Per-block sensitivity scan for structured FFN pruning (the HART analogue of Lab 2's scan).

Lab 2 pruned one layer at a time and measured perplexity. A HART image takes
~13 s, so a full end-to-end scan (24 blocks x many ratios x many prompts) is
too slow. Instead, for every block and ratio this prunes only that block's FFN
and measures the relative change of the FFN output on the real calibration
inputs captured for that block:

    error = mean over tokens t of ||FFN_pruned(x_t) - FFN(x_t)|| / ||FFN(x_t)||

The per-token mean matters: blocks 0-1 carry a few "massive activation" tokens
whose outputs are ~15x larger than typical. With a whole-matrix (Frobenius)
error those few tokens dominate, and blocks that damage most tokens still look
safe. ``--metric frobenius`` reproduces the original, misleading score.

Even per token, a local score rates blocks 0-1 as the most prunable, yet pruning
only those two blocks (others dense) destroyed dev images (CLIP 0.33 -> 0.20 on
4 prompts). Early in the network the residual stream is small, so an FFN error
there is a large change to the model state, and those blocks create the massive
activation tokens later layers rely on. Schedules therefore keep ``--protect``
blocks (default 0,1) dense.

It compares three channel rankings (Wanda + bias compensation, Wanda, magnitude)
and derives per-block schedules that hit a target average ratio while pruning
tolerant blocks harder: pick the largest ratio in each block whose error stays
under a shared threshold, and binary-search the threshold. The schedules are
JSON files usable as ``schedule=<file>`` in a recipe.

    python -m hart.compression.sensitivity --calibration checkpoints/calibration/calib20.pt \
        --output-dir samples/sensitivity
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from hart.modules.models.transformer import HARTForT2I

from .pruning import prune_ffn_channels_
from .recipe import load_calibration

CRITERIA = ("wanda+comp", "wanda", "magnitude")


@torch.no_grad()
def relative_error(out, reference, metric):
    if metric == "frobenius":
        return ((out - reference).norm() / reference.norm()).item()
    return ((out - reference).norm(dim=1) / reference.norm(dim=1).clamp(min=1e-6)).mean().item()


def scan(model, stats, ratios, device, metric="token"):
    hidden = model.blocks[0].ffn.down_proj.in_features
    results = {c: [] for c in CRITERIA}
    for i, block in enumerate(model.blocks):
        ffn = block.ffn
        x = stats[f"blocks.{i}.ffn.gate_proj"]["samples"].to(device, torch.float32)
        down_stats = stats[f"blocks.{i}.ffn.down_proj"]
        gate = ffn.gate_proj.weight.to(device, torch.float32)
        up = ffn.up_proj.weight.to(device, torch.float32)
        down = ffn.down_proj.weight.to(device, torch.float32)
        h = F.silu(x @ gate.T) * (x @ up.T)  # down_proj input, [rows, hidden]
        reference = h @ down.T
        act_norm = down_stats["l2_norm"].to(device, torch.float32)
        act_mean = down_stats["mean"].to(device, torch.float32)
        scores = {
            "wanda": down.norm(dim=0) * act_norm,
            "magnitude": down.norm(dim=0) * gate.norm(dim=1) * up.norm(dim=1),
        }
        for criterion in CRITERIA:
            score = scores["wanda" if criterion.startswith("wanda") else "magnitude"]
            order = score.argsort(descending=True)
            row = []
            for ratio in ratios:
                keep = hidden - int(round(hidden * ratio))
                kept = order[:keep]
                removed = order[keep:]
                out = h[:, kept] @ down[:, kept].T
                if criterion == "wanda+comp" and removed.numel():
                    out = out + down[:, removed] @ act_mean[removed]
                row.append(relative_error(out, reference, metric))
            results[criterion].append(row)
        print(f"block {i:2d}: wanda+comp error at 25% = {results['wanda+comp'][i][ratios.index(0.25)]:.4f}", flush=True)
    return results


@torch.no_grad()
def check_against_pruner(model, stats, results, ratios, device, metric="token"):
    """The scan's fast math must agree with the real pruning code."""
    block = 0
    ratio = 0.25
    ffn = copy.deepcopy(model.blocks[block].ffn).to(device, torch.float32)
    x = stats[f"blocks.{block}.ffn.gate_proj"]["samples"].to(device, torch.float32)
    reference = ffn(x)
    down_stats = stats[f"blocks.{block}.ffn.down_proj"]
    prune_ffn_channels_(ffn, ratio, down_stats["l2_norm"], down_stats["mean"], "wanda", True)
    error = relative_error(ffn(x), reference, metric)
    expected = results["wanda+comp"][block][ratios.index(ratio)]
    assert abs(error - expected) < 1e-3 * max(1.0, expected), (error, expected)
    return error


def schedule_for(errors, ratios, target, cap, protect=()):
    """Largest ratio per block under a shared error threshold, averaging ~target.

    Blocks in ``protect`` stay dense. The local FFN error cannot see that blocks 0-1
    matter far more than their own output change suggests (see module docstring).
    """
    allowed = [r for r in ratios if r <= cap]

    def ratios_at(threshold):
        return [0.0 if i in protect else
                max(r for r, e in zip(ratios, row) if r in allowed and (e <= threshold or r == 0))
                for i, row in enumerate(errors)]

    low, high = 0.0, max(max(row) for row in errors)
    for _ in range(60):
        mid = (low + high) / 2
        if sum(ratios_at(mid)) / len(errors) < target:
            low = mid
        else:
            high = mid
    chosen = ratios_at(high)
    return chosen, high


def plot_heatmap(errors, ratios, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(errors, aspect="auto", cmap="magma_r", origin="upper",
                      extent=(ratios[0], ratios[-1], len(errors) - 0.5, -0.5))
    ax.set_xlabel("FFN channels pruned in this block (others dense)")
    ax.set_ylabel("transformer block")
    ax.set_yticks(range(0, len(errors), 2))
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="relative FFN output error")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_criteria(results, ratios, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    means = {c: [sum(row[j] for row in results[c]) / len(results[c]) for j in range(len(ratios))] for c in CRITERIA}
    labels = {"wanda+comp": "Wanda + bias compensation", "wanda": "Wanda", "magnitude": "magnitude"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for criterion in CRITERIA:
        ax.plot(ratios, means[criterion], label=labels[criterion], linewidth=2)
    ax.set_xlabel("FFN channels pruned (one block at a time)")
    ax.set_ylabel("relative FFN output error, mean over 24 blocks")
    ax.set_title("Channel ranking criteria")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return means


def plot_schedules(schedules, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / max(1, len(schedules))
    for k, (target, info) in enumerate(schedules.items()):
        blocks = range(len(info["ratios"]))
        ax.bar([b + (k - (len(schedules) - 1) / 2) * width for b in blocks], info["ratios"], width,
               label=f"average {float(target):.0%}")
    ax.set_xlabel("transformer block")
    ax.set_ylabel("FFN channels pruned")
    ax.set_xticks(range(0, len(next(iter(schedules.values()))["ratios"]), 2))
    ax.set_title("Sensitivity-guided pruning schedules")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default="checkpoints/hart-0.7b-1024px/llm")
    parser.add_argument("--calibration", type=Path, default=Path("checkpoints/calibration/calib20.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("samples/sensitivity"))
    parser.add_argument("--targets", default="0.1,0.2,0.3", help="average FFN ratios to build schedules for")
    parser.add_argument("--metric", choices=("token", "frobenius"), default="token",
                        help="mean per-token relative error (default) or whole-matrix error")
    parser.add_argument("--protect", default="0,1", help="comma-separated blocks to keep dense in schedules")
    parser.add_argument("--cap", type=float, default=0.5, help="largest ratio any single block may get")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    stats = load_calibration(args.calibration)["stats"]
    model = HARTForT2I.from_pretrained(args.model_path).eval()
    hidden = model.blocks[0].ffn.down_proj.in_features
    step = 128 / hidden  # ratios that keep the width a multiple of 128
    ratios = [round(k * step, 6) for k in range(int(0.75 / step) + 1)]

    results = scan(model, stats, ratios, device, args.metric)
    check_error = check_against_pruner(model, stats, results, ratios, device, args.metric)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for criterion in CRITERIA:
        plot_heatmap(results[criterion], ratios, args.output_dir / f"heatmap-{criterion}.png",
                     f"Per-block FFN pruning sensitivity ({criterion})")
    means = plot_criteria(results, ratios, args.output_dir / "criteria.png")

    schedules = {}
    for target in (float(t) for t in args.targets.split(",")):
        protect = {int(b) for b in args.protect.split(",") if b != ""}
        chosen, threshold = schedule_for(results["wanda+comp"], ratios, target, args.cap, protect)
        path = args.output_dir / f"schedule-ffn{int(round(target * 100))}.json"
        path.write_text(json.dumps({"ffn": chosen, "target": target, "threshold": threshold}, indent=1))
        schedules[str(target)] = {"file": str(path), "ratios": chosen, "mean": sum(chosen) / len(chosen),
                                  "threshold": threshold}
        print(f"target {target:.2f}: mean {sum(chosen) / len(chosen):.3f}, per-block {[round(r, 3) for r in chosen]}")

    plot_schedules(schedules, args.output_dir / "schedules.png")
    (args.output_dir / "sensitivity.json").write_text(json.dumps({
        "metric": args.metric, "ratios": ratios, "errors": results, "mean_error_by_criterion": means,
        "pruner_check_error_block0_25pct": check_error, "schedules": schedules,
    }, indent=1))
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
