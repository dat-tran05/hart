"""Measure warm HART throughput over a fixed prompt set on Apple Silicon."""
import argparse
import gc
import json
import statistics
import tempfile
import time
from pathlib import Path
from threading import Event, Thread

import torch

from evaluation.run_smoke import read_jsonl
from hart.modules.networks.basic_hart import get_position_ids
from sample_mps import add_model_arguments, generate_batch, load_models, save_images

PROMPTS = (
    "A red bicycle leaning against a blue wall",
    "A white owl perched on a snow-covered branch",
    "A yellow sailboat on a calm lake at sunrise",
    "A ceramic bowl of oranges on a wooden kitchen table",
    "A steam locomotive crossing a stone bridge in autumn",
    "A black cat asleep on a green velvet sofa",
    "An astronaut standing beside a small lunar rover",
    "A glass vase of sunflowers beside an open window",
)


def measure_memory(models, prompts, args, chunk, seed):
    # Sample during a separate warm-up batch so polling cannot affect timed trials.
    peaks = {"before_decoder": 0, "decoder": 0}
    phase = "before_decoder"
    stop = Event()

    def sample():
        stage = phase
        peaks[stage] = max(peaks[stage], torch.mps.driver_allocated_memory())

    def poll():
        while not stop.wait(0.01):
            sample()

    def enter_decoder(module, inputs):
        nonlocal phase
        if phase != "decoder":
            torch.mps.synchronize()
            sample()
            phase = "decoder"

    handle = models[0].vae_proxy[0].decoder.register_forward_pre_hook(enter_decoder)
    worker = Thread(target=poll)
    sample()
    worker.start()
    try:
        images = generate_batch(models, prompts, args, seed, chunk)
        torch.mps.synchronize()
        sample()
        del images
    finally:
        stop.set()
        worker.join()
        handle.remove()
    return {stage: round(size / 2**30, 3) for stage, size in peaks.items()}


def benchmark(models, args, batch, chunk, folder, records):
    peaks = measure_memory(models, [r["prompt"] for r in records[:batch]], args, chunk, records[0]["seed"])
    batch_seconds = []
    elapsed = []
    for trial in range(args.trials):
        total = 0.0
        for start in range(0, len(records), batch):
            prompts = [r["prompt"] for r in records[start:start + batch]]
            torch.mps.synchronize()
            begin = time.perf_counter()
            images = generate_batch(models, prompts, args, records[start]["seed"], chunk)
            torch.mps.synchronize()
            duration = time.perf_counter() - begin
            batch_seconds.append(duration)
            total += duration
            if trial == args.trials - 1:
                if images.shape != (len(prompts), 3, 1024, 1024):
                    raise ValueError(f"Unexpected image shape {tuple(images.shape)}")
                if not torch.isfinite(images).all().item():
                    raise ValueError("Nonfinite output")
                for offset in range(len(prompts)):
                    save_images(images[offset:offset + 1], folder / f"{start + offset:02}.png")
            del images
        elapsed.append(total)
        print(f"Trial {trial + 1}: {total:.3f} s for {len(records)} prompts", flush=True)
    seconds = statistics.median(elapsed)
    result = dict(trial_seconds=elapsed, batch_seconds=batch_seconds,
                  images_per_second=len(records) / seconds, sampled_peak_driver_gib=peaks)
    if batch == 1:
        result["median_single_image_seconds"] = statistics.median(batch_seconds)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--prompts", help="JSONL with id, prompt and seed; defaults to the original eight prompts")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--decoder-chunks", type=int, nargs="+", default=[0, 1],
                        help="0 decodes the full transformer batch at once")
    parser.add_argument("--trials", type=int, default=1, help="complete prompt-set passes")
    args = parser.parse_args()
    if args.trials < 1 or any(b not in (1, 2, 4, 8) for b in args.batch_sizes):
        parser.error("use positive trials and batch sizes from 1, 2, 4, 8")
    if min(args.decoder_chunks) < 0:
        parser.error("decoder chunk sizes must be nonnegative")
    if args.prompts:
        records = read_jsonl(Path(args.prompts))
    else:
        records = [dict(id=str(i), prompt=p, seed=args.seed + i) for i, p in enumerate(PROMPTS)]
    if any(len(records) % batch for batch in args.batch_sizes):
        parser.error("choose batch sizes that evenly divide the prompt count")
    if not torch.backends.mps.is_available():
        parser.exit(1, "Metal is unavailable to this process. Run in a GPU-enabled Mac terminal.\n")
    Path("samples").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="batch-sweep-", dir="samples"))
    results = dict(settings=vars(args), prompts=[r["prompt"] for r in records], prompt_records=records,
                   torch_version=str(torch.__version__),
                   recommended_driver_gib=torch.mps.recommended_max_memory() / 2**30, runs=[])
    print(f"Results: {root}", flush=True)
    models = load_models(args)
    for batch in args.batch_sizes:
        for chunk in dict.fromkeys(c if c < batch else 0 for c in args.decoder_chunks):
            label = f"b{batch}-decode{chunk or batch}"
            print(f"Running {label}", flush=True)
            get_position_ids.cache_clear()
            gc.collect()
            torch.mps.empty_cache()
            entry = dict(batch_size=batch, decoder_chunk=chunk or batch)
            try:
                entry.update(benchmark(models, args, batch, chunk, root / label, records))
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                entry["error"] = str(exc)
            if "error" in entry:
                for block in models[0].blocks:
                    block.attn.kv_caching(False)
            results["runs"].append(entry)
            (root / "results.json").write_text(json.dumps(results, indent=2))
            print(entry, flush=True)


if __name__ == "__main__":
    main()
