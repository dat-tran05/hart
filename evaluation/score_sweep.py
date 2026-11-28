"""Compute paired CLIP image/prompt cosine scores for a completed batch sweep configuration."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from transformers import CLIPModel, CLIPProcessor

from eval_prompt import prompt_cosines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path, help="A completed sweep folder, e.g. samples/batch-sweep-.../b1-decode1")
    parser.add_argument("--model", default="checkpoints/clip-vit-base-patch32")
    args = parser.parse_args()
    folder = args.configuration
    results = json.loads((folder.parent / "results.json").read_text())
    completed = any(
        folder.name == f"b{run['batch_size']}-decode{run['decoder_chunk']}" and "images_per_second" in run
        for run in results["runs"]
    )
    if not completed:
        parser.error(f"No completed run for {folder}")
    records = results.get("prompt_records")
    if records is None:
        records = [dict(prompt=prompt, id=str(i)) for i, prompt in enumerate(results["prompts"])]
    torch.set_num_threads(2)
    model = CLIPModel.from_pretrained(args.model).eval()
    processor = CLIPProcessor.from_pretrained(args.model)
    scores = []
    for i, record in enumerate(records):
        image = folder / f"{i:02}.png"
        cosine, = prompt_cosines(model, processor, image, [record["prompt"]])
        scores.append({"id": record["id"], "image": image.name, "cosine": cosine})
    report = {
        "clip_model": args.model, "mean_clip_cosine": mean(row["cosine"] for row in scores),
        "samples": scores,
    }
    (folder / "clip.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(scores)} images, mean CLIP cosine {report['mean_clip_cosine']:.4f}")


if __name__ == "__main__":
    main()
