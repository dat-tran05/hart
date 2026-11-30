"""Score saved MJHQ outputs on CPU after the inference workers exit."""
import math
from pathlib import Path
from statistics import mean

import torch
from PIL import Image


def prepare_references(records, source, destination):
    """Expose exactly the selected reference images to Clean-FID, even for a full dataset root."""
    if len(records) < 2:
        raise ValueError("generation FID requires at least two distinct timed prompt IDs")
    if not source or not source.is_dir():
        raise ValueError("--fid requires --reference-dir containing MJHQ images named by ID")
    required = {str(r["id"]) for r in records}
    paths = {}
    for path in source.rglob("*"):
        if path.stem in required and path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file():
            if path.stem in paths:
                raise ValueError(f"Multiple reference images for MJHQ ID {path.stem}")
            paths[path.stem] = path
    missing = required - paths.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} MJHQ references under {source}, including {min(missing)}")
    destination.mkdir()
    for i, record in enumerate(records):
        src = paths[str(record["id"])]
        (destination / f"{i:05d}{src.suffix.lower()}").symlink_to(src.resolve())


def save_quality_image(image, path):
    # Match the HART sampler and historical CLIP/FID inputs (truncate to uint8).
    if not torch.isfinite(image).all().item():
        raise ValueError(f"Nonfinite image for {path.name}")
    pixels = image.float().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


def score_images(records, folder, clip_model, references):
    scores = {"quality_sample_count": len(records)}
    expected_files = {f"{i:05d}.png" for i in range(len(records))}
    if {path.name for path in folder.glob("*.png")} != expected_files:
        raise ValueError(f"Incomplete image set in {folder}")
    torch.set_num_threads(2)
    if clip_model:
        from transformers import CLIPModel, CLIPProcessor
        from eval_prompt import prompt_cosines

        model = CLIPModel.from_pretrained(clip_model).eval()
        processor = CLIPProcessor.from_pretrained(clip_model)
        per_prompt = []
        for i, record in enumerate(records):
            path = folder / f"{i:05d}.png"
            value, = prompt_cosines(model, processor, path, [record["prompt"]])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite CLIP cosine for {record['id']}")
            per_prompt.append(dict(id=record["id"], image=path.name, cosine=value))
        scores["clip_samples"] = per_prompt
        scores["mean_clip_cosine"] = mean(row["cosine"] for row in per_prompt)
        del model, processor
    if references:
        from cleanfid import fid

        value = float(fid.compute_fid(str(folder), str(references), mode="clean", device=torch.device("cpu"),
                                      batch_size=4, num_workers=0, use_dataparallel=False))
        if not math.isfinite(value):
            raise ValueError("Clean-FID returned a nonfinite value")
        scores["generation_fid"] = value
    return scores
