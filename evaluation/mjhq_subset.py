"""Build deterministic, category-balanced MJHQ-30K JSONL prompt manifests.

The manifest contains prompts only; MJHQ reference images remain on the shared
dataset drive and are needed later for FID, not for MPS performance profiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, TextIO


DATASET_REPO_ID = "playgroundai/MJHQ-30K"


def download_dataset_files(download_dir: Path, revision: str, download_reference_images: bool) -> Path:
    """Download official MJHQ files via Hugging Face without loading them in RAM."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "Downloading MJHQ requires huggingface_hub. Install project dependencies or run "
            "pip install huggingface_hub."
        ) from error

    download_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(hf_hub_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        filename="meta_data.json",
        revision=revision,
        local_dir=download_dir,
    ))
    if download_reference_images:
        # This archive is large and is deliberately opt-in. It is unnecessary
        # for profiling, but required later to calculate FID against MJHQ.
        hf_hub_download(
            repo_id=DATASET_REPO_ID,
            repo_type="dataset",
            filename="mjhq30k_imgs.zip",
            revision=revision,
            local_dir=download_dir,
        )
    return metadata_path


def load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("MJHQ meta_data.json must be an object mapping image IDs to metadata")
    records: dict[str, dict[str, Any]] = {}
    for image_id, item in raw.items():
        if not isinstance(item, dict) or not isinstance(item.get("category"), str) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Invalid MJHQ record for {image_id!r}; expected category and prompt strings")
        records[str(image_id)] = item
    return records


def excluded_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    result = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if "id" not in record:
            raise ValueError(f"{path}:{line_number} has no id field")
        result.add(str(record["id"]))
    return result


def select_prompts(metadata, per_category, seed):
    groups = defaultdict(list)
    for image_id, record in metadata.items():
        groups[record["category"]].append(image_id)
    if not groups or per_category < 1:
        raise ValueError("Provide nonempty MJHQ metadata and a positive per-category count.")
    records = []
    for category, ids in sorted(groups.items()):
        if len(ids) < per_category:
            raise ValueError(f"{category} has only {len(ids)} images")
        def rank(image_id):
            return hashlib.sha256(f"{seed}/{image_id}".encode()).digest()

        for image_id in sorted(ids, key=rank)[:per_category]:
            records.append({
                "id": image_id, "category": category, "prompt": metadata[image_id]["prompt"],
                "seed": int.from_bytes(rank(image_id)[:4], "big"),
            })
    return records


def build_manifest(records: dict[str, dict[str, Any]], per_category: int, seed: int, excluded: set[str]) -> list[dict[str, Any]]:
    by_category: dict[str, list[str]] = defaultdict(list)
    for image_id, item in records.items():
        if image_id not in excluded:
            by_category[item["category"]].append(image_id)

    selected_by_category: dict[str, list[str]] = {}
    for category in sorted(by_category):
        ids = sorted(by_category[category])
        category_rng = random.Random(f"mjhq:{seed}:{category}")
        category_rng.shuffle(ids)
        if len(ids) < per_category:
            raise ValueError(f"Category {category!r} has {len(ids)} eligible records, fewer than requested {per_category}")
        selected_by_category[category] = ids[:per_category]

    # Interleave categories so short cyclic profiling runs see a representative
    # mix rather than only the alphabetically first category.
    result = []
    for index in range(per_category):
        for category in sorted(selected_by_category):
            image_id = selected_by_category[category][index]
            # A unique, reproducible seed per ID makes generation resumable and
            # independent of any later manifest ordering change.
            item_seed = random.Random(f"mjhq-image:{seed}:{image_id}").randrange(2**31)
            result.append({
                "id": image_id,
                "category": category,
                "prompt": records[image_id]["prompt"],
                "seed": item_seed,
            })
    return result


def balanced_mjhq_records(dataset_dir: Path, per_category: int) -> list[dict[str, Any]]:
    """Use the local metadata cache to reproduce the interleaved MJHQ evaluation split."""
    metadata = dataset_dir / "meta_data.json"
    if not metadata.exists():
        metadata = download_dataset_files(dataset_dir, "main", False)
    return build_manifest(load_metadata(metadata), per_category, seed=1, excluded=set())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path, nargs="?", help="Local MJHQ meta_data.json")
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--selection", choices=("development", "interleaved"),
                        help="Use the historical development IDs/seeds or the interleaved performance manifest")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--exclude-manifest", type=Path, help="JSONL IDs to exclude, such as the development manifest")
    parser.add_argument("--output", type=Path, help="JSONL output path; defaults to stdout")
    parser.add_argument("--download-dir", type=Path, help="Download official MJHQ metadata into this directory instead of supplying metadata")
    parser.add_argument("--dataset-revision", default="main", help="Hugging Face dataset revision to download (default: main)")
    parser.add_argument("--download-reference-images", action="store_true", help="Also download mjhq30k_imgs.zip; large and needed only for later FID scoring")
    args = parser.parse_args()
    if args.per_category < 1:
        parser.error("--per-category must be positive")
    if bool(args.metadata) == bool(args.download_dir):
        parser.error("provide exactly one of metadata or --download-dir")

    metadata_path = args.metadata
    if args.download_dir:
        metadata_path = download_dataset_files(
            args.download_dir, args.dataset_revision, args.download_reference_images
        )
        print(
            f"Downloaded {DATASET_REPO_ID}@{args.dataset_revision} metadata to {metadata_path}",
            file=sys.stderr,
        )

    metadata = load_metadata(metadata_path)
    excluded = excluded_ids(args.exclude_manifest)
    # Preserve the development CLI (local metadata to stdout) and the performance wrapper.
    selection = args.selection or ("development" if args.metadata and not args.output and not args.exclude_manifest else "interleaved")
    if selection == "development":
        eligible = {key: value for key, value in metadata.items() if key not in excluded}
        manifest = select_prompts(eligible, args.per_category, args.seed)
    else:
        manifest = build_manifest(metadata, args.per_category, args.seed, excluded)
    destination: TextIO
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        destination = args.output.open("w", encoding="utf-8")
    else:
        destination = sys.stdout
    try:
        for record in manifest:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if args.output:
            destination.close()
    categories = len({record["category"] for record in manifest})
    print(f"Wrote {len(manifest)} records across {categories} categories", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
