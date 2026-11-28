"""Select a reproducible, category-balanced prompt list from MJHQ-30K metadata."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="Official MJHQ-30K meta_data.json")
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    records = select_prompts(json.loads(args.metadata.read_text()), args.per_category, args.seed)
    for record in records:
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
