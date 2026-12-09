"""Compatibility launcher for the resident optimized Apple Silicon demo."""
import os

from app import main

if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(mac_defaults=True)
