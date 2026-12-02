"""Compatibility entry point for the original multi-recipe compression sweep."""
from evaluation.dataset.inference import encode, generate_from_context
from evaluation.evaluate import main as evaluate

__all__ = ["encode", "generate_from_context", "main"]


def main():
    return evaluate(legacy=True)


if __name__ == "__main__":
    raise SystemExit(main())
