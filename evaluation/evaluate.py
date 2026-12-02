"""Public entry point for dataset evaluation, benchmarking and saved-run comparison."""
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["benchmark"]:
        from evaluation._benchmark import main as benchmark
        return benchmark(argv[1:])
    if argv[:1] == ["compare"]:
        from evaluation.dataset.report import main as compare
        return compare(argv[1:])

    from evaluation.dataset.run import main as evaluate
    return evaluate(argv)


if __name__ == "__main__":
    raise SystemExit(main())
