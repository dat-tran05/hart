"""Check evaluator selection and per-request wiring without loading a checkpoint."""
from contextlib import nullcontext, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from evaluation import profile_mps_matrix as matrix


class OptimizedEvaluationTests(unittest.TestCase):
    def test_shell_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub = root / "capture"
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"\n')
            stub.chmod(0o755)
            for i, (flags, modes, batches) in enumerate([
                ([], "baseline,finalist", "1,2"),
                (["--optimized"], "optimized", "1"),
                (["--model-modes", "baseline,optimized"], "baseline,optimized", "1"),
            ]):
                with self.subTest(flags=flags):
                    subprocess.run([
                        "bash", "evaluation/run_mjhq_performance_evaluation.sh",
                        "--model-path", tmp, "--text-model-path", tmp, "--output-dir", str(root / str(i)),
                        "--prompts", "evaluation/prompts/mjhq-dev20.jsonl", "--python", str(stub), *flags,
                    ], check=True, capture_output=True)
                    args = (root / "capture.args").read_text().splitlines()
                    self.assertEqual(args[args.index("--model-modes") + 1], modes)
                    self.assertEqual(args[args.index("--batch-sizes") + 1], batches)

    def test_invalid_selection_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = ["--model-path", tmp, "--text-model-path", tmp, "--output-dir", str(Path(tmp) / "run")]
            for flags in (["--optimized", "--batch-sizes", "2"], ["--optimized", "--ema-modes", "ema"],
                          ["--model-modes", "baseline", "--optimized"]):
                with self.subTest(flags=flags):
                    shell = subprocess.run(["bash", "evaluation/run_mjhq_performance_evaluation.sh",
                                            "--prompts", "evaluation/prompts/mjhq-dev20.jsonl", *base, *flags],
                                           capture_output=True, text=True)
                    self.assertEqual(shell.returncode, 2)
                    self.assertIn("optimized", shell.stderr.lower())
            for flags in (["--optimized", "--batch-sizes", "2"], ["--optimized", "--ema-modes", "ema"],
                          ["--optimized", "--precisions", "float32"], ["--optimized", "--model-modes", "baseline"]):
                with (self.subTest(flags=flags), patch.object(sys, "argv", ["matrix", *base, *flags]),
                      patch.object(matrix.subprocess, "run") as worker, redirect_stderr(StringIO())):
                    with self.assertRaises(SystemExit) as exit_status:
                        matrix.main()
                    worker.assert_not_called()
                    self.assertEqual(exit_status.exception.code, 2)
            self.assertFalse((Path(tmp) / "run").exists())

    def test_matrix_uses_optimized_worker_and_records_witness(self):
        def run_worker(command):
            with patch.object(sys, "argv", command[2:]):
                return subprocess.CompletedProcess(command, matrix.main())

        for flags, modes in [(["--optimized"], ["optimized"]),
                             (["--model-modes", "baseline,optimized"], ["baseline", "optimized"])]:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                args = ["matrix", "--model-path", tmp, "--text-model-path", tmp, "--output-dir", tmp,
                        "--prompt-schedule", "cycle", "--warmup", "1", "--trials", "2", *flags]
                with (patch.object(sys, "argv", args), patch.object(matrix.subprocess, "run", side_effect=run_worker),
                      patch.object(matrix, "load_models", return_value=(object(), object(), object())) as load,
                      patch.object(matrix.torch.mps, "compile_shader", create=True), patch.object(matrix, "resolve_device"),
                      patch.object(matrix, "configure_mps_model") as configure,
                      patch.object(matrix, "generate", return_value=(None, dict(text_encoding_seconds=1,
                                   generation_seconds=2, end_to_end_seconds=3))) as generate,
                      patch.object(matrix, "sampled_driver_memory", side_effect=lambda model: nullcontext({"peak": 5})),
                      patch.object(matrix, "mps_memory", return_value={}),
                      patch("evaluation.experiments.optimized.OptimizedInference", autospec=True) as candidate):
                    candidate.return_value.encode = MagicMock()
                    candidate.return_value.enabled.side_effect = nullcontext
                    candidate.return_value.measurements.return_value = {"generation_memory": {"parked_caches": {}}}
                    self.assertEqual(matrix.main(), 0)
                meta = json.loads((Path(tmp) / "metadata.json").read_text())
                self.assertEqual(meta["matrix"]["model_modes"], modes)
                self.assertEqual(meta["matrix"]["batch_sizes"], [1])
                self.assertEqual(load.call_args.kwargs, {"optimized": True})
                self.assertTrue(configure.call_args.kwargs["release_final_kv"])
                candidate.assert_called_once_with(load.return_value)
                self.assertEqual(candidate.return_value.enabled.call_count, 3)
                self.assertEqual(generate.call_count, len(modes) * 3)
                self.assertIs(generate.call_args.kwargs["text_encoder"], candidate.return_value.encode)
                self.assertIn("generation_memory", meta["cells"][-1])
