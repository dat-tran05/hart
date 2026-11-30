"""Exercise the matrix CLI and its CSVs without downloading models or using the GPU."""

from contextlib import nullcontext
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import profile_mps_matrix as matrix
from hart.utils.profiling import profile_event, profiling_enabled


class PerformanceMatrixTest(unittest.TestCase):
    def test_matched_trials_and_reported_failures(self):
        calls = []

        def load(*args):
            norm = SimpleNamespace(use_fused_mps_tail=False)
            attention = SimpleNamespace(attn_l2_norm=False, head_dim=64, use_fused_rope=False)
            block = SimpleNamespace(attn=attention, ln_wo_grad=norm, ffn=SimpleNamespace())
            model = SimpleNamespace(blocks=[block], vae_quant_proxy=[SimpleNamespace()])
            return model, None, None

        def generate(model, text_model, tokenizer, prompts, seed, *args, stage_timer):
            block = model.blocks[0]
            fused = block.attn.use_fused_rope
            self.assertEqual(fused, block.ln_wo_grad.use_fused_mps_tail)
            if fused and len(prompts) == 2:
                raise RuntimeError("MPS out of memory")
            traced = profiling_enabled()
            calls.append((fused, len(prompts), seed, traced))
            with stage_timer("transformer/64"), profile_event("resize"):
                pass
            duration = 7.0 if traced else 2.0
            return None, dict(text_encoding_seconds=1.0, generation_seconds=duration,
                              end_to_end_seconds=1.0 + duration)

        def run_worker(command):
            with patch.object(sys, "argv", command[2:]):
                return subprocess.CompletedProcess(command, matrix.main())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "prompts.jsonl"
            prompts.write_text('{"id":"a","prompt":"cat","seed":3}\n{"id":"b","prompt":"owl","seed":5}\n')
            args = ["matrix", "--model-path", directory, "--text-model-path", directory,
                    "--prompts", str(prompts), "--output-dir", directory, "--model-modes", "baseline,finalist",
                    "--batch-sizes", "1,2", "--warmup", "1", "--trials", "2", "--prompt-schedule", "cycle", "--profile"]
            with (patch.object(sys, "argv", args), patch.object(matrix.subprocess, "run", side_effect=run_worker),
                  patch.object(matrix, "resolve_device"), patch.object(matrix, "load_models", side_effect=load),
                  patch.object(matrix, "generate", side_effect=generate),
                  patch.object(matrix, "sampled_driver_memory", side_effect=lambda model: nullcontext({"decoder": 30})),
                  patch("torch.mps.synchronize"),
                  patch.object(matrix, "mps_memory", return_value={"driver_allocated_bytes": 10})):
                self.assertEqual(matrix.main(), 1)
            with (root / "summary.csv").open() as f:
                summary = list(csv.DictReader(f))
            with (root / "trials.csv").open() as f:
                trials = list(csv.DictReader(f))
            self.assertEqual([s["status"] for s in summary], ["success"] * 3 + ["oom"])
            self.assertEqual(summary[-1]["model_mode"], "finalist")
            self.assertEqual(summary[0]["sampled_peak_driver_bytes"], "30")
            self.assertEqual(summary[0]["driver_allocated_bytes"], "10")
            self.assertEqual(len(trials), 6)
            for row in trials:
                self.assertEqual(row["generation_seconds"], "7.0")
                self.assertEqual(row["profile"], "True")
                self.assertEqual(row["fallback_count"], "1")
            for fused in (False, True):
                self.assertEqual([(seed, traced) for mode, batch, seed, traced in calls if mode == fused and batch == 1],
                                 [(3, False), (3, True), (5, True)])
            with (root / "stage_timings.csv").open() as f:
                stages = list(csv.DictReader(f))
            self.assertEqual([r["stage"] for r in stages], ["transformer/64"] * 6)
            self.assertFalse(profiling_enabled())
            metadata = json.loads((root / "metadata.json").read_text())
            self.assertEqual(metadata["schema_version"], 3)
            self.assertEqual(metadata["matrix"]["ema_modes"], ["no-ema"])

    def test_missing_ema_before_worker_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["matrix", "--model-path", directory, "--text-model-path", directory,
                    "--output-dir", directory, "--ema-modes", "ema"]
            with (patch.object(sys, "argv", args), patch.object(matrix.subprocess, "run") as worker,
                  self.assertRaises(SystemExit) as error):
                matrix.main()
            self.assertEqual(error.exception.code, 2)
            worker.assert_not_called()
