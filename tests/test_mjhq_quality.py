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

import torch
from PIL import Image

from evaluation import profile_mps_matrix as matrix
from evaluation.quality import prepare_references
from hart.utils.profiling import profiling_enabled


class QualityMatrixTest(unittest.TestCase):
    def test_quality_uses_common_timed_ids_and_single_pass_outputs(self):
        for profile in (False, True):
            with self.subTest(profile=profile):
                self.check_quality(profile)

    def check_quality(self, profile):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "source.jsonl"
            records = [dict(id=k, prompt=k, seed=i) for i, k in enumerate(("cat", "dog", "owl"))]
            manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
            references = root / "originals"
            references.mkdir()
            for row in records:
                Image.new("RGB", (3, 3)).save(references / (row["id"] + ".jpg"))

            def worker(command):
                with patch.object(sys, "argv", command[2:]):
                    return subprocess.CompletedProcess(command, matrix.main())

            calls = []

            def generate(model, text_model, tokenizer, prompts, seed, *args, stage_timer, text_encoder=None):
                calls.append(profiling_enabled())
                mode = 64 if model.blocks[0].attn.use_fused_rope else 32
                values = [255 if profiling_enabled() else mode + ord(p[0]) for p in prompts]
                image = torch.tensor(values).reshape(-1, 1, 1, 1).expand(-1, 3, 3, 3) / 255
                return image, dict(generation_seconds=2, end_to_end_seconds=3, text_encoding_seconds=1)

            def score(cohort, images, clip_model, refs):
                self.assertEqual(cohort, records[:2])
                self.assertEqual(sorted(p.resolve().stem for p in refs.iterdir()), ["cat", "dog"])
                self.assertEqual(len(list(images.glob("*.png"))), 2)
                for i, row in enumerate(cohort):
                    with Image.open(images / f"{i:05d}.png") as im:
                        self.assertEqual(im.getpixel((0, 0))[0],
                                         255 if profile else (64 if "optimized" in images.name else 32) + ord(row["id"][0]))
                return dict(quality_sample_count=2, mean_clip_cosine=.3, generation_fid=17)

            block = SimpleNamespace(attn=SimpleNamespace(head_dim=64, attn_l2_norm=False),
                                    ffn=SimpleNamespace(), ln_wo_grad=SimpleNamespace(use_fused_mps_tail=False))
            models = (SimpleNamespace(blocks=[block], vae_quant_proxy=[SimpleNamespace()]), None, None)
            args = ["matrix", "--model-path", directory, "--text-model-path", directory, "--output-dir", directory,
                    "--prompts", str(manifest), "--prompt-schedule", "cycle", "--batch-size", "1",
                    "--base", "--optimized", "--trials", "2", "--clip", "--fid",
                    "--reference-dir", str(references)]
            if profile:
                args.append("--profile")
            inference = SimpleNamespace(enabled=nullcontext, encode=object(), measurements=dict)
            with (patch("evaluation.experiments.optimized.OptimizedInference", return_value=inference),
                  patch.object(torch.mps, "compile_shader", create=True), patch.object(sys, "argv", args),
                  patch.object(matrix.subprocess, "run", side_effect=worker),
                  patch.object(matrix, "load_models", return_value=models), patch.object(matrix, "resolve_device"),
                  patch.object(matrix, "mps_memory", return_value={}), patch.object(matrix, "generate", side_effect=generate),
                  patch.object(matrix, "sampled_driver_memory", side_effect=lambda model: nullcontext({"decoder": 100})),
                  patch("importlib.util.find_spec", return_value=True), patch.object(matrix, "score_images", side_effect=score)):
                self.assertEqual(matrix.main(), 0)
            with (root / "summary.csv").open() as f:
                results = list(csv.DictReader(f))
            self.assertEqual([(row["model_mode"], row["batch_size"]) for row in results],
                             [("baseline", "1"), ("optimized", "1")])
            # Both configurations use two warmups and two timed batches. The memory sampler is mocked.
            self.assertEqual(calls, [False, False, profile, profile] * 2)
            for row in results:
                self.assertEqual(row["median_fallback_seconds"], "0.0" if profile else "")
                self.assertEqual((row["status"], row["quality_sample_count"], row["mean_clip_cosine"],
                                  row["generation_fid"]), ("success", "2", "0.3", "17"))
            for cell in json.loads((root / "metadata.json").read_text())["cells"]:
                self.assertEqual({i for t in cell["trials"] for i in t["prompt_ids"]}, {"cat", "dog"})

    def test_fid_requires_enough_ids_and_matching_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "at least two"):
                prepare_references([{"id": "cat"}], root, root / "matches")
            with self.assertRaisesRegex(ValueError, "Missing 2"):
                prepare_references([{"id": "cat"}, {"id": "dog"}], root, root / "matches")
