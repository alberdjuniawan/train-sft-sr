"""Tests for live mock-GPU smoke runtime and script helpers."""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import data_pipeline
import evaluate
import mock_runtime
import run_smoke_mock_live


def _cached_qwen35_id() -> str | None:
    hub = Path.home() / ".cache/huggingface/hub"
    for name, model_id in (
        ("models--aitf-ub-b2-2026--ub-sr-all-cpt", "aitf-ub-b2-2026/ub-sr-all-cpt"),
        ("models--Qwen--Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
    ):
        if (hub / name).is_dir():
            return model_id
    return None


class SmokeMockLiveTests(unittest.TestCase):
    def test_resolve_smoke_wandb_project_isolates_smoke_runs(self):
        with mock.patch.dict(os.environ, {"WANDB_PROJECT": "aitf-sr-sft"}, clear=False):
            self.assertEqual(run_smoke_mock_live._resolve_smoke_wandb_project(None), "aitf-sr-sft-smoke")
        with mock.patch.dict(os.environ, {"WANDB_PROJECT": "aitf-sr-sft-smoke"}, clear=False):
            self.assertEqual(run_smoke_mock_live._resolve_smoke_wandb_project(None), "aitf-sr-sft-smoke")
        with mock.patch.dict(os.environ, {"WANDB_PROJECT": "aitf-sr5-sft"}, clear=False):
            self.assertEqual(run_smoke_mock_live._resolve_smoke_wandb_project(None), "aitf-sr5-sft-smoke")
        self.assertEqual(run_smoke_mock_live._resolve_smoke_wandb_project("custom-proj"), "custom-proj")

    def test_write_balanced_slice_builds_and_reuses_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prep = base / "prepared"
            slice_dir = base / "slice"
            prep.mkdir()
            split_files = {}
            split_sha = {}
            for split, n in (("train", 6), ("validation", 4), ("test", 2)):
                fname = f"{split}_conversations.jsonl.gz"
                p = prep / fname
                with gzip.open(p, "wt", encoding="utf-8") as fout:
                    for i in range(n):
                        row = {
                            "sample_id": f"{split}-{i}",
                            "task": "flashcard" if i % 2 == 0 else "judging",
                            "_mix": {"origin": "tim2"},
                            "messages": [
                                {"role": "user", "content": "soal"},
                                {"role": "assistant", "content": "jawab"},
                            ],
                        }
                        fout.write(json.dumps(row) + "\n")
                split_files[split] = fname
                split_sha[split] = data_pipeline.sha256_file(p)
            (prep / "manifest.json").write_text(
                json.dumps({"split_files": split_files, "split_sha256": split_sha}),
                encoding="utf-8",
            )

            out = run_smoke_mock_live._write_balanced_slice(prep, slice_dir, 4, 2, 2)
            self.assertEqual(out, slice_dir)
            manifest = json.loads((slice_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["split_sha256"]), {"train", "validation", "test"})
            self.assertEqual(len(data_pipeline.read_jsonl(slice_dir / "train_conversations.jsonl.gz")), 4)

            marker_mtime = (slice_dir / "slice_meta.json").stat().st_mtime
            run_smoke_mock_live._write_balanced_slice(prep, slice_dir, 4, 2, 2)
            self.assertEqual((slice_dir / "slice_meta.json").stat().st_mtime, marker_mtime)

    def test_fake_generation_and_schema_eval_run_with_real_tokenizer(self):
        model_id = _cached_qwen35_id()
        if model_id is None:
            self.skipTest("Tokenizer Qwen3.5 belum ter-cache lokal.")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoTokenizer

        real_tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        rows = [
            {
                "sample_id": "judge-1",
                "task": "judging",
                "_mix": {"origin": "tim2"},
                "messages": [
                    {
                        "role": "user",
                        "content": 'Nilai jawaban siswa.\n[SKEMA_KELUARAN]\n{"final_score": 0, "feedback": "teks"}',
                    },
                    {"role": "assistant", "content": '{"final_score": 90, "feedback": "Bagus"}'},
                ],
            },
            {
                "sample_id": "fc-1",
                "task": "flashcard",
                "_mix": {"origin": "tim2"},
                "messages": [
                    {"role": "user", "content": "Buat flashcard."},
                    {"role": "assistant", "content": "Ringkasan konsep inti sesuai konteks materi pembelajaran."},
                ],
            },
        ]

        fake_sacrebleu = types.ModuleType("sacrebleu")
        fake_sacrebleu.corpus_bleu = lambda preds, refs: types.SimpleNamespace(score=42.0)
        fake_rouge_mod = types.ModuleType("rouge_score.rouge_scorer")

        class _FakeScorer:
            def __init__(self, *a, **k):
                pass

            def score(self, ref, pred):
                return {k: types.SimpleNamespace(fmeasure=0.5) for k in ("rouge1", "rouge2", "rougeL")}

        fake_rouge_mod.RougeScorer = _FakeScorer
        fake_rouge_pkg = types.ModuleType("rouge_score")
        fake_rouge_pkg.rouge_scorer = fake_rouge_mod

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "validation_generation_samples.jsonl"
            with (
                mock_runtime.patch_mock_runtime(real_tok, include_wandb=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "sacrebleu": fake_sacrebleu,
                        "rouge_score": fake_rouge_pkg,
                        "rouge_score.rouge_scorer": fake_rouge_mod,
                    },
                ),
            ):
                import unsloth

                model, tok = unsloth.FastModel.from_pretrained()
                result = evaluate.evaluate_generation(
                    model, tok, rows, max_length=2048, limit=2, predictions_path=pred_path
                )

            self.assertEqual(result["count"], 2)
            self.assertIn("tim2/judging", result["by_source_task"])
            self.assertEqual(result["by_source_task"]["tim2/judging"]["json_valid_rate"], 1.0)
            self.assertEqual(result["by_source_task"]["tim2/judging"]["prompt_schema_shape_match_rate"], 1.0)
            self.assertTrue(pred_path.is_file())
            lines = pred_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)

    def test_select_test_rows_and_log_wandb_test_results(self):
        rows = [
            {"sample_id": "s1", "task": "esai", "_mix": {"origin": "synthetic"}},
            {"sample_id": "s2", "task": "pilgan", "_mix": {"origin": "synthetic"}},
            {"sample_id": "t1", "task": "flashcard", "_mix": {"origin": "tim2"}},
            {"sample_id": "t2", "task": "judging", "_mix": {"origin": "tim2"}},
        ]
        self.assertEqual(len(evaluate.select_test_rows(rows, None)), 4)
        subset = evaluate.select_test_rows(rows, 3)
        self.assertEqual(len(subset), 3)
        self.assertEqual({r["sample_id"] for r in subset}, {"s1", "s2", "t1"})
        with self.assertRaises(ValueError):
            evaluate.select_test_rows(rows, 0)

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "held_out_test_predictions.jsonl"
            pred_path.write_text(
                json.dumps({
                    "sample_id": "t1",
                    "source": "tim2",
                    "task": "flashcard",
                    "status": "generated",
                    "reference": "ref",
                    "prediction": "pred",
                    "output_tokens": 10,
                    "generation_latency_seconds": 0.5,
                }) + "\n",
                encoding="utf-8",
            )
            logged = []

            class FakeTable:
                def __init__(self, columns, data):
                    self.columns = columns
                    self.data = data

            fake_wandb = types.SimpleNamespace(Table=FakeTable)
            fake_run = types.SimpleNamespace(log=lambda payload: logged.append(payload))
            metrics = {
                "eval_loss": 1.25,
                "rougeL": 0.6,
                "by_source_task": {
                    "tim2/flashcard": {
                        "count": 1,
                        "rouge1": 0.7,
                        "rouge2": 0.5,
                        "rougeL": 0.6,
                        "bleu": 32.0,
                        "bertscore_f1": 0.85,
                        "json_valid_rate": 1.0,
                        "latency": {"mean": 0.5},
                        "ttft": {"mean": 0.1},
                        "output_tokens_per_second": 20.0,
                    }
                },
            }
            evaluate.log_wandb_test_results(fake_run, metrics, pred_path, fake_wandb)
            self.assertEqual(len(logged), 1)
            payload = logged[0]
            self.assertEqual(payload["test/eval_loss"], 1.25)
            self.assertEqual(payload["test/by_source_task/tim2/flashcard/rougeL"], 0.6)
            self.assertEqual(payload["test/summary_by_task"].data[0][0], "tim2/flashcard")
            self.assertEqual(payload["test/samples"].data[0][0], "t1")

    def test_run_hpc_evaluate_forwards_subset_and_wandb_flags(self):
        import run_hpc

        captured = []
        parser = run_hpc.build_parser()
        args = parser.parse_args([
            "evaluate",
            "--adapter", "outputs/runs/smoke/best_adapter",
            "--max-test-rows", "15",
            "--generation-samples", "15",
            "--filter-overlong",
            "--run-name", "eval-smoke",
            "--wandb-project", "aitf-sft-smoke",
            "--wandb-entity", "team-x",
        ])
        with mock.patch.object(run_hpc, "run", side_effect=lambda cmd: captured.append(cmd)):
            run_hpc.cmd_evaluate(args)
        cmd = captured[0]
        self.assertIn("--max-test-rows", cmd)
        self.assertIn("15", cmd)
        self.assertIn("--filter-overlong", cmd)
        self.assertIn("--run-name", cmd)
        self.assertIn("eval-smoke", cmd)
        self.assertIn("--wandb-project", cmd)
        self.assertIn("aitf-sft-smoke", cmd)
        self.assertIn("--wandb-entity", cmd)
        self.assertIn("team-x", cmd)


if __name__ == "__main__":
    unittest.main()
