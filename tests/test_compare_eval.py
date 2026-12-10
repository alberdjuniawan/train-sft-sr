"""Tests for parametrized Before vs After SFT evaluation comparison and W&B logging."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compare_eval
import run_hpc


class CompareEvalTests(unittest.TestCase):
    def test_resolve_wandb_run_id_uses_cli_or_run_dir_file_without_hardcoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "train_run"
            run_dir.mkdir()
            self.assertIsNone(compare_eval.resolve_wandb_run_id(None, run_dir))
            (run_dir / "wandb_run_id.txt").write_text("run_abc_123\n", encoding="utf-8")
            self.assertEqual(compare_eval.resolve_wandb_run_id(None, run_dir), "run_abc_123")
            self.assertEqual(compare_eval.resolve_wandb_run_id("override_999", run_dir), "override_999")

    def test_build_comparison_report_and_pair_predictions_across_duplicate_sample_ids(self):
        before_metrics = {
            "eval_loss": 1.45,
            "rouge1": 0.40,
            "rouge2": 0.15,
            "rougeL": 0.25,
            "bleu": 22.0,
            "bertscore_f1": 0.86,
            "count": 4,
            "test_records": 4,
            "evaluation_target": "org/base-cpt",
            "macro_source_task": {"json_valid_rate": 0.80, "prompt_schema_shape_match_rate": 0.70},
            "by_source": {
                "tim2": {"rouge1": 0.45, "rougeL": 0.28, "bleu": 26.0, "bertscore_f1": 0.87},
                "tim5": {"rouge1": 0.35, "rougeL": 0.22, "bleu": 4.0, "bertscore_f1": 0.85},
            },
            "by_source_task": {
                "tim2/judging": {"count": 2, "rouge1": 0.50, "judge_score_mae": 0.9, "judge_score_within_1_rate": 0.75, "judge_score_exact_rate": 0.40},
                "tim5/esai": {"count": 2, "rouge1": 0.30, "bertscore_f1": 0.85},
            },
            "inference": {"overall": {"output_tokens_per_second": 40.0}},
        }
        after_metrics = {
            "eval_loss": 0.86,
            "rouge1": 0.52,
            "rouge2": 0.24,
            "rougeL": 0.34,
            "bleu": 38.0,
            "bertscore_f1": 0.91,
            "count": 4,
            "test_records": 4,
            "evaluation_target": "outputs/merged_b300_16bit",
            "macro_source_task": {"json_valid_rate": 0.98, "prompt_schema_shape_match_rate": 0.95},
            "by_source": {
                "tim2": {"rouge1": 0.58, "rougeL": 0.36, "bleu": 44.0, "bertscore_f1": 0.92},
                "tim5": {"rouge1": 0.40, "rougeL": 0.31, "bleu": 6.0, "bertscore_f1": 0.89},
            },
            "by_source_task": {
                "tim2/judging": {"count": 2, "rouge1": 0.65, "judge_score_mae": 0.2, "judge_score_within_1_rate": 1.0, "judge_score_exact_rate": 0.80},
                "tim5/esai": {"count": 2, "rouge1": 0.38, "bertscore_f1": 0.89},
            },
            "inference": {"overall": {"output_tokens_per_second": 60.0}},
        }

        report = compare_eval.build_comparison_report(before_metrics, after_metrics)
        by_name = {item["metric"]: item for item in report["headline"]}
        self.assertAlmostEqual(by_name["eval_loss"]["delta"], -0.59)
        self.assertTrue(by_name["eval_loss"]["improved"])
        self.assertAlmostEqual(by_name["judging_mae"]["delta"], -0.7)
        self.assertTrue(by_name["judging_mae"]["improved"])
        self.assertAlmostEqual(by_name["json_valid_rate"]["delta"], 0.18)
        self.assertTrue(by_name["json_valid_rate"]["improved"])
        self.assertAlmostEqual(report["by_source_task"]["tim5/esai"]["delta"]["rouge1"], 0.08)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            b_jsonl = base / "before.jsonl"
            a_jsonl = base / "after.jsonl"
            b_rows = [
                {"eval_index": 0, "sample_id": "dup", "source": "tim5", "task": "esai", "status": "generated", "reference": "r0", "prediction": "b0"},
                {"eval_index": 1, "sample_id": "dup", "source": "tim5", "task": "esai", "status": "generated", "reference": "r1", "prediction": "b1"},
                {"eval_index": 2, "sample_id": "j1", "source": "tim2", "task": "judging", "status": "generated", "reference": "r2", "prediction": "b2", "json_valid": True, "judging_absolute_error": 1.0},
            ]
            a_rows = [
                {"eval_index": 0, "sample_id": "dup", "source": "tim5", "task": "esai", "status": "generated", "reference": "r0", "prediction": "a0"},
                {"eval_index": 1, "sample_id": "dup", "source": "tim5", "task": "esai", "status": "generated", "reference": "r1", "prediction": "a1"},
                {"eval_index": 2, "sample_id": "j1", "source": "tim2", "task": "judging", "status": "generated", "reference": "r2", "prediction": "a2", "json_valid": True, "judging_absolute_error": 0.0},
            ]
            b_jsonl.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n", encoding="utf-8")
            a_jsonl.write_text("\n".join(json.dumps(r) for r in a_rows) + "\n", encoding="utf-8")

            paired = compare_eval.pair_prediction_records(b_jsonl, a_jsonl, limit=2)
            self.assertEqual(len(paired), 2)
            self.assertEqual({p["task"] for p in paired}, {"esai", "judging"})

    def test_compare_main_logs_to_run_dir_wandb_id_with_parametrized_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before_dir = root / "eval_base"
            after_dir = root / "eval_sft"
            train_dir = root / "train_run"
            out_dir = root / "compare_out"
            for d in (before_dir, after_dir, train_dir):
                d.mkdir()

            (train_dir / "wandb_run_id.txt").write_text("train_xyz_789\n", encoding="utf-8")
            (before_dir / "held_out_test_metrics.json").write_text(
                json.dumps({
                    "eval_loss": 1.2,
                    "rouge1": 0.4,
                    "rougeL": 0.25,
                    "bleu": 20.0,
                    "bertscore_f1": 0.85,
                    "count": 1,
                    "by_source": {"tim2": {"rouge1": 0.4, "rougeL": 0.25, "bleu": 20.0, "bertscore_f1": 0.85}},
                    "by_source_task": {"tim2/flashcard": {"count": 1, "rouge1": 0.4, "rougeL": 0.25, "bleu": 20.0, "json_valid_rate": 0.8}},
                }),
                encoding="utf-8",
            )
            (after_dir / "held_out_test_metrics.json").write_text(
                json.dumps({
                    "eval_loss": 0.8,
                    "rouge1": 0.55,
                    "rougeL": 0.35,
                    "bleu": 40.0,
                    "bertscore_f1": 0.91,
                    "count": 1,
                    "by_source": {"tim2": {"rouge1": 0.55, "rougeL": 0.35, "bleu": 40.0, "bertscore_f1": 0.91}},
                    "by_source_task": {"tim2/flashcard": {"count": 1, "rouge1": 0.55, "rougeL": 0.35, "bleu": 40.0, "json_valid_rate": 1.0}},
                }),
                encoding="utf-8",
            )
            (before_dir / "held_out_test_predictions.jsonl").write_text(
                json.dumps({"eval_index": 0, "sample_id": "s1", "source": "tim2", "task": "flashcard", "status": "generated", "reference": "r", "prediction": "pb"}) + "\n",
                encoding="utf-8",
            )
            (after_dir / "held_out_test_predictions.jsonl").write_text(
                json.dumps({"eval_index": 0, "sample_id": "s1", "source": "tim2", "task": "flashcard", "status": "generated", "reference": "r", "prediction": "pa"}) + "\n",
                encoding="utf-8",
            )

            events = {"init": None, "defined": [], "logs": [], "finished": False}

            class _FakeTable:
                def __init__(self, columns, data):
                    self.columns = columns
                    self.data = data

            class _FakeRun:
                def define_metric(self, name, step_metric=None):
                    events["defined"].append((name, step_metric))

                def log(self, payload):
                    events["logs"].append(payload)

                def finish(self):
                    events["finished"] = True

            def _fake_init(**kwargs):
                events["init"] = kwargs
                return _FakeRun()

            fake_wandb = types.SimpleNamespace(init=_fake_init, Table=_FakeTable, Image=lambda p: ("img", p))
            with (
                mock.patch.dict(sys.modules, {"wandb": fake_wandb}),
                mock.patch.dict(os.environ, {"WANDB_API_KEY": "k" * 40}, clear=False),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "compare_eval.py",
                        "--before-dir", str(before_dir),
                        "--after-dir", str(after_dir),
                        "--output-dir", str(out_dir),
                        "--run-dir", str(train_dir),
                        "--wandb-project", "custom-proj-name",
                        "--wandb-entity", "custom-team",
                        "--skip-charts",
                    ],
                ),
            ):
                compare_eval.main()

            self.assertEqual(events["init"]["id"], "train_xyz_789")
            self.assertEqual(events["init"]["project"], "custom-proj-name")
            self.assertEqual(events["init"]["entity"], "custom-team")
            self.assertEqual(events["init"]["resume"], "allow")
            self.assertTrue(events["finished"])
            self.assertEqual(events["logs"][0]["compare/stage"], 0)
            self.assertEqual(events["logs"][1]["compare/stage"], 1)
            self.assertAlmostEqual(events["logs"][2]["eval_comparison/delta/eval_loss"], -0.4)
            self.assertIn("eval_comparison/metrics", events["logs"][2])
            self.assertIn("eval_comparison/by_source_task", events["logs"][2])
            self.assertIn("eval_comparison/samples", events["logs"][2])
            self.assertIn("test/eval_loss", events["logs"][2])
            self.assertTrue((out_dir / "eval_comparison.json").is_file())

    def test_run_hpc_compare_forwards_all_parametrized_flags(self):
        captured = []
        args = run_hpc.build_parser().parse_args([
            "compare",
            "--before-dir", "outputs/eval_b300_base",
            "--after-dir", "outputs/eval_b300",
            "--run-dir", "outputs/runs/sft-mixed-tim2-tim5-b300",
            "--wandb-project", "aitf-sr-sft",
            "--wandb-entity", "alberdjuniawan-",
            "--wandb-run-id", "run123",
            "--sample-limit", "45",
        ])
        with mock.patch.object(run_hpc, "run", side_effect=lambda cmd: captured.append(cmd)):
            run_hpc.cmd_compare(args)
        cmd = captured[0]
        self.assertIn("--before-dir", cmd)
        self.assertIn("--after-dir", cmd)
        self.assertIn("--run-dir", cmd)
        self.assertIn("--wandb-project", cmd)
        self.assertIn("aitf-sr-sft", cmd)
        self.assertIn("--wandb-entity", cmd)
        self.assertIn("alberdjuniawan-", cmd)
        self.assertIn("--wandb-run-id", cmd)
        self.assertIn("run123", cmd)
        self.assertIn("--sample-limit", cmd)
        self.assertIn("45", cmd)

    def test_render_comparison_charts_handles_missing_and_mocked_matplotlib(self):
        report = {
            "before": {"eval_loss": 1.3, "json_valid_rate": 0.8, "bertscore_f1": 0.85, "rouge1": 0.4, "bleu": 20.0},
            "after": {"eval_loss": 0.85, "json_valid_rate": 0.98, "bertscore_f1": 0.90, "rouge1": 0.5, "bleu": 38.0},
            "by_source_task": {
                "tim2/pilgan": {"before": {"bertscore_f1": 0.86}, "after": {"bertscore_f1": 0.90}, "delta": {"bertscore_f1": 0.04}}
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "charts"
            run_dir = Path(tmp) / "train_run"
            run_dir.mkdir()
            (run_dir / "trainer_log_history.json").write_text(
                json.dumps([{"step": 10, "loss": 1.2}, {"step": 100, "eval_loss": 0.9}]),
                encoding="utf-8",
            )
            with mock.patch.dict(sys.modules, {"matplotlib": None, "matplotlib.pyplot": None}):
                self.assertEqual(compare_eval.render_comparison_charts(report, out_dir, run_dir=run_dir), {})

            class _FakeBar:
                def get_x(self):
                    return 0.0

                def get_width(self):
                    return 0.3

                def get_height(self):
                    return 0.5

            class _FakeAx:
                def bar(self, *a, **k):
                    return [_FakeBar()]

                def annotate(self, *a, **k):
                    pass

                def twinx(self):
                    return _FakeAx()

                def axvline(self, *a, **k):
                    pass

                def set_ylim(self, *a, **k):
                    pass

                def set_ylabel(self, *a, **k):
                    pass

                def set_xticks(self, *a, **k):
                    pass

                def set_xticklabels(self, *a, **k):
                    pass

                def set_title(self, *a, **k):
                    pass

                def grid(self, *a, **k):
                    pass

                def legend(self, *a, **k):
                    pass

            class _FakeGrid:
                def __getitem__(self, key):
                    return key

            class _FakeFig:
                def add_gridspec(self, *a, **k):
                    return _FakeGrid()

                def add_subplot(self, *a, **k):
                    return _FakeAx()

                def savefig(self, path, **k):
                    Path(path).write_bytes(b"PNG")

            fake_plt = types.SimpleNamespace(
                figure=lambda **k: _FakeFig(),
                close=lambda *a, **k: None,
                plot=lambda *a, **k: None,
                xlabel=lambda *a, **k: None,
                ylabel=lambda *a, **k: None,
                title=lambda *a, **k: None,
                legend=lambda *a, **k: None,
                grid=lambda *a, **k: None,
            )
            fake_mpl = types.ModuleType("matplotlib")
            fake_mpl.use = lambda *a, **k: None
            fake_mpl.pyplot = fake_plt
            with mock.patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}):
                charts = compare_eval.render_comparison_charts(report, out_dir, run_dir=run_dir)
            self.assertTrue(charts["comparison_chart"].is_file())
            self.assertTrue(charts["loss_curve"].is_file())


if __name__ == "__main__":
    unittest.main()
