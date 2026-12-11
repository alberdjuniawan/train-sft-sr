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

        args_fast = parser.parse_args([
            "evaluate",
            "--model", "outputs/merged_b300_16bit",
            "--generation-samples", "300",
            "--generation-batch-size", "16",
            "--bertscore-device", "cuda",
            "--resume",
            "--skip-loss",
            "--vllm-url", "http://127.0.0.1:8000/v1",
            "--vllm-concurrency", "24",
        ])
        captured.clear()
        with mock.patch.object(run_hpc, "run", side_effect=lambda cmd: captured.append(cmd)):
            run_hpc.cmd_evaluate(args_fast)
        cmd_fast = captured[0]
        self.assertIn("--model", cmd_fast)
        self.assertIn("--generation-batch-size", cmd_fast)
        self.assertIn("16", cmd_fast)
        self.assertIn("--bertscore-device", cmd_fast)
        self.assertIn("cuda", cmd_fast)
        self.assertIn("--resume", cmd_fast)
        self.assertIn("--skip-loss", cmd_fast)
        self.assertIn("--vllm-url", cmd_fast)
        self.assertIn("--vllm-concurrency", cmd_fast)

    def test_batched_generation_and_atomic_resume_heal_partial_jsonl(self):
        import numpy as np

        class _BatchedTok:
            eos_token_id = 2
            pad_token_id = 0
            padding_side = "right"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return f"[{msgs[-1]['content']}]"

            def __call__(self, texts, padding=False, return_tensors=None, add_special_tokens=False):
                if isinstance(texts, str):
                    ids = [100 + (ord(c) % 20) for c in texts]
                    return {"input_ids": ids}
                assert self.padding_side == "left"
                seqs = [[100 + (ord(c) % 20) for c in t] for t in texts]
                max_len = max(len(s) for s in seqs)
                padded = [[0] * (max_len - len(s)) + s for s in seqs]
                masks = [[0] * (max_len - len(s)) + [1] * len(s) for s in seqs]
                return {
                    "input_ids": mock_runtime.FakeTensor(padded, dtype=np.int64),
                    "attention_mask": mock_runtime.FakeTensor(masks, dtype=np.int64),
                }

            def decode(self, token_ids, skip_special_tokens=True):
                vals = [int(x) for x in token_ids if not skip_special_tokens or int(x) not in (0, 2)]
                return " ".join(f"w{x}" for x in vals)

        class _BatchedModel:
            device = "cuda:0"

            def generate(self, input_ids=None, attention_mask=None, max_new_tokens=16, pad_token_id=0, **kwargs):
                rows_out = []
                prompt_w = input_ids.shape[1]
                for i in range(input_ids.shape[0]):
                    row_prompt = input_ids[i].tolist()
                    # First row emits 2 tokens + EOS + PAD; later rows hit max_new_tokens without EOS
                    gen = [11, 12, 2, 0] if i == 0 else [21, 22, 23, 24]
                    gen = gen[:max_new_tokens] + [0] * max(0, 4 - len(gen[:max_new_tokens]))
                    rows_out.append(row_prompt + gen[:4])
                out = mock_runtime.FakeTensor(rows_out, dtype=np.int64)
                assert out.shape[1] == prompt_w + 4
                return out

        rows = [
            {
                "sample_id": "dup-tim5",
                "task": "esai",
                "_mix": {"origin": "synthetic"},
                "messages": [{"role": "user", "content": "short"}, {"role": "assistant", "content": "w21 w22 w23"}],
            },
            {
                "sample_id": "dup-tim5",
                "task": "esai",
                "_mix": {"origin": "synthetic"},
                "messages": [{"role": "user", "content": "much longer prompt"}, {"role": "assistant", "content": "w11 w12"}],
            },
            {
                "sample_id": "tim2-1",
                "task": "flashcard",
                "_mix": {"origin": "tim2"},
                "messages": [{"role": "user", "content": "mid prompt"}, {"role": "assistant", "content": "w21 w22 w23"}],
            },
        ]

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: False,
                synchronize=lambda: None,
                max_memory_allocated=lambda: 0,
                max_memory_reserved=lambda: 0,
            ),
            inference_mode=mock_runtime.contextlib.nullcontext,
        )
        fake_sacrebleu = types.ModuleType("sacrebleu")
        fake_sacrebleu.corpus_bleu = lambda preds, refs: types.SimpleNamespace(score=33.0)
        fake_rouge_mod = types.ModuleType("rouge_score.rouge_scorer")
        fake_rouge_mod.RougeScorer = lambda *a, **k: types.SimpleNamespace(
            score=lambda ref, pred: {m: types.SimpleNamespace(fmeasure=0.5) for m in ("rouge1", "rouge2", "rougeL")}
        )
        fake_rouge_pkg = types.ModuleType("rouge_score")
        fake_rouge_pkg.rouge_scorer = fake_rouge_mod

        tok = _BatchedTok()
        model = _BatchedModel()
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "held_out_test_predictions.jsonl"
            # Pre-seed row 0 (duplicate sample_id!) + truncated trailing crash line
            pred_path.write_text(
                json.dumps({
                    "eval_index": 0,
                    "sample_id": "dup-tim5",
                    "source": "tim5",
                    "task": "esai",
                    "status": "generated",
                    "reference": "w21 w22 w23",
                    "prediction": "cached row zero",
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "reached_generation_limit": False,
                    "generation_latency_seconds": 0.2,
                    "time_to_first_token_seconds": None,
                    "output_tokens_per_second": 15.0,
                }) + "\n" + '{"eval_index": 1, "trunc',
                encoding="utf-8",
            )
            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "sacrebleu": fake_sacrebleu,
                    "rouge_score": fake_rouge_pkg,
                    "rouge_score.rouge_scorer": fake_rouge_mod,
                },
            ):
                res = evaluate.evaluate_generation(
                    model,
                    tok,
                    rows,
                    max_length=40,
                    limit=0,
                    max_new_tokens=3,
                    predictions_path=pred_path,
                    batch_size=2,
                    resume=True,
                    use_unsloth_for_inference=False,
                )

            self.assertEqual(tok.padding_side, "right")
            self.assertEqual(res["count"], 3)
            saved = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(saved), 3)
            self.assertEqual([r["eval_index"] for r in saved], [0, 2, 1])
            self.assertEqual(saved[0]["prediction"], "cached row zero")
            # Remaining items sorted by prompt len: idx 2 ("mid prompt", len 12) runs before idx 1 ("much longer prompt", len 20)
            by_idx = {r["eval_index"]: r for r in saved}
            self.assertEqual(by_idx[2]["prediction"], "w11 w12")
            self.assertEqual(by_idx[2]["output_tokens"], 3)
            self.assertFalse(by_idx[2]["reached_generation_limit"])
            self.assertEqual(by_idx[1]["prediction"], "w21 w22 w23")
            self.assertEqual(by_idx[1]["output_tokens"], 3)
            self.assertTrue(by_idx[1]["reached_generation_limit"])

    def test_bertscore_falls_back_to_cpu_on_cuda_oom(self):
        import numpy as np

        calls = []

        class _FakeF1:
            def __init__(self, vals):
                self._vals = vals

            def tolist(self):
                return self._vals

        def _fake_score(preds, refs, model_type=None, batch_size=None, device=None, verbose=False):
            calls.append((device, batch_size))
            if device == "cuda":
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return None, None, _FakeF1([0.88] * len(preds))

        fake_bs_mod = types.ModuleType("bert_score")
        fake_bs_mod.score = _fake_score
        with mock.patch.dict(sys.modules, {"bert_score": fake_bs_mod}):
            scores = evaluate.bertscore_by_group(
                {("tim2", "pilgan"): ["pred 1"]},
                {("tim2", "pilgan"): ["ref 1"]},
                device="cuda",
                batch_size=32,
            )
        self.assertEqual(calls, [("cuda", 32), ("cpu", 8)])
        self.assertAlmostEqual(scores[("tim2", "pilgan")], 0.88)

    def test_vllm_sse_streaming_evaluation_collects_ttft_and_usage(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class _VllmHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "ub-sr-all-sft"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                is_json = "SKEMA" in req["prompt"]
                events = (
                    [
                        {"choices": [{"text": '{"final_score": 88, ', "finish_reason": None}]},
                        {"choices": [{"text": '"feedback": "baik"}', "finish_reason": "stop"}], "usage": {"completion_tokens": 9}},
                    ]
                    if is_json
                    else [
                        {"choices": [{"text": "Potongan panjang...", "finish_reason": "length"}], "usage": {"completion_tokens": req["max_tokens"]}},
                    ]
                )
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        server = ThreadingHTTPServer(("127.0.0.1", 0), _VllmHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        class _SimpleTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return msgs[-1]["content"]

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(range(len(text.split())))}

        fake_sacrebleu = types.ModuleType("sacrebleu")
        fake_sacrebleu.corpus_bleu = lambda preds, refs: types.SimpleNamespace(score=45.0)
        fake_rouge_mod = types.ModuleType("rouge_score.rouge_scorer")
        fake_rouge_mod.RougeScorer = lambda *a, **k: types.SimpleNamespace(
            score=lambda ref, pred: {m: types.SimpleNamespace(fmeasure=0.5) for m in ("rouge1", "rouge2", "rougeL")}
        )
        fake_rouge_pkg = types.ModuleType("rouge_score")
        fake_rouge_pkg.rouge_scorer = fake_rouge_mod

        rows = [
            {
                "sample_id": "v1",
                "task": "judging",
                "_mix": {"origin": "tim2"},
                "messages": [
                    {"role": "user", "content": 'Nilai [SKEMA_KELUARAN] {"final_score": 0, "feedback": "t"}'},
                    {"role": "assistant", "content": '{"final_score": 88, "feedback": "baik"}'},
                ],
            },
            {
                "sample_id": "v2",
                "task": "esai",
                "_mix": {"origin": "synthetic"},
                "messages": [
                    {"role": "user", "content": "Jelaskan materi singkat ini"},
                    {"role": "assistant", "content": "Penjelasan ringkas"},
                ],
            },
        ]

        try:
            with tempfile.TemporaryDirectory() as tmp:
                pred_path = Path(tmp) / "vllm_preds.jsonl"
                with mock.patch.dict(
                    sys.modules,
                    {
                        "sacrebleu": fake_sacrebleu,
                        "rouge_score": fake_rouge_pkg,
                        "rouge_score.rouge_scorer": fake_rouge_mod,
                    },
                ):
                    res = evaluate.evaluate_generation(
                        None,
                        _SimpleTok(),
                        rows,
                        max_length=128,
                        limit=0,
                        max_new_tokens=5,
                        predictions_path=pred_path,
                        vllm_url=f"http://127.0.0.1:{server.server_port}/v1",
                        vllm_concurrency=2,
                    )
                self.assertEqual(res["count"], 2)
                self.assertEqual(res["reached_generation_limit"], 1)
                self.assertEqual(res["by_source_task"]["tim2/judging"]["json_valid_rate"], 1.0)
                self.assertEqual(res["by_source_task"]["tim2/judging"]["judge_score_mae"], 0.0)
                self.assertIn("mean", res["inference"]["overall"]["ttft"])
        finally:
            server.shutdown()
            server.server_close()

    def test_chatml_eos_ids_and_stop_strings_included_even_with_legacy_eos(self):
        import numpy as np
        import model_setup

        class _ChatMLTok:
            eos_token_id = 248044
            pad_token_id = 248055
            padding_side = "right"
            added_tokens_encoder = {
                "<|endoftext|>": 248044,
                "<|im_start|>": 248045,
                "<|im_end|>": 248046,
            }

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return f"[{msgs[-1]['content']}]"

            def __call__(self, texts, padding=False, return_tensors=None, add_special_tokens=False):
                seqs = [[10, 11] for _ in texts]
                return {
                    "input_ids": mock_runtime.FakeTensor(seqs, dtype=np.int64),
                    "attention_mask": mock_runtime.FakeTensor([[1, 1] for _ in seqs], dtype=np.int64),
                }

            def decode(self, token_ids, skip_special_tokens=True):
                vals = [
                    int(x)
                    for x in token_ids
                    if not skip_special_tokens or int(x) not in (248044, 248045, 248046, 248055)
                ]
                return " ".join(f"tok{x}" for x in vals)

        seen_eos_args = []

        class _GenModel:
            device = "cuda:0"
            generation_config = types.SimpleNamespace(eos_token_id=248044)

            def generate(self, input_ids=None, attention_mask=None, max_new_tokens=16, pad_token_id=None, eos_token_id=None, **kwargs):
                seen_eos_args.append(eos_token_id)
                # Model emits <|im_end|> (248046) followed by simulated user turn; eval must trim at 248046
                rows_out = [list(row) + [101, 248046, 248045, 999] for row in input_ids._arr.tolist()]
                return mock_runtime.FakeTensor(rows_out, dtype=np.int64)

        tok = _ChatMLTok()
        mdl = _GenModel()
        self.assertEqual(model_setup.resolve_chatml_eos_token_ids(tok, model=mdl), [248046, 248044])
        self.assertEqual(model_setup.resolve_chatml_stop_strings(tok), ["<|im_end|>", "<|im_start|>"])
        self.assertEqual(evaluate._resolve_eos_token_ids(tok, model=mdl), {248046, 248044})

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: False,
                synchronize=lambda: None,
                max_memory_allocated=lambda: 0,
                max_memory_reserved=lambda: 0,
            ),
            inference_mode=mock_runtime.contextlib.nullcontext,
        )
        fake_sacrebleu = types.ModuleType("sacrebleu")
        fake_sacrebleu.corpus_bleu = lambda preds, refs: types.SimpleNamespace(score=100.0)
        fake_rouge_mod = types.ModuleType("rouge_score.rouge_scorer")
        fake_rouge_mod.RougeScorer = lambda *a, **k: types.SimpleNamespace(
            score=lambda ref, pred: {m: types.SimpleNamespace(fmeasure=1.0) for m in ("rouge1", "rouge2", "rougeL")}
        )
        fake_rouge_pkg = types.ModuleType("rouge_score")
        fake_rouge_pkg.rouge_scorer = fake_rouge_mod

        rows = [
            {
                "sample_id": "chatml-stop",
                "task": "materi",
                "_mix": {"origin": "synthetic"},
                "messages": [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "tok101"}],
            },
            {
                "sample_id": "chatml-stop-2",
                "task": "esai",
                "_mix": {"origin": "synthetic"},
                "messages": [{"role": "user", "content": "Tes"}, {"role": "assistant", "content": "tok101"}],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = Path(tmp) / "chatml.jsonl"
            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "sacrebleu": fake_sacrebleu,
                    "rouge_score": fake_rouge_pkg,
                    "rouge_score.rouge_scorer": fake_rouge_mod,
                },
            ):
                res = evaluate.evaluate_generation(
                    mdl,
                    tok,
                    rows,
                    max_length=64,
                    limit=0,
                    max_new_tokens=16,
                    predictions_path=pred_path,
                    batch_size=2,
                    use_unsloth_for_inference=False,
                )
            saved = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(seen_eos_args, [[248046, 248044]])
        self.assertEqual([r["prediction"] for r in saved], ["tok101", "tok101"])
        self.assertEqual(res["reached_generation_limit"], 0)


if __name__ == "__main__":
    unittest.main()
