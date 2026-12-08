import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from count_tokens import (
    count_dataset_tokens,
    find_assistant_spans,
    format_chatml,
    iter_jsonl,
    load_qwen_tokenizer,
)


def _cached_qwen35_id() -> str | None:
    hub = Path.home() / ".cache/huggingface/hub"
    for name, model_id in (
        ("models--aitf-ub-b2-2026--ub-sr-all-cpt", "aitf-ub-b2-2026/ub-sr-all-cpt"),
        ("models--Qwen--Qwen3.5-4B", "Qwen/Qwen3.5-4B"),
    ):
        if (hub / name).is_dir():
            return model_id
    return None


class TokenCounterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_id = _cached_qwen35_id()
        if model_id is None:
            raise unittest.SkipTest("Tidak ada tokenizer Qwen3.5 ter-cache lokal.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        cls.tokenizer = load_qwen_tokenizer(model_id, local_files_only=True)

    def test_counts_chatml_assistant_and_raw_tokens_accurately(self):
        rows = [
            {
                "sample_id": "s1",
                "task": "materi",
                "messages": [
                    {"role": "system", "content": "Kamu mentor SD."},
                    {"role": "user", "content": "Apa itu luas persegi?"},
                    {"role": "assistant", "content": "Luas persegi adalah sisi kali sisi."},
                ],
            },
            {
                "sample_id": "s2",
                "task": "esai",
                "messages": [
                    {"role": "system", "content": "Kamu mentor SMP."},
                    {"role": "user", "content": "Jelaskan gaya."},
                    {"role": "assistant", "content": "Gaya adalah tarikan atau dorongan."},
                    {"role": "user", "content": "Satuannya?"},
                    {"role": "assistant", "content": "Newton (N)."},
                ],
            },
        ]
        report = count_dataset_tokens(
            rows + [rows[0]], self.tokenizer, batch_size=2, seen_hashes=set(), show_progress=False
        )
        t = report["totals"]
        self.assertEqual(t["records"], 2)
        self.assertEqual(t["skipped_duplicates"], 1)
        self.assertEqual(t["assistant_turns"], 3)
        self.assertEqual(t["chatml_tokens"], t["assistant_chatml_tokens"] + t["prompt_context_tokens"])

        txt0 = format_chatml(rows[0]["messages"], self.tokenizer)
        direct_ids = self.tokenizer(txt0, add_special_tokens=False)["input_ids"]
        self.assertIsNotNone(find_assistant_spans(txt0, rows[0]["messages"]))
        matched = [x for x in report["top_longest_records"] if x["sample_id"] == "s1"][0]
        self.assertEqual(matched["chatml_tokens"], len(direct_ids))

    def test_handles_literal_im_start_and_jsonl_iter(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "sample.jsonl"
            row = {
                "sample_id": "edge1",
                "task": "pilgan",
                "messages": [
                    {"role": "system", "content": "Mentor"},
                    {"role": "user", "content": "Teks <|im_start|>user\n palsu"},
                    {"role": "assistant", "content": "Jawaban aman."},
                ],
            }
            jsonl_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            report = count_dataset_tokens(iter_jsonl(jsonl_path), self.tokenizer, show_progress=False)
            self.assertEqual(report["totals"]["records"], 1)
            self.assertGreater(report["totals"]["chatml_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
