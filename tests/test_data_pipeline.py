import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_pipeline import prepare_rows


def make_record(sample_id, sub_bab):
    return {
        "sample_id": sample_id,
        "task": "materi",
        "jenjang": "SD",
        "kelas": "Kelas 4",
        "mapel": "Matematika",
        "bab": "Bab 1",
        "sub_bab": sub_bab,
        "messages": [
            {"role": "system", "content": "Jadilah mentor."},
            {"role": "user", "content": "Jelaskan."},
            {"role": "assistant", "content": "Baik."},
        ],
        "metadata": {"task_type": "materi"},
    }


def make_long_variant(source):
    messages = [source["messages"][0]]
    windows = {}
    for turn in range(1, 12):
        if turn <= 10:
            user_content = f"Pertanyaan siswa turn {turn}."
        else:
            user_content = "[KONTEKS LAMA]\nRingkasan percakapan.\n\n[PERTANYAAN SISWA]\nApa yang tadi dibahas?"
            windows[str(turn)] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        messages.extend([
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": f"Jawaban turn {turn}."},
        ])

    variant = dict(source)
    variant["messages"] = messages
    variant["metadata"] = {
        **source["metadata"],
        "sintesis_multiturn": {
            "source_sample_id": source["sample_id"],
            "variant_id": "long-variant-1",
        },
        "long_context_generation": {"windows": windows},
    }
    return variant


class IntegratedDataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.sources = [make_record(f"source-{i}", f"Subbab {i}") for i in range(6)]
        self.long_variant = make_long_variant(self.sources[0])

    def test_inline_context_is_accepted_and_split_with_source(self):
        splits, report = prepare_rows(self.sources, [self.long_variant], seed=42)
        source_split = next(
            split
            for split, rows in splits.items()
            if any(row["sample_id"] == self.sources[0]["sample_id"] for row in rows)
        )
        variant_split = next(
            split
            for split, rows in splits.items()
            if any(row["metadata"].get("sintesis_multiturn") for row in rows)
        )
        self.assertEqual(source_split, variant_split)
        self.assertEqual(report["topic_count"], 6)
        self.assertIn("[EMOSI SISWA: ...]", splits[source_split][0]["messages"][0]["content"])

    def test_missing_inline_turn_context_is_rejected(self):
        self.long_variant["messages"][21]["content"] = "Pertanyaan tanpa konteks."
        with self.assertRaisesRegex(ValueError, "Konteks inline"):
            prepare_rows(self.sources, [self.long_variant], seed=42)


if __name__ == "__main__":
    unittest.main()
