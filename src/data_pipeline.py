"""Gabung sumber Tim 2 dan turunan multi-turn Tim 5; split deterministik per subtopik."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

try:
    from .prompt_builder import mentor_system
except ImportError:
    from prompt_builder import mentor_system


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL or gzipped JSONL into a list of dicts."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def balanced_by_task(rows: list[dict], limit: int) -> list[dict]:
    """Select up to `limit` rows balanced round-robin by (origin, task)."""
    groups = defaultdict(list)
    for row in rows:
        source = (row.get("_mix") or {}).get("origin", "unknown")
        groups[(source, row.get("task", "lainnya"))].append(row)

    selected = []
    position = 0
    tasks = sorted(groups)

    while len(selected) < limit and any(position < len(groups[task]) for task in tasks):
        for task in tasks:
            if position < len(groups[task]) and len(selected) < limit:
                selected.append(groups[task][position])
        position += 1

    return selected


def topic_key(row: dict) -> tuple[str, ...]:
    """Return normalized subtopic tuple used for leak-free grouped splitting."""
    fields = ("jenjang", "kelas", "mapel", "bab", "sub_bab")
    parts = tuple(" ".join(str(row.get(field) or "").casefold().split()) for field in fields)

    if any(not value for value in parts):
        raise ValueError(f"Metadata subtopik tidak lengkap pada {row.get('sample_id')}")

    return parts


def _parse_grade(raw_grade) -> int | None:
    if isinstance(raw_grade, int) and not isinstance(raw_grade, bool):
        return raw_grade
    if isinstance(raw_grade, str):
        match = re.search(r"\d+", raw_grade)
        if match:
            return int(match.group(0))
    return None


def mentor_system_for(row: dict) -> str:
    """Build the training system prompt from row metadata, never source instructions."""
    metadata = row.get("metadata") or {}
    grade = _parse_grade(row.get("kelas")) or _parse_grade(metadata.get("grade")) or _parse_grade(metadata.get("kelas"))

    info = {
        "subject": row.get("mapel") or metadata.get("mata_pelajaran"),
        "grade": grade,
        "level": row.get("jenjang") or metadata.get("jenjang"),
        "task": row.get("task") or metadata.get("task_type"),
        "topic": row.get("sub_bab") or metadata.get("topic") or "",
    }
    if not all(info[key] for key in ("subject", "grade", "level", "task")):
        raise ValueError(f"Metadata untuk system prompt mentor tidak lengkap: {row.get('sample_id')}")
    return mentor_system(info)


def assign_topics(
    source_rows: list[dict],
    synthetic_rows: list[dict] | None = None,
    seed: int = 42,
    val_ratio: float = 0.03,
    test_ratio: float = 0.03,
) -> dict[tuple[str, ...], str]:
    """Keep each subtopic intact while matching total and source/task targets."""
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError("Rasio split tidak valid")

    group_counts = defaultdict(Counter)
    all_rows = [("tim2", row) for row in source_rows]
    all_rows.extend(("synthetic", row) for row in (synthetic_rows or []))
    totals = Counter()
    for origin, row in all_rows:
        group = topic_key(row)
        task = row.get("task") or (row.get("metadata") or {}).get("task_type") or "lainnya"
        key = (origin, task)
        group_counts[group][key] += 1
        totals[key] += 1

    targets = {
        name: {key: total * ratio for key, total in totals.items()}
        for name, ratio in (("validation", val_ratio), ("test", test_ratio))
    }
    total_targets = {
        "validation": len(all_rows) * val_ratio,
        "test": len(all_rows) * test_ratio,
    }
    rng = random.Random(seed)
    assignment = {}
    topics = list(group_counts)
    rng.shuffle(topics)
    topics.sort(key=lambda group: sum(group_counts[group].values()), reverse=True)
    counts = {name: Counter() for name in targets}
    record_counts = Counter()
    selected_topics = Counter()

    def split_cost(name: str, vector: Counter) -> float:
        task_cost = sum(
            ((counts[name][key] + amount - targets[name][key]) ** 2
             - (counts[name][key] - targets[name][key]) ** 2)
            / max(targets[name][key], 1.0)
            for key, amount in vector.items()
        )
        amount = sum(vector.values())
        total_target = total_targets[name]
        total_cost = (
            (record_counts[name] + amount - total_target) ** 2
            - (record_counts[name] - total_target) ** 2
        ) / max(total_target, 1.0)
        return task_cost / max(len(totals), 1) + total_cost

    for group in topics:
        vector = group_counts[group]
        best = min(targets, key=lambda name: (split_cost(name, vector), name))
        if selected_topics["validation"] == 0:
            best = "validation"
        elif selected_topics["test"] == 0:
            best = "test"
        elif split_cost(best, vector) >= 0:
            assignment[group] = "train"
            continue

        assignment[group] = best
        counts[best].update(vector)
        record_counts[best] += sum(vector.values())
        selected_topics[best] += 1

    if set(assignment.values()) != {"train", "validation", "test"}:
        raise ValueError("Split train/validation/test harus terisi")

    return assignment


def prepare_rows(
    source_rows: list[dict],
    synthetic_rows: list[dict],
    seed: int = 42,
    val_ratio: float = 0.03,
    test_ratio: float = 0.03,
) -> tuple[dict[str, list[dict]], dict]:
    """Validate, deduplicate, normalize system prompts, and group-split both datasets."""
    long_records = {}
    windows = defaultdict(set)

    for row in synthetic_rows:
        meta = row.get("metadata") or {}
        synthesis = meta.get("sintesis_multiturn") or {}
        window = meta.get("long_context_window")

        if window:
            parent = synthesis.get("parent_variant_id")
            target = window.get("target_turn")
            if not parent or not isinstance(target, int) or target in windows[parent]:
                raise ValueError("Konteks panjang tidak memiliki parent/turn unik")
            windows[parent].add(target)

        elif meta.get("long_context_generation"):
            identity = synthesis.get("variant_id")
            if not identity or identity in long_records:
                raise ValueError("ID percakapan panjang tidak valid")
            long_records[identity] = row

    for identity, row in long_records.items():
        n_pairs = (len(row["messages"]) - 1) // 2
        expected_turns = set(range(11, n_pairs + 1))

        if identity in windows:
            if windows[identity] != expected_turns:
                raise ValueError(f"Record konteks turunan tidak lengkap: {identity}")
            continue

        long_context = row["metadata"].get("long_context_generation") or {}
        declared_windows = {
            int(turn)
            for turn in (long_context.get("windows") or {})
        }
        inline_windows = {
            turn
            for turn in expected_turns
            if row["messages"][2 * turn - 1]["content"].startswith("[KONTEKS LAMA]\n")
        }

        if expected_turns and (
            declared_windows != expected_turns or inline_windows != expected_turns
        ):
            raise ValueError(f"Konteks inline turn 11 ke atas tidak lengkap: {identity}")

    extra_windows = set(windows) - set(long_records)
    if extra_windows:
        raise ValueError(f"Record konteks turunan tidak memiliki percakapan induk: {sorted(extra_windows)[:3]}")

    originals = {}
    for row in source_rows:
        identity = row.get("sample_id")
        if not identity or identity in originals:
            raise ValueError(f"sample_id sumber hilang atau duplikat: {identity}")
        originals[identity] = row

    assignment = assign_topics(source_rows, synthetic_rows, seed, val_ratio, test_ratio)

    out = {"train": [], "validation": [], "test": []}
    seen_ids = set()
    seen_messages = set()
    report = Counter()

    for origin, rows in (("tim2", source_rows), ("synthetic", synthetic_rows)):
        for row in rows:
            metadata = row.get("metadata") or {}
            synthesis = metadata.get("sintesis_multiturn") or {}
            source_id = row.get("sample_id") if origin == "tim2" else synthesis.get("source_sample_id")

            original = originals.get(source_id)
            if original is None:
                raise ValueError(f"Sumber Tim 2 tidak ditemukan untuk {source_id}")

            if topic_key(row) != topic_key(original):
                raise ValueError(f"Metadata subtopik tidak cocok untuk {source_id}")

            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or not messages
                or messages[0].get("role") != "system"
                or messages[-1].get("role") != "assistant"
                or len(messages) % 2 != 1
            ):
                raise ValueError(f"Format messages tidak valid: {source_id}")

            if any(
                not isinstance(msg.get("content"), str)
                or msg.get("role") != ("user" if i % 2 else "assistant")
                for i, msg in enumerate(messages[1:], 1)
            ):
                raise ValueError(f"Role tidak bergantian: {source_id}")

            messages = [dict(message) for message in messages]
            messages[0] = {
                "role": "system",
                "content": mentor_system_for(row),
            }

            identity = source_id if origin == "tim2" else synthesis.get("variant_id")
            if not identity or (origin, identity) in seen_ids:
                raise ValueError(f"ID record duplikat atau kosong: {identity}")
            seen_ids.add((origin, identity))

            fingerprint = hashlib.sha256(
                json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            if fingerprint in seen_messages:
                report["identical_messages_skipped"] += 1
                continue
            seen_messages.add(fingerprint)

            split = assignment[topic_key(original)]
            row = dict(row)
            row["messages"] = messages
            row["split"] = split

            is_synthetic_match = bool(
                origin == "synthetic"
                and not metadata.get("long_context_window")
                and len(messages) > 2
                and messages[2]["content"] == original["messages"][2]["content"]
            )

            row["_mix"] = {
                "origin": origin,
                "source_sample_id": source_id,
                "source_first_assistant_matches": is_synthetic_match,
            }

            out[split].append(row)
            report[f"{origin}_{split}"] += 1

    rng = random.Random(seed)
    for rows in out.values():
        rng.shuffle(rows)

    report["source_records"] = len(source_rows)
    report["synthetic_records"] = len(synthetic_rows)
    report["topic_count"] = len(assignment)
    report["task_counts"] = {
        split: {
            origin: dict(sorted(Counter(
                row.get("task") or (row.get("metadata") or {}).get("task_type") or "lainnya"
                for row in out[split]
                if row.get("split") == split and row.get("_mix", {}).get("origin") == origin
            ).items()))
            for origin in ("tim2", "synthetic")
        }
        for split in out
    }

    return out, dict(report)


def prepare_files(
    source_path: str | Path,
    synthetic_path: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    val_ratio: float = 0.03,
    test_ratio: float = 0.03,
    source_repo: str | None = None,
    source_revision: str | None = None,
    overwrite: bool = False,
) -> dict:
    """Read raw JSONL sources, write split `.jsonl.gz` files and `manifest.json`."""
    source_path = Path(source_path)
    synthetic_path = Path(synthetic_path)
    output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Pilih output baru agar data tidak tertimpa: {output_dir}")

    source = read_jsonl(source_path)
    synthetic = read_jsonl(synthetic_path)

    splits, report = prepare_rows(
        source, synthetic, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    for split, rows in splits.items():
        with gzip.open(
            output_dir / f"{split}_conversations.jsonl.gz", "wt", encoding="utf8", compresslevel=1
        ) as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    assignment_path = output_dir / "split_assignments.jsonl.gz"
    with gzip.open(assignment_path, "wt", encoding="utf8", compresslevel=1) as stream:
        for split, rows in splits.items():
            for row in rows:
                metadata = row.get("metadata") or {}
                synthesis = metadata.get("sintesis_multiturn") or {}
                stream.write(json.dumps({
                    "record_id": (
                        row.get("sample_id")
                        if row.get("_mix", {}).get("origin") == "tim2"
                        else synthesis.get("variant_id") or row.get("sample_id")
                    ),
                    "source_sample_id": row.get("_mix", {}).get("source_sample_id"),
                    "source": row.get("_mix", {}).get("origin"),
                    "task": row.get("task") or metadata.get("task_type"),
                    "subtopic": list(topic_key(row)),
                    "split": split,
                }, ensure_ascii=False) + "\n")

    report.update(
        seed=seed,
        target_ratios={"train": 1 - val_ratio - test_ratio, "validation": val_ratio, "test": test_ratio},
        split_method="macro_task_and_total_proportional_subtopic_grouped",
        source=source_path.name,
        source_repo=source_repo,
        source_revision=source_revision,
        source_uri=(
            f"https://huggingface.co/datasets/{source_repo}/resolve/{source_revision}/final/all.jsonl"
            if source_repo and source_revision else None
        ),
        synthetic=synthetic_path.name,
        input_sha256={
            "tim2": sha256_file(source_path),
            "synthetic": sha256_file(synthetic_path),
        },
        split_files={split: f"{split}_conversations.jsonl.gz" for split in splits},
        split_sha256={
            split: sha256_file(output_dir / f"{split}_conversations.jsonl.gz")
            for split in splits
        },
        assignment_file=assignment_path.name,
        assignment_sha256=sha256_file(assignment_path),
    )

    (output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Gabung dataset Tim 2 + Tim 5 dan buat split 94/3/3.")
    parser.add_argument("--source", help="Salinan lokal all.jsonl; kosong untuk unduh dari HF")
    parser.add_argument("--repo", default="aitf-ub-b2-2026/ub-sr-02-sft")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--synthetic", required=True, help="Path sft_final_tim5_emosiConv_clean.jsonl")
    parser.add_argument("--output", required=True, help="Folder output prepared")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.03)
    parser.add_argument("--test-ratio", type=float, default=0.03)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source = args.source
    source_repo = args.repo if not source else None
    source_revision = args.revision if not source else None
    if not source:
        from huggingface_hub import hf_hub_download
        source = hf_hub_download(
            repo_id=args.repo,
            filename="final/all.jsonl",
            repo_type="dataset",
            revision=args.revision,
        )

    result = prepare_files(
        source,
        args.synthetic,
        args.output,
        seed=args.seed,
        val_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        source_repo=source_repo,
        source_revision=source_revision,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
