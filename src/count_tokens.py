"""Audit distribusi token & panjang sequence dataset SFT dengan tokenizer Qwen3.5."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

DEFAULT_MODEL_ID = "aitf-ub-b2-2026/ub-sr-all-cpt"
LENGTH_CUTOFFS = (4096, 6144, 8192, 10240, 12288, 16384, 32768)
_CHATML_HEADER_RE = re.compile(r"<\|im_start\|>(system|user|assistant)\n")


def iter_jsonl(path: Path) -> Iterable[dict]:
    """Yield parsed JSON objects from a `.jsonl` or `.jsonl.gz` file."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def messages_fingerprint(messages: list[dict]) -> bytes:
    """Return a compact SHA-256 digest matching data_pipeline.py dedup."""
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).digest()


def format_chatml(messages: list[dict], tokenizer) -> str:
    """Serialize messages using the tokenizer's chat template (enable_thinking=False)."""
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def find_assistant_spans(text: str, messages: list[dict]) -> list[tuple[int, int]] | None:
    """Locate character spans of assistant turns in ChatML text; None if markers collide."""
    headers = list(_CHATML_HEADER_RE.finditer(text))
    if [h.group(1) for h in headers] != [m.get("role") for m in messages]:
        return None
    spans = []
    for header in headers:
        end = text.find("<|im_end|>", header.end())
        if end < 0:
            return None
        if header.group(1) == "assistant":
            spans.append((header.end(), end + len("<|im_end|>")))
    return spans


def _percentile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize_lengths(lengths: list[int]) -> dict:
    """Compute distribution stats and threshold exceedances for token lengths."""
    if not lengths:
        return {"count": 0}
    ordered = sorted(lengths)
    n = len(ordered)
    return {
        "count": n,
        "min": ordered[0],
        "mean": round(sum(ordered) / n, 2),
        "p50": round(_percentile(ordered, 0.50), 1),
        "p90": round(_percentile(ordered, 0.90), 1),
        "p95": round(_percentile(ordered, 0.95), 1),
        "p99": round(_percentile(ordered, 0.99), 1),
        "max": ordered[-1],
        "exceeding_max_length": {
            str(cap): sum(1 for x in ordered if x > cap) for cap in LENGTH_CUTOFFS
        },
    }


def _row_task(row: dict) -> str:
    meta = row.get("metadata") or {}
    return str(row.get("task") or meta.get("task_type") or "unknown")


def count_dataset_tokens(
    rows: Iterable[dict],
    tokenizer,
    batch_size: int = 256,
    seen_hashes: set[bytes] | None = None,
    top_k_longest: int = 10,
    show_progress: bool = True,
) -> dict:
    """Count ChatML, assistant-only, and raw content tokens across streamed SFT rows."""
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("Fast tokenizer diperlukan untuk offset mapping.")

    t0 = time.perf_counter()
    lengths: list[int] = []
    totals = {
        "records": 0,
        "skipped_duplicates": 0,
        "messages": 0,
        "assistant_turns": 0,
        "chatml_tokens": 0,
        "assistant_chatml_tokens": 0,
        "prompt_context_tokens": 0,
        "raw_content_tokens": 0,
        "raw_assistant_content_tokens": 0,
        "characters_raw_content": 0,
    }
    by_task: dict[str, dict] = defaultdict(
        lambda: {
            "records": 0,
            "assistant_turns": 0,
            "chatml_tokens": 0,
            "assistant_chatml_tokens": 0,
            "raw_content_tokens": 0,
            "max_chatml_tokens": 0,
        }
    )
    longest_samples: list[dict] = []
    batch: list[dict] = []

    pbar = None
    if show_progress:
        try:
            from tqdm.auto import tqdm
            pbar = tqdm(desc="Tokenizing", unit="rec")
        except ImportError:
            pbar = None

    def flush(items: list[dict]) -> None:
        if not items:
            return
        texts = []
        spans_list = []
        raw_texts = []
        raw_slices = []
        raw_roles = []

        for row in items:
            msgs = row["messages"]
            text = format_chatml(msgs, tokenizer)
            texts.append(text)
            spans_list.append(find_assistant_spans(text, msgs))
            start_idx = len(raw_texts)
            for msg in msgs:
                raw_texts.append(msg["content"])
                raw_roles.append(msg["role"])
            raw_slices.append((start_idx, len(raw_texts)))

        encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        raw_encoded = tokenizer(raw_texts, add_special_tokens=False)
        raw_lens = [len(ids) for ids in raw_encoded["input_ids"]]

        for idx, row in enumerate(items):
            ids = encoded["input_ids"][idx]
            offsets = encoded["offset_mapping"][idx]
            spans = spans_list[idx]
            chatml_tok = len(ids)

            s_i, e_i = raw_slices[idx]
            raw_tok = sum(raw_lens[s_i:e_i])
            raw_asst_tok = sum(
                raw_lens[j] for j in range(s_i, e_i) if raw_roles[j] == "assistant"
            )

            if spans is not None:
                asst_tok = sum(
                    1
                    for start, end in offsets
                    if end > start and any(start >= a and end <= b for a, b in spans)
                )
            else:
                asst_tok = raw_asst_tok

            prompt_tok = chatml_tok - asst_tok
            msgs = row["messages"]
            asst_turns = sum(1 for m in msgs if m.get("role") == "assistant")
            task = _row_task(row)

            totals["records"] += 1
            totals["messages"] += len(msgs)
            totals["assistant_turns"] += asst_turns
            totals["chatml_tokens"] += chatml_tok
            totals["assistant_chatml_tokens"] += asst_tok
            totals["prompt_context_tokens"] += prompt_tok
            totals["raw_content_tokens"] += raw_tok
            totals["raw_assistant_content_tokens"] += raw_asst_tok
            totals["characters_raw_content"] += sum(len(m["content"]) for m in msgs)
            lengths.append(chatml_tok)

            t_stat = by_task[task]
            t_stat["records"] += 1
            t_stat["assistant_turns"] += asst_turns
            t_stat["chatml_tokens"] += chatml_tok
            t_stat["assistant_chatml_tokens"] += asst_tok
            t_stat["raw_content_tokens"] += raw_tok
            if chatml_tok > t_stat["max_chatml_tokens"]:
                t_stat["max_chatml_tokens"] = chatml_tok

            if top_k_longest > 0:
                entry = {
                    "sample_id": row.get("sample_id"),
                    "task": task,
                    "turns": asst_turns,
                    "chatml_tokens": chatml_tok,
                    "assistant_chatml_tokens": asst_tok,
                }
                if len(longest_samples) < top_k_longest:
                    longest_samples.append(entry)
                    longest_samples.sort(key=lambda x: x["chatml_tokens"], reverse=True)
                elif chatml_tok > longest_samples[-1]["chatml_tokens"]:
                    longest_samples[-1] = entry
                    longest_samples.sort(key=lambda x: x["chatml_tokens"], reverse=True)

        if pbar is not None:
            pbar.update(len(items))

    for row in rows:
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError(f"Record tidak memiliki messages valid: {row.get('sample_id')}")
        if seen_hashes is not None:
            digest = messages_fingerprint(msgs)
            if digest in seen_hashes:
                totals["skipped_duplicates"] += 1
                continue
            seen_hashes.add(digest)
        batch.append(row)
        if len(batch) >= batch_size:
            flush(batch)
            batch.clear()

    flush(batch)
    if pbar is not None:
        pbar.close()

    task_summary = {}
    for task, stat in sorted(by_task.items()):
        rec = stat["records"]
        task_summary[task] = {
            **stat,
            "mean_chatml_tokens": round(stat["chatml_tokens"] / rec, 2) if rec else 0.0,
        }

    return {
        "totals": totals,
        "chatml_length_distribution": summarize_lengths(lengths),
        "by_task": task_summary,
        "top_longest_records": longest_samples,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def load_qwen_tokenizer(model_id: str = DEFAULT_MODEL_ID, local_files_only: bool = False):
    """Load fast Qwen3.5 tokenizer without downloading model weights."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if not getattr(tok, "is_fast", False):
        raise RuntimeError(f"Tokenizer {model_id} bukan fast tokenizer.")
    return tok


def print_report(label: str, report: dict) -> None:
    """Print a concise readable summary of token counts."""
    t = report["totals"]
    dist = report["chatml_length_distribution"]
    print(f"\n=== {label} ===")
    print(f"Records               : {t['records']:,} (dup skipped: {t['skipped_duplicates']:,})")
    print(f"Assistant turns       : {t['assistant_turns']:,}")
    print(f"ChatML tokens (total) : {t['chatml_tokens']:,}")
    print(f"  - Assistant targets : {t['assistant_chatml_tokens']:,}")
    print(f"  - Prompt / context  : {t['prompt_context_tokens']:,}")
    if dist.get("count"):
        print(
            f"Tokens/record         : min={dist['min']:,} | mean={dist['mean']:,.1f} | "
            f"p50={dist['p50']:,.0f} | p95={dist['p95']:,.0f} | p99={dist['p99']:,.0f} | max={dist['max']:,}"
        )
        over = ", ".join(f">{k}: {v:,}" for k, v in dist["exceeding_max_length"].items())
        print(f"Exceeding cap         : {over}")
    print(f"Elapsed               : {report['elapsed_seconds']}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit token dataset SFT dengan tokenizer Qwen3.5.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Daftar file .jsonl atau .jsonl.gz")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Model/tokenizer ID Hugging Face")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dedup", action="store_true", help="Deduplikasi identik berdasarkan messages")
    parser.add_argument("--output", default=None, help="Path file JSON hasil ringkasan")
    parser.add_argument("--local-only", action="store_true", help="Hanya pakai cache tokenizer lokal")
    args = parser.parse_args()

    tokenizer = load_qwen_tokenizer(args.model, local_files_only=args.local_only)
    seen = set() if args.dedup else None

    results = {
        "tokenizer_id": args.model,
        "vocab_size": tokenizer.vocab_size,
        "has_chat_template": bool(getattr(tokenizer, "chat_template", None)),
        "dedup_enabled": args.dedup,
        "files": {},
    }

    combined = None
    global_max = 0
    for item in args.inputs:
        path = Path(item)
        report = count_dataset_tokens(
            iter_jsonl(path), tokenizer, batch_size=args.batch_size, seen_hashes=seen
        )
        results["files"][path.name] = {"path": str(path), **report}
        print_report(path.name, report)
        global_max = max(global_max, report["chatml_length_distribution"].get("max", 0))
        if combined is None:
            combined = dict(report["totals"])
        else:
            for key in combined:
                combined[key] += report["totals"][key]

    if len(args.inputs) > 1 and combined is not None:
        results["combined_totals"] = {**combined, "max_chatml_tokens": global_max}
        print(f"\n=== GABUNGAN ({len(args.inputs)} file) ===")
        print(f"Total records         : {combined['records']:,}")
        print(f"Total assistant turns : {combined['assistant_turns']:,}")
        print(f"ChatML tokens (total) : {combined['chatml_tokens']:,}")
        print(f"Max sequence tokens   : {global_max:,}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nRingkasan disimpan ke: {out_path}")


if __name__ == "__main__":
    main()
