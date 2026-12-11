"""Evaluasi held-out test SFT campuran (mendukung B300 BF16 dan fallback FP16 GPU kecil)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path


DEFAULT_PREDICTION_TABLE_COLUMNS = (
    "sample_id",
    "source",
    "task",
    "status",
    "reference",
    "prediction",
    "output_tokens",
    "generation_latency_seconds",
    "input_tokens",
    "json_valid",
    "prompt_schema_shape_match",
    "judging_absolute_error",
)


def balanced_rows(rows: list[dict], limit: int | None = None) -> list[dict]:
    if limit is None or limit <= 0 or limit >= len(rows):
        return list(rows)
    groups = {}
    for row in rows:
        source = (row.get("_mix") or {}).get("origin", "unknown")
        groups.setdefault((source, row.get("task", "lainnya")), []).append(row)

    selected = []
    while len(selected) < limit and any(groups.values()):
        for task in sorted(groups):
            if groups[task] and len(selected) < limit:
                selected.append(groups[task].pop(0))

    return selected


def select_test_rows(rows: list[dict], max_test_rows: int | None = None) -> list[dict]:
    """Select all test rows or a balanced subset when `--max-test-rows` is set."""
    if max_test_rows is None:
        return list(rows)
    if max_test_rows <= 0:
        raise ValueError("--max-test-rows harus > 0")
    return balanced_rows(rows, max_test_rows)


def prompt_schema(prompt: str):
    match = re.search(r"\[SKEMA_KELUARAN\]\s*(.*?)(?=\n\[[^\]]+\]|\Z)", prompt, re.S)
    if not match:
        return None
    block = match.group(1)
    starts = [index for index, char in enumerate(block) if char in "[{"]
    decoder = json.JSONDecoder()
    for start in starts:
        try:
            schema, _ = decoder.raw_decode(block[start:])
            return schema
        except json.JSONDecodeError:
            continue
    return None


def same_json_shape(schema, value) -> bool:
    if isinstance(schema, dict):
        return isinstance(value, dict) and set(value) == set(schema) and all(
            same_json_shape(schema[key], value[key]) for key in schema
        )
    if isinstance(schema, list):
        return isinstance(value, list) and (
            not schema or all(same_json_shape(schema[0], item) for item in value)
        )
    if schema is None:
        return value is None or isinstance(value, (str, int, float, bool))
    if isinstance(schema, bool):
        return isinstance(value, bool)
    if isinstance(schema, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(schema, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)


def score_texts(predictions: list[str], references: list[str]) -> dict:
    import sacrebleu
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = [scorer.score(ref, pred) for ref, pred in zip(references, predictions)]
    result = {
        key: sum(item[key].fmeasure for item in scores) / len(scores)
        for key in ("rouge1", "rouge2", "rougeL")
    }
    result["bleu"] = sacrebleu.corpus_bleu(predictions, [references]).score
    return result


def _resolve_bertscore_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        if hasattr(torch.cuda, "mem_get_info"):
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < 2 * 1024**3:
                return "cpu"
        return "cuda"
    except Exception:
        return "cpu"


def bertscore_by_group(
    predictions_by_group,
    references_by_group,
    device: str = "auto",
    batch_size: int = 32,
):
    groups = list(predictions_by_group)
    predictions = [value for group in groups for value in predictions_by_group[group]]
    references = [value for group in groups for value in references_by_group[group]]
    if not predictions:
        return {}

    from bert_score import score

    target_device = _resolve_bertscore_device(device)
    try:
        _, _, f1 = score(
            predictions,
            references,
            model_type="xlm-roberta-base",
            batch_size=batch_size,
            device=target_device,
            verbose=False,
        )
    except RuntimeError as exc:
        if target_device.startswith("cuda") and "out of memory" in str(exc).lower():
            print("[BERTSCORE_WARN] VRAM penuh untuk CUDA BERTScore; fallback ke CPU.", flush=True)
            _, _, f1 = score(
                predictions,
                references,
                model_type="xlm-roberta-base",
                batch_size=8,
                device="cpu",
                verbose=False,
            )
        else:
            raise
    scores = f1.tolist()
    result = {}
    offset = 0
    for group in groups:
        count = len(predictions_by_group[group])
        result[group] = sum(scores[offset:offset + count]) / count
        offset += count
    return result


def load_prediction_groups(path: Path):
    predictions = defaultdict(list)
    references = defaultdict(list)
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("status") != "generated":
                continue
            group = (row["source"], row["task"])
            predictions[group].append(row["prediction"])
            references[group].append(row["reference"])
    return predictions, references


class FirstTokenTimer:
    def __init__(self, started_at: float):
        self.started_at = started_at
        self.prompt_seen = False
        self.first_token_seconds = None

    def put(self, value) -> None:
        if not self.prompt_seen:
            self.prompt_seen = True
        elif self.first_token_seconds is None:
            self.first_token_seconds = time.perf_counter() - self.started_at

    def end(self) -> None:
        pass


def summarize_inference(timing_by_group) -> dict:
    def summary(values):
        ordered = sorted(value for value in values if value is not None)
        if not ordered:
            return {}
        p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
        return {
            "mean": sum(ordered) / len(ordered),
            "p50": ordered[(len(ordered) - 1) // 2],
            "p95": ordered[p95_index],
            "max": ordered[-1],
        }

    combined = {name: [] for name in ("latency", "ttft", "input_tokens", "output_tokens")}
    result = {"by_source_task": {}}
    for group, metrics in timing_by_group.items():
        key = f"{group[0]}/{group[1]}"
        values = {name: summary(items) for name, items in metrics.items()}
        total_latency = sum(metrics["latency"])
        values["output_tokens_per_second"] = (
            sum(metrics["output_tokens"]) / total_latency if total_latency else 0.0
        )
        values["generated_records"] = len(metrics["latency"])
        result["by_source_task"][key] = values
        for name in combined:
            combined[name].extend(metrics[name])
    result["overall"] = {name: summary(items) for name, items in combined.items()}
    total_latency = sum(combined["latency"])
    result["overall"]["output_tokens_per_second"] = (
        sum(combined["output_tokens"]) / total_latency if total_latency else 0.0
    )
    result["overall"]["generated_records"] = len(combined["latency"])
    result["overall"]["total_generation_latency_seconds"] = total_latency
    return result


def _resolve_eos_token_ids(tokenizer, model=None) -> set[int]:
    try:
        from .model_setup import resolve_chatml_eos_token_ids
    except ImportError:
        from model_setup import resolve_chatml_eos_token_ids

    return set(resolve_chatml_eos_token_ids(tokenizer, model=model))


def _trim_batched_generated_ids(
    seq_ids: list[int],
    max_tokens: int,
    eos_ids: set[int],
    pad_id: int | None,
) -> tuple[list[int], bool]:
    """Stop per-row generated tokens at first EOS or trailing right-pad."""
    trimmed: list[int] = []
    for tok_id in seq_ids[:max_tokens]:
        tok_int = int(tok_id)
        if pad_id is not None and pad_id not in eos_ids and tok_int == pad_id:
            break
        trimmed.append(tok_int)
        if tok_int in eos_ids:
            return trimmed, True
    return trimmed, False


def _prepare_eval_items(
    rows: list[dict],
    tokenizer,
    max_length: int,
    max_new_tokens: int | None = None,
) -> list[dict]:
    items = []
    for idx, row in enumerate(rows):
        messages = row["messages"]
        meta = row.get("metadata", {})
        mix = row.get("_mix") or {}
        origin = mix.get("origin", "unknown")
        task = row.get("task") or meta.get("task_type") or "lainnya"
        sample_id = row.get("sample_id") or mix.get("source_sample_id")
        report_source = "tim5" if origin == "synthetic" else origin

        if meta.get("long_context_generation") and not meta.get("long_context_window") and len(messages) > 21:
            if not messages[-2]["content"].startswith("[KONTEKS LAMA]\n"):
                raise ValueError("Konteks panjang literal belum tersedia")
            messages = [messages[0], messages[-2], messages[-1]]

        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prompt, add_special_tokens=False)
        input_ids = encoded["input_ids"]
        input_tokens = int(input_ids.shape[1] if hasattr(input_ids, "shape") else len(input_ids))
        available_tokens = max_length - input_tokens
        generation_limit = (
            None
            if available_tokens < 1
            else (available_tokens if max_new_tokens is None else min(max_new_tokens, available_tokens))
        )
        items.append({
            "eval_index": idx,
            "sample_id": sample_id,
            "origin": origin,
            "report_source": report_source,
            "task": task,
            "user_prompt": messages[-2]["content"],
            "reference": messages[-1]["content"].strip(),
            "prompt": prompt,
            "input_tokens": input_tokens,
            "available_tokens": available_tokens,
            "generation_limit": generation_limit,
        })
    return items


def _score_and_build_record(
    item: dict,
    prediction: str,
    output_tokens: int,
    reached_limit: bool,
    latency: float,
    ttft: float | None,
    extra: dict | None = None,
) -> dict:
    record = {
        "eval_index": item["eval_index"],
        "sample_id": item["sample_id"],
        "source": item["report_source"],
        "task": item["task"],
        "status": "generated",
        "reference": item["reference"],
        "prediction": prediction,
        "input_tokens": item["input_tokens"],
        "output_tokens": output_tokens,
        "reached_generation_limit": reached_limit,
        "generation_latency_seconds": latency,
        "time_to_first_token_seconds": ttft,
        "output_tokens_per_second": output_tokens / latency if latency else None,
    }
    if extra:
        record.update(extra)

    if item["origin"] == "tim2":
        schema = prompt_schema(item["user_prompt"])
        try:
            parsed = json.loads(prediction)
            is_valid = True
        except (TypeError, json.JSONDecodeError):
            parsed = None
            is_valid = False
        record["json_valid"] = is_valid
        record["prompt_schema_available"] = schema is not None
        if schema is not None:
            shape_match = is_valid and same_json_shape(schema, parsed)
            record["prompt_schema_shape_match"] = bool(shape_match)
        if item["task"] == "judging" and isinstance(parsed, dict):
            predicted_score = parsed.get("final_score")
            try:
                reference_score = json.loads(item["reference"]).get("final_score")
            except (AttributeError, json.JSONDecodeError):
                reference_score = None
            if isinstance(predicted_score, (int, float)) and isinstance(reference_score, (int, float)):
                error = abs(predicted_score - reference_score)
                record["judging_reference_score"] = reference_score
                record["judging_predicted_score"] = predicted_score
                record["judging_absolute_error"] = error
    return record


def _load_existing_records(predictions_path: Path, items: list[dict]) -> dict[int, dict]:
    """Load prior JSONL records keyed by eval_index with FIFO fallback for legacy files."""
    if not predictions_path.is_file():
        return {}
    records_by_idx: dict[int, dict] = {}
    fallback_buckets: dict[tuple, list[int]] = defaultdict(list)
    for item in items:
        fallback_buckets[(item["sample_id"], item["report_source"], item["task"])].append(item["eval_index"])

    legacy_records = []
    for line_no, line in enumerate(predictions_path.read_text(encoding="utf8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(f"[EVAL_RESUME_WARN] Lewati baris JSONL terpotong di baris {line_no}", flush=True)
            continue
        idx = rec.get("eval_index")
        if isinstance(idx, int) and 0 <= idx < len(items):
            records_by_idx[idx] = rec
        else:
            legacy_records.append(rec)

    used = set(records_by_idx)
    for rec in legacy_records:
        key = (rec.get("sample_id"), rec.get("source"), rec.get("task"))
        for candidate_idx in fallback_buckets.get(key, ()):
            if candidate_idx not in used:
                rec = {**rec, "eval_index": candidate_idx}
                records_by_idx[candidate_idx] = rec
                used.add(candidate_idx)
                break
    return records_by_idx


def _resolve_vllm_api_and_model(vllm_url: str, vllm_model: str | None) -> tuple[str, str]:
    base = vllm_url.rstrip("/")
    candidates = [base] if base.endswith("/v1") else [f"{base}/v1", base]
    last_error = None
    for api_base in candidates:
        try:
            req = urllib.request.Request(f"{api_base}/models", method="GET")
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m["id"] for m in data.get("data", []) if "id" in m]
            if vllm_model:
                return api_base, vllm_model
            if models:
                return api_base, models[0]
        except Exception as exc:
            last_error = exc
    if vllm_model:
        return candidates[0], vllm_model
    raise RuntimeError(f"Gagal membaca daftar model dari server vLLM ({vllm_url}): {last_error}")


def _vllm_stream_completion(
    api_base: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    tokenizer,
    timeout_seconds: int = 1800,
) -> tuple[str, int, bool, float, float | None]:
    try:
        from .model_setup import resolve_chatml_stop_strings
    except ImportError:
        from model_setup import resolve_chatml_stop_strings

    payload_dict = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    stop_strings = resolve_chatml_stop_strings(tokenizer)
    if stop_strings:
        payload_dict["stop"] = stop_strings
    payload = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        f"{api_base}/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started_at = time.perf_counter()
    ttft = None
    chunks: list[str] = []
    finish_reason = None
    completion_tokens = None

    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            event = json.loads(body)
            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                text_delta = choice.get("text") or ""
                if text_delta:
                    if ttft is None:
                        ttft = time.perf_counter() - started_at
                    chunks.append(text_delta)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
            usage = event.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])

    latency = time.perf_counter() - started_at
    prediction = "".join(chunks).strip()
    if completion_tokens is None:
        enc = tokenizer(prediction, add_special_tokens=False)["input_ids"]
        completion_tokens = int(enc.shape[1] if hasattr(enc, "shape") else len(enc))
    reached_limit = finish_reason == "length" or (
        completion_tokens >= max_tokens and finish_reason != "stop"
    )
    return prediction, completion_tokens, reached_limit, latency, ttft


def _aggregate_prediction_records(
    records: list[dict],
    selected_count: int,
    wall_seconds: float | None = None,
    cuda_available: bool = False,
) -> dict:
    predictions_by_group = defaultdict(list)
    references_by_group = defaultdict(list)
    json_counts = defaultdict(lambda: defaultdict(int))
    judge_scores = defaultdict(list)
    timing_by_group = defaultdict(
        lambda: {"latency": [], "ttft": [], "input_tokens": [], "output_tokens": []}
    )
    skipped = 0
    generation_limit_count = 0

    for record in sorted(records, key=lambda item: item.get("eval_index", 0)):
        if record.get("status") != "generated":
            skipped += 1
            continue
        group = (record["source"], record["task"])
        predictions_by_group[group].append(record["prediction"])
        references_by_group[group].append(record["reference"])
        generation_limit_count += int(bool(record.get("reached_generation_limit")))
        timing_by_group[group]["latency"].append(record.get("generation_latency_seconds"))
        timing_by_group[group]["ttft"].append(record.get("time_to_first_token_seconds"))
        timing_by_group[group]["input_tokens"].append(record.get("input_tokens"))
        timing_by_group[group]["output_tokens"].append(record.get("output_tokens"))

        if "json_valid" in record:
            json_counts[group]["eligible"] += 1
            json_counts[group]["valid"] += int(bool(record["json_valid"]))
        if record.get("prompt_schema_available"):
            json_counts[group]["schema_available"] += 1
            json_counts[group]["schema_match"] += int(bool(record.get("prompt_schema_shape_match")))
        if "judging_absolute_error" in record:
            err = record["judging_absolute_error"]
            exact = record.get("judging_predicted_score") == record.get("judging_reference_score")
            judge_scores[group].append((err, exact))

    if not predictions_by_group:
        raise ValueError("Semua sampel evaluasi generasi melampaui batas konteks")

    all_predictions = [item for group in predictions_by_group.values() for item in group]
    all_references = [item for group in references_by_group.values() for item in group]
    result = score_texts(all_predictions, all_references)
    result.update(
        count=len(all_predictions),
        skipped=skipped,
        selected=selected_count,
        reached_generation_limit=generation_limit_count,
    )
    inference = summarize_inference(timing_by_group)
    result["inference"] = {key: value for key, value in inference.items() if key == "overall"}
    if wall_seconds is not None:
        result["inference"]["overall"]["wall_clock_generation_seconds"] = wall_seconds

    result["by_source_task"] = {}
    for group, group_predictions in predictions_by_group.items():
        key = f"{group[0]}/{group[1]}"
        values = score_texts(group_predictions, references_by_group[group])
        values.update(count=len(group_predictions))
        counts = json_counts[group]
        if counts["eligible"]:
            values["json_valid_rate"] = counts["valid"] / counts["eligible"]
            values["json_valid_count"] = counts["eligible"]
        if counts["schema_available"]:
            values["prompt_schema_shape_match_rate"] = counts["schema_match"] / counts["schema_available"]
            values["prompt_schema_count"] = counts["schema_available"]
            values["prompt_schema_coverage_rate"] = counts["schema_available"] / counts["eligible"]
        if judge_scores[group]:
            errors = [item[0] for item in judge_scores[group]]
            values["judge_score_mae"] = sum(errors) / len(errors)
            values["judge_score_within_1_rate"] = sum(error <= 1 for error in errors) / len(errors)
            values["judge_score_exact_rate"] = sum(item[1] for item in judge_scores[group]) / len(errors)
            values["judge_score_count"] = len(errors)
        values.update(inference["by_source_task"][key])
        result["by_source_task"][key] = values

    result["by_source"] = {}
    for source in sorted({group[0] for group in predictions_by_group}):
        groups = [group for group in predictions_by_group if group[0] == source]
        source_predictions = [p for group in groups for p in predictions_by_group[group]]
        source_references = [r for group in groups for r in references_by_group[group]]
        result["by_source"][source] = {
            **score_texts(source_predictions, source_references),
            "count": len(source_predictions),
        }

    if cuda_available:
        import torch

        result["infrastructure"] = {
            "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
    return result


def _move_inputs_to_device(encoded, device):
    if hasattr(encoded, "to"):
        return encoded.to(device)
    return {
        k: v.to(device) if hasattr(v, "to") else v
        for k, v in encoded.items()
    }


def evaluate_generation(
    model,
    tokenizer,
    rows,
    max_length,
    limit=20,
    max_new_tokens=None,
    predictions_path=None,
    batch_size: int = 1,
    resume: bool = False,
    vllm_url: str | None = None,
    vllm_model: str | None = None,
    vllm_concurrency: int = 16,
    use_unsloth_for_inference: bool = True,
):
    if batch_size < 1:
        raise ValueError("batch_size harus >= 1")

    selected = balanced_rows(rows, limit)
    predictions_path = Path(predictions_path) if predictions_path else None
    if predictions_path and predictions_path.exists() and not resume:
        raise FileExistsError(f"Pilih file prediksi baru: {predictions_path}")
    if predictions_path:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)

    items = _prepare_eval_items(selected, tokenizer, max_length, max_new_tokens=max_new_tokens)
    existing_by_idx = _load_existing_records(predictions_path, items) if (predictions_path and resume) else {}
    records: list[dict] = [existing_by_idx[idx] for idx in sorted(existing_by_idx)]
    pending = [item for item in items if item["eval_index"] not in existing_by_idx]

    if existing_by_idx:
        print(f"[EVAL_RESUME] Melanjutkan {len(pending)}/{len(items)} sampel tersisa dari {predictions_path}", flush=True)

    skipped_items = [item for item in pending if item["generation_limit"] is None]
    runnable_items = [item for item in pending if item["generation_limit"] is not None]

    if predictions_path and existing_by_idx:
        tmp_path = predictions_path.with_name(f"{predictions_path.name}.resume_tmp")
        tmp_path.write_text(
            "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records),
            encoding="utf8",
        )
        tmp_path.replace(predictions_path)
        stream = predictions_path.open("a", encoding="utf8")
    else:
        stream = predictions_path.open("w", encoding="utf8") if predictions_path else None
    wall_started = time.perf_counter()
    cuda_available = False

    try:
        for item in skipped_items:
            skip_rec = {
                "eval_index": item["eval_index"],
                "sample_id": item["sample_id"],
                "source": item["report_source"],
                "task": item["task"],
                "status": "skipped_context_limit",
                "reference": item["reference"],
            }
            records.append(skip_rec)
            if stream:
                stream.write(json.dumps(skip_rec, ensure_ascii=False) + "\n")
        if stream and skipped_items:
            stream.flush()

        total_target = len(items)
        completed_count = len(records)

        if vllm_url and runnable_items:
            api_base, resolved_model = _resolve_vllm_api_and_model(vllm_url, vllm_model)
            workers = min(max(1, vllm_concurrency), len(runnable_items))
            print(f"[EVAL_VLLM] {len(runnable_items)} sampel ke {api_base} ({resolved_model}, workers={workers})", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    pool.submit(
                        _vllm_stream_completion,
                        api_base,
                        resolved_model,
                        item["prompt"],
                        item["generation_limit"],
                        tokenizer,
                    ): item
                    for item in runnable_items
                }
                for future in as_completed(future_map):
                    item = future_map[future]
                    prediction, output_tokens, reached_limit, latency, ttft = future.result()
                    record = _score_and_build_record(
                        item, prediction, output_tokens, reached_limit, latency, ttft
                    )
                    records.append(record)
                    if stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stream.flush()
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == total_target:
                        elapsed = time.perf_counter() - wall_started
                        print(f"[EVAL_GEN] {completed_count}/{total_target} | elapsed={elapsed:.1f}s", flush=True)

        elif runnable_items:
            import torch

            try:
                from .model_setup import resolve_chatml_eos_token_ids
            except ImportError:
                from model_setup import resolve_chatml_eos_token_ids

            cuda_available = torch.cuda.is_available()
            ordered_eos = resolve_chatml_eos_token_ids(tokenizer, model=model)
            eos_ids = set(ordered_eos)
            eos_arg = (ordered_eos[0] if len(ordered_eos) == 1 else ordered_eos) if ordered_eos else None
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None and ordered_eos:
                pad_id = ordered_eos[0]

            if batch_size == 1:
                if use_unsloth_for_inference:
                    from unsloth import FastModel

                    FastModel.for_inference(model)
                for item in runnable_items:
                    inputs = _move_inputs_to_device(
                        tokenizer(item["prompt"], return_tensors="pt", add_special_tokens=False),
                        model.device,
                    )
                    if cuda_available:
                        torch.cuda.synchronize()
                    started_at = time.perf_counter()
                    streamer = FirstTokenTimer(started_at)
                    with torch.inference_mode():
                        output = model.generate(
                            **inputs,
                            max_new_tokens=item["generation_limit"],
                            do_sample=False,
                            pad_token_id=pad_id,
                            **({"eos_token_id": eos_arg} if eos_arg is not None else {}),
                            streamer=streamer,
                        )
                    if cuda_available:
                        torch.cuda.synchronize()
                    latency = time.perf_counter() - started_at
                    output_tokens = int(output.shape[1] - item["input_tokens"])
                    last_tok = int(output[0, -1])
                    reached_limit = output_tokens >= item["generation_limit"] and last_tok not in eos_ids
                    prediction = tokenizer.decode(
                        output[0, item["input_tokens"]:], skip_special_tokens=True
                    ).strip()
                    record = _score_and_build_record(
                        item, prediction, output_tokens, reached_limit, latency, streamer.first_token_seconds
                    )
                    records.append(record)
                    if stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stream.flush()
                    completed_count += 1
                    print(
                        f"[EVAL_GEN] {completed_count}/{total_target} | out={output_tokens} | lat={latency:.1f}s",
                        flush=True,
                    )
            else:
                sorted_items = sorted(runnable_items, key=lambda x: (x["input_tokens"], x["eval_index"]))
                orig_padding_side = getattr(tokenizer, "padding_side", "right")
                try:
                    for offset in range(0, len(sorted_items), batch_size):
                        batch = sorted_items[offset : offset + batch_size]
                        tokenizer.padding_side = "left"
                        batch_inputs = _move_inputs_to_device(
                            tokenizer(
                                [item["prompt"] for item in batch],
                                padding=True,
                                return_tensors="pt",
                                add_special_tokens=False,
                            ),
                            model.device,
                        )
                        padded_prompt_len = int(batch_inputs["input_ids"].shape[1])
                        batch_gen_limit = max(item["generation_limit"] for item in batch)

                        if cuda_available:
                            torch.cuda.synchronize()
                        started_at = time.perf_counter()
                        with torch.inference_mode():
                            outputs = model.generate(
                                input_ids=batch_inputs["input_ids"],
                                attention_mask=batch_inputs["attention_mask"],
                                max_new_tokens=batch_gen_limit,
                                do_sample=False,
                                pad_token_id=pad_id,
                                **({"eos_token_id": eos_arg} if eos_arg is not None else {}),
                                use_cache=True,
                            )
                        if cuda_available:
                            torch.cuda.synchronize()
                        batch_latency = time.perf_counter() - started_at
                        amortized_latency = batch_latency / len(batch)
                        batch_out_tokens = 0

                        for row_idx, item in enumerate(batch):
                            raw_gen = outputs[row_idx, padded_prompt_len:].tolist()
                            trimmed, ended_eos = _trim_batched_generated_ids(
                                raw_gen, item["generation_limit"], eos_ids, pad_id
                            )
                            output_tokens = len(trimmed)
                            batch_out_tokens += output_tokens
                            reached_limit = output_tokens >= item["generation_limit"] and not ended_eos
                            prediction = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                            record = _score_and_build_record(
                                item,
                                prediction,
                                output_tokens,
                                reached_limit,
                                amortized_latency,
                                None,
                                extra={"generation_batch_size": len(batch), "batch_wall_seconds": batch_latency},
                            )
                            records.append(record)
                            if stream:
                                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        if stream:
                            stream.flush()
                        completed_count += len(batch)
                        tps = batch_out_tokens / batch_latency if batch_latency else 0.0
                        print(
                            f"[EVAL_GEN] {completed_count}/{total_target} | batch={len(batch)} | wall={batch_latency:.1f}s | tok/s={tps:.1f}",
                            flush=True,
                        )
                finally:
                    tokenizer.padding_side = orig_padding_side
    finally:
        if stream:
            stream.close()

    wall_seconds = time.perf_counter() - wall_started if (runnable_items and not existing_by_idx) else None
    return _aggregate_prediction_records(
        records,
        selected_count=len(selected),
        wall_seconds=wall_seconds,
        cuda_available=cuda_available,
    )


def flatten_metrics(values: dict, prefix: str = "") -> dict:
    flattened = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_metrics(value, name))
        elif isinstance(value, (int, float, bool)):
            flattened[name] = value
    return flattened


def macro_source_task_metrics(generation: dict) -> dict:
    metric_names = (
        "rouge1", "rouge2", "rougeL", "bleu", "json_valid_rate",
        "prompt_schema_shape_match_rate", "prompt_schema_coverage_rate",
        "judge_score_mae", "judge_score_within_1_rate", "judge_score_exact_rate",
        "bertscore_f1",
    )
    groups = generation.get("by_source_task", {}).values()
    result = {}
    for name in metric_names:
        values = [group[name] for group in groups if name in group]
        if values:
            result[name] = sum(values) / len(values)
            result[name + "_strata"] = len(values)
    return result


def build_prediction_wandb_table(
    samples_path: Path,
    wandb_mod: object,
    columns: tuple[str, ...] = DEFAULT_PREDICTION_TABLE_COLUMNS,
):
    """Build a W&B Table from a saved JSONL predictions file when rows exist."""
    if not samples_path.is_file() or not hasattr(wandb_mod, "Table"):
        return None
    table_rows = []
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        table_rows.append([item.get(col) for col in columns])
    if not table_rows:
        return None
    return wandb_mod.Table(columns=list(columns), data=table_rows)


def build_source_task_wandb_table(metrics: dict, wandb_mod: object):
    """Build a per-source/task W&B summary Table for interactive bar charts."""
    by_task = metrics.get("by_source_task") or {}
    if not by_task or not hasattr(wandb_mod, "Table"):
        return None
    columns = [
        "source_task",
        "source",
        "task",
        "count",
        "rouge1",
        "rouge2",
        "rougeL",
        "bleu",
        "bertscore_f1",
        "json_valid_rate",
        "prompt_schema_shape_match_rate",
        "judge_score_mae",
        "latency_mean",
        "ttft_mean",
        "output_tokens_per_second",
    ]
    rows = []
    for key in sorted(by_task):
        entry = by_task[key]
        source, _, task = key.partition("/")
        rows.append([
            key,
            source,
            task or key,
            entry.get("count"),
            entry.get("rouge1"),
            entry.get("rouge2"),
            entry.get("rougeL"),
            entry.get("bleu"),
            entry.get("bertscore_f1"),
            entry.get("json_valid_rate"),
            entry.get("prompt_schema_shape_match_rate"),
            entry.get("judge_score_mae"),
            (entry.get("latency") or {}).get("mean"),
            (entry.get("ttft") or {}).get("mean"),
            entry.get("output_tokens_per_second"),
        ])
    return wandb_mod.Table(columns=columns, data=rows)


def log_wandb_test_results(
    run: object,
    metrics: dict,
    predictions_path: Path,
    wandb_mod: object,
) -> None:
    """Log flattened held-out test scalars and interactive W&B Tables."""
    payload = {"test/" + key: value for key, value in flatten_metrics(metrics).items()}
    summary_table = build_source_task_wandb_table(metrics, wandb_mod)
    if summary_table is not None:
        payload["test/summary_by_task"] = summary_table
    samples_table = build_prediction_wandb_table(predictions_path, wandb_mod)
    if samples_table is not None:
        payload["test/samples"] = samples_table
    if payload:
        run.log(payload)


def _load_eval_runtime(
    cfg,
    use_bf16: bool,
    model_path: str | None,
    adapter_path: str | None,
    batch_size: int,
    need_model: bool = True,
):
    """Load Unsloth adapter, plain HF merged/base model, or tokenizer-only runtime for vLLM."""
    try:
        from .config import resolve_hf_token
        from .model_setup import load_model_and_tokenizer
    except ImportError:
        from config import resolve_hf_token
        from model_setup import load_model_and_tokenizer

    hf_token = resolve_hf_token()
    token_kwargs = {"token": hf_token} if hf_token else {}

    if not need_model:
        from transformers import AutoTokenizer

        tok_source = model_path or adapter_path or cfg.model_id
        tok = AutoTokenizer.from_pretrained(tok_source, **token_kwargs)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return None, tok, False

    if adapter_path and not model_path and batch_size == 1:
        model, tok = load_model_and_tokenizer(cfg, use_bf16, adapter_path=adapter_path)
        return model, tok, True

    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    dtype = torch.bfloat16 if use_bf16 else torch.float16
    if adapter_path and not model_path:
        from peft import PeftConfig

        peft_cfg = PeftConfig.from_pretrained(adapter_path, **token_kwargs)
        base_source = peft_cfg.base_model_name_or_path or cfg.model_id
    else:
        base_source = model_path or cfg.model_id

    tok = AutoTokenizer.from_pretrained(adapter_path or base_source, **token_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            base_source, dtype=dtype, device_map="auto", **token_kwargs
        )
    except ValueError:
        model = AutoModelForCausalLM.from_pretrained(
            base_source, dtype=dtype, device_map="auto", **token_kwargs
        )

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tok, False


def main() -> None:
    try:
        from .config import ContentExpertConfig, HARDWARE_PROFILES, configure_wandb_env, setup_cuda_and_precision
        from .data_pipeline import read_jsonl, sha256_file
        from .train import _pin_nothink_chat_template, load_dotenv_if_present, make_conversation_examples
    except ImportError:
        from config import ContentExpertConfig, HARDWARE_PROFILES, configure_wandb_env, setup_cuda_and_precision
        from data_pipeline import read_jsonl, sha256_file
        from train import _pin_nothink_chat_template, load_dotenv_if_present, make_conversation_examples

    load_dotenv_if_present(Path(__file__).resolve().parents[1])

    parser = argparse.ArgumentParser(description="Evaluasi held-out test SFT campuran")
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--model", default=None, help="Path atau HF repo model merged 16-bit atau base model")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    parser.add_argument("--generation-samples", type=int, default=0)
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--filter-overlong", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--bertscore-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--skip-loss", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vllm-url", default=None)
    parser.add_argument("--vllm-model", default=None)
    parser.add_argument("--vllm-concurrency", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--run-name", default="sft-mixed-heldout-test")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    args = parser.parse_args()

    if args.generation_batch_size < 1:
        raise ValueError("--generation-batch-size harus >= 1")
    if args.filter_overlong and args.max_test_rows is None:
        raise ValueError("--filter-overlong hanya boleh dipakai bersama --max-test-rows")
    if not args.adapter and not args.model and not (args.vllm_url and args.skip_loss):
        raise ValueError("Berikan --adapter atau --model (atau gunakan --vllm-url bersama --skip-loss)")

    cfg = ContentExpertConfig(profile=args.profile)
    if args.max_length is not None:
        cfg.max_seq_length = args.max_length
    configure_wandb_env(cfg, cli_project=args.wandb_project, cli_entity=args.wandb_entity)

    use_unsloth_runtime = bool(args.adapter and not args.model and args.generation_batch_size == 1 and not (args.vllm_url and args.skip_loss))
    if use_unsloth_runtime:
        import unsloth  # noqa: F401
    import torch
    import wandb

    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "held_out_test_metrics.json"
    if result_path.exists() and not args.resume:
        raise FileExistsError(f"Pilih output baru: {result_path}")

    need_local_model = not (args.vllm_url and args.skip_loss)
    use_bf16 = True
    if need_local_model or not args.skip_loss:
        if not torch.cuda.is_available():
            raise RuntimeError("Evaluasi memerlukan GPU CUDA")
        use_bf16 = setup_cuda_and_precision(cfg.max_vram_gb)
        if cfg.require_bf16 and not use_bf16:
            raise RuntimeError(f"Profil {cfg.profile} memerlukan GPU BF16")

    model, tokenizer, use_unsloth_for_inference = _load_eval_runtime(
        cfg,
        use_bf16=use_bf16,
        model_path=args.model,
        adapter_path=args.adapter,
        batch_size=args.generation_batch_size,
        need_model=need_local_model,
    )

    prepared = Path(args.prepared_dir).expanduser().resolve()
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    test_filename = manifest.get("split_files", {}).get("test", "test_conversations.jsonl.gz")
    test_path = prepared / test_filename

    if sha256_file(test_path) != manifest.get("split_sha256", {}).get("test"):
        raise ValueError("Checksum test berbeda dari manifest")

    rows = select_test_rows(read_jsonl(test_path), args.max_test_rows)
    loss = None
    test_targets = 0
    if not args.skip_loss:
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        orig_chat_template, nothink_pinned = _pin_nothink_chat_template(tokenizer)
        try:
            dataset = Dataset.from_list(
                make_conversation_examples(
                    rows,
                    tokenizer,
                    cfg.max_seq_length,
                    filter_overlong=args.filter_overlong,
                    include_thinking_kwargs=not nothink_pinned,
                )
            )
            test_targets = len(dataset)
            trainer = SFTTrainer(
                model=model,
                processing_class=tokenizer,
                train_dataset=dataset,
                eval_dataset=dataset,
                args=SFTConfig(
                    output_dir=str(output / "trainer"),
                    assistant_only_loss=True,
                    completion_only_loss=False,
                    max_length=cfg.max_seq_length,
                    packing=False,
                    per_device_eval_batch_size=cfg.eval_bs,
                    bf16=use_bf16,
                    fp16=not use_bf16,
                    report_to="none",
                ),
            )
        finally:
            if orig_chat_template is not None:
                tokenizer.chat_template = orig_chat_template

        loss = trainer.evaluate()["eval_loss"]
        print(f"[EVAL_LOSS] eval_loss={loss:.6f} pada {test_targets} percakapan", flush=True)
        del trainer, dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred_path = output / "held_out_test_predictions.jsonl"
    generation = evaluate_generation(
        model,
        tokenizer,
        rows,
        cfg.max_seq_length,
        limit=args.generation_samples,
        max_new_tokens=args.max_new_tokens,
        predictions_path=pred_path,
        batch_size=args.generation_batch_size,
        resume=args.resume,
        vllm_url=args.vllm_url,
        vllm_model=args.vllm_model,
        vllm_concurrency=args.vllm_concurrency,
        use_unsloth_for_inference=use_unsloth_for_inference,
    )

    if model is not None:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.skip_bertscore:
        load_groups = load_prediction_groups(pred_path)
        scores = bertscore_by_group(*load_groups, device=args.bertscore_device)
        for group, value in scores.items():
            generation["by_source_task"][f"{group[0]}/{group[1]}"]["bertscore_f1"] = value
        for source, values in generation["by_source"].items():
            groups = [group for group in scores if group[0] == source]
            count = sum(len(load_groups[0][group]) for group in groups) if groups else 0
            if count:
                values["bertscore_f1"] = sum(scores[group] * len(load_groups[0][group]) for group in groups) / count
        total = sum(len(load_groups[0][group]) for group in scores)
        if total:
            generation["bertscore_f1"] = sum(scores[group] * len(load_groups[0][group]) for group in scores) / total

    generation["macro_source_task"] = macro_source_task_metrics(generation)
    metrics = {
        **({"eval_loss": loss} if loss is not None else {}),
        **generation,
        "evaluation_target": args.model or args.adapter or args.vllm_model or args.vllm_url,
        "test_records": len(rows),
        **({"test_targets": test_targets} if not args.skip_loss else {}),
        **({"max_test_rows": args.max_test_rows} if args.max_test_rows is not None else {}),
        "test_split_sha256": manifest["split_sha256"]["test"],
        "input_sha256": manifest.get("input_sha256", {}),
        "predictions_file": pred_path.name,
    }

    result_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")

    run = wandb.init(
        entity=cfg.wandb_entity,
        project=cfg.wandb_project,
        name=args.run_name,
        job_type="heldout-test",
        dir=str(output),
    )
    log_wandb_test_results(run, metrics, pred_path, wandb)
    run.finish()

    print("Held-out test:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
