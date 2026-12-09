"""Evaluasi held-out test SFT campuran (mendukung B300 BF16 dan fallback FP16 GPU kecil)."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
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


def bertscore_by_group(predictions_by_group, references_by_group):
    groups = list(predictions_by_group)
    predictions = [value for group in groups for value in predictions_by_group[group]]
    references = [value for group in groups for value in references_by_group[group]]
    if not predictions:
        return {}

    from bert_score import score

    _, _, f1 = score(
        predictions,
        references,
        model_type="xlm-roberta-base",
        batch_size=8,
        device="cpu",
        verbose=False,
    )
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


def evaluate_generation(
    model, tokenizer, rows, max_length, limit=20, max_new_tokens=None, predictions_path=None
):
    import torch
    from unsloth import FastModel

    FastModel.for_inference(model)
    selected = balanced_rows(rows, limit)
    predictions_path = Path(predictions_path) if predictions_path else None
    if predictions_path and predictions_path.exists():
        raise FileExistsError(f"Pilih file prediksi baru: {predictions_path}")
    if predictions_path:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)

    predictions_by_group = defaultdict(list)
    references_by_group = defaultdict(list)
    json_counts = defaultdict(lambda: defaultdict(int))
    judge_scores = defaultdict(list)
    timing_by_group = defaultdict(
        lambda: {"latency": [], "ttft": [], "input_tokens": [], "output_tokens": []}
    )
    skipped = 0
    generation_limit_count = 0

    stream = predictions_path.open("w", encoding="utf8") if predictions_path else None
    try:
        for row in selected:
            messages = row["messages"]
            meta = row.get("metadata", {})
            mix = row.get("_mix") or {}
            origin = mix.get("origin", "unknown")
            task = row.get("task") or meta.get("task_type") or "lainnya"
            sample_id = row.get("sample_id") or mix.get("source_sample_id")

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
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            input_tokens = int(inputs["input_ids"].shape[1])
            available_tokens = max_length - input_tokens

            if available_tokens < 1:
                skipped += 1
                if stream:
                    stream.write(json.dumps({
                        "sample_id": sample_id, "source": origin, "task": task,
                        "status": "skipped_context_limit", "reference": messages[-1]["content"],
                    }, ensure_ascii=False) + "\n")
                continue

            generation_limit = available_tokens if max_new_tokens is None else min(max_new_tokens, available_tokens)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started_at = time.perf_counter()
            streamer = FirstTokenTimer(started_at)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=generation_limit,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    streamer=streamer,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency = time.perf_counter() - started_at
            output_tokens = int(output.shape[1] - input_tokens)
            reached_generation_limit = output_tokens >= generation_limit and int(output[0, -1]) != tokenizer.eos_token_id
            generation_limit_count += int(reached_generation_limit)

            prediction = tokenizer.decode(
                output[0, input_tokens:], skip_special_tokens=True
            ).strip()
            reference = messages[-1]["content"].strip()
            report_source = "tim5" if origin == "synthetic" else origin
            group = (report_source, task)
            predictions_by_group[group].append(prediction)
            references_by_group[group].append(reference)
            timing_by_group[group]["latency"].append(latency)
            timing_by_group[group]["ttft"].append(streamer.first_token_seconds)
            timing_by_group[group]["input_tokens"].append(input_tokens)
            timing_by_group[group]["output_tokens"].append(output_tokens)
            record = {
                "sample_id": sample_id,
                "source": report_source,
                "task": task,
                "status": "generated",
                "reference": reference,
                "prediction": prediction,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reached_generation_limit": reached_generation_limit,
                "generation_latency_seconds": latency,
                "time_to_first_token_seconds": streamer.first_token_seconds,
                "output_tokens_per_second": output_tokens / latency if latency else None,
            }

            if origin == "tim2":
                user_prompt = messages[-2]["content"]
                schema = prompt_schema(user_prompt)
                try:
                    parsed = json.loads(prediction)
                    is_valid = True
                except (TypeError, json.JSONDecodeError):
                    parsed = None
                    is_valid = False
                json_counts[group]["eligible"] += 1
                json_counts[group]["valid"] += int(is_valid)
                record["json_valid"] = is_valid
                record["prompt_schema_available"] = schema is not None
                if schema is not None:
                    shape_match = is_valid and same_json_shape(schema, parsed)
                    record["prompt_schema_shape_match"] = bool(shape_match)
                    json_counts[group]["schema_available"] += 1
                    json_counts[group]["schema_match"] += int(shape_match)
                if task == "judging" and isinstance(parsed, dict):
                    predicted_score = parsed.get("final_score")
                    try:
                        reference_score = json.loads(reference).get("final_score")
                    except (AttributeError, json.JSONDecodeError):
                        reference_score = None
                    if isinstance(predicted_score, (int, float)) and isinstance(reference_score, (int, float)):
                        error = abs(predicted_score - reference_score)
                        judge_scores[group].append((error, predicted_score == reference_score))
                        record["judging_reference_score"] = reference_score
                        record["judging_predicted_score"] = predicted_score
                        record["judging_absolute_error"] = error

            if stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        if stream:
            stream.close()

    if not predictions_by_group:
        raise ValueError("Semua sampel evaluasi generasi melampaui batas konteks")

    all_predictions = [item for group in predictions_by_group.values() for item in group]
    all_references = [item for group in references_by_group.values() for item in group]
    result = score_texts(all_predictions, all_references)
    result.update(count=len(all_predictions), skipped=skipped, selected=len(selected),
                  reached_generation_limit=generation_limit_count)
    inference = summarize_inference(timing_by_group)
    result["inference"] = {key: value for key, value in inference.items() if key == "overall"}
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
    if torch.cuda.is_available():
        result["infrastructure"] = {
            "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
    return result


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


def main() -> None:
    try:
        from .config import ContentExpertConfig, HARDWARE_PROFILES, configure_wandb_env, setup_cuda_and_precision
        from .data_pipeline import read_jsonl, sha256_file
        from .model_setup import load_model_and_tokenizer
        from .train import _pin_nothink_chat_template, load_dotenv_if_present, make_conversation_examples
    except ImportError:
        from config import ContentExpertConfig, HARDWARE_PROFILES, configure_wandb_env, setup_cuda_and_precision
        from data_pipeline import read_jsonl, sha256_file
        from model_setup import load_model_and_tokenizer
        from train import _pin_nothink_chat_template, load_dotenv_if_present, make_conversation_examples

    load_dotenv_if_present(Path(__file__).resolve().parents[1])

    parser = argparse.ArgumentParser(description="Evaluasi held-out test SFT campuran")
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    parser.add_argument("--generation-samples", type=int, default=0)
    parser.add_argument("--max-test-rows", type=int, default=None)
    parser.add_argument("--filter-overlong", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--run-name", default="sft-mixed-heldout-test")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    args = parser.parse_args()

    if args.filter_overlong and args.max_test_rows is None:
        raise ValueError("--filter-overlong hanya boleh dipakai bersama --max-test-rows")

    cfg = ContentExpertConfig(profile=args.profile)
    if args.max_length is not None:
        cfg.max_seq_length = args.max_length
    configure_wandb_env(cfg, cli_project=args.wandb_project, cli_entity=args.wandb_entity)

    import unsloth  # noqa: F401
    import torch
    import wandb
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "held_out_test_metrics.json"
    if result_path.exists():
        raise FileExistsError(f"Pilih output baru: {result_path}")

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluasi memerlukan GPU CUDA")

    use_bf16 = setup_cuda_and_precision(cfg.max_vram_gb)
    if cfg.require_bf16 and not use_bf16:
        raise RuntimeError(f"Profil {cfg.profile} memerlukan GPU BF16")

    model, tokenizer = load_model_and_tokenizer(cfg, use_bf16, adapter_path=args.adapter)

    prepared = Path(args.prepared_dir).expanduser().resolve()
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    test_filename = manifest.get("split_files", {}).get("test", "test_conversations.jsonl.gz")
    test_path = prepared / test_filename

    if sha256_file(test_path) != manifest.get("split_sha256", {}).get("test"):
        raise ValueError("Checksum test berbeda dari manifest")

    rows = select_test_rows(read_jsonl(test_path), args.max_test_rows)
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
    generation = evaluate_generation(
        model, tokenizer, rows, cfg.max_seq_length,
        limit=args.generation_samples,
        max_new_tokens=args.max_new_tokens,
        predictions_path=output / "held_out_test_predictions.jsonl",
    )
    if not args.skip_bertscore:
        load_groups = load_prediction_groups(output / "held_out_test_predictions.jsonl")
        scores = bertscore_by_group(*load_groups)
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
        "eval_loss": loss,
        **generation,
        "test_records": len(rows),
        "test_targets": len(dataset),
        **({"max_test_rows": args.max_test_rows} if args.max_test_rows is not None else {}),
        "test_split_sha256": manifest["split_sha256"]["test"],
        "input_sha256": manifest.get("input_sha256", {}),
        "predictions_file": "held_out_test_predictions.jsonl",
    }

    result_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf8")

    run = wandb.init(
        entity=cfg.wandb_entity,
        project=cfg.wandb_project,
        name=args.run_name,
        job_type="heldout-test",
        dir=str(output),
    )
    log_wandb_test_results(run, metrics, output / "held_out_test_predictions.jsonl", wandb)
    run.finish()

    print("Held-out test:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
