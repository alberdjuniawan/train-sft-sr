"""Bandingkan hasil evaluasi Before vs After SFT dan kirim ke W&B tanpa hardcode ID/project."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

try:
    from .config import ContentExpertConfig, HARDWARE_PROFILES, configure_wandb_env
    from .evaluate import build_source_task_wandb_table, flatten_metrics
    from .train import load_dotenv_if_present
except ImportError:
    from config import ContentExpertConfig, HARDWARE_PROFILES, configure_wandb_env
    from evaluate import build_source_task_wandb_table, flatten_metrics
    from train import load_dotenv_if_present


# Urutan & arah metrik utama (label, path tuple atau kunci di extract_headline_metrics, direction)
HEADLINE_SPECS: tuple[tuple[str, str], ...] = (
    ("eval_loss", "lower"),
    ("json_valid_rate", "higher"),
    ("schema_shape_match_rate", "higher"),
    ("judging_within_1_rate", "higher"),
    ("judging_exact_rate", "higher"),
    ("judging_mae", "lower"),
    ("bertscore_f1", "higher"),
    ("rouge1", "higher"),
    ("rouge2", "higher"),
    ("rougeL", "higher"),
    ("bleu", "higher"),
    ("tim2_rouge1", "higher"),
    ("tim2_rougeL", "higher"),
    ("tim2_bleu", "higher"),
    ("tim2_bertscore_f1", "higher"),
    ("tim5_rouge1", "higher"),
    ("tim5_rougeL", "higher"),
    ("tim5_bleu", "higher"),
    ("tim5_bertscore_f1", "higher"),
    ("output_tokens_per_second", "higher"),
)

TASK_METRIC_KEYS: tuple[str, ...] = (
    "rouge1",
    "rouge2",
    "rougeL",
    "bleu",
    "bertscore_f1",
    "json_valid_rate",
    "prompt_schema_shape_match_rate",
    "judge_score_mae",
    "judge_score_within_1_rate",
    "judge_score_exact_rate",
)


def resolve_wandb_run_id(explicit_id: str | None, run_dir: Path | None) -> str | None:
    """Resolve W&B run id from explicit CLI flag or `<run_dir>/wandb_run_id.txt`."""
    if explicit_id and explicit_id.strip():
        return explicit_id.strip()
    if run_dir is not None:
        id_file = run_dir.expanduser().resolve() / "wandb_run_id.txt"
        if id_file.is_file():
            saved = id_file.read_text(encoding="utf-8").strip()
            if saved:
                return saved
    return None


def extract_headline_metrics(metrics: dict) -> dict[str, float]:
    """Extract standardized scalar metrics from a held_out_test_metrics.json payload."""
    macro = metrics.get("macro_source_task") or {}
    by_source = metrics.get("by_source") or {}
    by_task = metrics.get("by_source_task") or {}
    judging = by_task.get("tim2/judging") or {}
    overall_inf = (metrics.get("inference") or {}).get("overall") or {}

    raw = {
        "eval_loss": metrics.get("eval_loss"),
        "json_valid_rate": macro.get("json_valid_rate"),
        "schema_shape_match_rate": macro.get("prompt_schema_shape_match_rate"),
        "judging_within_1_rate": judging.get("judge_score_within_1_rate"),
        "judging_exact_rate": judging.get("judge_score_exact_rate"),
        "judging_mae": judging.get("judge_score_mae"),
        "bertscore_f1": metrics.get("bertscore_f1"),
        "rouge1": metrics.get("rouge1"),
        "rouge2": metrics.get("rouge2"),
        "rougeL": metrics.get("rougeL"),
        "bleu": metrics.get("bleu"),
        "tim2_rouge1": (by_source.get("tim2") or {}).get("rouge1"),
        "tim2_rougeL": (by_source.get("tim2") or {}).get("rougeL"),
        "tim2_bleu": (by_source.get("tim2") or {}).get("bleu"),
        "tim2_bertscore_f1": (by_source.get("tim2") or {}).get("bertscore_f1"),
        "tim5_rouge1": (by_source.get("tim5") or {}).get("rouge1"),
        "tim5_rougeL": (by_source.get("tim5") or {}).get("rougeL"),
        "tim5_bleu": (by_source.get("tim5") or {}).get("bleu"),
        "tim5_bertscore_f1": (by_source.get("tim5") or {}).get("bertscore_f1"),
        "output_tokens_per_second": overall_inf.get("output_tokens_per_second"),
    }
    return {
        key: float(val)
        for key, val in raw.items()
        if isinstance(val, (int, float)) and not isinstance(val, bool)
    }


def build_comparison_report(
    before_metrics: dict,
    after_metrics: dict,
    before_label: str = "Before SFT",
    after_label: str = "After SFT",
) -> dict:
    """Compute Before, After, and Delta metrics across headline metrics and per-source/task strata."""
    before_flat = extract_headline_metrics(before_metrics)
    after_flat = extract_headline_metrics(after_metrics)

    headline = []
    delta_flat: dict[str, float] = {}
    for metric_name, direction in HEADLINE_SPECS:
        b_val = before_flat.get(metric_name)
        a_val = after_flat.get(metric_name)
        if b_val is None and a_val is None:
            continue
        delta = (a_val - b_val) if (b_val is not None and a_val is not None) else None
        if delta is not None:
            delta_flat[metric_name] = delta
        improved = None
        if delta is not None:
            improved = (delta <= 0.0) if direction == "lower" else (delta >= 0.0)
        headline.append({
            "metric": metric_name,
            "direction": direction,
            "before": b_val,
            "after": a_val,
            "delta": delta,
            "improved": improved,
        })

    before_tasks = before_metrics.get("by_source_task") or {}
    after_tasks = after_metrics.get("by_source_task") or {}
    all_task_keys = sorted(set(before_tasks) | set(after_tasks))
    by_source_task: dict[str, dict] = {}

    for key in all_task_keys:
        b_entry = before_tasks.get(key) or {}
        a_entry = after_tasks.get(key) or {}
        task_report = {
            "count_before": b_entry.get("count"),
            "count_after": a_entry.get("count"),
            "before": {},
            "after": {},
            "delta": {},
        }
        for mkey in TASK_METRIC_KEYS:
            bv = b_entry.get(mkey)
            av = a_entry.get(mkey)
            if isinstance(bv, (int, float)) and not isinstance(bv, bool):
                task_report["before"][mkey] = float(bv)
            if isinstance(av, (int, float)) and not isinstance(av, bool):
                task_report["after"][mkey] = float(av)
            if mkey in task_report["before"] and mkey in task_report["after"]:
                task_report["delta"][mkey] = task_report["after"][mkey] - task_report["before"][mkey]
        by_source_task[key] = task_report

    return {
        "labels": {"before": before_label, "after": after_label},
        "targets": {
            "before": before_metrics.get("evaluation_target"),
            "after": after_metrics.get("evaluation_target"),
        },
        "counts": {
            "before_generated": before_metrics.get("count"),
            "after_generated": after_metrics.get("count"),
            "before_test_records": before_metrics.get("test_records"),
            "after_test_records": after_metrics.get("test_records"),
        },
        "headline": headline,
        "before": before_flat,
        "after": after_flat,
        "delta": delta_flat,
        "by_source_task": by_source_task,
    }


def _load_jsonl_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def pair_prediction_records(
    before_path: Path,
    after_path: Path,
    limit: int = 60,
    max_chars: int = 1200,
) -> list[dict]:
    """Match Before and After JSONL predictions by eval_index (or fallback key) balanced by task."""
    before_rows = _load_jsonl_records(before_path)
    after_rows = _load_jsonl_records(after_path)
    if not before_rows or not after_rows:
        return []

    before_by_idx = {
        r["eval_index"]: r
        for r in before_rows
        if isinstance(r.get("eval_index"), int) and r.get("status") == "generated"
    }
    before_buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in before_rows:
        if r.get("status") == "generated":
            before_buckets[(r.get("source"), r.get("task"), r.get("sample_id"))].append(r)

    paired: list[dict] = []
    for a_rec in sorted(after_rows, key=lambda item: item.get("eval_index", 0)):
        if a_rec.get("status") != "generated":
            continue
        idx = a_rec.get("eval_index")
        b_rec = before_by_idx.get(idx) if isinstance(idx, int) else None
        if b_rec is None:
            bucket = before_buckets.get((a_rec.get("source"), a_rec.get("task"), a_rec.get("sample_id")))
            b_rec = bucket.pop(0) if bucket else None
        if b_rec is None:
            continue
        paired.append({
            "eval_index": idx,
            "sample_id": a_rec.get("sample_id"),
            "source": a_rec.get("source"),
            "task": a_rec.get("task"),
            "reference": str(a_rec.get("reference", ""))[:max_chars],
            "pred_before": str(b_rec.get("prediction", ""))[:max_chars],
            "pred_after": str(a_rec.get("prediction", ""))[:max_chars],
            "json_valid_before": b_rec.get("json_valid"),
            "json_valid_after": a_rec.get("json_valid"),
            "schema_match_before": b_rec.get("prompt_schema_shape_match"),
            "schema_match_after": a_rec.get("prompt_schema_shape_match"),
            "judge_err_before": b_rec.get("judging_absolute_error"),
            "judge_err_after": a_rec.get("judging_absolute_error"),
        })

    if limit <= 0 or limit >= len(paired):
        return paired

    groups: dict[tuple, list[dict]] = {}
    for item in paired:
        groups.setdefault((item["source"], item["task"]), []).append(item)

    selected = []
    while len(selected) < limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop(0))
    return selected


def _annotate_bar(ax, bar, value: float, delta: float | None = None, fmt: str = "{:.2f}") -> None:
    text = fmt.format(value) if delta is None else f"{fmt.format(value)}\n({delta:+.2f})"
    ax.annotate(
        text,
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8,
    )


def render_comparison_charts(
    report: dict,
    output_dir: Path,
    run_dir: Path | None = None,
    before_label: str = "Before SFT",
    after_label: str = "After SFT",
) -> dict[str, Path]:
    """Render slide-ready Before vs After comparison and optional loss curve PNG charts."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(
            f"[COMPARE_WARN] matplotlib tidak tersedia ({exc}); lewati pembuatan PNG chart.",
            flush=True,
        )
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Path] = {}
    before = report["before"]
    after = report["after"]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Panel 1: Format, Schema & AI Judge (+ right axis for error/loss metrics)
    rate_keys = [
        k for k in ("json_valid_rate", "schema_shape_match_rate", "judging_within_1_rate", "judging_exact_rate")
        if k in before and k in after
    ]
    err_keys = [k for k in ("judging_mae", "eval_loss") if k in before and k in after]
    p1_keys = rate_keys + err_keys
    if p1_keys:
        width = 0.36
        xs = list(range(len(p1_keys)))
        ax1_err = ax1.twinx() if err_keys else None
        for idx, key in enumerate(rate_keys):
            bv, av = before[key], after[key]
            b1 = ax1.bar(idx - width / 2, bv, width, color="#1f77b4", label=before_label if idx == 0 else None)
            b2 = ax1.bar(idx + width / 2, av, width, color="#ff7f0e", label=after_label if idx == 0 else None)
            _annotate_bar(ax1, b1[0], bv)
            _annotate_bar(ax1, b2[0], av, delta=av - bv)
        if rate_keys and err_keys:
            ax1.axvline(len(rate_keys) - 0.5, color="#888888", linestyle="--", linewidth=1)
        if ax1_err is not None:
            max_err = max([before[k] for k in err_keys] + [after[k] for k in err_keys] + [1.0])
            for offset, key in enumerate(err_keys):
                idx = len(rate_keys) + offset
                bv, av = before[key], after[key]
                b1 = ax1_err.bar(idx - width / 2, bv, width, color="#1f77b4", alpha=0.85, label=before_label if not rate_keys and offset == 0 else None)
                b2 = ax1_err.bar(idx + width / 2, av, width, color="#ff7f0e", alpha=0.85, label=after_label if not rate_keys and offset == 0 else None)
                _annotate_bar(ax1_err, b1[0], bv)
                _annotate_bar(ax1_err, b2[0], av, delta=av - bv)
            ax1_err.set_ylim(0, max_err * 1.32)
            ax1_err.set_ylabel("Loss / MAE (↓)")
        ax1.set_ylim(0, 1.25)
        ax1.set_ylabel("Score (0-1 ↑)")
        ax1.set_xticks(xs)
        ax1.set_xticklabels([f"{k} (↓)" if k in err_keys else k for k in p1_keys], rotation=18, ha="right", fontsize=8.5)
        ax1.set_title("Format, Schema & AI Judge (Before vs After)")
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(loc="upper center", ncol=2, fontsize=8.5)

    # Panel 2: Text & Semantic Quality (normalize BLEU 0-100 -> /100 for shared 0-1 scale)
    text_keys = [k for k in ("bertscore_f1", "rouge1", "rouge2", "rougeL", "bleu") if k in before and k in after]
    if text_keys:
        width = 0.36
        xs = list(range(len(text_keys)))
        labels2 = []
        for idx, key in enumerate(text_keys):
            scale = 100.0 if key == "bleu" else 1.0
            bv, av = before[key] / scale, after[key] / scale
            b1 = ax2.bar(idx - width / 2, bv, width, color="#1f77b4", label=before_label if idx == 0 else None)
            b2 = ax2.bar(idx + width / 2, av, width, color="#ff7f0e", label=after_label if idx == 0 else None)
            _annotate_bar(ax2, b1[0], bv)
            _annotate_bar(ax2, b2[0], av, delta=av - bv)
            labels2.append("bleu (/100)" if key == "bleu" else key)
        ax2.set_ylim(0, 1.22)
        ax2.set_ylabel("Score (0-1 ↑)")
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels2, rotation=18, ha="right", fontsize=8.5)
        ax2.set_title("Text & Semantic Quality (Before vs After)")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Per-task comparison across all Tim 2 & Tim 5 strata (BERTScore or ROUGE-L)
    by_task = report.get("by_source_task") or {}
    task_metric = "bertscore_f1"
    if not any(task_metric in entry["before"] and task_metric in entry["after"] for entry in by_task.values()):
        task_metric = "rougeL"
    task_keys = [k for k in sorted(by_task) if task_metric in by_task[k]["before"] and task_metric in by_task[k]["after"]]
    if task_keys:
        width = 0.38
        xs = list(range(len(task_keys)))
        for idx, tkey in enumerate(task_keys):
            bv = by_task[tkey]["before"][task_metric]
            av = by_task[tkey]["after"][task_metric]
            b1 = ax3.bar(idx - width / 2, bv, width, color="#1f77b4", label=before_label if idx == 0 else None)
            b2 = ax3.bar(idx + width / 2, av, width, color="#ff7f0e", label=after_label if idx == 0 else None)
            _annotate_bar(ax3, b1[0], bv)
            _annotate_bar(ax3, b2[0], av, delta=av - bv)
        ax3.set_ylim(0, 1.22)
        ax3.set_ylabel(f"{task_metric} (↑)")
        ax3.set_xticks(xs)
        ax3.set_xticklabels(task_keys, rotation=28, ha="right", fontsize=8.5)
        ax3.set_title(f"Per-Task Held-Out Quality Across Tim 2 & Tim 5 ({task_metric})")
        ax3.grid(axis="y", alpha=0.25)
        ax3.legend(loc="upper right", fontsize=8.5)

    comp_path = output_dir / "eval_comparison_chart.png"
    fig.savefig(comp_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    charts["comparison_chart"] = comp_path

    if run_dir is not None:
        hist_path = run_dir.expanduser().resolve() / "trainer_log_history.json"
        if hist_path.is_file():
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            tr_pts = [(h["step"], h["loss"]) for h in hist if "loss" in h and "step" in h]
            ev_pts = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h and "step" in h]
            if tr_pts or ev_pts:
                fig_loss = plt.figure(figsize=(9, 4))
                if tr_pts:
                    plt.plot([x[0] for x in tr_pts], [x[1] for x in tr_pts], alpha=0.7, label="train/loss")
                if ev_pts:
                    plt.plot([x[0] for x in ev_pts], [x[1] for x in ev_pts], marker="o", linewidth=2, label="eval/loss")
                plt.xlabel("Step")
                plt.ylabel("Loss")
                plt.title(f"Training & Validation Loss ({run_dir.name})")
                plt.legend()
                plt.grid(True, alpha=0.3)
                loss_path = output_dir / "loss_curve.png"
                fig_loss.savefig(loss_path, dpi=150, bbox_inches="tight")
                plt.close(fig_loss)
                charts["loss_curve"] = loss_path

    return charts


def build_comparison_tables(report: dict, paired_samples: list[dict], wandb_mod: object) -> dict[str, object]:
    """Construct interactive W&B Tables for headline comparison, per-task delta, and samples."""
    if not hasattr(wandb_mod, "Table"):
        return {}

    tables: dict[str, object] = {}
    headline_rows = [
        [item["metric"], item["direction"], item["before"], item["after"], item["delta"], item["improved"]]
        for item in report.get("headline", [])
    ]
    if headline_rows:
        tables["eval_comparison/metrics"] = wandb_mod.Table(
            columns=["metric", "direction", "before", "after", "delta", "improved"],
            data=headline_rows,
        )

    task_rows = []
    for key, entry in sorted((report.get("by_source_task") or {}).items()):
        source, _, task = key.partition("/")
        b, a, d = entry["before"], entry["after"], entry["delta"]
        task_rows.append([
            key,
            source,
            task or key,
            entry.get("count_after") or entry.get("count_before"),
            b.get("rouge1"), a.get("rouge1"), d.get("rouge1"),
            b.get("rougeL"), a.get("rougeL"), d.get("rougeL"),
            b.get("bleu"), a.get("bleu"), d.get("bleu"),
            b.get("bertscore_f1"), a.get("bertscore_f1"), d.get("bertscore_f1"),
            b.get("json_valid_rate"), a.get("json_valid_rate"), d.get("json_valid_rate"),
            b.get("prompt_schema_shape_match_rate"), a.get("prompt_schema_shape_match_rate"), d.get("prompt_schema_shape_match_rate"),
            b.get("judge_score_mae"), a.get("judge_score_mae"), d.get("judge_score_mae"),
        ])
    if task_rows:
        tables["eval_comparison/by_source_task"] = wandb_mod.Table(
            columns=[
                "source_task", "source", "task", "count",
                "rouge1_before", "rouge1_after", "rouge1_delta",
                "rougeL_before", "rougeL_after", "rougeL_delta",
                "bleu_before", "bleu_after", "bleu_delta",
                "bertscore_before", "bertscore_after", "bertscore_delta",
                "json_valid_before", "json_valid_after", "json_valid_delta",
                "schema_match_before", "schema_match_after", "schema_match_delta",
                "judge_mae_before", "judge_mae_after", "judge_mae_delta",
            ],
            data=task_rows,
        )

    if paired_samples:
        tables["eval_comparison/samples"] = wandb_mod.Table(
            columns=[
                "eval_index", "sample_id", "source", "task",
                "pred_before", "pred_after", "reference",
                "json_valid_before", "json_valid_after",
                "schema_match_before", "schema_match_after",
                "judge_err_before", "judge_err_after",
            ],
            data=[
                [
                    s.get("eval_index"), s.get("sample_id"), s.get("source"), s.get("task"),
                    s.get("pred_before"), s.get("pred_after"), s.get("reference"),
                    s.get("json_valid_before"), s.get("json_valid_after"),
                    s.get("schema_match_before"), s.get("schema_match_after"),
                    s.get("judge_err_before"), s.get("judge_err_after"),
                ]
                for s in paired_samples
            ],
        )
    return tables


def log_comparison_to_wandb(
    run: object,
    report: dict,
    after_metrics: dict,
    paired_samples: list[dict],
    chart_paths: dict[str, Path],
    wandb_mod: object,
    include_after_test_metrics: bool = True,
) -> None:
    """Log progression points, delta scalars, tables, and charts to a W&B run."""
    if hasattr(run, "define_metric"):
        run.define_metric("compare/*", step_metric="compare/stage")
        run.define_metric("compare_task/*", step_metric="compare/stage")

    # 2 titik bertahap pada key compare/* agar W&B memplot Before (0) -> After (1)
    for stage_idx, side in ((0, "before"), (1, "after")):
        stage_payload: dict[str, float | int] = {"compare/stage": stage_idx}
        for key, val in report[side].items():
            stage_payload[f"compare/{key}"] = val
        for tkey, entry in report["by_source_task"].items():
            for mkey, val in entry[side].items():
                stage_payload[f"compare_task/{tkey}/{mkey}"] = val
        run.log(stage_payload)

    summary_payload: dict[str, object] = {}
    for prefix, data in (
        ("eval_comparison/before", report["before"]),
        ("eval_comparison/after", report["after"]),
        ("eval_comparison/delta", report["delta"]),
    ):
        for key, val in data.items():
            summary_payload[f"{prefix}/{key}"] = val

    if include_after_test_metrics:
        for key, val in flatten_metrics(after_metrics).items():
            summary_payload[f"test/{key}"] = val
        after_task_table = build_source_task_wandb_table(after_metrics, wandb_mod)
        if after_task_table is not None:
            summary_payload["test/summary_by_task"] = after_task_table

    summary_payload.update(build_comparison_tables(report, paired_samples, wandb_mod))

    if hasattr(wandb_mod, "Image"):
        if "comparison_chart" in chart_paths and chart_paths["comparison_chart"].is_file():
            summary_payload["eval_comparison/chart"] = wandb_mod.Image(str(chart_paths["comparison_chart"]))
        if "loss_curve" in chart_paths and chart_paths["loss_curve"].is_file():
            summary_payload["eval_comparison/loss_curve"] = wandb_mod.Image(str(chart_paths["loss_curve"]))

    if summary_payload:
        run.log(summary_payload)


def main() -> None:
    load_dotenv_if_present(Path(__file__).resolve().parents[1])

    parser = argparse.ArgumentParser(description="Bandingkan evaluasi Before vs After SFT dan kirim ke W&B")
    parser.add_argument("--before-dir", type=Path, required=True)
    parser.add_argument("--after-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="Folder run training untuk auto-baca wandb_run_id.txt & trainer_log_history.json")
    parser.add_argument("--wandb-run-id", default=None, help="Opsional: override W&B run id target (jika kosong, baca dari --run-dir/wandb_run_id.txt)")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    parser.add_argument("--before-label", default="Before SFT")
    parser.add_argument("--after-label", default="After SFT")
    parser.add_argument("--sample-limit", type=int, default=60)
    parser.add_argument("--skip-charts", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-after-test-scalars", action="store_true")
    args = parser.parse_args()

    before_dir = args.before_dir.expanduser().resolve()
    after_dir = args.after_dir.expanduser().resolve()
    out_dir = (args.output_dir or after_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir.expanduser().resolve() if args.run_dir else None

    before_metrics_path = before_dir / "held_out_test_metrics.json"
    after_metrics_path = after_dir / "held_out_test_metrics.json"
    if not before_metrics_path.is_file():
        raise FileNotFoundError(f"Metrik baseline tidak ditemukan: {before_metrics_path}")
    if not after_metrics_path.is_file():
        raise FileNotFoundError(f"Metrik SFT tidak ditemukan: {after_metrics_path}")

    before_metrics = json.loads(before_metrics_path.read_text(encoding="utf-8"))
    after_metrics = json.loads(after_metrics_path.read_text(encoding="utf-8"))

    report = build_comparison_report(
        before_metrics,
        after_metrics,
        before_label=args.before_label,
        after_label=args.after_label,
    )
    paired_samples = pair_prediction_records(
        before_dir / before_metrics.get("predictions_file", "held_out_test_predictions.jsonl"),
        after_dir / after_metrics.get("predictions_file", "held_out_test_predictions.jsonl"),
        limit=args.sample_limit,
    )

    chart_paths = {}
    if not args.skip_charts:
        chart_paths = render_comparison_charts(
            report,
            out_dir,
            run_dir=run_dir,
            before_label=args.before_label,
            after_label=args.after_label,
        )

    comparison_json = out_dir / "eval_comparison.json"
    comparison_json.write_text(
        json.dumps(
            {
                **report,
                "paired_sample_count": len(paired_samples),
                "charts": {k: str(v) for k, v in chart_paths.items()},
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Saved comparison -> {comparison_json}", flush=True)

    if not args.no_wandb:
        cfg = ContentExpertConfig(profile=args.profile)
        configure_wandb_env(cfg, cli_project=args.wandb_project, cli_entity=args.wandb_entity)
        target_run_id = resolve_wandb_run_id(args.wandb_run_id, run_dir)

        import wandb

        init_kwargs = {
            "entity": cfg.wandb_entity,
            "project": cfg.wandb_project,
            "dir": str(out_dir),
            "resume": "allow",
        }
        if target_run_id:
            init_kwargs["id"] = target_run_id
        else:
            init_kwargs["job_type"] = "comparison"
        if args.run_name and not target_run_id:
            init_kwargs["name"] = args.run_name

        run = wandb.init(**init_kwargs)
        log_comparison_to_wandb(
            run,
            report,
            after_metrics,
            paired_samples,
            chart_paths,
            wandb,
            include_after_test_metrics=not args.no_after_test_scalars,
        )
        run.finish()
        print(f"Synced comparison -> W&B project={cfg.wandb_project} id={target_run_id or 'new'}", flush=True)


if __name__ == "__main__":
    main()
