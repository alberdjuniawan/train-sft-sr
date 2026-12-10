"""Unified CLI runner untuk prepare, audit token, pretokenize, smoke test, ablasi, train, evaluasi, dan merge."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    from .config import HARDWARE_PROFILES
except ImportError:
    from config import HARDWARE_PROFILES

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent


def run(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def alpha_for_rank(rank: int) -> int:
    """Jaga skala RsLoRA alpha/sqrt(r) dekat baseline r=16, alpha=32."""
    return {8: 23, 16: 32, 32: 45}[rank]


def call_train(
    prepared_dir: Path,
    output_dir: Path,
    *,
    profile: str,
    model: str | None = None,
    run_name: str | None = None,
    rank: int | None = None,
    alpha: int | None = None,
    learning_rate: float | None = None,
    seed: int = 42,
    max_steps: int | None = None,
    eval_steps: int | None = None,
    micro_bs: int | None = None,
    grad_acc: int | None = None,
    eval_bs: int | None = None,
    max_train_records: int | None = None,
    max_validation_records: int | None = None,
    max_length: int | None = None,
    smoke_test: bool = False,
    pretokenize_only: bool = False,
    final_weights: bool = False,
    resume: bool = False,
    smoke_filter_overlong: bool = False,
    allow_torch_attention: bool = False,
    no_gradient_checkpointing: bool = False,
    dataset_num_proc: int | None = None,
    rclone_dest: str | None = None,
    rclone_bwlimit: str | None = None,
    hf_mirror_repos: list[str] | None = None,
    log_file: Path | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
) -> None:
    command = [
        sys.executable,
        "-u",
        str(SRC_DIR / "train.py"),
        "--prepared-dir", str(prepared_dir),
        "--output-dir", str(output_dir),
        "--profile", profile,
        "--seed", str(seed),
    ]
    optional = {
        "--model": model,
        "--run-name": run_name,
        "--lora-r": rank,
        "--lora-alpha": alpha if alpha is not None else (alpha_for_rank(rank) if rank in {8, 16, 32} else None),
        "--learning-rate": learning_rate,
        "--max-steps": max_steps,
        "--eval-steps": eval_steps,
        "--micro-bs": micro_bs,
        "--grad-acc": grad_acc,
        "--eval-bs": eval_bs,
        "--max-train-records": max_train_records,
        "--max-validation-records": max_validation_records,
        "--max-length": max_length,
        "--dataset-num-proc": dataset_num_proc,
        "--rclone-dest": rclone_dest,
        "--rclone-bwlimit": rclone_bwlimit,
        "--log-file": log_file,
        "--wandb-project": wandb_project,
        "--wandb-entity": wandb_entity,
    }
    for flag, value in optional.items():
        if value is not None:
            command.extend((flag, str(value)))
    if hf_mirror_repos:
        command.append("--hf-mirror-repos")
        command.extend(hf_mirror_repos)
    if smoke_test:
        command.append("--smoke-test")
    else:
        command.append("--skip-generation-eval")
    if pretokenize_only:
        command.append("--pretokenize-only")
    if final_weights:
        command.append("--final-weights")
    if resume:
        command.append("--resume")
    if smoke_filter_overlong:
        command.append("--smoke-filter-overlong")
    if allow_torch_attention:
        command.append("--allow-torch-attention")
    if no_gradient_checkpointing:
        command.append("--no-gradient-checkpointing")
    run(command)


def cmd_prepare(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(SRC_DIR / "data_pipeline.py"),
        "--synthetic", str(args.synthetic.expanduser().resolve()),
        "--output", str(args.output.expanduser().resolve()),
        "--seed", str(args.seed),
        "--repo", args.tim2_repo,
        "--revision", args.tim2_revision,
    ]
    if args.source:
        command.extend(("--source", str(args.source.expanduser().resolve())))
    if args.overwrite:
        command.append("--overwrite")
    run(command)


def cmd_count_tokens(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        str(SRC_DIR / "count_tokens.py"),
        "--inputs", *[str(p.expanduser().resolve()) for p in args.inputs],
        "--model", args.model,
    ]
    if args.local_only:
        command.append("--local-only")
    if args.dedup:
        command.append("--dedup")
    if args.output:
        command.extend(("--output", str(args.output.expanduser().resolve())))
    run(command)


def cmd_pretokenize(args: argparse.Namespace) -> None:
    call_train(
        args.prepared_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        profile=args.profile,
        model=args.model,
        max_length=args.max_length,
        dataset_num_proc=args.dataset_num_proc,
        pretokenize_only=True,
        resume=args.resume,
    )


def cmd_smoke(args: argparse.Namespace) -> None:
    call_train(
        args.prepared_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        profile=args.profile,
        model=args.model,
        run_name=args.run_name,
        max_length=args.max_length,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        seed=args.seed,
        smoke_test=True,
        smoke_filter_overlong=args.filter_overlong,
        allow_torch_attention=args.allow_torch_attention,
        rclone_dest=args.rclone_dest,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )


def is_valid_screening_trial(item: dict, steps: int) -> bool:
    train_losses = item.get("train_loss_history")
    eval_loss = item.get("eval_loss")
    return (
        item.get("status") == "ok"
        and item.get("evaluation_weights") == "final"
        and item.get("global_step") == steps
        and item.get("finite_train_losses") is True
        and bool(train_losses)
        and isinstance(eval_loss, (int, float))
        and math.isfinite(eval_loss)
    )


def cmd_ablate(args: argparse.Namespace) -> None:
    if any(rate <= 0 or rate >= 5e-5 for rate in args.learning_rates):
        raise ValueError("Semua learning rate ablasi harus > 0 dan < 5e-5")
    if not set(args.ranks).issubset({8, 16, 32}) or 16 not in args.ranks:
        raise ValueError("Rank yang didukung: 8, 16, 32; rank 16 wajib sebagai baseline")
    if args.steps <= 0 or args.train_records <= 0 or args.validation_records <= 0:
        raise ValueError("Steps dan jumlah record train/validation harus positif")

    prepared_dir = args.prepared_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    results: list[dict] = []

    def trial(rank: int, rate: float, label: str) -> dict:
        run_name = f"{tag}-{label}-r{rank}-lr{rate:.0e}"
        record = {
            "run_name": run_name,
            "lora_r": rank,
            "lora_alpha": alpha_for_rank(rank),
            "learning_rate": rate,
        }
        try:
            call_train(
                prepared_dir,
                output_dir,
                profile=args.profile,
                model=args.model,
                run_name=run_name,
                rank=rank,
                learning_rate=rate,
                seed=args.seed,
                max_steps=args.steps,
                eval_steps=args.eval_steps,
                grad_acc=args.grad_acc,
                max_train_records=args.train_records,
                max_validation_records=args.validation_records,
                max_length=args.max_length,
                final_weights=True,
                wandb_project=args.wandb_project,
                wandb_entity=args.wandb_entity,
            )
            run_dir = output_dir / run_name
            metrics = json.loads((run_dir / "validation_metrics.json").read_text())
            history = json.loads((run_dir / "trainer_log_history.json").read_text())
            train_losses = [row["loss"] for row in history if "loss" in row]
            record.update(metrics)
            record["status"] = "ok"
            record["finite_train_losses"] = all(math.isfinite(value) for value in train_losses)
            record["train_loss_history"] = train_losses
            record["eval_loss_history"] = [row["eval_loss"] for row in history if "eval_loss" in row]
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
            record.update(status="failed", error=str(exc))
        return record

    lr_results = [trial(16, rate, "lr") for rate in args.learning_rates]
    viable_lr = [item for item in lr_results if is_valid_screening_trial(item, args.steps)]
    if not viable_lr:
        raise RuntimeError("Tidak ada ablasi LR yang berhasil menghasilkan eval_loss valid")
    selected_lr = min(viable_lr, key=lambda item: item["eval_loss"])["learning_rate"]

    rank_results = [
        trial(rank, selected_lr, "rank")
        for rank in args.ranks
        if rank != 16
    ]
    results.extend(lr_results + rank_results)
    viable = [item for item in results if is_valid_screening_trial(item, args.steps)]
    if not viable:
        raise RuntimeError("Tidak ada konfigurasi ablasi valid")

    best = min(viable, key=lambda item: item["eval_loss"])
    candidate = {
        "profile": args.profile,
        "model_id": args.model,
        "lora_r": best["lora_r"],
        "lora_alpha": best["lora_alpha"],
        "learning_rate": best["learning_rate"],
        "grad_acc": args.grad_acc,
        "max_seq_length": args.max_length,
        "seed": args.seed,
        "validation_seed": 43,
        "assistant_only_loss": True,
        "training_data_shuffled": True,
        "selection_metric": f"eval_loss pada bobot langkah akhir ({args.steps} langkah)",
        "screening_candidate_run": best["run_name"],
    }
    (output_dir / "sft_ablation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "sft_screening_candidate_config.json").write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\nKandidat screening:\n", json.dumps(candidate, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    kwargs: dict = {
        "profile": args.profile,
        "run_name": args.run_name,
        "resume": args.resume,
        "rclone_dest": args.rclone_dest,
        "rclone_bwlimit": args.rclone_bwlimit,
        "hf_mirror_repos": args.hf_mirror_repos,
        "log_file": args.log_file,
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "no_gradient_checkpointing": args.no_gradient_checkpointing,
        "micro_bs": args.micro_bs,
        "grad_acc": args.grad_acc,
        "eval_bs": args.eval_bs,
        "max_length": args.max_length,
        "dataset_num_proc": args.dataset_num_proc,
    }
    if args.selected_config:
        selected = json.loads(args.selected_config.expanduser().read_text(encoding="utf-8"))
        kwargs.update({
            "model": selected.get("model_id"),
            "rank": int(selected["lora_r"]),
            "alpha": int(selected["lora_alpha"]),
            "learning_rate": float(selected["learning_rate"]),
            "seed": int(selected.get("seed", 42)),
        })
    call_train(
        args.prepared_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        **kwargs,
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    if not args.adapter and not args.model and not (args.vllm_url and args.skip_loss):
        raise ValueError("Berikan --adapter atau --model (atau gunakan --vllm-url bersama --skip-loss)")
    command = [
        sys.executable,
        "-u",
        str(SRC_DIR / "evaluate.py"),
        "--prepared-dir", str(args.prepared_dir.expanduser().resolve()),
        "--output-dir", str(args.output_dir.expanduser().resolve()),
        "--profile", args.profile,
    ]
    if args.adapter:
        command.extend(("--adapter", str(args.adapter.expanduser().resolve())))
    if args.model:
        model_arg = Path(args.model).expanduser()
        command.extend(("--model", str(model_arg.resolve()) if model_arg.exists() else args.model))
    if args.skip_bertscore:
        command.append("--skip-bertscore")
    if args.bertscore_device != "auto":
        command.extend(("--bertscore-device", args.bertscore_device))
    if args.skip_loss:
        command.append("--skip-loss")
    if args.resume:
        command.append("--resume")
    if args.max_length is not None:
        command.extend(("--max-length", str(args.max_length)))
    if args.max_new_tokens is not None:
        command.extend(("--max-new-tokens", str(args.max_new_tokens)))
    if args.generation_samples:
        command.extend(("--generation-samples", str(args.generation_samples)))
    if args.generation_batch_size != 1:
        command.extend(("--generation-batch-size", str(args.generation_batch_size)))
    if args.vllm_url:
        command.extend(("--vllm-url", args.vllm_url))
    if args.vllm_model:
        command.extend(("--vllm-model", args.vllm_model))
    if args.vllm_concurrency != 16:
        command.extend(("--vllm-concurrency", str(args.vllm_concurrency)))
    if args.max_test_rows is not None:
        command.extend(("--max-test-rows", str(args.max_test_rows)))
    if args.filter_overlong:
        command.append("--filter-overlong")
    if args.run_name:
        command.extend(("--run-name", args.run_name))
    if args.wandb_project:
        command.extend(("--wandb-project", args.wandb_project))
    if args.wandb_entity:
        command.extend(("--wandb-entity", args.wandb_entity))
    run(command)


def cmd_merge(args: argparse.Namespace) -> None:
    if not args.upload_only and not args.adapter:
        raise ValueError("--adapter wajib diisi kecuali memakai --upload-only")
    command = [
        sys.executable,
        "-u",
        str(SRC_DIR / "merge_and_push.py"),
        "--output-dir", str(args.output_dir.expanduser().resolve()),
        "--profile", args.profile,
        "--run-name", args.run_name,
    ]
    if args.adapter:
        command.extend(("--adapter", str(args.adapter.expanduser().resolve())))
    if args.public:
        command.append("--public")
    if args.upload_only:
        command.append("--upload-only")
    if args.push_repo:
        command.extend(("--push-repo", args.push_repo))
    if args.rclone_dest:
        command.extend(("--rclone-dest", args.rclone_dest))
    run(command)


def cmd_compare(args: argparse.Namespace) -> None:
    command = [
        sys.executable,
        "-u",
        str(SRC_DIR / "compare_eval.py"),
        "--before-dir", str(args.before_dir.expanduser().resolve()),
        "--after-dir", str(args.after_dir.expanduser().resolve()),
        "--profile", args.profile,
        "--before-label", args.before_label,
        "--after-label", args.after_label,
        "--sample-limit", str(args.sample_limit),
    ]
    if args.output_dir:
        command.extend(("--output-dir", str(args.output_dir.expanduser().resolve())))
    if args.run_dir:
        command.extend(("--run-dir", str(args.run_dir.expanduser().resolve())))
    if args.wandb_run_id:
        command.extend(("--wandb-run-id", args.wandb_run_id))
    if args.wandb_project:
        command.extend(("--wandb-project", args.wandb_project))
    if args.wandb_entity:
        command.extend(("--wandb-entity", args.wandb_entity))
    if args.run_name:
        command.extend(("--run-name", args.run_name))
    if args.skip_charts:
        command.append("--skip-charts")
    if args.no_wandb:
        command.append("--no-wandb")
    if args.no_after_test_scalars:
        command.append("--no-after-test-scalars")
    run(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Runner terintegrasi SFT B300 & GPU kecil")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare", help="Gabung all.jsonl + Tim 5 & buat split 94/3/3")
    p.add_argument("--synthetic", type=Path, default=REPO_ROOT / "data/raw/sft_final_tim5_emosiConv_clean.jsonl")
    p.add_argument("--source", type=Path, default=REPO_ROOT / "data/raw/all.jsonl")
    p.add_argument("--output", type=Path, default=REPO_ROOT / "data/prepared")
    p.add_argument("--tim2-repo", default="aitf-ub-b2-2026/ub-sr-02-sft")
    p.add_argument("--tim2-revision", default="main")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = commands.add_parser("count-tokens", help="Audit distribusi token Qwen3.5")
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--model", default="aitf-ub-b2-2026/ub-sr-all-cpt")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--dedup", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    p.set_defaults(func=cmd_count_tokens)

    p = commands.add_parser("pretokenize", help="Bangun Arrow tokenized_cache di HPC sebelum training")
    p.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "data/prepared")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/runs")
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    p.add_argument("--model", default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--dataset-num-proc", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_pretokenize)

    p = commands.add_parser("smoke", help="Smoke test model kecil di GPU kecil atau B300")
    p.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "data/prepared")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/smoke")
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="small_gpu")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--run-name", default="smoke-small-gpu")
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--filter-overlong", action="store_true", default=True)
    p.add_argument("--allow-torch-attention", action="store_true", default=True)
    p.add_argument("--rclone-dest", default=None)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.set_defaults(func=cmd_smoke)

    p = commands.add_parser("ablate", help="Ablasi LR < 5e-5 dan rank LoRA")
    p.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "data/prepared")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/ablation")
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    p.add_argument("--model", default="aitf-ub-b2-2026/ub-sr-all-cpt")
    p.add_argument("--learning-rates", type=float, nargs="+", default=[1e-6, 5e-6, 1e-5, 2e-5, 4e-5])
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--eval-steps", type=int, default=25)
    p.add_argument("--train-records", type=int, default=512)
    p.add_argument("--validation-records", type=int, default=128)
    p.add_argument("--grad-acc", type=int, default=1)
    p.add_argument("--max-length", type=int, default=12288)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.set_defaults(func=cmd_ablate)

    p = commands.add_parser("train", help="Full training / auto-resume B300")
    p.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "data/prepared")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/runs")
    p.add_argument("--selected-config", type=Path, default=None)
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    p.add_argument("--run-name", default="sft-mixed-tim2-tim5-b300")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--micro-bs", type=int, default=None)
    p.add_argument("--grad-acc", type=int, default=None)
    p.add_argument("--eval-bs", type=int, default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--dataset-num-proc", type=int, default=None)
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--rclone-dest", default=None)
    p.add_argument("--rclone-bwlimit", default=None)
    p.add_argument("--hf-mirror-repos", nargs="*", default=[])
    p.add_argument("--log-file", type=Path, default=None)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.set_defaults(func=cmd_train)

    p = commands.add_parser("evaluate", help="Evaluasi held-out test split")
    p.add_argument("--prepared-dir", type=Path, default=REPO_ROOT / "data/prepared")
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/eval")
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    p.add_argument("--generation-samples", type=int, default=0)
    p.add_argument("--generation-batch-size", type=int, default=1)
    p.add_argument("--max-test-rows", type=int, default=None)
    p.add_argument("--filter-overlong", action="store_true")
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--skip-bertscore", action="store_true")
    p.add_argument("--bertscore-device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--skip-loss", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--vllm-url", default=None)
    p.add_argument("--vllm-model", default=None)
    p.add_argument("--vllm-concurrency", type=int, default=16)
    p.add_argument("--run-name", default=None)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.set_defaults(func=cmd_evaluate)

    p = commands.add_parser("merge", help="Merge LoRA adapter ke model 16-bit & push opsional")
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/merged_16bit")
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    p.add_argument("--run-name", default="sft-mixed-tim2-tim5-b300")
    p.add_argument("--push-repo", default=None)
    p.add_argument("--public", action="store_true")
    p.add_argument("--upload-only", action="store_true")
    p.add_argument("--rclone-dest", default=None)
    p.set_defaults(func=cmd_merge)

    p = commands.add_parser("compare", help="Bandingkan hasil eval Before vs After SFT dan log ke W&B")
    p.add_argument("--before-dir", type=Path, required=True)
    p.add_argument("--after-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--wandb-run-id", default=None)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--run-name", default=None)
    p.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    p.add_argument("--before-label", default="Before SFT")
    p.add_argument("--after-label", default="After SFT")
    p.add_argument("--sample-limit", type=int, default=60)
    p.add_argument("--skip-charts", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--no-after-test-scalars", action="store_true")
    p.set_defaults(func=cmd_compare)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
