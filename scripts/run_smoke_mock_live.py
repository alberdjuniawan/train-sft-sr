#!/usr/bin/env python3
"""Verbose local mock-GPU smoke test with real tokenizer, real W&B charts/artifacts, HF mirror, and resume."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import data_pipeline
import mock_runtime
import train

PREEMPT_EXIT_CODE = 42


def _default_model_id() -> str:
    hub = Path.home() / ".cache/huggingface/hub"
    for cache_dir, model_id in (
        ("models--aitf-ub-b2-2026--ub-sr-all-cpt", "aitf-ub-b2-2026/ub-sr-all-cpt"),
        ("models--Qwen--Qwen3.5-0.8B", "Qwen/Qwen3.5-0.8B"),
        ("models--Qwen--Qwen3.5-4B", "Qwen/Qwen3.5-4B"),
    ):
        if (hub / cache_dir).is_dir():
            return model_id
    return "aitf-ub-b2-2026/ub-sr-all-cpt"


def _has_cached_model(model_id: str) -> bool:
    hub = Path.home() / ".cache/huggingface/hub"
    slug = "models--" + model_id.replace("/", "--")
    return (hub / slug).is_dir()


def _resolve_smoke_wandb_project(cli_project: str | None) -> str:
    if cli_project:
        return cli_project.strip()
    env_proj = os.environ.get("WANDB_PROJECT", "").strip()
    if not env_proj or env_proj == "aitf-sr5-sft":
        return "aitf-sr5-sft-smoke"
    return env_proj if env_proj.endswith("-smoke") else f"{env_proj}-smoke"


def _write_balanced_slice(
    prepared_dir: Path,
    slice_dir: Path,
    train_limit: int,
    val_limit: int,
    test_limit: int,
    force: bool = False,
) -> Path:
    src_manifest_path = prepared_dir / "manifest.json"
    if not src_manifest_path.is_file():
        raise FileNotFoundError(
            f"{src_manifest_path} tidak ditemukan. Unduh dulu dengan src/hf_data_sync.py download."
        )
    src_manifest_sha = data_pipeline.sha256_file(src_manifest_path)
    meta_marker = slice_dir / "slice_meta.json"
    expected_meta = {
        "source_manifest_sha256": src_manifest_sha,
        "train_limit": train_limit,
        "val_limit": val_limit,
        "test_limit": test_limit,
    }
    if (
        not force
        and meta_marker.is_file()
        and (slice_dir / "manifest.json").is_file()
        and json.loads(meta_marker.read_text(encoding="utf-8")) == expected_meta
    ):
        print(f"[SLICE_REUSE] Menggunakan slice siap pakai di {slice_dir}", flush=True)
        return slice_dir

    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    split_cfg = (("train", train_limit), ("validation", val_limit), ("test", test_limit))
    if slice_dir.exists():
        shutil.rmtree(slice_dir)
    slice_dir.mkdir(parents=True, exist_ok=True)

    split_files: dict[str, str] = {}
    split_sha: dict[str, str] = {}
    for split, limit in split_cfg:
        fname = src_manifest.get("split_files", {}).get(split, f"{split}_conversations.jsonl.gz")
        rows = data_pipeline.read_jsonl(prepared_dir / fname)
        selected = data_pipeline.balanced_by_task(rows, limit)
        dst_gz = slice_dir / fname
        with gzip.open(dst_gz, "wt", encoding="utf-8") as fout:
            for item in selected:
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
        split_files[split] = fname
        split_sha[split] = data_pipeline.sha256_file(dst_gz)
        tasks = sorted({row.get("task", "lainnya") for row in selected})
        print(
            f"[SLICE] {split}: {len(selected)}/{len(rows)} percakapan seimbang (tasks={tasks})",
            flush=True,
        )

    (slice_dir / "manifest.json").write_text(
        json.dumps({"split_files": split_files, "split_sha256": split_sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    meta_marker.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")
    return slice_dir


def _run_worker(args: argparse.Namespace) -> int:
    train.load_dotenv_if_present(REPO_ROOT)
    from transformers import AutoTokenizer

    cached = _has_cached_model(args.model)
    print(f"[TOKENIZER] Loading {args.model} (local_cache={cached})...", flush=True)
    real_tok = AutoTokenizer.from_pretrained(args.model, local_files_only=cached)

    train_argv = [
        "train.py",
        "--prepared-dir", args.slice_dir,
        "--output-dir", args.output_dir,
        "--profile", args.profile,
        "--model", args.model,
        "--max-length", str(args.max_length),
        "--max-steps", str(args.max_steps),
        "--eval-steps", str(args.eval_steps),
        "--max-train-records", str(args.max_train_records),
        "--max-validation-records", str(args.max_validation_records),
        "--run-name", args.run_name,
        "--wandb-project", args.wandb_project,
        "--smoke-test",
        "--smoke-filter-overlong",
        "--allow-torch-attention",
    ]
    if args.pretokenize_only:
        train_argv.append("--pretokenize-only")
    if args.resume:
        train_argv.append("--resume")
    if args.skip_generation_eval:
        train_argv.append("--skip-generation-eval")
    if not args.skip_hf_mirror:
        hf_repos = train.resolve_hf_mirror_repos(args.hf_mirror_repos)
        if hf_repos:
            train_argv.extend(["--hf-mirror-repos", *hf_repos])

    interrupt_step = args.interrupt_step if args.interrupt_step and args.interrupt_step > 0 else None
    try:
        with (
            mock_runtime.patch_mock_runtime(
                real_tok,
                ckpt_steps=(args.eval_steps, args.max_steps),
                best_step=None,
                gpu_name=f"NVIDIA {args.profile.upper()} (Mock Local Smoke)",
                gpu_vram_gb=288.0 if args.profile == "b300" else 80.0,
                peak_vram_gb=18.5 if args.profile == "b300" else 11.2,
                include_wandb=False,
                log_to_wandb=not args.pretokenize_only,
                verbose_steps=True,
                interrupt_after_step=interrupt_step,
                step_delay_seconds=args.step_delay,
                generation_delay_seconds=0.01,
            ),
            mock_runtime.mock.patch.object(sys, "argv", train_argv),
        ):
            if args.skip_hf_mirror:
                os.environ["HF_MIRROR_REPOS"] = ""
            train.main()
    except mock_runtime.SimulatedInterruptError as exc:
        print(f"[MOCK_PREEMPT] {exc}", flush=True)
        return PREEMPT_EXIT_CODE
    return 0


def _invoke_stage_and_tee(cmd: list[str], log_fh, allowed_codes: set[int] = (0,)) -> int:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_fh.write(line)
        log_fh.flush()
    code = proc.wait()
    if code not in allowed_codes:
        raise RuntimeError(f"Stage gagal dengan exit code {code}: {' '.join(cmd)}")
    return code


def _cleanup_remote_artifacts(hf_repos: list[str], run_name: str, wandb_project: str) -> None:
    try:
        from config import resolve_hf_token
        from huggingface_hub import HfApi

        token = resolve_hf_token()
        if token:
            api = HfApi(token=token)
            for repo_id in hf_repos:
                try:
                    api.delete_folder(
                        path_in_repo=f"runs/{run_name}",
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message=f"Cleanup mock smoke {run_name}",
                    )
                    print(f"[CLEANUP][HF] Menghapus runs/{run_name} di {repo_id}", flush=True)
                except Exception as exc:
                    print(f"[CLEANUP][HF_SKIP] {repo_id}: {exc}", flush=True)
    except Exception as exc:
        print(f"[CLEANUP][HF_ERR] {exc}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verbose local mock-GPU smoke test with real W&B charts/artifacts, HF mirror, and resume."
    )
    p.add_argument("--prepared-dir", default=str(REPO_ROOT / "data/prepared"))
    p.add_argument("--slice-dir", default=str(REPO_ROOT / "outputs/smoke_mock/prepared_slice"))
    p.add_argument("--output-dir", default=str(REPO_ROOT / "outputs/smoke_mock/runs"))
    p.add_argument("--profile", choices=("b300", "a100", "small_gpu"), default="b300")
    p.add_argument("--model", default=_default_model_id())
    p.add_argument("--run-name", default=f"smoke-mock-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    p.add_argument("--max-length", type=int, default=12288)
    p.add_argument("--max-train-records", type=int, default=16)
    p.add_argument("--max-validation-records", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=5)
    p.add_argument("--interrupt-step", type=int, default=5)
    p.add_argument("--single-pass", action="store_true", help="Jalankan 1..max-steps tanpa simulasi putus+resume")
    p.add_argument("--step-delay", type=float, default=0.1)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--hf-mirror-repos", nargs="*", default=[])
    p.add_argument("--skip-hf-mirror", action="store_true")
    p.add_argument("--rebuild-slice", action="store_true")
    p.add_argument("--cleanup-remote", action="store_true")

    # Internal worker dispatch flags.
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--pretokenize-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--skip-generation-eval", action="store_true", help=argparse.SUPPRESS)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    train.load_dotenv_if_present(REPO_ROOT)

    if args.worker:
        return _run_worker(args)

    args.wandb_project = _resolve_smoke_wandb_project(args.wandb_project)
    hf_repos = [] if args.skip_hf_mirror else train.resolve_hf_mirror_repos(args.hf_mirror_repos)
    prepared_dir = Path(args.prepared_dir).expanduser().resolve()
    slice_dir = Path(args.slice_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    run_work_dir = output_dir / args.run_name
    log_path = REPO_ROOT / "logs" / f"{args.run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if run_work_dir.exists():
        shutil.rmtree(run_work_dir)

    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_fh:
        def banner(msg: str) -> None:
            line = f"\n=== {msg} ===\n"
            sys.stdout.write(line)
            sys.stdout.flush()
            log_fh.write(line)
            log_fh.flush()

        banner(
            f"LOCAL MOCK SMOKE LIVE | run={args.run_name} | profile={args.profile} | "
            f"wandb_project={args.wandb_project} | hf_mirrors={hf_repos or ['NONE']}"
        )
        _write_balanced_slice(
            prepared_dir,
            slice_dir,
            train_limit=args.max_train_records,
            val_limit=args.max_validation_records,
            test_limit=min(4, args.max_validation_records),
            force=args.rebuild_slice,
        )

        base_worker = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker",
            "--slice-dir", str(slice_dir),
            "--output-dir", str(output_dir),
            "--profile", args.profile,
            "--model", args.model,
            "--run-name", args.run_name,
            "--max-length", str(args.max_length),
            "--max-train-records", str(args.max_train_records),
            "--max-validation-records", str(args.max_validation_records),
            "--max-steps", str(args.max_steps),
            "--eval-steps", str(args.eval_steps),
            "--step-delay", str(args.step_delay),
            "--wandb-project", args.wandb_project,
        ]
        if args.skip_hf_mirror:
            base_worker.append("--skip-hf-mirror")
        elif hf_repos:
            base_worker.extend(["--hf-mirror-repos", *hf_repos])

        banner("[STAGE 1/3] Pretokenize & Verifikasi Cache (.complete)")
        _invoke_stage_and_tee([*base_worker, "--pretokenize-only"], log_fh)

        if args.single_pass or args.interrupt_step <= 0:
            banner(f"[STAGE 2/2] Training Mock Live 1..{args.max_steps} + W&B + HF + Eval Generasi")
            _invoke_stage_and_tee([*base_worker, "--interrupt-step", "0"], log_fh)
        else:
            banner(
                f"[STAGE 2/3] Training Awal 1..{args.interrupt_step} + Push Checkpoint ke HF & W&B + Simulasi Putus"
            )
            _invoke_stage_and_tee(
                [*base_worker, "--interrupt-step", str(args.interrupt_step), "--skip-generation-eval"],
                log_fh,
                allowed_codes={0, PREEMPT_EXIT_CODE},
            )

            banner("[SIMULASI PINDAH NODE] Menghapus seluruh folder run lokal sebelum --resume")
            if run_work_dir.exists():
                shutil.rmtree(run_work_dir)
                msg = f"[WIPE_LOCAL] Dihapus: {run_work_dir}\n"
                sys.stdout.write(msg)
                sys.stdout.flush()
                log_fh.write(msg)
                log_fh.flush()

            banner(
                f"[STAGE 3/3] Resume Otomatis (--resume) -> Lanjut Step {args.interrupt_step + 1}..{args.max_steps} + Eval + Upload Adapter"
            )
            _invoke_stage_and_tee([*base_worker, "--resume", "--interrupt-step", "0"], log_fh)

        run_id_file = run_work_dir / "wandb_run_id.txt"
        val_metrics_file = run_work_dir / "validation_metrics.json"
        val_samples_file = run_work_dir / "validation_generation_samples.jsonl"
        run_id = run_id_file.read_text(encoding="utf-8").strip() if run_id_file.is_file() else "(tidak ditemukan)"
        entity = os.environ.get("WANDB_ENTITY", "").strip()
        wb_base = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").strip()
        wb_host = "https://wandb.ai" if "api.wandb.ai" in wb_base else wb_base.replace("api.", "")
        wb_url = f"{wb_host}/{entity}/{args.wandb_project}/runs/{run_id}" if entity else f"{args.wandb_project}/{run_id}"
        if entity and run_id != "(tidak ditemukan)":
            try:
                import wandb

                wb_url = wandb.Api().run(f"{entity}/{args.wandb_project}/{run_id}").url or wb_url
            except Exception:
                pass

        banner("RINGKASAN VERIFIKASI SMOKE MOCK LIVE")
        summary_lines = [
            f"Durasi total : {time.monotonic() - started:.1f}s",
            f"Log lengkap  : {log_path}",
            f"Run folder   : {run_work_dir}",
            f"W&B run URL  : {wb_url}",
            f"HF Mirrors   : {[f'https://huggingface.co/{r}/tree/main/runs/{args.run_name}' for r in hf_repos] or ['(skipped)']}",
            f"Eval metrics : {val_metrics_file if val_metrics_file.is_file() else 'MISSING'}",
            f"Gen samples  : {val_samples_file if val_samples_file.is_file() else 'MISSING'}",
        ]
        for line in summary_lines:
            print(line, flush=True)
            log_fh.write(line + "\n")

        if args.cleanup_remote and hf_repos:
            _cleanup_remote_artifacts(hf_repos, args.run_name, args.wandb_project)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
