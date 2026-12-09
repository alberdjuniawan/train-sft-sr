"""Verified rclone backup, periodic log sync, and cross-node resume helper."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

REQUIRED_CHECKPOINT_FILES = (
    "trainer_state.json",
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "training_args.bin",
)


def has_required_checkpoint_files(files: set[str]) -> bool:
    """Verify all mandatory single- or multi-GPU checkpoint files are present."""
    if not all(req in files for req in REQUIRED_CHECKPOINT_FILES):
        return False
    return "rng_state.pth" in files or any(
        name.startswith("rng_state_") and name.endswith(".pth") for name in files
    )


def is_rclone_available() -> bool:
    return shutil.which("rclone") is not None


def _run_rclone(
    args: list[str],
    timeout_seconds: int = 300,
    bwlimit: str | None = None,
) -> subprocess.CompletedProcess:
    cmd = ["rclone", *args]
    if bwlimit:
        cmd.extend(["--bwlimit", bwlimit])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)


def _remote_join(remote_base: str, *parts: str) -> str:
    base = remote_base.rstrip("/")
    suffix = "/".join(part.strip("/") for part in parts if part and part.strip("/"))
    return f"{base}/{suffix}" if suffix else base


def rclone_check_remote(remote_dest: str, timeout_seconds: int = 30) -> tuple[bool, str]:
    """Verify rclone binary and accessibility of `remote_dest` without modifying data."""
    if not remote_dest:
        return False, "RCLONE_REMOTE_DEST kosong"
    if not is_rclone_available():
        return False, "binary rclone tidak ditemukan di PATH"
    proc = _run_rclone(["lsd", remote_dest], timeout_seconds=timeout_seconds)
    if proc.returncode == 0:
        return True, f"remote siap: {remote_dest}"
    # Folder tujuan mungkin belum ada; cek apakah root remote valid.
    remote_root = remote_dest.split(":", 1)[0] + ":"
    root_proc = _run_rclone(["lsd", remote_root], timeout_seconds=timeout_seconds)
    if root_proc.returncode == 0:
        return True, f"remote root siap ({remote_root}); folder {remote_dest} akan dibuat saat sync"
    err = (proc.stderr or root_proc.stderr or f"exit={proc.returncode}").strip().splitlines()
    return False, err[-1] if err else f"exit={proc.returncode}"


def rclone_list_checkpoints(
    remote_dest: str,
    run_name: str,
    timeout_seconds: int = 60,
) -> dict[int, set[str]]:
    """Return remote step -> present file names for complete checkpoints."""
    ckpt_root = _remote_join(remote_dest, run_name, "checkpoints")
    proc = _run_rclone(["lsjson", ckpt_root, "--recursive"], timeout_seconds=timeout_seconds)
    if proc.returncode != 0:
        return {}
    try:
        items = json.loads(proc.stdout or "[]")
    except json.JSONDecodeError:
        return {}

    by_step: dict[int, set[str]] = {}
    for item in items:
        if item.get("IsDir"):
            continue
        rel = item.get("Path", "")
        parts = rel.split("/", 1)
        if len(parts) != 2 or not parts[0].startswith("checkpoint-"):
            continue
        step_str = parts[0][len("checkpoint-"):]
        if not step_str.isdigit():
            continue
        if int(item.get("Size", 0)) <= 0:
            continue
        by_step.setdefault(int(step_str), set()).add(parts[1])

    return {
        step: files
        for step, files in sorted(by_step.items())
        if has_required_checkpoint_files(files)
    }


def _select_retained_steps(
    steps: list[int],
    best_step: int | None = None,
    keep_limit: int = 5,
) -> list[int]:
    ordered = sorted(set(steps))
    if keep_limit <= 0 or len(ordered) <= keep_limit:
        return ordered
    retained: set[int] = set()
    if best_step is not None and best_step in ordered:
        retained.add(best_step)
    for step in reversed(ordered):
        if len(retained) >= keep_limit:
            break
        retained.add(step)
    return sorted(retained)


def rclone_sync_checkpoint(
    src_ckpt_dir: Path,
    remote_dest: str,
    run_name: str,
    best_step: int | None = None,
    best_metric: float | None = None,
    keep_limit: int = 5,
    timeout_seconds: int = 600,
    bwlimit: str | None = None,
) -> str:
    """Copy a local verified checkpoint to rclone remote, verify files, update MANIFEST, and prune."""
    if not is_rclone_available():
        raise RuntimeError("rclone tidak tersedia")
    if not src_ckpt_dir.name.startswith("checkpoint-"):
        raise ValueError(f"Nama checkpoint tidak valid: {src_ckpt_dir}")
    step = int(src_ckpt_dir.name.split("-", 1)[1])

    remote_ckpt = _remote_join(remote_dest, run_name, "checkpoints", src_ckpt_dir.name)
    proc = _run_rclone(
        ["copy", str(src_ckpt_dir), remote_ckpt, "--transfers", "8", "--checkers", "8"],
        timeout_seconds=timeout_seconds,
        bwlimit=bwlimit,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"rclone copy exit={proc.returncode}")

    remote_steps = rclone_list_checkpoints(remote_dest, run_name, timeout_seconds=60)
    if step not in remote_steps:
        raise RuntimeError(f"Verifikasi rclone gagal: {remote_ckpt} tidak lengkap")

    keep = _select_retained_steps(list(remote_steps), best_step=best_step, keep_limit=keep_limit)
    manifest_payload = json.dumps(
        {
            "run_name": run_name,
            "latest_step": max(remote_steps),
            "best_step": best_step,
            "best_metric": best_metric,
            "retained_steps": keep,
            "updated_at": int(time.time()),
        },
        indent=2,
    )
    manifest_tmp = src_ckpt_dir.parent / f".rclone-manifest-{os.getpid()}.json"
    try:
        manifest_tmp.write_text(manifest_payload + "\n", encoding="utf-8")
        remote_manifest = _remote_join(remote_dest, run_name, "checkpoints", "MANIFEST.json")
        _run_rclone(["copyto", str(manifest_tmp), remote_manifest], timeout_seconds=60, bwlimit=bwlimit)
    finally:
        manifest_tmp.unlink(missing_ok=True)

    keep_set = set(keep)
    for old_step in list(remote_steps):
        if old_step not in keep_set:
            old_remote = _remote_join(remote_dest, run_name, "checkpoints", f"checkpoint-{old_step}")
            _run_rclone(["purge", old_remote], timeout_seconds=120)

    return f"rclone={remote_ckpt} retained={keep}"


def rclone_download_checkpoint(
    remote_dest: str,
    run_name: str,
    step: int,
    local_root: Path,
    timeout_seconds: int = 600,
) -> Path:
    """Download a complete checkpoint from rclone remote into `local_root` atomically."""
    if not is_rclone_available():
        raise RuntimeError("rclone tidak tersedia")

    local_root.mkdir(parents=True, exist_ok=True)
    target = local_root / f"checkpoint-{step}"
    tmp_dir = local_root / f".rclone-dl-{step}-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    remote_ckpt = _remote_join(remote_dest, run_name, "checkpoints", f"checkpoint-{step}")
    try:
        proc = _run_rclone(
            ["copy", remote_ckpt, str(tmp_dir), "--transfers", "8", "--checkers", "8"],
            timeout_seconds=timeout_seconds,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()
            raise RuntimeError(err[-1] if err else f"rclone download exit={proc.returncode}")
        present = {
            p.name for p in tmp_dir.iterdir()
            if p.is_file() and p.stat().st_size > 0
        }
        if not has_required_checkpoint_files(present):
            raise RuntimeError(f"File checkpoint wajib hilang dari download rclone {remote_ckpt}")
        if target.exists():
            shutil.rmtree(target)
        os.rename(tmp_dir, target)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return target


def rclone_sync_run_files(
    work_dir: Path,
    remote_dest: str,
    run_name: str,
    log_file: Path | None = None,
    include_adapters: bool = False,
    timeout_seconds: int = 180,
    bwlimit: str | None = None,
) -> list[str]:
    """Sync run metadata (wandb_run_id, metrics, log, optionally adapters) to rclone remote."""
    if not remote_dest or not is_rclone_available():
        return []
    synced: list[str] = []
    for filename in (
        "wandb_run_id.txt",
        "trainer_log_history.json",
        "validation_metrics.json",
        "validation_generation_samples.jsonl",
    ):
        local_file = work_dir / filename
        if local_file.is_file():
            dst = _remote_join(remote_dest, run_name, filename)
            proc = _run_rclone(["copyto", str(local_file), dst], timeout_seconds=60, bwlimit=bwlimit)
            if proc.returncode == 0:
                synced.append(filename)

    if log_file and log_file.is_file():
        dst = _remote_join(remote_dest, run_name, "logs", log_file.name)
        proc = _run_rclone(["copyto", str(log_file), dst], timeout_seconds=60, bwlimit=bwlimit)
        if proc.returncode == 0:
            synced.append(f"logs/{log_file.name}")

    if include_adapters:
        for folder in ("best_adapter", "final_adapter"):
            local_dir = work_dir / folder
            if local_dir.is_dir() and any(local_dir.iterdir()):
                dst = _remote_join(remote_dest, run_name, folder)
                proc = _run_rclone(
                    ["copy", str(local_dir), dst, "--transfers", "8"],
                    timeout_seconds=timeout_seconds,
                    bwlimit=bwlimit,
                )
                if proc.returncode == 0:
                    synced.append(folder)
    return synced


def rclone_restore_wandb_run_id(remote_dest: str, run_name: str, work_dir: Path) -> bool:
    """Pull `wandb_run_id.txt` from rclone remote if missing locally so W&B resumes the same run."""
    local_file = work_dir / "wandb_run_id.txt"
    if local_file.is_file() or not remote_dest or not is_rclone_available():
        return local_file.is_file()
    work_dir.mkdir(parents=True, exist_ok=True)
    src = _remote_join(remote_dest, run_name, "wandb_run_id.txt")
    proc = _run_rclone(["copyto", src, str(local_file)], timeout_seconds=45)
    return proc.returncode == 0 and local_file.is_file() and bool(local_file.read_text().strip())


class PeriodicRcloneLogSync:
    """Background daemon that periodically pushes logs & wandb_run_id to rclone remote."""

    def __init__(
        self,
        work_dir: Path,
        remote_dest: str,
        run_name: str,
        log_file: Path | None = None,
        interval_seconds: int = 180,
        bwlimit: str | None = None,
    ):
        self.work_dir = work_dir
        self.remote_dest = remote_dest
        self.run_name = run_name
        self.log_file = log_file
        self.interval_seconds = max(30, int(interval_seconds))
        self.bwlimit = bwlimit
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.remote_dest or not is_rclone_available():
            return
        self._thread = threading.Thread(target=self._loop, name="rclone-periodic-sync", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                rclone_sync_run_files(
                    self.work_dir,
                    self.remote_dest,
                    self.run_name,
                    log_file=self.log_file,
                    include_adapters=False,
                    bwlimit=self.bwlimit,
                )
            except Exception as exc:
                print(f"[RCLONE_PERIODIC_WARN] {type(exc).__name__}: {exc}", flush=True)

    def stop_and_flush(self, include_adapters: bool = False) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.remote_dest and is_rclone_available():
            try:
                rclone_sync_run_files(
                    self.work_dir,
                    self.remote_dest,
                    self.run_name,
                    log_file=self.log_file,
                    include_adapters=include_adapters,
                )
            except Exception as exc:
                print(f"[RCLONE_FLUSH_WARN] {type(exc).__name__}: {exc}", flush=True)
