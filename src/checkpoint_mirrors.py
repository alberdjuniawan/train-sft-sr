"""Multi-mirror checkpoint persistence, verification, rclone sync, rotation, and recovery."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from .config import has_wandb_auth, resolve_hf_token
    from .rclone_sync import (
        REQUIRED_CHECKPOINT_FILES,
        has_required_checkpoint_files,
        is_rclone_available,
        rclone_download_checkpoint,
        rclone_list_checkpoints,
        rclone_sync_checkpoint,
        rclone_sync_run_files,
    )
except ImportError:
    from config import has_wandb_auth, resolve_hf_token
    from rclone_sync import (
        REQUIRED_CHECKPOINT_FILES,
        has_required_checkpoint_files,
        is_rclone_available,
        rclone_download_checkpoint,
        rclone_list_checkpoints,
        rclone_sync_checkpoint,
        rclone_sync_run_files,
    )

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def parse_checkpoint_step(name: str) -> int | None:
    match = _CKPT_RE.match(name)
    return int(match.group(1)) if match else None


def read_trainer_state(ckpt_dir: Path) -> dict | None:
    state_path = ckpt_dir / "trainer_state.json"
    if not state_path.is_file() or state_path.stat().st_size == 0:
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def is_complete_checkpoint(ckpt_dir: Path) -> bool:
    if not ckpt_dir.is_dir():
        return False
    expected_step = parse_checkpoint_step(ckpt_dir.name)
    if expected_step is None:
        return False
    non_empty_files: set[str] = set()
    try:
        for file_path in ckpt_dir.iterdir():
            if file_path.is_file() and file_path.stat().st_size > 0:
                non_empty_files.add(file_path.name)
    except OSError:
        return False
    if not has_required_checkpoint_files(non_empty_files):
        return False
    state = read_trainer_state(ckpt_dir)
    return bool(state and state.get("global_step") == expected_step)


def best_step_from_state(state: dict | None) -> int | None:
    if not state:
        return None
    best_ckpt = state.get("best_model_checkpoint")
    if isinstance(best_ckpt, str) and best_ckpt:
        parsed = parse_checkpoint_step(Path(best_ckpt).name)
        if parsed is not None:
            return parsed
    best_step = state.get("best_global_step")
    return int(best_step) if isinstance(best_step, int) else None


def select_retained_steps(
    steps: list[int],
    best_step: int | None = None,
    keep_limit: int = 5,
) -> list[int]:
    """Keep up to `keep_limit` steps: 1 best checkpoint + (keep_limit - 1) most recent."""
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


def list_complete_checkpoints(ckpt_root: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    if not ckpt_root.is_dir():
        return found
    try:
        entries = list(ckpt_root.iterdir())
    except OSError:
        return found
    for entry in entries:
        step = parse_checkpoint_step(entry.name)
        if step is not None and is_complete_checkpoint(entry):
            found[step] = entry
    return dict(sorted(found.items()))


def prune_local_checkpoints(
    ckpt_root: Path,
    best_step: int | None = None,
    keep_limit: int = 5,
    ignore_errors: bool = False,
) -> list[int]:
    found = list_complete_checkpoints(ckpt_root)
    keep = set(select_retained_steps(list(found), best_step=best_step, keep_limit=keep_limit))
    removed: list[int] = []
    for step, path in found.items():
        if step in keep:
            continue
        try:
            shutil.rmtree(path, ignore_errors=ignore_errors)
            removed.append(step)
        except OSError as exc:
            print(f"[CKPT_PRUNE_WARN] failed removing {path}: {exc}", flush=True)
    return removed


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def copy_checkpoint_verified(
    src_dir: Path,
    dst_root: Path,
    best_step: int | None = None,
    keep_limit: int = 5,
) -> list[int]:
    """Atomically copy a checkpoint directory to dst_root, verify sizes, fsync, and prune."""
    if not is_complete_checkpoint(src_dir):
        raise ValueError(f"Source checkpoint tidak lengkap: {src_dir}")

    dst_root.mkdir(parents=True, exist_ok=True)
    target = dst_root / src_dir.name
    tmp_target = dst_root / f".tmp-{src_dir.name}-{os.getpid()}"
    if tmp_target.exists():
        shutil.rmtree(tmp_target, ignore_errors=True)

    existing = list_complete_checkpoints(dst_root)
    if len(existing) >= keep_limit:
        pre_keep = set(select_retained_steps(list(existing), best_step=best_step, keep_limit=max(1, keep_limit - 1)))
        for old_step, old_path in existing.items():
            if old_step not in pre_keep and old_path != target:
                shutil.rmtree(old_path, ignore_errors=True)

    tmp_target.mkdir(parents=True, exist_ok=True)
    expected_sizes: dict[str, int] = {}
    try:
        src_files = [p for p in src_dir.iterdir() if p.is_file()]
        for src_file in src_files:
            expected_sizes[src_file.name] = src_file.stat().st_size
            dst_file = tmp_target / src_file.name
            with src_file.open("rb") as fin, dst_file.open("wb") as fout:
                shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())
            if dst_file.stat().st_size != expected_sizes[src_file.name]:
                raise IOError(f"Size mismatch for {dst_file}")

        _fsync_dir(tmp_target)
        if target.exists():
            shutil.rmtree(target)
        os.rename(tmp_target, target)
        _fsync_dir(dst_root)
    finally:
        if tmp_target.exists():
            shutil.rmtree(tmp_target, ignore_errors=True)

    for name, expected_size in expected_sizes.items():
        dst_file = target / name
        if not dst_file.is_file() or dst_file.stat().st_size != expected_size:
            raise IOError(f"Destination file verification failed: {dst_file}")
    if not is_complete_checkpoint(target):
        raise IOError(f"Destination checkpoint verification failed: {target}")

    prune_local_checkpoints(dst_root, best_step=best_step, keep_limit=keep_limit, ignore_errors=True)
    return sorted(list_complete_checkpoints(dst_root))


def sync_dir_with_timeout(
    src_dir: Path,
    dst_root: Path,
    best_step: int | None = None,
    keep_limit: int = 5,
    timeout_seconds: int = 180,
) -> str:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--sync-dir",
        str(src_dir),
        "--dst-root",
        str(dst_root),
        "--keep-limit",
        str(keep_limit),
    ]
    if best_step is not None:
        cmd.extend(["--best-step", str(best_step)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"exit={proc.returncode}")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else f"verified at {dst_root / src_dir.name}"


def _hf_repo_prefix(run_name: str) -> str:
    return f"runs/{run_name}/checkpoints"


def _hf_list_steps(api, repo_id: str, prefix: str) -> dict[int, set[str]]:
    by_step: dict[int, set[str]] = {}
    try:
        items = api.list_repo_tree(repo_id=repo_id, path_in_repo=prefix, repo_type="model", recursive=True)
    except Exception:
        return by_step
    prefix_slash = prefix.rstrip("/") + "/"
    for item in items:
        path = getattr(item, "path", "")
        if not path.startswith(prefix_slash):
            continue
        rel = path[len(prefix_slash):]
        parts = rel.split("/", 1)
        if len(parts) != 2:
            continue
        step = parse_checkpoint_step(parts[0])
        if step is not None:
            by_step.setdefault(step, set()).add(parts[1])
    return {
        step: files
        for step, files in sorted(by_step.items())
        if has_required_checkpoint_files(files)
    }


def upload_checkpoint_hf(
    src_dir: Path,
    repo_id: str,
    run_name: str,
    best_step: int | None = None,
    best_metric: float | None = None,
    keep_limit: int = 5,
    token: str | None = None,
    work_dir: Path | None = None,
) -> str:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=resolve_hf_token(token))
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    prefix = _hf_repo_prefix(run_name)
    step = parse_checkpoint_step(src_dir.name)
    if step is None:
        raise ValueError(f"Invalid checkpoint dir: {src_dir}")
    path_in_repo = f"{prefix}/{src_dir.name}"

    api.upload_folder(
        folder_path=str(src_dir),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Save {src_dir.name}",
    )

    remote_steps = _hf_list_steps(api, repo_id, prefix)
    if step not in remote_steps:
        raise RuntimeError(f"HF verification failed: {path_in_repo} incomplete after upload")

    keep = set(select_retained_steps(list(remote_steps), best_step=best_step, keep_limit=keep_limit))
    manifest = {
        "run_name": run_name,
        "latest_step": max(remote_steps),
        "best_step": best_step,
        "best_metric": best_metric,
        "retained_steps": sorted(keep),
        "updated_at": int(time.time()),
    }
    metadata_ops: list[object] = [
        CommitOperationAdd(
            path_in_repo=f"{prefix}/MANIFEST.json",
            path_or_fileobj=json.dumps(manifest, indent=2).encode("utf-8"),
        )
    ]
    run_id_file = (work_dir / "wandb_run_id.txt") if work_dir else None
    if run_id_file and run_id_file.is_file():
        metadata_ops.append(
            CommitOperationAdd(
                path_in_repo=f"runs/{run_name}/wandb_run_id.txt",
                path_or_fileobj=run_id_file.read_bytes(),
            )
        )

    to_delete = [
        CommitOperationDelete(path_in_repo=f"{prefix}/checkpoint-{old_step}/")
        for old_step in remote_steps
        if old_step not in keep
    ]
    try:
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=[*metadata_ops, *to_delete],
            commit_message=f"Update manifest & prune at step {step}",
        )
    except Exception as exc:
        if not to_delete:
            raise
        print(f"[HF_PRUNE_WARN] {repo_id}: {exc}", flush=True)
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=metadata_ops,
            commit_message=f"Update manifest at step {step}",
        )
    return f"repo={repo_id}/{path_in_repo} files={len(remote_steps[step])} retained={sorted(keep)}"


def hf_has_checkpoints(hf_repos: list[str], run_name: str, token: str | None = None) -> bool:
    """Return True if any HF mirror repo has at least one verified checkpoint for `run_name`."""
    resolved = resolve_hf_token(token)
    if not resolved or not hf_repos or not run_name:
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=resolved)
        prefix = _hf_repo_prefix(run_name)
        return any(bool(_hf_list_steps(api, repo_id, prefix)) for repo_id in hf_repos)
    except Exception:
        return False


def hf_restore_wandb_run_id(
    hf_repos: list[str],
    run_name: str,
    work_dir: Path,
    token: str | None = None,
) -> bool:
    """Restore `wandb_run_id.txt` from an HF mirror repo when missing locally."""
    local_file = work_dir / "wandb_run_id.txt"
    if local_file.is_file():
        return True
    resolved = resolve_hf_token(token)
    if not resolved or not hf_repos or not run_name:
        return False
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return False

    work_dir.mkdir(parents=True, exist_ok=True)
    for repo_id in hf_repos:
        try:
            cached = hf_hub_download(
                repo_id=repo_id,
                repo_type="model",
                filename=f"runs/{run_name}/wandb_run_id.txt",
                token=resolved,
            )
            text = Path(cached).read_text(encoding="utf-8").strip()
            if text:
                local_file.write_text(text, encoding="utf-8")
                return True
        except Exception:
            continue
    return False


def download_checkpoint_hf(
    repo_id: str,
    run_name: str,
    step: int,
    dst_root: Path,
    token: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    prefix = f"{_hf_repo_prefix(run_name)}/checkpoint-{step}"
    tmp_dl = dst_root / f".hf-dl-{step}-{os.getpid()}"
    target = dst_root / f"checkpoint-{step}"
    dst_root.mkdir(parents=True, exist_ok=True)
    if tmp_dl.exists():
        shutil.rmtree(tmp_dl, ignore_errors=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=[f"{prefix}/*"],
            local_dir=str(tmp_dl),
            token=resolve_hf_token(token),
        )
        extracted = tmp_dl / prefix
        if not is_complete_checkpoint(extracted):
            raise RuntimeError(f"Downloaded HF checkpoint-{step} from {repo_id} incomplete")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(extracted), str(target))
    finally:
        if tmp_dl.exists():
            shutil.rmtree(tmp_dl, ignore_errors=True)
    return target


def upload_checkpoint_wandb(
    src_dir: Path,
    run_name: str,
    step: int,
    best_step: int | None = None,
    best_metric: float | None = None,
    keep_limit: int = 5,
    timeout_seconds: int = 180,
) -> str:
    import wandb

    if wandb.run is None:
        return "SKIP(no_wandb_run)"

    art_name = f"ckpt-{run_name}-{step}"
    artifact = wandb.Artifact(
        name=art_name,
        type="checkpoint",
        metadata={
            "run_name": run_name,
            "global_step": step,
            "best_step": best_step,
            "best_metric": best_metric,
        },
    )
    artifact.add_dir(str(src_dir))
    aliases = ["latest", f"step-{step}"]
    if best_step == step:
        aliases.append("best")
    logged = wandb.run.log_artifact(artifact, aliases=aliases)
    logged.wait(timeout=timeout_seconds)

    api = wandb.Api()
    entity = os.environ.get("WANDB_ENTITY") or wandb.run.entity
    project = os.environ.get("WANDB_PROJECT") or wandb.run.project
    verified = api.artifact(f"{entity}/{project}/{art_name}:step-{step}")
    if getattr(verified, "state", None) != "COMMITTED":
        raise RuntimeError(f"W&B artifact state unexpected: {getattr(verified, 'state', None)}")

    try:
        remote_run = api.run(f"{entity}/{project}/{wandb.run.id}")
        by_step: dict[int, object] = {}
        for art in remote_run.logged_artifacts():
            if art.type != "checkpoint":
                continue
            art_step = (art.metadata or {}).get("global_step")
            if isinstance(art_step, int):
                by_step[art_step] = art
        keep = set(select_retained_steps(list(by_step), best_step=best_step, keep_limit=keep_limit))
        for old_step, old_art in by_step.items():
            if old_step not in keep:
                try:
                    old_art.delete(delete_aliases=True)
                except Exception:
                    pass
    except Exception:
        pass
    return f"artifact={verified.qualified_name} state={verified.state}"


def _find_wandb_checkpoints(entity: str, project: str, run_id: str) -> dict[int, object]:
    import wandb

    found: dict[int, object] = {}
    try:
        run = wandb.Api().run(f"{entity}/{project}/{run_id}")
        for art in run.logged_artifacts():
            if art.type != "checkpoint":
                continue
            step = (art.metadata or {}).get("global_step")
            if isinstance(step, int):
                found[step] = art
    except Exception:
        pass
    return dict(sorted(found.items()))


def _rewrite_staged_best_path(ckpt_dir: Path, local_root: Path) -> None:
    state = read_trainer_state(ckpt_dir)
    if not state:
        return
    best_step = best_step_from_state(state)
    if best_step is None:
        return
    local_best = local_root / f"checkpoint-{best_step}"
    if is_complete_checkpoint(local_best) and state.get("best_model_checkpoint") != str(local_best):
        state["best_model_checkpoint"] = str(local_best)
        (ckpt_dir / "trainer_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def _download_wandb_checkpoint(artifact: object, step: int, local_root: Path, tag: str) -> Path:
    tmp_parent = local_root / f".wb-{tag}-{step}-{os.getpid()}"
    ckpt_dir = tmp_parent / f"checkpoint-{step}"
    target = local_root / f"checkpoint-{step}"
    if tmp_parent.exists():
        shutil.rmtree(tmp_parent, ignore_errors=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    try:
        artifact.download(root=str(ckpt_dir))
        if not is_complete_checkpoint(ckpt_dir):
            raise RuntimeError("W&B artifact checkpoint incomplete")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(ckpt_dir), str(target))
        return target
    finally:
        if tmp_parent.exists():
            shutil.rmtree(tmp_parent, ignore_errors=True)


def stage_latest_checkpoint(
    local_root: Path,
    drive_roots: list[Path] | None = None,
    hf_repos: list[str] | None = None,
    rclone_dest: str | None = None,
    run_name: str = "",
    wandb_info: tuple[str, str, str] | None = None,
    keep_limit: int = 5,
) -> Path | None:
    """Find the highest complete checkpoint across local, rclone, drive, HF, and W&B."""
    drive_roots = drive_roots or []
    hf_repos = hf_repos or []
    candidates: list[tuple[int, str, object]] = []

    for step, path in list_complete_checkpoints(local_root).items():
        candidates.append((step, "local", path))
    for d_root in drive_roots:
        for step, path in list_complete_checkpoints(d_root).items():
            candidates.append((step, f"drive:{d_root}", path))

    if rclone_dest and is_rclone_available() and run_name:
        for step in rclone_list_checkpoints(rclone_dest, run_name):
            candidates.append((step, f"rclone:{rclone_dest}", (rclone_dest, step)))

    hf_token = resolve_hf_token()
    if hf_token and hf_repos and run_name:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        prefix = _hf_repo_prefix(run_name)
        for repo_id in hf_repos:
            for step in _hf_list_steps(api, repo_id, prefix):
                candidates.append((step, f"hf:{repo_id}", (repo_id, step)))

    if wandb_info and has_wandb_auth():
        entity, project, run_id = wandb_info
        for step, art in _find_wandb_checkpoints(entity, project, run_id).items():
            candidates.append((step, f"wandb:{art.name}", art))

    if not candidates:
        return None

    prio = {"local": 0, "drive": 1, "rclone": 2, "hf": 3, "wandb": 4}
    candidates.sort(key=lambda item: (-item[0], prio.get(item[1].split(":", 1)[0], 9)))

    local_root.mkdir(parents=True, exist_ok=True)
    staged: Path | None = None
    chosen_step: int | None = None

    for step, source_kind, payload in candidates:
        target = local_root / f"checkpoint-{step}"
        try:
            if source_kind == "local" and is_complete_checkpoint(target):
                staged = target
                chosen_step = step
                break
            if source_kind.startswith("drive:"):
                copy_checkpoint_verified(payload, local_root, best_step=step, keep_limit=keep_limit)
                staged = target
                chosen_step = step
                break
            if source_kind.startswith("rclone:"):
                remote_dest, rc_step = payload
                staged = rclone_download_checkpoint(remote_dest, run_name, rc_step, local_root)
                chosen_step = step
                break
            if source_kind.startswith("hf:"):
                repo_id, hf_step = payload
                staged = download_checkpoint_hf(repo_id, run_name, hf_step, local_root, token=hf_token)
                chosen_step = step
                break
            if source_kind.startswith("wandb:"):
                staged = _download_wandb_checkpoint(payload, step, local_root, tag="dl")
                chosen_step = step
                break
        except Exception as exc:
            print(f"[CKPT_STAGE_WARN] {source_kind} step={step}: {exc}", flush=True)

    if staged is None or chosen_step is None:
        return None

    state = read_trainer_state(staged)
    best_step = best_step_from_state(state)
    if best_step is not None and best_step != chosen_step and not is_complete_checkpoint(local_root / f"checkpoint-{best_step}"):
        for step, source_kind, payload in candidates:
            if step != best_step:
                continue
            try:
                if source_kind.startswith("drive:"):
                    copy_checkpoint_verified(payload, local_root, best_step=best_step, keep_limit=keep_limit)
                    break
                if source_kind.startswith("rclone:"):
                    remote_dest, rc_step = payload
                    rclone_download_checkpoint(remote_dest, run_name, rc_step, local_root)
                    break
                if source_kind.startswith("hf:"):
                    repo_id, hf_step = payload
                    download_checkpoint_hf(repo_id, run_name, hf_step, local_root, token=hf_token)
                    break
                if source_kind.startswith("wandb:"):
                    _download_wandb_checkpoint(payload, best_step, local_root, tag="best")
                    break
            except Exception:
                continue

    _rewrite_staged_best_path(staged, local_root)
    print(f"[CKPT_RESUME] staged {staged.name} (step={chosen_step}, best_step={best_step}) -> {staged}", flush=True)
    return staged


def sync_file_with_timeout(src: Path, dst: Path, timeout_seconds: int = 45) -> bool:
    if not src.is_file():
        return False
    cmd = [
        sys.executable,
        "-c",
        (
            "import os, shutil, sys; from pathlib import Path; "
            "s, d = Path(sys.argv[1]), Path(sys.argv[2]); "
            "d.parent.mkdir(parents=True, exist_ok=True); "
            "t = d.with_name('.' + d.name + '.tmp'); "
            "shutil.copyfile(s, t); "
            "fd = os.open(t, os.O_RDONLY); os.fsync(fd); os.close(fd); "
            "os.replace(t, d)"
        ),
        str(src),
        str(dst),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds)
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def make_mirror_callback(
    run_name: str,
    drive_roots: list[Path] | None = None,
    hf_repos: list[str] | None = None,
    rclone_dest: str | None = None,
    rclone_bwlimit: str | None = None,
    work_dir: Path | None = None,
    keep_limit: int = 5,
    enable_wandb_artifact: bool = False,
    log_file: Path | None = None,
    log_mirror_paths: list[Path] | None = None,
):
    from transformers import TrainerCallback

    drive_roots = drive_roots or []
    hf_repos = hf_repos or []

    class MultiMirrorCheckpointCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if not getattr(state, "is_world_process_zero", True):
                return
            step = int(state.global_step)
            ckpt_root = Path(args.output_dir)
            ckpt_dir = ckpt_root / f"checkpoint-{step}"
            if not is_complete_checkpoint(ckpt_dir):
                print(f"[CKPT_FAIL][local] {ckpt_dir.name} tidak lengkap di {ckpt_dir}", flush=True)
                return

            best_step = best_step_from_state(
                {"best_model_checkpoint": state.best_model_checkpoint, "best_global_step": getattr(state, "best_global_step", None)}
            )
            best_metric = getattr(state, "best_metric", None)
            prune_local_checkpoints(ckpt_root, best_step=best_step, keep_limit=keep_limit, ignore_errors=False)
            local_retained = sorted(list_complete_checkpoints(ckpt_root))
            print(
                f"[CKPT_SUCCESS][local] {ckpt_dir.name} tersimpan & terverifikasi di {ckpt_dir} "
                f"(retained={local_retained}, best={best_step})",
                flush=True,
            )

            t0 = time.monotonic()
            remote_results: dict[str, tuple[bool, str]] = {}
            hf_token = resolve_hf_token()

            workers = max(2, len(hf_repos) + len(drive_roots) + (1 if rclone_dest else 0))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures: dict[str, object] = {}

                if rclone_dest:
                    if not is_rclone_available():
                        remote_results["rclone"] = (False, "SKIP(rclone_not_installed)")
                    else:
                        def _sync_rclone():
                            msg = rclone_sync_checkpoint(
                                ckpt_dir,
                                rclone_dest,
                                run_name,
                                best_step=best_step,
                                best_metric=best_metric,
                                keep_limit=keep_limit,
                                bwlimit=rclone_bwlimit,
                            )
                            if work_dir:
                                rclone_sync_run_files(
                                    work_dir,
                                    rclone_dest,
                                    run_name,
                                    log_file=log_file,
                                    include_adapters=False,
                                    bwlimit=rclone_bwlimit,
                                )
                            return msg

                        futures["rclone"] = pool.submit(_sync_rclone)

                for idx, repo_id in enumerate(hf_repos, 1):
                    label = f"hf_{idx}"
                    if not hf_token:
                        remote_results[label] = (False, f"SKIP(no_hf_auth) {repo_id}")
                        continue
                    futures[label] = pool.submit(
                        upload_checkpoint_hf,
                        ckpt_dir,
                        repo_id,
                        run_name,
                        best_step,
                        best_metric,
                        keep_limit,
                        hf_token,
                        work_dir,
                    )

                for idx, d_root in enumerate(drive_roots, 1):
                    futures[f"local_mirror_{idx}"] = pool.submit(
                        sync_dir_with_timeout,
                        ckpt_dir,
                        d_root,
                        best_step,
                        keep_limit,
                    )

                for label, fut in futures.items():
                    try:
                        detail = fut.result()
                        remote_results[label] = (True, detail)
                    except Exception as exc:
                        remote_results[label] = (False, f"{type(exc).__name__}: {str(exc)[:140]}")

            if enable_wandb_artifact:
                try:
                    wb_detail = upload_checkpoint_wandb(
                        ckpt_dir, run_name, step, best_step=best_step, best_metric=best_metric, keep_limit=keep_limit
                    )
                    ok = wb_detail.startswith("artifact=")
                    remote_results["wandb_artifact"] = (ok, wb_detail)
                except Exception as exc:
                    remote_results["wandb_artifact"] = (False, f"{type(exc).__name__}: {str(exc)[:140]}")

            for label, (ok, detail) in remote_results.items():
                prefix = "[CKPT_SUCCESS]" if ok else "[CKPT_FAIL]"
                print(f"{prefix}[{label}] {ckpt_dir.name}: {detail}", flush=True)

            if log_file and log_mirror_paths:
                for idx, mpath in enumerate(log_mirror_paths, 1):
                    ok = sync_file_with_timeout(log_file, mpath, timeout_seconds=45)
                    if not ok:
                        print(f"[LOG_SYNC_WARN][log_{idx}] gagal sync log ke {mpath}", flush=True)

            if remote_results:
                remote_ok = sum(1 for ok, _ in remote_results.values() if ok)
                remote_total = len(remote_results)
                elapsed = time.monotonic() - t0
                tag = "[CKPT_SYNC_SUMMARY]" if remote_ok > 0 else "[CKPT_SYNC_WARN]"
                print(
                    f"{tag} step={step} best={best_step} remote_ok={remote_ok}/{remote_total} ({elapsed:.1f}s)",
                    flush=True,
                )

    return MultiMirrorCheckpointCallback()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint mirror CLI helper")
    parser.add_argument("--sync-dir", required=True)
    parser.add_argument("--dst-root", required=True)
    parser.add_argument("--best-step", type=int, default=None)
    parser.add_argument("--keep-limit", type=int, default=5)
    args = parser.parse_args()
    src = Path(args.sync_dir)
    dst = Path(args.dst_root)
    retained = copy_checkpoint_verified(
        src,
        dst,
        best_step=args.best_step,
        keep_limit=args.keep_limit,
    )
    print(f"path={dst / src.name} retained={retained}", flush=True)


if __name__ == "__main__":
    _cli()
