"""SFT gabungan Tim 2 + Tim 5 untuk HPC B300 dan multi-profil GPU (termasuk smoke GPU kecil)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import uuid
from pathlib import Path

try:
    from .checkpoint_mirrors import (
        hf_restore_wandb_run_id,
        make_mirror_callback,
        stage_latest_checkpoint,
        sync_file_with_timeout,
    )
    from .config import (
        ContentExpertConfig,
        HARDWARE_PROFILES,
        configure_wandb_env,
        resolve_hf_token,
        setup_cuda_and_precision,
    )
    from .data_pipeline import balanced_by_task, read_jsonl, sha256_file
    from .model_setup import load_model_and_tokenizer
    from .rclone_sync import (
        PeriodicRcloneLogSync,
        rclone_check_remote,
        rclone_restore_wandb_run_id,
    )
except ImportError:
    from checkpoint_mirrors import (
        hf_restore_wandb_run_id,
        make_mirror_callback,
        stage_latest_checkpoint,
        sync_file_with_timeout,
    )
    from config import (
        ContentExpertConfig,
        HARDWARE_PROFILES,
        configure_wandb_env,
        resolve_hf_token,
        setup_cuda_and_precision,
    )
    from data_pipeline import balanced_by_task, read_jsonl, sha256_file
    from model_setup import load_model_and_tokenizer
    from rclone_sync import (
        PeriodicRcloneLogSync,
        rclone_check_remote,
        rclone_restore_wandb_run_id,
    )


def load_dotenv_if_present(repo_root: Path) -> None:
    """Load `.env` variables without overwriting already exported environment variables."""
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _supports_batched_tokenizer(tokenizer) -> bool:
    return callable(tokenizer) and hasattr(tokenizer, "batch_encode_plus")


def _batch_token_lengths(
    tokenizer,
    message_lists: list[list[dict]],
    template: str | None,
    enable_thinking: bool | None,
) -> list[int]:
    if not message_lists:
        return []
    kwargs = {"tokenize": False, "add_generation_prompt": False}
    if template is not None:
        kwargs["chat_template"] = template
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking

    if _supports_batched_tokenizer(tokenizer):
        texts = [tokenizer.apply_chat_template(msgs, **kwargs) for msgs in message_lists]
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        return [len(ids) for ids in encoded]

    kwargs["tokenize"] = True
    lengths = []
    for msgs in message_lists:
        out = tokenizer.apply_chat_template(msgs, **kwargs)
        ids = out["input_ids"] if hasattr(out, "keys") else out
        lengths.append(len(ids))
    return lengths


def _pin_nothink_chat_template(tokenizer) -> tuple[str | None, bool]:
    """Use TRL's matching no-think Qwen3.5 template during tokenization so Unsloth batches all rows."""
    orig_template = getattr(tokenizer, "chat_template", None)
    try:
        from trl import chat_template_utils as ctu
    except Exception:
        return orig_template, False

    think_tmpl = getattr(ctu, "qwen3_5_think_chat_template", None)
    nothink_tmpl = getattr(ctu, "qwen3_5_nothink_chat_template", None)
    nothink_train_tmpl = getattr(ctu, "qwen3_5_nothink_training_chat_template", None)
    if orig_template and think_tmpl and nothink_tmpl and orig_template == think_tmpl:
        tokenizer.chat_template = nothink_tmpl
        return orig_template, True
    if orig_template and orig_template in (nothink_tmpl, nothink_train_tmpl):
        return orig_template, True
    return orig_template, False


def _require_training_template(tokenizer) -> str:
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers

    training_template = get_training_chat_template(tokenizer)
    active = training_template or tokenizer.chat_template
    if not has_generation_markers(active):
        raise ValueError("Template tokenizer tidak mendukung assistant-only mask TRL")
    return active


def iter_conversation_examples(
    rows: list[dict],
    tokenizer,
    max_length: int,
    filter_overlong: bool = False,
    include_thinking_kwargs: bool = True,
    batch_size: int = 256,
):
    """Emit one full conversation (`messages`) per row for single-pass multi-turn SFT."""
    active_template = _require_training_template(tokenizer)
    enable_thinking = False if include_thinking_kwargs else None

    count = 0
    longest = 0
    skipped_overlong = 0

    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset : offset + batch_size]
        message_lists = [row["messages"] for row in chunk]
        lengths = _batch_token_lengths(tokenizer, message_lists, active_template, enable_thinking)
        for row, messages, length in zip(chunk, message_lists, lengths):
            if length > max_length:
                if filter_overlong:
                    skipped_overlong += 1
                    continue
                raise ValueError(
                    f"Record {row.get('sample_id')} memiliki {length} token > {max_length}; jangan potong diam-diam"
                )
            longest = max(longest, length)
            count += 1
            example = {"messages": messages}
            if include_thinking_kwargs:
                example["chat_template_kwargs"] = {"enable_thinking": False}
            yield example

    if not count:
        raise ValueError("Tidak ada target assistant")

    print(
        f"Percakapan: {len(rows)} | valid: {count} | "
        f"token maksimum: {longest} | dilewati (>max_length): {skipped_overlong}"
    )


def make_conversation_examples(
    rows: list[dict],
    tokenizer,
    max_length: int,
    filter_overlong: bool = False,
    include_thinking_kwargs: bool = True,
) -> list[dict]:
    return list(
        iter_conversation_examples(
            rows,
            tokenizer,
            max_length,
            filter_overlong=filter_overlong,
            include_thinking_kwargs=include_thinking_kwargs,
        )
    )


def iter_examples(
    rows: list[dict],
    tokenizer,
    max_length: int,
    skip_synthetic_initial: bool = True,
    filter_overlong: bool = False,
    include_thinking_kwargs: bool = True,
    batch_size: int = 256,
):
    """Expand each assistant turn into a prompt/completion example for TRL assistant-only loss."""
    active_template = _require_training_template(tokenizer)
    enable_thinking = False if include_thinking_kwargs else None

    count = 0
    longest = 0
    skipped_overlong = 0

    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset : offset + batch_size]
        audited_list = []
        chunk_meta = []
        for row in chunk:
            messages = row["messages"]
            meta = row.get("metadata", {})
            long_window = bool(meta.get("long_context_window"))
            long_full = bool(meta.get("long_context_generation")) and not long_window
            audited_list.append(messages[:21] if long_full else messages)
            chunk_meta.append((row, messages, long_window, long_full))

        audited_lengths = _batch_token_lengths(tokenizer, audited_list, active_template, enable_thinking)

        kept_rows = []
        compact_convs = []
        for (row, messages, long_window, long_full), length in zip(chunk_meta, audited_lengths):
            if length > max_length:
                if filter_overlong:
                    skipped_overlong += 1
                    continue
                raise ValueError(
                    f"Record {row.get('sample_id')} memiliki {length} token > {max_length}; jangan potong diam-diam"
                )
            longest = max(longest, length)

            compact_indices = {}
            if long_full:
                for i, message in enumerate(messages):
                    if message["role"] != "assistant" or i <= 20:
                        continue
                    current_user = messages[i - 1]
                    if not current_user["content"].startswith("[KONTEKS LAMA]\n"):
                        raise ValueError(
                            f"Turn panjang {i // 2} tidak memuat konteks inline: {row.get('sample_id')}"
                        )
                    compact_indices[i] = len(compact_convs)
                    compact_convs.append([messages[0], current_user, message])
            kept_rows.append((row, messages, long_window, long_full, compact_indices))

        compact_lengths = _batch_token_lengths(tokenizer, compact_convs, active_template, enable_thinking)

        for row, messages, long_window, long_full, compact_indices in kept_rows:
            for i, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue

                if long_window and i != len(messages) - 1:
                    continue

                prompt = messages[:i]
                if long_full and i > 20:
                    current_user = messages[i - 1]
                    prompt = [messages[0], current_user]
                    compact_len = compact_lengths[compact_indices[i]]
                    if compact_len > max_length:
                        if filter_overlong:
                            skipped_overlong += 1
                            break
                        raise ValueError(
                            f"Konteks inline {row.get('sample_id')} turn {i // 2} "
                            f"memiliki {compact_len} token > {max_length}"
                        )

                if (
                    i == 2
                    and skip_synthetic_initial
                    and row.get("_mix", {}).get("origin") == "synthetic"
                    and row["_mix"].get("source_first_assistant_matches")
                ):
                    continue

                count += 1
                example = {
                    "prompt": prompt,
                    "completion": [message],
                }
                if include_thinking_kwargs:
                    example["chat_template_kwargs"] = {"enable_thinking": False}
                yield example

    if not count:
        raise ValueError("Tidak ada target assistant")

    print(
        f"Percakapan: {len(rows)} | target assistant: {count} | "
        f"token maksimum: {longest} | dilewati (>max_length): {skipped_overlong}"
    )


def make_examples(
    rows: list[dict],
    tokenizer,
    max_length: int,
    skip_synthetic_initial: bool = True,
    filter_overlong: bool = False,
    include_thinking_kwargs: bool = True,
) -> list[dict]:
    return list(
        iter_examples(
            rows,
            tokenizer,
            max_length,
            skip_synthetic_initial=skip_synthetic_initial,
            filter_overlong=filter_overlong,
            include_thinking_kwargs=include_thinking_kwargs,
        )
    )


def make_arrow_dataset(
    rows: list[dict],
    tokenizer,
    max_length: int,
    skip_synthetic_initial: bool,
    cache_dir: Path,
    filter_overlong: bool = False,
    include_thinking_kwargs: bool = True,
    expand_turns: bool = False,
):
    from datasets import Dataset

    cache_dir.mkdir(parents=True, exist_ok=True)
    generator = (
        (
            lambda: iter_examples(
                rows,
                tokenizer,
                max_length,
                skip_synthetic_initial=skip_synthetic_initial,
                filter_overlong=filter_overlong,
                include_thinking_kwargs=include_thinking_kwargs,
            )
        )
        if expand_turns
        else (
            lambda: iter_conversation_examples(
                rows,
                tokenizer,
                max_length,
                filter_overlong=filter_overlong,
                include_thinking_kwargs=include_thinking_kwargs,
            )
        )
    )
    return Dataset.from_generator(
        generator,
        cache_dir=str(cache_dir),
        keep_in_memory=False,
        fingerprint=uuid.uuid4().hex,
    )


def cached_trainer_class(base_class, cache_root: Path, cache_key: str, shard_size: int = 25_000):
    from datasets import concatenate_datasets, load_from_disk

    class CachedSFTTrainer(base_class):
        def _prepare_dataset(self, dataset, processing_class, args, packing, formatting_func, dataset_name):
            directory = Path(cache_root) / cache_key / dataset_name
            directory.mkdir(parents=True, exist_ok=True)
            shards = []
            for start in range(0, len(dataset), shard_size):
                stop = min(start + shard_size, len(dataset))
                target = directory / f"{start:09d}-{stop:09d}"
                if (target / "state.json").is_file():
                    part = load_from_disk(str(target))
                    print(f"Reusing tokenized shard {dataset_name} {start}:{stop}", flush=True)
                else:
                    print(f"Tokenizing shard {dataset_name} {start}:{stop}", flush=True)
                    raw = dataset.select(range(start, stop))
                    part = super()._prepare_dataset(raw, processing_class, args, packing, formatting_func, dataset_name)
                    temporary = directory / f".{target.name}-{uuid.uuid4().hex}"
                    try:
                        part.save_to_disk(str(temporary))
                        os.rename(temporary, target)
                    finally:
                        if temporary.exists():
                            shutil.rmtree(temporary)
                shards.append(part)
            if not shards:
                raise ValueError(f"Empty dataset: {dataset_name}")
            combined = concatenate_datasets(shards)
            (directory / ".complete").write_text(
                json.dumps({"total_examples": len(combined), "shards": len(shards)}) + "\n",
                encoding="utf-8",
            )
            return combined

    return CachedSFTTrainer


def is_cache_complete(directory: Path) -> int | None:
    """Return total cached examples if all shards and `.complete` marker are valid, else None."""
    marker = directory / ".complete"
    if not marker.is_file():
        return None
    try:
        expected_total = json.loads(marker.read_text(encoding="utf-8")).get("total_examples")
        actual_total = cached_dataset_length(directory)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return actual_total if actual_total == expected_total else None


def cached_dataset_length(directory: Path) -> int:
    if not directory.is_dir():
        raise ValueError(f"Tokenized cache tidak ditemukan: {directory}")
    shards = sorted(
        (path for path in directory.iterdir() if path.is_dir() and path.name[0].isdigit()),
        key=lambda path: int(path.name.split("-", 1)[0]),
    )
    if not shards:
        raise ValueError(f"Tokenized cache kosong: {directory}")

    expected_start = 0
    for shard in shards:
        start_text, stop_text = shard.name.split("-", 1)
        start, stop = int(start_text), int(stop_text)
        if start != expected_start or stop <= start:
            raise ValueError(f"Urutan shard cache terputus: {shard}")
        if not (shard / "state.json").is_file() or not list(shard.glob("*.arrow")):
            raise ValueError(f"Shard cache belum lengkap: {shard}")
        expected_start = stop
    return expected_start


def compute_cache_identity(
    *,
    expected_hashes: dict,
    cfg: ContentExpertConfig,
    chat_template: str,
    train_limit: int | None,
    validation_limit: int | None,
    source_sha256: str,
    expand_turns: bool = False,
) -> tuple[dict, str]:
    identity = {
        "split_sha256": expected_hashes,
        "model": cfg.model_id,
        "tokenizer_template": chat_template,
        "max_length": cfg.max_seq_length,
        "seed": cfg.seed,
        "validation_seed": cfg.validation_seed,
        "train_limit": train_limit,
        "validation_limit": validation_limit,
        "skip_synthetic_initial": cfg.skip_synthetic_initial,
        "expand_turns": expand_turns,
        "source_sha256": source_sha256,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("trl", "transformers", "datasets", "unsloth")
        },
    }
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity, cache_key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unsloth SFT B300 & multi-GPU runner")
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--pretokenize-only", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--micro-bs", type=int, default=None)
    parser.add_argument("--grad-acc", type=int, default=None)
    parser.add_argument("--eval-bs", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument("--optim", default=None)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--dataset-num-proc", type=int, default=None)
    parser.add_argument("--dataloader-num-workers", type=int, default=None)
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-validation-records", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-generation-eval", action="store_true")
    parser.add_argument("--final-weights", action="store_true")
    parser.add_argument("--smoke-filter-overlong", action="store_true")
    parser.add_argument("--expand-turns", action="store_true")
    parser.add_argument("--allow-torch-attention", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache-source-sha256", default=None)
    parser.add_argument("--local-ckpt-dir", default=None)
    parser.add_argument("--rclone-dest", default=None)
    parser.add_argument("--rclone-bwlimit", default=None)
    parser.add_argument("--rclone-log-interval", type=int, default=180)
    parser.add_argument("--hf-mirror-repos", nargs="*", default=[])
    parser.add_argument("--drive-mirror-dirs", nargs="*", default=[])
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--log-mirror-paths", nargs="*", default=[])
    return parser


def resolve_hf_mirror_repos(cli_repos: list[str] | None) -> list[str]:
    """Resolve HF checkpoint mirror repos from CLI args or HF_MIRROR_REPOS env var."""
    repos = [repo.strip() for repo in (cli_repos or []) if repo.strip()]
    if repos:
        return repos
    return [repo.strip() for repo in os.environ.get("HF_MIRROR_REPOS", "").split() if repo.strip()]


def log_validation_generation(generation: dict, samples_path: Path, wandb_mod: object, flatten_fn) -> None:
    """Log flattened validation generation metrics and saved prediction samples table to W&B."""
    try:
        from .evaluate import build_prediction_wandb_table
    except ImportError:
        from evaluate import build_prediction_wandb_table

    flat = {"validation_generation/" + k: v for k, v in flatten_fn(generation).items()}
    if flat:
        wandb_mod.log(flat)
    table = build_prediction_wandb_table(samples_path, wandb_mod)
    if table is not None:
        wandb_mod.log({"validation_generation/samples": table})


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv_if_present(repo_root)

    args = build_parser().parse_args()
    if args.smoke_filter_overlong and not args.smoke_test:
        raise ValueError("--smoke-filter-overlong hanya boleh dipakai bersama --smoke-test")

    cfg = ContentExpertConfig(profile=args.profile, smoke_test=args.smoke_test)
    configure_wandb_env(cfg, cli_project=args.wandb_project, cli_entity=args.wandb_entity)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Unsloth must load before transformers, trl, and peft.
    import unsloth  # noqa: F401
    import torch
    import wandb
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers.trainer_utils import get_last_checkpoint

    if args.model:
        cfg.model_id = args.model
    if args.seed is not None:
        cfg.seed = args.seed
    if args.max_length:
        cfg.max_seq_length = args.max_length
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.learning_rate is not None:
        cfg.lr = args.learning_rate
    if args.lora_r is not None:
        cfg.lora_r = args.lora_r
    if args.lora_alpha is not None:
        cfg.lora_alpha = args.lora_alpha
    elif args.lora_r is not None:
        cfg.lora_alpha = args.lora_r * 2
    if args.micro_bs is not None:
        cfg.micro_bs = args.micro_bs
    if args.grad_acc is not None:
        cfg.grad_acc = args.grad_acc
    if args.eval_bs is not None:
        cfg.eval_bs = args.eval_bs
    if args.eval_steps is not None:
        cfg.eval_save_steps = args.eval_steps
    if args.save_total_limit is not None:
        cfg.save_total_limit = args.save_total_limit
    if args.optim:
        cfg.optim = args.optim
    if args.no_gradient_checkpointing:
        cfg.use_gradient_checkpointing = False
    if args.dataset_num_proc is not None:
        cfg.dataset_num_proc = args.dataset_num_proc
    if args.dataloader_num_workers is not None:
        cfg.dataloader_num_workers = args.dataloader_num_workers
    if args.run_name:
        cfg.run_name = args.run_name

    cfg.base_work_dir = str(Path(args.output_dir).expanduser().resolve())
    cfg.ensure_dirs(final_weights=args.final_weights)

    if not torch.cuda.is_available():
        raise RuntimeError("Training memerlukan GPU CUDA")

    use_bf16 = setup_cuda_and_precision(cfg.max_vram_gb)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[GPU] {gpu_name} ({gpu_vram_gb:.1f} GB) | profile={cfg.profile} | bf16={use_bf16}")

    if cfg.require_bf16 and not use_bf16:
        raise RuntimeError(f"Profil {cfg.profile} memerlukan GPU BF16 (>= SM 8.0), terdeteksi {gpu_name}")
    if not use_bf16:
        print("[PRECISION] Menggunakan FP16 fallback (GPU tanpa BF16 native)")

    fla_available = True
    try:
        import fla  # noqa: F401
    except ImportError as exc:
        fla_available = False
        if cfg.require_fla and not args.allow_torch_attention:
            raise RuntimeError("flash-linear-attention (fla) belum tersedia") from exc
        print(f"[WARN] flash-linear-attention tidak tersedia ({exc}); lanjut mode fallback")

    prepared = Path(args.prepared_dir).expanduser().resolve()
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    expected_hashes = manifest.get("split_sha256")
    if not expected_hashes:
        raise ValueError("Manifest tidak memuat checksum split; buat ulang data prepared")

    for name in ("train", "validation", "test"):
        filename = manifest.get("split_files", {}).get(name, f"{name}_conversations.jsonl.gz")
        if sha256_file(prepared / filename) != expected_hashes.get(name):
            raise ValueError(f"Checksum split {name} berubah; hentikan training")

    split_files = manifest.get("split_files", {})
    train_limit = args.max_train_records or (16 if args.smoke_test else None)
    validation_limit = args.max_validation_records or (8 if args.smoke_test else cfg.validation_records)

    model, tokenizer = load_model_and_tokenizer(cfg, use_bf16=use_bf16)

    if fla_available:
        import inspect
        from transformers.models.qwen3_5 import modeling_qwen3_5

        linear_dispatch = modeling_qwen3_5.torch_chunk_gated_delta_rule
        closure = inspect.getclosurevars(linear_dispatch).nonlocals
        implementation = closure.get("implementation")
        implementation_module = getattr(implementation, "__module__", "")
        if not closure.get("is_new_implementation") or not implementation_module.startswith(("fla.", "unsloth")):
            if cfg.require_fla and not args.allow_torch_attention:
                raise RuntimeError(f"FLA dispatch belum terverifikasi: {implementation_module!r}")
            print(f"[WARN] FLA dispatch non-standar ({implementation_module!r}); lanjut mode fallback")
        else:
            print("FLA dispatch:", implementation_module)

    orig_chat_template, nothink_pinned = _pin_nothink_chat_template(tokenizer)
    try:
        source_sha256 = args.cache_source_sha256 or sha256_file(Path(__file__))
        _, cache_key = compute_cache_identity(
            expected_hashes=expected_hashes,
            cfg=cfg,
            chat_template=tokenizer.chat_template,
            train_limit=train_limit,
            validation_limit=validation_limit,
            source_sha256=source_sha256,
            expand_turns=args.expand_turns,
        )
        cache_root = prepared / "tokenized_cache"
        cache_dir = cache_root / cache_key
        arrow_tmp_root = prepared / ".arrow_build"

        val_rows: list[dict] = []
        train_cached_count = is_cache_complete(cache_dir / "train")
        val_cached_count = is_cache_complete(cache_dir / "eval")
        if train_cached_count is not None and val_cached_count is not None:
            placeholder_messages = [
                {"role": "user", "content": "cached dataset placeholder"},
                {"role": "assistant", "content": "cached dataset placeholder"},
            ]
            train_ds = Dataset.from_dict({"messages": [placeholder_messages] * train_cached_count})
            val_ds = Dataset.from_dict({"messages": [placeholder_messages] * val_cached_count})
            print(
                f"Reuse cache terverifikasi: train={train_cached_count}, eval={val_cached_count}; "
                "skip pembacaan ulang JSONL & tokenisasi.",
                flush=True,
            )
        elif args.resume and (cache_dir / "train").is_dir() and (cache_dir / "eval").is_dir():
            train_count = cached_dataset_length(cache_dir / "train")
            val_count = cached_dataset_length(cache_dir / "eval")
            placeholder_messages = [
                {"role": "user", "content": "cached dataset placeholder"},
                {"role": "assistant", "content": "cached dataset placeholder"},
            ]
            train_ds = Dataset.from_dict({"messages": [placeholder_messages] * train_count})
            val_ds = Dataset.from_dict({"messages": [placeholder_messages] * val_count})
            print(f"Resume cache: train={train_count}, eval={val_count}; tidak membuat split/tokenisasi ulang.", flush=True)
        else:
            train_rows = read_jsonl(prepared / split_files.get("train", "train_conversations.jsonl.gz"))
            val_rows = read_jsonl(prepared / split_files.get("validation", "validation_conversations.jsonl.gz"))
            train_rng = random.Random(cfg.seed)
            validation_rng = random.Random(cfg.validation_seed)
            train_rng.shuffle(train_rows)
            validation_rng.shuffle(val_rows)
            if train_limit:
                train_rows = balanced_by_task(train_rows, train_limit)
            val_rows = balanced_by_task(val_rows, validation_limit)

            filter_overlong = bool(args.smoke_filter_overlong or args.smoke_test)
            train_ds = make_arrow_dataset(
                train_rows,
                tokenizer,
                cfg.max_seq_length,
                cfg.skip_synthetic_initial,
                arrow_tmp_root / uuid.uuid4().hex,
                filter_overlong=filter_overlong,
                include_thinking_kwargs=not nothink_pinned,
                expand_turns=args.expand_turns,
            )
            val_ds = make_arrow_dataset(
                val_rows,
                tokenizer,
                cfg.max_seq_length,
                cfg.skip_synthetic_initial,
                arrow_tmp_root / uuid.uuid4().hex,
                filter_overlong=filter_overlong,
                include_thinking_kwargs=not nothink_pinned,
                expand_turns=args.expand_turns,
            )
            print(f"Train targets: {len(train_ds)} | validation targets: {len(val_ds)}")
            del train_rows
            gc.collect()

        if not val_rows and not args.skip_generation_eval and not args.pretokenize_only:
            val_rows = read_jsonl(prepared / split_files.get("validation", "validation_conversations.jsonl.gz"))
            validation_rng = random.Random(cfg.validation_seed)
            validation_rng.shuffle(val_rows)
            val_rows = balanced_by_task(val_rows, validation_limit)

        rclone_dest = (args.rclone_dest or os.environ.get("RCLONE_REMOTE_DEST") or "").strip() or None
        if rclone_dest:
            ok_rc, rc_msg = rclone_check_remote(rclone_dest)
            print(f"[RCLONE] {rc_msg}", flush=True)
            if not ok_rc:
                print("[RCLONE_WARN] Remote belum bisa diakses; sync rclone mungkin gagal sampai konfigurasi selesai.", flush=True)
        else:
            print("[RCLONE_SKIP] RCLONE_REMOTE_DEST belum diset; checkpoint hanya disimpan lokal.", flush=True)

        trainer_ckpt_dir = (
            Path(args.local_ckpt_dir).expanduser().resolve()
            if args.local_ckpt_dir
            else Path(cfg.ckpt_dir)
        )
        trainer_ckpt_dir.mkdir(parents=True, exist_ok=True)
        drive_mirror_roots = []
        for candidate in [Path(cfg.ckpt_dir), *(Path(d).expanduser().resolve() for d in args.drive_mirror_dirs)]:
            if candidate != trainer_ckpt_dir and candidate not in drive_mirror_roots:
                drive_mirror_roots.append(candidate)

        Trainer = cached_trainer_class(SFTTrainer, cache_root, cache_key)
        trainer = Trainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            args=SFTConfig(
                output_dir=str(trainer_ckpt_dir),
                run_name=cfg.run_name,
                assistant_only_loss=True,
                completion_only_loss=bool(args.expand_turns),
                max_length=cfg.max_seq_length,
                dataset_num_proc=cfg.dataset_num_proc,
                dataloader_num_workers=cfg.dataloader_num_workers,
                dataloader_pin_memory=cfg.dataloader_pin_memory,
                packing=False,
                num_train_epochs=cfg.epochs,
                max_steps=cfg.max_steps,
                per_device_train_batch_size=cfg.micro_bs,
                per_device_eval_batch_size=cfg.eval_bs,
                gradient_accumulation_steps=cfg.grad_acc,
                learning_rate=cfg.lr,
                lr_scheduler_type="cosine_with_min_lr",
                lr_scheduler_kwargs={"min_lr_rate": cfg.min_lr_rate},
                warmup_ratio=cfg.warmup_ratio,
                optim=cfg.optim,
                weight_decay=0.01,
                max_grad_norm=1.0,
                neftune_noise_alpha=cfg.neftune_noise_alpha,
                bf16=use_bf16,
                fp16=not use_bf16,
                logging_steps=cfg.logging_steps,
                eval_strategy="steps",
                eval_steps=cfg.eval_save_steps,
                save_strategy="steps",
                save_steps=cfg.eval_save_steps,
                save_total_limit=cfg.save_total_limit,
                load_best_model_at_end=not args.final_weights,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                report_to="none" if args.pretokenize_only else "wandb",
                seed=cfg.seed,
                data_seed=cfg.seed,
            ),
        )
    finally:
        if orig_chat_template is not None:
            tokenizer.chat_template = orig_chat_template

    shutil.rmtree(arrow_tmp_root, ignore_errors=True)

    batch = trainer.data_collator([trainer.train_dataset[0]])
    if "labels" not in batch or not (batch["labels"] == -100).any() or not (batch["labels"] != -100).any():
        raise RuntimeError("TRL tidak menghasilkan assistant/completion mask yang valid")

    if args.pretokenize_only:
        train_len = cached_dataset_length(cache_dir / "train")
        eval_len = cached_dataset_length(cache_dir / "eval")
        meta_out = {
            "cache_key": cache_key,
            "cache_dir": str(cache_dir),
            "train_targets": train_len,
            "eval_targets": eval_len,
            "profile": cfg.profile,
            "model_id": cfg.model_id,
            "max_seq_length": cfg.max_seq_length,
            "source_sha256": source_sha256,
        }
        (cache_dir / "cache_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta_out, indent=2))
        return

    hf_mirror_repos = resolve_hf_mirror_repos(args.hf_mirror_repos)
    if args.resume:
        if rclone_dest:
            rclone_restore_wandb_run_id(rclone_dest, cfg.run_name, Path(cfg.work_dir))
        if hf_mirror_repos:
            hf_restore_wandb_run_id(hf_mirror_repos, cfg.run_name, Path(cfg.work_dir))

    run_id_path = Path(cfg.work_dir) / "wandb_run_id.txt"
    has_existing_ckpts = any(trainer_ckpt_dir.glob("checkpoint-*")) or (Path(cfg.work_dir) / "validation_metrics.json").is_file()
    if run_id_path.exists() and not args.resume:
        if has_existing_ckpts:
            raise ValueError("Output run sudah ada; pilih --run-name baru atau gunakan --resume")
        print(
            "[WARN] wandb_run_id.txt lama ditemukan tanpa checkpoint; membuat run_id baru untuk percobaan ulang.",
            flush=True,
        )
        run_id_path.unlink()
    run_id = run_id_path.read_text(encoding="utf-8").strip() if run_id_path.exists() else uuid.uuid4().hex[:12]
    run_id_path.write_text(run_id, encoding="utf-8")

    os.environ.pop("WANDB_SERVICE", None)
    os.environ.setdefault("WANDB_DATA_DIR", str(Path(cfg.work_dir) / "wandb_staging"))
    os.environ.setdefault("WANDB_CACHE_DIR", str(Path(cfg.work_dir) / "wandb_cache"))
    Path(os.environ["WANDB_DATA_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["WANDB_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    wandb.init(
        entity=cfg.wandb_entity,
        project=cfg.wandb_project,
        name=cfg.run_name,
        id=run_id,
        resume="allow",
        dir=cfg.work_dir,
        config={
            "profile": cfg.profile,
            "gpu": gpu_name,
            "model": cfg.model_id,
            "prepared_dir": str(prepared),
            "cache_key": cache_key,
            "max_length": cfg.max_seq_length,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "learning_rate": cfg.lr,
            "micro_bs": cfg.micro_bs,
            "grad_acc": cfg.grad_acc,
            "effective_batch_size": cfg.micro_bs * cfg.grad_acc,
            "optim": cfg.optim,
            "bf16": use_bf16,
            "epochs": cfg.epochs,
            "assistant_only_loss": True,
            "completion_only_loss": True,
            "neftune_noise_alpha": cfg.neftune_noise_alpha,
        },
    )
    resolved_entity = getattr(getattr(wandb, "run", None), "entity", None) or cfg.wandb_entity
    if resolved_entity:
        os.environ["WANDB_ENTITY"] = resolved_entity

    enable_wandb_ckpt = cfg.enable_wandb_ckpt_artifact
    log_file = Path(args.log_file).expanduser().resolve() if args.log_file else None
    trainer.add_callback(
        make_mirror_callback(
            run_name=cfg.run_name,
            drive_roots=drive_mirror_roots,
            hf_repos=hf_mirror_repos,
            rclone_dest=rclone_dest,
            rclone_bwlimit=args.rclone_bwlimit,
            work_dir=Path(cfg.work_dir),
            keep_limit=cfg.save_total_limit,
            enable_wandb_artifact=enable_wandb_ckpt,
            log_file=log_file,
            log_mirror_paths=[Path(p) for p in args.log_mirror_paths],
        )
    )

    last = None
    if args.resume:
        staged = stage_latest_checkpoint(
            local_root=trainer_ckpt_dir,
            drive_roots=drive_mirror_roots,
            hf_repos=hf_mirror_repos,
            rclone_dest=rclone_dest,
            run_name=cfg.run_name,
            wandb_info=(resolved_entity, cfg.wandb_project, run_id)
            if enable_wandb_ckpt and resolved_entity
            else None,
            keep_limit=cfg.save_total_limit,
        )
        last = str(staged) if staged else get_last_checkpoint(str(trainer_ckpt_dir))
        if not last:
            raise ValueError("--resume diminta tetapi checkpoint tidak ditemukan di lokal maupun mirror")

    periodic_sync = PeriodicRcloneLogSync(
        work_dir=Path(cfg.work_dir),
        remote_dest=rclone_dest or "",
        run_name=cfg.run_name,
        log_file=log_file,
        interval_seconds=args.rclone_log_interval,
        bwlimit=args.rclone_bwlimit,
    )
    periodic_sync.start()

    training_completed = False
    try:
        result = trainer.train(resume_from_checkpoint=last)
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3
        print(f"Training selesai: {result.metrics} | peak VRAM: {peak_vram_gb:.2f} GB")

        metrics = trainer.evaluate()
        adapter_dir = Path(cfg.work_dir) / ("final_adapter" if args.final_weights else "best_adapter")
        adapter_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

        Path(cfg.work_dir, "trainer_log_history.json").write_text(
            json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
        )

        try:
            from .evaluate import evaluate_generation, flatten_metrics
        except ImportError:
            from evaluate import evaluate_generation, flatten_metrics

        generation = {}
        val_pred_path = Path(cfg.work_dir) / "validation_generation_samples.jsonl"
        if not args.skip_generation_eval:
            if val_pred_path.exists():
                val_pred_path.unlink()
            generation = evaluate_generation(
                model,
                tokenizer,
                val_rows,
                cfg.max_seq_length,
                limit=20 if not args.smoke_test else 4,
                predictions_path=val_pred_path,
            )
            log_validation_generation(generation, val_pred_path, wandb, flatten_metrics)

        Path(cfg.work_dir, "validation_metrics.json").write_text(
            json.dumps({
                "eval_loss": metrics.get("eval_loss"),
                "profile": cfg.profile,
                "learning_rate": cfg.lr,
                "lora_r": cfg.lora_r,
                "lora_alpha": cfg.lora_alpha,
                "max_steps": cfg.max_steps,
                "global_step": trainer.state.global_step,
                "max_seq_length": cfg.max_seq_length,
                "evaluation_weights": "final" if args.final_weights else "best_checkpoint",
                "peak_vram_gb": peak_vram_gb,
                **({"generation_samples_file": val_pred_path.name} if val_pred_path.is_file() else {}),
                **generation,
            }, indent=2),
            encoding="utf-8",
        )

        hf_token = resolve_hf_token()
        if hf_mirror_repos and hf_token:
            from huggingface_hub import HfApi

            api = HfApi(token=hf_token)
            for repo_id in hf_mirror_repos:
                try:
                    api.upload_folder(
                        folder_path=str(adapter_dir),
                        path_in_repo=f"runs/{cfg.run_name}/{adapter_dir.name}",
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message=f"Upload final {adapter_dir.name}",
                    )
                except Exception as exc:
                    print(f"[FINAL_HF_WARN] {repo_id}: {exc}", flush=True)

        if log_file and args.log_mirror_paths:
            for mpath in args.log_mirror_paths:
                sync_file_with_timeout(log_file, Path(mpath), timeout_seconds=45)

        training_completed = True
    finally:
        periodic_sync.stop_and_flush(include_adapters=training_completed)
        wandb.finish()


if __name__ == "__main__":
    main()
