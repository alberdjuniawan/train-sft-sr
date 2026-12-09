"""Merge adapter LoRA terbaik ke model 16-bit penuh, simpan lokal, dan opsional push ke HF / rclone."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from .config import ContentExpertConfig, HARDWARE_PROFILES, resolve_hf_token, setup_cuda_and_precision
    from .model_setup import load_model_and_tokenizer
    from .rclone_sync import is_rclone_available, _remote_join, _run_rclone
    from .train import load_dotenv_if_present
except ImportError:
    from config import ContentExpertConfig, HARDWARE_PROFILES, resolve_hf_token, setup_cuda_and_precision
    from model_setup import load_model_and_tokenizer
    from rclone_sync import is_rclone_available, _remote_join, _run_rclone
    from train import load_dotenv_if_present


def main() -> None:
    load_dotenv_if_present(Path(__file__).resolve().parents[1])

    parser = argparse.ArgumentParser(description="Merge LoRA adapter menjadi model 16-bit")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    parser.add_argument("--push-repo", default=None, help="Opsional: repo_id HF tujuan")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--rclone-dest", default=None)
    parser.add_argument("--run-name", default="merged-model")
    args = parser.parse_args()

    import unsloth  # noqa: F401
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Merge 16-bit via Unsloth memerlukan GPU CUDA")

    cfg = ContentExpertConfig(profile=args.profile)
    use_bf16 = setup_cuda_and_precision(cfg.max_vram_gb)
    model, tokenizer = load_model_and_tokenizer(cfg, use_bf16, adapter_path=str(args.adapter))

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(out_dir), tokenizer, save_method="merged_16bit")
    print(f"Merged 16-bit model saved -> {out_dir}")

    if args.push_repo:
        from huggingface_hub import HfApi

        token = resolve_hf_token()
        if not token:
            raise RuntimeError("Login HF (`hf auth login`) atau HF_TOKEN diperlukan untuk push ke Hugging Face")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_repo,
            repo_type="model",
            commit_message=f"Upload merged 16-bit model ({args.run_name})",
        )
        print(f"Pushed merged model -> https://huggingface.co/{args.push_repo}")

    rclone_dest = (args.rclone_dest or os.environ.get("RCLONE_REMOTE_DEST") or "").strip()
    if rclone_dest and is_rclone_available():
        dst = _remote_join(rclone_dest, args.run_name, "merged_16bit")
        proc = _run_rclone(["copy", str(out_dir), dst, "--transfers", "8"], timeout_seconds=1200)
        if proc.returncode != 0:
            raise RuntimeError(f"rclone upload merged model gagal: {proc.stderr}")
        print(f"Synced merged model -> {dst}")


if __name__ == "__main__":
    main()
