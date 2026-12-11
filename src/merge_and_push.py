"""Merge adapter LoRA terbaik ke model 16-bit penuh, simpan lokal, dan opsional push ke HF / rclone."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from .config import ContentExpertConfig, HARDWARE_PROFILES, resolve_hf_token, setup_cuda_and_precision
    from .model_setup import ensure_chatml_eos_configs, load_model_and_tokenizer
    from .rclone_sync import is_rclone_available, _remote_join, _run_rclone
    from .train import load_dotenv_if_present
except ImportError:
    from config import ContentExpertConfig, HARDWARE_PROFILES, resolve_hf_token, setup_cuda_and_precision
    from model_setup import ensure_chatml_eos_configs, load_model_and_tokenizer
    from rclone_sync import is_rclone_available, _remote_join, _run_rclone
    from train import load_dotenv_if_present


def main() -> None:
    load_dotenv_if_present(Path(__file__).resolve().parents[1])

    parser = argparse.ArgumentParser(description="Merge LoRA adapter menjadi model 16-bit")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(HARDWARE_PROFILES), default="b300")
    parser.add_argument("--push-repo", default=None, help="Opsional: repo_id HF tujuan")
    parser.add_argument("--private", action="store_true", default=True)
    parser.add_argument("--public", action="store_true", help="Buat atau ubah repo HF tujuan menjadi public")
    parser.add_argument("--upload-only", action="store_true", help="Skip merge dan langsung upload --output-dir")
    parser.add_argument("--rclone-dest", default=None)
    parser.add_argument("--run-name", default="merged-model")
    args = parser.parse_args()

    out_dir = args.output_dir.expanduser().resolve()
    tokenizer = None
    if args.upload_only:
        if not (out_dir / "config.json").is_file():
            raise FileNotFoundError(f"Hasil merge lokal belum ditemukan di {out_dir}")
        ensure_chatml_eos_configs(out_dir)
    else:
        if not args.adapter:
            raise ValueError("--adapter wajib diisi kecuali memakai --upload-only")
        import unsloth  # noqa: F401
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Merge 16-bit via Unsloth memerlukan GPU CUDA")

        cfg = ContentExpertConfig(profile=args.profile)
        use_bf16 = setup_cuda_and_precision(cfg.max_vram_gb)
        model, tokenizer = load_model_and_tokenizer(cfg, use_bf16, adapter_path=str(args.adapter))

        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(out_dir), tokenizer, save_method="merged_16bit")
        eos_status = ensure_chatml_eos_configs(out_dir, tokenizer=tokenizer)
        print(f"Merged 16-bit model saved -> {out_dir} | eos_token_id={eos_status['eos_token_id']}")

    is_private = not args.public
    if args.push_repo:
        from huggingface_hub import HfApi

        token = resolve_hf_token()
        if not token:
            raise RuntimeError("Login HF (`hf auth login`) atau HF_TOKEN diperlukan untuk push ke Hugging Face")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_repo, repo_type="model", private=is_private, exist_ok=True)
        if args.public:
            try:
                api.update_repo_settings(repo_id=args.push_repo, private=False, repo_type="model")
            except Exception as exc:
                print(
                    f"[HF_VISIBILITY_WARN] Gagal mengubah {args.push_repo} menjadi public lewat API ({exc}). "
                    "Ubah ke Public manual via Settings repo di Hugging Face jika masih private.",
                    flush=True,
                )
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.push_repo,
            repo_type="model",
            ignore_patterns=[".ipynb_checkpoints", ".ipynb_checkpoints/**", "**/.ipynb_checkpoints/**"],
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
