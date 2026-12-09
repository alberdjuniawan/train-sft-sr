"""Upload/download dataset `prepared/` (atau raw sources) ke/dari Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from .config import resolve_hf_token
    from .data_pipeline import sha256_file
    from .train import load_dotenv_if_present
except ImportError:
    from config import resolve_hf_token
    from data_pipeline import sha256_file
    from train import load_dotenv_if_present

PREPARED_ARTIFACTS = (
    "train_conversations.jsonl.gz",
    "validation_conversations.jsonl.gz",
    "test_conversations.jsonl.gz",
    "split_assignments.jsonl.gz",
    "manifest.json",
    "token_count_report.json",
)


def upload_prepared(
    prepared_dir: Path,
    repo_id: str,
    path_in_repo: str = "prepared",
    private: bool = True,
    token: str | None = None,
) -> None:
    """Upload compressed prepared splits and manifest to a Hugging Face dataset repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=resolve_hf_token(token))
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    if not (prepared_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"manifest.json tidak ditemukan di {prepared_dir}")

    allow = [name for name in PREPARED_ARTIFACTS if (prepared_dir / name).is_file()]
    api.upload_folder(
        folder_path=str(prepared_dir),
        path_in_repo=path_in_repo.strip("/"),
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=allow,
        commit_message="Upload prepared grouped SFT splits",
    )
    print(f"Uploaded {len(allow)} files from {prepared_dir} -> hf://datasets/{repo_id}/{path_in_repo}")


def download_prepared(
    repo_id: str,
    output_dir: Path,
    path_in_repo: str = "prepared",
    revision: str = "main",
    token: str | None = None,
) -> dict:
    """Download prepared bundle from HF dataset repo and verify all split SHA-256 checksums."""
    from huggingface_hub import snapshot_download

    prefix = path_in_repo.strip("/")
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = output_dir.parent / f".hf-prepared-tmp-{os.getpid()}"
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[f"{prefix}/*" if prefix else "*"],
        local_dir=str(tmp_root),
        token=resolve_hf_token(token),
    )
    src_dir = tmp_root / prefix if prefix else tmp_root
    manifest_path = src_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json tidak ditemukan di {repo_id}/{prefix}")

    for item in src_dir.iterdir():
        if item.is_file():
            dst = output_dir / item.name
            item.replace(dst)

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest.get("split_sha256", {})
    split_files = manifest.get("split_files", {})
    for split, expected_sha in expected.items():
        fname = split_files.get(split, f"{split}_conversations.jsonl.gz")
        actual = sha256_file(output_dir / fname)
        if actual != expected_sha:
            raise ValueError(f"Checksum {fname} tidak cocok setelah download HF!")

    print(f"Downloaded & verified prepared dataset -> {output_dir}")
    return manifest


def main() -> None:
    load_dotenv_if_present(Path(__file__).resolve().parents[1])
    parser = argparse.ArgumentParser(description="Sinkronisasi dataset prepared ke/dari Hugging Face.")
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("upload", help="Upload prepared/ ke HF dataset repo")
    up.add_argument("--prepared-dir", type=Path, required=True)
    up.add_argument("--repo", required=True)
    up.add_argument("--path-in-repo", default="prepared")
    up.add_argument("--public", action="store_true")

    dl = sub.add_parser("download", help="Download prepared/ dari HF dataset repo & verifikasi checksum")
    dl.add_argument("--repo", required=True)
    dl.add_argument("--output-dir", type=Path, required=True)
    dl.add_argument("--path-in-repo", default="prepared")
    dl.add_argument("--revision", default="main")

    args = parser.parse_args()
    if args.command == "upload":
        upload_prepared(
            args.prepared_dir.expanduser().resolve(),
            args.repo,
            path_in_repo=args.path_in_repo,
            private=not args.public,
        )
    else:
        download_prepared(
            args.repo,
            args.output_dir.expanduser().resolve(),
            path_in_repo=args.path_in_repo,
            revision=args.revision,
        )


if __name__ == "__main__":
    main()
