"""Local E2E mock smoke test exercising real train.main(), real tokenizer, and mock GPU/rclone/W&B."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import data_pipeline
import mock_runtime
import rclone_sync
import train


def _cached_qwen35_id() -> str | None:
    hub = Path.home() / ".cache/huggingface/hub"
    for name, model_id in (
        ("models--aitf-ub-b2-2026--ub-sr-all-cpt", "aitf-ub-b2-2026/ub-sr-all-cpt"),
        ("models--Qwen--Qwen3.5-4B", "Qwen/Qwen3.5-4B"),
    ):
        if (hub / name).is_dir():
            return model_id
    return None


class LocalE2EMockSmokeTests(unittest.TestCase):
    def test_pretokenize_train_rclone_wandb_and_resume_with_real_prepared_rows(self):
        model_id = _cached_qwen35_id()
        if model_id is None:
            self.skipTest("Tokenizer Qwen3.5 belum ter-cache lokal.")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoTokenizer

        real_tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        real_prepared = REPO_ROOT / "data/prepared"
        if not (real_prepared / "manifest.json").is_file():
            self.skipTest("data/prepared belum ada.")

        # Extract a compact real slice (12 train + 6 val + 4 test) so the E2E runs in ~2 seconds.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            prep = base / "prepared"
            prep.mkdir()
            split_files = {}
            split_sha = {}
            for split, limit in (("train", 12), ("validation", 6), ("test", 4)):
                fname = f"{split}_conversations.jsonl.gz"
                src_gz = real_prepared / fname
                dst_gz = prep / fname
                rows = []
                with gzip.open(src_gz, "rt", encoding="utf-8") as fin:
                    for line in fin:
                        rows.append(line)
                        if len(rows) >= limit:
                            break
                with gzip.open(dst_gz, "wt", encoding="utf-8") as fout:
                    fout.writelines(rows)
                split_files[split] = fname
                split_sha[split] = data_pipeline.sha256_file(dst_gz)

            (prep / "manifest.json").write_text(
                json.dumps({"split_files": split_files, "split_sha256": split_sha}, indent=2),
                encoding="utf-8",
            )

            out_dir = base / "outputs"
            fake_drive = base / "fake_gdrive"
            fake_drive.mkdir()
            remote_dest = "gdrive:AITF_MOCK_SMOKE"

            def fake_rclone_runner(args, timeout_seconds=300, bwlimit=None):
                cmd = args[0]
                def map_remote(spec: str) -> Path:
                    _, rel = spec.split(":", 1)
                    return fake_drive / rel.lstrip("/")

                if cmd == "lsd":
                    p = map_remote(args[1]) if ":" in args[1] else Path(args[1])
                    if p.exists() or args[1].endswith(":"):
                        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                    return subprocess.CompletedProcess(args, 1, stdout="", stderr="not found")
                if cmd == "copy":
                    src = map_remote(args[1]) if ":" in args[1] else Path(args[1])
                    dst = map_remote(args[2]) if ":" in args[2] else Path(args[2])
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                if cmd == "copyto":
                    src = map_remote(args[1]) if ":" in args[1] else Path(args[1])
                    dst = map_remote(args[2]) if ":" in args[2] else Path(args[2])
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                if cmd == "lsjson":
                    p = map_remote(args[1])
                    items = []
                    if p.exists():
                        for fp in p.rglob("*"):
                            if fp.is_file():
                                items.append({
                                    "Path": fp.relative_to(p).as_posix(),
                                    "Size": fp.stat().st_size,
                                    "IsDir": False,
                                })
                    return subprocess.CompletedProcess(args, 0, stdout=json.dumps(items), stderr="")
                if cmd == "purge":
                    p = map_remote(args[1])
                    if p.exists():
                        shutil.rmtree(p)
                    return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            orig_which = shutil.which

            def fake_which(cmd):
                if cmd == "rclone":
                    return "/usr/bin/rclone"
                return orig_which(cmd)

            with (
                mock_runtime.patch_mock_runtime(
                    real_tok, ckpt_steps=(5, 10), best_step=5, include_wandb=True
                ) as (_, wandb_events),
                mock.patch.object(train, "load_dotenv_if_present", lambda *a, **k: None),
                mock.patch.object(train, "load_model_and_tokenizer", return_value=("mock-model", real_tok)),
                mock.patch.object(shutil, "which", side_effect=fake_which),
                mock.patch.object(rclone_sync, "_run_rclone", side_effect=fake_rclone_runner),
                mock.patch.dict(
                    os.environ,
                    {
                        "WANDB_API_KEY": "mock-key",
                        "WANDB_BASE_URL": "",
                        "WANDB_ENTITY": "",
                        "WANDB_PROJECT": "",
                        "HF_MIRROR_REPOS": "",
                        "HF_TOKEN": "",
                        "HUGGING_FACE_HUB_TOKEN": "",
                        "RCLONE_REMOTE_DEST": "",
                    },
                    clear=False,
                ),
            ):
                # 1. Pretokenize-only
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "train.py",
                        "--prepared-dir", str(prep),
                        "--output-dir", str(out_dir),
                        "--profile", "small_gpu",
                        "--smoke-test",
                        "--max-length", "12288",
                        "--pretokenize-only",
                    ],
                ):
                    train.main()

                self.assertEqual(len(wandb_events["inits"]), 0)
                cache_dirs = list((prep / "tokenized_cache").iterdir())
                self.assertEqual(len(cache_dirs), 1)
                self.assertTrue((cache_dirs[0] / "train/.complete").is_file())
                self.assertTrue((cache_dirs[0] / "eval/.complete").is_file())

                # 2. Fresh run (saves ckpt 5 & 10, syncs to rclone + W&B artifacts)
                run_name = "mock-e2e-run"
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "train.py",
                        "--prepared-dir", str(prep),
                        "--output-dir", str(out_dir),
                        "--profile", "small_gpu",
                        "--smoke-test",
                        "--run-name", run_name,
                        "--max-length", "12288",
                        "--skip-generation-eval",
                        "--rclone-dest", remote_dest,
                    ],
                ):
                    train.main()

                first_run_id = (out_dir / run_name / "wandb_run_id.txt").read_text(encoding="utf-8").strip()
                self.assertEqual(len(wandb_events["inits"]), 1)
                self.assertEqual(wandb_events["inits"][0]["id"], first_run_id)
                self.assertEqual(wandb_events["inits"][0]["project"], "aitf-sr5-sft-smoke")
                self.assertGreaterEqual(len(wandb_events["artifacts"]), 2)
                self.assertTrue((fake_drive / "AITF_MOCK_SMOKE" / run_name / "checkpoints/checkpoint-10/trainer_state.json").is_file())
                self.assertTrue((fake_drive / "AITF_MOCK_SMOKE" / run_name / "best_adapter/adapter_model.safetensors").is_file())

                # 3. Simulate total local wipe (new HPC node) and --resume from rclone + W&B
                shutil.rmtree(out_dir / run_name)
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "train.py",
                        "--prepared-dir", str(prep),
                        "--output-dir", str(out_dir),
                        "--profile", "small_gpu",
                        "--smoke-test",
                        "--run-name", run_name,
                        "--max-length", "12288",
                        "--skip-generation-eval",
                        "--rclone-dest", remote_dest,
                        "--resume",
                    ],
                ):
                    train.main()

                restored_run_id = (out_dir / run_name / "wandb_run_id.txt").read_text(encoding="utf-8").strip()
                self.assertEqual(restored_run_id, first_run_id)
                self.assertEqual(wandb_events["inits"][1]["id"], first_run_id)
                self.assertEqual(wandb_events["inits"][1]["resume"], "allow")
                self.assertTrue((out_dir / run_name / "checkpoints/checkpoint-10").is_dir())
                self.assertTrue((out_dir / run_name / "checkpoints/checkpoint-5").is_dir())


if __name__ == "__main__":
    unittest.main()
