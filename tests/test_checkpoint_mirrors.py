import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checkpoint_mirrors import (
    REQUIRED_CHECKPOINT_FILES,
    copy_checkpoint_verified,
    hf_has_checkpoints,
    hf_restore_wandb_run_id,
    is_complete_checkpoint,
    list_complete_checkpoints,
    prune_local_checkpoints,
    select_retained_steps,
    stage_latest_checkpoint,
    upload_checkpoint_hf,
)


def make_fake_checkpoint(root: Path, step: int, best_ckpt: str | None = None, rng_name: str = "rng_state.pth") -> Path:
    ckpt = root / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    for name in (*REQUIRED_CHECKPOINT_FILES, rng_name):
        if name == "trainer_state.json":
            (ckpt / name).write_text(
                json.dumps(
                    {
                        "global_step": step,
                        "best_global_step": step if best_ckpt is None else None,
                        "best_model_checkpoint": best_ckpt or str(ckpt),
                    }
                ),
                encoding="utf-8",
            )
        else:
            (ckpt / name).write_bytes(f"data-{step}-{name}".encode("utf-8"))
    return ckpt


class CheckpointMirrorsTests(unittest.TestCase):
    def test_select_retained_steps_keeps_best_plus_four_most_recent(self):
        steps = [100, 200, 300, 400, 500, 600, 700, 800]
        self.assertEqual(
            select_retained_steps(steps, best_step=200, keep_limit=5),
            [200, 500, 600, 700, 800],
        )
        self.assertEqual(
            select_retained_steps(steps, best_step=700, keep_limit=5),
            [400, 500, 600, 700, 800],
        )

    def test_incomplete_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_fake_checkpoint(root, 100)
            self.assertTrue(is_complete_checkpoint(ckpt))
            (ckpt / "optimizer.pt").unlink()
            self.assertFalse(is_complete_checkpoint(ckpt))
            self.assertEqual(list_complete_checkpoints(root), {})

    def test_copy_verified_and_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_root = Path(tmp) / "src"
            dst_root = Path(tmp) / "dst"
            for step in (100, 200, 300, 400, 500, 600):
                ckpt = make_fake_checkpoint(src_root, step)
                copy_checkpoint_verified(ckpt, dst_root, best_step=100, keep_limit=5)
            self.assertEqual(sorted(list_complete_checkpoints(dst_root)), [100, 300, 400, 500, 600])

    def test_stage_latest_picks_highest_across_mirrors_and_rewrites_best_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            local_root = base / "local"
            drive_a = base / "drive_a"
            drive_b = base / "drive_b"
            make_fake_checkpoint(drive_a, 800)
            make_fake_checkpoint(drive_b, 800)
            make_fake_checkpoint(drive_b, 1100, best_ckpt=str(drive_b / "checkpoint-800"))

            staged = stage_latest_checkpoint(
                local_root=local_root,
                drive_roots=[drive_a, drive_b],
                hf_repos=[],
                run_name="test-run",
                wandb_info=None,
                keep_limit=5,
            )
            self.assertIsNotNone(staged)
            self.assertEqual(staged.name, "checkpoint-1100")
            self.assertTrue(is_complete_checkpoint(local_root / "checkpoint-800"))
            state = json.loads((staged / "trainer_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["best_model_checkpoint"], str(local_root / "checkpoint-800"))

            prune_local_checkpoints(local_root, best_step=800, keep_limit=5)
            self.assertEqual(sorted(list_complete_checkpoints(local_root)), [800, 1100])

    def test_accepts_ddp_numbered_rng_state_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = make_fake_checkpoint(root, 200, rng_name="rng_state_0.pth")
            self.assertTrue(is_complete_checkpoint(ckpt))

    def test_stage_latest_queries_wandb_using_netrc_cli_login_without_api_key(self):
        import os
        from unittest import mock
        import checkpoint_mirrors

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            netrc_file = base / "netrc"
            netrc_file.write_text(
                "machine api.wandb.ai\n  login user\n  password cli-wandb-tok\n",
                encoding="utf-8",
            )
            netrc_file.chmod(0o600)
            ckpt = make_fake_checkpoint(base / "wandb_src", 150)

            class FakeArt:
                name = "ckpt-run-150"
                def download(self, root):
                    dst = Path(root)
                    dst.mkdir(parents=True, exist_ok=True)
                    for f in ckpt.iterdir():
                        (dst / f.name).write_bytes(f.read_bytes())

            with mock.patch.dict(os.environ, {"NETRC": str(netrc_file)}, clear=False):
                os.environ.pop("WANDB_API_KEY", None)
                with mock.patch.object(checkpoint_mirrors, "_find_wandb_checkpoints", return_value={150: FakeArt()}) as finder:
                    staged = stage_latest_checkpoint(
                        local_root=base / "local",
                        drive_roots=[],
                        hf_repos=[],
                        run_name="test-run",
                        wandb_info=("user", "aitf-sr5-sft-smoke", "run123"),
                    )
                finder.assert_called_once_with("user", "aitf-sr5-sft-smoke", "run123")
                self.assertEqual(staged.name, "checkpoint-150")

    def test_upload_and_restore_hf_mirror_batches_manifest_and_wandb_run_id(self):
        import os
        import types
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work_dir = base / "work"
            ckpt_root = work_dir / "checkpoints"
            ckpt = make_fake_checkpoint(ckpt_root, 100)
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "wandb_run_id.txt").write_text("wb_hf_123\n", encoding="utf-8")

            commits = []

            class FakeApi:
                def __init__(self, token=None):
                    self.token = token

                def create_repo(self, **kwargs):
                    return None

                def upload_folder(self, **kwargs):
                    return None

                def create_commit(self, **kwargs):
                    commits.append(kwargs)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = FakeApi
            fake_hf.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: ("ADD", path_in_repo)
            fake_hf.CommitOperationDelete = lambda path_in_repo: ("DEL", path_in_repo)
            fake_hf.hf_hub_download = lambda **kwargs: str(work_dir / "remote_run_id.txt")
            (work_dir / "remote_run_id.txt").write_text("wb_hf_123\n", encoding="utf-8")

            present_files = {50: set(REQUIRED_CHECKPOINT_FILES), 100: set(REQUIRED_CHECKPOINT_FILES)}
            # include keep_limit=1 so step 50 is pruned together with MANIFEST & wandb_run_id in 1 commit
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test"}, clear=False),
                mock.patch("checkpoint_mirrors._hf_list_steps", return_value=present_files),
            ):
                summary = upload_checkpoint_hf(
                    ckpt, "org/mirror", "run1", best_step=100, keep_limit=1, work_dir=work_dir
                )
                self.assertIn("retained=[100]", summary)
                self.assertEqual(len(commits), 1)
                ops = commits[0]["operations"]
                self.assertIn(("ADD", "runs/run1/checkpoints/MANIFEST.json"), ops)
                self.assertIn(("ADD", "runs/run1/wandb_run_id.txt"), ops)
                self.assertIn(("DEL", "runs/run1/checkpoints/checkpoint-50/"), ops)
                self.assertTrue(hf_has_checkpoints(["org/mirror"], "run1"))

            (work_dir / "wandb_run_id.txt").unlink()
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test"}, clear=False),
            ):
                self.assertTrue(hf_restore_wandb_run_id(["org/mirror"], "run1", work_dir))
                self.assertEqual((work_dir / "wandb_run_id.txt").read_text(encoding="utf-8"), "wb_hf_123")


if __name__ == "__main__":
    unittest.main()
