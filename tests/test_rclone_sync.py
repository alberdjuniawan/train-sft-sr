import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rclone_sync


class RcloneSyncTests(unittest.TestCase):
    def test_list_checkpoints_filters_incomplete_and_zero_size(self):
        payload = [
            {"Path": f"checkpoint-100/{name}", "Size": 10, "IsDir": False}
            for name in (*rclone_sync.REQUIRED_CHECKPOINT_FILES, "rng_state.pth")
        ] + [
            {"Path": f"checkpoint-150/{name}", "Size": 10, "IsDir": False}
            for name in (*rclone_sync.REQUIRED_CHECKPOINT_FILES, "rng_state_0.pth")
        ] + [
            {"Path": "checkpoint-200/trainer_state.json", "Size": 10, "IsDir": False},
            {"Path": "checkpoint-300/trainer_state.json", "Size": 0, "IsDir": False},
        ]
        completed = subprocess.CompletedProcess(["rclone"], 0, stdout=json.dumps(payload), stderr="")
        with mock.patch.object(rclone_sync, "_run_rclone", return_value=completed):
            found = rclone_sync.rclone_list_checkpoints("gdrive:AITF_B300_SFT", "run1")
        self.assertEqual(list(found.keys()), [100, 150])

    def test_restore_wandb_run_id_uses_copyto(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)

            def fake_run(args, timeout_seconds=60, bwlimit=None):
                Path(args[2]).write_text("abc123runid", encoding="utf-8")
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            with mock.patch.object(rclone_sync, "is_rclone_available", return_value=True):
                with mock.patch.object(rclone_sync, "_run_rclone", side_effect=fake_run):
                    restored = rclone_sync.rclone_restore_wandb_run_id("gdrive:B300", "run1", work_dir)
            self.assertTrue(restored)
            self.assertEqual((work_dir / "wandb_run_id.txt").read_text(encoding="utf-8"), "abc123runid")

    def test_sync_run_files_includes_validation_generation_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            for name in ("wandb_run_id.txt", "validation_metrics.json", "validation_generation_samples.jsonl"):
                (work_dir / name).write_text("{}", encoding="utf-8")

            with mock.patch.object(rclone_sync, "is_rclone_available", return_value=True):
                with mock.patch.object(
                    rclone_sync,
                    "_run_rclone",
                    return_value=subprocess.CompletedProcess(["rclone"], 0, stdout="", stderr=""),
                ):
                    synced = rclone_sync.rclone_sync_run_files(work_dir, "gdrive:B300", "run1")
            self.assertIn("validation_generation_samples.jsonl", synced)


if __name__ == "__main__":
    unittest.main()
