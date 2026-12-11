import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
import run_hpc


class HpcRunnerTests(unittest.TestCase):
    def test_rs_lora_alpha_keeps_rank_scale_near_baseline(self):
        self.assertEqual(
            {rank: run_hpc.alpha_for_rank(rank) for rank in (8, 16, 32)},
            {8: 23, 16: 32, 32: 45},
        )

    def test_profiles_b300_and_small_gpu_defaults(self):
        b300 = config.ContentExpertConfig(profile="b300")
        self.assertEqual(b300.micro_bs, 8)
        self.assertEqual(b300.grad_acc, 4)
        self.assertEqual(b300.micro_bs * b300.grad_acc, 32)
        self.assertEqual(b300.optim, "adamw_torch_fused")
        self.assertTrue(b300.require_bf16)
        self.assertTrue(b300.require_fla)
        self.assertEqual(b300.eval_save_steps, 100)
        self.assertEqual(b300.wandb_base_url, "https://api.forge.coreweave.com")
        self.assertEqual(b300.wandb_entity, "nevadakenzie-brawijaya-university")
        self.assertEqual(b300.wandb_project, "aitf-sr5-sft")
        self.assertEqual(b300.wandb_mode, "online")
        self.assertTrue(b300.enable_wandb_ckpt_artifact)

        small = config.ContentExpertConfig(profile="small_gpu", smoke_test=True)
        self.assertEqual(small.model_id, "Qwen/Qwen3.5-0.8B")
        self.assertEqual(small.max_steps, 10)
        self.assertFalse(small.require_bf16)
        self.assertFalse(small.require_fla)
        self.assertEqual(small.wandb_project, "aitf-sr5-sft-smoke")
        self.assertEqual(small.wandb_mode, "online")
        self.assertTrue(small.enable_wandb_ckpt_artifact)

        a100_smoke = config.ContentExpertConfig(profile="a100", smoke_test=True)
        self.assertEqual(a100_smoke.model_id, "Qwen/Qwen3.5-0.8B")
        self.assertEqual(a100_smoke.wandb_project, "aitf-sr5-sft-smoke")
        self.assertEqual(a100_smoke.wandb_mode, "online")
        self.assertTrue(a100_smoke.enable_wandb_ckpt_artifact)

    def test_default_ablation_rates_are_below_five_e_minus_five(self):
        args = run_hpc.build_parser().parse_args(["ablate"])
        self.assertEqual(args.learning_rates, [1e-6, 5e-6, 1e-5, 2e-5, 4e-5])
        self.assertTrue(all(0 < rate < 5e-5 for rate in args.learning_rates))
        self.assertEqual(args.ranks, [8, 16, 32])

    def test_ablation_rejects_learning_rate_at_or_above_limit(self):
        args = run_hpc.build_parser().parse_args(["ablate", "--learning-rates", "5e-5"])
        with self.assertRaisesRegex(ValueError, "< 5e-5"):
            run_hpc.cmd_ablate(args)

    def test_screening_uses_finite_loss_from_final_weights_at_requested_step(self):
        trial = {
            "status": "ok",
            "evaluation_weights": "final",
            "global_step": 20,
            "finite_train_losses": True,
            "train_loss_history": [2.1, 1.8],
            "eval_loss": 1.7,
        }
        self.assertTrue(run_hpc.is_valid_screening_trial(trial, 20))
        trial["evaluation_weights"] = "best_checkpoint"
        self.assertFalse(run_hpc.is_valid_screening_trial(trial, 20))

    def test_merge_forwards_public_and_upload_only_and_updates_visibility(self):
        import os
        import tempfile
        import types
        from unittest import mock
        import merge_and_push

        captured = []
        args = run_hpc.build_parser().parse_args([
            "merge",
            "--output-dir", "outputs/merged_b300_16bit",
            "--push-repo", "aitf-ub-b2-2026/ub-sr-all-sft",
            "--public",
            "--upload-only",
        ])
        with mock.patch.object(run_hpc, "run", side_effect=lambda cmd: captured.append(cmd)):
            run_hpc.cmd_merge(args)
        cmd = captured[0]
        self.assertIn("--public", cmd)
        self.assertIn("--upload-only", cmd)
        self.assertNotIn("--adapter", cmd)

        events = []

        class _FakeHfApi:
            def __init__(self, token=None):
                events.append(("init", token))

            def create_repo(self, repo_id, repo_type="model", private=True, exist_ok=False):
                events.append(("create_repo", repo_id, private, exist_ok))

            def update_repo_settings(self, repo_id, private=None, repo_type="model"):
                events.append(("update_repo_settings", repo_id, private, repo_type))

            def upload_folder(self, folder_path, repo_id, repo_type="model", commit_message="", ignore_patterns=None):
                events.append(("upload_folder", Path(folder_path).name, repo_id, tuple(ignore_patterns or ())))

        fake_hf = types.SimpleNamespace(HfApi=_FakeHfApi)
        with tempfile.TemporaryDirectory() as tmp:
            merged_dir = Path(tmp) / "merged_b300_16bit"
            merged_dir.mkdir()
            (merged_dir / "config.json").write_text("{}", encoding="utf-8")
            (merged_dir / "tokenizer_config.json").write_text(
                '{"eos_token": "<|endoftext|>", "pad_token": "<|vision_pad|>", "added_tokens_decoder": {"248044": {"content": "<|endoftext|>"}, "248046": {"content": "<|im_end|>"}, "248055": {"content": "<|vision_pad|>"}}}',
                encoding="utf-8",
            )
            (merged_dir / "generation_config.json").write_text(
                '{"eos_token_id": 248044, "use_cache": true}',
                encoding="utf-8",
            )
            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_test_token_123"}, clear=False),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "merge_and_push.py",
                        "--output-dir", str(merged_dir),
                        "--push-repo", "aitf-ub-b2-2026/ub-sr-all-sft",
                        "--public",
                        "--upload-only",
                    ],
                ),
            ):
                merge_and_push.main()

            import json as _json
            tc_saved = _json.loads((merged_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            gc_saved = _json.loads((merged_dir / "generation_config.json").read_text(encoding="utf-8"))
            self.assertEqual(tc_saved["eos_token"], "<|im_end|>")
            self.assertEqual(gc_saved["eos_token_id"], [248046, 248044])
            self.assertEqual(gc_saved["pad_token_id"], 248055)

        self.assertIn(("create_repo", "aitf-ub-b2-2026/ub-sr-all-sft", False, True), events)
        self.assertIn(("update_repo_settings", "aitf-ub-b2-2026/ub-sr-all-sft", False, "model"), events)
        self.assertIn(
            (
                "upload_folder",
                "merged_b300_16bit",
                "aitf-ub-b2-2026/ub-sr-all-sft",
                (".ipynb_checkpoints", ".ipynb_checkpoints/**", "**/.ipynb_checkpoints/**"),
            ),
            events,
        )


if __name__ == "__main__":
    unittest.main()
