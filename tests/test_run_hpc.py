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


if __name__ == "__main__":
    unittest.main()
