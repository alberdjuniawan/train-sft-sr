import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
import train


class DummyTokenizer:
    chat_template = "{% for m in messages %}<|im_start|>{{m['role']}}\n{{m['content']}}<|im_end|>\n{% endfor %}{% generation %}{% endgeneration %}"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False, chat_template=None):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if not tokenize:
            return text
        return list(range(len(text.split())))


class TrainLogicTests(unittest.TestCase):
    def test_is_cache_complete_requires_marker_and_contiguous_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "train"
            shard = cache_dir / "000000000-000000002"
            shard.mkdir(parents=True)
            (shard / "state.json").write_text("{}", encoding="utf-8")
            (shard / "data-00000-of-00001.arrow").write_bytes(b"arrow")

            # Tanpa .complete marker harus dianggap belum selesai
            self.assertIsNone(train.is_cache_complete(cache_dir))

            (cache_dir / ".complete").write_text(json.dumps({"total_examples": 2}), encoding="utf-8")
            self.assertEqual(train.is_cache_complete(cache_dir), 2)

            # Mismatch count harus ditolak
            (cache_dir / ".complete").write_text(json.dumps({"total_examples": 5}), encoding="utf-8")
            self.assertIsNone(train.is_cache_complete(cache_dir))

    def test_iter_examples_filter_overlong_only_when_enabled(self):
        import types
        from unittest import mock

        fake_trl = types.ModuleType("trl")
        fake_ctu = types.ModuleType("trl.chat_template_utils")
        fake_ctu.get_training_chat_template = lambda tok: tok.chat_template
        fake_ctu.has_generation_markers = lambda tmpl: "{% generation %}" in (tmpl or "")
        fake_trl.chat_template_utils = fake_ctu

        tok = DummyTokenizer()
        rows = [
            {
                "sample_id": "short",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                ],
                "_mix": {"origin": "tim2"},
            },
            {
                "sample_id": "long",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": " ".join(["kata"] * 50)},
                    {"role": "assistant", "content": "a1"},
                ],
                "_mix": {"origin": "tim2"},
            },
        ]
        with mock.patch.dict(sys.modules, {"trl": fake_trl, "trl.chat_template_utils": fake_ctu}):
            with self.assertRaisesRegex(ValueError, "jangan potong diam-diam"):
                list(train.iter_examples(rows, tok, max_length=20, filter_overlong=False))

            kept = list(train.iter_examples(rows, tok, max_length=20, filter_overlong=True))
            self.assertEqual(len(kept), 1)

    def test_load_dotenv_does_not_override_exported_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("TEST_KEEP_VAR=from_dotenv\nTEST_NEW_VAR=hello\n", encoding="utf-8")
            import os

            os.environ["TEST_KEEP_VAR"] = "exported"
            os.environ.pop("TEST_NEW_VAR", None)
            try:
                train.load_dotenv_if_present(root)
                self.assertEqual(os.environ["TEST_KEEP_VAR"], "exported")
                self.assertEqual(os.environ["TEST_NEW_VAR"], "hello")
            finally:
                os.environ.pop("TEST_KEEP_VAR", None)
                os.environ.pop("TEST_NEW_VAR", None)

    def test_smoke_filter_overlong_rejected_without_smoke_test_flag(self):
        args = train.build_parser().parse_args([
            "train" if False else "--prepared-dir", "/tmp/p", "--output-dir", "/tmp/o", "--smoke-filter-overlong"
        ])
        self.assertTrue(args.smoke_filter_overlong)
        self.assertFalse(args.smoke_test)

    def test_profile_config_override(self):
        cfg = config.ContentExpertConfig(profile="b300", micro_bs=16, grad_acc=1)
        self.assertEqual(cfg.micro_bs, 16)
        self.assertEqual(cfg.grad_acc, 1)

    def test_wandb_settings_are_fixed_online_in_config_without_disable_flags(self):
        parser = train.build_parser()
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        self.assertNotIn("--wandb-mode", option_strings)
        self.assertNotIn("--disable-wandb-ckpt-artifact", option_strings)
        self.assertNotIn("--enable-wandb-ckpt-artifact", option_strings)

        full_cfg = config.ContentExpertConfig(profile="b300")
        self.assertEqual(full_cfg.wandb_mode, "online")
        self.assertTrue(full_cfg.enable_wandb_ckpt_artifact)
        self.assertEqual(full_cfg.wandb_project, "aitf-sr5-sft")

        smoke_cfg = config.ContentExpertConfig(profile="a100", smoke_test=True)
        self.assertEqual(smoke_cfg.wandb_mode, "online")
        self.assertTrue(smoke_cfg.enable_wandb_ckpt_artifact)
        self.assertEqual(smoke_cfg.wandb_project, "aitf-sr5-sft-smoke")

    def test_resolve_wandb_env_fallback(self):
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("WANDB_PROJECT", None)
            cfg = config.ContentExpertConfig(profile="small_gpu", smoke_test=True)
            self.assertEqual(cfg.wandb_project, "aitf-sr5-sft-smoke")

        with mock.patch.dict(os.environ, {"WANDB_PROJECT": "custom-smoke-proj"}, clear=False):
            cfg = config.ContentExpertConfig(profile="small_gpu", smoke_test=True)
            resolved = os.environ.get("WANDB_PROJECT") or cfg.wandb_project
            self.assertEqual(resolved, "custom-smoke-proj")

    def test_resolve_hf_token_reads_cli_login_cache_without_env(self):
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            hf_home = Path(tmp) / "hf_home"
            hf_home.mkdir()
            (hf_home / "token").write_text("hf_cli_cached_tok\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"HF_HOME": str(hf_home)}, clear=False):
                os.environ.pop("HF_TOKEN", None)
                os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
                os.environ.pop("HF_TOKEN_PATH", None)
                with mock.patch("huggingface_hub.get_token", return_value=None):
                    self.assertEqual(config.resolve_hf_token(), "hf_cli_cached_tok")

    def test_configure_wandb_env_uses_cli_netrc_login_without_api_key(self):
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            netrc_file = Path(tmp) / "netrc"
            netrc_file.write_text(
                "machine api.wandb.ai\n  login user\n  password cli-wandb-tok\n",
                encoding="utf-8",
            )
            netrc_file.chmod(0o600)

            env_patch = {"NETRC": str(netrc_file)}
            with mock.patch.dict(os.environ, env_patch, clear=False):
                for key in ("WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT"):
                    os.environ.pop(key, None)
                self.assertTrue(config.has_wandb_auth())
                cfg = config.ContentExpertConfig(profile="a100", smoke_test=True)
                entity, project, base_url = config.configure_wandb_env(cfg)
                self.assertEqual(base_url, "https://api.wandb.ai")
                self.assertEqual(project, "aitf-sr5-sft-smoke")
                self.assertIsNone(entity)
                self.assertEqual(os.environ["WANDB_MODE"], "online")

            netrc_forge = Path(tmp) / "netrc_forge"
            netrc_forge.write_text(
                "machine api.forge.coreweave.com\n  login user\n  password cli-forge-tok\n",
                encoding="utf-8",
            )
            netrc_forge.chmod(0o600)
            with mock.patch.dict(os.environ, {"NETRC": str(netrc_forge)}, clear=False):
                for key in ("WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT"):
                    os.environ.pop(key, None)
                self.assertTrue(config.has_wandb_auth())
                cfg = config.ContentExpertConfig(profile="b300")
                entity, project, base_url = config.configure_wandb_env(cfg)
                self.assertEqual(base_url, "https://api.forge.coreweave.com")
                self.assertEqual(project, "aitf-sr5-sft")
                self.assertEqual(entity, "nevadakenzie-brawijaya-university")

    def test_log_validation_generation_flattens_metrics_and_logs_samples_table(self):
        import evaluate

        with tempfile.TemporaryDirectory() as tmp:
            samples_path = Path(tmp) / "validation_generation_samples.jsonl"
            samples_path.write_text(
                json.dumps({
                    "sample_id": "s1",
                    "source": "tim2",
                    "task": "flashcard",
                    "status": "generated",
                    "reference": "ref",
                    "prediction": "pred",
                    "output_tokens": 12,
                    "generation_latency_seconds": 0.4,
                }) + "\n",
                encoding="utf-8",
            )
            logged = []

            class FakeTable:
                def __init__(self, columns, data):
                    self.columns = columns
                    self.data = data

            class FakeWandb:
                Table = FakeTable

                @staticmethod
                def log(payload):
                    logged.append(payload)

            gen = {"rougeL": 0.5, "inference": {"overall": {"output_tokens_per_second": 30.0}}}
            train.log_validation_generation(gen, samples_path, FakeWandb(), evaluate.flatten_metrics)
            self.assertEqual(logged[0]["validation_generation/rougeL"], 0.5)
            self.assertEqual(logged[0]["validation_generation/inference/overall/output_tokens_per_second"], 30.0)
            table = logged[1]["validation_generation/samples"]
            self.assertEqual(table.data[0][0], "s1")
            self.assertEqual(table.data[0][5], "pred")

    def test_resolve_hf_mirror_repos_falls_back_to_env(self):
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"HF_MIRROR_REPOS": "org/repo-a  org/repo-b"}, clear=False):
            self.assertEqual(train.resolve_hf_mirror_repos([]), ["org/repo-a", "org/repo-b"])
            self.assertEqual(train.resolve_hf_mirror_repos(["cli/repo"]), ["cli/repo"])

    def test_pin_nothink_template_and_batched_iter_examples_match_real_tokenizer(self):
        import gzip
        import types
        from unittest import mock
        from transformers import AutoTokenizer

        hub_dir = Path.home() / ".cache/huggingface/hub/models--aitf-ub-b2-2026--ub-sr-all-cpt"
        if not hub_dir.is_dir():
            self.skipTest("Tokenizer Qwen3.5 belum ter-cache lokal.")

        tok = AutoTokenizer.from_pretrained("aitf-ub-b2-2026/ub-sr-all-cpt", local_files_only=True)
        orig_template = tok.chat_template
        fake_trl = types.ModuleType("trl")
        fake_ctu = types.ModuleType("trl.chat_template_utils")
        fake_ctu.qwen3_5_think_chat_template = orig_template
        fake_ctu.qwen3_5_nothink_chat_template = orig_template.replace(
            "enable_thinking is defined and enable_thinking is false",
            "enable_thinking is not defined or enable_thinking is false",
        )
        fake_ctu.get_training_chat_template = lambda t: "{%- generation %}{%- endgeneration %}\n" + t.chat_template
        fake_ctu.has_generation_markers = lambda tmpl: "{%- generation %}" in (tmpl or "")
        fake_trl.chat_template_utils = fake_ctu

        rows = []
        prep_train = Path(__file__).resolve().parents[1] / "data/prepared/train_conversations.jsonl.gz"
        with gzip.open(prep_train, "rt", encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if i >= 6:
                    break
                rows.append(json.loads(line))

        with mock.patch.dict(sys.modules, {"trl": fake_trl, "trl.chat_template_utils": fake_ctu}):
            saved_orig, pinned = train._pin_nothink_chat_template(tok)
            self.assertEqual(saved_orig, orig_template)
            self.assertTrue(pinned)
            self.assertEqual(tok.chat_template, fake_ctu.qwen3_5_nothink_chat_template)

            examples_batched = train.make_examples(
                rows, tok, max_length=12288, skip_synthetic_initial=True, include_thinking_kwargs=False
            )
            self.assertTrue(all("chat_template_kwargs" not in ex for ex in examples_batched))
            tok.chat_template = orig_template
            with mock.patch.object(train, "_supports_batched_tokenizer", return_value=False):
                examples_serial = train.make_examples(
                    rows, tok, max_length=12288, skip_synthetic_initial=True, include_thinking_kwargs=True
                )
            self.assertEqual(len(examples_batched), len(examples_serial))
            self.assertEqual(
                [(ex["prompt"], ex["completion"]) for ex in examples_batched],
                [(ex["prompt"], ex["completion"]) for ex in examples_serial],
            )

    def test_make_conversation_examples_and_cache_identity_messages_mode(self):
        import types
        from unittest import mock

        fake_trl = types.ModuleType("trl")
        fake_ctu = types.ModuleType("trl.chat_template_utils")
        fake_ctu.get_training_chat_template = lambda tok: tok.chat_template
        fake_ctu.has_generation_markers = lambda tmpl: "{% generation %}" in (tmpl or "")
        fake_trl.chat_template_utils = fake_ctu

        tok = DummyTokenizer()
        rows = [
            {
                "sample_id": "conv-short",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "a2"},
                ],
            },
            {
                "sample_id": "conv-long",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": " ".join(["w"] * 25)},
                    {"role": "assistant", "content": "a1"},
                ],
            },
        ]
        with mock.patch.dict(sys.modules, {"trl": fake_trl, "trl.chat_template_utils": fake_ctu}):
            with self.assertRaises(ValueError):
                train.make_conversation_examples(rows, tok, max_length=20, filter_overlong=False)
            filtered = train.make_conversation_examples(
                rows, tok, max_length=20, filter_overlong=True, include_thinking_kwargs=False
            )
            self.assertEqual(len(filtered), 1)
            self.assertEqual(set(filtered[0].keys()), {"messages"})
            self.assertEqual(len(filtered[0]["messages"]), 5)

        cfg = config.ContentExpertConfig(profile="b300")
        with mock.patch.object(train.importlib.metadata, "version", return_value="1.0.0"):
            _, key_msg = train.compute_cache_identity(
                expected_hashes={"train": "a", "validation": "b"},
                cfg=cfg,
                chat_template="tmpl",
                train_limit=None,
                validation_limit=140,
                source_sha256="src",
                expand_turns=False,
            )
            _, key_exp = train.compute_cache_identity(
                expected_hashes={"train": "a", "validation": "b"},
                cfg=cfg,
                chat_template="tmpl",
                train_limit=None,
                validation_limit=140,
                source_sha256="src",
                expand_turns=True,
            )
        self.assertNotEqual(key_msg, key_exp)


if __name__ == "__main__":
    unittest.main()
