"""Local E2E mock smoke test exercising real train.main(), real tokenizer, and mock GPU/rclone/W&B."""

from __future__ import annotations

import gzip
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import checkpoint_mirrors
import data_pipeline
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


class _FakeCudaProps:
    name = "NVIDIA B300 (Mock)"
    total_memory = 288 * 1024**3


def _build_fake_ml_modules(real_tokenizer, ckpt_steps=(5, 10), best_step=5):
    """Build lightweight fake torch/unsloth/trl/datasets/wandb/fla modules for CPU E2E testing."""
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        get_device_name=lambda idx=0: _FakeCudaProps.name,
        get_device_properties=lambda idx=0: _FakeCudaProps(),
        get_device_capability=lambda idx=0: (10, 0),
        set_per_process_memory_fraction=lambda frac, idx=0: None,
        max_memory_allocated=lambda: int(18.5 * 1024**3),
    )

    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastModel = types.SimpleNamespace()

    fake_fla = types.ModuleType("fla")
    fake_q35_mod = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
    impl_fn = lambda *a, **k: None
    impl_fn.__module__ = "fla.ops.gated_delta_rule"

    def _chunk_gdr():
        return is_new_implementation, implementation

    is_new_implementation = True
    implementation = impl_fn
    # Close over nonlocals matching train.py's FLA inspection.
    fake_q35_mod.torch_chunk_gated_delta_rule = _chunk_gdr
    fake_q35_pkg = types.ModuleType("transformers.models.qwen3_5")
    fake_q35_pkg.modeling_qwen3_5 = fake_q35_mod

    class FakeDataset:
        def __init__(self, rows):
            self._rows = list(rows)

        @classmethod
        def from_generator(cls, gen, **kwargs):
            return cls(list(gen()))

        @classmethod
        def from_dict(cls, data):
            keys = list(data.keys())
            n = len(data[keys[0]]) if keys else 0
            return cls([{k: data[k][i] for k in keys} for i in range(n)])

        def select(self, indices):
            return FakeDataset([self._rows[i] for i in indices])

        def save_to_disk(self, path):
            p = Path(path)
            p.mkdir(parents=True, exist_ok=True)
            (p / "state.json").write_text(json.dumps({"count": len(self._rows)}), encoding="utf-8")
            (p / "data-00000-of-00001.arrow").write_text(json.dumps(self._rows), encoding="utf-8")

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, idx):
            return self._rows[idx]

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset
    fake_datasets.load_from_disk = lambda path: FakeDataset(
        json.loads((Path(path) / "data-00000-of-00001.arrow").read_text(encoding="utf-8"))
    )
    fake_datasets.concatenate_datasets = lambda parts: FakeDataset(
        [row for part in parts for row in part._rows]
    )

    class FakeLabels:
        def __init__(self, vals):
            self.vals = vals

        def __eq__(self, other):
            return types.SimpleNamespace(any=lambda: any(v == other for v in self.vals))

        def __ne__(self, other):
            return types.SimpleNamespace(any=lambda: any(v != other for v in self.vals))

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    class FakeSFTTrainer:
        def __init__(self, model, processing_class, train_dataset, eval_dataset, args):
            self.model = model
            self.processing_class = processing_class
            self.args = args
            self.callbacks = []
            self.train_dataset = self._prepare_dataset(train_dataset, processing_class, args, False, None, "train")
            self.eval_dataset = self._prepare_dataset(eval_dataset, processing_class, args, False, None, "eval")
            self.data_collator = lambda batch: {"labels": FakeLabels([-100, -100, 10, 20])}
            self.state = types.SimpleNamespace(
                global_step=0,
                best_model_checkpoint=None,
                best_global_step=None,
                best_metric=None,
                log_history=[],
            )
            self.resumed_from = None

        def _prepare_dataset(self, dataset, processing_class, args, packing, formatting_func, dataset_name):
            # Tokenize minimally to prove real rows flow into shard caching.
            out = []
            for row in dataset._rows:
                if "prompt" in row and "completion" in row:
                    txt = processing_class.apply_chat_template(
                        row["prompt"] + row["completion"], tokenize=False, add_generation_prompt=False
                    )
                    ids = processing_class(txt, add_special_tokens=False)["input_ids"]
                else:
                    ids = [1, 2, 3]
                out.append({"input_ids": ids[:64], "labels": [-100, 1, 2]})
            return FakeDataset(out)

        def add_callback(self, cb):
            self.callbacks.append(cb)

        def train(self, resume_from_checkpoint=None):
            self.resumed_from = resume_from_checkpoint
            start_step = 0
            if resume_from_checkpoint:
                state = json.loads((Path(resume_from_checkpoint) / "trainer_state.json").read_text(encoding="utf-8"))
                start_step = int(state["global_step"])
            for step in ckpt_steps:
                if step <= start_step:
                    continue
                self.state.global_step = step
                self.state.log_history.append({"step": step, "loss": 1.5 / step})
                ckpt_dir = Path(self.args.output_dir) / f"checkpoint-{step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                if step == best_step or self.state.best_model_checkpoint is None:
                    self.state.best_global_step = step
                    self.state.best_metric = 1.1 / step
                    self.state.best_model_checkpoint = str(Path(self.args.output_dir) / f"checkpoint-{best_step}")
                for fname in (*checkpoint_mirrors.REQUIRED_CHECKPOINT_FILES, "rng_state.pth"):
                    if fname == "trainer_state.json":
                        (ckpt_dir / fname).write_text(
                            json.dumps({
                                "global_step": step,
                                "best_global_step": self.state.best_global_step,
                                "best_model_checkpoint": self.state.best_model_checkpoint,
                                "best_metric": self.state.best_metric,
                            }),
                            encoding="utf-8",
                        )
                    else:
                        (ckpt_dir / fname).write_bytes(f"mock-{step}-{fname}".encode("utf-8"))
                for cb in self.callbacks:
                    cb.on_save(self.args, self.state, None)
            return types.SimpleNamespace(metrics={"train_loss": 0.9})

        def evaluate(self):
            return {"eval_loss": 0.85}

        def save_model(self, path):
            p = Path(path)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_model.safetensors").write_bytes(b"mock-adapter")

    fake_trl = types.ModuleType("trl")
    fake_trl.SFTConfig = FakeSFTConfig
    fake_trl.SFTTrainer = FakeSFTTrainer
    fake_ctu = types.ModuleType("trl.chat_template_utils")
    fake_ctu.get_training_chat_template = lambda tok: tok.chat_template
    fake_ctu.has_generation_markers = lambda tmpl: "<|im_start|>" in (tmpl or "")
    fake_trl.chat_template_utils = fake_ctu

    wandb_events = {"inits": [], "artifacts": [], "deleted": []}

    class FakeArtifact:
        def __init__(self, name, type, metadata=None):
            self.name = name
            self.type = type
            self.metadata = metadata or {}
            self.src_dir = None
            self.qualified_name = f"entity/proj/{name}"
            self.state = "COMMITTED"

        def add_dir(self, path):
            self.src_dir = Path(path)

        def download(self, root):
            dst = Path(root)
            dst.mkdir(parents=True, exist_ok=True)
            for item in self.src_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, dst / item.name)

        def delete(self, delete_aliases=True):
            wandb_events["deleted"].append(self.name)

    class FakeLogged:
        def wait(self, timeout=180):
            return None

    class FakeRun:
        def __init__(self, entity, project, name, id, resume, dir, config):
            self.entity = entity
            self.project = project
            self.name = name
            self.id = id

        def log_artifact(self, artifact, aliases=None):
            wandb_events["artifacts"].append(artifact)
            return FakeLogged()

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.run = None
    fake_wandb.Artifact = FakeArtifact

    def _wb_init(**kwargs):
        wandb_events["inits"].append(kwargs)
        fake_wandb.run = FakeRun(**kwargs)
        return fake_wandb.run

    fake_wandb.init = _wb_init
    fake_wandb.log = lambda *a, **k: None
    fake_wandb.finish = lambda: setattr(fake_wandb, "run", None)
    fake_wandb.Api = lambda: types.SimpleNamespace(
        artifact=lambda qname: next(a for a in wandb_events["artifacts"] if a.name in qname),
        run=lambda path: types.SimpleNamespace(logged_artifacts=lambda: list(wandb_events["artifacts"])),
    )

    modules = {
        "torch": fake_torch,
        "unsloth": fake_unsloth,
        "fla": fake_fla,
        "transformers.models.qwen3_5": fake_q35_pkg,
        "transformers.models.qwen3_5.modeling_qwen3_5": fake_q35_mod,
        "datasets": fake_datasets,
        "trl": fake_trl,
        "trl.chat_template_utils": fake_ctu,
        "wandb": fake_wandb,
    }
    return modules, wandb_events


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

            modules, wandb_events = _build_fake_ml_modules(real_tok, ckpt_steps=(5, 10), best_step=5)
            orig_version = importlib.metadata.version

            def fake_version(name):
                if name in {"trl", "datasets", "unsloth"}:
                    return "mock-1.0"
                return orig_version(name)

            orig_which = shutil.which

            def fake_which(cmd):
                if cmd == "rclone":
                    return "/usr/bin/rclone"
                return orig_which(cmd)

            with (
                mock.patch.dict(sys.modules, modules),
                mock.patch.object(importlib.metadata, "version", side_effect=fake_version),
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
