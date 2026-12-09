"""Lightweight CPU mock runtime for running train.main() without PyTorch/CUDA."""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import json
import math
import shutil
import sys
import time
import types
from pathlib import Path
from unittest import mock

import numpy as np

try:
    from . import checkpoint_mirrors
    from .evaluate import prompt_schema
except ImportError:
    import checkpoint_mirrors
    from evaluate import prompt_schema


class SimulatedInterruptError(RuntimeError):
    """Raised intentionally after a checkpoint save to simulate node preemption."""


class FakeCudaProps:
    def __init__(self, name: str = "NVIDIA B300 (Mock)", total_memory_gb: float = 288.0):
        self.name = name
        self.total_memory = int(total_memory_gb * 1024**3)


class FakeTensor:
    """Minimal numpy-backed tensor supporting shape, indexing, slicing, and .to()."""

    def __init__(self, value, dtype=None):
        self._arr = np.asarray(value, dtype=dtype) if not isinstance(value, FakeTensor) else value._arr

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def dtype(self):
        return self._arr.dtype

    def to(self, device=None, non_blocking: bool = False):
        return self

    def tolist(self):
        return self._arr.tolist()

    def __len__(self) -> int:
        return int(self._arr.shape[0])

    def __iter__(self):
        for item in self._arr.tolist():
            yield item

    def __int__(self) -> int:
        return int(self._arr.item())

    def __getitem__(self, idx):
        out = self._arr[idx]
        if np.ndim(out) == 0:
            return int(out)
        return FakeTensor(out)


class FakeLabels:
    """Minimal tensor-like label vector for TRL mask assertions."""

    def __init__(self, vals):
        self.vals = vals

    def __eq__(self, other):
        return types.SimpleNamespace(any=lambda: any(v == other for v in self.vals))

    def __ne__(self, other):
        return types.SimpleNamespace(any=lambda: any(v != other for v in self.vals))


class FakeDataset:
    """File-backed dataset shim matching HuggingFace Dataset calls in src/train.py."""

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
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "state.json").write_text(json.dumps({"count": len(self._rows)}), encoding="utf-8")
        (target / "data-00000-of-00001.arrow").write_text(json.dumps(self._rows), encoding="utf-8")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx):
        return self._rows[idx]


def _synthesize_from_schema(schema):
    if isinstance(schema, dict):
        result = {}
        for key, val in schema.items():
            if key == "final_score" and isinstance(val, (int, float)):
                result[key] = 85 if isinstance(val, int) else 85.0
            else:
                result[key] = _synthesize_from_schema(val)
        return result
    if isinstance(schema, list):
        return [_synthesize_from_schema(schema[0])] if schema else ["contoh"]
    if isinstance(schema, bool):
        return True
    if isinstance(schema, int):
        return 1
    if isinstance(schema, float):
        return 1.0
    return "Ringkasan konsep inti sesuai konteks materi pembelajaran."


class FakeModel:
    """CPU stand-in for Qwen3.5 + RsLoRA model supporting generation eval."""

    def __init__(self, tokenizer=None, generation_delay_seconds: float = 0.01):
        self.tokenizer = tokenizer
        self.device = "cuda:0"
        self.generation_delay_seconds = generation_delay_seconds

    def named_parameters(self):
        param = types.SimpleNamespace(requires_grad=True, numel=lambda: 1024)
        return [("model.language_model.layers.0.self_attn.q_proj.lora_A.weight", param)]

    def generate(
        self,
        input_ids=None,
        attention_mask=None,
        max_new_tokens: int = 128,
        streamer=None,
        **kwargs,
    ):
        prompt_ids = input_ids[0].tolist() if hasattr(input_ids, "tolist") else list(input_ids[0])
        prompt_text = ""
        if self.tokenizer is not None:
            prompt_text = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)

        schema = prompt_schema(prompt_text) if prompt_text else None
        if schema is not None:
            reply_text = json.dumps(_synthesize_from_schema(schema), ensure_ascii=False)
        else:
            reply_text = (
                "Penjelasan ringkas: konsep utama dirangkum secara terstruktur agar mudah "
                "dipahami dan diterapkan dalam latihan belajar."
            )

        if self.tokenizer is not None:
            gen_ids = self.tokenizer.encode(reply_text, add_special_tokens=False)
            if self.tokenizer.eos_token_id is not None:
                gen_ids = [*gen_ids, int(self.tokenizer.eos_token_id)]
        else:
            gen_ids = [10, 11, 12]

        gen_ids = gen_ids[: max(1, int(max_new_tokens))]
        if streamer is not None:
            streamer.put(FakeTensor(prompt_ids))
            if self.generation_delay_seconds > 0:
                time.sleep(self.generation_delay_seconds)
            streamer.put(FakeTensor([gen_ids[0]]))
            if len(gen_ids) > 1:
                streamer.put(FakeTensor(gen_ids[1:]))
            streamer.end()

        return FakeTensor([prompt_ids + gen_ids], dtype=np.int64)


class FakeSFTConfig:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def _compute_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float, min_lr_rate: float) -> float:
    warmup_steps = max(1, int(math.ceil(total_steps * warmup_ratio)))
    if step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_rate + (1.0 - min_lr_rate) * cosine)


def _make_fake_wandb():
    wandb_events = {"inits": [], "artifacts": [], "deleted": [], "logs": []}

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
    fake_wandb.log = lambda payload, **kw: wandb_events["logs"].append({"payload": payload, **kw})
    fake_wandb.finish = lambda: setattr(fake_wandb, "run", None)
    fake_wandb.Api = lambda: types.SimpleNamespace(
        artifact=lambda qname: next(a for a in wandb_events["artifacts"] if a.name in qname),
        run=lambda path: types.SimpleNamespace(logged_artifacts=lambda: list(wandb_events["artifacts"])),
    )
    return fake_wandb, wandb_events


def build_fake_ml_modules(
    real_tokenizer,
    *,
    ckpt_steps=(5, 10),
    best_step: int | None = 5,
    gpu_name: str = "NVIDIA B300 (Mock)",
    gpu_vram_gb: float = 288.0,
    peak_vram_gb: float = 18.5,
    include_wandb: bool = True,
    log_to_wandb: bool = False,
    verbose_steps: bool = False,
    interrupt_after_step: int | None = None,
    step_delay_seconds: float = 0.0,
    generation_delay_seconds: float = 0.0,
):
    """Build lightweight fake ML modules while keeping real tokenizer and optional real W&B."""
    cuda_props = FakeCudaProps(name=gpu_name, total_memory_gb=gpu_vram_gb)

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.10.0"
    fake_torch.Tensor = FakeTensor
    fake_torch.int64 = np.int64
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.is_tensor = lambda obj: isinstance(obj, FakeTensor)
    fake_torch.tensor = lambda value, dtype=None: FakeTensor(value, dtype=dtype)
    fake_torch.from_numpy = lambda arr: FakeTensor(arr)
    fake_torch.inference_mode = lambda: contextlib.nullcontext()
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        get_device_name=lambda idx=0: cuda_props.name,
        get_device_properties=lambda idx=0: cuda_props,
        get_device_capability=lambda idx=0: (10, 0),
        set_per_process_memory_fraction=lambda frac, idx=0: None,
        max_memory_allocated=lambda: int(peak_vram_gb * 1024**3),
        max_memory_reserved=lambda: int((peak_vram_gb + 1.5) * 1024**3),
        synchronize=lambda: None,
    )

    fake_model = FakeModel(tokenizer=real_tokenizer, generation_delay_seconds=generation_delay_seconds)
    fake_unsloth = types.ModuleType("unsloth")
    fake_unsloth.FastModel = types.SimpleNamespace(
        from_pretrained=lambda **kw: (fake_model, real_tokenizer),
        get_peft_model=lambda model, **kw: model,
        for_inference=lambda model: None,
    )

    fake_fla = types.ModuleType("fla")
    fake_q35_mod = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
    impl_fn = lambda *a, **k: None
    impl_fn.__module__ = "fla.ops.gated_delta_rule"

    def _chunk_gdr():
        return is_new_implementation, implementation

    is_new_implementation = True
    implementation = impl_fn
    fake_q35_mod.torch_chunk_gated_delta_rule = _chunk_gdr
    fake_q35_pkg = types.ModuleType("transformers.models.qwen3_5")
    fake_q35_pkg.modeling_qwen3_5 = fake_q35_mod

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset
    fake_datasets.load_from_disk = lambda path: FakeDataset(
        json.loads((Path(path) / "data-00000-of-00001.arrow").read_text(encoding="utf-8"))
    )
    fake_datasets.concatenate_datasets = lambda parts: FakeDataset(
        [row for part in parts for row in part._rows]
    )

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
            self._last_eval_loss = 0.85

        def _prepare_dataset(self, dataset, processing_class, args, packing, formatting_func, dataset_name):
            out = []
            for row in dataset._rows:
                if "prompt" in row and "completion" in row:
                    txt = processing_class.apply_chat_template(
                        row["prompt"] + row["completion"], tokenize=False, add_generation_prompt=False
                    )
                    ids = processing_class(txt, add_special_tokens=False)["input_ids"]
                elif "messages" in row:
                    txt = processing_class.apply_chat_template(
                        row["messages"], tokenize=False, add_generation_prompt=False
                    )
                    ids = processing_class(txt, add_special_tokens=False)["input_ids"]
                else:
                    ids = [1, 2, 3]
                out.append({"input_ids": ids[:64], "labels": [-100, 1, 2]})
            return FakeDataset(out)

        def add_callback(self, cb):
            self.callbacks.append(cb)

        def _save_checkpoint_dir(self, step: int) -> Path:
            ckpt_dir = Path(self.args.output_dir) / f"checkpoint-{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for fname in (*checkpoint_mirrors.REQUIRED_CHECKPOINT_FILES, "rng_state.pth"):
                if fname == "trainer_state.json":
                    (ckpt_dir / fname).write_text(
                        json.dumps({
                            "global_step": step,
                            "best_global_step": self.state.best_global_step,
                            "best_model_checkpoint": self.state.best_model_checkpoint,
                            "best_metric": self.state.best_metric,
                            "log_history": self.state.log_history,
                        }, indent=2),
                        encoding="utf-8",
                    )
                elif fname == "adapter_config.json":
                    (ckpt_dir / fname).write_text(
                        json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 45, "use_rslora": True}, indent=2),
                        encoding="utf-8",
                    )
                else:
                    (ckpt_dir / fname).write_bytes(f"mock-{step}-{fname}".encode("utf-8"))
            return ckpt_dir

        def train(self, resume_from_checkpoint=None):
            self.resumed_from = resume_from_checkpoint
            start_step = 0
            if resume_from_checkpoint:
                state = json.loads((Path(resume_from_checkpoint) / "trainer_state.json").read_text(encoding="utf-8"))
                start_step = int(state["global_step"])
                self.state.best_global_step = state.get("best_global_step")
                self.state.best_metric = state.get("best_metric")
                self.state.best_model_checkpoint = state.get("best_model_checkpoint")
                self.state.log_history = list(state.get("log_history") or [])

            max_steps = getattr(self.args, "max_steps", None)
            total_steps = int(max_steps) if max_steps and int(max_steps) > 0 else max(ckpt_steps or (10,))
            save_steps = max(1, int(getattr(self.args, "save_steps", 5) or 5))
            eval_steps = max(1, int(getattr(self.args, "eval_steps", save_steps) or save_steps))
            logging_steps = max(1, int(getattr(self.args, "logging_steps", 1) or 1))
            base_lr = float(getattr(self.args, "learning_rate", 4e-5) or 4e-5)
            warmup_ratio = float(getattr(self.args, "warmup_ratio", 0.05) or 0.05)
            min_lr_rate = float((getattr(self.args, "lr_scheduler_kwargs", None) or {}).get("min_lr_rate", 0.1))

            wb_mod = sys.modules.get("wandb") if log_to_wandb else None
            use_dynamic_steps = log_to_wandb or verbose_steps
            steps_to_run = range(start_step + 1, total_steps + 1) if use_dynamic_steps else [s for s in ckpt_steps if s > start_step]

            last_train_loss = 0.9
            for step in steps_to_run:
                if step_delay_seconds > 0:
                    time.sleep(step_delay_seconds)
                self.state.global_step = step
                epoch = round(step / max(1, len(self.train_dataset)), 4)

                if use_dynamic_steps:
                    train_loss = round(0.85 + 1.05 * math.exp(-0.14 * step) + 0.02 * math.sin(step), 4)
                    grad_norm = round(0.55 * math.exp(-0.08 * step) + 0.18 + 0.03 * math.cos(step), 4)
                    lr = _compute_lr(step, total_steps, base_lr, warmup_ratio, min_lr_rate)
                else:
                    train_loss = 1.5 / step
                    grad_norm = 0.5 / step
                    lr = base_lr

                last_train_loss = train_loss
                train_entry = {
                    "step": step,
                    "epoch": epoch,
                    "loss": train_loss,
                    "learning_rate": lr,
                    "grad_norm": grad_norm,
                }
                self.state.log_history.append(train_entry)

                if step % logging_steps == 0 or not use_dynamic_steps:
                    if verbose_steps:
                        print(
                            f"[MOCK_TRAIN] step={step}/{total_steps} loss={train_loss:.4f} "
                            f"lr={lr:.2e} grad_norm={grad_norm:.4f} epoch={epoch:.3f}",
                            flush=True,
                        )
                    if wb_mod and getattr(wb_mod, "run", None) is not None:
                        wb_mod.log(
                            {
                                "train/loss": train_loss,
                                "train/learning_rate": lr,
                                "train/grad_norm": grad_norm,
                                "train/epoch": epoch,
                                "train/global_step": step,
                            },
                            step=step,
                        )

                is_eval_step = (step % eval_steps == 0) if use_dynamic_steps else (step in ckpt_steps)
                if is_eval_step:
                    if use_dynamic_steps:
                        eval_loss = round(0.78 + 0.92 * math.exp(-0.13 * step), 4)
                    else:
                        eval_loss = 1.1 / step
                    self._last_eval_loss = eval_loss
                    self.state.log_history.append({"step": step, "epoch": epoch, "eval_loss": eval_loss})
                    if self.state.best_metric is None or (
                        (best_step is None and eval_loss < self.state.best_metric) or step == best_step
                    ):
                        self.state.best_global_step = step
                        self.state.best_metric = eval_loss
                        self.state.best_model_checkpoint = str(Path(self.args.output_dir) / f"checkpoint-{step}")
                    if verbose_steps:
                        print(
                            f"[MOCK_EVAL] step={step}/{total_steps} eval_loss={eval_loss:.4f} "
                            f"best_step={self.state.best_global_step} best_eval_loss={self.state.best_metric:.4f}",
                            flush=True,
                        )
                    if wb_mod and getattr(wb_mod, "run", None) is not None:
                        wb_mod.log(
                            {
                                "eval/loss": eval_loss,
                                "train/epoch": epoch,
                                "train/global_step": step,
                            },
                            step=step,
                        )

                is_save_step = (step % save_steps == 0) if use_dynamic_steps else (step in ckpt_steps)
                if is_save_step:
                    if best_step is not None and best_step == step and self.state.best_model_checkpoint is None:
                        self.state.best_global_step = step
                        self.state.best_metric = self._last_eval_loss
                        self.state.best_model_checkpoint = str(Path(self.args.output_dir) / f"checkpoint-{step}")
                    self._save_checkpoint_dir(step)
                    for cb in self.callbacks:
                        cb.on_save(self.args, self.state, None)
                    if interrupt_after_step is not None and step >= interrupt_after_step:
                        raise SimulatedInterruptError(f"Simulated preemption after checkpoint-{step}")

            return types.SimpleNamespace(metrics={"train_loss": last_train_loss})

        def evaluate(self):
            wb_mod = sys.modules.get("wandb") if log_to_wandb else None
            metrics = {"eval_loss": self._last_eval_loss}
            if verbose_steps:
                print(f"[MOCK_FINAL_EVAL] eval_loss={self._last_eval_loss:.4f} at step={self.state.global_step}", flush=True)
            if wb_mod and getattr(wb_mod, "run", None) is not None:
                wb_mod.log({"eval/loss": self._last_eval_loss, "eval/final_loss": self._last_eval_loss})
            return metrics

        def save_model(self, path):
            dst = Path(path)
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "adapter_model.safetensors").write_bytes(b"mock-adapter")
            (dst / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 45, "use_rslora": True}, indent=2),
                encoding="utf-8",
            )

    fake_trl = types.ModuleType("trl")
    fake_trl.SFTConfig = FakeSFTConfig
    fake_trl.SFTTrainer = FakeSFTTrainer
    fake_ctu = types.ModuleType("trl.chat_template_utils")
    fake_ctu.get_training_chat_template = lambda tok: tok.chat_template
    fake_ctu.has_generation_markers = lambda tmpl: "<|im_start|>" in (tmpl or "")
    fake_trl.chat_template_utils = fake_ctu

    modules = {
        "torch": fake_torch,
        "unsloth": fake_unsloth,
        "fla": fake_fla,
        "transformers.models.qwen3_5": fake_q35_pkg,
        "transformers.models.qwen3_5.modeling_qwen3_5": fake_q35_mod,
        "datasets": fake_datasets,
        "trl": fake_trl,
        "trl.chat_template_utils": fake_ctu,
    }
    wandb_events = None
    if include_wandb:
        fake_wandb, wandb_events = _make_fake_wandb()
        modules["wandb"] = fake_wandb
    return modules, fake_model, wandb_events


@contextlib.contextmanager
def patch_mock_runtime(
    real_tokenizer,
    *,
    ckpt_steps=(5, 10),
    best_step: int | None = 5,
    gpu_name: str = "NVIDIA B300 (Mock)",
    gpu_vram_gb: float = 288.0,
    peak_vram_gb: float = 18.5,
    include_wandb: bool = True,
    log_to_wandb: bool = False,
    verbose_steps: bool = False,
    interrupt_after_step: int | None = None,
    step_delay_seconds: float = 0.0,
    generation_delay_seconds: float = 0.0,
):
    """Activate fake ML runtime modules and transformers torch-availability shims cleanly."""
    modules, fake_model, wandb_events = build_fake_ml_modules(
        real_tokenizer,
        ckpt_steps=ckpt_steps,
        best_step=best_step,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        peak_vram_gb=peak_vram_gb,
        include_wandb=include_wandb,
        log_to_wandb=log_to_wandb,
        verbose_steps=verbose_steps,
        interrupt_after_step=interrupt_after_step,
        step_delay_seconds=step_delay_seconds,
        generation_delay_seconds=generation_delay_seconds,
    )

    import transformers.tokenization_utils_base as tok_base
    import transformers.utils.import_utils as imp_utils

    orig_version = importlib.metadata.version

    def _fake_version(name: str) -> str:
        if name in {"trl", "datasets", "unsloth"}:
            return "mock-1.0"
        if name == "torch":
            return "2.10.0"
        return orig_version(name)

    with (
        mock.patch.dict(sys.modules, modules),
        mock.patch.object(importlib.metadata, "version", side_effect=_fake_version),
        mock.patch.object(imp_utils, "is_torch_available", lambda: True),
        mock.patch.object(tok_base, "is_torch_available", lambda: True),
        mock.patch.dict(
            imp_utils.BACKENDS_MAPPING,
            {"torch": (lambda: True, imp_utils.BACKENDS_MAPPING["torch"][1])},
        ),
    ):
        yield fake_model, wandb_events
