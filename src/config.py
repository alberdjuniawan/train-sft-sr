"""Konfigurasi SFT terpadu dengan profil B300, A100, dan GPU kecil (smoke test)."""

from __future__ import annotations

import netrc
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse


HARDWARE_PROFILES: dict[str, dict] = {
    "b300": {
        "model_id": "aitf-ub-b2-2026/ub-sr-all-cpt",
        "max_vram_gb": 1000.0,
        "max_seq_length": 12288,
        "lora_r": 32,
        "lora_alpha": 45,
        "lr": 4e-5,
        "micro_bs": 8,
        "grad_acc": 4,
        "eval_bs": 8,
        "optim": "adamw_torch_fused",
        "use_gradient_checkpointing": True,
        "dataloader_num_workers": 4,
        "dataloader_pin_memory": True,
        "dataset_num_proc": min(16, os.cpu_count() or 4),
        "require_bf16": True,
        "require_fla": True,
    },
    "a100": {
        "model_id": "aitf-ub-b2-2026/ub-sr-all-cpt",
        "max_vram_gb": 1000.0,
        "max_seq_length": 12288,
        "lora_r": 32,
        "lora_alpha": 45,
        "lr": 4e-5,
        "micro_bs": 2,
        "grad_acc": 4,
        "eval_bs": 2,
        "optim": "adamw_8bit",
        "use_gradient_checkpointing": True,
        "dataloader_num_workers": 2,
        "dataloader_pin_memory": True,
        "dataset_num_proc": min(8, os.cpu_count() or 2),
        "require_bf16": True,
        "require_fla": True,
    },
    "small_gpu": {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "max_vram_gb": 1000.0,
        "max_seq_length": 8192,
        "lora_r": 16,
        "lora_alpha": 32,
        "lr": 2e-5,
        "micro_bs": 1,
        "grad_acc": 4,
        "eval_bs": 1,
        "optim": "adamw_8bit",
        "use_gradient_checkpointing": True,
        "dataloader_num_workers": 2,
        "dataloader_pin_memory": True,
        "dataset_num_proc": min(4, os.cpu_count() or 2),
        "require_bf16": False,
        "require_fla": False,
    },
}


@dataclass
class ContentExpertConfig:
    profile: str = "b300"
    smoke_test: bool = False
    seed: int = 42
    validation_seed: int = 43
    model_id: str | None = None
    run_name: str | None = None
    wandb_base_url: str = "https://api.forge.coreweave.com"
    wandb_project: str = "aitf-sr5-sft"
    smoke_wandb_project: str = "aitf-sr5-sft-smoke"
    wandb_entity: str | None = "nevadakenzie-brawijaya-university"
    wandb_mode: str = "online"
    enable_wandb_ckpt_artifact: bool = True
    base_work_dir: str = "./outputs/runs"
    max_vram_gb: float | None = None
    max_seq_length: int | None = None

    lora_r: int | None = None
    lora_alpha: int | None = None
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    epochs: float = 1.0
    max_steps: int = -1
    micro_bs: int | None = None
    grad_acc: int | None = None
    eval_bs: int | None = None
    validation_records: int = 140

    lr: float | None = None
    warmup_ratio: float = 0.05
    min_lr_rate: float = 0.1
    optim: str | None = None
    use_gradient_checkpointing: bool | None = None
    dataloader_num_workers: int | None = None
    dataloader_pin_memory: bool | None = None
    dataset_num_proc: int | None = None
    require_bf16: bool | None = None
    require_fla: bool | None = None

    eval_save_steps: int = 100
    save_total_limit: int = 5
    logging_steps: int = 10
    neftune_noise_alpha: float = 5.0
    skip_synthetic_initial: bool = True

    def __post_init__(self):
        if self.profile not in HARDWARE_PROFILES:
            raise ValueError(f"Profil tidak dikenal: {self.profile}. Pilih dari {sorted(HARDWARE_PROFILES)}")
        defaults = HARDWARE_PROFILES[self.profile]
        for key, value in defaults.items():
            if getattr(self, key) is None:
                setattr(self, key, value)

        if self.run_name is None:
            self.run_name = (
                f"sft-smoke-{self.profile}"
                if self.smoke_test
                else f"sft-mixed-tim2-tim5-{self.profile}"
            )

        if self.smoke_test:
            if self.wandb_project == "aitf-sr5-sft":
                self.wandb_project = self.smoke_wandb_project
            if self.max_steps == -1:
                self.max_steps = 10
            if self.profile != "small_gpu":
                self.model_id = "Qwen/Qwen3.5-0.8B"
            self.grad_acc = min(self.grad_acc, 2)
            self.eval_save_steps = 5
            self.save_total_limit = 2
            self.logging_steps = 1

    @property
    def work_dir(self) -> str:
        return os.path.join(self.base_work_dir, self.run_name)

    @property
    def ckpt_dir(self) -> str:
        return os.path.join(self.work_dir, "checkpoints")

    @property
    def adapter_dir(self) -> str:
        return os.path.join(self.work_dir, "best_adapter")

    def ensure_dirs(self, final_weights: bool = False) -> None:
        adapter_dir = os.path.join(
            self.work_dir, "final_adapter" if final_weights else "best_adapter"
        )
        for path in (self.work_dir, self.ckpt_dir, adapter_dir):
            os.makedirs(path, exist_ok=True)


def resolve_hf_token(token: str | None = None) -> str | None:
    """Resolve HF token from explicit arg, env var, or cached `hf auth login` token."""
    direct = (token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if direct:
        return direct
    try:
        from huggingface_hub import get_token

        cached = (get_token() or "").strip()
        if cached:
            return cached
    except Exception:
        pass
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    token_file = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token")).expanduser()
    if token_file.is_file():
        saved = token_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    return None


def _netrc_wandb_hosts() -> dict[str, str]:
    """Return {host: token} entries from netrc without raising on missing/invalid files."""
    netrc_path = Path(os.environ.get("NETRC", Path.home() / ".netrc")).expanduser()
    if not netrc_path.is_file():
        return {}
    try:
        parsed = netrc.netrc(str(netrc_path))
        return {host: auth[2] for host, auth in parsed.hosts.items() if auth and auth[2]}
    except Exception:
        return {}


def has_wandb_auth(base_url: str | None = None) -> bool:
    """Return True if W&B credentials exist via WANDB_API_KEY or CLI login (`wandb login`)."""
    if os.environ.get("WANDB_API_KEY", "").strip():
        return True
    hosts = _netrc_wandb_hosts()
    if not hosts:
        return False
    target_url = (base_url or os.environ.get("WANDB_BASE_URL") or "").strip()
    if target_url:
        host = urlparse(target_url).hostname or target_url
        if host in hosts:
            return True
    return any(host == "api.wandb.ai" or "wandb" in host or "coreweave" in host for host in hosts)


def configure_wandb_env(
    cfg: ContentExpertConfig,
    cli_project: str | None = None,
    cli_entity: str | None = None,
) -> tuple[str | None, str, str]:
    """Configure fixed online W&B settings supporting both env vars and existing `wandb login`."""
    env_project = os.environ.get("WANDB_PROJECT", "").strip()
    if cli_project:
        project = cli_project
    elif env_project and not (cfg.smoke_test and env_project == "aitf-sr5-sft"):
        project = env_project
    else:
        project = cfg.wandb_project

    hosts = _netrc_wandb_hosts()
    cfg_host = urlparse(cfg.wandb_base_url).hostname or "api.forge.coreweave.com"
    explicit_base_url = os.environ.get("WANDB_BASE_URL", "").strip()
    has_env_key = bool(os.environ.get("WANDB_API_KEY", "").strip())
    env_entity = os.environ.get("WANDB_ENTITY", "").strip()

    if explicit_base_url:
        base_url = explicit_base_url
        entity = cli_entity or env_entity or cfg.wandb_entity
    elif has_env_key or cfg_host in hosts:
        base_url = cfg.wandb_base_url
        entity = cli_entity or env_entity or cfg.wandb_entity
    elif "api.wandb.ai" in hosts:
        # User ran standard `wandb login` (api.wandb.ai): use their logged-in account cleanly.
        base_url = "https://api.wandb.ai"
        entity = cli_entity or env_entity or None
    else:
        base_url = cfg.wandb_base_url
        entity = cli_entity or env_entity or cfg.wandb_entity

    cfg.wandb_base_url = base_url
    cfg.wandb_project = project
    cfg.wandb_entity = entity

    os.environ["WANDB_BASE_URL"] = base_url
    os.environ["WANDB_PROJECT"] = project
    os.environ["WANDB_MODE"] = cfg.wandb_mode
    if entity:
        os.environ["WANDB_ENTITY"] = entity
    else:
        os.environ.pop("WANDB_ENTITY", None)

    return entity, project, base_url


def setup_cuda_and_precision(max_vram_gb: float = 1000.0) -> bool:
    """Configure CUDA allocator and detect native BF16 capability (>= SM 8.0)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch

    if not torch.cuda.is_available():
        return False

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if max_vram_gb > 0 and total_gb > max_vram_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_vram_gb / total_gb), 0)

    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()
