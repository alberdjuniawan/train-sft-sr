"""Loader model Qwen3.5 16-bit Unsloth dan adapter LoRA khusus language_model."""

from __future__ import annotations

import re

try:
    from .config import ContentExpertConfig, resolve_hf_token
except ImportError:
    from config import ContentExpertConfig, resolve_hf_token


def load_model_and_tokenizer(
    cfg: ContentExpertConfig,
    use_bf16: bool,
    adapter_path: str | None = None,
):
    """Load base model via FastModel 16-bit and attach language-only RsLoRA."""
    import torch
    import unsloth  # noqa: F401 - must be imported before transformers/peft
    from unsloth import FastModel

    model_source = adapter_path if adapter_path else cfg.model_id
    gc_mode = bool(cfg.use_gradient_checkpointing)

    hf_token = resolve_hf_token()
    model, processor = FastModel.from_pretrained(
        model_name=model_source,
        max_seq_length=cfg.max_seq_length,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=False,
        use_gradient_checkpointing=gc_mode,
        random_state=cfg.seed,
        **({"token": hf_token} if hf_token else {}),
    )

    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if adapter_path is None:
        lora_regex = r".*language_model.*\.(" + "|".join(map(re.escape, cfg.target_modules)) + r")$"

        model = FastModel.get_peft_model(
            model,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            use_rslora=True,
            target_modules=lora_regex,
            use_gradient_checkpointing=gc_mode,
            random_state=cfg.seed,
        )

        visual_trainable = sum(
            p.numel() for n, p in model.named_parameters() if p.requires_grad and "visual" in n
        )
        assert visual_trainable == 0, "Parameter visual tidak boleh ikut dilatih!"

    return model, tok
