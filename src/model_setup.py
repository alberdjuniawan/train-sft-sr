"""Loader model Qwen3.5 16-bit Unsloth dan adapter LoRA khusus language_model."""

from __future__ import annotations

import json
import re
from pathlib import Path

try:
    from .config import ContentExpertConfig, resolve_hf_token
except ImportError:
    from config import ContentExpertConfig, resolve_hf_token


def _coerce_int_ids(value) -> list[int]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[int] = []
        for item in value:
            out.extend(_coerce_int_ids(item))
        return out
    try:
        return [int(value)]
    except (TypeError, ValueError):
        return []


def _verified_vocab_token_id(tokenizer, token: str) -> int | None:
    if tokenizer is None:
        return None
    added_enc = getattr(tokenizer, "added_tokens_encoder", None)
    if isinstance(added_enc, dict) and token in added_enc:
        return int(added_enc[token])
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
            if isinstance(vocab, dict):
                return int(vocab[token]) if token in vocab else None
        except Exception:
            pass
    conv_id = getattr(tokenizer, "convert_tokens_to_ids", None)
    conv_tok = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(conv_id) and callable(conv_tok):
        try:
            tok_id = conv_id(token)
            unk_id = getattr(tokenizer, "unk_token_id", None)
            if isinstance(tok_id, int) and tok_id >= 0 and tok_id != unk_id and conv_tok(tok_id) == token:
                return int(tok_id)
        except Exception:
            return None
    return None


def resolve_chatml_eos_token_ids(tokenizer, model=None) -> list[int]:
    """Return ordered deduplicated EOS token IDs including ChatML <|im_end|> and <|endoftext|>."""
    candidates: list[int] = []
    im_end_id = _verified_vocab_token_id(tokenizer, "<|im_end|>")
    if im_end_id is not None:
        candidates.append(im_end_id)
    candidates.extend(_coerce_int_ids(getattr(tokenizer, "eos_token_id", None)))
    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        candidates.extend(_coerce_int_ids(getattr(gen_cfg, "eos_token_id", None)))
        cfg = getattr(model, "config", None)
        candidates.extend(_coerce_int_ids(getattr(cfg, "eos_token_id", None)))
        text_cfg = getattr(cfg, "text_config", None)
        candidates.extend(_coerce_int_ids(getattr(text_cfg, "eos_token_id", None)))
    endo_id = _verified_vocab_token_id(tokenizer, "<|endoftext|>")
    if endo_id is not None:
        candidates.append(endo_id)

    seen: set[int] = set()
    ordered: list[int] = []
    for tok_id in candidates:
        if tok_id not in seen:
            seen.add(tok_id)
            ordered.append(tok_id)
    return ordered


def resolve_chatml_stop_strings(tokenizer) -> list[str]:
    """Return verified ChatML turn-boundary stop strings present in the tokenizer vocab."""
    return [
        tok
        for tok in ("<|im_end|>", "<|im_start|>")
        if _verified_vocab_token_id(tokenizer, tok) is not None
    ]


def ensure_chatml_eos_configs(model_dir: Path | str, tokenizer=None) -> dict:
    """Normalize ChatML EOS settings in tokenizer_config.json and generation_config.json."""
    target = Path(model_dir)
    tc_path = target / "tokenizer_config.json"
    gc_path = target / "generation_config.json"

    im_end_id = _verified_vocab_token_id(tokenizer, "<|im_end|>")
    endo_id = _verified_vocab_token_id(tokenizer, "<|endoftext|>")
    pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None

    tc_data = json.loads(tc_path.read_text(encoding="utf-8")) if tc_path.is_file() else None
    if isinstance(tc_data, dict):
        decoder = tc_data.get("added_tokens_decoder") or {}
        for raw_id, meta in decoder.items():
            content = meta.get("content") if isinstance(meta, dict) else None
            if content == "<|im_end|>" and im_end_id is None:
                im_end_id = int(raw_id)
            elif content == "<|endoftext|>" and endo_id is None:
                endo_id = int(raw_id)
            elif pad_id is None and content == tc_data.get("pad_token"):
                pad_id = int(raw_id)

    updated_tc = False
    if isinstance(tc_data, dict) and im_end_id is not None and tc_data.get("eos_token") != "<|im_end|>":
        tc_data["eos_token"] = "<|im_end|>"
        tc_path.write_text(json.dumps(tc_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        updated_tc = True

    gc_data = json.loads(gc_path.read_text(encoding="utf-8")) if gc_path.is_file() else {}
    raw_eos: list[int] = []
    if im_end_id is not None:
        raw_eos.append(im_end_id)
    raw_eos.extend(_coerce_int_ids(gc_data.get("eos_token_id")))
    if endo_id is not None:
        raw_eos.append(endo_id)

    dedup_eos: list[int] = []
    for tok_id in raw_eos:
        if tok_id not in dedup_eos:
            dedup_eos.append(tok_id)

    updated_gc = False
    if dedup_eos:
        desired = dedup_eos[0] if len(dedup_eos) == 1 else dedup_eos
        if gc_data.get("eos_token_id") != desired or not gc_path.is_file():
            gc_data["eos_token_id"] = desired
            if pad_id is not None and "pad_token_id" not in gc_data:
                gc_data["pad_token_id"] = int(pad_id)
            gc_path.write_text(json.dumps(gc_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            updated_gc = True

    return {
        "updated_tokenizer_config": updated_tc,
        "updated_generation_config": updated_gc,
        "eos_token_id": gc_data.get("eos_token_id"),
    }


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
