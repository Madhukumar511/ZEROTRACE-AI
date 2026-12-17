"""Multi-backend model loading and explicit VRAM/process cleanup for ZEROTRACE."""

from __future__ import annotations

import gc
import inspect
from typing import Any

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
)

import config


class ModelOOMError(RuntimeError):
    """Raised when loading a model exceeds available GPU VRAM."""


def _dtype_kwarg() -> str:
    """Use `dtype` on transformers >=5 if accepted, else `torch_dtype`."""
    try:
        major = int(str(transformers.__version__).split(".")[0])
        if major >= 5:
            return "dtype"
    except Exception:
        pass
    sig = inspect.signature(PreTrainedModel.from_pretrained)
    return "dtype" if "dtype" in sig.parameters else "torch_dtype"


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def load_tokenizer(model_id: str, revision: str | None = None, padding_side: str = "right"):
    """Load the exact pinned tokenizer and configure pad_token_id & padding_side."""
    kw: dict[str, Any] = {"use_fast": True}
    if revision:
        kw["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kw)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_fp16(
    model_id: str,
    revision: str | None = None,
    attn_implementation: str | None = None,
):
    """Load FP16 causal LM onto CUDA device 0 in eval mode."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for load_fp16(), but torch.cuda.is_available() is False.")
    kw: dict[str, Any] = {
        "device_map": {"": 0},
        _dtype_kwarg(): torch.float16,
    }
    if revision:
        kw["revision"] = revision
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        model.eval()
        return model
    except Exception as exc:
        if _is_oom_error(exc):
            unload()
            raise ModelOOMError(f"FP16 OOM while loading {model_id}@{revision}: {exc}") from exc
        raise


def load_seq2seq_fp16(
    model_id: str,
    revision: str | None = None,
    attn_implementation: str | None = None,
):
    """Load FP16 Seq2Seq model (e.g. DistilBART-XSum) onto CUDA device 0 in eval mode."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for load_seq2seq_fp16(), but torch.cuda.is_available() is False.")
    kw: dict[str, Any] = {
        "device_map": {"": 0},
        _dtype_kwarg(): torch.float16,
    }
    if revision:
        kw["revision"] = revision
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    try:
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kw)
        except (ValueError, TypeError):
            if "attn_implementation" in kw:
                kw.pop("attn_implementation", None)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kw)
            else:
                raise
        model.eval()
        return model
    except Exception as exc:
        if _is_oom_error(exc):
            unload()
            raise ModelOOMError(f"Seq2Seq OOM while loading {model_id}@{revision}: {exc}") from exc
        raise


def load_model_for_config(config_name: str, model_id: str | None = None, revision: str | None = None):
    """Dispatch model + tokenizer loading from `config.CONFIG_REGISTRY`."""
    if config_name not in config.CONFIG_REGISTRY:
        raise ValueError(
            f"Unsupported config_name '{config_name}'. Available active configs: {list(config.CONFIG_REGISTRY.keys())}."
        )
    cfg = config.CONFIG_REGISTRY[config_name]
    backend = str(cfg["backend"])
    resolved_id = str(model_id or cfg["model_id"])
    resolved_rev = str(revision) if revision is not None else (str(cfg["revision"]) if cfg.get("revision") else None)
    batch_size = int(cfg.get("batch_size", 1))
    attn_impl = str(cfg["attn_implementation"]) if cfg.get("attn_implementation") else None

    if backend == "transformers_causal":
        pad_side = "left" if batch_size > 1 else "right"
        tokenizer = load_tokenizer(resolved_id, resolved_rev, padding_side=pad_side)
        model = load_fp16(resolved_id, resolved_rev, attn_implementation=attn_impl)
        return model, tokenizer

    if backend == "transformers_seq2seq":
        tokenizer = load_tokenizer(resolved_id, resolved_rev, padding_side="right")
        model = load_seq2seq_fp16(resolved_id, resolved_rev, attn_implementation=attn_impl)
        return model, tokenizer

    if backend == "llama_cpp_server":
        from core.llama_backend import LlamaServerRunner

        runner = LlamaServerRunner(cfg)
        return runner, runner.tokenizer

    raise ValueError(f"Unknown backend '{backend}' for config '{config_name}'.")


def unload(model: Any = None, tokenizer: Any = None) -> None:
    """Release model / llama-server subprocess and reclaim CUDA cached memory."""
    if model is not None:
        close_fn = getattr(model, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
