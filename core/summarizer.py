"""Controlled prompt formatting, safe sentence stopping, and batched/single generation."""

from __future__ import annotations

import copy
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

import config
from core.timing_memory import cuda_sync

_ABBREV_TOKENS = re.compile(
    r"^(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|No|Inc|Ltd|Jan|Feb|Aug|Sept|Oct|Nov|Dec|U\.S|U\.K|U\.N|E\.U)\.$",
    re.IGNORECASE,
)
_SINGLE_INITIAL_RE = re.compile(r"^[A-Z]\.$")


@dataclass
class SummaryResult:
    input_id: str
    generated_summary: str
    input_tokens: int
    output_tokens: int
    input_truncated: bool
    output_truncated: bool
    is_empty: bool
    has_repetition: bool
    latency_s: float
    generate_time_s: float
    decode_tokens_per_s: float
    status: str
    error_message: str = ""


def build_prompt(
    tokenizer,
    article_text: str,
    prompt_text: str = config.PROMPT_TEXT,
    system_prompt: str = config.SYSTEM_PROMPT,
) -> str:
    """Format an article using the model's native chat template."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{prompt_text}\n\nText:\n{article_text}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def detect_repetition(text: str) -> bool:
    """Flag degenerate n-gram loops in generated summaries."""
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) < 8:
        return False
    four_grams = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
    if any(cnt >= 3 for cnt in four_grams.values()):
        return True
    three_grams = Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2))
    if any(cnt >= 4 for cnt in three_grams.values()):
        return True
    if len(words) >= 16 and (len(set(words)) / len(words)) < 0.35:
        return True
    return False


def _find_clean_sentence_end_idx(text: str, min_words: int = 5) -> int | None:
    """Return index right after the first clean sentence terminator, or None.

    Ignores decimal numbers (e.g. 3.5), common abbreviations (Mr., Dr., U.S.),
    and single-letter initials.
    """
    if not text:
        return None
    for match in re.finditer(r"([.!?])(?:\s+|\n|$)", text):
        punct = match.group(1)
        end_pos = match.start(1) + 1
        prefix = text[:end_pos]
        if len(re.findall(r"\b\w+\b", prefix)) < min_words:
            continue
        if punct == ".":
            # Skip decimals like 1.5 or 14.8bn
            if end_pos < len(text) and text[end_pos : end_pos + 1].isdigit():
                continue
            if end_pos >= 2 and text[end_pos - 2].isdigit() and (end_pos < len(text) and not text[end_pos].isspace()):
                continue
            last_tok = prefix.split()[-1] if prefix.split() else ""
            if _ABBREV_TOKENS.match(last_tok) or _SINGLE_INITIAL_RE.match(last_tok):
                continue
        return end_pos
    return None


def has_clean_sentence_end(text: str, min_words: int = 5) -> bool:
    """Return True if `text` contains a complete, non-abbreviation sentence boundary."""
    return _find_clean_sentence_end_idx(text, min_words=min_words) is not None


def trim_to_first_sentence(text: str, min_words: int = 5) -> str:
    """Trim trailing extra sentences after the first clean sentence terminator."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    # Always stop at first newline paragraph break if present after content
    first_line = cleaned.split("\n")[0].strip()
    idx = _find_clean_sentence_end_idx(first_line, min_words=min_words)
    if idx is not None:
        return first_line[:idx].strip()
    return first_line


class SafeSentenceStoppingCriteria(StoppingCriteria):
    """Stop generation once every sequence in the batch hits EOS or a clean sentence end."""

    def __init__(
        self,
        tokenizer,
        prompt_len: int,
        min_new_tokens: int = 8,
    ):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.min_new_tokens = min_new_tokens
        self.eos_id = tokenizer.eos_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[1] - self.prompt_len)
        if gen_len < self.min_new_tokens:
            return False
        for row_idx in range(input_ids.shape[0]):
            gen_ids = input_ids[row_idx, self.prompt_len :]
            if self.eos_id is not None and (gen_ids == self.eos_id).any().item():
                continue
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            if not has_clean_sentence_end(text):
                return False
        return True


def _prepare_generation_config(
    model,
    tokenizer,
    max_new_tokens: int,
    *,
    num_beams: int | None = None,
    min_new_tokens: int | None = None,
):
    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = config.DO_SAMPLE
    gen_cfg.repetition_penalty = config.REPETITION_PENALTY
    gen_cfg.max_new_tokens = max_new_tokens
    gen_cfg.max_length = None
    gen_cfg.min_new_tokens = min_new_tokens
    gen_cfg.min_length = None
    if num_beams is not None:
        gen_cfg.num_beams = num_beams
    for attr in ("temperature", "top_p", "top_k", "typical_p"):
        if hasattr(gen_cfg, attr):
            setattr(gen_cfg, attr, None)
    if gen_cfg.pad_token_id is None:
        gen_cfg.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    return gen_cfg


def summarize_one(
    model,
    tokenizer,
    input_id: str,
    text: str,
    max_input_tokens: int = config.MAX_INPUT_TOKENS,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    prompt_text: str = config.PROMPT_TEXT,
    backend: str = "transformers_causal",
    use_sentence_stop: bool = False,
) -> SummaryResult:
    """Run controlled batch_size=1 deterministic summarisation across backends."""
    if backend == "llama_cpp_server":
        return model.summarize_one(
            input_id=input_id,
            article_text=text,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
            prompt_text=prompt_text,
            use_sentence_stop=use_sentence_stop,
        )

    try:
        is_seq2seq = backend == "transformers_seq2seq"
        if is_seq2seq:
            # DistilBART-XSum was fine-tuned on raw articles without chat instructions
            prompt_str = text
            add_special = True
            gen_cfg = _prepare_generation_config(
                model,
                tokenizer,
                max_new_tokens=max_new_tokens,
                num_beams=1,
                min_new_tokens=5,
            )
        else:
            prompt_str = build_prompt(tokenizer, text, prompt_text=prompt_text)
            add_special = False
            gen_cfg = _prepare_generation_config(model, tokenizer, max_new_tokens=max_new_tokens)

        untruncated_len = len(tokenizer(prompt_str, add_special_tokens=add_special)["input_ids"])
        input_truncated = untruncated_len > max_input_tokens

        cuda_sync()
        t_start = time.perf_counter()

        inputs = tokenizer(
            prompt_str,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
            add_special_tokens=add_special,
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[1])

        stop_criteria = None
        if use_sentence_stop and not is_seq2seq:
            stop_criteria = StoppingCriteriaList([SafeSentenceStoppingCriteria(tokenizer, prompt_len=input_tokens)])

        cuda_sync()
        t_gen_start = time.perf_counter()
        with torch.inference_mode():
            gen_kwargs: dict[str, Any] = {"generation_config": gen_cfg}
            if stop_criteria is not None:
                gen_kwargs["stopping_criteria"] = stop_criteria
            output_ids = model.generate(**inputs, **gen_kwargs)
        cuda_sync()
        t_gen_end = time.perf_counter()

        gen_slice = output_ids[0] if is_seq2seq else output_ids[0][input_tokens:]
        raw_tokens = int(gen_slice.shape[0])
        decoded = tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
        summary_text = trim_to_first_sentence(decoded) if use_sentence_stop else decoded

        cuda_sync()
        t_end = time.perf_counter()

        eos_id = tokenizer.eos_token_id
        last_tok = int(gen_slice[-1].item()) if raw_tokens > 0 else None
        output_truncated = bool(
            (not use_sentence_stop)
            and raw_tokens >= max_new_tokens
            and (eos_id is None or last_tok != eos_id)
        )
        output_tokens = raw_tokens if not use_sentence_stop else len(tokenizer(summary_text, add_special_tokens=False)["input_ids"])
        if is_seq2seq:
            # Exclude leading decoder_start/pad token if present in seq2seq count
            pad_id = tokenizer.pad_token_id
            if pad_id is not None:
                output_tokens = int((gen_slice != pad_id).sum().item())

        latency_s = max(1e-9, t_end - t_start)
        gen_time_s = max(1e-9, t_gen_end - t_gen_start)
        decode_tps = output_tokens / gen_time_s if output_tokens > 0 else 0.0

        return SummaryResult(
            input_id=input_id,
            generated_summary=summary_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_truncated=input_truncated,
            output_truncated=output_truncated,
            is_empty=(len(summary_text) == 0),
            has_repetition=detect_repetition(summary_text),
            latency_s=latency_s,
            generate_time_s=gen_time_s,
            decode_tokens_per_s=decode_tps,
            status="COMPLETED",
        )
    except torch.cuda.OutOfMemoryError as exc:
        return SummaryResult(
            input_id=input_id,
            generated_summary="",
            input_tokens=0,
            output_tokens=0,
            input_truncated=False,
            output_truncated=False,
            is_empty=True,
            has_repetition=False,
            latency_s=0.0,
            generate_time_s=0.0,
            decode_tokens_per_s=0.0,
            status="OOM",
            error_message=str(exc),
        )
    except Exception as exc:
        return SummaryResult(
            input_id=input_id,
            generated_summary="",
            input_tokens=0,
            output_tokens=0,
            input_truncated=False,
            output_truncated=False,
            is_empty=True,
            has_repetition=False,
            latency_s=0.0,
            generate_time_s=0.0,
            decode_tokens_per_s=0.0,
            status="FAILED",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def summarize_batch(
    model,
    tokenizer,
    indexed_rows: Sequence[tuple[int, dict[str, str]]],
    batch_size: int = 8,
    max_input_tokens: int = config.MAX_INPUT_TOKENS,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    prompt_text: str = config.PROMPT_TEXT,
    use_sentence_stop: bool = True,
) -> list[tuple[int, dict[str, str], SummaryResult]]:
    """Length-bucketed batched causal generation with left-padding and amortized timing."""
    if not indexed_rows:
        return []

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    gen_cfg = _prepare_generation_config(model, tokenizer, max_new_tokens=max_new_tokens)

    # Pre-format and bucket by prompt token length to minimize padding waste
    prepped: list[tuple[int, dict[str, str], str, int, bool]] = []
    for orig_idx, row in indexed_rows:
        p_str = build_prompt(tokenizer, row["text"], prompt_text=prompt_text)
        raw_len = len(tokenizer(p_str, add_special_tokens=False)["input_ids"])
        clipped_len = min(raw_len, max_input_tokens)
        prepped.append((orig_idx, row, p_str, clipped_len, raw_len > max_input_tokens))

    prepped.sort(key=lambda item: item[3])

    results_by_orig_idx: dict[int, tuple[int, dict[str, str], SummaryResult]] = {}

    for start in range(0, len(prepped), batch_size):
        chunk = prepped[start : start + batch_size]
        prompts = [c[2] for c in chunk]
        try:
            cuda_sync()
            t_start = time.perf_counter()

            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
                add_special_tokens=False,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            padded_prompt_len = int(enc["input_ids"].shape[1])

            stop_criteria = None
            if use_sentence_stop:
                stop_criteria = StoppingCriteriaList(
                    [SafeSentenceStoppingCriteria(tokenizer, prompt_len=padded_prompt_len)]
                )

            cuda_sync()
            t_gen_start = time.perf_counter()
            with torch.inference_mode():
                gen_kwargs: dict[str, Any] = {"generation_config": gen_cfg}
                if stop_criteria is not None:
                    gen_kwargs["stopping_criteria"] = stop_criteria
                output_ids = model.generate(**enc, **gen_kwargs)
            cuda_sync()
            t_gen_end = time.perf_counter()

            decoded_list: list[tuple[str, int, bool]] = []
            for i in range(len(chunk)):
                gen_slice = output_ids[i, padded_prompt_len:]
                raw_text = tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
                trimmed = trim_to_first_sentence(raw_text) if use_sentence_stop else raw_text

                # Count actual generated tokens up to first EOS (not sibling wait padding)
                gen_list = gen_slice.tolist()
                valid_toks = 0
                hit_eos = False
                for tid in gen_list:
                    if pad_id is not None and tid == pad_id and eos_id != pad_id:
                        continue
                    valid_toks += 1
                    if eos_id is not None and tid == eos_id:
                        hit_eos = True
                        break
                if use_sentence_stop and trimmed:
                    tok_count = len(tokenizer(trimmed, add_special_tokens=False)["input_ids"])
                else:
                    tok_count = valid_toks
                out_trunc = bool((not use_sentence_stop) and (not hit_eos) and valid_toks >= max_new_tokens)
                decoded_list.append((trimmed, tok_count, out_trunc))

            cuda_sync()
            t_end = time.perf_counter()

            n_chunk = len(chunk)
            batch_lat_s = max(1e-9, t_end - t_start)
            batch_gen_s = max(1e-9, t_gen_end - t_gen_start)
            amort_lat_s = batch_lat_s / n_chunk
            amort_gen_s = batch_gen_s / n_chunk

            for (orig_idx, row, _, in_toks, in_trunc), (sum_txt, out_toks, out_trunc) in zip(chunk, decoded_list):
                results_by_orig_idx[orig_idx] = (
                    orig_idx,
                    row,
                    SummaryResult(
                        input_id=row["input_id"],
                        generated_summary=sum_txt,
                        input_tokens=in_toks,
                        output_tokens=out_toks,
                        input_truncated=in_trunc,
                        output_truncated=out_trunc,
                        is_empty=(len(sum_txt) == 0),
                        has_repetition=detect_repetition(sum_txt),
                        latency_s=amort_lat_s,
                        generate_time_s=amort_gen_s,
                        decode_tokens_per_s=(out_toks / amort_gen_s) if out_toks > 0 else 0.0,
                        status="COMPLETED",
                    ),
                )
        except torch.cuda.OutOfMemoryError as exc:
            for orig_idx, row, *_ in chunk:
                results_by_orig_idx[orig_idx] = (
                    orig_idx,
                    row,
                    SummaryResult(
                        input_id=row["input_id"],
                        generated_summary="",
                        input_tokens=0,
                        output_tokens=0,
                        input_truncated=False,
                        output_truncated=False,
                        is_empty=True,
                        has_repetition=False,
                        latency_s=0.0,
                        generate_time_s=0.0,
                        decode_tokens_per_s=0.0,
                        status="OOM",
                        error_message=str(exc),
                    ),
                )
        except Exception as exc:
            for orig_idx, row, *_ in chunk:
                results_by_orig_idx[orig_idx] = (
                    orig_idx,
                    row,
                    SummaryResult(
                        input_id=row["input_id"],
                        generated_summary="",
                        input_tokens=0,
                        output_tokens=0,
                        input_truncated=False,
                        output_truncated=False,
                        is_empty=True,
                        has_repetition=False,
                        latency_s=0.0,
                        generate_time_s=0.0,
                        decode_tokens_per_s=0.0,
                        status="FAILED",
                        error_message=f"{type(exc).__name__}: {exc}",
                    ),
                )

    return [results_by_orig_idx[idx] for idx, _ in indexed_rows]
