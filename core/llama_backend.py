"""Native CUDA llama.cpp server runner for GGUF energy and latency benchmarking."""

from __future__ import annotations

import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

import config
from core.summarizer import SummaryResult, build_prompt, detect_repetition, trim_to_first_sentence


def resolve_llama_server_exe() -> Path:
    """Locate `bin/llama_cpp/llama-server.exe` or `llama-server` on PATH."""
    if config.LLAMA_SERVER_EXE.exists():
        return config.LLAMA_SERVER_EXE
    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)
    raise FileNotFoundError(
        f"llama-server.exe not found at {config.LLAMA_SERVER_EXE} or on PATH. "
        "Run: .\\.venv\\Scripts\\python.exe scripts\\setup_llamacpp.py"
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _detect_flash_attn_args(exe_path: Path) -> list[str]:
    """Detect whether llama-server accepts `--flash-attn on` or `-fa`."""
    try:
        proc = subprocess.run([str(exe_path), "--help"], capture_output=True, text=True, timeout=10)
        help_txt = (proc.stdout or "") + (proc.stderr or "")
        if "--flash-attn" in help_txt:
            if "[on|off|auto]" in help_txt or "on|off|auto" in help_txt:
                return ["--flash-attn", "on"]
            return ["-fa"]
    except Exception:
        pass
    return []


class LlamaServerRunner:
    """Context-managed local `llama-server.exe` subprocess with CUDA GPU offload."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.exe_path = resolve_llama_server_exe()
        self.gguf_path = Path(
            hf_hub_download(
                repo_id=str(cfg["model_id"]),
                filename=str(cfg["gguf_filename"]),
                revision=str(cfg["revision"]),
            )
        )
        tok_id = str(cfg.get("tokenizer_model_id") or "Qwen/Qwen2.5-1.5B-Instruct")
        tok_rev = str(cfg.get("tokenizer_revision") or config.MODEL_REGISTRY[config.DEFAULT_MODEL_KEY]["revision"])
        self.tokenizer = AutoTokenizer.from_pretrained(tok_id, revision=tok_rev, use_fast=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._log_file = tempfile.NamedTemporaryFile(
            mode="w+",
            prefix=f"llama_server_{cfg['config_name']}_",
            suffix=".log",
            delete=False,
            encoding="utf-8",
            errors="replace",
        )
        self._log_path = Path(self._log_file.name)
        self._proc: subprocess.Popen | None = None
        self.cuda_offload_confirmed = False
        self._start()

    def _start(self) -> None:
        fa_args = _detect_flash_attn_args(self.exe_path)
        cmd = [
            str(self.exe_path),
            "-m",
            str(self.gguf_path),
            "-ngl",
            "99",
            "-c",
            "2048",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-lv",
            "4",
            *fa_args,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.exe_path.parent),
        )

        deadline = time.perf_counter() + 90.0
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                tail = self._read_log_tail()
                self.close()
                raise RuntimeError(
                    f"llama-server exited early (rc={self._proc.returncode}) for {self.cfg['config_name']}:\n{tail}"
                )
            try:
                resp = requests.get(f"{self.base_url}/health", timeout=1.0)
                if resp.status_code == 200:
                    log_txt = self._read_log_tail(max_chars=32000)
                    lower = log_txt.lower()
                    self.cuda_offload_confirmed = ("cuda" in lower or "rtx" in lower) and (
                        "cuda0" in lower or "offloaded" in lower or "device memory" in lower or "gpu" in lower
                    )
                    if not self.cuda_offload_confirmed:
                        raise RuntimeError(
                            f"llama-server started without confirmed CUDA GPU offload! Startup log:\n{log_txt[-2000:]}"
                        )
                    return
            except requests.RequestException:
                pass
            time.sleep(0.25)

        tail = self._read_log_tail()
        self.close()
        raise TimeoutError(f"Timed out waiting for llama-server /health on port {self.port}:\n{tail}")

    def _read_log_tail(self, max_chars: int = 4000) -> str:
        try:
            self._log_file.flush()
            return self._log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
        except Exception:
            return ""

    def _truncate_prompt_text(
        self,
        article_text: str,
        prompt_text: str,
        max_input_tokens: int,
    ) -> tuple[str, int, bool]:
        prompt_str = build_prompt(self.tokenizer, article_text, prompt_text=prompt_text)
        tok_ids = self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        if len(tok_ids) <= max_input_tokens:
            return prompt_str, len(tok_ids), False

        # Preserve chat template header & assistant suffix by trimming article tokens only
        empty_prompt = build_prompt(self.tokenizer, "", prompt_text=prompt_text)
        overhead = len(self.tokenizer(empty_prompt, add_special_tokens=False)["input_ids"])
        budget = max(16, max_input_tokens - overhead)
        art_ids = self.tokenizer(article_text, add_special_tokens=False)["input_ids"][:budget]
        trimmed_article = self.tokenizer.decode(art_ids, skip_special_tokens=True)
        bounded_prompt = build_prompt(self.tokenizer, trimmed_article, prompt_text=prompt_text)
        bounded_ids = self.tokenizer(bounded_prompt, add_special_tokens=False)["input_ids"]
        return bounded_prompt, len(bounded_ids), True

    def summarize_one(
        self,
        input_id: str,
        article_text: str,
        max_input_tokens: int = config.MAX_INPUT_TOKENS,
        max_new_tokens: int = config.MAX_NEW_TOKENS,
        prompt_text: str = config.PROMPT_TEXT,
        use_sentence_stop: bool = True,
    ) -> SummaryResult:
        try:
            prompt_str, input_tokens, input_truncated = self._truncate_prompt_text(
                article_text=article_text,
                prompt_text=prompt_text,
                max_input_tokens=max_input_tokens,
            )
            stop_seqs = ["<|im_end|>", "<|endoftext|>"]
            if use_sentence_stop:
                stop_seqs.append("\n")

            payload = {
                "prompt": prompt_str,
                "n_predict": int(max_new_tokens),
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "repeat_penalty": float(config.REPETITION_PENALTY),
                "cache_prompt": False,
                "stop": stop_seqs,
            }

            t0 = time.perf_counter()
            resp = requests.post(f"{self.base_url}/completion", json=payload, timeout=120)
            resp.raise_for_status()
            latency_s = max(1e-9, time.perf_counter() - t0)

            data = resp.json()
            raw_content = str(data.get("content") or "").strip()
            summary_text = trim_to_first_sentence(raw_content) if use_sentence_stop else raw_content

            timings = data.get("timings") or {}
            prompt_n = int(timings.get("prompt_n") or timings.get("tokens_evaluated") or input_tokens)
            pred_n = timings.get("predicted_n")
            if pred_n is None:
                pred_n = timings.get("tokens_predicted")
            output_tokens = (
                int(pred_n)
                if pred_n is not None
                else len(self.tokenizer(summary_text, add_special_tokens=False)["input_ids"])
            )

            pred_ms = timings.get("predicted_ms")
            gen_time_s = (float(pred_ms) / 1000.0) if (pred_ms and float(pred_ms) > 0) else latency_s
            decode_tps = output_tokens / gen_time_s if output_tokens > 0 else 0.0

            stop_type = str(data.get("stop_type") or "").lower()
            stopped_limit = bool(data.get("stopped_limit") or stop_type == "limit")
            stopped_eos = bool(data.get("stopped_eos") or data.get("stopped_word") or stop_type in ("eos", "word"))
            output_truncated = bool(stopped_limit and not stopped_eos and output_tokens >= max_new_tokens)

            return SummaryResult(
                input_id=input_id,
                generated_summary=summary_text,
                input_tokens=prompt_n,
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

    def close(self) -> None:
        if self._proc is not None:
            pid = self._proc.pid
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        try:
                            self._proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(pid)],
                                capture_output=True,
                                timeout=5,
                            )
            except Exception:
                pass
            self._proc = None
        try:
            self._log_file.close()
        except Exception:
            pass
        try:
            self._log_path.unlink(missing_ok=True)
        except Exception:
            pass
