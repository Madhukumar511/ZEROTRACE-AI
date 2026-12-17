"""CUDA-synchronised timing and PyTorch allocator memory helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def cuda_sync() -> None:
    """Synchronise active CUDA device if available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def reset_cuda_peak_memory() -> None:
    """Reset PyTorch CUDA peak memory statistics at the start of a run."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def get_cuda_memory_stats() -> dict[str, float | None]:
    """Return PyTorch CUDA memory stats in MiB (allocated, reserved, and peaks)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "allocated_mb": None,
                "reserved_mb": None,
                "max_allocated_mb": None,
                "max_reserved_mb": None,
            }
        mb = 1024.0 * 1024.0
        return {
            "allocated_mb": torch.cuda.memory_allocated() / mb,
            "reserved_mb": torch.cuda.memory_reserved() / mb,
            "max_allocated_mb": torch.cuda.max_memory_allocated() / mb,
            "max_reserved_mb": torch.cuda.max_memory_reserved() / mb,
        }
    except ImportError:
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "max_allocated_mb": None,
            "max_reserved_mb": None,
        }


def summarize_latencies(
    latencies_s: Sequence[float],
    output_tokens_list: Sequence[int],
    generate_times_s: Sequence[float],
    total_window_s: float,
) -> dict[str, float | None]:
    """Aggregate per-input latency, throughput, and decode tok/s across completed items."""
    n = len(latencies_s)
    if n == 0:
        return {
            "mean_latency_s": None,
            "median_latency_s": None,
            "p90_latency_s": None,
            "p95_latency_s": None,
            "throughput_summaries_per_s": None,
            "decode_tokens_per_s": None,
        }

    arr = np.asarray(latencies_s, dtype=float)
    total_gen_s = float(sum(generate_times_s)) if generate_times_s else 0.0
    total_out_toks = int(sum(output_tokens_list)) if output_tokens_list else 0

    return {
        "mean_latency_s": float(np.mean(arr)),
        "median_latency_s": float(np.median(arr)),
        "p90_latency_s": float(np.percentile(arr, 90)),
        "p95_latency_s": float(np.percentile(arr, 95)),
        "throughput_summaries_per_s": (n / total_window_s) if total_window_s > 0 else None,
        "decode_tokens_per_s": (total_out_toks / total_gen_s) if total_gen_s > 0 else None,
    }
