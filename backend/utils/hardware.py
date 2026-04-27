"""
backend/utils/hardware.py
GPU / CPU power and device detection utilities.
Gracefully degrades when pynvml is not installed or no GPU is present.
"""

import torch

try:
    import pynvml
    _NVML_AVAILABLE = True
except ImportError:
    _NVML_AVAILABLE = False

# CPU TDP fallback (W) — reasonable desktop / laptop average
_CPU_TDP_WATTS = 65.0


def get_best_device() -> str:
    """Return 'cuda' if a CUDA-capable GPU is present, else 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_gpu_power_watts() -> float:
    """
    Query the first NVIDIA GPU's current power draw (Watts).
    Returns CPU TDP fallback if pynvml is unavailable or no GPU found.
    """
    if _NVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            milliwatts = pynvml.nvmlDeviceGetPowerUsage(handle)
            return milliwatts / 1000.0
        except Exception:
            pass
    return _CPU_TDP_WATTS


def get_hardware_info() -> dict:
    """Return a summary dict for the /health endpoint."""
    info = {
        "device": get_best_device(),
        "cuda_available": torch.cuda.is_available(),
        "nvml_available": _NVML_AVAILABLE,
        "cpu_fallback_tdp_w": _CPU_TDP_WATTS,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_total_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 2
        )
    return info
