"""Gate A environment verification script for ZEROTRACE.

Checks Python bitness, nvidia-smi, PyTorch CUDA availability, hybrid-graphics
device binding, bitsandbytes 4-bit NF4 CUDA execution, NVML telemetry support,
disk/VRAM headroom, and Windows power/charger state.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402


def _run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            encoding="utf-8",
            errors="replace",
        )
        output = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        return proc.returncode, output.strip()
    except Exception as exc:
        return -1, f"{type(exc).__name__}: {exc}"


def _check_python() -> dict:
    bits = struct.calcsize("P") * 8
    ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok = sys.version_info[:2] == (3, 11) and bits == 64
    return {
        "name": "Python 3.11 x64",
        "status": "PASS" if ok else "WARN" if bits == 64 else "FAIL",
        "detail": f"Python {ver} ({bits}-bit) at {sys.executable}",
        "fix": "" if ok else "Install Python 3.11 (64-bit) and recreate .venv using setup_windows.ps1.",
    }


def _check_nvidia_smi() -> dict:
    rc, out = _run_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if rc != 0:
        return {
            "name": "nvidia-smi & Driver",
            "status": "FAIL",
            "detail": out or "nvidia-smi failed",
            "fix": "Install or repair NVIDIA GeForce Game Ready / Studio drivers and ensure nvidia-smi is on PATH.",
        }
    _, full_out = _run_cmd(["nvidia-smi"])
    cuda_line = ""
    for line in full_out.splitlines():
        if "CUDA Version" in line:
            cuda_line = line.strip()
            break
    return {
        "name": "nvidia-smi & Driver",
        "status": "PASS",
        "detail": f"{out} | {cuda_line}",
        "fix": "",
    }


def _check_torch_cuda() -> dict:
    try:
        import torch
    except Exception as exc:
        return {
            "name": "PyTorch & CUDA",
            "status": "FAIL",
            "detail": f"import torch failed: {exc}",
            "fix": "pip install torch --index-url https://download.pytorch.org/whl/cu128",
        }

    cuda_avail = torch.cuda.is_available()
    cuda_ver = torch.version.cuda
    if not cuda_avail:
        return {
            "name": "PyTorch & CUDA",
            "status": "FAIL",
            "detail": f"torch {torch.__version__}, cuda_compiled={cuda_ver}, cuda_available=False",
            "fix": (
                "Reinstall CUDA PyTorch into .venv: "
                ".venv\\Scripts\\python.exe -m pip install --force-reinstall torch "
                "--index-url https://download.pytorch.org/whl/cu128"
            ),
        }

    dev_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    return {
        "name": "PyTorch & CUDA",
        "status": "PASS",
        "detail": (
            f"torch {torch.__version__}, cuda_compiled={cuda_ver}, "
            f"device='{dev_name}' ({total_gb:.2f} GB)"
        ),
        "fix": "",
    }


def _check_hybrid_graphics() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "name": "Hybrid-Graphics GPU Routing",
                "status": "FAIL",
                "detail": "CUDA unavailable; cannot confirm NVIDIA GPU execution.",
                "fix": "Fix PyTorch CUDA installation first.",
            }
        dev_name = torch.cuda.get_device_name(0)
        a = torch.randn((256, 256), device="cuda:0", dtype=torch.float16)
        b = torch.randn((256, 256), device="cuda:0", dtype=torch.float16)
        c = a @ b
        torch.cuda.synchronize()
        is_nvidia = "nvidia" in dev_name.lower() or "rtx" in dev_name.lower() or "geforce" in dev_name.lower()
        del a, b, c
        torch.cuda.empty_cache()
        return {
            "name": "Hybrid-Graphics GPU Routing",
            "status": "PASS" if is_nvidia else "FAIL",
            "detail": f"Active cuda:0 matmul executed on '{dev_name}'",
            "fix": "" if is_nvidia else "Set Windows Graphics / NVIDIA Control Panel to use High-Performance NVIDIA processor.",
        }
    except Exception as exc:
        return {
            "name": "Hybrid-Graphics GPU Routing",
            "status": "FAIL",
            "detail": f"CUDA compute check failed: {exc}",
            "fix": "Verify NVIDIA driver and CUDA runtime.",
        }


def _check_bitsandbytes() -> dict:
    try:
        import torch
        import bitsandbytes as bnb
    except Exception as exc:
        return {
            "name": "bitsandbytes 4-bit NF4",
            "status": "FAIL",
            "detail": f"Import failed: {type(exc).__name__}: {exc}",
            "fix": ".venv\\Scripts\\python.exe -m pip install --upgrade bitsandbytes",
        }

    if not torch.cuda.is_available():
        return {
            "name": "bitsandbytes 4-bit NF4",
            "status": "FAIL",
            "detail": f"bitsandbytes {bnb.__version__} imported, but CUDA is unavailable.",
            "fix": "Install CUDA PyTorch first.",
        }

    try:
        lin_fp16 = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16)
        lin_4bit = bnb.nn.Linear4bit(
            64,
            64,
            bias=False,
            compute_dtype=torch.float16,
            compress_statistics=True,
            quant_type="nf4",
        )
        lin_4bit.load_state_dict(lin_fp16.state_dict())
        lin_4bit = lin_4bit.to("cuda:0")
        x = torch.randn((2, 64), device="cuda:0", dtype=torch.float16)
        with torch.inference_mode():
            y = lin_4bit(x)
        torch.cuda.synchronize()
        shape = tuple(y.shape)
        dtype = str(y.dtype)
        del lin_fp16, lin_4bit, x, y
        torch.cuda.empty_cache()
        return {
            "name": "bitsandbytes 4-bit NF4",
            "status": "PASS",
            "detail": f"bitsandbytes {bnb.__version__} Linear4bit(nf4) CUDA forward OK -> shape={shape}, dtype={dtype}",
            "fix": "",
        }
    except Exception as exc:
        return {
            "name": "bitsandbytes 4-bit NF4",
            "status": "FAIL",
            "detail": f"bitsandbytes {bnb.__version__} 4-bit CUDA test failed: {type(exc).__name__}: {exc}",
            "fix": "Check CUDA compatibility with installed bitsandbytes wheel; inspect DLL loading error.",
        }


def _check_nvml() -> dict:
    try:
        import pynvml
    except Exception as exc:
        return {
            "name": "NVML Power & Energy",
            "status": "FAIL",
            "detail": f"pynvml import failed: {exc}",
            "fix": ".venv\\Scripts\\python.exe -m pip install nvidia-ml-py",
        }

    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode("utf-8", errors="replace")

        # Wake GPU before sampling (prevents cold D3 wake-up spike)
        try:
            _ = pynvml.nvmlDeviceGetPowerUsage(handle)
            time.sleep(0.3)
        except pynvml.NVMLError:
            pass

        power_status = "UNSUPPORTED"
        try:
            p_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            power_status = f"{p_mw / 1000.0:.2f} W"
        except pynvml.NVMLError as exc:
            power_status = f"UNSUPPORTED ({exc})"

        energy_status = "UNSUPPORTED"
        try:
            e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            time.sleep(0.5)
            e2 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            energy_status = f"SUPPORTED (0.5s delta={(e2 - e1) / 1000.0:.3f} J)"
        except pynvml.NVMLError as exc:
            energy_status = f"UNSUPPORTED ({exc})"

        limit_status = "N/A"
        try:
            lim_mw = pynvml.nvmlDeviceGetEnforcedPowerLimit(handle)
            limit_status = f"{lim_mw / 1000.0:.1f} W"
        except pynvml.NVMLError:
            try:
                lim_mw = pynvml.nvmlDeviceGetPowerManagementLimit(handle)
                limit_status = f"{lim_mw / 1000.0:.1f} W"
            except pynvml.NVMLError:
                pass

        temp_c = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        free_vram_gb = mem.free / (1024**3)
        pynvml.nvmlShutdown()

        both_failed = ("UNSUPPORTED" in power_status) and ("UNSUPPORTED" in energy_status)
        return {
            "name": "NVML Power & Energy",
            "status": "WARN" if both_failed else "PASS",
            "detail": (
                f"{gpu_name} | Power={power_status} | Counter={energy_status} | "
                f"EnforcedLimit={limit_status} | Temp={temp_c}C | FreeVRAM={free_vram_gb:.2f} GB"
            ),
            "fix": (
                "NVML energy/power unsupported on this GPU; energy will be marked UNAVAILABLE."
                if both_failed
                else ""
            ),
        }
    except Exception as exc:
        return {
            "name": "NVML Power & Energy",
            "status": "FAIL",
            "detail": f"NVML initialization failed: {exc}",
            "fix": "Ensure NVIDIA driver is running properly.",
        }


def _check_disk_and_vram() -> dict:
    usage = shutil.disk_usage(ROOT_DIR)
    free_disk_gb = usage.free / (1024**3)

    free_vram_gb = None
    total_vram_gb = None
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        free_vram_gb = mem.free / (1024**3)
        total_vram_gb = mem.total / (1024**3)
        pynvml.nvmlShutdown()
    except Exception:
        pass

    disk_ok = free_disk_gb >= config.REQUIRED_DISK_GB
    vram_ok = free_vram_gb is None or free_vram_gb >= config.REQUIRED_VRAM_GB
    status = "PASS" if (disk_ok and vram_ok) else "FAIL"
    vram_str = (
        f"{free_vram_gb:.2f}/{total_vram_gb:.2f} GB free"
        if free_vram_gb is not None
        else "unknown"
    )
    return {
        "name": "Disk & Free VRAM",
        "status": status,
        "detail": f"Disk free={free_disk_gb:.2f} GB (need >={config.REQUIRED_DISK_GB:.0f} GB), VRAM={vram_str}",
        "fix": "" if status == "PASS" else "Free up disk space or close GPU-consuming applications (browsers/games).",
    }


def _check_windows_power() -> dict:
    if platform.system() != "Windows":
        return {
            "name": "Windows Power & AC State",
            "status": "WARN",
            "detail": f"Non-Windows OS: {platform.system()}",
            "fix": "",
        }
    _, scheme_out = _run_cmd(["powercfg", "/getactivescheme"])
    _, batt_out = _run_cmd([
        "powershell",
        "-NoProfile",
        "-Command",
        "(Get-CimInstance Win32_Battery | Select-Object -First 1 | ForEach-Object { \"$($_.BatteryStatus):$($_.EstimatedChargeRemaining)%\" })",
    ])
    on_ac = batt_out.startswith("2:")
    is_balanced = "balanced" in scheme_out.lower()
    status = "PASS" if (on_ac and not is_balanced) else "WARN"
    notes = []
    if not on_ac:
        notes.append("Not confirmed on AC power (BatteryStatus != 2)")
    if is_balanced:
        notes.append("Power scheme is Balanced (recommend Best Performance for final runs)")
    return {
        "name": "Windows Power & AC State",
        "status": status,
        "detail": f"{scheme_out} | Battery={batt_out or 'N/A'}" + (f" ({'; '.join(notes)})" if notes else ""),
        "fix": "Plug in AC adapter and set Windows Power Mode to Best Performance before final runs." if status == "WARN" else "",
    }


def run_verification() -> tuple[int, dict]:
    checks = [
        _check_python(),
        _check_nvidia_smi(),
        _check_torch_cuda(),
        _check_hybrid_graphics(),
        _check_bitsandbytes(),
        _check_nvml(),
        _check_disk_and_vram(),
        _check_windows_power(),
    ]

    overall_fail = any(c["status"] == "FAIL" for c in checks)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "overall_status": "FAIL" if overall_fail else "PASS",
        "checks": checks,
    }

    lines = [
        "=" * 92,
        "ZEROTRACE — ENVIRONMENT VERIFICATION REPORT (GATE A)",
        f"Timestamp (UTC): {report['timestamp_utc']} | OS: {report['os']}",
        "=" * 92,
        f"{'CHECK':<30} | {'STATUS':<6} | DETAIL",
        "-" * 92,
    ]
    for c in checks:
        lines.append(f"{c['name']:<30} | {c['status']:<6} | {c['detail']}")
        if c["fix"]:
            lines.append(f"{'':<30} | {'FIX':<6} | {c['fix']}")
    lines.append("=" * 92)
    lines.append(f"GATE A RESULT: {report['overall_status']}")

    text_out = "\n".join(lines)
    print(text_out)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.ENV_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    config.ENV_REPORT_TXT.write_text(text_out + "\n", encoding="utf-8")

    return (1 if overall_fail else 0), report


if __name__ == "__main__":
    exit_code, _ = run_verification()
    sys.exit(exit_code)
