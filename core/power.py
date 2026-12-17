"""NVML GPU power/energy telemetry, trapezoid integration, and thermal/idle protocol.

Scope note: All power and energy metrics reported here are GPU-only telemetry
from NVML (`nvidia-ml-py`). They do not include CPU, RAM, display, storage,
or wall-plug laptop energy.
"""

from __future__ import annotations

import csv
import math
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import config

# ---------------------------------------------------------------------------
# Pure energy & telemetry maths (GPU-free, strictly unit-tested)
# ---------------------------------------------------------------------------


def mw_to_watts(mw: float) -> float:
    """Convert milliwatts to watts."""
    return float(mw) / 1000.0


def mj_to_joules(mj: float) -> float:
    """Convert millijoules to joules."""
    return float(mj) / 1000.0


def integrate_trapezoid(
    timestamps_s: Sequence[float],
    power_w: Sequence[float],
) -> float | None:
    """Integrate power (W) over timestamps (s) using the non-uniform trapezoidal rule.

    Returns None (`UNAVAILABLE`) for empty, single-sample, mismatched-length,
    non-finite, or non-positive duration inputs rather than fabricating 0.
    """
    if len(timestamps_s) != len(power_w) or len(timestamps_s) < 2:
        return None

    pairs: list[tuple[float, float]] = []
    for t, p in zip(timestamps_s, power_w):
        if t is None or p is None:
            return None
        tf, pf = float(t), float(p)
        if not (math.isfinite(tf) and math.isfinite(pf)):
            return None
        pairs.append((tf, pf))

    pairs.sort(key=lambda item: item[0])
    if pairs[-1][0] <= pairs[0][0]:
        return None

    energy_j = 0.0
    for i in range(len(pairs) - 1):
        t0, p0 = pairs[i]
        t1, p1 = pairs[i + 1]
        dt = t1 - t0
        if dt < 0:
            return None
        energy_j += 0.5 * (p0 + p1) * dt
    return energy_j


def compute_counter_energy_j(
    start_mj: int | float | None,
    end_mj: int | float | None,
) -> float | None:
    """Convert pre/post NVML cumulative energy counter readings (mJ) to joules."""
    if start_mj is None or end_mj is None:
        return None
    s_val = float(start_mj)
    e_val = float(end_mj)
    if not (math.isfinite(s_val) and math.isfinite(e_val)) or e_val < s_val:
        return None
    return (e_val - s_val) / 1000.0


def compute_net_energy_j(
    gross_j: float | None,
    idle_power_w: float | None,
    duration_s: float,
) -> float | None:
    """Subtract idle baseline energy (idle_power_w * duration_s) from gross energy."""
    if gross_j is None or idle_power_w is None or duration_s <= 0:
        return None
    if not (math.isfinite(gross_j) and math.isfinite(idle_power_w) and math.isfinite(duration_s)):
        return None
    return float(gross_j) - (float(idle_power_w) * float(duration_s))


def compute_discrepancy_pct(
    counter_j: float | None,
    integrated_j: float | None,
) -> float | None:
    """Compute signed percentage discrepancy: (integrated - counter) / counter * 100."""
    if counter_j is None or integrated_j is None or counter_j <= 0:
        return None
    if not (math.isfinite(counter_j) and math.isfinite(integrated_j)):
        return None
    return ((float(integrated_j) - float(counter_j)) / float(counter_j)) * 100.0


def is_power_spike(power_w: float, enforced_power_limit_w: float | None = None) -> bool:
    """Detect physically impossible NVML wake-up spikes (e.g. cold D3 590 W glitch)."""
    limit = enforced_power_limit_w if (enforced_power_limit_w and enforced_power_limit_w > 0) else config.FALLBACK_POWER_LIMIT_W
    threshold = max(config.SPIKE_ABS_FLOOR_W, config.SPIKE_TDP_MULT * limit)
    return float(power_w) > threshold


def is_counter_plausible(
    counter_j: float | None,
    duration_s: float,
    enforced_power_limit_w: float | None,
    idle_counter_implied_w: float | None = None,
    integrated_j: float | None = None,
) -> tuple[bool, str]:
    """Validate whether nvmlDeviceGetTotalEnergyConsumption is physically plausible.

    Rejects counters whose benchmark or idle implied average wattage exceeds
    `COUNTER_PLAUSIBLE_TDP_MULT * enforced_power_limit_w`, or whose reading diverges
    from the 100 ms trapezoidal power integral by more than
    `COUNTER_CROSSCHECK_MAX_DIVERGENCE` (25%).
    """
    if counter_j is None or duration_s <= 0 or not (math.isfinite(counter_j) and math.isfinite(duration_s)):
        return False, "NVML hardware energy counter returned missing or non-positive window duration."

    limit_w = (
        enforced_power_limit_w
        if (enforced_power_limit_w and enforced_power_limit_w > 0)
        else config.FALLBACK_POWER_LIMIT_W
    )
    max_plausible_w = config.COUNTER_PLAUSIBLE_TDP_MULT * limit_w
    implied_w = float(counter_j) / float(duration_s)

    reasons: list[str] = []
    if implied_w > max_plausible_w:
        reasons.append(
            f"benchmark counter implied {implied_w:.1f} W (> {config.COUNTER_PLAUSIBLE_TDP_MULT:.2f}x "
            f"enforced {limit_w:.0f} W limit)"
        )
    if (
        idle_counter_implied_w is not None
        and math.isfinite(idle_counter_implied_w)
        and idle_counter_implied_w > max_plausible_w
    ):
        reasons.append(
            f"idle baseline counter implied {idle_counter_implied_w:.1f} W (> {config.COUNTER_PLAUSIBLE_TDP_MULT:.2f}x "
            f"enforced {limit_w:.0f} W limit)"
        )
    if (
        integrated_j is not None
        and math.isfinite(integrated_j)
        and integrated_j > 0.0
    ):
        rel_div = abs(float(counter_j) - float(integrated_j)) / float(integrated_j)
        if rel_div > config.COUNTER_CROSSCHECK_MAX_DIVERGENCE:
            reasons.append(
                f"crosscheck divergence {rel_div * 100.0:.1f}% vs 100ms trapezoid ({float(counter_j):.1f} J vs "
                f"{float(integrated_j):.1f} J, > {config.COUNTER_CROSSCHECK_MAX_DIVERGENCE * 100.0:.0f}%)"
            )

    if reasons:
        return (
            False,
            "NVML hardware counter is implausible ("
            + "; ".join(reasons)
            + "); falling back to trapezoid integration while preserving raw counter reading.",
        )
    return True, ""


def decode_throttle_reasons(bitmask: int) -> list[str]:
    """Decode non-idle NVML clock throttle / event bitmask flags."""
    # Ignore bit 0x1 (GpuIdle) because idle clocks are expected between kernels
    flags = [
        (0x2, "ApplicationsClocksSetting"),
        (0x4, "SwPowerCap"),
        (0x8, "HwSlowdown"),
        (0x10, "SyncBoost"),
        (0x20, "SwThermalSlowdown"),
        (0x40, "HwThermalSlowdown"),
        (0x80, "HwPowerBrakeSlowdown"),
        (0x100, "DisplayClockSetting"),
    ]
    return [name for bit, name in flags if bitmask & bit]


# ---------------------------------------------------------------------------
# Dataclasses & NVML Monitor
# ---------------------------------------------------------------------------


@dataclass
class PowerSummary:
    duration_s: float
    primary_energy_method: str
    gross_energy_counter_j: float | None
    gross_energy_integrated_j: float | None
    gross_energy_primary_j: float | None
    energy_discrepancy_pct: float | None
    mean_power_w: float | None
    sample_count: int
    spike_outlier_count: int
    start_temp_c: float | None
    end_temp_c: float | None
    max_temp_c: float | None
    throttle_events_count: int
    throttle_reasons_seen: list[str] = field(default_factory=list)
    nvml_mem_used_before_mb: float | None = None
    nvml_mem_used_peak_mb: float | None = None
    nvml_mem_total_mb: float | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)


def _run_powershell_query(ps_cmd: str) -> str:
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
            errors="replace",
        )
        return proc.stdout.strip()
    except Exception:
        return ""


def collect_environment_snapshot(nvml_monitor: "NVMLPowerMonitor | None" = None) -> dict[str, Any]:
    """Collect hardware, software, driver, power plan, and AC charger state."""
    import torch

    def _safe_ver(mod_name: str) -> str:
        try:
            m = __import__(mod_name)
            return str(getattr(m, "__version__", "installed"))
        except Exception:
            return "unavailable"

    power_mode = "unknown"
    charger_state = "unknown"
    if platform.system() == "Windows":
        try:
            p = subprocess.run(
                ["powercfg", "/getactivescheme"],
                capture_output=True,
                text=True,
                timeout=10,
                encoding="utf-8",
                errors="replace",
            )
            power_mode = p.stdout.strip() or "unknown"
        except Exception:
            pass
        batt = _run_powershell_query(
            "(Get-CimInstance Win32_Battery | Select-Object -First 1 | ForEach-Object { \"$($_.BatteryStatus):$($_.EstimatedChargeRemaining)%\" })"
        )
        if batt:
            status_code = batt.split(":")[0]
            charger_state = f"AC_Connected ({batt})" if status_code == "2" else f"On_Battery_Or_Other ({batt})"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    driver_ver = "unavailable"
    enforced_limit_w = None
    nvml_total_mb = None
    sm_clk = None
    mem_clk = None
    temp_c = None

    own_mon = False
    mon = nvml_monitor
    if mon is None:
        mon = NVMLPowerMonitor()
        own_mon = True

    if mon.available:
        driver_ver = mon.driver_version or "unavailable"
        enforced_limit_w = mon.enforced_power_limit_w
        snap = mon.read_snapshot()
        gpu_name = mon.gpu_name or gpu_name
        nvml_total_mb = mon.total_vram_mb
        sm_clk = snap.get("sm_clock_mhz")
        mem_clk = snap.get("mem_clock_mhz")
        temp_c = snap.get("temp_c")

    if own_mon:
        mon.close()

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "os_version": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_name": platform.processor() or "unknown",
        "gpu_name": gpu_name,
        "driver_version": driver_ver,
        "cuda_version": str(torch.version.cuda or "unavailable"),
        "torch_version": str(torch.__version__),
        "transformers_version": _safe_ver("transformers"),
        "bitsandbytes_version": _safe_ver("bitsandbytes"),
        "pynvml_version": _safe_ver("pynvml"),
        "power_mode": power_mode,
        "charger_state": charger_state,
        "enforced_power_limit_w": enforced_limit_w,
        "nvml_total_vram_mb": nvml_total_mb,
        "initial_temp_c": temp_c,
        "initial_sm_clock_mhz": sm_clk,
        "initial_mem_clock_mhz": mem_clk,
        "power_polling_supported": int(mon.power_supported),
        "energy_counter_supported": int(mon.energy_counter_supported),
    }


class NVMLPowerMonitor:
    """Threaded 100 ms NVML power/thermal monitor paired with hardware energy counter."""

    def __init__(self, gpu_index: int = 0, poll_interval_s: float = config.POWER_POLL_INTERVAL_S):
        self.gpu_index = gpu_index
        self.poll_interval_s = poll_interval_s
        self.available = False
        self.power_supported = False
        self.energy_counter_supported = False
        self.gpu_name: str | None = None
        self.driver_version: str | None = None
        self.enforced_power_limit_w: float | None = None
        self.total_vram_mb: float | None = None
        self._pynvml = None
        self._handle = None

        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._phase = "benchmark"
        self._samples: list[dict[str, Any]] = []
        self._t_start = 0.0
        self._counter_start_mj: int | None = None
        self._mem_before_mb: float | None = None
        self._idle_counter_implied_w: float | None = None

        self._init_nvml()

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            drv = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(drv, bytes):
                drv = drv.decode("utf-8", errors="replace")

            self._pynvml = pynvml
            self._handle = handle
            self.available = True
            self.gpu_name = str(name)
            self.driver_version = str(drv)

            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self.total_vram_mb = mem.total / (1024.0 * 1024.0)
            except pynvml.NVMLError:
                pass

            # Note: nvmlDeviceGetPowerManagementLimit can raise NotSupported on RTX 4050 laptop;
            # check nvmlDeviceGetEnforcedPowerLimit first.
            for fn_name in ("nvmlDeviceGetEnforcedPowerLimit", "nvmlDeviceGetPowerManagementLimit"):
                fn = getattr(pynvml, fn_name, None)
                if fn is not None:
                    try:
                        self.enforced_power_limit_w = mw_to_watts(fn(handle))
                        break
                    except pynvml.NVMLError:
                        continue

            self.wake_gpu()

            try:
                _ = pynvml.nvmlDeviceGetPowerUsage(handle)
                self.power_supported = True
            except pynvml.NVMLError:
                self.power_supported = False

            try:
                _ = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                self.energy_counter_supported = True
            except pynvml.NVMLError:
                self.energy_counter_supported = False

        except Exception:
            self.available = False

    def wake_gpu(self) -> None:
        """Issue one discardable NVML query + short settle to flush Optimus D3 wake glitches."""
        if not self.available or self._pynvml is None or self._handle is None:
            return
        try:
            _ = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
            time.sleep(0.3)
        except Exception:
            pass

    def close(self) -> None:
        if self.available and self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self.available = False

    def read_snapshot(self) -> dict[str, Any]:
        """Read a single point-in-time NVML telemetry sample."""
        if not self.available or self._pynvml is None or self._handle is None:
            return {}
        nvml = self._pynvml
        h = self._handle
        snap: dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}

        if self.power_supported:
            try:
                pw = mw_to_watts(nvml.nvmlDeviceGetPowerUsage(h))
                snap["power_w"] = pw
                snap["is_spike_outlier"] = int(is_power_spike(pw, self.enforced_power_limit_w))
            except nvml.NVMLError:
                snap["power_w"] = None
                snap["is_spike_outlier"] = 0
        else:
            snap["power_w"] = None
            snap["is_spike_outlier"] = 0

        if self.energy_counter_supported:
            try:
                snap["energy_counter_mj"] = float(nvml.nvmlDeviceGetTotalEnergyConsumption(h))
            except nvml.NVMLError:
                snap["energy_counter_mj"] = None
        else:
            snap["energy_counter_mj"] = None

        try:
            snap["temp_c"] = float(nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU))
        except nvml.NVMLError:
            snap["temp_c"] = None

        try:
            snap["sm_clock_mhz"] = int(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM))
            snap["mem_clock_mhz"] = int(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_MEM))
        except nvml.NVMLError:
            snap["sm_clock_mhz"] = None
            snap["mem_clock_mhz"] = None

        try:
            util = nvml.nvmlDeviceGetUtilizationRates(h)
            snap["gpu_util_pct"] = int(util.gpu)
            snap["mem_util_pct"] = int(util.memory)
        except nvml.NVMLError:
            snap["gpu_util_pct"] = None
            snap["mem_util_pct"] = None

        try:
            mem = nvml.nvmlDeviceGetMemoryInfo(h)
            snap["nvml_mem_used_mb"] = mem.used / (1024.0 * 1024.0)
        except nvml.NVMLError:
            snap["nvml_mem_used_mb"] = None

        try:
            snap["throttle_reasons"] = int(nvml.nvmlDeviceGetCurrentClocksThrottleReasons(h))
        except nvml.NVMLError:
            snap["throttle_reasons"] = 0

        return snap

    def wait_for_cooldown(
        self,
        target_c: float = config.COOLDOWN_TARGET_C,
        max_wait_s: float = config.COOLDOWN_MAX_WAIT_S,
    ) -> dict[str, Any]:
        """Wait until GPU temperature drops <= target_c or max_wait_s expires."""
        if not self.available:
            return {"start_temp_c": None, "end_temp_c": None, "waited_s": 0.0, "timed_out": False}
        t0 = time.perf_counter()
        start_temp = self.read_snapshot().get("temp_c")
        cur_temp = start_temp
        timed_out = False
        while cur_temp is not None and cur_temp > target_c:
            if (time.perf_counter() - t0) >= max_wait_s:
                timed_out = True
                break
            time.sleep(1.0)
            cur_temp = self.read_snapshot().get("temp_c")
        return {
            "start_temp_c": start_temp,
            "end_temp_c": cur_temp,
            "waited_s": time.perf_counter() - t0,
            "timed_out": timed_out,
        }

    def measure_idle_baseline(self, duration_s: float = config.IDLE_BASELINE_SECONDS) -> dict[str, Any]:
        """Measure idle GPU power for `duration_s` with the model already resident."""
        if duration_s <= 0 or not self.available:
            return {
                "duration_s": 0.0,
                "idle_power_w": None,
                "idle_counter_implied_w": None,
                "samples": [],
            }
        self.start(phase="idle")
        time.sleep(duration_s)
        summary = self.stop()
        idle_cnt_w = (
            (summary.gross_energy_counter_j / summary.duration_s)
            if (summary.gross_energy_counter_j is not None and summary.duration_s > 0)
            else None
        )
        self._idle_counter_implied_w = idle_cnt_w
        return {
            "duration_s": summary.duration_s,
            "idle_power_w": summary.mean_power_w,
            "idle_counter_implied_w": idle_cnt_w,
            "samples": summary.samples,
        }

    def start(self, phase: str = "benchmark") -> None:
        """Start background NVML polling and capture initial energy counter."""
        self._phase = phase
        self._samples = []
        self.wake_gpu()

        snap0 = self.read_snapshot()
        self._mem_before_mb = snap0.get("nvml_mem_used_mb")
        self._counter_start_mj = None
        if self.available and self.energy_counter_supported and self._pynvml and self._handle:
            try:
                self._counter_start_mj = int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
            except Exception:
                self._counter_start_mj = None

        self._t_start = time.perf_counter()
        self._stop_event = threading.Event()

        def _poll_loop() -> None:
            while self._stop_event and not self._stop_event.is_set():
                rel_t = time.perf_counter() - self._t_start
                snap = self.read_snapshot()
                if snap:
                    snap["rel_time_s"] = rel_t
                    snap["phase"] = self._phase
                    self._samples.append(snap)
                self._stop_event.wait(self.poll_interval_s)

        if self.available:
            self._thread = threading.Thread(target=_poll_loop, daemon=True)
            self._thread.start()

    def stop(self) -> PowerSummary:
        """Stop background polling and compute counter + trapezoid energy summaries."""
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        duration_s = max(0.0, time.perf_counter() - self._t_start)
        counter_end_mj: int | None = None
        if self.available and self.energy_counter_supported and self._pynvml and self._handle:
            try:
                counter_end_mj = int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
            except Exception:
                counter_end_mj = None

        # Append final closing sample if available so the integration spans the full window
        if self.available:
            end_snap = self.read_snapshot()
            if end_snap:
                end_snap["rel_time_s"] = duration_s
                end_snap["phase"] = self._phase
                self._samples.append(end_snap)

        warnings: list[dict[str, str]] = []
        valid_ts: list[float] = []
        valid_pw: list[float] = []
        spike_count = 0
        temps: list[float] = []
        mem_peaks: list[float] = []
        throttle_events = 0
        reasons_seen: set[str] = set()

        for s in self._samples:
            if s.get("temp_c") is not None:
                temps.append(float(s["temp_c"]))
            if s.get("nvml_mem_used_mb") is not None:
                mem_peaks.append(float(s["nvml_mem_used_mb"]))
            reasons = decode_throttle_reasons(int(s.get("throttle_reasons") or 0))
            if reasons:
                throttle_events += 1
                reasons_seen.update(reasons)

            if s.get("is_spike_outlier"):
                spike_count += 1
                continue
            if s.get("power_w") is not None and s.get("rel_time_s") is not None:
                valid_ts.append(float(s["rel_time_s"]))
                valid_pw.append(float(s["power_w"]))

        gross_counter_j = compute_counter_energy_j(self._counter_start_mj, counter_end_mj)
        gross_integrated_j = integrate_trapezoid(valid_ts, valid_pw)
        mean_power_w = (sum(valid_pw) / len(valid_pw)) if valid_pw else None
        discrepancy_pct = compute_discrepancy_pct(gross_counter_j, gross_integrated_j)

        if spike_count > 0:
            warnings.append(
                {
                    "code": "POWER_SPIKE_DETECTED",
                    "severity": "WARN",
                    "message": (
                        f"Excluded {spike_count} NVML wake-up power spike sample(s) exceeding "
                        f"{max(config.SPIKE_ABS_FLOOR_W, config.SPIKE_TDP_MULT * (self.enforced_power_limit_w or config.FALLBACK_POWER_LIMIT_W)):.0f} W from trapezoid integration."
                    ),
                }
            )

        # Decide primary energy method honestly
        if gross_counter_j is not None:
            idle_w_check = self._idle_counter_implied_w if self._phase != "idle" else None
            plausible, reason = is_counter_plausible(
                gross_counter_j,
                duration_s,
                self.enforced_power_limit_w,
                idle_counter_implied_w=idle_w_check,
                integrated_j=gross_integrated_j if self._phase != "idle" else None,
            )
            if plausible:
                primary_method = "nvml_energy_counter"
                gross_primary_j = gross_counter_j
            else:
                if self._phase != "idle":
                    if "crosscheck divergence" in reason:
                        warnings.append(
                            {
                                "code": "COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE",
                                "severity": "WARN",
                                "message": reason,
                            }
                        )
                    if "enforced" in reason:
                        warnings.append(
                            {
                                "code": "COUNTER_IMPLAUSIBLE_EXCEEDS_TDP",
                                "severity": "WARN",
                                "message": reason,
                            }
                        )
                if gross_integrated_j is not None:
                    primary_method = "trapezoid_fallback_counter_implausible"
                    gross_primary_j = gross_integrated_j
                else:
                    primary_method = "UNAVAILABLE"
                    gross_primary_j = None
        elif gross_integrated_j is not None:
            primary_method = "trapezoid_power_polling"
            gross_primary_j = gross_integrated_j
        else:
            primary_method = "UNAVAILABLE"
            gross_primary_j = None
            warnings.append(
                {
                    "code": "ENERGY_UNAVAILABLE",
                    "severity": "WARN",
                    "message": (
                        "Neither NVML energy counter nor power polling produced valid GPU energy readings. "
                        "Use an external AC wattmeter for whole-system measurements."
                    ),
                }
            )

        if self._phase == "benchmark":
            if duration_s < config.MIN_WINDOW_WARN_S:
                warnings.append(
                    {
                        "code": "SHORT_WINDOW",
                        "severity": "WARN",
                        "message": (
                            f"Timed window was {duration_s:.1f} s (< {config.MIN_WINDOW_WARN_S:.0f} s); "
                            "NVML readings are ~1 s averaged and short runs have higher uncertainty."
                        ),
                    }
                )
            if len(valid_pw) < config.MIN_SAMPLES_WARN:
                warnings.append(
                    {
                        "code": "FEW_SAMPLES",
                        "severity": "WARN",
                        "message": f"Collected only {len(valid_pw)} valid power samples (< {config.MIN_SAMPLES_WARN}).",
                    }
                )
            if discrepancy_pct is not None and abs(discrepancy_pct) > config.DISCREPANCY_WARN_PCT:
                warnings.append(
                    {
                        "code": "ENERGY_CROSSCHECK_GAP",
                        "severity": "WARN",
                        "message": (
                            f"NVML counter ({gross_counter_j:.2f} J) and 100 ms trapezoid integral "
                            f"({gross_integrated_j:.2f} J) differ by {discrepancy_pct:+.1f}% "
                            f"(exceeds {config.DISCREPANCY_WARN_PCT:.0f}% threshold)."
                        ),
                    }
                )
            if throttle_events > 0:
                warnings.append(
                    {
                        "code": "THERMAL_OR_POWER_THROTTLE",
                        "severity": "WARN",
                        "message": f"Observed {throttle_events} NVML throttle sample(s): {sorted(reasons_seen)}.",
                    }
                )

        return PowerSummary(
            duration_s=duration_s,
            primary_energy_method=primary_method,
            gross_energy_counter_j=gross_counter_j,
            gross_energy_integrated_j=gross_integrated_j,
            gross_energy_primary_j=gross_primary_j,
            energy_discrepancy_pct=discrepancy_pct,
            mean_power_w=mean_power_w,
            sample_count=len(valid_pw),
            spike_outlier_count=spike_count,
            start_temp_c=temps[0] if temps else None,
            end_temp_c=temps[-1] if temps else None,
            max_temp_c=max(temps) if temps else None,
            throttle_events_count=throttle_events,
            throttle_reasons_seen=sorted(reasons_seen),
            nvml_mem_used_before_mb=self._mem_before_mb,
            nvml_mem_used_peak_mb=max(mem_peaks) if mem_peaks else self._mem_before_mb,
            nvml_mem_total_mb=self.total_vram_mb,
            samples=self._samples,
            warnings=warnings,
        )


def write_power_samples_csv(samples: Sequence[dict[str, Any]], csv_path: Path) -> Path:
    """Persist raw NVML power/thermal samples for a run to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_utc",
        "rel_time_s",
        "phase",
        "power_w",
        "energy_counter_mj",
        "temp_c",
        "sm_clock_mhz",
        "mem_clock_mhz",
        "gpu_util_pct",
        "mem_util_pct",
        "nvml_mem_used_mb",
        "throttle_reasons",
        "is_spike_outlier",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in samples:
            writer.writerow({k: row.get(k) for k in fieldnames})
    return csv_path
