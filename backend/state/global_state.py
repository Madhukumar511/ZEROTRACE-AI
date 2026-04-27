"""
backend/state/global_state.py
Thread-safe singleton holding the currently loaded model and tokenizer.
Only one model is active at a time; all routes read/write through this module.
"""

from __future__ import annotations
import threading
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class _ModelState:
    """Encapsulates all mutable model state in one place."""
    model: Optional[Any] = None
    tokenizer: Optional[Any] = None
    model_name: str = "None"
    params_b: float = 7.0          # default fallback for math-only mode
    framework: str = "none"        # "pytorch" | "keras" | "weights_only" | "none"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ------------------------------------------------------------------ #
    def update(
        self,
        model: Any,
        tokenizer: Any,
        model_name: str,
        params_b: float,
        framework: str = "pytorch",
    ) -> None:
        """Atomically replace the loaded model."""
        with self._lock:
            self.model = model
            self.tokenizer = tokenizer
            self.model_name = model_name
            self.params_b = params_b
            self.framework = framework

    def clear(self) -> None:
        """Release references so the GC can free GPU/CPU memory."""
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.model_name = "None"
            self.params_b = 7.0
            self.framework = "none"

    @property
    def has_runnable_model(self) -> bool:
        """True only when inference is actually possible."""
        return self.model is not None and self.tokenizer is not None

    def snapshot(self) -> dict:
        """Return a plain-dict summary safe to serialise."""
        return {
            "model_name": self.model_name,
            "params_b": self.params_b,
            "framework": self.framework,
            "has_runnable_model": self.has_runnable_model,
        }


# Module-level singleton — import this everywhere
model_state = _ModelState()


# ---------------------------------------------------------------------------
# Real-time metrics state  (written by engine route, read by SSE endpoint)
# ---------------------------------------------------------------------------

@dataclass
class _MetricsState:
    """
    Lightweight state shared between the engine runner and the SSE stream.

    phase values
    ------------
    "idle"      — no optimization running
    "baseline"  — measuring the unoptimized model
    "optimizing"— the optimized phase is running (CPU expected to drop)
    "complete"  — both phases finished; snapshot values are valid
    """
    phase:         str   = "idle"
    baseline_cpu:  float = 0.0
    optimized_cpu: float = 0.0
    baseline_kwh:  float = 0.0
    optimized_kwh: float = 0.0
    strategy_name: str   = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set_phase(self, phase: str, **kwargs) -> None:
        with self._lock:
            self.phase = phase
            for k, v in kwargs.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    def snapshot(self) -> dict:
        return {
            "phase":         self.phase,
            "baseline_cpu":  self.baseline_cpu,
            "optimized_cpu": self.optimized_cpu,
            "baseline_kwh":  self.baseline_kwh,
            "optimized_kwh": self.optimized_kwh,
            "strategy_name": self.strategy_name,
        }


metrics_state = _MetricsState()
