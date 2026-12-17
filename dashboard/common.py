"""Shared formatting, synthetic-data warnings, and empty-state helpers for dashboard pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import streamlit as st


def render_synthetic_banner(is_synthetic_db: bool, runs: Sequence[dict[str, Any]] | None = None) -> None:
    """Display a prominent warning whenever SYNTHETIC fixture data is active or present."""
    has_synth_row = bool(
        runs
        and any(
            int(r.get("is_synthetic", 0) or 0) == 1
            or str(r.get("run_tier", "")).upper() == "SYNTHETIC"
            for r in runs
        )
    )
    if is_synthetic_db or has_synth_row:
        st.error(
            "⚠️ **SYNTHETIC DEMO DATA — NOT REAL GPU MEASUREMENTS.** "
            "Values shown here come from `results/SYNTHETIC_fixture.db` for UI verification only and never appear in real results views."
        )


def render_scope_caption() -> None:
    st.markdown(
        '<div class="mg-scope-strip">'
        '<span class="mg-pill mg-pill-blue">GPU-ONLY TELEMETRY (NVML)</span>'
        '<span>Excludes CPU, RAM, display, storage, and AC wall power. Primary VRAM: NVML device peak.</span>'
        '<span class="mg-pill">Sign: negative % = reduction · positive % = increase</span>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(db_path: Path) -> None:
    st.markdown(
        f'<div class="mg-glass-card">'
        f'<div class="mg-section-eyebrow">NO BENCHMARK TELEMETRY YET</div>'
        f'<div class="mg-prose-title">Database <code>{db_path.name}</code> has no recorded runs</div>'
        f'<div class="mg-section-desc">Execute one of the CLI commands below or launch an experiment from the Run Experiment tab.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
Run one of the commands below from the project root (or use the **Run Experiment** page):

```powershell
# Run all 5 optimization strategies in counterbalanced schedule
python run_benchmark.py --config all --n 30 --reps 3

# Run specific strategies
python run_benchmark.py --config fp16_baseline,fp16_batched,gguf_q4km --n 30 --reps 2

# Run DistilBART-XSum only
python run_benchmark.py --config distilbart_xsum --n 30 --reps 2
```
"""
    )


def fmt_val(val: float | None, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "UNAVAILABLE"
    return f"{val:.{digits}f}{(' ' + suffix) if suffix else ''}"


def fmt_mean_sd(summary: dict[str, Any], unit: str = "", digits: int = 2) -> str:
    mean_v = summary.get("mean")
    if mean_v is None:
        return "UNAVAILABLE"
    sd_v = summary.get("sd")
    n = summary.get("n", 0)
    unit_txt = f" {unit}" if unit else ""
    if n >= 2 and sd_v is not None:
        return f"{mean_v:.{digits}f} ± {sd_v:.{digits}f}{unit_txt}"
    return f"{mean_v:.{digits}f}{unit_txt}"


def tier_badge_text(tier: str | None) -> str:
    t = str(tier or "unknown").lower()
    if t == "pilot":
        return "PILOT — NOT FINAL"
    if t == "synthetic":
        return "SYNTHETIC DEMO"
    return t.upper()
