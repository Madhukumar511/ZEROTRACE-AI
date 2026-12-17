"""ZEROTRACE Streamlit Dashboard Entrypoint — Midnight Glass UI.

Important: Never import `torch` or `transformers` here. Benchmarks are launched
strictly via subprocess (`run_benchmark.py`) and read from SQLite.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent if Path(__file__).name != "app.py" else Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from dashboard import before_after, history, output_inspector, overview, run_experiment  # noqa: E402
from dashboard.theme import inject_midnight_glass_css, render_brand_header  # noqa: E402
from storage.repository import BenchmarkRepository  # noqa: E402

_NAV_PAGES = [
    "Overview",
    "Run Experiment",
    "Before vs After",
    "Output Inspector",
    "History & Export",
]

_NAV_LABELS = {
    "Overview": "◈  Overview",
    "Run Experiment": "▷  Run Experiment",
    "Before vs After": "◫  Before vs After",
    "Output Inspector": "⟐  Output Inspector",
    "History & Export": "▤  History & Export",
}


def main() -> None:
    st.set_page_config(
        page_title="ZEROTRACE — LLM ENERGY OPTIMISATION LAB",
        page_icon="⚡",
        layout="wide",
    )
    inject_midnight_glass_css()

    with st.sidebar:
        st.markdown(
            '<div style="padding:4px 4px 14px 4px;border-bottom:1px solid rgba(255,255,255,0.07);margin-bottom:16px;">'
            '<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;letter-spacing:0.14em;color:#75B8FF;">MIDNIGHT LAB · v2</div>'
            '<div style="font-family:\'Space Grotesk\',sans-serif;font-size:1.25rem;font-weight:700;color:#F4F7FF;letter-spacing:-0.02em;">ZEROTRACE</div>'
            '<div style="font-size:0.78rem;color:#6F809C;">GPU Energy & Quantisation Bench</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.header("Navigation")
        page = st.radio(
            "Page",
            _NAV_PAGES,
            index=0,
            format_func=lambda p: _NAV_LABELS.get(p, p),
            label_visibility="collapsed",
        )

        st.divider()
        st.header("Data Source")
        default_source_env = os.environ.get("ZEROTRACE_UI_SOURCE", "Real Results")
        source_options = [
            "Real Results (results/zerotrace.db)",
            "SYNTHETIC Fixture (results/SYNTHETIC_fixture.db)",
        ]
        default_idx = 1 if "SYNTHETIC" in default_source_env.upper() else 0
        source_choice = st.radio("Database", source_options, index=default_idx, label_visibility="collapsed")

        custom_db = os.environ.get("ZEROTRACE_DB_PATH")
        if custom_db:
            db_path = Path(custom_db)
            is_synthetic_db = "SYNTHETIC" in source_choice.upper() or "SYNTHETIC" in db_path.name.upper()
        elif "SYNTHETIC" in source_choice.upper():
            db_path = config.SYNTHETIC_DB_PATH
            is_synthetic_db = True
        else:
            db_path = config.DB_PATH
            is_synthetic_db = False

        st.markdown(
            f'<div class="mg-glass-card" style="padding:12px 14px;margin-top:14px;border-radius:14px;">'
            f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;color:#6F809C;text-transform:uppercase;letter-spacing:0.08em;">Telemetry Scope</div>'
            f'<div style="font-size:0.79rem;color:#A5B2C8;margin-top:4px;">Active DB: <code style="color:#75B8FF;">{db_path.name}</code></div>'
            f'<div style="font-size:0.76rem;color:#6F809C;margin-top:2px;">NVML GPU-only · Batch size 1</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    render_brand_header(active_page=page, db_name=db_path.name, is_synthetic=is_synthetic_db)

    repo = BenchmarkRepository(db_path)

    if page == "Overview":
        overview.render(repo, is_synthetic_db)
    elif page == "Run Experiment":
        run_experiment.render(repo, is_synthetic_db)
    elif page == "Before vs After":
        before_after.render(repo, is_synthetic_db)
    elif page == "Output Inspector":
        output_inspector.render(repo, is_synthetic_db)
    elif page == "History & Export":
        history.render(repo, is_synthetic_db)


if __name__ == "__main__":
    main()
