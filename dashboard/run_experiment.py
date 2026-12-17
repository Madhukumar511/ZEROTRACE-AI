"""Run Experiment dashboard page [MUST] — Multi-config subprocess launcher."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import streamlit as st

import config
from core.benchmark import BenchmarkLock
from dashboard.common import render_scope_caption, render_synthetic_banner
from dashboard.theme import render_section_header, render_text_card
from storage.repository import BenchmarkRepository


def _launch_subprocess(cli_cmd: list[str]) -> int:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    proc = subprocess.Popen(
        cli_cmd,
        cwd=str(config.ROOT_DIR),
        env=env,
    )
    return int(proc.pid)


def render(repo: BenchmarkRepository, is_synthetic_db: bool) -> None:
    render_section_header(
        "Run Experiment",
        eyebrow="MULTI-BACKEND SUBPROCESS EXECUTION",
        description="Select any subset of the 5 active configurations and launch isolated subprocess benchmarks.",
    )
    render_synthetic_banner(is_synthetic_db)
    render_scope_caption()

    render_text_card(
        "Process Isolation Guarantee",
        "Weights and native llama-server subprocesses are never loaded inside Streamlit. Each repetition runs in a clean isolated Python process protected by a PID lock.",
        badges=["Fresh Subprocess", "PID Lock", "Counterbalanced Schedule"],
        accent="blue",
    )

    lock = BenchmarkLock(config.LOCK_PATH)
    active_lock = lock.active_lock_info()

    all_keys = list(config.CONFIG_REGISTRY.keys())
    col1, col2 = st.columns(2, gap="large")
    with col1:
        render_section_header("Configurations & Workload", eyebrow="DYNAMIC REGISTRY")
        selected_configs = st.multiselect(
            "Active Configurations",
            options=all_keys,
            default=all_keys,
            format_func=lambda k: f"{k} — {config.CONFIG_REGISTRY[k]['strategy_label']}",
        )
        n_inputs = st.number_input("Dataset Size (n)", min_value=1, max_value=100, value=30, step=1)
        reps = st.number_input("Repetitions per Config", min_value=1, max_value=10, value=2, step=1)
        seed = st.number_input("Schedule Seed", min_value=0, max_value=99999, value=config.DATASET_SEED, step=1)

    with col2:
        render_section_header("Thermal & Telemetry Protocol", eyebrow="NVML · LIMITS")
        max_input_tokens = st.number_input("Max Input Tokens", min_value=64, max_value=2048, value=config.MAX_INPUT_TOKENS, step=32)
        max_new_tokens = st.number_input("Max New Tokens", min_value=16, max_value=512, value=config.MAX_NEW_TOKENS, step=8)
        warmup_iters = st.number_input("Warm-up Min Iterations", min_value=0, max_value=50, value=config.WARMUP_MIN_ITERS, step=1)
        warmup_seconds = st.number_input("Warm-up Min Seconds", min_value=0.0, max_value=120.0, value=config.WARMUP_MIN_SECONDS, step=5.0)
        idle_seconds = st.number_input("Idle Baseline Seconds", min_value=0.0, max_value=120.0, value=config.IDLE_BASELINE_SECONDS, step=5.0)
        cooldown_temp = st.number_input("Cooldown Target (°C)", min_value=35.0, max_value=85.0, value=config.COOLDOWN_TARGET_C, step=1.0)

    n_configs = len(selected_configs)
    total_runs = int(reps) * n_configs
    est_per_run_s = float(warmup_seconds) + float(idle_seconds) + (int(n_inputs) * 1.1) + 12.0
    est_total_min = (total_runs * est_per_run_s) / 60.0

    render_text_card(
        "[ESTIMATED] Duration Advisory",
        (
            f"{total_runs} isolated run(s) ({n_configs} config(s) × {int(reps)} rep(s) × {int(n_inputs)} inputs) "
            f"will take approximately {est_total_min:.1f} minutes. "
            "Keep the laptop on AC power, Windows Best Performance mode, and close other GPU applications."
        ),
        badges=["ESTIMATED", f"~{est_total_min:.1f} min", f"{total_runs} Subprocesses"],
        accent="violet",
    )

    cfg_arg = ",".join(selected_configs) if selected_configs else "all"
    cli_preview = (
        f"python run_benchmark.py --config {cfg_arg} --n {int(n_inputs)} --reps {int(reps)} --seed {int(seed)}"
    )
    st.code(cli_preview, language="powershell")

    if active_lock:
        st.error(
            f"Benchmark lock active (`{config.LOCK_PATH.name}`): PID `{active_lock.get('pid')}` "
            f"started at `{active_lock.get('started_at_utc')}`. Concurrent runs are blocked."
        )

    def _build_cmd(cfg_str: str) -> list[str]:
        return [
            sys.executable,
            str(config.ROOT_DIR / "run_benchmark.py"),
            "--config",
            cfg_str,
            "--n",
            str(int(n_inputs)),
            "--reps",
            str(int(reps)),
            "--seed",
            str(int(seed)),
            "--db",
            str(repo.db_path),
            "--max-input-tokens",
            str(int(max_input_tokens)),
            "--max-new-tokens",
            str(int(max_new_tokens)),
            "--warmup-iters",
            str(int(warmup_iters)),
            "--warmup-seconds",
            str(float(warmup_seconds)),
            "--idle-seconds",
            str(float(idle_seconds)),
            "--cooldown-temp",
            str(float(cooldown_temp)),
        ]

    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            "Start Selected Configs",
            type="primary",
            disabled=bool(active_lock) or not selected_configs,
        ):
            pid = _launch_subprocess(_build_cmd(cfg_arg))
            st.success(f"Launched benchmark subprocess (PID `{pid}`). Click Refresh below to monitor progress.")
    with b2:
        if st.button(
            "Run Full 5-Config Sweet-Spot Suite",
            type="secondary",
            disabled=bool(active_lock),
        ):
            pid = _launch_subprocess(_build_cmd("all"))
            st.success(f"Launched full 5-config Sweet-Spot suite (PID `{pid}`). Click Refresh below to monitor progress.")

    st.divider()
    render_section_header("Live Status & Telemetry Log", eyebrow="PROCESS MONITOR")
    if st.button("Refresh Status & Log"):
        st.rerun()

    if config.STATUS_JSON_PATH.exists():
        try:
            status_obj = json.loads(config.STATUS_JSON_PATH.read_text(encoding="utf-8"))
            st.json(status_obj)
        except Exception as exc:
            st.warning(f"Could not parse status JSON: {exc}")
    else:
        st.caption("No live status JSON recorded yet.")

    if config.LIVE_LOG_PATH.exists():
        lines = config.LIVE_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        st.text_area("Recent Log Output", "\n".join(lines[-80:]), height=260)
    else:
        st.caption("No live log file recorded yet.")
