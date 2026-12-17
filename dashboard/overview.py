"""Overview dashboard page [MUST] — Multi-Config Sweet-Spot & Pareto Frontier."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from core.evaluation import compare_multi_config
from dashboard.common import (
    fmt_val,
    render_empty_state,
    render_scope_caption,
    render_synthetic_banner,
    tier_badge_text,
)
from dashboard.theme import (
    apply_midnight_plotly_theme,
    render_glass_panel,
    render_kpi_card,
    render_section_header,
    render_text_card,
    render_verdict_card,
)
from storage.repository import BenchmarkRepository


def _load_env_fallback() -> dict[str, Any]:
    if config.ENV_REPORT_JSON.exists():
        try:
            return json.loads(config.ENV_REPORT_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _build_pareto_figure(multi: dict[str, Any], y_mode: str) -> go.Figure:
    summaries = multi["config_summaries"]
    qf = multi["quality_floor"]
    use_composite = y_mode.startswith("Quality Composite")
    y_key = "quality_composite" if use_composite else "mean_rougeL"
    y_label = "Quality Composite (0.5·ROUGE-L + 0.5·Faithfulness)" if use_composite else "ROUGE-L F1"

    fig = go.Figure()

    # Pareto frontier line
    pareto_pts = [
        summaries[c]
        for c in multi["pareto_frontier"]
        if summaries[c].get("effective_energy_j") is not None and summaries[c].get(y_key) is not None
    ]
    pareto_pts.sort(key=lambda r: r["effective_energy_j"])
    if len(pareto_pts) >= 2:
        fig.add_trace(
            go.Scatter(
                x=[p["effective_energy_j"] for p in pareto_pts],
                y=[p[y_key] for p in pareto_pts],
                mode="lines",
                name="Pareto Frontier",
                line=dict(color="rgba(117, 184, 255, 0.55)", width=1.8, dash="dot"),
                hoverinfo="skip",
            )
        )

    for cfg_name in multi["configs_present"]:
        s = summaries[cfg_name]
        x_val = s.get("effective_energy_j")
        y_val = s.get(y_key)
        if x_val is None or y_val is None:
            continue
        vram_mb = float(s.get("nvml_vram_used_peak_mb") or 1500.0)
        sz = max(14.0, min(38.0, 11.0 + (vram_mb / 4000.0) * 22.0))

        if s.get("is_sweet_spot"):
            sym, col, lbl = "star", "#75B8FF", f"{cfg_name} ★ Sweet Spot"
            sz += 6.0
        elif not s.get("passes_quality_gate"):
            sym, col, lbl = "x", "#6F809C", f"{cfg_name} (Disqualified)"
        elif s.get("is_pareto_optimal"):
            sym, col, lbl = "diamond", "#8B9DFF", f"{cfg_name} (Pareto)"
        else:
            sym, col, lbl = "circle", "#A78BFA", cfg_name

        gate_txt = "PASS" if s.get("passes_quality_gate") else ("FAIL: " + "; ".join(s.get("quality_gate_failures", [])))
        fig.add_trace(
            go.Scatter(
                x=[x_val],
                y=[y_val],
                mode="markers+text",
                name=lbl,
                text=[cfg_name],
                textposition="top center",
                textfont=dict(size=11, color="#F4F7FF" if s.get("passes_quality_gate") else "#6F809C"),
                marker=dict(
                    symbol=sym,
                    size=sz,
                    color=col,
                    line=dict(color="#F4F7FF" if s.get("is_sweet_spot") else "rgba(255,255,255,0.45)", width=1.6),
                ),
                customdata=[[s["strategy_label"], vram_mb, s.get("decode_tokens_per_s") or 0.0, gate_txt]],
                hovertemplate=(
                    "<b>%{text}</b> (%{customdata[0]})<br>"
                    "Net Energy/Summary: %{x:.2f} J<br>"
                    f"{y_label}: %{{y:.4f}}<br>"
                    "NVML Peak VRAM: %{customdata[1]:.0f} MiB<br>"
                    "Decode Speed: %{customdata[2]:.1f} tok/s<br>"
                    "Quality Gate: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    if not use_composite and qf.get("rougeL_floor") is not None:
        fig.add_hline(
            y=float(qf["rougeL_floor"]),
            line_dash="dash",
            line_color="rgba(167, 139, 250, 0.65)",
            annotation_text=f"ROUGE-L Quality Floor ({qf['rougeL_floor']:.4f})",
            annotation_font=dict(color="#C9B7FF", size=11),
            annotation_position="bottom right",
        )

    return apply_midnight_plotly_theme(
        fig,
        title="Energy vs. Quality Pareto Frontier (Marker Size = NVML Peak VRAM)",
        xaxis_title="Net GPU Energy per Summary (J) — Lower is Better",
        yaxis_title=f"{y_label} — Higher is Better",
        height=440,
    )


def render(repo: BenchmarkRepository, is_synthetic_db: bool) -> None:
    render_section_header(
        "Lab Overview & Sweet-Spot Finder",
        eyebrow="MULTI-BACKEND PARETO FRONTIER · QUALITY GATES",
        description="Compare PyTorch FP16, Batched SDPA, Native CUDA llama.cpp GGUF, and DistilBART to find the lowest-energy quality-preserving configuration.",
    )
    runs = repo.list_runs(include_synthetic=is_synthetic_db, exclude_deprecated=not is_synthetic_db)
    all_runs_unfiltered = repo.list_runs(include_synthetic=is_synthetic_db, exclude_deprecated=False)
    render_synthetic_banner(is_synthetic_db, runs or all_runs_unfiltered)
    render_scope_caption()

    model_meta = config.MODEL_REGISTRY[config.DEFAULT_MODEL_KEY]

    if not all_runs_unfiltered:
        col1, col2, col3 = st.columns(3)
        with col1:
            render_kpi_card("Stored Runs", "0", subtext="Awaiting first benchmark run")
        with col2:
            render_kpi_card("Baseline Model", model_meta["model_id"], provenance=model_meta["license"])
        with col3:
            render_kpi_card("Active Strategies", str(len(config.DEFAULT_ACTIVE_CONFIGS)), subtext="Registry configs ready")

        env_fallback = _load_env_fallback()
        if env_fallback:
            with st.expander("Gate A Environment Report (`results/environment_report.json`)", expanded=True):
                st.write(f"**Overall Status:** `{env_fallback.get('overall_status', 'unknown')}`")
                for chk in env_fallback.get("checks", []):
                    st.write(f"- **{chk['name']}** (`{chk['status']}`): {chk['detail']}")
        render_empty_state(repo.db_path)
        return

    groups = repo.list_experiment_groups(include_synthetic=is_synthetic_db, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=is_synthetic_db, exclude_deprecated=False)

    latest = (runs[0] if runs else all_runs_unfiltered[0])
    env = repo.get_environment(latest["env_id"]) if latest.get("env_id") else {}

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Active Runs", str(len(runs)), subtext=f"Total stored (incl. legacy): {len(all_runs_unfiltered)}")
    with c2:
        status_str = str(latest.get("status", "UNKNOWN"))
        render_kpi_card(
            "Latest Run Status",
            status_str,
            delta_tone="good" if status_str == "COMPLETED" else "warn",
            subtext=f"Config: {latest.get('config_name', 'N/A')}",
        )
    with c3:
        render_kpi_card("Latest Run Tier", tier_badge_text(latest.get("run_tier")), subtext="Protocol classification")
    with c4:
        render_kpi_card("Active Groups", str(len(groups)), subtext="Multi-config experiment batches")

    if groups:
        group_labels = {
            g["experiment_group_id"]: (
                f"{g['experiment_group_id']} | {tier_badge_text(g['run_tier'])} | "
                f"n={g['dataset_size']} | configs={len(g['config_counts'])}"
            )
            for g in groups
        }
        selected_gid = st.selectbox(
            "Active Experiment Group",
            options=[g["experiment_group_id"] for g in groups],
            format_func=lambda gid: group_labels[gid],
        )
        grp_runs = repo.list_runs(experiment_group_id=selected_gid, include_synthetic=is_synthetic_db)
        runs_by_config: dict[str, list[dict[str, Any]]] = {}
        inputs_by_config: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for r in grp_runs:
            cfg_n = r["config_name"]
            runs_by_config.setdefault(cfg_n, []).append(r)
            inputs_by_config.setdefault(cfg_n, {})[r["run_id"]] = repo.get_run_inputs(r["run_id"])

        multi = compare_multi_config(
            runs_by_config,
            inputs_by_config,
            baseline_config=config.BASELINE_CONFIG_NAME,
        )

        render_section_header(
            f"Sweet-Spot Verdict ({tier_badge_text(grp_runs[0].get('run_tier'))})",
            eyebrow=f"EXPERIMENT GROUP · {selected_gid}",
        )
        render_verdict_card(
            multi["verdict_text"],
            tier_badge_text(grp_runs[0].get("run_tier")),
            selected_gid,
        )

        winner_name = multi.get("sweet_spot_winner")
        if winner_name and winner_name in multi["config_summaries"]:
            w = multi["config_summaries"][winner_name]
            b = multi["config_summaries"].get(config.BASELINE_CONFIG_NAME, {})
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi_card(
                    "Sweet-Spot Winner",
                    winner_name,
                    delta="QUALITY GATE PASS",
                    delta_tone="good",
                    subtext=w["strategy_label"],
                )
            with k2:
                e_chg = w.get("energy_delta_vs_baseline_pct")
                render_kpi_card(
                    "Net Energy / Summary",
                    fmt_val(w.get("effective_energy_j"), "J"),
                    delta=(f"{e_chg:+.2f}% vs baseline" if e_chg is not None else None),
                    delta_tone="good" if (e_chg is not None and e_chg < 0) else "neutral",
                    provenance="DERIVED",
                )
            with k3:
                b_tps = b.get("decode_tokens_per_s")
                w_tps = w.get("decode_tokens_per_s")
                spd_delta = f"{(w_tps / b_tps):.2f}x baseline" if (b_tps and w_tps and b_tps > 0) else None
                render_kpi_card(
                    "Decode Throughput",
                    fmt_val(w_tps, "tok/s", 1),
                    delta=spd_delta,
                    delta_tone="good" if spd_delta else "neutral",
                    provenance="DERIVED",
                )
            with k4:
                v_chg = w.get("vram_delta_vs_baseline_pct")
                render_kpi_card(
                    "NVML Peak VRAM",
                    fmt_val(w.get("nvml_vram_used_peak_mb"), "MiB", 0),
                    delta=(f"{v_chg:+.1f}% vs baseline" if v_chg is not None else None),
                    delta_tone="good" if (v_chg is not None and v_chg < 0) else "neutral",
                    provenance="MEASURED",
                )
            with k5:
                ret = w.get("rougeL_retention_pct")
                render_kpi_card(
                    "ROUGE-L & Faithfulness",
                    f"{w['mean_rougeL']:.4f}" if w.get("mean_rougeL") is not None else "N/A",
                    delta=(f"{ret:.1f}% baseline retained" if ret is not None else None),
                    delta_tone="good",
                    provenance="DERIVED",
                    subtext=(f"Faithfulness: {w['mean_faithfulness_proxy']:.4f}" if w.get("mean_faithfulness_proxy") is not None else None),
                )

        # Interactive Pareto Frontier Scatter Chart
        y_mode = st.radio(
            "Pareto Quality Axis",
            ["ROUGE-L F1", "Quality Composite (0.5·ROUGE-L + 0.5·Faithfulness)"],
            horizontal=True,
        )
        st.plotly_chart(_build_pareto_figure(multi, y_mode), width="stretch")

        # Multi-config summary table
        render_section_header("Multi-Config Benchmark Matrix", eyebrow="ENERGY · SPEED · VRAM · QUALITY GATES")
        matrix_rows = []
        for cfg_name in multi["configs_present"]:
            s = multi["config_summaries"][cfg_name]
            status_lbl = (
                "★ SWEET SPOT"
                if s.get("is_sweet_spot")
                else ("PARETO · PASS" if (s.get("is_pareto_optimal") and s.get("passes_quality_gate")) else ("PASS" if s.get("passes_quality_gate") else "DISQUALIFIED"))
            )
            matrix_rows.append(
                {
                    "Config": cfg_name,
                    "Strategy": s["strategy_label"],
                    "Net J / Sum": round(s["effective_energy_j"], 2) if s.get("effective_energy_j") is not None else None,
                    "Energy Δ%": f"{s['energy_delta_vs_baseline_pct']:+.2f}%" if s.get("energy_delta_vs_baseline_pct") is not None else "0.00%",
                    "Avg Power (W)": round(s["mean_power_w"], 2) if s.get("mean_power_w") is not None else None,
                    "Duration (s)": round(s["duration_s"], 2) if s.get("duration_s") is not None else None,
                    "Speed (tok/s)": round(s["decode_tokens_per_s"], 1) if s.get("decode_tokens_per_s") is not None else None,
                    "NVML Peak (MiB)": round(s["nvml_vram_used_peak_mb"], 0) if s.get("nvml_vram_used_peak_mb") is not None else None,
                    "ROUGE-L": round(s["mean_rougeL"], 4) if s.get("mean_rougeL") is not None else None,
                    "Faithfulness": round(s["mean_faithfulness_proxy"], 4) if s.get("mean_faithfulness_proxy") is not None else None,
                    "Quality Gate": status_lbl,
                    "Gate Notes": "; ".join(s["quality_gate_failures"]) if s["quality_gate_failures"] else "All gates passed",
                }
            )
        st.dataframe(pd.DataFrame(matrix_rows), width="stretch", hide_index=True)

    h1, h2 = st.columns(2)
    with h1:
        render_glass_panel(
            "Hardware & Power Telemetry",
            [
                ("GPU Device", str(env.get("gpu_name", "unknown"))),
                ("Enforced Power Limit", f"{env.get('enforced_power_limit_w', 'N/A')} W"),
                ("Driver / CUDA / PyTorch", f"{env.get('driver_version', 'N/A')} / {env.get('cuda_version', 'N/A')} / {env.get('torch_version', 'N/A')}"),
                ("Windows Power Plan", str(env.get("power_mode", "N/A"))),
                ("Charger State", str(env.get("charger_state", "N/A"))),
            ],
            eyebrow="ENVIRONMENT SNAPSHOT",
        )
    with h2:
        qf_info = [
            ("ROUGE-L Retention Floor", f">= {config.QUALITY_FLOOR_ROUGEL_RETENTION*100:.0f}% of baseline (min {config.QUALITY_FLOOR_MIN_ROUGEL:.2f})"),
            ("Min Faithfulness Proxy", f">= {config.QUALITY_FLOOR_MIN_FAITHFULNESS:.2f}"),
            ("Max Repetition Rate", f"<= {config.QUALITY_FLOOR_MAX_REPETITION_RATE*100:.1f}%"),
            ("Max Empty Output Rate", f"<= {config.QUALITY_FLOOR_MAX_EMPTY_RATE*100:.1f}%"),
            ("Dataset Source", f"{latest.get('dataset_source')} (n={latest.get('dataset_size')})"),
        ]
        render_glass_panel("Quality Floor & Dataset Guardrails", qf_info, eyebrow="SWEET-SPOT GATING")

    render_section_header("Optimization Hypotheses", eyebrow="5-CONFIG EXPERIMENTAL DESIGN")
    p1, p2, p3 = st.columns(3)
    with p1:
        render_text_card(
            "Batching + SDPA (fp16_batched)",
            "Amortizes weight-read memory traffic across batch_size=8 with length bucketing and sentence stopping, boosting GPU SM utilization.",
            badges=["PyTorch", "SDPA", "bs=8"],
            accent="blue",
        )
    with p2:
        render_text_card(
            "Native CUDA GGUF (gguf_q4km / 0.5B)",
            "Replaces Python bitsandbytes overhead with compiled llama.cpp Q4_K_M CUDA kernels and Flash Attention, cutting both VRAM and latency.",
            badges=["llama.cpp", "Q4_K_M", "CUDA"],
            accent="periwinkle",
        )
    with p3:
        render_text_card(
            "Task-Specialized Seq2Seq (distilbart_xsum)",
            "Evaluates whether a 306M model fine-tuned specifically on XSum beats general 1.5B/0.5B instruction LLMs on energy-per-ROUGE-point.",
            badges=["DistilBART", "306M", "FP16"],
            accent="violet",
        )
