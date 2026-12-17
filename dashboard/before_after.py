"""Before vs After comparison dashboard page [MUST] — Head-to-Head vs Baseline."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from core.evaluation import compare_multi_config
from dashboard.common import (
    fmt_mean_sd,
    render_empty_state,
    render_scope_caption,
    render_synthetic_banner,
    tier_badge_text,
)
from dashboard.theme import (
    CHART_COLORS,
    apply_midnight_plotly_theme,
    render_kpi_card,
    render_section_header,
    render_verdict_card,
)
from storage.repository import BenchmarkRepository


def _bar_chart_with_error(
    metrics_dict: dict,
    keys: list[str],
    title: str,
    yaxis_title: str,
    base_label: str,
    opt_label: str,
) -> go.Figure:
    labels, base_means, base_sds, opt_means, opt_sds = [], [], [], [], []
    for k in keys:
        m = metrics_dict[k]
        labels.append(m["metric"])
        base_means.append(m["base"]["mean"] or 0.0)
        base_sds.append(m["base"]["sd"] or 0.0)
        opt_means.append(m["opt"]["mean"] or 0.0)
        opt_sds.append(m["opt"]["sd"] or 0.0)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=base_label,
            x=labels,
            y=base_means,
            error_y=dict(type="data", array=base_sds, visible=True, color="rgba(244,247,255,0.55)", thickness=1.4),
            marker=dict(color=CHART_COLORS["fp16"], line=dict(color="rgba(255,255,255,0.22)", width=1)),
            hovertemplate="<b>%{x}</b><br>" + base_label + ": %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=opt_label,
            x=labels,
            y=opt_means,
            error_y=dict(type="data", array=opt_sds, visible=True, color="rgba(244,247,255,0.55)", thickness=1.4),
            marker=dict(color=CHART_COLORS["nf4"], line=dict(color="rgba(255,255,255,0.22)", width=1)),
            hovertemplate="<b>%{x}</b><br>" + opt_label + ": %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group", bargap=0.26, bargroupgap=0.10)
    return apply_midnight_plotly_theme(fig, title=title, yaxis_title=yaxis_title, height=380)


def render(repo: BenchmarkRepository, is_synthetic_db: bool) -> None:
    render_section_header(
        "Before vs After: Baseline vs Optimization Candidate",
        eyebrow="PAIRED STATISTICAL ANALYSIS",
        description="Compare any optimization strategy head-to-head against the baseline across energy, throughput, NVML VRAM, and ROUGE quality.",
    )
    groups = repo.list_experiment_groups(include_synthetic=is_synthetic_db, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=is_synthetic_db, exclude_deprecated=False)
    all_runs = repo.list_runs(include_synthetic=is_synthetic_db)
    render_synthetic_banner(is_synthetic_db, all_runs)
    render_scope_caption()

    if not groups:
        render_empty_state(repo.db_path)
        return

    group_labels = {
        g["experiment_group_id"]: (
            f"{g['experiment_group_id']} | {tier_badge_text(g['run_tier'])} | "
            f"n={g['dataset_size']} | {', '.join(g['config_counts'].keys())}"
        )
        for g in groups
    }
    sel1, sel2 = st.columns(2)
    with sel1:
        selected_gid = st.selectbox(
            "Experiment Group",
            options=[g["experiment_group_id"] for g in groups],
            format_func=lambda gid: group_labels[gid],
        )

    runs = repo.list_runs(experiment_group_id=selected_gid, include_synthetic=is_synthetic_db)
    runs_by_config: dict[str, list[dict]] = {}
    inputs_by_config: dict[str, dict[str, list[dict]]] = {}
    for r in runs:
        cfg_n = r["config_name"]
        runs_by_config.setdefault(cfg_n, []).append(r)
        inputs_by_config.setdefault(cfg_n, {})[r["run_id"]] = repo.get_run_inputs(r["run_id"])

    baseline_cfg = (
        config.BASELINE_CONFIG_NAME
        if config.BASELINE_CONFIG_NAME in runs_by_config
        else ("fp16" if "fp16" in runs_by_config else next(iter(runs_by_config.keys())))
    )
    candidates = [c for c in runs_by_config.keys() if c != baseline_cfg]
    if not candidates:
        st.warning(f"Experiment `{selected_gid}` only has `{baseline_cfg}` runs; add a candidate configuration to compare.")
        return

    multi = compare_multi_config(runs_by_config, inputs_by_config, baseline_config=baseline_cfg)
    with sel2:
        selected_cand = st.selectbox(
            "Candidate Config vs Baseline",
            options=candidates,
            format_func=lambda c: f"{c} — {multi['config_summaries'][c]['strategy_label']}",
        )

    comp = multi["pairwise_vs_baseline"][selected_cand]
    cand_summary = multi["config_summaries"][selected_cand]
    tier_label = tier_badge_text(runs[0].get("run_tier")) if runs else "UNKNOWN"
    render_verdict_card(comp["verdict_text"], tier_label, f"{selected_gid} · {selected_cand}")

    # Quality Gate badge strip
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        gate_pass = bool(cand_summary.get("passes_quality_gate"))
        render_kpi_card(
            "Quality Gate",
            "PASS" if gate_pass else "DISQUALIFIED",
            delta="SWEET SPOT" if cand_summary.get("is_sweet_spot") else None,
            delta_tone="good" if gate_pass else "warn",
            subtext="; ".join(cand_summary["quality_gate_failures"]) if cand_summary["quality_gate_failures"] else "All thresholds met",
        )
    with g2:
        e_net = comp["metrics"]["energy_per_summary_net_j"]
        render_kpi_card(
            "Net J / Summary",
            fmt_mean_sd(e_net["opt"], "J"),
            delta=f"{e_net['pct_change']:+.2f}%" if e_net["pct_change"] is not None else None,
            delta_tone="good" if (e_net["pct_change"] is not None and e_net["pct_change"] < 0) else "warn",
        )
    with g3:
        tps = comp["metrics"]["decode_tokens_per_s"]
        render_kpi_card(
            "Decode Speed",
            fmt_mean_sd(tps["opt"], "tok/s", digits=1),
            delta=f"{tps['pct_change']:+.2f}%" if tps["pct_change"] is not None else None,
            delta_tone="good" if (tps["pct_change"] is not None and tps["pct_change"] > 0) else "warn",
        )
    with g4:
        nvram = comp["metrics"]["nvml_vram_used_peak_mb"]
        render_kpi_card(
            "NVML Peak VRAM",
            fmt_mean_sd(nvram["opt"], "MiB", digits=0),
            delta=f"{nvram['pct_change']:+.2f}%" if nvram["pct_change"] is not None else None,
            delta_tone="good" if (nvram["pct_change"] is not None and nvram["pct_change"] < 0) else "neutral",
        )

    base_runs = runs_by_config[baseline_cfg]
    cand_runs = runs_by_config[selected_cand]
    all_warnings = []
    for r in [*base_runs, *cand_runs]:
        for w in repo.get_warnings(r["run_id"]):
            all_warnings.append((r["config_name"], r["rep_index"], w))
    if all_warnings:
        with st.expander(f"Measurement Warnings & Protocol Notes ({len(all_warnings)})", expanded=True):
            for cfg, rep, w in all_warnings:
                st.write(f"- **[{w['severity']}] `{w['code']}`** ({cfg} rep {rep}): {w['message']}")

    m = comp["metrics"]
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            _bar_chart_with_error(
                m,
                ["gross_energy_primary_j", "net_energy_primary_j", "gross_energy_counter_j", "gross_energy_integrated_j"],
                "Total GPU Energy per Run (Mean ± SD)",
                "Joules (J)",
                baseline_cfg,
                selected_cand,
            ),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            _bar_chart_with_error(
                m,
                ["energy_per_summary_gross_j", "energy_per_summary_net_j"],
                "GPU Energy per Completed Summary (Mean ± SD)",
                "Joules / Summary (J)",
                baseline_cfg,
                selected_cand,
            ),
            width="stretch",
        )

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            _bar_chart_with_error(
                m,
                ["energy_per_token_gross_j", "energy_per_token_net_j"],
                "GPU Energy per Generated Token (Mean ± SD)",
                "Joules / Token (J)",
                baseline_cfg,
                selected_cand,
            ),
            width="stretch",
        )
    with c4:
        st.plotly_chart(
            _bar_chart_with_error(
                m,
                ["nvml_vram_used_peak_mb", "peak_vram_allocated_mb", "peak_vram_reserved_mb"],
                "Peak GPU Memory Footprint (Primary: NVML Device VRAM)",
                "VRAM (MiB)",
                baseline_cfg,
                selected_cand,
            ),
            width="stretch",
        )

    c5, c6 = st.columns(2)
    with c5:
        lat_rows = []
        base_inputs = inputs_by_config[baseline_cfg]
        cand_inputs = inputs_by_config[selected_cand]
        for cfg_label, inp_map in [(baseline_cfg, base_inputs), (selected_cand, cand_inputs)]:
            for rid, irows in inp_map.items():
                for row in irows:
                    if row.get("status") == "COMPLETED" and row.get("latency_s") is not None:
                        lat_rows.append({"Config": cfg_label, "Latency (s)": float(row["latency_s"])})
        if lat_rows:
            lat_df = pd.DataFrame(lat_rows)
            fig_box = go.Figure()
            for cfg_label, color, fill_col in [
                (baseline_cfg, CHART_COLORS["fp16"], CHART_COLORS["fp16_fill"]),
                (selected_cand, CHART_COLORS["nf4"], CHART_COLORS["nf4_fill"]),
            ]:
                sub = lat_df[lat_df["Config"] == cfg_label]
                if not sub.empty:
                    fig_box.add_trace(
                        go.Box(
                            y=sub["Latency (s)"],
                            name=cfg_label,
                            marker_color=color,
                            fillcolor=fill_col,
                            line=dict(color=color, width=1.6),
                            boxmean="sd",
                        )
                    )
            apply_midnight_plotly_theme(
                fig_box,
                title="Per-Input End-to-End Latency Distribution (Amortized if Batched)",
                yaxis_title="Seconds (s)",
                height=380,
            )
            st.plotly_chart(fig_box, width="stretch")

    with c6:
        st.plotly_chart(
            _bar_chart_with_error(
                m,
                ["mean_rouge1", "mean_rouge2", "mean_rougeL", "mean_faithfulness_proxy"],
                "Summary Quality (ROUGE F1 & Faithfulness Proxy)",
                "Score [0, 1]",
                baseline_cfg,
                selected_cand,
            ),
            width="stretch",
        )

    render_section_header("Power-Over-Time Telemetry Trace", eyebrow="100 MS NVML SAMPLING · SPIKES EXCLUDED")
    completed_runs = [r for r in [*base_runs, *cand_runs] if r.get("status") == "COMPLETED"]
    if completed_runs:
        fig_pw = go.Figure()
        for r in completed_runs:
            samples = repo.get_power_samples(r["run_id"], phase="benchmark")
            clean = [s for s in samples if not s.get("is_spike_outlier") and s.get("power_w") is not None]
            if clean:
                is_cand = r["config_name"] == selected_cand
                line_col = CHART_COLORS["nf4"] if is_cand else CHART_COLORS["fp16"]
                fill_col = "rgba(167, 139, 250, 0.08)" if is_cand else "rgba(117, 184, 255, 0.08)"
                fig_pw.add_trace(
                    go.Scatter(
                        x=[s["rel_time_s"] for s in clean],
                        y=[s["power_w"] for s in clean],
                        mode="lines",
                        line=dict(color=line_col, width=1.8),
                        fill="tozeroy" if r.get("rep_index") == 1 else None,
                        fillcolor=fill_col,
                        opacity=0.88 if r.get("rep_index") == 1 else 0.55,
                        name=f"{r['config_name']} rep {r['rep_index']}",
                    )
                )
        apply_midnight_plotly_theme(
            fig_pw,
            title="GPU Instantaneous Power During Timed Benchmark Window",
            xaxis_title="Elapsed Time (s)",
            yaxis_title="GPU Power (W)",
            height=360,
        )
        st.plotly_chart(fig_pw, width="stretch")

    render_section_header("Full Statistical Comparison Table", eyebrow="REP-AGGREGATED METRICS")
    table_rows = []
    for key, item in comp["metrics"].items():
        digits = 4 if ("rouge" in key or "faithfulness" in key or "token" in key) else 2
        table_rows.append(
            {
                "Metric": item["metric"],
                "Unit": item["unit"],
                "Provenance": item["base"]["provenance"],
                f"{baseline_cfg} (Mean ± SD)": fmt_mean_sd(item["base"], digits=digits),
                f"{selected_cand} (Mean ± SD)": fmt_mean_sd(item["opt"], digits=digits),
                "% Change": f"{item['pct_change']:+.2f}%" if item["pct_change"] is not None else "N/A",
                "Welch p": f"{item['p_welch']:.4f}" if item["p_welch"] is not None else "N/A",
            }
        )
    df_comp = pd.DataFrame(table_rows)
    st.dataframe(df_comp, width="stretch", hide_index=True)

    st.download_button(
        label="Download Comparison Table (CSV)",
        data=df_comp.to_csv(index=False).encode("utf-8"),
        file_name=f"zerotrace_comparison_{selected_gid}_{selected_cand}.csv",
        mime="text/csv",
    )

    render_section_header("Paired Quality Comparison (Matched Inputs)", eyebrow="PAIRED BOOTSTRAP & WILCOXON")
    pq_rows = []
    for qm in ("rouge1", "rouge2", "rougeL", "faithfulness_proxy"):
        q = comp["paired_quality"].get(qm, {})
        pq_rows.append(
            {
                "Metric": qm,
                "Pairs": q.get("n_pairs", 0),
                f"{baseline_cfg} Mean": f"{q['mean_base']:.4f}" if q.get("mean_base") is not None else "UNAVAILABLE",
                f"{selected_cand} Mean": f"{q['mean_opt']:.4f}" if q.get("mean_opt") is not None else "UNAVAILABLE",
                "Diff (pp)": f"{q['pp_diff']:+.2f} pp" if q.get("pp_diff") is not None else "N/A",
                "Paired 95% CI": (
                    f"[{q['paired_ci_low']:+.4f}, {q['paired_ci_high']:+.4f}]"
                    if q.get("paired_ci_low") is not None
                    else "N/A"
                ),
                "Wilcoxon p": f"{q['wilcoxon_p']:.4f}" if q.get("wilcoxon_p") is not None else "N/A",
                "Note": q.get("note", ""),
            }
        )
    st.dataframe(pd.DataFrame(pq_rows), width="stretch", hide_index=True)
