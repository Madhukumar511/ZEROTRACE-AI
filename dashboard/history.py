"""History & CSV Export dashboard page [SHOULD] — Dynamic Multi-Config Archive."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from dashboard.common import render_empty_state, render_scope_caption, render_synthetic_banner
from dashboard.theme import render_kpi_card, render_section_header
from storage.repository import BenchmarkRepository, VALID_EXPORT_TABLES


def render(repo: BenchmarkRepository, is_synthetic_db: bool) -> None:
    render_section_header(
        "Run History & CSV Export",
        eyebrow="APPEND-ONLY SQLITE ARCHIVE",
        description="Filter historical and active benchmark runs and export raw telemetry tables as UTF-8 CSV.",
    )
    all_runs = repo.list_runs(include_synthetic=is_synthetic_db)
    render_synthetic_banner(is_synthetic_db, all_runs)
    render_scope_caption()

    if not all_runs:
        render_empty_state(repo.db_path)
        return

    present_cfgs = sorted({str(r.get("config_name", "")) for r in all_runs} | set(config.CONFIG_REGISTRY.keys()))

    c1, c2, c3 = st.columns(3)
    with c1:
        cfg_filter = st.selectbox("Config Filter", ["All", *present_cfgs])
    with c2:
        tiers = sorted({str(r.get("run_tier", "")) for r in all_runs})
        tier_filter = st.selectbox("Run Tier Filter", ["All", *tiers])
    with c3:
        statuses = sorted({str(r.get("status", "")) for r in all_runs})
        status_filter = st.selectbox("Status Filter", ["All", *statuses])

    filtered = repo.list_runs(
        config_name=None if cfg_filter == "All" else cfg_filter,
        run_tier=None if tier_filter == "All" else tier_filter,
        status=None if status_filter == "All" else status_filter,
        include_synthetic=is_synthetic_db,
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Matching Runs", str(len(filtered)), subtext=f"Out of {len(all_runs)} stored")
    with k2:
        ok_cnt = sum(1 for r in filtered if r.get("status") == "COMPLETED")
        render_kpi_card("Completed Runs", str(ok_cnt), delta_tone="good" if ok_cnt else "neutral")
    with k3:
        uniq_cfgs = len({r.get("config_name") for r in filtered})
        render_kpi_card("Distinct Configs", str(uniq_cfgs), subtext="Registry + legacy runs")

    cols = [
        "run_id",
        "experiment_group_id",
        "created_at",
        "run_tier",
        "status",
        "config_name",
        "model_id",
        "rep_index",
        "dataset_size",
        "duration_s",
        "primary_energy_method",
        "gross_energy_primary_j",
        "net_energy_primary_j",
        "energy_per_summary_net_j",
        "decode_tokens_per_s",
        "nvml_vram_used_peak_mb",
        "mean_rougeL",
        "mean_faithfulness_proxy",
        "is_synthetic",
    ]
    df_runs = pd.DataFrame([{k: r.get(k) for k in cols} for r in filtered])
    st.dataframe(df_runs, width="stretch", hide_index=True)

    render_section_header("Export Database Tables", eyebrow="RAW TELEMETRY CSV")
    exp_cols = st.columns(len(VALID_EXPORT_TABLES))
    for idx, table_name in enumerate(VALID_EXPORT_TABLES):
        csv_bytes = repo.export_table_csv(table_name, include_synthetic=is_synthetic_db).encode("utf-8")
        exp_cols[idx].download_button(
            label=f"Export `{table_name}.csv`",
            data=csv_bytes,
            file_name=f"zerotrace_{table_name}.csv",
            mime="text/csv",
            key=f"dl_{table_name}",
        )
