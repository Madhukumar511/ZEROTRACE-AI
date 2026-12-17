"""Output Inspector dashboard page [SHOULD] — Multi-Config Side-by-Side Audit."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config
from dashboard.common import render_empty_state, render_synthetic_banner, tier_badge_text
from dashboard.theme import render_section_header, render_text_card
from data.prepare_dataset import load_benchmark_csv
from storage.repository import BenchmarkRepository


def _load_source_texts() -> dict[str, str]:
    if not config.BENCHMARK_CSV.exists():
        return {}
    try:
        rows, _ = load_benchmark_csv(config.BENCHMARK_CSV)
        return {r["input_id"]: r["text"] for r in rows}
    except Exception:
        return {}


def render(repo: BenchmarkRepository, is_synthetic_db: bool) -> None:
    render_section_header(
        "Output Inspector",
        eyebrow="PER-INPUT QUALITATIVE & FAITHFULNESS AUDIT",
        description="Inspect source articles alongside gold references, baseline summaries, and any candidate configuration.",
    )
    groups = repo.list_experiment_groups(include_synthetic=is_synthetic_db, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=is_synthetic_db, exclude_deprecated=False)
    runs = repo.list_runs(include_synthetic=is_synthetic_db)
    render_synthetic_banner(is_synthetic_db, runs)

    if not groups:
        render_empty_state(repo.db_path)
        return

    sel_col1, sel_col2, sel_col3 = st.columns(3)
    with sel_col1:
        selected_gid = st.selectbox(
            "Experiment Group",
            options=[g["experiment_group_id"] for g in groups],
            format_func=lambda gid: f"{gid}",
        )

    grp_runs = repo.list_runs(experiment_group_id=selected_gid, include_synthetic=is_synthetic_db)
    completed_by_cfg: dict[str, dict] = {}
    for r in grp_runs:
        if r.get("status") == "COMPLETED" and r["config_name"] not in completed_by_cfg:
            completed_by_cfg[r["config_name"]] = r

    if len(completed_by_cfg) < 2:
        st.warning("Output Inspector requires at least two completed configurations in the selected group.")
        return

    baseline_cfg = (
        config.BASELINE_CONFIG_NAME
        if config.BASELINE_CONFIG_NAME in completed_by_cfg
        else ("fp16" if "fp16" in completed_by_cfg else next(iter(completed_by_cfg.keys())))
    )
    candidates = [c for c in completed_by_cfg.keys() if c != baseline_cfg]

    with sel_col2:
        selected_cand = st.selectbox("Candidate Config", options=candidates)

    base_rep = completed_by_cfg[baseline_cfg]
    cand_rep = completed_by_cfg[selected_cand]

    base_rows = {r["input_id"]: r for r in repo.get_run_inputs(base_rep["run_id"])}
    cand_rows = {r["input_id"]: r for r in repo.get_run_inputs(cand_rep["run_id"])}
    common_ids = [i for i in base_rows.keys() if i in cand_rows]
    source_map = _load_source_texts()

    records = []
    for iid in common_ids:
        b = base_rows[iid]
        o = cand_rows[iid]
        rl_b = b.get("rougeL") or 0.0
        rl_o = o.get("rougeL") or 0.0
        tok_b = b.get("output_tokens") or 0
        tok_o = o.get("output_tokens") or 0
        unsup_o = json.loads(o.get("unsupported_entities_json") or "[]")
        records.append(
            {
                "input_id": iid,
                "reference": b.get("reference_summary", ""),
                "base_summary": b.get("generated_summary", ""),
                "cand_summary": o.get("generated_summary", ""),
                "base_rougeL": rl_b,
                "cand_rougeL": rl_o,
                "rougeL_delta": rl_o - rl_b,
                "base_tokens": tok_b,
                "cand_tokens": tok_o,
                "token_diff": abs(tok_o - tok_b),
                "cand_faithfulness": o.get("faithfulness_proxy"),
                "cand_unsupported": unsup_o,
                "flagged_rep_or_trunc": bool(
                    b.get("has_repetition") or o.get("has_repetition") or b.get("output_truncated") or o.get("output_truncated")
                ),
            }
        )

    with sel_col3:
        filter_choice = st.selectbox(
            "Filter Inputs",
            [
                "All",
                "Largest quality drop (ROUGE-L)",
                "Length mismatch",
                "Possible unsupported entities",
                "Repetition or truncation flagged",
            ],
        )

    st.caption(
        f"Comparing `{baseline_cfg}` (`{base_rep['run_id'][:8]}`) vs `{selected_cand}` (`{cand_rep['run_id'][:8]}`) "
        f"— Tier: {tier_badge_text(base_rep.get('run_tier'))}"
    )

    filtered = list(records)
    if filter_choice == "Largest quality drop (ROUGE-L)":
        filtered = sorted(filtered, key=lambda r: r["rougeL_delta"])
    elif filter_choice == "Length mismatch":
        filtered = [r for r in filtered if r["token_diff"] >= 5] or sorted(filtered, key=lambda r: -r["token_diff"])
    elif filter_choice == "Possible unsupported entities":
        filtered = [r for r in filtered if len(r["cand_unsupported"]) > 0]
    elif filter_choice == "Repetition or truncation flagged":
        filtered = [r for r in filtered if r["flagged_rep_or_trunc"]]

    if not filtered:
        st.info("No inputs matched the selected filter.")
        return

    df_view = pd.DataFrame(
        [
            {
                "input_id": r["input_id"],
                f"{baseline_cfg} ROUGE-L": round(r["base_rougeL"], 4),
                f"{selected_cand} ROUGE-L": round(r["cand_rougeL"], 4),
                "Delta": round(r["rougeL_delta"], 4),
                f"{baseline_cfg} Tok": r["base_tokens"],
                f"{selected_cand} Tok": r["cand_tokens"],
                f"{selected_cand} Unsupported": ", ".join(r["cand_unsupported"]) or "None",
            }
            for r in filtered
        ]
    )
    st.dataframe(df_view, width="stretch", hide_index=True)

    sel_id = st.selectbox("Inspect Input ID", [r["input_id"] for r in filtered])
    item = next(r for r in filtered if r["input_id"] == sel_id)

    render_text_card(
        f"Source Article · {sel_id}",
        source_map.get(sel_id, "(Source text not present in local data/benchmark.csv — e.g. SYNTHETIC fixture)"),
        badges=["XSum Source"],
        accent="periwinkle",
    )

    render_text_card(
        "Gold Reference Summary",
        item["reference"],
        badges=["1-Sentence Ground Truth"],
        accent="periwinkle",
    )

    c1, c2 = st.columns(2)
    with c1:
        render_text_card(
            f"Baseline ({baseline_cfg})",
            item["base_summary"],
            badges=[f"{item['base_tokens']} tokens", f"ROUGE-L {item['base_rougeL']:.4f}"],
            accent="blue",
        )
    with c2:
        badges_cand = [f"{item['cand_tokens']} tokens", f"ROUGE-L {item['cand_rougeL']:.4f}"]
        if item["cand_faithfulness"] is not None:
            badges_cand.append(f"Support {item['cand_faithfulness']:.2f}")
        render_text_card(
            f"Candidate ({selected_cand})",
            item["cand_summary"],
            badges=badges_cand,
            accent="violet",
        )
        if item["cand_unsupported"]:
            st.warning(f"Heuristic unsupported entities/numbers: {item['cand_unsupported']}")
