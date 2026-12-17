"""Unit tests for ROUGE, faithfulness proxy, comparison maths, and conditional verdicts."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.evaluation import (
    bootstrap_ci,
    compare_experiments,
    compare_multi_config,
    compute_faithfulness_proxy,
    compute_rouge_single,
    paired_quality_comparison,
    pct_change,
)
from core.summarizer import detect_repetition, has_clean_sentence_end, trim_to_first_sentence


def test_pct_change_sign_convention_and_safe_edges():
    # Negative = reduction, positive = increase
    assert math.isclose(pct_change(100.0, 80.0), -20.0, rel_tol=1e-9)
    assert math.isclose(pct_change(100.0, 125.0), 25.0, rel_tol=1e-9)
    assert math.isclose(pct_change(100.0, 100.0), 0.0, rel_tol=1e-9)
    assert pct_change(0.0, 50.0) is None
    assert pct_change(None, 50.0) is None
    assert pct_change(50.0, None) is None
    assert pct_change(float("nan"), 50.0) is None


def test_rouge_identical_and_disjoint_bounds():
    text = "The UK central bank raised interest rates by 0.25 percent on Thursday."
    same = compute_rouge_single(text, text)
    for k in ("rouge1", "rouge2", "rougeL"):
        assert math.isclose(same[k], 1.0, rel_tol=1e-9)

    disjoint = compute_rouge_single(
        "Purple elephants danced quietly across frozen lakes.",
        "Quarterly semiconductor exports surged during autumn.",
    )
    for k in ("rouge1", "rouge2", "rougeL"):
        assert 0.0 <= disjoint[k] <= 0.05

    empty = compute_rouge_single("", text)
    assert empty == {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def test_bootstrap_and_paired_comparison():
    mean_v, lo, hi = bootstrap_ci([0.30, 0.35, 0.40, 0.45, 0.50], seed=42)
    assert mean_v is not None and lo is not None and hi is not None
    assert lo <= mean_v <= hi

    same = paired_quality_comparison([0.4, 0.5, 0.6, 0.3, 0.45], [0.4, 0.5, 0.6, 0.3, 0.45])
    assert math.isclose(same["abs_diff"], 0.0, abs_tol=1e-12)
    assert same["wilcoxon_p"] == 1.0


def test_faithfulness_proxy_and_repetition():
    src = "Bristol City beat Leeds United 2-1 at Ashton Gate in 2024."
    good_sum = "Bristol City defeated Leeds United 2-1 at Ashton Gate."
    bad_sum = "Manchester City beat Leeds United 5-0 in London."
    score_ok, unsup_ok = compute_faithfulness_proxy(good_sum, src)
    score_bad, unsup_bad = compute_faithfulness_proxy(bad_sum, src)
    assert score_ok == 1.0 and unsup_ok == []
    assert score_bad is not None and score_bad < 1.0 and "Manchester City" in unsup_bad

    assert detect_repetition("The cat sat on the mat.") is False
    assert detect_repetition("the economy grew fast the economy grew fast the economy grew fast") is True


def test_conditional_verdict_reflects_higher_or_lower_energy():
    def _mock_run(run_id, cfg, rep, e_sum, lat, vram, rl):
        return {
            "run_id": run_id,
            "status": "COMPLETED",
            "config_name": cfg,
            "rep_index": rep,
            "gross_energy_primary_j": e_sum * 10,
            "gross_energy_counter_j": e_sum * 10,
            "gross_energy_integrated_j": e_sum * 10,
            "net_energy_primary_j": e_sum * 8,
            "energy_per_summary_gross_j": e_sum,
            "energy_per_summary_net_j": e_sum * 0.8,
            "energy_per_token_gross_j": e_sum / 20.0,
            "energy_per_token_net_j": (e_sum * 0.8) / 20.0,
            "mean_power_w": 45.0,
            "idle_power_w": 10.0,
            "duration_s": lat * 10,
            "mean_latency_s": lat,
            "median_latency_s": lat,
            "p90_latency_s": lat,
            "p95_latency_s": lat,
            "throughput_summaries_per_s": 1.0 / lat,
            "decode_tokens_per_s": 20.0 / lat,
            "peak_vram_allocated_mb": vram,
            "peak_vram_reserved_mb": vram + 100,
            "nvml_vram_used_peak_mb": vram + 300,
            "mean_rouge1": rl + 0.05,
            "mean_rouge2": rl - 0.05,
            "mean_rougeL": rl,
            "mean_faithfulness_proxy": 0.9,
            "total_output_tokens": 200,
            "primary_energy_method": "nvml_energy_counter",
        }

    def _mock_inputs(rl):
        return [
            {"input_id": f"id{i}", "status": "COMPLETED", "rouge1": rl + 0.05, "rouge2": rl - 0.05, "rougeL": rl, "faithfulness_proxy": 0.9}
            for i in range(6)
        ]

    # Case where NF4 is 25% HIGHER energy (negative result on H2)
    fp16 = [_mock_run(f"f{r}", "fp16", r, 20.0, 0.5, 3100.0, 0.30) for r in (1, 2, 3)]
    nf4 = [_mock_run(f"n{r}", "nf4", r, 25.0, 0.65, 1400.0, 0.29) for r in (1, 2, 3)]
    comp = compare_experiments(
        fp16,
        nf4,
        {r["run_id"]: _mock_inputs(0.30) for r in fp16},
        {r["run_id"]: _mock_inputs(0.29) for r in nf4},
    )
    assert "+25.00%" in comp["verdict_text"]
    assert "higher" in comp["verdict_text"].lower()
    assert "indicative only" in comp["verdict_text"].lower()


def test_safe_sentence_boundary_ignores_abbreviations_and_decimals():
    assert has_clean_sentence_end("Mr. Smith visited Dr. Lee in the U.S. yesterday") is False
    assert has_clean_sentence_end("Growth hit 3.5 percent in Q2") is False
    assert has_clean_sentence_end("The central bank raised rates by 0.25 percent on Thursday. More updates later.") is True
    trimmed = trim_to_first_sentence(
        "Dr. Patel reported 3.5 million vaccines in the U.K. today. A second sentence should be removed."
    )
    assert trimmed == "Dr. Patel reported 3.5 million vaccines in the U.K. today."


def test_multi_config_pareto_and_quality_gate_disqualification():
    def _run(rid, cfg, e_sum, tps, vram, rl, faith):
        return {
            "run_id": rid,
            "status": "COMPLETED",
            "config_name": cfg,
            "rep_index": 1,
            "duration_s": 20.0,
            "mean_power_w": 45.0,
            "idle_power_w": 2.0,
            "gross_energy_primary_j": e_sum * 10,
            "gross_energy_counter_j": e_sum * 10,
            "gross_energy_integrated_j": e_sum * 10,
            "net_energy_primary_j": e_sum * 9.5,
            "energy_per_summary_gross_j": e_sum,
            "energy_per_summary_net_j": e_sum * 0.95,
            "energy_per_token_gross_j": e_sum / 30.0,
            "energy_per_token_net_j": (e_sum * 0.95) / 30.0,
            "mean_latency_s": 1.0,
            "median_latency_s": 1.0,
            "p90_latency_s": 1.1,
            "p95_latency_s": 1.2,
            "throughput_summaries_per_s": 1.0,
            "decode_tokens_per_s": tps,
            "nvml_vram_used_peak_mb": vram,
            "peak_vram_allocated_mb": None,
            "peak_vram_reserved_mb": None,
            "mean_rouge1": rl + 0.08,
            "mean_rouge2": rl - 0.08,
            "mean_rougeL": rl,
            "mean_faithfulness_proxy": faith,
            "total_output_tokens": 300,
            "primary_energy_method": "trapezoid_fallback_counter_implausible",
        }

    def _inputs(rl, faith):
        return [
            {
                "input_id": f"id{i}",
                "status": "COMPLETED",
                "rouge1": rl + 0.08,
                "rouge2": rl - 0.08,
                "rougeL": rl,
                "faithfulness_proxy": faith,
                "has_repetition": 0,
                "is_empty": 0,
            }
            for i in range(6)
        ]

    runs_by_cfg = {
        "fp16_baseline": [_run("b1", "fp16_baseline", 60.0, 30.0, 3400.0, 0.20, 0.78)],
        "gguf_q4km": [_run("g1", "gguf_q4km", 22.0, 75.0, 1750.0, 0.195, 0.77)],
        "qwen05b_gguf": [_run("s1", "qwen05b_gguf", 10.0, 120.0, 950.0, 0.140, 0.65)],  # fails quality gate!
        "distilbart_xsum": [_run("d1", "distilbart_xsum", 25.0, 90.0, 1400.0, 0.28, 0.80)],
    }
    inputs_by_cfg = {
        "fp16_baseline": {"b1": _inputs(0.20, 0.78)},
        "gguf_q4km": {"g1": _inputs(0.195, 0.77)},
        "qwen05b_gguf": {"s1": _inputs(0.140, 0.65)},
        "distilbart_xsum": {"d1": _inputs(0.28, 0.80)},
    }

    multi = compare_multi_config(runs_by_cfg, inputs_by_cfg, baseline_config="fp16_baseline")
    assert multi["config_summaries"]["qwen05b_gguf"]["passes_quality_gate"] is False
    assert multi["sweet_spot_winner"] == "gguf_q4km"
    assert "gguf_q4km" in multi["pareto_frontier"]
    assert "distilbart_xsum" in multi["pareto_frontier"]
    assert "Sweet-Spot Winner" in multi["verdict_text"]
