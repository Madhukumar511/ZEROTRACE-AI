"""Quality evaluation, multi-config statistics, and quality-gated Pareto sweet-spot engine."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

import numpy as np
from rouge_score import rouge_scorer
from scipy import stats

import config
from core.power import compute_discrepancy_pct

_STOP_CAP_WORDS = {
    "The", "A", "An", "In", "On", "At", "By", "For", "To", "Of", "As", "It",
    "He", "She", "They", "We", "You", "This", "That", "These", "Those",
    "There", "Here", "But", "And", "Or", "So", "Yet", "However", "Although",
    "After", "Before", "During", "While", "When", "Where", "If", "Since",
    "Despite", "Meanwhile", "Also", "More", "Most", "Some", "Many", "One",
    "Two", "Three", "First", "Second", "New", "According",
}

_SCORER = None


def _get_rouge_scorer() -> rouge_scorer.RougeScorer:
    global _SCORER
    if _SCORER is None:
        _SCORER = rouge_scorer.RougeScorer(
            list(config.ROUGE_METRICS),
            use_stemmer=config.ROUGE_USE_STEMMER,
        )
    return _SCORER


def compute_rouge_single(prediction: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F-measure in [0.0, 1.0]."""
    pred = (prediction or "").strip()
    ref = (reference or "").strip()
    if not pred or not ref:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    scores = _get_rouge_scorer().score(ref, pred)
    return {
        m: float(min(1.0, max(0.0, scores[m].fmeasure)))
        for m in config.ROUGE_METRICS
    }


def extract_entities_and_numbers(text: str) -> set[str]:
    """Lightweight heuristic extraction of numbers and proper-noun candidates."""
    if not text:
        return set()
    candidates: set[str] = set()
    for num in re.findall(r"\b\d+(?:[.,:/-]\d+)*%?\b", text):
        candidates.add(num.strip())
    for span in re.findall(r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+)*\b", text):
        cleaned = span.strip()
        if cleaned in _STOP_CAP_WORDS or len(cleaned) <= 1:
            continue
        candidates.add(cleaned)
    return candidates


def compute_faithfulness_proxy(summary: str, source: str) -> tuple[float | None, list[str]]:
    """Fraction of summary named entities/numbers present in the source article."""
    summary = (summary or "").strip()
    source = (source or "").strip()
    if not summary or not source:
        return None, []
    entities = sorted(extract_entities_and_numbers(summary))
    if not entities:
        return 1.0, []

    src_lower = source.lower()
    src_no_commas = src_lower.replace(",", "")
    unsupported: list[str] = []
    supported = 0
    for ent in entities:
        el = ent.lower()
        el_no_commas = el.replace(",", "")
        if el in src_lower or el_no_commas in src_no_commas:
            supported += 1
        else:
            unsupported.append(ent)
    return supported / len(entities), unsupported


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = config.BOOTSTRAP_RESAMPLES,
    ci: float = config.BOOTSTRAP_CI,
    seed: int = config.DATASET_SEED,
) -> tuple[float | None, float | None, float | None]:
    """Compute (mean, ci_low, ci_high) via percentile bootstrap."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return None, None, None
    arr = np.asarray(clean, dtype=float)
    mean_val = float(np.mean(arr))
    if n == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return mean_val, low, high


def paired_quality_comparison(
    base_scores: Sequence[float],
    opt_scores: Sequence[float],
    n_boot: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.DATASET_SEED,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI and Wilcoxon signed-rank test for matched inputs."""
    pairs = [
        (float(b), float(o))
        for b, o in zip(base_scores, opt_scores)
        if b is not None and o is not None and math.isfinite(float(b)) and math.isfinite(float(o))
    ]
    n = len(pairs)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_base": None,
            "mean_opt": None,
            "abs_diff": None,
            "pp_diff": None,
            "paired_ci_low": None,
            "paired_ci_high": None,
            "wilcoxon_stat": None,
            "wilcoxon_p": None,
            "note": "No paired inputs available.",
        }

    base_arr = np.asarray([p[0] for p in pairs], dtype=float)
    opt_arr = np.asarray([p[1] for p in pairs], dtype=float)
    diffs = opt_arr - base_arr
    mean_diff, ci_low, ci_high = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)

    if np.allclose(diffs, 0.0):
        w_stat, w_p = 0.0, 1.0
        note = "All paired differences are identically zero."
    elif n < 5:
        w_stat, w_p = None, None
        note = "Too few paired inputs (n < 5) for Wilcoxon signed-rank test."
    else:
        try:
            res = stats.wilcoxon(opt_arr, base_arr, zero_method="wilcox")
            w_stat = float(res.statistic)
            w_p = float(res.pvalue)
            note = "Paired Wilcoxon signed-rank test across matched inputs."
        except Exception as exc:
            w_stat, w_p = None, None
            note = f"Wilcoxon unavailable: {exc}"

    return {
        "n_pairs": n,
        "mean_base": float(np.mean(base_arr)),
        "mean_opt": float(np.mean(opt_arr)),
        "abs_diff": mean_diff,
        "pp_diff": (mean_diff * 100.0) if mean_diff is not None else None,
        "paired_ci_low": ci_low,
        "paired_ci_high": ci_high,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "note": note,
    }


def pct_change(base: float | None, opt: float | None) -> float | None:
    """Compute (opt - base) / base * 100.

    Convention used throughout ZEROTRACE:
      negative = reduction, positive = increase.
    """
    if base is None or opt is None:
        return None
    b = float(base)
    o = float(opt)
    if not (math.isfinite(b) and math.isfinite(o)) or b == 0.0:
        return None
    return ((o - b) / b) * 100.0


def summarize_across_reps(
    values: Sequence[float | None],
    provenance: str = "MEASURED",
) -> dict[str, Any]:
    """Compute n, mean, SD, and 95% Student-t CI across repetitions."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "sd": None,
            "ci_low": None,
            "ci_high": None,
            "provenance": "UNAVAILABLE",
        }
    arr = np.asarray(clean, dtype=float)
    mean_val = float(np.mean(arr))
    if n == 1:
        return {
            "n": 1,
            "mean": mean_val,
            "sd": 0.0,
            "ci_low": None,
            "ci_high": None,
            "provenance": provenance,
        }
    sd_val = float(np.std(arr, ddof=1))
    se_val = sd_val / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    margin = t_crit * se_val
    return {
        "n": n,
        "mean": mean_val,
        "sd": sd_val,
        "ci_low": mean_val - margin,
        "ci_high": mean_val + margin,
        "provenance": provenance,
    }


def compare_metric_across_reps(
    base_vals: Sequence[float | None],
    opt_vals: Sequence[float | None],
    label: str,
    unit: str = "",
    lower_is_better: bool = True,
    provenance: str = "MEASURED",
) -> dict[str, Any]:
    """Compare a metric between baseline and candidate across repetitions."""
    base_sum = summarize_across_reps(base_vals, provenance=provenance)
    opt_sum = summarize_across_reps(opt_vals, provenance=provenance)
    b_clean = [float(v) for v in base_vals if v is not None and math.isfinite(float(v))]
    o_clean = [float(v) for v in opt_vals if v is not None and math.isfinite(float(v))]

    chg_pct = pct_change(base_sum["mean"], opt_sum["mean"])
    abs_diff = (
        (opt_sum["mean"] - base_sum["mean"])
        if (base_sum["mean"] is not None and opt_sum["mean"] is not None)
        else None
    )

    p_welch = None
    p_mwu = None
    if len(b_clean) >= 2 and len(o_clean) >= 2:
        try:
            if np.std(b_clean) < 1e-12 and np.std(o_clean) < 1e-12:
                p_welch = 1.0 if abs(b_clean[0] - o_clean[0]) < 1e-12 else 0.0
            else:
                p_welch = float(stats.ttest_ind(o_clean, b_clean, equal_var=False).pvalue)
                if not math.isfinite(p_welch):
                    p_welch = None
        except Exception:
            p_welch = None
        try:
            p_mwu = float(stats.mannwhitneyu(o_clean, b_clean, alternative="two-sided").pvalue)
        except Exception:
            p_mwu = None

    if abs_diff is None:
        direction = "unavailable"
    elif abs(abs_diff) < 1e-12:
        direction = "unchanged"
    elif abs_diff < 0:
        direction = "lower"
    else:
        direction = "higher"

    indicative_only = base_sum["n"] < config.FINAL_MIN_REPS or opt_sum["n"] < config.FINAL_MIN_REPS
    return {
        "metric": label,
        "unit": unit,
        "lower_is_better": lower_is_better,
        "base": base_sum,
        "opt": opt_sum,
        "pct_change": chg_pct,
        "abs_diff": abs_diff,
        "p_welch": p_welch,
        "p_mann_whitney": p_mwu,
        "direction": direction,
        "indicative_only": indicative_only,
    }


def _extract(runs: Sequence[dict[str, Any]], key: str) -> list[float | None]:
    return [r.get(key) for r in runs]


def _aggregate_paired_quality(
    base_runs: Sequence[dict[str, Any]],
    opt_runs: Sequence[dict[str, Any]],
    base_inputs_by_run: dict[str, list[dict[str, Any]]],
    opt_inputs_by_run: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Average per-input ROUGE scores across repetitions per input_id, then run paired test."""
    def _mean_per_input(runs, inputs_map, col):
        by_input: dict[str, list[float]] = {}
        for r in runs:
            for row in inputs_map.get(r["run_id"], []):
                if row.get("status") == "COMPLETED" and row.get(col) is not None:
                    by_input.setdefault(str(row["input_id"]), []).append(float(row[col]))
        return {k: sum(v) / len(v) for k, v in by_input.items()}

    out: dict[str, Any] = {}
    for metric in ("rouge1", "rouge2", "rougeL", "faithfulness_proxy"):
        b_map = _mean_per_input(base_runs, base_inputs_by_run, metric)
        o_map = _mean_per_input(opt_runs, opt_inputs_by_run, metric)
        common_ids = sorted(set(b_map.keys()) & set(o_map.keys()))
        b_scores = [b_map[i] for i in common_ids]
        o_scores = [o_map[i] for i in common_ids]
        out[metric] = paired_quality_comparison(b_scores, o_scores)
    return out


def generate_conditional_verdict(
    comparison: dict[str, Any],
    base_label: str = "Baseline",
    opt_label: str = "Candidate",
) -> str:
    """Build an honest, strictly data-driven pairwise verdict string."""
    metrics = comparison["metrics"]
    paired = comparison["paired_quality"]
    parts: list[str] = []

    e_sum = metrics.get("energy_per_summary_net_j") or metrics["energy_per_summary_gross_j"]
    if e_sum["pct_change"] is not None:
        dir_word = "lower" if e_sum["pct_change"] < 0 else ("higher" if e_sum["pct_change"] > 0 else "unchanged")
        b_m = e_sum["base"]["mean"]
        o_m = e_sum["opt"]["mean"]
        b_sd = e_sum["base"]["sd"] or 0.0
        o_sd = e_sum["opt"]["sd"] or 0.0
        parts.append(
            f"GPU net energy per summary under {opt_label} was {abs(e_sum['pct_change']):.2f}% {dir_word} "
            f"({e_sum['pct_change']:+.2f}%; {base_label} {b_m:.2f}±{b_sd:.2f} J vs {opt_label} {o_m:.2f}±{o_sd:.2f} J)"
        )
    else:
        parts.append("GPU energy per summary comparison is UNAVAILABLE")

    e_tok = metrics["energy_per_token_net_j"]
    if e_tok["pct_change"] is not None:
        dir_w = "lower" if e_tok["pct_change"] < 0 else "higher"
        parts.append(f"net energy per generated token was {abs(e_tok['pct_change']):.2f}% {dir_w} ({e_tok['pct_change']:+.2f}%)")

    tps = metrics["decode_tokens_per_s"]
    if tps["pct_change"] is not None:
        dir_w = "faster" if tps["pct_change"] > 0 else "slower"
        parts.append(f"decode speed was {abs(tps['pct_change']):.2f}% {dir_w} ({tps['pct_change']:+.2f}%)")

    mem = metrics["nvml_vram_used_peak_mb"]
    if mem["pct_change"] is not None:
        dir_w = "lower" if mem["pct_change"] < 0 else "higher"
        parts.append(
            f"NVML peak GPU VRAM was {abs(mem['pct_change']):.2f}% {dir_w} "
            f"({mem['base']['mean']:.0f} MiB -> {mem['opt']['mean']:.0f} MiB)"
        )

    rl = paired.get("rougeL", {})
    if rl.get("pp_diff") is not None:
        ci_txt = (
            f", paired 95% CI [{rl['paired_ci_low']:+.4f}, {rl['paired_ci_high']:+.4f}]"
            if rl.get("paired_ci_low") is not None
            else ""
        )
        p_txt = f", Wilcoxon p={rl['wilcoxon_p']:.4f}" if rl.get("wilcoxon_p") is not None else ""
        parts.append(f"ROUGE-L changed by {rl['pp_diff']:+.2f} percentage points ({rl['abs_diff']:+.4f}{ci_txt}{p_txt})")

    n_b = e_sum["base"]["n"]
    n_o = e_sum["opt"]["n"]
    caveat = ""
    if n_b < config.FINAL_MIN_REPS or n_o < config.FINAL_MIN_REPS:
        caveat = (
            f" Results are indicative only because repetition count is small "
            f"({base_label} n={n_b}, {opt_label} n={n_o}; < {config.FINAL_MIN_REPS})."
        )
    return "; ".join(parts) + "." + caveat + " Scope: GPU-only telemetry."


METRIC_SPEC: list[tuple[str, str, str, bool, str]] = [
    ("gross_energy_primary_j", "Gross GPU Energy (Primary)", "J", True, "MEASURED"),
    ("gross_energy_counter_j", "Gross GPU Energy (NVML Counter)", "J", True, "MEASURED"),
    ("gross_energy_integrated_j", "Gross GPU Energy (100ms Trapezoid)", "J", True, "DERIVED"),
    ("net_energy_primary_j", "Net GPU Energy (Gross - Idle)", "J", True, "DERIVED"),
    ("energy_per_summary_gross_j", "Energy / Summary (Gross)", "J", True, "DERIVED"),
    ("energy_per_summary_net_j", "Energy / Summary (Net)", "J", True, "DERIVED"),
    ("energy_per_token_gross_j", "Energy / Output Token (Gross)", "J/tok", True, "DERIVED"),
    ("energy_per_token_net_j", "Energy / Output Token (Net)", "J/tok", True, "DERIVED"),
    ("mean_power_w", "Mean GPU Power", "W", True, "MEASURED"),
    ("idle_power_w", "Idle Baseline Power", "W", True, "MEASURED"),
    ("duration_s", "Total Benchmark Window", "s", True, "MEASURED"),
    ("mean_latency_s", "Mean Latency / Input", "s", True, "MEASURED"),
    ("median_latency_s", "Median Latency / Input", "s", True, "MEASURED"),
    ("p90_latency_s", "p90 Latency / Input", "s", True, "MEASURED"),
    ("p95_latency_s", "p95 Latency / Input", "s", True, "MEASURED"),
    ("throughput_summaries_per_s", "Throughput", "summaries/s", False, "DERIVED"),
    ("decode_tokens_per_s", "Decode Speed", "tok/s", False, "DERIVED"),
    ("nvml_vram_used_peak_mb", "Peak Device VRAM Used (NVML)", "MiB", True, "MEASURED"),
    ("peak_vram_allocated_mb", "Peak Allocated VRAM (PyTorch)", "MiB", True, "MEASURED"),
    ("peak_vram_reserved_mb", "Peak Reserved VRAM (PyTorch)", "MiB", True, "MEASURED"),
    ("mean_rouge1", "ROUGE-1 F1", "score", False, "DERIVED"),
    ("mean_rouge2", "ROUGE-2 F1", "score", False, "DERIVED"),
    ("mean_rougeL", "ROUGE-L F1", "score", False, "DERIVED"),
    ("mean_faithfulness_proxy", "Faithfulness Proxy (Source Overlap)", "score", False, "DERIVED"),
    ("total_output_tokens", "Total Output Tokens", "tokens", False, "MEASURED"),
]


def compare_experiments(
    base_runs: Sequence[dict[str, Any]],
    opt_runs: Sequence[dict[str, Any]],
    base_inputs_by_run: dict[str, list[dict[str, Any]]],
    opt_inputs_by_run: dict[str, list[dict[str, Any]]],
    base_label: str | None = None,
    opt_label: str | None = None,
) -> dict[str, Any]:
    """Compute complete pairwise statistical comparison between two configurations."""
    base_ok = [r for r in base_runs if r.get("status") == "COMPLETED"]
    opt_ok = [r for r in opt_runs if r.get("status") == "COMPLETED"]

    b_name = base_label or (base_runs[0].get("config_name") if base_runs else "Baseline")
    o_name = opt_label or (opt_runs[0].get("config_name") if opt_runs else "Candidate")

    metrics = {
        key: compare_metric_across_reps(
            _extract(base_ok, key),
            _extract(opt_ok, key),
            label=label,
            unit=unit,
            lower_is_better=lower_better,
            provenance=prov,
        )
        for key, label, unit, lower_better, prov in METRIC_SPEC
    }

    paired_quality = _aggregate_paired_quality(
        base_ok, opt_ok, base_inputs_by_run, opt_inputs_by_run
    )

    crosschecks = []
    for r in [*base_ok, *opt_ok]:
        disc = compute_discrepancy_pct(
            r.get("gross_energy_counter_j"), r.get("gross_energy_integrated_j")
        )
        crosschecks.append(
            {
                "run_id": r["run_id"],
                "config_name": r["config_name"],
                "rep_index": r.get("rep_index"),
                "counter_j": r.get("gross_energy_counter_j"),
                "integrated_j": r.get("gross_energy_integrated_j"),
                "discrepancy_pct": disc,
                "primary_method": r.get("primary_energy_method"),
            }
        )

    out = {
        "base_config": b_name,
        "opt_config": o_name,
        "base_completed_count": len(base_ok),
        "opt_completed_count": len(opt_ok),
        "base_oom_count": sum(1 for r in base_runs if r.get("status") == "OOM"),
        "opt_oom_count": sum(1 for r in opt_runs if r.get("status") == "OOM"),
        # Back-compat aliases
        "fp16_completed_count": len(base_ok),
        "nf4_completed_count": len(opt_ok),
        "fp16_oom_count": sum(1 for r in base_runs if r.get("status") == "OOM"),
        "nf4_oom_count": sum(1 for r in opt_runs if r.get("status") == "OOM"),
        "metrics": metrics,
        "paired_quality": paired_quality,
        "energy_crosschecks": crosschecks,
    }
    out["verdict_text"] = generate_conditional_verdict(out, base_label=str(b_name), opt_label=str(o_name))
    return out


def _safe_mean(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _summarize_config_runs(
    cfg_name: str,
    runs: Sequence[dict[str, Any]],
    inputs_by_run: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    ok_runs = [r for r in runs if r.get("status") == "COMPLETED"]
    cfg_meta = config.CONFIG_REGISTRY.get(cfg_name, {})

    rep_flags: list[int] = []
    empty_flags: list[int] = []
    for r in ok_runs:
        for row in inputs_by_run.get(r["run_id"], []):
            if row.get("status") == "COMPLETED":
                rep_flags.append(int(bool(row.get("has_repetition"))))
                empty_flags.append(int(bool(row.get("is_empty"))))

    repetition_rate = (sum(rep_flags) / len(rep_flags)) if rep_flags else 0.0
    empty_rate = (sum(empty_flags) / len(empty_flags)) if empty_flags else 0.0

    net_sum_j = _safe_mean(_extract(ok_runs, "energy_per_summary_net_j"))
    gross_sum_j = _safe_mean(_extract(ok_runs, "energy_per_summary_gross_j"))
    rouge_l = _safe_mean(_extract(ok_runs, "mean_rougeL"))
    faith = _safe_mean(_extract(ok_runs, "mean_faithfulness_proxy"))

    return {
        "config_name": cfg_name,
        "strategy_label": str(cfg_meta.get("strategy_label", cfg_name)),
        "backend": str(cfg_meta.get("backend", "unknown")),
        "model_id": str(cfg_meta.get("model_id") or (ok_runs[0].get("model_id") if ok_runs else "unknown")),
        "completed_runs": len(ok_runs),
        "oom_runs": sum(1 for r in runs if r.get("status") == "OOM"),
        "failed_runs": sum(1 for r in runs if r.get("status") == "FAILED"),
        "duration_s": _safe_mean(_extract(ok_runs, "duration_s")),
        "mean_power_w": _safe_mean(_extract(ok_runs, "mean_power_w")),
        "idle_power_w": _safe_mean(_extract(ok_runs, "idle_power_w")),
        "gross_energy_primary_j": _safe_mean(_extract(ok_runs, "gross_energy_primary_j")),
        "net_energy_primary_j": _safe_mean(_extract(ok_runs, "net_energy_primary_j")),
        "energy_per_summary_gross_j": gross_sum_j,
        "energy_per_summary_net_j": net_sum_j,
        "energy_per_token_net_j": _safe_mean(_extract(ok_runs, "energy_per_token_net_j")),
        "mean_latency_s": _safe_mean(_extract(ok_runs, "mean_latency_s")),
        "throughput_summaries_per_s": _safe_mean(_extract(ok_runs, "throughput_summaries_per_s")),
        "decode_tokens_per_s": _safe_mean(_extract(ok_runs, "decode_tokens_per_s")),
        "nvml_vram_used_peak_mb": _safe_mean(_extract(ok_runs, "nvml_vram_used_peak_mb")),
        "peak_vram_allocated_mb": _safe_mean(_extract(ok_runs, "peak_vram_allocated_mb")),
        "mean_rouge1": _safe_mean(_extract(ok_runs, "mean_rouge1")),
        "mean_rouge2": _safe_mean(_extract(ok_runs, "mean_rouge2")),
        "mean_rougeL": rouge_l,
        "mean_faithfulness_proxy": faith,
        "repetition_rate": repetition_rate,
        "empty_rate": empty_rate,
    }


def compute_pareto_and_sweet_spot(
    config_summaries: dict[str, dict[str, Any]],
    baseline_config: str = config.BASELINE_CONFIG_NAME,
) -> dict[str, Any]:
    """Evaluate quality gates, identify Pareto frontier, and pick lowest-energy Sweet-Spot winner."""
    base_summary = config_summaries.get(baseline_config, {})
    base_rouge_l = base_summary.get("mean_rougeL")
    rouge_l_floor = config.QUALITY_FLOOR_MIN_ROUGEL
    if base_rouge_l is not None and math.isfinite(float(base_rouge_l)):
        rouge_l_floor = max(
            config.QUALITY_FLOOR_MIN_ROUGEL,
            float(base_rouge_l) * config.QUALITY_FLOOR_ROUGEL_RETENTION,
        )

    evaluated: dict[str, dict[str, Any]] = {}
    for cfg_name, item in config_summaries.items():
        row = dict(item)
        rl = row.get("mean_rougeL")
        faith = row.get("mean_faithfulness_proxy")
        rep_rate = float(row.get("repetition_rate") or 0.0)
        emp_rate = float(row.get("empty_rate") or 0.0)

        if rl is not None and faith is not None:
            q_comp = 0.5 * float(rl) + 0.5 * float(faith)
        elif rl is not None:
            q_comp = float(rl)
        else:
            q_comp = None

        net_e = row.get("energy_per_summary_net_j")
        gross_e = row.get("energy_per_summary_gross_j")
        eff_energy = net_e if (net_e is not None and net_e > 0) else gross_e
        eff_score = (
            (q_comp / (eff_energy / 100.0))
            if (q_comp is not None and eff_energy is not None and eff_energy > 0)
            else None
        )

        completed_ok = int(row.get("completed_runs") or 0) > 0
        passes_rl = completed_ok and (rl is not None) and (float(rl) >= rouge_l_floor)
        passes_faith = completed_ok and (faith is not None) and (float(faith) >= config.QUALITY_FLOOR_MIN_FAITHFULNESS)
        passes_rep = completed_ok and (rep_rate <= config.QUALITY_FLOOR_MAX_REPETITION_RATE)
        passes_emp = completed_ok and (emp_rate <= config.QUALITY_FLOOR_MAX_EMPTY_RATE)
        passes_gate = passes_rl and passes_faith and passes_rep and passes_emp

        failures: list[str] = []
        if not completed_ok:
            failures.append("No completed runs")
        else:
            if not passes_rl:
                rl_str = f"{rl:.4f}" if rl is not None else "N/A"
                failures.append(f"ROUGE-L {rl_str} < floor {rouge_l_floor:.4f}")
            if not passes_faith:
                f_str = f"{faith:.4f}" if faith is not None else "N/A"
                failures.append(f"Faithfulness {f_str} < {config.QUALITY_FLOOR_MIN_FAITHFULNESS:.2f}")
            if not passes_rep:
                failures.append(f"Repetition {rep_rate*100:.1f}% > {config.QUALITY_FLOOR_MAX_REPETITION_RATE*100:.1f}%")
            if not passes_emp:
                failures.append(f"Empty {emp_rate*100:.1f}% > {config.QUALITY_FLOOR_MAX_EMPTY_RATE*100:.1f}%")

        row["quality_composite"] = q_comp
        row["effective_energy_j"] = eff_energy
        row["efficiency_score"] = eff_score
        row["passes_rougeL"] = passes_rl
        row["passes_faithfulness"] = passes_faith
        row["passes_repetition"] = passes_rep
        row["passes_empty"] = passes_emp
        row["passes_quality_gate"] = passes_gate
        row["quality_gate_failures"] = failures
        row["is_pareto_optimal"] = False
        row["is_sweet_spot"] = False
        row["energy_delta_vs_baseline_pct"] = pct_change(
            base_summary.get("energy_per_summary_net_j") or base_summary.get("energy_per_summary_gross_j"),
            eff_energy,
        )
        row["vram_delta_vs_baseline_pct"] = pct_change(
            base_summary.get("nvml_vram_used_peak_mb"),
            row.get("nvml_vram_used_peak_mb"),
        )
        row["rougeL_retention_pct"] = (
            (float(rl) / float(base_rouge_l) * 100.0)
            if (rl is not None and base_rouge_l and float(base_rouge_l) > 0)
            else None
        )
        evaluated[cfg_name] = row

    # Pareto frontier: minimize effective_energy_j, maximize quality_composite
    pareto_candidates = [
        r for r in evaluated.values()
        if r["effective_energy_j"] is not None and r["quality_composite"] is not None
    ]
    pareto_frontier: list[dict[str, Any]] = []
    for cand in sorted(pareto_candidates, key=lambda x: (x["effective_energy_j"], -x["quality_composite"])):
        dominated = False
        for other in pareto_candidates:
            if other["config_name"] == cand["config_name"]:
                continue
            if (
                other["effective_energy_j"] <= cand["effective_energy_j"]
                and other["quality_composite"] >= cand["quality_composite"]
                and (
                    other["effective_energy_j"] < cand["effective_energy_j"]
                    or other["quality_composite"] > cand["quality_composite"]
                )
            ):
                dominated = True
                break
        if not dominated:
            cand["is_pareto_optimal"] = True
            pareto_frontier.append(cand)

    # Sweet-Spot Winner: lowest effective_energy_j among configs passing Quality Gate
    passing = [
        r for r in evaluated.values()
        if r["passes_quality_gate"] and r["effective_energy_j"] is not None
    ]
    winner: dict[str, Any] | None = None
    if passing:
        winner = min(passing, key=lambda r: (r["effective_energy_j"], -(r["quality_composite"] or 0.0)))
        winner["is_sweet_spot"] = True

    # Build verdict text
    if winner is None:
        verdict = (
            f"No configuration passed all summarization quality gates "
            f"(ROUGE-L floor {rouge_l_floor:.4f}, Faithfulness >= {config.QUALITY_FLOOR_MIN_FAITHFULNESS:.2f}). "
            "Scope: GPU-only telemetry."
        )
    elif base_summary and winner["config_name"] != baseline_config:
        w_name = winner["config_name"]
        e_chg = winner.get("energy_delta_vs_baseline_pct")
        e_txt = f"{abs(e_chg):.1f}% lower net GPU energy/summary ({e_chg:+.1f}%)" if e_chg is not None else "measured energy"
        b_tps = base_summary.get("decode_tokens_per_s")
        w_tps = winner.get("decode_tokens_per_s")
        spd_txt = (
            f"{(w_tps / b_tps):.2f}x throughput ({b_tps:.1f} -> {w_tps:.1f} tok/s)"
            if (b_tps and w_tps and b_tps > 0)
            else "measured throughput"
        )
        v_chg = winner.get("vram_delta_vs_baseline_pct")
        v_txt = (
            f"NVML peak VRAM {v_chg:+.1f}% ({base_summary.get('nvml_vram_used_peak_mb', 0):.0f} -> {winner.get('nvml_vram_used_peak_mb', 0):.0f} MiB)"
            if v_chg is not None
            else "NVML VRAM recorded"
        )
        ret_txt = (
            f"retaining {winner['rougeL_retention_pct']:.1f}% of baseline ROUGE-L ({winner['mean_rougeL']:.4f} vs {base_rouge_l:.4f})"
            if winner.get("rougeL_retention_pct") is not None
            else f"ROUGE-L {winner['mean_rougeL']:.4f}"
        )
        faith_txt = f"faithfulness {winner['mean_faithfulness_proxy']:.4f}" if winner.get("mean_faithfulness_proxy") is not None else ""
        verdict = (
            f"Sweet-Spot Winner: `{w_name}` ({winner['strategy_label']}) achieved {e_txt} "
            f"({winner['effective_energy_j']:.2f} J vs {base_summary.get('energy_per_summary_net_j', 0):.2f} J), "
            f"{spd_txt}, {v_txt}, while {ret_txt}" + (f" and {faith_txt}" if faith_txt else "") + ". Scope: GPU-only telemetry."
        )
    else:
        verdict = (
            f"Sweet-Spot Winner: `{winner['config_name']}` ({winner['strategy_label']}) "
            f"with {winner['effective_energy_j']:.2f} J/summary, ROUGE-L {winner['mean_rougeL']:.4f}, "
            f"and faithfulness {winner['mean_faithfulness_proxy']:.4f}. Scope: GPU-only telemetry."
        )

    return {
        "baseline_config": baseline_config,
        "quality_floor": {
            "rougeL_floor": rouge_l_floor,
            "baseline_rougeL": base_rouge_l,
            "retention_ratio": config.QUALITY_FLOOR_ROUGEL_RETENTION,
            "min_rougeL_abs": config.QUALITY_FLOOR_MIN_ROUGEL,
            "min_faithfulness": config.QUALITY_FLOOR_MIN_FAITHFULNESS,
            "max_repetition_rate": config.QUALITY_FLOOR_MAX_REPETITION_RATE,
            "max_empty_rate": config.QUALITY_FLOOR_MAX_EMPTY_RATE,
        },
        "configs": evaluated,
        "pareto_frontier": [r["config_name"] for r in pareto_frontier],
        "sweet_spot_winner": winner["config_name"] if winner else None,
        "verdict_text": verdict,
    }


def compare_multi_config(
    runs_by_config: dict[str, Sequence[dict[str, Any]]],
    inputs_by_config: dict[str, dict[str, list[dict[str, Any]]]],
    baseline_config: str = config.BASELINE_CONFIG_NAME,
) -> dict[str, Any]:
    """Run pairwise comparisons vs `baseline_config` plus Pareto & Sweet-Spot analysis."""
    ordered_configs = [
        c for c in config.DEFAULT_ACTIVE_CONFIGS if c in runs_by_config
    ] + [
        c for c in sorted(runs_by_config.keys()) if c not in config.DEFAULT_ACTIVE_CONFIGS
    ]

    config_summaries = {
        cfg: _summarize_config_runs(cfg, runs_by_config[cfg], inputs_by_config.get(cfg, {}))
        for cfg in ordered_configs
    }

    pareto_res = compute_pareto_and_sweet_spot(config_summaries, baseline_config=baseline_config)

    pairwise_vs_baseline: dict[str, dict[str, Any]] = {}
    base_runs = runs_by_config.get(baseline_config, [])
    base_inputs = inputs_by_config.get(baseline_config, {})
    for cfg in ordered_configs:
        if cfg == baseline_config:
            continue
        if base_runs:
            pairwise_vs_baseline[cfg] = compare_experiments(
                base_runs,
                runs_by_config[cfg],
                base_inputs,
                inputs_by_config.get(cfg, {}),
                base_label=baseline_config,
                opt_label=cfg,
            )

    crosschecks = []
    for cfg in ordered_configs:
        for r in runs_by_config[cfg]:
            if r.get("status") != "COMPLETED":
                continue
            disc = compute_discrepancy_pct(
                r.get("gross_energy_counter_j"), r.get("gross_energy_integrated_j")
            )
            crosschecks.append(
                {
                    "run_id": r["run_id"],
                    "config_name": r["config_name"],
                    "rep_index": r.get("rep_index"),
                    "counter_j": r.get("gross_energy_counter_j"),
                    "integrated_j": r.get("gross_energy_integrated_j"),
                    "discrepancy_pct": disc,
                    "primary_method": r.get("primary_energy_method"),
                }
            )

    return {
        "baseline_config": baseline_config,
        "configs_present": ordered_configs,
        "config_summaries": pareto_res["configs"],
        "quality_floor": pareto_res["quality_floor"],
        "pareto_frontier": pareto_res["pareto_frontier"],
        "sweet_spot_winner": pareto_res["sweet_spot_winner"],
        "verdict_text": pareto_res["verdict_text"],
        "pairwise_vs_baseline": pairwise_vs_baseline,
        "energy_crosschecks": crosschecks,
    }
