"""Generate a multi-config Markdown report with Quality-Gated Pareto & Sweet-Spot analysis."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from core.evaluation import compare_multi_config  # noqa: E402
from storage.repository import BenchmarkRepository  # noqa: E402


def _fmt_num(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "UNAVAILABLE"
    return f"{val:.{digits}f}{suffix}"


def _fmt_mean_sd(summary: dict, digits: int = 2) -> str:
    if summary.get("mean") is None:
        return "UNAVAILABLE"
    m = summary["mean"]
    sd = summary.get("sd")
    n = summary.get("n", 0)
    if n >= 2 and sd is not None:
        return f"{m:.{digits}f} ± {sd:.{digits}f} (n={n})"
    return f"{m:.{digits}f} (n={n})"


def generate_experiment_report(
    db_path: Path = config.DB_PATH,
    output_path: Path = config.EXPERIMENT_REPORT_MD,
    experiment_group_id: str | None = None,
) -> Path:
    repo = BenchmarkRepository(db_path)
    groups = repo.list_experiment_groups(include_synthetic=False, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=False, exclude_deprecated=False)
    if not groups:
        raise RuntimeError(
            f"No real (non-synthetic) runs found in {db_path}. "
            "Run a benchmark first before generating a report."
        )

    target_group = experiment_group_id or groups[0]["experiment_group_id"]
    runs = repo.list_runs(experiment_group_id=target_group, include_synthetic=False)

    runs_by_config: dict[str, list[dict]] = {}
    inputs_by_config: dict[str, dict[str, list[dict]]] = {}
    for r in runs:
        cfg_name = r["config_name"]
        runs_by_config.setdefault(cfg_name, []).append(r)
        inputs_by_config.setdefault(cfg_name, {})[r["run_id"]] = repo.get_run_inputs(r["run_id"])

    multi = compare_multi_config(
        runs_by_config,
        inputs_by_config,
        baseline_config=config.BASELINE_CONFIG_NAME,
    )

    sample_run = runs[0]
    env = repo.get_environment(sample_run["env_id"]) if sample_run.get("env_id") else {}
    all_warnings = []
    for r in runs:
        for w in repo.get_warnings(r["run_id"]):
            all_warnings.append((r["config_name"], r["rep_index"], w))

    tier = sample_run.get("run_tier", "unknown")
    tier_label = "PILOT — NOT FINAL" if tier == "pilot" else tier.upper()
    qf = multi["quality_floor"]

    lines = [
        f"# ZEROTRACE Multi-Backend Sweet-Spot Report (`{target_group}`)",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Run Tier:** **{tier_label}**",
        f"- **Dataset:** `{sample_run['dataset_source']}` (`n={sample_run['dataset_size']}`, SHA-256 `{sample_run['dataset_sha256']}`)",
        f"- **Prompt Version:** `{sample_run['prompt_version']}`",
        f"- **Baseline:** `{multi['baseline_config']}`",
        f"- **Telemetry Scope:** **GPU-only energy** (NVML). Does not include CPU, RAM, display, or AC wall power.",
        "",
        "## Environment Snapshot",
        "",
        f"- **GPU:** {env.get('gpu_name', 'unknown')} (Enforced Power Limit: {env.get('enforced_power_limit_w', 'N/A')} W)",
        f"- **Driver / CUDA / PyTorch:** {env.get('driver_version', 'N/A')} / {env.get('cuda_version', 'N/A')} / {env.get('torch_version', 'N/A')}",
        f"- **Transformers / OS:** {env.get('transformers_version', 'N/A')} / {env.get('os_version', 'N/A')}",
        f"- **Power Mode / Charger:** {env.get('power_mode', 'N/A')} | {env.get('charger_state', 'N/A')}",
        "",
        "## Sweet-Spot Recommendation",
        "",
        f"> {multi['verdict_text']}",
        "",
        f"- **Pareto-Optimal Configs:** {', '.join(f'`{c}`' for c in multi['pareto_frontier']) or 'None'}",
        f"- **Quality Floor:** ROUGE-L >= `{qf['rougeL_floor']:.4f}`, Faithfulness >= `{qf['min_faithfulness']:.2f}`, "
        f"Repetition <= `{qf['max_repetition_rate']*100:.1f}%`, Empty <= `{qf['max_empty_rate']*100:.1f}%`",
        "",
        "## Multi-Config Comparison Summary",
        "",
        "*Sign convention: negative `%` = reduction; positive `%` = increase.*",
        "",
        "| Config | Strategy | Duration (s) | Avg Power (W) | Net Energy / Run (J) | Net J / Summary | Energy Δ vs Base | Decode (tok/s) | NVML Peak VRAM (MiB) | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Quality Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for cfg_name in multi["configs_present"]:
        s = multi["config_summaries"][cfg_name]
        gate_txt = "**PASS**" if s["passes_quality_gate"] else ("FAIL: " + "; ".join(s["quality_gate_failures"]))
        if s.get("is_sweet_spot"):
            gate_txt = "**SWEET SPOT · PASS**"
        elif s.get("is_pareto_optimal") and s["passes_quality_gate"]:
            gate_txt = "PARETO · PASS"
        chg = f"{s['energy_delta_vs_baseline_pct']:+.2f}%" if s["energy_delta_vs_baseline_pct"] is not None else "0.00%"
        lines.append(
            f"| `{cfg_name}` | {s['strategy_label']} | {_fmt_num(s['duration_s'])} | {_fmt_num(s['mean_power_w'])} | "
            f"{_fmt_num(s['net_energy_primary_j'])} | {_fmt_num(s['energy_per_summary_net_j'])} | {chg} | "
            f"{_fmt_num(s['decode_tokens_per_s'])} | {_fmt_num(s['nvml_vram_used_peak_mb'], 0)} | "
            f"{_fmt_num(s['mean_rouge1'], 4)} | {_fmt_num(s['mean_rouge2'], 4)} | {_fmt_num(s['mean_rougeL'], 4)} | "
            f"{_fmt_num(s['mean_faithfulness_proxy'], 4)} | {gate_txt} |"
        )

    if multi["pairwise_vs_baseline"]:
        lines.extend(["", f"## Pairwise Details vs `{multi['baseline_config']}`", ""])
        for cfg_name, pw in multi["pairwise_vs_baseline"].items():
            lines.append(f"### `{cfg_name}` vs `{multi['baseline_config']}`")
            lines.append("")
            lines.append(f"> {pw['verdict_text']}")
            lines.append("")
            lines.append("| Metric | Baseline | Candidate | % Change | Welch p |")
            lines.append("|---|---|---|---|---|")
            for mkey in (
                "energy_per_summary_net_j",
                "energy_per_summary_gross_j",
                "energy_per_token_net_j",
                "mean_power_w",
                "duration_s",
                "decode_tokens_per_s",
                "nvml_vram_used_peak_mb",
                "mean_rougeL",
                "mean_faithfulness_proxy",
            ):
                m = pw["metrics"][mkey]
                digits = 4 if ("rouge" in mkey or "faithfulness" in mkey or "token" in mkey) else 2
                chg = f"{m['pct_change']:+.2f}%" if m["pct_change"] is not None else "N/A"
                p_str = f"{m['p_welch']:.4f}" if m["p_welch"] is not None else "N/A"
                lines.append(
                    f"| {m['metric']} | {_fmt_mean_sd(m['base'], digits)} | {_fmt_mean_sd(m['opt'], digits)} | {chg} | {p_str} |"
                )
            lines.append("")

    lines.extend(
        [
            "## NVML Energy Counter vs 100 ms Trapezoid Cross-Check",
            "",
            "| Config | Rep | Primary Method | Counter (J) | Trapezoid (J) | Discrepancy (%) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for cc in multi["energy_crosschecks"]:
        cj = f"{cc['counter_j']:.2f}" if cc["counter_j"] is not None else "UNAVAILABLE"
        ij = f"{cc['integrated_j']:.2f}" if cc["integrated_j"] is not None else "UNAVAILABLE"
        dj = f"{cc['discrepancy_pct']:+.2f}%" if cc["discrepancy_pct"] is not None else "N/A"
        lines.append(
            f"| `{cc['config_name']}` | {cc['rep_index']} | {cc['primary_method']} | {cj} | {ij} | {dj} |"
        )

    lines.extend(["", "## Recorded Warnings", ""])
    if not all_warnings:
        lines.append("None.")
    else:
        for cfg_name, rep_idx, w in all_warnings:
            lines.append(f"- **[{w['severity']}] {w['code']}** (`{cfg_name}` rep {rep_idx}): {w['message']}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ZEROTRACE Markdown report from SQLite.")
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--output", type=Path, default=config.EXPERIMENT_REPORT_MD)
    parser.add_argument("--group-id", type=str, default=None)
    args = parser.parse_args()
    out = generate_experiment_report(db_path=args.db, output_path=args.output, experiment_group_id=args.group_id)
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
