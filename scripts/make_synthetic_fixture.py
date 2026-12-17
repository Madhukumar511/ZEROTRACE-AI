"""Generate clearly labelled 5-config SYNTHETIC demo data for UI & Pareto testing."""

from __future__ import annotations

import json
import math
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from core.power import write_power_samples_csv  # noqa: E402
from storage.repository import BenchmarkRepository  # noqa: E402


def generate_synthetic_fixture(
    db_path: Path = config.SYNTHETIC_DB_PATH,
    raw_dir: Path = config.RAW_POWER_DIR,
) -> Path:
    """Create a fresh 5-config SYNTHETIC SQLite database and CSVs for dashboard smoke testing."""
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()

    repo = BenchmarkRepository(db_path)
    env_id = repo.save_environment(
        {
            "os_version": "SYNTHETIC-Windows-11",
            "python_version": "3.11.1",
            "cpu_name": "SYNTHETIC CPU",
            "gpu_name": "SYNTHETIC RTX 4050 Laptop GPU (DEMO FIXTURE)",
            "driver_version": "617.71",
            "cuda_version": "12.8",
            "torch_version": "2.11.0+cu128",
            "transformers_version": "5.23.0",
            "bitsandbytes_version": "0.50.2",
            "pynvml_version": "13.615.71",
            "power_mode": "SYNTHETIC Best Performance",
            "charger_state": "SYNTHETIC AC_Connected",
            "enforced_power_limit_w": 80.0,
            "nvml_total_vram_mb": 6141.0,
            "initial_temp_c": 46.0,
            "initial_sm_clock_mhz": 210,
            "initial_mem_clock_mhz": 8000,
            "power_polling_supported": 1,
            "energy_counter_supported": 1,
        }
    )

    group_id = "SYNTHETIC-5cfg-demo-001"
    base_time = datetime(2026, 12, 17, 10, 0, 0, tzinfo=timezone.utc)
    n_inputs = 10

    # Profiles: qwen05b_gguf intentionally fails ROUGE-L floor (0.142 < 0.17) to test Quality Gate UI
    profiles = {
        "fp16_baseline": dict(lat=1.35, power=49.5, nvml_mb=3450.0, alloc_mb=3018.0, r1=0.285, r2=0.052, rl=0.201, faith=0.79, tok=38),
        "fp16_batched": dict(lat=0.38, power=68.0, nvml_mb=3920.0, alloc_mb=3480.0, r1=0.282, r2=0.050, rl=0.198, faith=0.78, tok=34),
        "gguf_q4km": dict(lat=0.45, power=44.0, nvml_mb=1780.0, alloc_mb=None, r1=0.278, r2=0.049, rl=0.194, faith=0.77, tok=34),
        "qwen05b_gguf": dict(lat=0.25, power=32.0, nvml_mb=980.0, alloc_mb=None, r1=0.205, r2=0.028, rl=0.142, faith=0.66, tok=32),
        "distilbart_xsum": dict(lat=0.28, power=38.0, nvml_mb=1420.0, alloc_mb=620.0, r1=0.365, r2=0.145, rl=0.292, faith=0.81, tok=24),
    }

    sample_texts = [
        ("BBC-SYN-01", "A council approved plans to build 250 solar homes near Bristol by 2027."),
        ("BBC-SYN-02", "Engineers tested a new battery ferry operating across the Clyde river."),
        ("BBC-SYN-03", "Rail commuters faced delays after signal repairs in Manchester."),
        ("BBC-SYN-04", "Researchers mapped seagrass beds off the Cornwall coast this summer."),
        ("BBC-SYN-05", "Local libraries extended evening opening hours for GCSE revision."),
        ("BBC-SYN-06", "A community bakery in Cardiff won a national sourdough award."),
        ("BBC-SYN-07", "Museum volunteers restored a 1920s steam locomotive boiler."),
        ("BBC-SYN-08", "Flood barriers were deployed along the River Severn after heavy rain."),
        ("BBC-SYN-09", "Youth rowing clubs received grants for adaptive boats in Nottingham."),
        ("BBC-SYN-10", "Hospital solar panels generated 18% of daytime electricity in July."),
    ]

    sched_idx = 0
    for rep in (1, 2):
        for cfg_name, prof in profiles.items():
            sched_idx += 1
            run_id = f"SYNTHETIC-{cfg_name}-r{rep}-{uuid.uuid4().hex[:8]}"
            mean_lat = prof["lat"] * (1.0 + 0.02 * (rep - 1))
            duration_s = mean_lat * n_inputs
            mean_power = prof["power"]
            idle_power = 2.5
            gross_trap_j = mean_power * duration_s
            gross_counter_j = gross_trap_j * 2.1  # simulates implausible NVML counter
            net_j = gross_trap_j - idle_power * duration_s
            total_out_toks = n_inputs * prof["tok"]

            samples = []
            for s_idx in range(32):
                t_rel = s_idx * (duration_s / 31.0)
                pw = mean_power + 3.0 * math.sin(s_idx * 0.4)
                samples.append(
                    {
                        "timestamp_utc": (base_time + timedelta(seconds=t_rel)).isoformat(),
                        "rel_time_s": round(t_rel, 3),
                        "phase": "benchmark",
                        "power_w": round(pw, 2),
                        "energy_counter_mj": round(pw * 2.1 * t_rel * 1000.0, 1),
                        "temp_c": round(48.0 + 0.12 * s_idx, 1),
                        "sm_clock_mhz": 2100,
                        "mem_clock_mhz": 8000,
                        "gpu_util_pct": 85,
                        "mem_util_pct": 45,
                        "nvml_mem_used_mb": prof["nvml_mb"],
                        "throttle_reasons": 0,
                        "is_spike_outlier": 0,
                    }
                )
            raw_csv = write_power_samples_csv(samples, raw_dir / f"SYNTHETIC_{run_id}.csv")

            cfg_meta = config.CONFIG_REGISTRY[cfg_name]
            repo.create_run(
                {
                    "run_id": run_id,
                    "experiment_group_id": group_id,
                    "created_at": (base_time + timedelta(minutes=sched_idx * 3)).isoformat(),
                    "status": "COMPLETED",
                    "run_tier": "SYNTHETIC",
                    "is_synthetic": 1,
                    "config_name": cfg_name,
                    "model_id": f"SYNTHETIC/{cfg_meta['model_id']}",
                    "model_revision": "SYNTHETIC-DEMO-REV",
                    "quant_config_json": json.dumps(cfg_meta),
                    "dataset_source": "SYNTHETIC_DEMO",
                    "dataset_sha256": "SYNTHETIC_SHA256_DEMO_FIXTURE",
                    "dataset_size": n_inputs,
                    "prompt_version": config.PROMPT_VERSION,
                    "prompt_text": config.PROMPT_TEXT,
                    "seed": 42,
                    "rep_index": rep,
                    "schedule_index": sched_idx,
                    "env_id": env_id,
                    "warmup_iters": 10,
                    "warmup_duration_s": 21.0,
                    "cooldown_start_temp_c": 52.0,
                    "cooldown_end_temp_c": 49.0,
                    "cooldown_wait_s": 2.0,
                    "cooldown_timed_out": 0,
                    "idle_duration_s": 30.0,
                    "idle_power_w": idle_power,
                    "duration_s": duration_s,
                    "completed_inputs": n_inputs,
                    "failed_inputs": 0,
                    "total_input_tokens": n_inputs * 280,
                    "total_output_tokens": total_out_toks,
                    "primary_energy_method": "trapezoid_fallback_counter_implausible",
                    "gross_energy_counter_j": gross_counter_j,
                    "gross_energy_integrated_j": gross_trap_j,
                    "gross_energy_primary_j": gross_trap_j,
                    "net_energy_primary_j": net_j,
                    "energy_discrepancy_pct": ((gross_trap_j - gross_counter_j) / gross_counter_j) * 100.0,
                    "energy_per_summary_gross_j": gross_trap_j / n_inputs,
                    "energy_per_summary_net_j": net_j / n_inputs,
                    "energy_per_token_gross_j": gross_trap_j / total_out_toks,
                    "energy_per_token_net_j": net_j / total_out_toks,
                    "mean_power_w": mean_power,
                    "power_sample_count": len(samples),
                    "spike_outlier_count": 0,
                    "mean_latency_s": mean_lat,
                    "median_latency_s": mean_lat * 0.98,
                    "p90_latency_s": mean_lat * 1.12,
                    "p95_latency_s": mean_lat * 1.18,
                    "throughput_summaries_per_s": n_inputs / duration_s,
                    "decode_tokens_per_s": total_out_toks / duration_s,
                    "peak_vram_allocated_mb": prof["alloc_mb"],
                    "peak_vram_reserved_mb": (prof["alloc_mb"] + 40.0) if prof["alloc_mb"] else None,
                    "nvml_vram_used_before_mb": 420.0,
                    "nvml_vram_used_peak_mb": prof["nvml_mb"],
                    "nvml_vram_total_mb": 6141.0,
                    "mean_rouge1": prof["r1"],
                    "mean_rouge2": prof["r2"],
                    "mean_rougeL": prof["rl"],
                    "mean_faithfulness_proxy": prof["faith"],
                    "start_temp_c": 48.0,
                    "end_temp_c": 54.0,
                    "max_temp_c": 55.0,
                    "throttle_events_count": 0,
                    "notes": "SYNTHETIC DEMO DATA — NOT REAL GPU MEASUREMENTS",
                    "raw_power_csv_path": str(raw_csv),
                }
            )

            input_rows = []
            for idx, (doc_id, ref) in enumerate(sample_texts):
                lat_i = mean_lat * (0.9 + 0.02 * idx)
                gen_sum = (
                    ref
                    if cfg_name != "qwen05b_gguf"
                    else "London Heathrow officials discussed vague weather updates."
                )
                unsup = '["London Heathrow"]' if cfg_name == "qwen05b_gguf" else "[]"
                input_rows.append(
                    {
                        "input_index": idx,
                        "input_id": doc_id,
                        "reference_summary": ref,
                        "generated_summary": f"[SYNTHETIC {cfg_name}] {gen_sum}",
                        "input_tokens": 270 + idx * 5,
                        "output_tokens": prof["tok"],
                        "input_truncated": 0,
                        "output_truncated": 0,
                        "is_empty": 0,
                        "has_repetition": 0,
                        "latency_s": round(lat_i, 4),
                        "generate_time_s": round(lat_i * 0.95, 4),
                        "decode_tokens_per_s": round(prof["tok"] / (lat_i * 0.95), 2),
                        "rouge1": round(prof["r1"], 4),
                        "rouge2": round(prof["r2"], 4),
                        "rougeL": round(prof["rl"], 4),
                        "faithfulness_proxy": prof["faith"],
                        "unsupported_entities_json": unsup,
                        "status": "COMPLETED",
                        "error_message": "",
                    }
                )
            repo.insert_run_inputs(run_id, input_rows)
            repo.insert_power_samples(run_id, samples)
            repo.insert_warnings(
                run_id,
                [
                    {
                        "code": "SYNTHETIC_FIXTURE",
                        "severity": "WARN",
                        "message": "SYNTHETIC DEMO DATA — NOT REAL GPU MEASUREMENTS.",
                    }
                ],
            )

    return db_path


if __name__ == "__main__":
    out_path = generate_synthetic_fixture()
    print(f"Created 5-config SYNTHETIC fixture database at: {out_path}")
