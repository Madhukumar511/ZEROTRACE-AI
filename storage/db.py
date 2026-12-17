"""SQLite schema definition and forward migration runner for ZEROTRACE."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1

MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS environment (
    env_id TEXT PRIMARY KEY,
    captured_at_utc TEXT NOT NULL,
    os_version TEXT,
    python_version TEXT,
    cpu_name TEXT,
    gpu_name TEXT,
    driver_version TEXT,
    cuda_version TEXT,
    torch_version TEXT,
    transformers_version TEXT,
    bitsandbytes_version TEXT,
    pynvml_version TEXT,
    power_mode TEXT,
    charger_state TEXT,
    enforced_power_limit_w REAL,
    nvml_total_vram_mb REAL,
    initial_temp_c REAL,
    initial_sm_clock_mhz INTEGER,
    initial_mem_clock_mhz INTEGER,
    power_polling_supported INTEGER,
    energy_counter_supported INTEGER
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    experiment_group_id TEXT,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    run_tier TEXT NOT NULL,
    is_synthetic INTEGER NOT NULL DEFAULT 0,
    config_name TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    quant_config_json TEXT,
    dataset_source TEXT,
    dataset_sha256 TEXT,
    dataset_size INTEGER,
    prompt_version TEXT,
    prompt_text TEXT,
    seed INTEGER,
    rep_index INTEGER,
    schedule_index INTEGER,
    env_id TEXT,
    warmup_iters INTEGER,
    warmup_duration_s REAL,
    cooldown_start_temp_c REAL,
    cooldown_end_temp_c REAL,
    cooldown_wait_s REAL,
    cooldown_timed_out INTEGER,
    idle_duration_s REAL,
    idle_power_w REAL,
    duration_s REAL,
    completed_inputs INTEGER,
    failed_inputs INTEGER,
    total_input_tokens INTEGER,
    total_output_tokens INTEGER,
    primary_energy_method TEXT,
    gross_energy_counter_j REAL,
    gross_energy_integrated_j REAL,
    gross_energy_primary_j REAL,
    net_energy_primary_j REAL,
    energy_discrepancy_pct REAL,
    energy_per_summary_gross_j REAL,
    energy_per_summary_net_j REAL,
    energy_per_token_gross_j REAL,
    energy_per_token_net_j REAL,
    mean_power_w REAL,
    power_sample_count INTEGER,
    spike_outlier_count INTEGER,
    mean_latency_s REAL,
    median_latency_s REAL,
    p90_latency_s REAL,
    p95_latency_s REAL,
    throughput_summaries_per_s REAL,
    decode_tokens_per_s REAL,
    peak_vram_allocated_mb REAL,
    peak_vram_reserved_mb REAL,
    nvml_vram_used_before_mb REAL,
    nvml_vram_used_peak_mb REAL,
    nvml_vram_total_mb REAL,
    mean_rouge1 REAL,
    mean_rouge2 REAL,
    mean_rougeL REAL,
    mean_faithfulness_proxy REAL,
    start_temp_c REAL,
    end_temp_c REAL,
    max_temp_c REAL,
    throttle_events_count INTEGER,
    error_message TEXT,
    notes TEXT,
    raw_power_csv_path TEXT,
    FOREIGN KEY (env_id) REFERENCES environment (env_id)
);

CREATE TABLE IF NOT EXISTS run_inputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    input_index INTEGER NOT NULL,
    input_id TEXT NOT NULL,
    reference_summary TEXT,
    generated_summary TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    input_truncated INTEGER,
    output_truncated INTEGER,
    is_empty INTEGER,
    has_repetition INTEGER,
    latency_s REAL,
    generate_time_s REAL,
    decode_tokens_per_s REAL,
    rouge1 REAL,
    rouge2 REAL,
    rougeL REAL,
    faithfulness_proxy REAL,
    unsupported_entities_json TEXT,
    status TEXT NOT NULL,
    error_message TEXT,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS power_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    timestamp_utc TEXT,
    rel_time_s REAL,
    phase TEXT,
    power_w REAL,
    energy_counter_mj REAL,
    temp_c REAL,
    sm_clock_mhz INTEGER,
    mem_clock_mhz INTEGER,
    gpu_util_pct INTEGER,
    mem_util_pct INTEGER,
    nvml_mem_used_mb REAL,
    throttle_reasons INTEGER,
    is_spike_outlier INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE TABLE IF NOT EXISTS warnings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    code TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);

CREATE INDEX IF NOT EXISTS idx_runs_group ON runs (experiment_group_id);
CREATE INDEX IF NOT EXISTS idx_runs_config ON runs (config_name);
CREATE INDEX IF NOT EXISTS idx_run_inputs_run_id ON run_inputs (run_id);
CREATE INDEX IF NOT EXISTS idx_power_samples_run_id ON power_samples (run_id);
CREATE INDEX IF NOT EXISTS idx_warnings_run_id ON warnings (run_id);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open an SQLite connection with foreign keys and Row factory enabled."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: Path) -> None:
    """Create database tables and apply pending schema migrations."""
    conn = get_connection(db_path)
    try:
        conn.executescript(MIGRATION_V1_SQL)
        row = conn.execute(
            "SELECT version FROM schema_migrations WHERE version = ?",
            (SCHEMA_VERSION,),
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
            )
        conn.commit()
    finally:
        conn.close()
