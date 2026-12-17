"""Repository layer for persisting and querying ZEROTRACE benchmark data."""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import config
from storage.db import get_connection, init_db

VALID_EXPORT_TABLES = ("runs", "run_inputs", "power_samples", "environment", "warnings")


class BenchmarkRepository:
    """Append-only SQLite repository isolating synthetic fixtures by default."""

    def __init__(self, db_path: Path = config.DB_PATH):
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def _insert_row(self, table: str, data: dict[str, Any]) -> None:
        cols = list(data.keys())
        placeholders = ", ".join("?" for _ in cols)
        col_sql = ", ".join(cols)
        sql = f"INSERT INTO {table} ({col_sql}) VALUES ({placeholders})"
        conn = get_connection(self.db_path)
        try:
            conn.execute(sql, [data[c] for c in cols])
            conn.commit()
        finally:
            conn.close()

    def save_environment(self, env: dict[str, Any]) -> str:
        env_id = str(env.get("env_id") or uuid.uuid4())
        payload = {**env, "env_id": env_id}
        if "captured_at_utc" not in payload:
            payload["captured_at_utc"] = datetime.now(timezone.utc).isoformat()
        self._insert_row("environment", payload)
        return env_id

    def create_run(self, run_data: dict[str, Any]) -> str:
        run_id = str(run_data.get("run_id") or uuid.uuid4())
        payload = {**run_data, "run_id": run_id}
        if "created_at" not in payload:
            payload["created_at"] = datetime.now(timezone.utc).isoformat()
        if "is_synthetic" not in payload:
            payload["is_synthetic"] = 0
        self._insert_row("runs", payload)
        return run_id

    def update_run(self, run_id: str, updates: dict[str, Any]) -> None:
        if not updates:
            return
        assigns = ", ".join(f"{k} = ?" for k in updates.keys())
        sql = f"UPDATE runs SET {assigns} WHERE run_id = ?"
        conn = get_connection(self.db_path)
        try:
            cur = conn.execute(sql, [*updates.values(), run_id])
            if cur.rowcount == 0:
                raise KeyError(f"Run '{run_id}' does not exist.")
            conn.commit()
        finally:
            conn.close()

    def insert_run_inputs(self, run_id: str, rows: Sequence[dict[str, Any]]) -> None:
        if not rows:
            return
        cols = [
            "run_id",
            "input_index",
            "input_id",
            "reference_summary",
            "generated_summary",
            "input_tokens",
            "output_tokens",
            "input_truncated",
            "output_truncated",
            "is_empty",
            "has_repetition",
            "latency_s",
            "generate_time_s",
            "decode_tokens_per_s",
            "rouge1",
            "rouge2",
            "rougeL",
            "faithfulness_proxy",
            "unsupported_entities_json",
            "status",
            "error_message",
        ]
        sql = f"INSERT INTO run_inputs ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        conn = get_connection(self.db_path)
        try:
            conn.executemany(
                sql,
                [[run_id if c == "run_id" else r.get(c) for c in cols] for r in rows],
            )
            conn.commit()
        finally:
            conn.close()

    def insert_power_samples(self, run_id: str, samples: Sequence[dict[str, Any]]) -> None:
        if not samples:
            return
        cols = [
            "run_id",
            "timestamp_utc",
            "rel_time_s",
            "phase",
            "power_w",
            "energy_counter_mj",
            "temp_c",
            "sm_clock_mhz",
            "mem_clock_mhz",
            "gpu_util_pct",
            "mem_util_pct",
            "nvml_mem_used_mb",
            "throttle_reasons",
            "is_spike_outlier",
        ]
        sql = f"INSERT INTO power_samples ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        conn = get_connection(self.db_path)
        try:
            conn.executemany(
                sql,
                [
                    [
                        run_id
                        if c == "run_id"
                        else (int(s.get(c, 0)) if c == "is_spike_outlier" else s.get(c))
                        for c in cols
                    ]
                    for s in samples
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def insert_warnings(self, run_id: str, warnings: Sequence[dict[str, Any]]) -> None:
        if not warnings:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        sql = "INSERT INTO warnings (run_id, code, severity, message, created_at) VALUES (?, ?, ?, ?, ?)"
        conn = get_connection(self.db_path)
        try:
            conn.executemany(
                sql,
                [
                    (
                        run_id,
                        str(w.get("code", "WARNING")),
                        str(w.get("severity", "WARN")),
                        str(w.get("message", "")),
                        str(w.get("created_at") or now_iso),
                    )
                    for w in warnings
                ],
            )
            conn.commit()
        finally:
            conn.close()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_environment(self, env_id: str) -> dict[str, Any] | None:
        conn = get_connection(self.db_path)
        try:
            row = conn.execute("SELECT * FROM environment WHERE env_id = ?", (env_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def list_runs(
        self,
        config_name: str | None = None,
        config_names: Sequence[str] | None = None,
        exclude_deprecated: bool = False,
        run_tier: str | None = None,
        status: str | None = None,
        experiment_group_id: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        include_synthetic: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if not include_synthetic:
            clauses.append("is_synthetic = 0")
        if config_name:
            clauses.append("config_name = ?")
            params.append(config_name)
        if config_names:
            placeholders = ", ".join("?" for _ in config_names)
            clauses.append(f"config_name IN ({placeholders})")
            params.extend(list(config_names))
        if exclude_deprecated and config.DEPRECATED_CONFIGS:
            dep_list = sorted(config.DEPRECATED_CONFIGS)
            placeholders = ", ".join("?" for _ in dep_list)
            clauses.append(f"config_name NOT IN ({placeholders})")
            params.extend(dep_list)
        if run_tier:
            clauses.append("run_tier = ?")
            params.append(run_tier)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if experiment_group_id:
            clauses.append("experiment_group_id = ?")
            params.append(experiment_group_id)
        if start_date:
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(end_date)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM runs {where_sql} ORDER BY created_at DESC, schedule_index ASC"
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def list_experiment_groups(
        self,
        include_synthetic: bool = False,
        exclude_deprecated: bool = False,
    ) -> list[dict[str, Any]]:
        synth_clause = "" if include_synthetic else "WHERE is_synthetic = 0"
        sql_groups = f"""
        SELECT
            experiment_group_id,
            MIN(created_at) AS started_at,
            MAX(created_at) AS last_at,
            MAX(run_tier) AS run_tier,
            MAX(model_id) AS model_id,
            MAX(dataset_size) AS dataset_size,
            COUNT(*) AS total_runs
        FROM runs
        {synth_clause}
        GROUP BY experiment_group_id
        ORDER BY started_at DESC
        """
        sql_counts = f"""
        SELECT experiment_group_id, config_name, COUNT(*) AS cnt
        FROM runs
        {synth_clause + ' AND ' if synth_clause else 'WHERE '}status = 'COMPLETED'
        GROUP BY experiment_group_id, config_name
        """
        conn = get_connection(self.db_path)
        try:
            group_rows = conn.execute(sql_groups).fetchall()
            count_rows = conn.execute(sql_counts).fetchall()
        finally:
            conn.close()

        counts_by_group: dict[str, dict[str, int]] = {}
        for cr in count_rows:
            gid = cr["experiment_group_id"]
            if not gid:
                continue
            counts_by_group.setdefault(gid, {})[cr["config_name"]] = int(cr["cnt"])

        results: list[dict[str, Any]] = []
        for gr in group_rows:
            gid = gr["experiment_group_id"]
            if not gid:
                continue
            cfg_counts = counts_by_group.get(gid, {})
            active_configs = [c for c in cfg_counts.keys() if c not in config.DEPRECATED_CONFIGS]
            if exclude_deprecated and not active_configs:
                continue
            entry = dict(gr)
            entry["config_counts"] = cfg_counts
            entry["active_configs"] = active_configs
            entry["fp16_runs"] = cfg_counts.get("fp16", 0)
            entry["nf4_runs"] = cfg_counts.get("nf4", 0)
            results.append(entry)
        return results

    def get_run_inputs(self, run_id: str) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM run_inputs WHERE run_id = ? ORDER BY input_index ASC",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_power_samples(self, run_id: str, phase: str | None = None) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            if phase:
                rows = conn.execute(
                    "SELECT * FROM power_samples WHERE run_id = ? AND phase = ? ORDER BY rel_time_s ASC",
                    (run_id, phase),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM power_samples WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_warnings(self, run_id: str) -> list[dict[str, Any]]:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM warnings WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def export_table_csv(self, table_name: str, include_synthetic: bool = False) -> str:
        """Export any SQLite table to CSV string, isolating synthetic data unless requested."""
        if table_name not in VALID_EXPORT_TABLES:
            raise ValueError(f"Invalid table '{table_name}'. Must be one of {VALID_EXPORT_TABLES}.")

        conn = get_connection(self.db_path)
        try:
            if include_synthetic:
                sql = f"SELECT * FROM {table_name}"
            elif table_name == "runs":
                sql = "SELECT * FROM runs WHERE is_synthetic = 0"
            elif table_name in ("run_inputs", "power_samples", "warnings"):
                sql = (
                    f"SELECT t.* FROM {table_name} t "
                    "INNER JOIN runs r ON t.run_id = r.run_id "
                    "WHERE r.is_synthetic = 0"
                )
            else:
                sql = (
                    "SELECT DISTINCT e.* FROM environment e "
                    "INNER JOIN runs r ON e.env_id = r.env_id "
                    "WHERE r.is_synthetic = 0"
                )

            cur = conn.execute(sql)
            headers = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
        finally:
            conn.close()

        buf = io.StringIO()
        writer = csv.writer(buf)
        if headers:
            writer.writerow(headers)
            for row in rows:
                writer.writerow([row[h] for h in headers])
        return buf.getvalue()
