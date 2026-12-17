"""Unit tests for SQLite repository round-trip, synthetic isolation, and scheduler."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.benchmark import build_repetition_schedule
from run_benchmark import parse_config_arg
from storage.repository import BenchmarkRepository


def test_db_roundtrip_append_only_and_synthetic_isolation(tmp_path: Path):
    db_file = tmp_path / "test_zerotrace.db"
    repo = BenchmarkRepository(db_file)

    env_id = repo.save_environment({"gpu_name": "RTX 4050 Laptop GPU", "driver_version": "596.49"})

    run1 = repo.create_run(
        {
            "experiment_group_id": "exp-1",
            "status": "COMPLETED",
            "run_tier": "pilot",
            "is_synthetic": 0,
            "config_name": "fp16",
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "model_revision": "989aa798",
            "env_id": env_id,
            "gross_energy_primary_j": 120.5,
        }
    )
    run2 = repo.create_run(
        {
            "experiment_group_id": "exp-1",
            "status": "COMPLETED",
            "run_tier": "pilot",
            "is_synthetic": 0,
            "config_name": "nf4",
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "model_revision": "989aa798",
            "env_id": env_id,
            "gross_energy_primary_j": 135.0,
        }
    )
    synth_run = repo.create_run(
        {
            "experiment_group_id": "exp-synth",
            "status": "COMPLETED",
            "run_tier": "SYNTHETIC",
            "is_synthetic": 1,
            "config_name": "fp16",
            "model_id": "SYNTHETIC",
            "model_revision": "SYNTHETIC",
            "env_id": env_id,
        }
    )

    assert run1 != run2
    repo.insert_run_inputs(
        run1,
        [{"input_index": 0, "input_id": "doc-1", "generated_summary": "Summary 1.", "status": "COMPLETED"}],
    )
    repo.insert_power_samples(
        run1,
        [{"timestamp_utc": "2026-11-20T00:00:00Z", "rel_time_s": 0.1, "phase": "benchmark", "power_w": 42.0}],
    )
    repo.insert_warnings(run1, [{"code": "PILOT_RUN", "severity": "INFO", "message": "Pilot"}])

    real_runs = repo.list_runs(include_synthetic=False)
    assert {r["run_id"] for r in real_runs} == {run1, run2}
    all_runs = repo.list_runs(include_synthetic=True)
    assert {r["run_id"] for r in all_runs} == {run1, run2, synth_run}

    assert len(repo.get_run_inputs(run1)) == 1
    assert len(repo.get_power_samples(run1)) == 1
    assert len(repo.get_warnings(run1)) == 1

    csv_runs = repo.export_table_csv("runs", include_synthetic=False)
    assert run1 in csv_runs and run2 in csv_runs and synth_run not in csv_runs


def test_counterbalanced_schedule_balance():
    sched = build_repetition_schedule(["fp16", "nf4"], reps=3, seed=42)
    assert len(sched) == 6
    fp16_reps = [r for cfg, r in sched if cfg == "fp16"]
    nf4_reps = [r for cfg, r in sched if cfg == "nf4"]
    assert fp16_reps == [1, 2, 3]
    assert nf4_reps == [1, 2, 3]
    # Adjacent rep blocks must mirror each other (ABBAAB)
    assert sched[0][0] != sched[1][0]
    assert sched[1][0] == sched[2][0]


def test_multi_config_groups_exclude_deprecated_and_cli_parser(tmp_path: Path):
    db_file = tmp_path / "multi_cfg.db"
    repo = BenchmarkRepository(db_file)
    env_id = repo.save_environment({"gpu_name": "RTX 4050"})

    # Legacy deprecated group
    for cfg in ("fp16", "nf4"):
        repo.create_run(
            {
                "experiment_group_id": "exp-legacy",
                "status": "COMPLETED",
                "run_tier": "pilot",
                "is_synthetic": 0,
                "config_name": cfg,
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "model_revision": "rev",
                "env_id": env_id,
            }
        )

    # New 5-config group
    for cfg in ("fp16_baseline", "fp16_batched", "gguf_q4km"):
        repo.create_run(
            {
                "experiment_group_id": "exp-new",
                "status": "COMPLETED",
                "run_tier": "pilot",
                "is_synthetic": 0,
                "config_name": cfg,
                "model_id": "multi",
                "model_revision": "rev",
                "env_id": env_id,
            }
        )

    active_groups = repo.list_experiment_groups(include_synthetic=False, exclude_deprecated=True)
    assert [g["experiment_group_id"] for g in active_groups] == ["exp-new"]
    assert active_groups[0]["config_counts"] == {"fp16_baseline": 1, "fp16_batched": 1, "gguf_q4km": 1}

    active_runs = repo.list_runs(include_synthetic=False, exclude_deprecated=True)
    assert all(r["config_name"] not in ("nf4", "fp16") for r in active_runs)

    assert len(parse_config_arg("all")) == 5
    assert parse_config_arg("fp16_baseline,gguf_q4km") == ["fp16_baseline", "gguf_q4km"]
