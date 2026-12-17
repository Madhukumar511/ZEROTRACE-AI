"""Benchmark protocol controller, repetition scheduler, and process lock."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import psutil

import config
from core.evaluation import compute_faithfulness_proxy, compute_rouge_single
from core.models import ModelOOMError, load_model_for_config, unload
from core.power import (
    NVMLPowerMonitor,
    compute_net_energy_j,
    write_power_samples_csv,
)
from core.summarizer import summarize_batch, summarize_one
from core.timing_memory import (
    cuda_sync,
    get_cuda_memory_stats,
    reset_cuda_peak_memory,
    summarize_latencies,
)
from data.prepare_dataset import load_benchmark_csv
from storage.repository import BenchmarkRepository


class BenchmarkLock:
    """File-based mutex preventing concurrent GPU benchmark processes."""

    def __init__(self, lock_path: Path = config.LOCK_PATH):
        self.lock_path = Path(lock_path)
        self._acquired = False

    def active_lock_info(self) -> dict[str, Any] | None:
        if not self.lock_path.exists():
            return None
        try:
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            pid = int(data.get("pid", -1))
            if pid > 0 and psutil.pid_exists(pid):
                return data
        except Exception:
            pass
        try:
            self.lock_path.unlink(missing_ok=True)
        except Exception:
            pass
        return None

    def acquire(self, command_label: str = "") -> None:
        existing = self.active_lock_info()
        if existing and int(existing.get("pid", -1)) != os.getpid():
            raise RuntimeError(
                f"Another benchmark is already running (PID {existing.get('pid')}, "
                f"started {existing.get('started_at_utc')})."
            )
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "command": command_label,
        }
        self.lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._acquired = True

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            if self.lock_path.exists():
                data = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if int(data.get("pid", -1)) == os.getpid():
                    self.lock_path.unlink(missing_ok=True)
        except Exception:
            try:
                self.lock_path.unlink(missing_ok=True)
            except Exception:
                pass
        self._acquired = False


def build_repetition_schedule(
    configs: Sequence[str],
    reps: int,
    seed: int = config.DATASET_SEED,
) -> list[tuple[str, int]]:
    """Build counterbalanced/shuffled repetition schedule to cancel thermal drift.

    Returns list of `(config_name, rep_index)` pairs (1-indexed per config).
    """
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    cfgs = list(configs)
    if not cfgs:
        raise ValueError("configs must be non-empty")

    if len(cfgs) == 1:
        return [(cfgs[0], r) for r in range(1, reps + 1)]

    rng = random.Random(seed)
    schedule: list[tuple[str, int]] = []
    if len(cfgs) == 2:
        c0, c1 = cfgs[0], cfgs[1]
        base_pair = [c0, c1] if rng.random() < 0.5 else [c1, c0]
        for rep in range(1, reps + 1):
            block = base_pair if (rep % 2 == 1) else [base_pair[1], base_pair[0]]
            for cfg in block:
                schedule.append((cfg, rep))
        return schedule

    for rep in range(1, reps + 1):
        block = list(cfgs)
        rng.shuffle(block)
        for cfg in block:
            schedule.append((cfg, rep))
    return schedule


def determine_run_tier(n: int, reps: int) -> str:
    if n <= 5:
        return "dev"
    if n <= 30 or reps < config.FINAL_MIN_REPS:
        return "pilot"
    if n >= 100 and reps >= config.FINAL_MIN_REPS:
        return "final"
    return "custom"


def _write_status(payload: dict[str, Any]) -> None:
    config.STATUS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.STATUS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_single_config_in_process(
    *,
    config_name: str,
    n: int,
    rep_index: int,
    schedule_index: int,
    experiment_group_id: str,
    model_key: str | None = None,
    seed: int = config.DATASET_SEED,
    dataset_path: Path = config.BENCHMARK_CSV,
    db_path: Path = config.DB_PATH,
    max_input_tokens: int = config.MAX_INPUT_TOKENS,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    warmup_iters: int = config.WARMUP_MIN_ITERS,
    warmup_seconds: float = config.WARMUP_MIN_SECONDS,
    idle_seconds: float = config.IDLE_BASELINE_SECONDS,
    cooldown_temp_c: float = config.COOLDOWN_TARGET_C,
    cooldown_wait_s: float = config.COOLDOWN_MAX_WAIT_S,
    run_tier: str | None = None,
    prompt_text: str = config.PROMPT_TEXT,
    prompt_version: str = config.PROMPT_VERSION,
) -> dict[str, Any]:
    """Execute one isolated benchmark run (load -> warmup -> cooldown -> idle -> benchmark)."""
    if config_name not in config.CONFIG_REGISTRY:
        raise ValueError(
            f"Unknown config_name '{config_name}'. Available: {list(config.CONFIG_REGISTRY.keys())}"
        )

    cfg = dict(config.CONFIG_REGISTRY[config_name])
    backend = str(cfg["backend"])
    model_id = str(cfg["model_id"])
    model_revision = str(cfg.get("revision") or "main")
    batch_size = int(cfg.get("batch_size", 1))
    use_sentence_stop = bool(cfg.get("use_sentence_stop", False))
    tier = run_tier or determine_run_tier(n=n, reps=rep_index)

    rows, dataset_sha256 = load_benchmark_csv(dataset_path, n=n)
    repo = BenchmarkRepository(db_path)
    mon = NVMLPowerMonitor()

    from core.power import collect_environment_snapshot

    env_snap = collect_environment_snapshot(mon)
    env_id = repo.save_environment(env_snap)

    run_id = str(uuid.uuid4())
    notes_list = [str(cfg.get("strategy_label", config_name))]
    if tier == "pilot":
        notes_list.append("PILOT RUN (not final)")
    elif tier == "dev":
        notes_list.append("SMOKE / DEV RUN")

    repo.create_run(
        {
            "run_id": run_id,
            "experiment_group_id": experiment_group_id,
            "status": "RUNNING",
            "run_tier": tier,
            "is_synthetic": 0,
            "config_name": config_name,
            "model_id": model_id,
            "model_revision": model_revision,
            "quant_config_json": json.dumps(cfg),
            "dataset_source": config.DATASET_SOURCE,
            "dataset_sha256": dataset_sha256,
            "dataset_size": len(rows),
            "prompt_version": prompt_version,
            "prompt_text": prompt_text,
            "seed": seed,
            "rep_index": rep_index,
            "schedule_index": schedule_index,
            "env_id": env_id,
            "notes": "; ".join(notes_list),
        }
    )

    warnings: list[dict[str, str]] = []
    if "balanced" in str(env_snap.get("power_mode", "")).lower():
        warnings.append(
            {
                "code": "POWER_MODE_BALANCED",
                "severity": "WARN",
                "message": "Windows power scheme is Balanced; switch to Best Performance for final runs.",
            }
        )
    if not str(env_snap.get("charger_state", "")).startswith("AC_Connected"):
        warnings.append(
            {
                "code": "CHARGER_NOT_CONFIRMED_AC",
                "severity": "WARN",
                "message": f"Charger state was '{env_snap.get('charger_state')}'; ensure AC power is connected.",
            }
        )
    if tier == "pilot":
        warnings.append(
            {
                "code": "PILOT_RUN",
                "severity": "INFO",
                "message": "Pilot run (n <= 30 or reps < 5): labelled pilot, not final.",
            }
        )

    model = None
    tokenizer = None
    try:
        print(
            f"[{run_id[:8]}] Loading {model_id}@{model_revision[:8]} "
            f"({config_name}, backend={backend}, bs={batch_size}) ...",
            flush=True,
        )
        try:
            model, tokenizer = load_model_for_config(config_name=config_name)
        except ModelOOMError as oom_exc:
            warnings.append({"code": "MODEL_OOM", "severity": "ERROR", "message": str(oom_exc)})
            repo.insert_warnings(run_id, warnings)
            repo.update_run(run_id, {"status": "OOM", "error_message": str(oom_exc)})
            print(f"[{run_id[:8]}] OOM recorded cleanly: {oom_exc}", flush=True)
            return {"run_id": run_id, "status": "OOM", "config_name": config_name}

        # 1. Warmup (>= warmup_iters items AND >= warmup_seconds)
        print(
            f"[{run_id[:8]}] Warming up (>={warmup_iters} items & >={warmup_seconds:.0f}s) ...",
            flush=True,
        )
        t_warm_start = time.perf_counter()
        warm_done = 0
        while warm_done < warmup_iters or (time.perf_counter() - t_warm_start) < warmup_seconds:
            if batch_size > 1 and backend == "transformers_causal":
                warm_chunk = [
                    (k, rows[(warm_done + k) % len(rows)])
                    for k in range(min(batch_size, max(1, warmup_iters - warm_done) if warm_done < warmup_iters else batch_size))
                ]
                _ = summarize_batch(
                    model=model,
                    tokenizer=tokenizer,
                    indexed_rows=warm_chunk,
                    batch_size=batch_size,
                    max_input_tokens=max_input_tokens,
                    max_new_tokens=max_new_tokens,
                    prompt_text=prompt_text,
                    use_sentence_stop=use_sentence_stop,
                )
                warm_done += len(warm_chunk)
            else:
                w_row = rows[warm_done % len(rows)]
                _ = summarize_one(
                    model=model,
                    tokenizer=tokenizer,
                    input_id=f"warmup-{warm_done}",
                    text=w_row["text"],
                    max_input_tokens=max_input_tokens,
                    max_new_tokens=max_new_tokens,
                    prompt_text=prompt_text,
                    backend=backend,
                    use_sentence_stop=use_sentence_stop,
                )
                warm_done += 1
        warmup_duration_s = time.perf_counter() - t_warm_start

        # 2. Cooldown check
        print(
            f"[{run_id[:8]}] Cooldown check (target <= {cooldown_temp_c:.0f}C, max wait {cooldown_wait_s:.0f}s) ...",
            flush=True,
        )
        cool = mon.wait_for_cooldown(target_c=cooldown_temp_c, max_wait_s=cooldown_wait_s)
        if cool["timed_out"]:
            warnings.append(
                {
                    "code": "COOLDOWN_TIMEOUT",
                    "severity": "WARN",
                    "message": (
                        f"GPU remained at {cool['end_temp_c']}C (> {cooldown_temp_c:.0f}C) "
                        f"after waiting {cool['waited_s']:.1f}s."
                    ),
                }
            )

        # 3. Idle baseline (model / llama-server already loaded in VRAM)
        print(f"[{run_id[:8]}] Measuring idle GPU baseline ({idle_seconds:.0f}s) ...", flush=True)
        idle_res = mon.measure_idle_baseline(duration_s=idle_seconds)

        # 4. Timed GPU benchmark window (inference only; ROUGE computed afterward)
        print(
            f"[{run_id[:8]}] Running timed benchmark on {len(rows)} inputs (batch_size={batch_size}) ...",
            flush=True,
        )
        if backend != "llama_cpp_server":
            reset_cuda_peak_memory()
        cuda_sync()
        mon.start(phase="benchmark")
        t_win_start = time.perf_counter()

        summaries: list[tuple[int, dict[str, str], Any]] = []
        if batch_size > 1 and backend == "transformers_causal":
            indexed = list(enumerate(rows))
            summaries = summarize_batch(
                model=model,
                tokenizer=tokenizer,
                indexed_rows=indexed,
                batch_size=batch_size,
                max_input_tokens=max_input_tokens,
                max_new_tokens=max_new_tokens,
                prompt_text=prompt_text,
                use_sentence_stop=use_sentence_stop,
            )
            print(
                f"[{run_id[:8]}]   {config_name} rep={rep_index}: batched {len(summaries)}/{len(rows)} completed.",
                flush=True,
            )
        else:
            for idx, row in enumerate(rows):
                res = summarize_one(
                    model=model,
                    tokenizer=tokenizer,
                    input_id=row["input_id"],
                    text=row["text"],
                    max_input_tokens=max_input_tokens,
                    max_new_tokens=max_new_tokens,
                    prompt_text=prompt_text,
                    backend=backend,
                    use_sentence_stop=use_sentence_stop,
                )
                summaries.append((idx, row, res))
                if (idx + 1) % 10 == 0 or (idx + 1) == len(rows):
                    print(
                        f"[{run_id[:8]}]   {config_name} rep={rep_index}: {idx + 1}/{len(rows)} "
                        f"(last {res.latency_s:.2f}s, {res.output_tokens} tok)",
                        flush=True,
                    )

        cuda_sync()
        window_duration_s = time.perf_counter() - t_win_start
        power_summary = mon.stop()
        if backend == "llama_cpp_server":
            cuda_mem = {"max_allocated_mb": None, "max_reserved_mb": None}
        else:
            cuda_mem = get_cuda_memory_stats()

        # 5. Post-process ROUGE & faithfulness outside the timed GPU window
        input_rows_db: list[dict[str, Any]] = []
        ok_latencies: list[float] = []
        ok_out_tokens: list[int] = []
        ok_gen_times: list[float] = []
        r1_list: list[float] = []
        r2_list: list[float] = []
        rl_list: list[float] = []
        faith_list: list[float] = []
        total_in_toks = 0
        total_out_toks = 0
        failed_count = 0

        for idx, src_row, res in summaries:
            if res.status == "COMPLETED":
                rouge = compute_rouge_single(res.generated_summary, src_row["reference_summary"])
                faith, unsupported = compute_faithfulness_proxy(res.generated_summary, src_row["text"])
                ok_latencies.append(res.latency_s)
                ok_out_tokens.append(res.output_tokens)
                ok_gen_times.append(res.generate_time_s)
                r1_list.append(rouge["rouge1"])
                r2_list.append(rouge["rouge2"])
                rl_list.append(rouge["rougeL"])
                if faith is not None:
                    faith_list.append(faith)
                total_in_toks += res.input_tokens
                total_out_toks += res.output_tokens
            else:
                rouge = {"rouge1": None, "rouge2": None, "rougeL": None}
                faith, unsupported = None, []
                failed_count += 1

            input_rows_db.append(
                {
                    "input_index": idx,
                    "input_id": res.input_id,
                    "reference_summary": src_row["reference_summary"],
                    "generated_summary": res.generated_summary,
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                    "input_truncated": int(res.input_truncated),
                    "output_truncated": int(res.output_truncated),
                    "is_empty": int(res.is_empty),
                    "has_repetition": int(res.has_repetition),
                    "latency_s": res.latency_s if res.status == "COMPLETED" else None,
                    "generate_time_s": res.generate_time_s if res.status == "COMPLETED" else None,
                    "decode_tokens_per_s": res.decode_tokens_per_s if res.status == "COMPLETED" else None,
                    "rouge1": rouge["rouge1"],
                    "rouge2": rouge["rouge2"],
                    "rougeL": rouge["rougeL"],
                    "faithfulness_proxy": faith,
                    "unsupported_entities_json": json.dumps(unsupported),
                    "status": res.status,
                    "error_message": res.error_message,
                }
            )

        completed_count = len(ok_latencies)
        if failed_count > 0:
            warnings.append(
                {
                    "code": "FAILED_INPUTS",
                    "severity": "WARN",
                    "message": f"{failed_count} input(s) failed/OOM and were excluded from per-input averages.",
                }
            )

        lat_stats = summarize_latencies(
            ok_latencies, ok_out_tokens, ok_gen_times, total_window_s=window_duration_s
        )
        gross_primary_j = power_summary.gross_energy_primary_j
        net_primary_j = compute_net_energy_j(
            gross_primary_j, idle_res["idle_power_w"], power_summary.duration_s
        )
        e_per_sum_gross = (
            (gross_primary_j / completed_count)
            if (gross_primary_j is not None and completed_count > 0)
            else None
        )
        e_per_sum_net = (
            (net_primary_j / completed_count)
            if (net_primary_j is not None and completed_count > 0)
            else None
        )
        e_per_tok_gross = (
            (gross_primary_j / total_out_toks)
            if (gross_primary_j is not None and total_out_toks > 0)
            else None
        )
        e_per_tok_net = (
            (net_primary_j / total_out_toks)
            if (net_primary_j is not None and total_out_toks > 0)
            else None
        )

        all_samples = [*idle_res["samples"], *power_summary.samples]
        raw_csv_path = config.RAW_POWER_DIR / f"{run_id}.csv"
        write_power_samples_csv(all_samples, raw_csv_path)

        warnings.extend(power_summary.warnings)
        run_status = "COMPLETED" if completed_count > 0 else "FAILED"

        repo.insert_run_inputs(run_id, input_rows_db)
        repo.insert_power_samples(run_id, all_samples)
        repo.insert_warnings(run_id, warnings)
        repo.update_run(
            run_id,
            {
                "status": run_status,
                "warmup_iters": warm_done,
                "warmup_duration_s": warmup_duration_s,
                "cooldown_start_temp_c": cool["start_temp_c"],
                "cooldown_end_temp_c": cool["end_temp_c"],
                "cooldown_wait_s": cool["waited_s"],
                "cooldown_timed_out": int(cool["timed_out"]),
                "idle_duration_s": idle_res["duration_s"],
                "idle_power_w": idle_res["idle_power_w"],
                "duration_s": power_summary.duration_s,
                "completed_inputs": completed_count,
                "failed_inputs": failed_count,
                "total_input_tokens": total_in_toks,
                "total_output_tokens": total_out_toks,
                "primary_energy_method": power_summary.primary_energy_method,
                "gross_energy_counter_j": power_summary.gross_energy_counter_j,
                "gross_energy_integrated_j": power_summary.gross_energy_integrated_j,
                "gross_energy_primary_j": gross_primary_j,
                "net_energy_primary_j": net_primary_j,
                "energy_discrepancy_pct": power_summary.energy_discrepancy_pct,
                "energy_per_summary_gross_j": e_per_sum_gross,
                "energy_per_summary_net_j": e_per_sum_net,
                "energy_per_token_gross_j": e_per_tok_gross,
                "energy_per_token_net_j": e_per_tok_net,
                "mean_power_w": power_summary.mean_power_w,
                "power_sample_count": power_summary.sample_count,
                "spike_outlier_count": power_summary.spike_outlier_count,
                "mean_latency_s": lat_stats["mean_latency_s"],
                "median_latency_s": lat_stats["median_latency_s"],
                "p90_latency_s": lat_stats["p90_latency_s"],
                "p95_latency_s": lat_stats["p95_latency_s"],
                "throughput_summaries_per_s": lat_stats["throughput_summaries_per_s"],
                "decode_tokens_per_s": lat_stats["decode_tokens_per_s"],
                "peak_vram_allocated_mb": cuda_mem["max_allocated_mb"],
                "peak_vram_reserved_mb": cuda_mem["max_reserved_mb"],
                "nvml_vram_used_before_mb": power_summary.nvml_mem_used_before_mb,
                "nvml_vram_used_peak_mb": power_summary.nvml_mem_used_peak_mb,
                "nvml_vram_total_mb": power_summary.nvml_mem_total_mb,
                "mean_rouge1": (sum(r1_list) / len(r1_list)) if r1_list else None,
                "mean_rouge2": (sum(r2_list) / len(r2_list)) if r2_list else None,
                "mean_rougeL": (sum(rl_list) / len(rl_list)) if rl_list else None,
                "mean_faithfulness_proxy": (sum(faith_list) / len(faith_list)) if faith_list else None,
                "start_temp_c": power_summary.start_temp_c,
                "end_temp_c": power_summary.end_temp_c,
                "max_temp_c": power_summary.max_temp_c,
                "throttle_events_count": power_summary.throttle_events_count,
                "raw_power_csv_path": str(raw_csv_path),
            },
        )
        nvml_pk_s = (
            f"{power_summary.nvml_mem_used_peak_mb:.0f} MiB"
            if power_summary.nvml_mem_used_peak_mb is not None
            else "N/A"
        )
        rl_s = f"{(sum(rl_list) / len(rl_list)):.4f}" if rl_list else "N/A"
        ge_s = f"{gross_primary_j:.2f}" if gross_primary_j is not None else "UNAVAILABLE"
        print(
            f"[{run_id[:8]}] DONE ({config_name} rep={rep_index}): "
            f"duration={power_summary.duration_s:.1f}s, "
            f"gross_E={ge_s} J ({power_summary.primary_energy_method}), "
            f"nvml_peak={nvml_pk_s}, ROUGE-L={rl_s}",
            flush=True,
        )
        return {"run_id": run_id, "status": run_status, "config_name": config_name}
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        warnings.append({"code": "RUN_EXCEPTION", "severity": "ERROR", "message": err_msg})
        repo.insert_warnings(run_id, warnings)
        repo.update_run(run_id, {"status": "FAILED", "error_message": err_msg})
        raise
    finally:
        unload(model, tokenizer)
        mon.close()


def run_experiment_orchestrator(
    *,
    configs: Sequence[str],
    n: int = 30,
    reps: int = 3,
    seed: int = config.DATASET_SEED,
    dataset_path: Path = config.BENCHMARK_CSV,
    db_path: Path = config.DB_PATH,
    max_input_tokens: int = config.MAX_INPUT_TOKENS,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    warmup_iters: int = config.WARMUP_MIN_ITERS,
    warmup_seconds: float = config.WARMUP_MIN_SECONDS,
    idle_seconds: float = config.IDLE_BASELINE_SECONDS,
    cooldown_temp_c: float = config.COOLDOWN_TARGET_C,
    cooldown_wait_s: float = config.COOLDOWN_MAX_WAIT_S,
) -> dict[str, Any]:
    """Orchestrate multi-config experiment, spawning a fresh Python process per run."""
    schedule = build_repetition_schedule(configs, reps=reps, seed=seed)
    run_tier = determine_run_tier(n=n, reps=reps)
    experiment_group_id = f"exp-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

    lock = BenchmarkLock(config.LOCK_PATH)
    lock.acquire(command_label=f"configs={','.join(configs)} n={n} reps={reps}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.LIVE_LOG_PATH
    log_path.write_text("", encoding="utf-8")

    started_at = datetime.now(timezone.utc).isoformat()
    completed_runs: list[dict[str, Any]] = []

    def _log(msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    try:
        _log(
            f"Starting experiment {experiment_group_id} | tier={run_tier} | "
            f"configs={list(configs)} | n={n} | reps={reps} | schedule={schedule}"
        )
        for sched_idx, (cfg_name, rep_idx) in enumerate(schedule, start=1):
            _write_status(
                {
                    "state": "RUNNING",
                    "experiment_group_id": experiment_group_id,
                    "run_tier": run_tier,
                    "configs": list(configs),
                    "current_step": sched_idx,
                    "total_steps": len(schedule),
                    "current_config": cfg_name,
                    "current_rep": rep_idx,
                    "started_at_utc": started_at,
                    "completed_runs": completed_runs,
                }
            )
            _log(f"--- Step {sched_idx}/{len(schedule)}: config={cfg_name}, rep={rep_idx} ---")

            cmd = [
                sys.executable,
                str(config.ROOT_DIR / "run_benchmark.py"),
                "--_single-run",
                "--config",
                cfg_name,
                "--n",
                str(n),
                "--reps",
                str(rep_idx),
                "--schedule-index",
                str(sched_idx),
                "--group-id",
                experiment_group_id,
                "--run-tier",
                run_tier,
                "--seed",
                str(seed),
                "--dataset",
                str(dataset_path),
                "--db",
                str(db_path),
                "--max-input-tokens",
                str(max_input_tokens),
                "--max-new-tokens",
                str(max_new_tokens),
                "--warmup-iters",
                str(warmup_iters),
                "--warmup-seconds",
                str(warmup_seconds),
                "--idle-seconds",
                str(idle_seconds),
                "--cooldown-temp",
                str(cooldown_temp_c),
                "--cooldown-wait",
                str(cooldown_wait_s),
            ]
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                clean_line = line.rstrip("\r\n")
                print(clean_line, flush=True)
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(clean_line + "\n")
            rc = proc.wait()
            completed_runs.append(
                {
                    "schedule_index": sched_idx,
                    "config_name": cfg_name,
                    "rep_index": rep_idx,
                    "exit_code": rc,
                }
            )
            if rc != 0:
                raise RuntimeError(f"Subprocess failed for {cfg_name} rep={rep_idx} with exit code {rc}")

        _write_status(
            {
                "state": "COMPLETED",
                "experiment_group_id": experiment_group_id,
                "run_tier": run_tier,
                "configs": list(configs),
                "current_step": len(schedule),
                "total_steps": len(schedule),
                "started_at_utc": started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "completed_runs": completed_runs,
            }
        )
        _log(f"Experiment {experiment_group_id} COMPLETED ({len(schedule)} runs).")
        return {
            "experiment_group_id": experiment_group_id,
            "run_tier": run_tier,
            "schedule": schedule,
            "completed_runs": completed_runs,
        }
    except Exception as exc:
        _write_status(
            {
                "state": "FAILED",
                "experiment_group_id": experiment_group_id,
                "error": str(exc),
                "started_at_utc": started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "completed_runs": completed_runs,
            }
        )
        _log(f"Experiment FAILED: {exc}")
        raise
    finally:
        lock.release()
