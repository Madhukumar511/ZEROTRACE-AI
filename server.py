"""ZEROTRACE FastAPI Backend — Real-Time Web Dashboard Server.

Important: Never import `torch` or `transformers` here. Benchmarks are launched
strictly via isolated subprocesses (`run_benchmark.py`) and read from SQLite.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from core.evaluation import compare_multi_config  # noqa: E402
from data.prepare_dataset import load_benchmark_csv  # noqa: E402
from storage.repository import BenchmarkRepository, VALID_EXPORT_TABLES  # noqa: E402

WEB_DIR = ROOT_DIR / "web"

app = FastAPI(
    title="ZEROTRACE — LLM Energy Optimisation Lab",
    version="3.0.0",
    description="Real-time GPU energy, latency, VRAM, and quality benchmarking dashboard.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict JSON compliance."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _resolve_repo(source: str = "real") -> tuple[BenchmarkRepository, bool]:
    custom_db = os.environ.get("ZEROTRACE_DB_PATH")
    if custom_db:
        db_path = Path(custom_db)
        is_synth = source.lower() == "synthetic" or "SYNTHETIC" in db_path.name.upper()
    elif source.lower() == "synthetic":
        db_path = config.SYNTHETIC_DB_PATH
        is_synth = True
    else:
        db_path = config.DB_PATH
        is_synth = False
    return BenchmarkRepository(db_path), is_synth


def _load_env_fallback() -> dict[str, Any]:
    if config.ENV_REPORT_JSON.exists():
        try:
            return json.loads(config.ENV_REPORT_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _load_source_texts() -> dict[str, str]:
    if not config.BENCHMARK_CSV.exists():
        return {}
    try:
        rows, _ = load_benchmark_csv(config.BENCHMARK_CSV)
        return {r["input_id"]: r["text"] for r in rows}
    except Exception:
        return {}


def _build_group_analysis(
    repo: BenchmarkRepository,
    group_id: str,
    is_synthetic: bool,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, dict[str, list[dict[str, Any]]]], str, dict[str, Any]]:
    grp_runs = repo.list_runs(experiment_group_id=group_id, include_synthetic=is_synthetic)
    runs_by_config: dict[str, list[dict[str, Any]]] = {}
    inputs_by_config: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in grp_runs:
        cfg_n = r["config_name"]
        runs_by_config.setdefault(cfg_n, []).append(r)
        inputs_by_config.setdefault(cfg_n, {})[r["run_id"]] = repo.get_run_inputs(r["run_id"])

    baseline_cfg = (
        config.BASELINE_CONFIG_NAME
        if config.BASELINE_CONFIG_NAME in runs_by_config
        else ("fp16" if "fp16" in runs_by_config else (next(iter(runs_by_config.keys())) if runs_by_config else config.BASELINE_CONFIG_NAME))
    )
    multi = (
        compare_multi_config(runs_by_config, inputs_by_config, baseline_config=baseline_cfg)
        if runs_by_config
        else {}
    )
    return grp_runs, runs_by_config, inputs_by_config, baseline_cfg, multi


class StartExperimentRequest(BaseModel):
    configs: list[str] = Field(default_factory=lambda: list(config.DEFAULT_ACTIVE_CONFIGS))
    n: int = Field(default=30, ge=1, le=500)
    reps: int = Field(default=2, ge=1, le=20)
    seed: int = Field(default=config.DATASET_SEED, ge=0, le=999999)
    max_input_tokens: int = Field(default=config.MAX_INPUT_TOKENS, ge=64, le=4096)
    max_new_tokens: int = Field(default=config.MAX_NEW_TOKENS, ge=16, le=1024)
    warmup_iters: int = Field(default=config.WARMUP_MIN_ITERS, ge=0, le=50)
    warmup_seconds: float = Field(default=config.WARMUP_MIN_SECONDS, ge=0.0, le=120.0)
    idle_seconds: float = Field(default=config.IDLE_BASELINE_SECONDS, ge=0.0, le=120.0)
    cooldown_temp: float = Field(default=config.COOLDOWN_TARGET_C, ge=35.0, le=85.0)
    source: str = Field(default="real")


def _get_active_lock_info(lock_path: Path = config.LOCK_PATH) -> dict[str, Any] | None:
    if not lock_path.exists():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        pid = int(data.get("pid", -1))
        if pid > 0 and psutil.pid_exists(pid):
            return data
    except Exception:
        pass
    try:
        lock_path.unlink(missing_ok=True)
    except Exception:
        pass
    return None


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard frontend (web/index.html) not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def api_health(source: str = Query("real")) -> JSONResponse:
    repo, is_synth = _resolve_repo(source)
    return JSONResponse(
        _sanitize_json(
            {
                "status": "ok",
                "db_name": repo.db_path.name,
                "db_exists": repo.db_path.exists(),
                "is_synthetic": is_synth,
                "active_lock": _get_active_lock_info(),
            }
        )
    )


@app.get("/api/overview")
def api_overview(
    source: str = Query("real"),
    group_id: str | None = Query(None),
) -> JSONResponse:
    repo, is_synth = _resolve_repo(source)
    runs = repo.list_runs(include_synthetic=is_synth, exclude_deprecated=not is_synth)
    all_runs = repo.list_runs(include_synthetic=is_synth, exclude_deprecated=False)

    groups = repo.list_experiment_groups(include_synthetic=is_synth, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=is_synth, exclude_deprecated=False)

    latest = runs[0] if runs else (all_runs[0] if all_runs else None)
    env = repo.get_environment(latest["env_id"]) if (latest and latest.get("env_id")) else {}

    selected_gid = group_id
    if groups and (not selected_gid or all(g["experiment_group_id"] != selected_gid for g in groups)):
        selected_gid = groups[0]["experiment_group_id"]

    multi: dict[str, Any] = {}
    grp_tier = None
    if selected_gid:
        grp_runs, _, _, _, multi = _build_group_analysis(repo, selected_gid, is_synth)
        if grp_runs:
            grp_tier = grp_runs[0].get("run_tier")

    payload = {
        "is_synthetic": is_synth,
        "db_name": repo.db_path.name,
        "active_runs_count": len(runs),
        "total_runs_count": len(all_runs),
        "active_groups_count": len(groups),
        "latest_run": latest,
        "environment": env or {},
        "env_fallback": _load_env_fallback(),
        "groups": groups,
        "selected_group_id": selected_gid,
        "selected_group_tier": grp_tier,
        "multi": multi,
        "quality_floor_config": {
            "rougeL_retention": config.QUALITY_FLOOR_ROUGEL_RETENTION,
            "min_rougeL": config.QUALITY_FLOOR_MIN_ROUGEL,
            "min_faithfulness": config.QUALITY_FLOOR_MIN_FAITHFULNESS,
            "max_repetition_rate": config.QUALITY_FLOOR_MAX_REPETITION_RATE,
            "max_empty_rate": config.QUALITY_FLOOR_MAX_EMPTY_RATE,
        },
        "model_registry": config.MODEL_REGISTRY,
        "default_active_configs": config.DEFAULT_ACTIVE_CONFIGS,
        "baseline_config": config.BASELINE_CONFIG_NAME,
    }
    return JSONResponse(_sanitize_json(payload))


@app.get("/api/comparison")
def api_comparison(
    source: str = Query("real"),
    group_id: str | None = Query(None),
    candidate: str | None = Query(None),
) -> JSONResponse:
    repo, is_synth = _resolve_repo(source)
    groups = repo.list_experiment_groups(include_synthetic=is_synth, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=is_synth, exclude_deprecated=False)

    if not groups:
        return JSONResponse(_sanitize_json({"is_synthetic": is_synth, "db_name": repo.db_path.name, "groups": []}))

    selected_gid = group_id
    if not selected_gid or all(g["experiment_group_id"] != selected_gid for g in groups):
        selected_gid = groups[0]["experiment_group_id"]

    grp_runs, runs_by_config, inputs_by_config, baseline_cfg, multi = _build_group_analysis(
        repo, selected_gid, is_synth
    )
    candidates = [c for c in runs_by_config.keys() if c != baseline_cfg]
    selected_cand = candidate if candidate in candidates else (candidates[0] if candidates else None)

    if not selected_cand:
        return JSONResponse(
            _sanitize_json(
                {
                    "is_synthetic": is_synth,
                    "db_name": repo.db_path.name,
                    "groups": groups,
                    "selected_group_id": selected_gid,
                    "baseline_config": baseline_cfg,
                    "candidates": [],
                    "selected_candidate": None,
                }
            )
        )

    comp = multi["pairwise_vs_baseline"][selected_cand]
    cand_summary = multi["config_summaries"][selected_cand]
    base_runs = runs_by_config[baseline_cfg]
    cand_runs = runs_by_config[selected_cand]

    warnings: list[dict[str, Any]] = []
    for r in [*base_runs, *cand_runs]:
        for w in repo.get_warnings(r["run_id"]):
            warnings.append(
                {
                    "config_name": r["config_name"],
                    "rep_index": r["rep_index"],
                    "severity": w["severity"],
                    "code": w["code"],
                    "message": w["message"],
                }
            )

    latency_distributions: dict[str, list[float]] = {baseline_cfg: [], selected_cand: []}
    for cfg_label, inp_map in [(baseline_cfg, inputs_by_config[baseline_cfg]), (selected_cand, inputs_by_config[selected_cand])]:
        for irows in inp_map.values():
            for row in irows:
                if row.get("status") == "COMPLETED" and row.get("latency_s") is not None:
                    latency_distributions[cfg_label].append(float(row["latency_s"]))

    power_traces: list[dict[str, Any]] = []
    for r in [*base_runs, *cand_runs]:
        if r.get("status") != "COMPLETED":
            continue
        samples = repo.get_power_samples(r["run_id"], phase="benchmark")
        clean = [s for s in samples if not s.get("is_spike_outlier") and s.get("power_w") is not None]
        if clean:
            power_traces.append(
                {
                    "run_id": r["run_id"],
                    "config_name": r["config_name"],
                    "rep_index": r.get("rep_index"),
                    "is_candidate": r["config_name"] == selected_cand,
                    "t": [round(float(s["rel_time_s"]), 3) for s in clean],
                    "w": [round(float(s["power_w"]), 3) for s in clean],
                }
            )

    payload = {
        "is_synthetic": is_synth,
        "db_name": repo.db_path.name,
        "groups": groups,
        "selected_group_id": selected_gid,
        "run_tier": grp_runs[0].get("run_tier") if grp_runs else None,
        "baseline_config": baseline_cfg,
        "candidates": [
            {"config_name": c, "strategy_label": multi["config_summaries"][c]["strategy_label"]}
            for c in candidates
        ],
        "selected_candidate": selected_cand,
        "cand_summary": cand_summary,
        "comparison": comp,
        "warnings": warnings,
        "latency_distributions": latency_distributions,
        "power_traces": power_traces,
    }
    return JSONResponse(_sanitize_json(payload))


@app.get("/api/inspector")
def api_inspector(
    source: str = Query("real"),
    group_id: str | None = Query(None),
    candidate: str | None = Query(None),
) -> JSONResponse:
    repo, is_synth = _resolve_repo(source)
    groups = repo.list_experiment_groups(include_synthetic=is_synth, exclude_deprecated=True)
    if not groups:
        groups = repo.list_experiment_groups(include_synthetic=is_synth, exclude_deprecated=False)

    if not groups:
        return JSONResponse(_sanitize_json({"is_synthetic": is_synth, "db_name": repo.db_path.name, "groups": []}))

    selected_gid = group_id
    if not selected_gid or all(g["experiment_group_id"] != selected_gid for g in groups):
        selected_gid = groups[0]["experiment_group_id"]

    grp_runs = repo.list_runs(experiment_group_id=selected_gid, include_synthetic=is_synth)
    completed_by_cfg: dict[str, dict[str, Any]] = {}
    for r in grp_runs:
        if r.get("status") == "COMPLETED" and r["config_name"] not in completed_by_cfg:
            completed_by_cfg[r["config_name"]] = r

    if len(completed_by_cfg) < 2:
        return JSONResponse(
            _sanitize_json(
                {
                    "is_synthetic": is_synth,
                    "db_name": repo.db_path.name,
                    "groups": groups,
                    "selected_group_id": selected_gid,
                    "insufficient_configs": True,
                    "records": [],
                }
            )
        )

    baseline_cfg = (
        config.BASELINE_CONFIG_NAME
        if config.BASELINE_CONFIG_NAME in completed_by_cfg
        else ("fp16" if "fp16" in completed_by_cfg else next(iter(completed_by_cfg.keys())))
    )
    candidates = [c for c in completed_by_cfg.keys() if c != baseline_cfg]
    selected_cand = candidate if candidate in candidates else candidates[0]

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
        rl_b = float(b.get("rougeL") or 0.0)
        rl_o = float(o.get("rougeL") or 0.0)
        tok_b = int(b.get("output_tokens") or 0)
        tok_o = int(o.get("output_tokens") or 0)
        try:
            unsup_o = json.loads(o.get("unsupported_entities_json") or "[]")
        except Exception:
            unsup_o = []

        records.append(
            {
                "input_id": iid,
                "source_text": source_map.get(
                    iid, "(Source text not present in local data/benchmark.csv — e.g. SYNTHETIC fixture)"
                ),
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
                    b.get("has_repetition")
                    or o.get("has_repetition")
                    or b.get("output_truncated")
                    or o.get("output_truncated")
                ),
            }
        )

    payload = {
        "is_synthetic": is_synth,
        "db_name": repo.db_path.name,
        "groups": groups,
        "selected_group_id": selected_gid,
        "baseline_config": baseline_cfg,
        "candidates": candidates,
        "selected_candidate": selected_cand,
        "base_run_id": base_rep["run_id"],
        "cand_run_id": cand_rep["run_id"],
        "run_tier": base_rep.get("run_tier"),
        "records": records,
    }
    return JSONResponse(_sanitize_json(payload))


@app.get("/api/history")
def api_history(
    source: str = Query("real"),
    config_name: str | None = Query(None),
    run_tier: str | None = Query(None),
    status: str | None = Query(None),
) -> JSONResponse:
    repo, is_synth = _resolve_repo(source)
    all_runs = repo.list_runs(include_synthetic=is_synth)
    filtered = repo.list_runs(
        config_name=config_name if config_name and config_name != "All" else None,
        run_tier=run_tier if run_tier and run_tier != "All" else None,
        status=status if status and status != "All" else None,
        include_synthetic=is_synth,
    )

    present_configs = sorted({str(r.get("config_name", "")) for r in all_runs} | set(config.CONFIG_REGISTRY.keys()))
    present_tiers = sorted({str(r.get("run_tier", "")) for r in all_runs if r.get("run_tier")})
    present_statuses = sorted({str(r.get("status", "")) for r in all_runs if r.get("status")})

    payload = {
        "is_synthetic": is_synth,
        "db_name": repo.db_path.name,
        "total_count": len(all_runs),
        "runs": filtered,
        "present_configs": present_configs,
        "present_tiers": present_tiers,
        "present_statuses": present_statuses,
        "export_tables": list(VALID_EXPORT_TABLES),
    }
    return JSONResponse(_sanitize_json(payload))


@app.get("/api/export/{table_name}")
def api_export_csv(table_name: str, source: str = Query("real")) -> Response:
    if table_name not in VALID_EXPORT_TABLES:
        raise HTTPException(status_code=400, detail=f"Invalid export table '{table_name}'.")
    repo, is_synth = _resolve_repo(source)
    csv_txt = repo.export_table_csv(table_name, include_synthetic=is_synth)
    return Response(
        content=csv_txt.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="zerotrace_{table_name}.csv"'},
    )


def _read_experiment_telemetry() -> dict[str, Any]:
    status_obj = None
    if config.STATUS_JSON_PATH.exists():
        try:
            status_obj = json.loads(config.STATUS_JSON_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            status_obj = {"error": f"Failed to parse status JSON: {exc}"}

    log_lines: list[str] = []
    if config.LIVE_LOG_PATH.exists():
        try:
            lines = config.LIVE_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
            log_lines = lines[-120:]
        except Exception:
            pass

    return {
        "active_lock": _get_active_lock_info(),
        "status": status_obj,
        "log_lines": log_lines,
    }


@app.get("/api/experiment/config")
def api_experiment_config() -> JSONResponse:
    telemetry = _read_experiment_telemetry()
    payload = {
        "configs": config.CONFIG_REGISTRY,
        "default_active_configs": config.DEFAULT_ACTIVE_CONFIGS,
        "defaults": {
            "n": 30,
            "reps": 2,
            "seed": config.DATASET_SEED,
            "max_input_tokens": config.MAX_INPUT_TOKENS,
            "max_new_tokens": config.MAX_NEW_TOKENS,
            "warmup_iters": config.WARMUP_MIN_ITERS,
            "warmup_seconds": config.WARMUP_MIN_SECONDS,
            "idle_seconds": config.IDLE_BASELINE_SECONDS,
            "cooldown_temp": config.COOLDOWN_TARGET_C,
        },
        **telemetry,
    }
    return JSONResponse(_sanitize_json(payload))


@app.get("/api/experiment/status")
def api_experiment_status() -> JSONResponse:
    return JSONResponse(_sanitize_json(_read_experiment_telemetry()))


@app.post("/api/experiment/start")
def api_experiment_start(req: StartExperimentRequest) -> JSONResponse:
    active_lock = _get_active_lock_info()
    if active_lock:
        raise HTTPException(
            status_code=409,
            detail=f"Benchmark lock active (PID {active_lock.get('pid')}) started at {active_lock.get('started_at_utc')}.",
        )

    valid_keys = set(config.CONFIG_REGISTRY.keys())
    selected = [c for c in req.configs if c in valid_keys]
    if not selected:
        raise HTTPException(status_code=400, detail="At least one valid configuration must be selected.")

    repo, _ = _resolve_repo(req.source)
    venv_python = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_python) if venv_python.exists() else sys.executable
    cfg_arg = ",".join(selected) if len(selected) < len(valid_keys) else "all"

    cmd = [
        py_exe,
        str(ROOT_DIR / "run_benchmark.py"),
        "--config",
        cfg_arg,
        "--n",
        str(req.n),
        "--reps",
        str(req.reps),
        "--seed",
        str(req.seed),
        "--db",
        str(repo.db_path),
        "--max-input-tokens",
        str(req.max_input_tokens),
        "--max-new-tokens",
        str(req.max_new_tokens),
        "--warmup-iters",
        str(req.warmup_iters),
        "--warmup-seconds",
        str(req.warmup_seconds),
        "--idle-seconds",
        str(req.idle_seconds),
        "--cooldown-temp",
        str(req.cooldown_temp),
    ]

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), env=env)
    return JSONResponse({"pid": int(proc.pid), "command": " ".join(cmd)})


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("ZEROTRACE_PORT", "8505"))
    uvicorn.run("server:app", host="127.0.0.1", port=port, reload=False)
