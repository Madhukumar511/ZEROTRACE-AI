"""Gate B GPU smoke test: verifies FP16 & NF4 inference on 3 inputs in isolated processes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from core.models import ModelOOMError, load_model_for_config, unload  # noqa: E402
from core.power import NVMLPowerMonitor  # noqa: E402
from core.summarizer import summarize_one  # noqa: E402
from core.timing_memory import get_cuda_memory_stats, reset_cuda_peak_memory  # noqa: E402
from data.prepare_dataset import load_benchmark_csv  # noqa: E402


def _run_worker(config_name: str, model_key: str, n: int) -> dict:
    model_meta = config.MODEL_REGISTRY[model_key]
    rows, sha256 = load_benchmark_csv(config.BENCHMARK_CSV, n=n)

    mon = NVMLPowerMonitor()
    reset_cuda_peak_memory()
    try:
        model, tokenizer = load_model_for_config(
            config_name=config_name,
            model_id=model_meta["model_id"],
            revision=model_meta["revision"],
        )
    except ModelOOMError as exc:
        nvml_snap = mon.read_snapshot() if mon.available else {}
        mon.close()
        unload()
        return {
            "config_name": config_name,
            "model_id": model_meta["model_id"],
            "revision": model_meta["revision"],
            "dataset_sha256": sha256,
            "status": "OOM",
            "error_message": str(exc),
            "outputs": [],
            "deterministic_repeat_match": False,
            "peak_vram_allocated_mb": None,
            "peak_vram_reserved_mb": None,
            "nvml_mem_used_mb": nvml_snap.get("nvml_mem_used_mb"),
        }

    outputs = []
    for row in rows:
        res = summarize_one(
            model=model,
            tokenizer=tokenizer,
            input_id=row["input_id"],
            text=row["text"],
        )
        outputs.append(
            {
                "input_id": res.input_id,
                "reference_summary": row["reference_summary"],
                "generated_summary": res.generated_summary,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "latency_s": round(res.latency_s, 4),
                "decode_tokens_per_s": round(res.decode_tokens_per_s, 2),
                "is_empty": res.is_empty,
                "status": res.status,
                "error_message": res.error_message,
            }
        )

    # Determinism check on first item within same run
    det_res = summarize_one(
        model=model,
        tokenizer=tokenizer,
        input_id=rows[0]["input_id"],
        text=rows[0]["text"],
    )
    deterministic = det_res.generated_summary == outputs[0]["generated_summary"]

    mem_stats = get_cuda_memory_stats()
    nvml_snap = mon.read_snapshot() if mon.available else {}
    mon.close()
    unload(model, tokenizer)

    return {
        "config_name": config_name,
        "model_id": model_meta["model_id"],
        "revision": model_meta["revision"],
        "dataset_sha256": sha256,
        "status": "COMPLETED",
        "outputs": outputs,
        "deterministic_repeat_match": deterministic,
        "peak_vram_allocated_mb": mem_stats["max_allocated_mb"],
        "peak_vram_reserved_mb": mem_stats["max_reserved_mb"],
        "nvml_mem_used_mb": nvml_snap.get("nvml_mem_used_mb"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ZEROTRACE Gate B GPU smoke test.")
    parser.add_argument("--_worker", choices=["fp16", "nf4"], default=None)
    parser.add_argument("--model", choices=list(config.MODEL_REGISTRY.keys()), default=config.DEFAULT_MODEL_KEY)
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--output", type=Path, default=config.SMOKE_RESULTS_JSON)
    args = parser.parse_args()

    if args._worker:
        res = _run_worker(args._worker, args.model, args.n)
        print("__SMOKE_JSON__" + json.dumps(res))
        return 0

    results = {}
    for cfg in ("fp16", "nf4"):
        print(f"Running Gate B smoke worker in fresh subprocess for config={cfg} ...")
        proc = subprocess.run(
            [sys.executable, __file__, "--_worker", cfg, "--model", args.model, "--n", str(args.n)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            return proc.returncode
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("__SMOKE_JSON__"):
                payload = json.loads(line[len("__SMOKE_JSON__") :])
        if payload is None:
            print(f"Missing JSON output for {cfg}:\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        results[cfg] = payload

    fp16 = results["fp16"]
    nf4 = results["nf4"]
    fp16_ok = fp16.get("status") == "COMPLETED" and bool(fp16["outputs"]) and all(
        o["status"] == "COMPLETED" and not o["is_empty"] for o in fp16["outputs"]
    )
    nf4_ok = nf4.get("status") == "COMPLETED" and bool(nf4["outputs"]) and all(
        o["status"] == "COMPLETED" and not o["is_empty"] for o in nf4["outputs"]
    )
    vram_reduced = (
        nf4["peak_vram_allocated_mb"] is not None
        and fp16["peak_vram_allocated_mb"] is not None
        and nf4["peak_vram_allocated_mb"] < fp16["peak_vram_allocated_mb"]
    )
    gate_b_pass = bool(fp16_ok and nf4_ok)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_key": args.model,
        "gate_b_pass": gate_b_pass,
        "vram_reduced_in_nf4": vram_reduced,
        "fp16": fp16,
        "nf4": nf4,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 88)
    print(f"ZEROTRACE — GPU SMOKE TEST SUMMARY ({args.model})")
    print("=" * 88)
    for cfg_name in ("fp16", "nf4"):
        r = results[cfg_name]
        if r.get("status") == "OOM":
            print(f"[{cfg_name.upper()}] STATUS=OOM | {r.get('error_message', '')}")
            continue
        alloc_s = f"{r['peak_vram_allocated_mb']:.1f} MiB" if r["peak_vram_allocated_mb"] is not None else "N/A"
        res_s = f"{r['peak_vram_reserved_mb']:.1f} MiB" if r["peak_vram_reserved_mb"] is not None else "N/A"
        print(
            f"[{cfg_name.upper()}] peak_alloc={alloc_s} | "
            f"peak_reserved={res_s} | "
            f"deterministic={r['deterministic_repeat_match']}"
        )
        for o in r["outputs"]:
            print(f"  - {o['input_id']} ({o['output_tokens']} tok, {o['latency_s']}s): {o['generated_summary']}")
    print(f"NF4 peak allocated VRAM lower than FP16: {vram_reduced}")
    print(f"GATE B RESULT: {'PASS' if gate_b_pass else 'FAIL'}")
    return 0 if (gate_b_pass or (nf4_ok and fp16.get("status") == "OOM")) else 1


if __name__ == "__main__":
    sys.exit(main())
