"""ZEROTRACE CLI entrypoint for running multi-backend energy benchmarks."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import config  # noqa: E402
from core.benchmark import run_experiment_orchestrator, run_single_config_in_process  # noqa: E402


def parse_config_arg(raw: str) -> list[str]:
    """Parse 'all', a single registry key, or a comma-separated list of keys."""
    val = (raw or "").strip()
    if not val:
        raise ValueError("--config cannot be empty.")
    if val.lower() == "all":
        return list(config.DEFAULT_ACTIVE_CONFIGS)

    parts = [p.strip() for p in val.split(",") if p.strip()]
    seen: list[str] = []
    for p in parts:
        if p not in config.CONFIG_REGISTRY:
            raise ValueError(
                f"Unknown or retired config '{p}'. Valid choices: 'all' or any of {list(config.CONFIG_REGISTRY.keys())}."
            )
        if p not in seen:
            seen.append(p)
    if not seen:
        raise ValueError(f"No valid configs parsed from '{raw}'.")
    return seen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ZEROTRACE multi-backend GPU energy, latency, VRAM & quality benchmark CLI."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help=(
            "Configuration(s) to benchmark: 'all', a single registry key "
            f"({', '.join(config.CONFIG_REGISTRY.keys())}), or a comma-separated list."
        ),
    )
    parser.add_argument("--n", type=int, default=30, help="Number of benchmark inputs (default: 30).")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per configuration (default: 3).")
    parser.add_argument("--seed", type=int, default=config.DATASET_SEED, help="Schedule seed (default: 42).")
    parser.add_argument("--dataset", type=Path, default=config.BENCHMARK_CSV)
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--max-input-tokens", type=int, default=config.MAX_INPUT_TOKENS)
    parser.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--warmup-iters", type=int, default=config.WARMUP_MIN_ITERS)
    parser.add_argument("--warmup-seconds", type=float, default=config.WARMUP_MIN_SECONDS)
    parser.add_argument("--idle-seconds", type=float, default=config.IDLE_BASELINE_SECONDS)
    parser.add_argument("--cooldown-temp", type=float, default=config.COOLDOWN_TARGET_C)
    parser.add_argument("--cooldown-wait", type=float, default=config.COOLDOWN_MAX_WAIT_S)

    # Internal flags used when orchestrator spawns an isolated process per run
    parser.add_argument("--_single-run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--schedule-index", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--group-id", type=str, default="manual", help=argparse.SUPPRESS)
    parser.add_argument("--run-tier", type=str, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args._single_run:
        if args.config not in config.CONFIG_REGISTRY:
            raise ValueError(
                f"--_single-run requires a single config in {list(config.CONFIG_REGISTRY.keys())}, got '{args.config}'."
            )
        run_single_config_in_process(
            config_name=args.config,
            n=args.n,
            rep_index=args.reps,
            schedule_index=args.schedule_index,
            experiment_group_id=args.group_id,
            seed=args.seed,
            dataset_path=args.dataset,
            db_path=args.db,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            warmup_iters=args.warmup_iters,
            warmup_seconds=args.warmup_seconds,
            idle_seconds=args.idle_seconds,
            cooldown_temp_c=args.cooldown_temp,
            cooldown_wait_s=args.cooldown_wait,
            run_tier=args.run_tier,
        )
        return 0

    configs = parse_config_arg(args.config)
    run_experiment_orchestrator(
        configs=configs,
        n=args.n,
        reps=args.reps,
        seed=args.seed,
        dataset_path=args.dataset,
        db_path=args.db,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        warmup_iters=args.warmup_iters,
        warmup_seconds=args.warmup_seconds,
        idle_seconds=args.idle_seconds,
        cooldown_temp_c=args.cooldown_temp,
        cooldown_wait_s=args.cooldown_wait,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
