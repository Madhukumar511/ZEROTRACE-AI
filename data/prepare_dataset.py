"""Deterministic benchmark dataset preparation and loading for ZEROTRACE."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402


def compute_file_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_benchmark_csv(
    path: Path = config.BENCHMARK_CSV, n: int | None = None
) -> tuple[list[dict[str, str]], str]:
    """Load `benchmark.csv` rows (optionally sliced to first `n`) and compute SHA-256."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Benchmark dataset not found at {csv_path}. "
            "Run: .venv\\Scripts\\python.exe data\\prepare_dataset.py"
        )
    sha256 = compute_file_sha256(csv_path)
    rows: list[dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"input_id", "text", "reference_summary"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Dataset CSV {csv_path} must contain columns {sorted(required)}, "
                f"found {reader.fieldnames}."
            )
        for row in reader:
            rows.append(
                {
                    "input_id": str(row["input_id"]).strip(),
                    "text": str(row["text"]).strip(),
                    "reference_summary": str(row["reference_summary"]).strip(),
                }
            )
            if n is not None and len(rows) >= n:
                break
    return rows, sha256


def _load_tokenizer():
    from transformers import AutoTokenizer

    model_meta = config.MODEL_REGISTRY[config.DEFAULT_MODEL_KEY]
    return AutoTokenizer.from_pretrained(
        model_meta["model_id"],
        revision=model_meta["revision"],
        use_fast=True,
    )


def _load_source_rows(source: str, csv_path: str | None = None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if source == "csv":
        if not csv_path:
            raise ValueError("--csv-path is required when --source csv is used.")
        src_path = Path(csv_path)
        rows, src_sha = load_benchmark_csv(src_path, n=None)
        return rows, {"source": str(src_path), "revision": src_sha, "split": "custom_csv"}

    from datasets import load_dataset

    if source == "xsum":
        ds = load_dataset(
            config.DATASET_SOURCE,
            split=config.DATASET_SPLIT,
            revision=config.DATASET_REVISION,
        )
        rows = [
            {
                "input_id": str(row.get("id", idx)),
                "text": str(row.get("document", "")).strip(),
                "reference_summary": str(row.get("summary", "")).strip(),
            }
            for idx, row in enumerate(ds)
        ]
        meta = {
            "source": config.DATASET_SOURCE,
            "revision": config.DATASET_REVISION,
            "split": config.DATASET_SPLIT,
        }
        return rows, meta

    if source == "cnn_dailymail":
        ds = load_dataset(
            config.CNN_DM_DATASET_SOURCE,
            "3.0.0",
            split=config.DATASET_SPLIT,
            revision=config.CNN_DM_DATASET_REVISION,
        )
        rows = [
            {
                "input_id": str(row.get("id", idx)),
                "text": str(row.get("article", "")).strip(),
                "reference_summary": str(row.get("highlights", "")).strip(),
            }
            for idx, row in enumerate(ds)
        ]
        meta = {
            "source": config.CNN_DM_DATASET_SOURCE,
            "revision": config.CNN_DM_DATASET_REVISION,
            "split": config.DATASET_SPLIT,
        }
        return rows, meta

    raise ValueError(f"Unsupported source '{source}'. Choose xsum, cnn_dailymail, or csv.")


def prepare_dataset(
    source: str = "xsum",
    csv_path: str | None = None,
    n: int = config.DATASET_SIZES["final"],
    seed: int = config.DATASET_SEED,
    min_tokens: int = config.MIN_INPUT_TOKENS,
    max_tokens: int = config.MAX_FILTER_TOKENS,
    output_path: Path = config.BENCHMARK_CSV,
) -> dict[str, Any]:
    """Filter, deterministically sample, and write `data/benchmark.csv` + manifest."""
    raw_rows, source_meta = _load_source_rows(source=source, csv_path=csv_path)
    tokenizer = _load_tokenizer()

    filtered: list[dict[str, Any]] = []
    for row in raw_rows:
        text = row["text"]
        ref = row["reference_summary"]
        if not text or not ref:
            continue
        text_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        if not (min_tokens <= text_tokens <= max_tokens):
            continue
        ref_tokens = len(tokenizer.encode(ref, add_special_tokens=False))
        if ref_tokens < config.MIN_REFERENCE_TOKENS:
            continue
        filtered.append(
            {
                "input_id": row["input_id"],
                "text": text,
                "reference_summary": ref,
                "text_tokens": text_tokens,
                "ref_tokens": ref_tokens,
            }
        )

    # Sort deterministically before seeded sampling so Hub shard ordering cannot drift
    filtered.sort(key=lambda r: (r["input_id"], r["text"][:40]))

    if len(filtered) < n:
        raise RuntimeError(
            f"Only {len(filtered)} rows matched token filter [{min_tokens}, {max_tokens}] "
            f"in source '{source}', fewer than requested n={n}."
        )

    rng = random.Random(seed)
    sampled = rng.sample(filtered, n)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["input_id", "text", "reference_summary"])
        writer.writeheader()
        for item in sampled:
            writer.writerow(
                {
                    "input_id": item["input_id"],
                    "text": item["text"],
                    "reference_summary": item["reference_summary"],
                }
            )

    csv_sha256 = compute_file_sha256(output_path)
    tok_counts = [item["text_tokens"] for item in sampled]
    ref_counts = [item["ref_tokens"] for item in sampled]
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_meta": source_meta,
        "tokenizer_model": config.MODEL_REGISTRY[config.DEFAULT_MODEL_KEY]["model_id"],
        "tokenizer_revision": config.MODEL_REGISTRY[config.DEFAULT_MODEL_KEY]["revision"],
        "seed": seed,
        "min_input_tokens": min_tokens,
        "max_input_tokens": max_tokens,
        "total_raw_rows": len(raw_rows),
        "total_filtered_rows": len(filtered),
        "sampled_rows": len(sampled),
        "output_csv": str(output_path),
        "csv_sha256": csv_sha256,
        "input_token_stats": {
            "min": min(tok_counts),
            "max": max(tok_counts),
            "mean": round(sum(tok_counts) / len(tok_counts), 2),
        },
        "ref_token_stats": {
            "min": min(ref_counts),
            "max": max(ref_counts),
            "mean": round(sum(ref_counts) / len(ref_counts), 2),
        },
    }
    config.BENCHMARK_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deterministic ZEROTRACE benchmark dataset.")
    parser.add_argument(
        "--source",
        choices=["xsum", "cnn_dailymail", "csv"],
        default="xsum",
        help="Dataset source (default: xsum).",
    )
    parser.add_argument("--csv-path", type=str, default=None, help="Path when --source csv.")
    parser.add_argument("--n", type=int, default=config.DATASET_SIZES["final"], help="Rows to sample (default: 100).")
    parser.add_argument("--seed", type=int, default=config.DATASET_SEED, help="Sampling seed (default: 42).")
    parser.add_argument("--min-tokens", type=int, default=config.MIN_INPUT_TOKENS)
    parser.add_argument("--max-tokens", type=int, default=config.MAX_FILTER_TOKENS)
    parser.add_argument("--output", type=Path, default=config.BENCHMARK_CSV)
    args = parser.parse_args()

    manifest = prepare_dataset(
        source=args.source,
        csv_path=args.csv_path,
        n=args.n,
        seed=args.seed,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        output_path=args.output,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
