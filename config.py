"""Central configuration and pinned experiment constants for ZEROTRACE."""

from __future__ import annotations

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
BENCHMARK_CSV = DATA_DIR / "benchmark.csv"
BENCHMARK_MANIFEST = DATA_DIR / "benchmark_manifest.json"
RESULTS_DIR = ROOT_DIR / "results"
RAW_POWER_DIR = RESULTS_DIR / "raw_power_samples"
DB_PATH = RESULTS_DIR / "zerotrace.db"
SYNTHETIC_DB_PATH = RESULTS_DIR / "SYNTHETIC_fixture.db"
LOCK_PATH = RESULTS_DIR / ".benchmark.lock"
LIVE_LOG_PATH = RESULTS_DIR / "benchmark_live.log"
STATUS_JSON_PATH = RESULTS_DIR / "benchmark_status.json"
ENV_REPORT_JSON = RESULTS_DIR / "environment_report.json"
ENV_REPORT_TXT = RESULTS_DIR / "environment_report.txt"
SMOKE_RESULTS_JSON = RESULTS_DIR / "smoke_test_results.json"
REPORTS_DIR = ROOT_DIR / "reports"
EXPERIMENT_REPORT_MD = REPORTS_DIR / "experiment_report.md"

# Pinned model registry (kept for environment scripts & legacy metadata lookup)
DEFAULT_MODEL_KEY = "qwen1.5b"
MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "qwen1.5b": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "license": "Apache-2.0",
        "params_b": "1.5B",
        "notes": "Primary controlled comparison model.",
    },
    "qwen3b": {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "license": "Qwen Research License Agreement (2024-09-19)",
        "params_b": "3.0B",
        "notes": "Optional motivating extension where FP16 may OOM on 6 GB VRAM.",
    },
}

# Native llama.cpp binary location
LLAMA_CPP_DIR = ROOT_DIR / "bin" / "llama_cpp"
LLAMA_SERVER_EXE = LLAMA_CPP_DIR / "llama-server.exe"
GGUF_CACHE_DIR = ROOT_DIR / "models" / "gguf"

# Dataset configuration
DATASET_SOURCE = "EdinburghNLP/xsum"
DATASET_REVISION = "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9"
DATASET_SPLIT = "test"
DATASET_LICENSE_NOTE = (
    "HF dataset card lists license as 'unknown' / '[More Information Needed]'; "
    "BBC news articles (Narayan et al., EMNLP 2018). CNN/DailyMail (Apache-2.0) "
    "is also supported as an alternative."
)
CNN_DM_DATASET_SOURCE = "abisee/cnn_dailymail"
CNN_DM_DATASET_REVISION = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"

MIN_INPUT_TOKENS = 150
MAX_FILTER_TOKENS = 500
MIN_REFERENCE_TOKENS = 5
DATASET_SEED = 42
DATASET_SIZES: dict[str, int] = {
    "dev": 5,
    "pilot": 30,
    "final": 100,
}

# Prompt & decoding configuration (must never vary between FP16 and NF4)
SYSTEM_PROMPT = "You are a concise, factual summarisation assistant."
PROMPT_TEXT = (
    "Summarise the following text in one sentence. "
    "Use only information stated in the text."
)
PROMPT_VERSION = "v1.0-xsum-1sent"
CNN_DM_PROMPT_TEXT = (
    "Summarise the following text in 2 to 3 sentences. "
    "Use only information stated in the text."
)
CNN_DM_PROMPT_VERSION = "v1.0-cnndm-2to3sent"

MAX_INPUT_TOKENS = 640
MAX_NEW_TOKENS = 96
DO_SAMPLE = False
REPETITION_PENALTY = 1.0
BATCH_SIZE = 1

# Dynamic multi-backend configuration registry (replaces legacy fp16/nf4 pair)
BASELINE_CONFIG_NAME = "fp16_baseline"
DEPRECATED_CONFIGS = frozenset({"nf4", "fp16"})
DEFAULT_ACTIVE_CONFIGS: list[str] = [
    "fp16_baseline",
    "fp16_batched",
    "gguf_q4km",
    "qwen05b_gguf",
    "distilbart_xsum",
]

CONFIG_REGISTRY: dict[str, dict[str, object]] = {
    "fp16_baseline": {
        "config_name": "fp16_baseline",
        "backend": "transformers_causal",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "precision": "fp16",
        "batch_size": 1,
        "attn_implementation": None,
        "use_sentence_stop": False,
        "is_baseline": True,
        "strategy_label": "Baseline (PyTorch FP16, bs=1)",
    },
    "fp16_batched": {
        "config_name": "fp16_batched",
        "backend": "transformers_causal",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "precision": "fp16",
        "batch_size": 8,
        "attn_implementation": "sdpa",
        "use_sentence_stop": True,
        "is_baseline": False,
        "strategy_label": "Batched FP16 + SDPA (bs=8)",
    },
    "gguf_q4km": {
        "config_name": "gguf_q4km",
        "backend": "llama_cpp_server",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "gguf_filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "revision": "91cad51170dc346986eccefdc2dd33a9da36ead9",
        "tokenizer_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "tokenizer_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "precision": "q4_k_m",
        "batch_size": 1,
        "use_sentence_stop": True,
        "is_baseline": False,
        "strategy_label": "Native CUDA GGUF Q4_K_M (1.5B)",
    },
    "qwen05b_gguf": {
        "config_name": "qwen05b_gguf",
        "backend": "llama_cpp_server",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "gguf_filename": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "revision": "df5bf01389a39c743ab467d734bf501681e041c5",
        "tokenizer_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "tokenizer_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "precision": "q4_k_m",
        "batch_size": 1,
        "use_sentence_stop": True,
        "is_baseline": False,
        "strategy_label": "Small General LLM GGUF (0.5B)",
    },
    "distilbart_xsum": {
        "config_name": "distilbart_xsum",
        "backend": "transformers_seq2seq",
        "model_id": "sshleifer/distilbart-xsum-12-6",
        "revision": "5b2e376c845c201ddc34ec0e55fd1ad9890ba5ee",
        "precision": "fp16",
        "batch_size": 1,
        "attn_implementation": "sdpa",
        "use_sentence_stop": False,
        "is_baseline": False,
        "strategy_label": "Task-Specialized DistilBART (306M)",
    },
}

# Measurement & protocol constants
WARMUP_MIN_ITERS = 10
WARMUP_MIN_SECONDS = 20.0
COOLDOWN_TARGET_C = 55.0
COOLDOWN_MAX_WAIT_S = 90.0
IDLE_BASELINE_SECONDS = 30.0
POWER_POLL_INTERVAL_S = 0.1
MIN_WINDOW_WARN_S = 30.0
MIN_SAMPLES_WARN = 30
DISCREPANCY_WARN_PCT = 15.0

# Outlier / counter plausibility thresholds (calibrated for laptop NVML quirks)
SPIKE_ABS_FLOOR_W = 250.0
SPIKE_TDP_MULT = 2.5
COUNTER_PLAUSIBLE_TDP_MULT = 1.05
COUNTER_CROSSCHECK_MAX_DIVERGENCE = 0.25
FALLBACK_POWER_LIMIT_W = 80.0

# Environment gate thresholds
REQUIRED_DISK_GB = 4.0
RECOMMENDED_DISK_GB = 10.0
REQUIRED_VRAM_GB = 4.0

# Evaluation & Quality-Gated Sweet-Spot thresholds
ROUGE_METRICS = ("rouge1", "rouge2", "rougeL")
ROUGE_USE_STEMMER = True
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_CI = 0.95
FINAL_MIN_REPS = 5

QUALITY_FLOOR_ROUGEL_RETENTION = 0.85
QUALITY_FLOOR_MIN_ROUGEL = 0.17
QUALITY_FLOOR_MIN_FAITHFULNESS = 0.70
QUALITY_FLOOR_MAX_REPETITION_RATE = 0.05
QUALITY_FLOOR_MAX_EMPTY_RATE = 0.0
