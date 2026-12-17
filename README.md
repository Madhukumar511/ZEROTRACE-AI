# ZEROTRACE: Energy-Efficiency Benchmarking of a Lightweight LLM Under 4-bit Weight Quantisation for Short-Text Summarisation

ZEROTRACE is a controlled, reproducible ML systems benchmark designed to measure whether **4-bit NormalFloat (NF4)** weight quantisation changes **GPU energy per summary**, **latency**, **peak VRAM**, and **summary quality** for an identical lightweight instruction-tuned LLM running locally on a **6 GB laptop GPU** (NVIDIA GeForce RTX 4050 Laptop GPU, 80 W TGP).

---

## Research Question

> Does 4-bit (NF4) weight quantisation change GPU energy per summary, latency, memory footprint, and summary quality for the same lightweight LLM (`Qwen/Qwen2.5-1.5B-Instruct`) on a 6 GB laptop GPU at batch size 1?

---

## Pre-Registered Hypotheses

*Written prior to collecting any benchmark measurements. Negative or null findings on H2 are valid, publishable outcomes; configurations are never tuned to force 4-bit to "win".*

- **H1 (Memory):** 4-bit NF4 weight quantisation reduces peak GPU VRAM compared with the FP16 baseline. However, because a 1.5B parameter model already fits comfortably in FP16 (~3 GB weights) inside 6 GB VRAM, the memory saving is expected but not strictly required to run inference on this model size.
- **H2 (Latency and Energy):** 4-bit NF4 may reduce, leave unchanged, or **increase** latency and GPU energy per summary relative to FP16. `bitsandbytes` stores weights in 4-bit NF4 and **dequantises them on the fly to FP16** for matrix arithmetic; at `batch_size = 1` (memory-bandwidth/kernel-launch bound), runtime dequantisation overhead can equal or outweigh saved weight-fetch traffic.
- **H3 (Summary Quality):** Changes in ROUGE-1/2/L and factual consistency between FP16 and 4-bit NF4 are small.

---

## Controlled Experiment Design

Only **weight storage / quantisation** varies between the two configurations:

| Parameter | Configuration A (`fp16`) | Configuration B (`nf4`) |
|---|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` |
| Pinned HF Revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Weight Storage | `torch.float16` | `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)` |
| Compute Precision | FP16 | **FP16 after on-the-fly dequantisation** (not 4-bit arithmetic) |
| Batch Size | `1` | `1` |
| Decoding | Greedy (`do_sample=False`, `repetition_penalty=1.0`, natural EOS) | Greedy (`do_sample=False`, `repetition_penalty=1.0`, natural EOS) |
| Limits | `max_input_tokens=640`, `max_new_tokens=96` | `max_input_tokens=640`, `max_new_tokens=96` |
| Process Isolation | Fresh Python subprocess per run | Fresh Python subprocess per run |

**Why Batch Size = 1?** Interactive local laptop inference typically serves one user request at a time (`batch_size = 1`). Keeping `batch_size = 1` isolates single-stream dequantisation latency vs memory-traffic savings without conflating batch throughput effects.

**Why Counterbalanced Ordering?** Repetitions run in an **AB/BA counterbalanced schedule** (e.g., `fp16 -> nf4 -> nf4 -> fp16 -> fp16 -> nf4` for `reps = 3`) in fresh Python processes to cancel monotonic laptop thermal drift and avoid PyTorch/CUDA allocator fragmentation leaks across runs.

---

## Models, Licences & Dataset

### Models
- **Primary Model:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
  - Commit SHA: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
  - Licence: **Apache-2.0**
- **Optional Extension (`--model qwen3b`):** [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
  - Commit SHA: `aa8e72537993ba99e69dfaafa59ed015b17504d1`
  - Licence: **Qwen Research License Agreement (2024-09-19)**
  - Purpose: Motivates when 4-bit quantisation enables a model that approaches or exceeds 6 GB VRAM in FP16.

### Dataset
- **Primary Dataset:** [`EdinburghNLP/xsum`](https://huggingface.co/datasets/EdinburghNLP/xsum) (test split, commit `7d4d486c2f8ef850b1a11aead99b894ff3dd7da9`), filtered to articles of 150–500 Qwen tokens and sampled deterministically (`seed = 42`) into `data/benchmark.csv` (`input_id,text,reference_summary`). Every benchmark run records the exact SHA-256 hash of `data/benchmark.csv`.
- **Dataset Terms / Licence Note:** The Hugging Face Hub dataset card for `EdinburghNLP/xsum` lists `license: unknown` / `[More Information Needed]` (BBC news articles). The dataset preparation script also supports `--source cnn_dailymail` (`abisee/cnn_dailymail`, Apache-2.0) and `--source csv` for user-supplied datasets.
- **Citation:**
  ```bibtex
  @inproceedings{narayan-etal-2018-dont,
    title = "Don't Give Me the Details, Just the Summary! Topic-Aware Convolutional Neural Networks for Extreme Summarization",
    author = "Narayan, Shashi and Cohen, Shay B. and Lapata, Mirella",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
    year = "2018"
  }
  ```

---

## Architecture

```
zerotrace/
├── app.py                    # Streamlit UI entry (never loads models in-process)
├── run_benchmark.py          # CLI orchestrator launching isolated subprocesses per run
├── config.py                 # Pinned model SHAs, prompt, limits, measurement constants
├── requirements.txt          # Minimum dependency constraints
├── setup_windows.ps1         # Windows venv + CUDA PyTorch + Gate A setup
├── scripts/
│   ├── verify_environment.py # Gate A: hardware, CUDA, bitsandbytes, NVML check
│   ├── smoke_test_gpu.py     # Gate B: 3-input FP16 vs NF4 GPU smoke & determinism check
│   └── make_synthetic_fixture.py # Generates clearly labelled SYNTHETIC demo DB
├── core/
│   ├── models.py             # load_fp16(), load_nf4(), unload()
│   ├── summarizer.py         # Chat-template prompt & greedy generation
│   ├── power.py              # NVML energy counter, 100 ms sampler, trapezoid integral
│   ├── timing_memory.py      # CUDA-synchronised timing & PyTorch/NVML memory stats
│   ├── benchmark.py          # Single-run protocol, AB/BA schedule, file lock
│   └── evaluation.py         # ROUGE-1/2/L, bootstrap CIs, Wilcoxon, comparison maths
├── storage/
│   ├── db.py                 # SQLite schema & migrations (UUID runs, append-only)
│   └── repository.py         # Data access & CSV export (excludes synthetic by default)
├── dashboard/                # Streamlit pages (Plotly visualisations)
├── data/prepare_dataset.py   # Deterministic XSum / CNN-DM / CSV preparation
├── results/                  # SQLite DB, environment report, raw_power_samples/
├── reports/generate_report.py# Generates reports/experiment_report.md from SQLite
└── tests/                    # Automated unit and dashboard smoke tests
```

---

## Measurement Methodology & Integrity

### GPU Energy & Power
- **Scope:** **GPU-only energy** measured via NVIDIA Management Library (`nvidia-ml-py`). It does **not** measure CPU, RAM, display, storage, or wall-plug laptop power.
- **Primary Energy Method:** Hardware cumulative energy counter `nvmlDeviceGetTotalEnergyConsumption` (millijoules converted to joules) read immediately before and after the CUDA-synchronised timed window, avoiding polling gaps when reliable.
- **Secondary Cross-Check (Trapezoid Rule):** A background thread polls `nvmlDeviceGetPowerUsage` (milliwatts converted to watts, $P_i = P_{i,\text{mW}} / 1000$) every `100 ms`. Gross energy is integrated via the non-uniform trapezoidal rule:
  $$E_{\text{trap}} = \sum_{i=0}^{N-2} \frac{P_i + P_{i+1}}{2} (t_{i+1} - t_i)$$
  Hardware power counters on laptop GPUs are typically averaged internally over ~1 s intervals and are not millisecond-accurate; we therefore warn on short windows (`< 30 s` or `< 30` samples) and report the percentage discrepancy between counter and trapezoid integration.
- **Idle Baseline & Net Energy:** Prior to the timed window (with the model already loaded in VRAM and after a cooldown check to $\le 55\,^\circ\text{C}$), ZEROTRACE measures `30 s` of idle GPU power ($P_{\text{idle}}$) and reports both:
  - **Gross Energy** ($E_{\text{gross}}$)
  - **Net Energy** ($E_{\text{net}} = E_{\text{gross}} - P_{\text{idle}} \cdot \Delta t$)
- **Derived Normalisations:** Energy per completed summary ($E / N_{\text{ok}}$) and **energy per generated token** ($E / \sum \text{output\_tokens}$), excluding failed inputs from divisors.

### Latency & Memory
- End-to-end per-input latency (`tokenise -> generate -> decode`, excluding model load) is bracketed by `torch.cuda.synchronize()` and timed with `time.perf_counter()`.
- Memory tracks PyTorch allocator peaks (`torch.cuda.max_memory_allocated`, `max_memory_reserved`, reset per run) separately from NVML device-level VRAM usage (`used/free/total`).

### Summary Quality (ROUGE & Limitations)
- Computes ROUGE-1, ROUGE-2, and ROUGE-L F-measure using `rouge-score` with Porter stemming enabled (`use_stemmer=True`).
- Reports 95% bootstrap confidence intervals (`2000` resamples) and **paired** comparison (paired bootstrap CI + Wilcoxon signed-rank test) on identical inputs.
- **ROUGE Limitations:** ROUGE measures lexical n-gram overlap only and does **not** verify factual faithfulness. Moreover, XSum gold summaries are known to occasionally contain extrinsic details absent from the source article; a lightweight entity/number source-overlap proxy is included alongside ROUGE as a heuristic hallucination check.

---

## Installation & Quick Start (Windows 11)

```powershell
# 1. Create .venv, install CUDA PyTorch + dependencies, and verify Gate A
.\setup_windows.ps1

# 2. Prepare deterministic benchmark dataset (100 rows in data/benchmark.csv)
.\.venv\Scripts\python.exe data\prepare_dataset.py

# 3. Run Gate B GPU smoke test (FP16 + NF4 on 3 inputs)
.\.venv\Scripts\python.exe scripts\smoke_test_gpu.py
```

### Exact Benchmark & Dashboard Commands
```powershell
# Launch interactive Streamlit dashboard
streamlit run app.py

# Run FP16 only (pilot: 30 inputs x 3 reps)
python run_benchmark.py --config fp16 --n 30 --reps 3

# Run 4-bit NF4 only (pilot: 30 inputs x 3 reps)
python run_benchmark.py --config nf4 --n 30 --reps 3

# Run both in counterbalanced AB/BA order (pilot: 30 inputs x 3 reps)
python run_benchmark.py --config both --n 30 --reps 3
```
*(When using the isolated project virtual environment, invoke `.venv\Scripts\python.exe` and `.venv\Scripts\streamlit.exe`.)*

---

## How to Interpret Results

- **Sign convention:** Percentage change for energy, latency, and memory is always computed as $(\text{opt} - \text{base}) / \text{base} \times 100$. A **negative** value means a **reduction**; a **positive** value means an **increase**.
- **Sample-size caution:** Pilot runs (`3` repetitions) and even final runs (`5` repetitions) have small repetition counts; treat p-values across repetitions as **indicative** alongside confidence intervals and per-input paired tests.
- **Known Limitations:** GPU-only telemetry (not whole-laptop energy); laptop thermal throttling and power-mode sensitivity; `batch_size = 1` single-stream evaluation only; single primary model (`1.5B`); 1-sentence XSum reference bias.

---

## Verified Environment & RTX 4050 NVML Caveat

- **Verified Python / CUDA Stack** (pinned in [`requirements.lock.txt`](requirements.lock.txt)):
  - Python `3.11.1` (64-bit, Windows 11)
  - `torch 2.11.0+cu128`, `transformers 5.23.0`, `bitsandbytes 0.50.2`, `datasets 5.2.0`, `nvidia-ml-py 13.615.71`, `streamlit 1.67.0`, `plotly 7.1.0`
  - Hardware: `NVIDIA GeForce RTX 4050 Laptop GPU` (6141 MiB VRAM, 80.0 W enforced power limit, Driver `596.49`)
- **NVML Hardware Energy Counter Anomaly (Observed on RTX 4050 WDDM):**
  - During 30 s idle baseline (0% GPU util), `nvmlDeviceGetTotalEnergyConsumption` incremented at `237–255 W` (exceeding 3× the 80 W GPU limit), while `nvmlDeviceGetPowerUsage` accurately measured `1.47–1.70 W`.
  - During active inference, the cumulative counter implied `102.4–103.6 W` (FP16) and `86.8–88.5 W` (NF4) — exceeding the 80.0 W `enforced_power_limit_w` and contradicting the idle rate — whereas 100 ms `nvmlDeviceGetPowerUsage` polling yielded physically consistent power (`50.17 W` FP16 vs `33.79 W` NF4).
  - ZEROTRACE enforces a plausibility guard (`COUNTER_PLAUSIBLE_TDP_MULT = 1.05`): whenever benchmark or idle counter-implied wattage exceeds `1.05 × enforced_power_limit_w`, it emits `COUNTER_IMPLAUSIBLE_EXCEEDS_TDP`, preserves the raw counter reading and `ENERGY_CROSSCHECK_GAP` in SQLite, and selects `trapezoid_fallback_counter_implausible` as the primary GPU energy method.
- **Optimus D3 Wake-Up Spike Filter:** A cold NVML query after GPU sleep returned `~590 W` on an 80 W GPU. `NVMLPowerMonitor` runs a discardable wake read + 0.3 s settle and excludes any sample exceeding `max(250 W, 2.5 × enforced_power_limit_w)` (`is_spike_outlier = 1`).

---

## Observed Pilot Summary (PILOT — NOT FINAL)

From `exp-20261120-115004-e6d9fa` (`Qwen/Qwen2.5-1.5B-Instruct`, `n=30`, `reps=3`, counterbalanced AB/BA order, Windows Balanced power mode on AC; full numbers in [`reports/experiment_report.md`](reports/experiment_report.md)):

- **H1 (Memory):** Peak PyTorch allocated VRAM dropped **-60.98%** (`3017.94 MiB` FP16 -> `1177.75 MiB` NF4).
- **H2 (Latency & GPU Energy via 100 ms Trapezoid):**
  - Mean per-input latency increased **+30.17%** (`1.30 ± 0.02 s` -> `1.69 ± 0.02 s`), and decode speed dropped **-29.29%** (`31.07 tok/s` -> `21.97 tok/s`), reflecting on-the-fly dequantisation overhead at `batch_size = 1`.
  - Mean GPU board power dropped **-32.66%** (`50.17 ± 1.49 W` -> `33.79 ± 0.54 W`), resulting in **-12.37%** gross GPU energy per summary (`65.33 ± 1.26 J` -> `57.25 ± 0.36 J`) and **-4.82%** gross GPU energy per generated token (`1.6197 J/tok` -> `1.5417 J/tok`, smaller because NF4 generated 7.93% fewer total tokens).
  - *Note:* Raw defective NVML counter values would have shown `+11.01%` higher energy (`4015 J` -> `4457 J`) solely because the ~50 W bogus counter baseline gets integrated over NF4's longer runtime.
- **H3 (Quality):** Paired ROUGE-L changed by **-1.49 percentage points** (`0.1993` -> `0.1844`, paired 95% CI `[-0.0369, +0.0065]`, Wilcoxon `p = 0.2137`).
- **Optional 3B VRAM-Ceiling Smoke Check (`Qwen/Qwen2.5-3B-Instruct`, 3 inputs):** FP16 reached `5977.0 MiB` allocated / `6004.0 MiB` reserved on the 6141 MiB RTX 4050 (near saturation, 5.63–9.42 s/input), whereas 4-bit NF4 dropped peak allocated VRAM to `2065.2 MiB` (2.69–5.72 s/input).

### Running the Final Experiment (`n=100, reps=5`)

Before running the final benchmark on your laptop, switch Windows Power Mode to **Best performance**, plug in AC power, close browsers/GPU apps, and run:

```powershell
.\.venv\Scripts\python.exe run_benchmark.py --config both --n 100 --reps 5 --seed 42
.\.venv\Scripts\python.exe reports\generate_report.py
```
