# ZEROTRACE Multi-Backend Sweet-Spot Report (`exp-20261217-152706-72531e`)

- **Generated (UTC):** 2026-12-17T15:43:39.734537+00:00
- **Run Tier:** **PILOT — NOT FINAL**
- **Dataset:** `EdinburghNLP/xsum` (`n=30`, SHA-256 `55570ff9902b1aab98771643302e0c2d58965be81915be3c62e7b75e1a3495c3`)
- **Prompt Version:** `v1.0-xsum-1sent`
- **Baseline:** `fp16_baseline`
- **Telemetry Scope:** **GPU-only energy** (NVML). Does not include CPU, RAM, display, or AC wall power.

## Environment Snapshot

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (Enforced Power Limit: 99.679 W)
- **Driver / CUDA / PyTorch:** 617.71 / 12.8 / 2.11.0+cu128
- **Transformers / OS:** 5.23.0 / Windows-10-10.0.26300-SP0
- **Power Mode / Charger:** Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced) | AC_Connected (2:79%)

## Sweet-Spot Recommendation

> Sweet-Spot Winner: `fp16_batched` (Batched FP16 + SDPA (bs=8)) achieved 80.9% lower net GPU energy/summary (-80.9%) (13.28 J vs 69.71 J), 5.33x throughput (24.7 -> 131.9 tok/s), NVML peak VRAM +17.1% (3688 -> 4320 MiB), while retaining 97.2% of baseline ROUGE-L (0.1938 vs 0.1993) and faithfulness 0.7702. Scope: GPU-only telemetry.

- **Pareto-Optimal Configs:** `distilbart_xsum`, `qwen05b_gguf`, `gguf_q4km`
- **Quality Floor:** ROUGE-L >= `0.1700`, Faithfulness >= `0.70`, Repetition <= `5.0%`, Empty <= `0.0%`

## Multi-Config Comparison Summary

*Sign convention: negative `%` = reduction; positive `%` = increase.*

| Config | Strategy | Duration (s) | Avg Power (W) | Net Energy / Run (J) | Net J / Summary | Energy Δ vs Base | Decode (tok/s) | NVML Peak VRAM (MiB) | ROUGE-1 | ROUGE-2 | ROUGE-L | Faithfulness | Quality Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fp16_baseline` | Baseline (PyTorch FP16, bs=1) | 49.00 | 45.55 | 2091.19 | 69.71 | +0.00% | 24.74 | 3688 | 0.2829 | 0.0503 | 0.1993 | 0.7813 | **PASS** |
| `fp16_batched` | Batched FP16 + SDPA (bs=8) | 9.10 | 45.48 | 398.50 | 13.28 | -80.94% | 131.94 | 4320 | 0.2806 | 0.0497 | 0.1938 | 0.7702 | **SWEET SPOT · PASS** |
| `gguf_q4km` | Native CUDA GGUF Q4_K_M (1.5B) | 10.67 | 62.34 | 647.89 | 21.60 | -69.02% | 146.51 | 1613 | 0.2664 | 0.0396 | 0.1769 | 0.8786 | PARETO · PASS |
| `qwen05b_gguf` | Small General LLM GGUF (0.5B) | 5.22 | 47.51 | 239.51 | 7.98 | -88.55% | 293.98 | 989 | 0.2328 | 0.0301 | 0.1541 | 0.8911 | FAIL: ROUGE-L 0.1541 < floor 0.1700 |
| `distilbart_xsum` | Task-Specialized DistilBART (306M) | 5.10 | 27.00 | 114.19 | 3.81 | -94.54% | 155.62 | 1336 | 0.4498 | 0.1876 | 0.3592 | 0.5289 | FAIL: Faithfulness 0.5289 < 0.70 |

## Pairwise Details vs `fp16_baseline`

### `fp16_batched` vs `fp16_baseline`

> GPU net energy per summary under fp16_batched was 80.94% lower (-80.94%; fp16_baseline 69.71±0.42 J vs fp16_batched 13.28±0.52 J); net energy per generated token was 80.49% lower (-80.49%); decode speed was 433.34% faster (+433.34%); NVML peak GPU VRAM was 17.12% higher (3688 MiB -> 4320 MiB); ROUGE-L changed by -0.55 percentage points (-0.0055, paired 95% CI [-0.0134, +0.0000], Wilcoxon p=0.1088). Results are indicative only because repetition count is small (fp16_baseline n=2, fp16_batched n=2; < 5). Scope: GPU-only telemetry.

| Metric | Baseline | Candidate | % Change | Welch p |
|---|---|---|---|---|
| Energy / Summary (Net) | 69.71 ± 0.42 (n=2) | 13.28 ± 0.52 (n=2) | -80.94% | 0.0001 |
| Energy / Summary (Gross) | 74.48 ± 1.89 (n=2) | 13.80 ± 0.66 (n=2) | -81.47% | 0.0064 |
| Energy / Output Token (Net) | 1.7283 ± 0.0104 (n=2) | 0.3371 ± 0.0132 (n=2) | -80.49% | 0.0001 |
| Mean GPU Power | 45.55 ± 0.59 (n=2) | 45.48 ± 4.38 (n=2) | -0.16% | 0.9854 |
| Total Benchmark Window | 49.00 ± 0.66 (n=2) | 9.10 ± 1.28 (n=2) | -81.44% | 0.0030 |
| Decode Speed | 24.7386 ± 0.3345 (n=2) | 131.9404 ± 18.5205 (n=2) | +433.34% | 0.0773 |
| Peak Device VRAM Used (NVML) | 3688.50 ± 0.28 (n=2) | 4319.95 ± 229.61 (n=2) | +17.12% | 0.1602 |
| ROUGE-L F1 | 0.1993 ± 0.0000 (n=2) | 0.1938 ± 0.0000 (n=2) | -2.76% | 0.0000 |
| Faithfulness Proxy (Source Overlap) | 0.7813 ± 0.0000 (n=2) | 0.7702 ± 0.0000 (n=2) | -1.42% | 0.0000 |

### `gguf_q4km` vs `fp16_baseline`

> GPU net energy per summary under gguf_q4km was 69.02% lower (-69.02%; fp16_baseline 69.71±0.42 J vs gguf_q4km 21.60±1.05 J); net energy per generated token was 69.94% lower (-69.94%); decode speed was 492.25% faster (+492.25%); NVML peak GPU VRAM was 56.28% lower (3688 MiB -> 1613 MiB); ROUGE-L changed by -2.23 percentage points (-0.0223, paired 95% CI [-0.0471, -0.0011], Wilcoxon p=0.0694). Results are indicative only because repetition count is small (fp16_baseline n=2, gguf_q4km n=2; < 5). Scope: GPU-only telemetry.

| Metric | Baseline | Candidate | % Change | Welch p |
|---|---|---|---|---|
| Energy / Summary (Net) | 69.71 ± 0.42 (n=2) | 21.60 ± 1.05 (n=2) | -69.02% | 0.0032 |
| Energy / Summary (Gross) | 74.48 ± 1.89 (n=2) | 22.28 ± 0.91 (n=2) | -70.08% | 0.0043 |
| Energy / Output Token (Net) | 1.7283 ± 0.0104 (n=2) | 0.5196 ± 0.0253 (n=2) | -69.94% | 0.0028 |
| Mean GPU Power | 45.55 ± 0.59 (n=2) | 62.34 ± 2.68 (n=2) | +36.87% | 0.0606 |
| Total Benchmark Window | 49.00 ± 0.66 (n=2) | 10.67 ± 0.03 (n=2) | -78.23% | 0.0077 |
| Decode Speed | 24.7386 ± 0.3345 (n=2) | 146.5144 ± 0.2096 (n=2) | +492.25% | 0.0000 |
| Peak Device VRAM Used (NVML) | 3688.50 ± 0.28 (n=2) | 1612.54 ± 229.61 (n=2) | -56.28% | 0.0497 |
| ROUGE-L F1 | 0.1993 ± 0.0000 (n=2) | 0.1769 ± 0.0000 (n=2) | -11.20% | 0.0000 |
| Faithfulness Proxy (Source Overlap) | 0.7813 ± 0.0000 (n=2) | 0.8786 ± 0.0000 (n=2) | +12.44% | 0.0000 |

### `qwen05b_gguf` vs `fp16_baseline`

> GPU net energy per summary under qwen05b_gguf was 88.55% lower (-88.55%; fp16_baseline 69.71±0.42 J vs qwen05b_gguf 7.98±0.05 J); net energy per generated token was 88.31% lower (-88.31%); decode speed was 1088.36% faster (+1088.36%); NVML peak GPU VRAM was 73.20% lower (3688 MiB -> 989 MiB); ROUGE-L changed by -4.51 percentage points (-0.0451, paired 95% CI [-0.0771, -0.0133], Wilcoxon p=0.0128). Results are indicative only because repetition count is small (fp16_baseline n=2, qwen05b_gguf n=2; < 5). Scope: GPU-only telemetry.

| Metric | Baseline | Candidate | % Change | Welch p |
|---|---|---|---|---|
| Energy / Summary (Net) | 69.71 ± 0.42 (n=2) | 7.98 ± 0.05 (n=2) | -88.55% | 0.0027 |
| Energy / Summary (Gross) | 74.48 ± 1.89 (n=2) | 8.31 ± 0.13 (n=2) | -88.84% | 0.0124 |
| Energy / Output Token (Net) | 1.7283 ± 0.0104 (n=2) | 0.2019 ± 0.0012 (n=2) | -88.31% | 0.0027 |
| Mean GPU Power | 45.55 ± 0.59 (n=2) | 47.51 ± 0.94 (n=2) | +4.30% | 0.1526 |
| Total Benchmark Window | 49.00 ± 0.66 (n=2) | 5.22 ± 0.01 (n=2) | -89.35% | 0.0068 |
| Decode Speed | 24.7386 ± 0.3345 (n=2) | 293.9833 ± 8.2431 (n=2) | +1088.36% | 0.0136 |
| Peak Device VRAM Used (NVML) | 3688.50 ± 0.28 (n=2) | 988.54 ± 229.61 (n=2) | -73.20% | 0.0382 |
| ROUGE-L F1 | 0.1993 ± 0.0000 (n=2) | 0.1541 ± 0.0000 (n=2) | -22.65% | 0.0000 |
| Faithfulness Proxy (Source Overlap) | 0.7813 ± 0.0000 (n=2) | 0.8911 ± 0.0000 (n=2) | +14.05% | 0.0000 |

### `distilbart_xsum` vs `fp16_baseline`

> GPU net energy per summary under distilbart_xsum was 94.54% lower (-94.54%; fp16_baseline 69.71±0.42 J vs distilbart_xsum 3.81±0.90 J); net energy per generated token was 91.37% lower (-91.37%); decode speed was 529.05% faster (+529.05%); NVML peak GPU VRAM was 63.78% lower (3688 MiB -> 1336 MiB); ROUGE-L changed by +16.00 percentage points (+0.1600, paired 95% CI [+0.1067, +0.2155], Wilcoxon p=0.0000). Results are indicative only because repetition count is small (fp16_baseline n=2, distilbart_xsum n=2; < 5). Scope: GPU-only telemetry.

| Metric | Baseline | Candidate | % Change | Welch p |
|---|---|---|---|---|
| Energy / Summary (Net) | 69.71 ± 0.42 (n=2) | 3.81 ± 0.90 (n=2) | -94.54% | 0.0012 |
| Energy / Summary (Gross) | 74.48 ± 1.89 (n=2) | 4.45 ± 0.30 (n=2) | -94.02% | 0.0102 |
| Energy / Output Token (Net) | 1.7283 ± 0.0104 (n=2) | 0.1491 ± 0.0354 (n=2) | -91.37% | 0.0054 |
| Mean GPU Power | 45.55 ± 0.59 (n=2) | 27.00 ± 7.51 (n=2) | -40.73% | 0.1756 |
| Total Benchmark Window | 49.00 ± 0.66 (n=2) | 5.10 ± 1.10 (n=2) | -89.59% | 0.0014 |
| Decode Speed | 24.7386 ± 0.3345 (n=2) | 155.6182 ± 33.5690 (n=2) | +529.05% | 0.1142 |
| Peak Device VRAM Used (NVML) | 3688.50 ± 0.28 (n=2) | 1335.95 ± 229.61 (n=2) | -63.78% | 0.0439 |
| ROUGE-L F1 | 0.1993 ± 0.0000 (n=2) | 0.3592 ± 0.0000 (n=2) | +80.28% | 0.0000 |
| Faithfulness Proxy (Source Overlap) | 0.7813 ± 0.0000 (n=2) | 0.5289 ± 0.0000 (n=2) | -32.31% | 0.0000 |

## NVML Energy Counter vs 100 ms Trapezoid Cross-Check

| Config | Rep | Primary Method | Counter (J) | Trapezoid (J) | Discrepancy (%) |
|---|---|---|---|---|---|
| `fp16_baseline` | 2 | trapezoid_fallback_counter_implausible | 4689.20 | 2194.52 | -53.20% |
| `fp16_baseline` | 1 | trapezoid_fallback_counter_implausible | 4829.72 | 2274.56 | -52.90% |
| `fp16_batched` | 2 | trapezoid_fallback_counter_implausible | 1035.63 | 427.99 | -58.67% |
| `fp16_batched` | 1 | trapezoid_fallback_counter_implausible | 862.16 | 400.10 | -53.59% |
| `gguf_q4km` | 2 | trapezoid_fallback_counter_implausible | 1203.64 | 649.15 | -46.07% |
| `gguf_q4km` | 1 | trapezoid_fallback_counter_implausible | 1238.65 | 687.92 | -44.46% |
| `qwen05b_gguf` | 2 | trapezoid_fallback_counter_implausible | 531.54 | 252.03 | -52.59% |
| `qwen05b_gguf` | 1 | trapezoid_fallback_counter_implausible | 555.83 | 246.70 | -55.62% |
| `distilbart_xsum` | 2 | trapezoid_fallback_counter_implausible | 460.14 | 127.22 | -72.35% |
| `distilbart_xsum` | 1 | trapezoid_fallback_counter_implausible | 464.70 | 139.92 | -69.89% |

## Recorded Warnings

- **[WARN] POWER_MODE_BALANCED** (`fp16_batched` rep 2): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`fp16_batched` rep 2): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`fp16_batched` rep 2): NVML hardware counter is implausible (idle baseline counter implied 248.1 W (> 1.05x enforced 100 W limit); crosscheck divergence 142.0% vs 100ms trapezoid (1035.6 J vs 428.0 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`fp16_batched` rep 2): NVML hardware counter is implausible (idle baseline counter implied 248.1 W (> 1.05x enforced 100 W limit); crosscheck divergence 142.0% vs 100ms trapezoid (1035.6 J vs 428.0 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`fp16_batched` rep 2): Timed window was 10.0 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`fp16_batched` rep 2): NVML counter (1035.63 J) and 100 ms trapezoid integral (427.99 J) differ by -58.7% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`distilbart_xsum` rep 2): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`distilbart_xsum` rep 2): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`distilbart_xsum` rep 2): NVML hardware counter is implausible (idle baseline counter implied 190.1 W (> 1.05x enforced 98 W limit); crosscheck divergence 261.7% vs 100ms trapezoid (460.1 J vs 127.2 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`distilbart_xsum` rep 2): NVML hardware counter is implausible (idle baseline counter implied 190.1 W (> 1.05x enforced 98 W limit); crosscheck divergence 261.7% vs 100ms trapezoid (460.1 J vs 127.2 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`distilbart_xsum` rep 2): Timed window was 5.9 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`distilbart_xsum` rep 2): NVML counter (460.14 J) and 100 ms trapezoid integral (127.22 J) differ by -72.4% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`fp16_baseline` rep 2): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`fp16_baseline` rep 2): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`fp16_baseline` rep 2): NVML hardware counter is implausible (idle baseline counter implied 216.3 W (> 1.05x enforced 100 W limit); crosscheck divergence 113.7% vs 100ms trapezoid (4689.2 J vs 2194.5 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`fp16_baseline` rep 2): NVML hardware counter is implausible (idle baseline counter implied 216.3 W (> 1.05x enforced 100 W limit); crosscheck divergence 113.7% vs 100ms trapezoid (4689.2 J vs 2194.5 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`fp16_baseline` rep 2): NVML counter (4689.20 J) and 100 ms trapezoid integral (2194.52 J) differ by -53.2% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`gguf_q4km` rep 2): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`gguf_q4km` rep 2): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`gguf_q4km` rep 2): NVML hardware counter is implausible (benchmark counter implied 112.6 W (> 1.05x enforced 101 W limit); idle baseline counter implied 255.6 W (> 1.05x enforced 101 W limit); crosscheck divergence 85.4% vs 100ms trapezoid (1203.6 J vs 649.2 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`gguf_q4km` rep 2): NVML hardware counter is implausible (benchmark counter implied 112.6 W (> 1.05x enforced 101 W limit); idle baseline counter implied 255.6 W (> 1.05x enforced 101 W limit); crosscheck divergence 85.4% vs 100ms trapezoid (1203.6 J vs 649.2 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`gguf_q4km` rep 2): Timed window was 10.7 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`gguf_q4km` rep 2): NVML counter (1203.64 J) and 100 ms trapezoid integral (649.15 J) differ by -46.1% (exceeds 15% threshold).
- **[WARN] THERMAL_OR_POWER_THROTTLE** (`gguf_q4km` rep 2): Observed 22 NVML throttle sample(s): ['SwPowerCap'].
- **[WARN] POWER_MODE_BALANCED** (`qwen05b_gguf` rep 2): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`qwen05b_gguf` rep 2): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`qwen05b_gguf` rep 2): NVML hardware counter is implausible (benchmark counter implied 102.0 W (> 1.05x enforced 95 W limit); idle baseline counter implied 205.3 W (> 1.05x enforced 95 W limit); crosscheck divergence 110.9% vs 100ms trapezoid (531.5 J vs 252.0 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`qwen05b_gguf` rep 2): NVML hardware counter is implausible (benchmark counter implied 102.0 W (> 1.05x enforced 95 W limit); idle baseline counter implied 205.3 W (> 1.05x enforced 95 W limit); crosscheck divergence 110.9% vs 100ms trapezoid (531.5 J vs 252.0 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`qwen05b_gguf` rep 2): Timed window was 5.2 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`qwen05b_gguf` rep 2): NVML counter (531.54 J) and 100 ms trapezoid integral (252.03 J) differ by -52.6% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`fp16_baseline` rep 1): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`fp16_baseline` rep 1): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`fp16_baseline` rep 1): NVML hardware counter is implausible (benchmark counter implied 97.6 W (> 1.05x enforced 93 W limit); crosscheck divergence 112.3% vs 100ms trapezoid (4829.7 J vs 2274.6 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`fp16_baseline` rep 1): NVML hardware counter is implausible (benchmark counter implied 97.6 W (> 1.05x enforced 93 W limit); crosscheck divergence 112.3% vs 100ms trapezoid (4829.7 J vs 2274.6 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`fp16_baseline` rep 1): NVML counter (4829.72 J) and 100 ms trapezoid integral (2274.56 J) differ by -52.9% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`distilbart_xsum` rep 1): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`distilbart_xsum` rep 1): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`distilbart_xsum` rep 1): NVML hardware counter is implausible (benchmark counter implied 107.4 W (> 1.05x enforced 100 W limit); idle baseline counter implied 247.0 W (> 1.05x enforced 100 W limit); crosscheck divergence 232.1% vs 100ms trapezoid (464.7 J vs 139.9 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`distilbart_xsum` rep 1): NVML hardware counter is implausible (benchmark counter implied 107.4 W (> 1.05x enforced 100 W limit); idle baseline counter implied 247.0 W (> 1.05x enforced 100 W limit); crosscheck divergence 232.1% vs 100ms trapezoid (464.7 J vs 139.9 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`distilbart_xsum` rep 1): Timed window was 4.3 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`distilbart_xsum` rep 1): NVML counter (464.70 J) and 100 ms trapezoid integral (139.92 J) differ by -69.9% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`gguf_q4km` rep 1): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`gguf_q4km` rep 1): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`gguf_q4km` rep 1): NVML hardware counter is implausible (benchmark counter implied 116.3 W (> 1.05x enforced 101 W limit); idle baseline counter implied 234.9 W (> 1.05x enforced 101 W limit); crosscheck divergence 80.1% vs 100ms trapezoid (1238.7 J vs 687.9 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`gguf_q4km` rep 1): NVML hardware counter is implausible (benchmark counter implied 116.3 W (> 1.05x enforced 101 W limit); idle baseline counter implied 234.9 W (> 1.05x enforced 101 W limit); crosscheck divergence 80.1% vs 100ms trapezoid (1238.7 J vs 687.9 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`gguf_q4km` rep 1): Timed window was 10.6 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`gguf_q4km` rep 1): NVML counter (1238.65 J) and 100 ms trapezoid integral (687.92 J) differ by -44.5% (exceeds 15% threshold).
- **[WARN] THERMAL_OR_POWER_THROTTLE** (`gguf_q4km` rep 1): Observed 12 NVML throttle sample(s): ['SwPowerCap'].
- **[WARN] POWER_MODE_BALANCED** (`fp16_batched` rep 1): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`fp16_batched` rep 1): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`fp16_batched` rep 1): NVML hardware counter is implausible (benchmark counter implied 105.2 W (> 1.05x enforced 94 W limit); idle baseline counter implied 255.1 W (> 1.05x enforced 94 W limit); crosscheck divergence 115.5% vs 100ms trapezoid (862.2 J vs 400.1 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`fp16_batched` rep 1): NVML hardware counter is implausible (benchmark counter implied 105.2 W (> 1.05x enforced 94 W limit); idle baseline counter implied 255.1 W (> 1.05x enforced 94 W limit); crosscheck divergence 115.5% vs 100ms trapezoid (862.2 J vs 400.1 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`fp16_batched` rep 1): Timed window was 8.2 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`fp16_batched` rep 1): NVML counter (862.16 J) and 100 ms trapezoid integral (400.10 J) differ by -53.6% (exceeds 15% threshold).
- **[WARN] POWER_MODE_BALANCED** (`qwen05b_gguf` rep 1): Windows power scheme is Balanced; switch to Best Performance for final runs.
- **[INFO] PILOT_RUN** (`qwen05b_gguf` rep 1): Pilot run (n <= 30 or reps < 5): labelled pilot, not final.
- **[WARN] COUNTER_IMPLAUSIBLE_CROSSCHECK_DIVERGENCE** (`qwen05b_gguf` rep 1): NVML hardware counter is implausible (benchmark counter implied 106.4 W (> 1.05x enforced 101 W limit); idle baseline counter implied 253.7 W (> 1.05x enforced 101 W limit); crosscheck divergence 125.3% vs 100ms trapezoid (555.8 J vs 246.7 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] COUNTER_IMPLAUSIBLE_EXCEEDS_TDP** (`qwen05b_gguf` rep 1): NVML hardware counter is implausible (benchmark counter implied 106.4 W (> 1.05x enforced 101 W limit); idle baseline counter implied 253.7 W (> 1.05x enforced 101 W limit); crosscheck divergence 125.3% vs 100ms trapezoid (555.8 J vs 246.7 J, > 25%)); falling back to trapezoid integration while preserving raw counter reading.
- **[WARN] SHORT_WINDOW** (`qwen05b_gguf` rep 1): Timed window was 5.2 s (< 30 s); NVML readings are ~1 s averaged and short runs have higher uncertainty.
- **[WARN] ENERGY_CROSSCHECK_GAP** (`qwen05b_gguf` rep 1): NVML counter (555.83 J) and 100 ms trapezoid integral (246.70 J) differ by -55.6% (exceeds 15% threshold).
