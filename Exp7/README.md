# Experiment 7: GPU Profiling and Utilization

End-to-end profiling and optimization of a multi-batch PyTorch CUDA pipeline (200 batches × 67.1 MB) using `torch.profiler`, `nvidia-smi`, **pinned host memory**, **two CUDA streams**, and **double buffering**.

| Field | Details |
| :--- | :--- |
| **Course** | Parallel Computing and GPU Programming (PGC) Lab |
| **Stack** | Python 3.14.10 · PyTorch (CUDA) · `torch.profiler` · `nvidia-smi` |
| **Hardware** | Windows, NVIDIA GeForce RTX 5060 Ti (16,311 MiB, 36 SMs, CC 12.0, driver 616.92 WDDM) |
| **Workload** | 200 batches (`16,384 × 1,024` floats = 67.1 MB each), `reps = 3`, 10 profiled batches |
| **Run Date** | 28 November 2026 (09:05–09:28) |
| **Source** | Adapted and reformatted from [`prathameshkeedigi/Parallel-Computing-and-GPU-programming-`](https://github.com/prathameshkeedigi/Parallel-Computing-and-GPU-programming-) (original traces, logs & evidence preserved verbatim) |

---

## Quick Summary

- **Total Runtime (200 batches):** **3.934 s → 1.949 s** (**2.02× speedup**; throughput **50.8 → 102.6 batches/s**).
- **Correctness:** Checksum identical in both versions (**`4.198830e+09`**).
- **Utilization & Overlap:**
  - Analyzer kernel busy / window: **47.1% → 87.3%**
  - `nvidia-smi` GPU-Util avg. (timed run): **72.7% → 100%**
  - Idle gaps > 50 µs: **9 (88.11 ms) → 0**
  - Copy/kernel overlap: **0.00 ms → 39.45 ms** (~79% of copy time hidden)
- **Copy Speed (67.1 MB/batch):** Pageable **9.64 ms (6.96 GB/s)** → Pinned **4.98 ms (13.47 GB/s)** (**1.94× faster**).
- **Kernel Classification (RTX 5060 Ti ridge point = 52.9 FLOP/byte):** GEMM (**248.2 FLOP/byte**) is **compute-bound**; `relu`, `mul`, `add` (**0.125**) and `sum` (**0.25**) are **memory-bound**.

---

## Contents

- [Pipeline Concept: Serial vs. Overlapped](#pipeline-concept-serial-vs-overlapped)
- [Aim & Objectives](#aim--objectives)
- [Core Concepts & Workload](#core-concepts--workload)
- [Environment & Manual Differences](#environment--manual-differences)
- [Execution Runs & Screenshots](#execution-runs--screenshots)
- [Consolidated Results & Kernel Classification](#consolidated-results--kernel-classification)
- [Graphs & Visual Analysis](#graphs--visual-analysis)
- [Bottlenecks, Observations & Limitations](#bottlenecks-observations--limitations)
- [Viva Q&A](#viva-qa)
- [Folder Layout & How to Reproduce](#folder-layout--how-to-reproduce)

---

## Pipeline Concept: Serial vs. Overlapped

```text
BASELINE (pageable memory, 1 stream, blocking copies)
  copy engine : [ copy b0 ]                 [ copy b1 ]                 [ copy b2 ]
  compute     :            [ kernels b0 ]              [ kernels b1 ]              ...

OPTIMIZED (pinned memory, 2 streams, double buffering)
  copy stream : [ copy b0 ][ copy b1 ]   [ copy b2 ]   [ copy b3 ]
  compute     :            [ kernels b0 ][ kernels b1 ][ kernels b2 ][ ...
```

Baseline spends significant time waiting for pageable H2D copies and blocking `.cpu()` calls. Splitting copies and kernels onto separate streams with two alternating device buffers hides the transfer of batch `i+1` behind the compute of batch `i`.

---

## Aim & Objectives

**Aim:** Profile a GPU workload to locate idle time and transfer bottlenecks, then boost GPU utilization by overlapping data movement with computation.

1. Capture a GPU execution timeline and measure idle gaps and H2D/D2H transfers.
2. Classify kernels as compute-bound or memory-bound using arithmetic intensity (AI).
3. Apply pinned memory, dual CUDA streams, and double buffering.
4. Quantify utilization and runtime improvements without changing numerical outputs.

---

## Core Concepts & Workload

### Key Mechanisms
- **Pageable vs. Pinned Memory:** Pageable RAM requires an extra hidden copy into a staging buffer; pinned (`pin_memory()`) memory is read directly by the GPU DMA engine and enables `non_blocking=True` async transfers.
- **Streams & Events:** `copy_stream` performs H2D copies; `compute_stream` runs kernels + small D2H copy. Events `copied[k]` (buffer ready to read) and `freed[k]` (buffer safe to overwrite) prevent data races.
- **Arithmetic Intensity & Ridge Point:**
  - $\text{AI} = \text{FLOPs} / \text{bytes moved}$
  - $\text{Ridge point} = 23{,}700\text{ GFLOP/s} / 448\text{ GB/s} = 52.9\text{ FLOP/byte}$ (spec values for RTX 5060 Ti).

### Per-Batch Computation (`compute()` in [`src/gpu_workload.py`](src/gpu_workload.py))

```python
y = x                          # 16384 × 1024 floats (67.1 MB)
for _ in range(3):             # reps = 3
    y = y @ w                  # GEMM (compute-bound)
    y = torch.relu(y)          # element-wise (memory-bound)
    y = y.mul_(0.5).add_(1.0)  # two element-wise kernels (memory-bound)
return y.sum(dim=1)            # reduction (memory-bound)
```

Each batch launches **13 kernels** (3 × 4 + 1) → **130 kernels** across the 10 profiled batches.

---

## Environment & Manual Differences

| Property | Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5060 Ti (16,311 MiB, 36 SMs, CC 12.0) |
| Driver / Mode | 616.92 (WDDM), CUDA 13.4 (same PC/session as Exp6) |
| Python | 3.14.10 (64-bit) |
| PyTorch Version / CPU | Not captured |
| Profiler | `torch.profiler` (Chrome trace JSON) + `nvidia-smi -lms 100` |
| Lab Working Folder | `C:\Users\PowerX\Documents\Experiment7_GPU_Profiling` |

**Deviations from Manual:** Ran on RTX 5060 Ti; Perfetto UI screenshots were not captured (Fig. 1 plots the exact trace JSON directly); `torch.cuda.is_available()` printout and PyTorch version not captured; optional `--reps 1`/`--reps 8` runs omitted; `analyze_trace.py` also recognizes `matmul` in kernel names and counts only positive gaps.

---

## Execution Runs & Screenshots

1. Installed Python 3.14.10 and ran `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100` in a second terminal (`smi_baseline.csv`: 266 samples, `smi_optimized.csv`: 194 samples).
   ![Python installed](Screenshots/01_python_3_14_10_installed.png)
   ![nvidia-smi logging](Screenshots/02_nvidia_smi_utilization_logging.png)
2. **Baseline (`python gpu_workload.py --mode baseline --profile`):** 3.934 s, 50.8 batches/s, pageable H2D copies took 96.400 ms (51.49% of CUDA time).
   ![Baseline run](Screenshots/03_baseline_run_and_profiler_table.png)
3. **Baseline trace analysis:** 192.53 ms window, 90.77 ms kernel busy (47.1%), 0.00 ms overlap, 9 idle gaps (88.11 ms).
   ![Analyze baseline](Screenshots/04_analyze_trace_baseline.png)
4. **Optimized (`python gpu_workload.py --mode optimized --profile`):** 1.949 s, 102.6 batches/s, identical checksum `4.198830e+09`, pinned H2D copies dropped to 49.808 ms.
   ![Optimized run](Screenshots/05_optimized_run_and_profiler_table.png)
5. **Side-by-side comparison:** Window dropped **192.53 → 105.07 ms**, utilization **47.1% → 87.3%**, overlap **0 → 39.45 ms**, idle gaps **9 → 0**.
   ![Analyze both traces](Screenshots/06_analyze_trace_baseline_and_optimized.png)
   ![Comparison summary](Screenshots/07_comparison_summary_and_output_files.png)

---

## Consolidated Results & Kernel Classification

### Pipeline Comparison ([`Results/run_results.csv`](Results/run_results.csv), [`Results/analyzer_results.csv`](Results/analyzer_results.csv))

| Metric | Baseline | Optimized | Change / Speedup |
| :--- | :---: | :---: | :--- |
| Total time (200 batches) | **3.934 s** | **1.949 s** | **2.02× faster** |
| Time per batch | 19.67 ms | 9.74 ms | −9.93 ms |
| Throughput | 50.8 batches/s | 102.6 batches/s | +102% |
| `nvidia-smi` GPU-Util avg. (timed block ≥ 40%) | **72.7%** | **100%** | +27.3 pts |
| Kernel busy / window (analyzer, 10 batches) | **47.1%** | **87.3%** | +40.2 pts |
| Idle gaps > 50 µs | 9 (88.11 ms) | **0 (0 ms)** | Removed |
| Copy/kernel overlap | 0.00 ms | **39.45 ms** | ~79% copy hidden |
| H2D copy (per 67.1 MB batch) | Pageable: 9.64 ms (6.96 GB/s) | Pinned: 4.98 ms (13.47 GB/s) | **1.94× faster** |
| Checksum | `4.198830e+09` | `4.198830e+09` | Identical |

### Kernel Times (10 Profiled Batches, [`Results/kernel_times.csv`](Results/kernel_times.csv))

| Kernel | Op | Calls | Baseline (ms) | Optimized (ms) | Bound |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cutlass_80_simt_sgemm_128x128` | `y @ w` | 30 | 58.86 | 59.27 | Compute |
| `CUDAFunctorOnSelf_add` | `add_(1.0)` | 30 | 10.45 | 10.65 | Memory |
| `MulFunctor` | `mul_(0.5)` | 30 | 10.31 | 10.43 | Memory |
| `launch_clamp_scalar` | `relu` | 30 | 9.78 | 9.97 | Memory |
| `reduce_kernel ... sum_functor` | `sum(dim=1)` | 10 | 1.37 | 1.37 | Memory |
| **Total** | | **130** | **90.77** | **91.68** | — |

### Arithmetic Intensity Check ([`Results/kernel_classification.csv`](Results/kernel_classification.csv))

| Kernel | FLOPs/Call | Bytes/Call | AI (FLOP/B) | Achieved (Baseline) | % of Spec Peak | Class |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| GEMM | 34.36 G | 138.4 MB | **248.2** | 17,513 GFLOPS | 74% of 23.7 TFLOP/s | **Compute-bound** |
| `add` | 16.8 M | 134.2 MB | **0.125** | 385 GB/s | 86% of 448 GB/s | **Memory-bound** |
| `mul` | 16.8 M | 134.2 MB | **0.125** | 391 GB/s | 87% of 448 GB/s | **Memory-bound** |
| `relu` | 16.8 M | 134.2 MB | **0.125** | 412 GB/s | 92% of 448 GB/s | **Memory-bound** |
| `sum` | 16.8 M | 67.2 MB | **0.250** | 490 GB/s | >100% (L2 cache hit) | **Memory-bound** |

---

## Graphs & Visual Analysis

Generated directly from `Results/raw/` traces and logs by [`Script/generate_graphs.py`](Script/generate_graphs.py).

### 1. Execution Timelines (Before vs. After)
![Timeline before and after](Graphs/01_timeline_before_after.png)
Orange bars are H2D copies, blue bars are kernels. Baseline alternates copy and compute; optimized overlaps pinned copies directly underneath active kernels, shrinking the 10-batch window from **192.5 ms → 105.1 ms**.

### 2. Total Time & Throughput
![Total time and throughput](Graphs/02_total_time_and_throughput.png)
Total runtime halves (**3.934 s → 1.949 s**, **2.02×**) while throughput doubles (**50.8 → 102.6 batches/s**).

### 3. GPU Utilization (Analyzer vs. `nvidia-smi`)
![GPU utilization](Graphs/03_gpu_utilization.png)
Analyzer utilization jumps **47.1% → 87.3%**; `nvidia-smi` reports **72.7% → 100%** (higher because it counts a sample interval as busy if *any* kernel executed during it).

### 4. `nvidia-smi` Utilization Over Time
![nvidia-smi over time](Graphs/04_nvidia_smi_utilization_over_time.png)
Raw 100 ms samples aligned at run start (`1 s`): baseline hovers around 75–80% for ~3.7 s; optimized stays pinned at 100% for ~1.9 s.

### 5. Profiled Window Breakdown
![Profiled window breakdown](Graphs/05_profiled_window_breakdown.png)
Kernel work is essentially unchanged (~91 ms); gains come strictly from hiding **39.45 ms** of the 49.88 ms pinned copy time behind compute.

### 6. Arithmetic Intensity Classification
![Arithmetic intensity](Graphs/06_kernel_classification_arithmetic_intensity.png)
Log-scale comparison vs. the **52.9 FLOP/byte** ridge point: GEMM (~248) is ~2,000× more compute-intensive than element-wise ops (0.125).

### 7. Pageable vs. Pinned Copy Time
![Pageable vs pinned](Graphs/07_pageable_vs_pinned_copy.png)
Eliminating the staging buffer copy speeds up H2D transfer from **9.64 ms (6.96 GB/s)** to **4.98 ms (13.47 GB/s)**.

---

## Bottlenecks, Observations & Limitations

| Bottleneck | Fix | Outcome |
| :--- | :--- | :--- |
| Pageable host memory (9.64 ms/batch, 51.5% of CUDA time) | `pin_memory()` | 4.98 ms/batch (**1.94×**) |
| Serial copy + compute (0 ms overlap, 9 gaps) | 2 CUDA streams + double buffer | 39.45 ms overlap, **0 gaps** |
| Blocking `.cpu()` per batch | Async copy to pinned host output + single end sync | Total time 3.934 → **1.949 s** |
| 3 separate memory-bound ops (`relu`, `mul`, `add`: 33.6% kernel time) | Not fixed (future work: kernel fusion / `torch.compile`) | Noted |

**Additional Notes:**
- Theoretical pipeline floor is `max(4.98 ms, 9.17 ms) = 9.17 ms/batch` (~2.15× speedup); measured **2.02×** (9.74 ms/batch) is close, with remaining gap from uncovered first-batch copy and launch/WDDM overhead.
- `sum` achieved 490 GB/s (> 448 GB/s DRAM spec) likely due to L2 cache hits immediately after `add_`.
- **Limitations:** Perfetto UI screenshots not captured; PyTorch version not recorded; single run per mode; Windows WDDM driver mode; spec-sheet peaks used.

---

## Viva Q&A

| # | Question | Short Answer |
| :-: | :--- | :--- |
| 1 | Why can `nvidia-smi` report 100% when the GPU isn't fully efficient? | It marks a sample busy if *any* kernel ran inside it, masking micro-gaps and low SM occupancy (here trace busy was 87.3%, GEMM hit 74% of peak). |
| 2 | Why is pinned memory faster? | DMA engine reads pinned memory directly without staging through a hidden buffer; also enables async copies. |
| 3 | Why two streams and two device buffers? | Single stream serializes ops; double buffering lets stream 1 fill the idle buffer while stream 2 computes on the active one. |
| 4 | Is a GEMM always compute-bound? | No — for `n × n` matrices, AI ≈ `n/6`; tiny matrices (e.g., `n=64`, AI ≈ 11) fall below the 52.9 ridge point. |
| 5 | Why didn't speedup hit the 2.15× ideal limit? | First-batch copy can't overlap (10.4 ms uncovered / 10 batches), plus launch, WDDM, and shared-bandwidth overheads. |
| 6 | Why check checksums? | Confirms async streams/events didn't introduce data races (`4.198830e+09` matched). |

---

## Folder Layout & How to Reproduce

```text
Exp7/
├── README.md
├── Graphs/        # 7 matplotlib figures
├── Results/       # CSV tables + raw/ (trace JSONs, nvidia-smi CSVs, logs)
├── Screenshots/   # 7 screenshots in execution order
├── Script/        # run_all.bat, generate_graphs.py
└── src/           # gpu_workload.py, analyze_trace.py
```

**Reproduce (Windows Command Prompt, from `Exp7/`):**

```bat
:: Terminal 2 (Ctrl+C after each run):
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv

:: Terminal 1:
python src\gpu_workload.py --mode baseline --profile
python src\analyze_trace.py trace_baseline.json
python src\gpu_workload.py --mode optimized --profile
python src\analyze_trace.py trace_baseline.json trace_optimized.json

:: Regenerate graphs:
pip install matplotlib pandas
python Script\generate_graphs.py
```

### References
1. PyTorch Docs — `torch.profiler` and CUDA semantics
2. NVIDIA *CUDA C++ Programming Guide* & *Best Practices Guide*
3. Williams, Waterman & Patterson, *Roofline Model*, CACM 52(4), 2009
4. NVIDIA `nvidia-smi` Documentation & RTX 5060 Ti Specifications
5. PGC Lab Manual — *Experiment 7: Profiling and GPU Utilization*
