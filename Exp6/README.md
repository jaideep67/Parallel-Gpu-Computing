# Experiment 6: Memory Optimization in CUDA

Global-memory coalescing analysis comparing an **uncoalesced** vs. **shared-memory coalesced** matrix transpose (`4096 × 4096`), alongside a **naive matrix multiplication** (`1024 × 1024`) timed with CUDA events.

| Field | Details |
| :--- | :--- |
| **Course** | Parallel Computing and GPU Programming (PGC) Lab |
| **Stack** | CUDA C++ 13.4 (`nvcc -O2 -arch=sm_120`), MSVC 19.52.37029 (VS 2026 Developer Prompt v18.12.0) |
| **Hardware** | Windows, NVIDIA GeForce RTX 5060 Ti (16,311 MiB, compute capability 12.0, driver 616.92) |
| **Workloads** | Transpose `4096 × 4096` (20 launches avg.) · Naive MatMul `1024 × 1024` (5 launches avg.) |
| **Run Date** | 28 November 2026 (08:47–09:00) |
| **Source** | Adapted and reformatted from [`prathameshkeedigi/Parallel-Computing-and-GPU-programming-`](https://github.com/prathameshkeedigi/Parallel-Computing-and-GPU-programming-) (original lab run & evidence preserved verbatim) |

---

## Quick Summary

- **Validation:** All three kernels (**uncoalesced transpose**, **coalesced transpose**, **naive matmul**) returned **PASS**.
- **Matrix Transpose (`4096 × 4096`, 134.2 MB moved):**
  - Uncoalesced: **0.791 ms** · **169.6 GB/s** (**38%** of 448 GB/s spec peak)
  - Coalesced (`tile[32][33]`): **0.418 ms** · **320.9 GB/s** (**72%** of peak)
  - **Speedup:** **1.89×** solely by fixing the global write access pattern.
- **Naive Matrix Multiplication (`1024 × 1024`):** **1.362 ms** · **1576.8 GFLOPS** (**6.7%** of ~23.7 TFLOP/s FP32 spec peak) — severely memory-bound.
- **Compile Fix:** Renamed `e` macro/event variables to `cudaStatus`, `startEvent`, `stopEvent` to fix a `cudaEventCreate` name-shadowing error.

---

## Contents

- [Concept: Memory Coalescing & Bank Conflicts](#concept-memory-coalescing--bank-conflicts)
- [Aim & Objectives](#aim--objectives)
- [Environment & Manual Differences](#environment--manual-differences)
- [Kernel Design & Launch Config](#kernel-design--launch-config)
- [Build & Run Output](#build--run-output)
- [Consolidated Results](#consolidated-results)
- [Graphs & Visual Analysis](#graphs--visual-analysis)
- [Observations, Limitations & Troubleshooting](#observations-limitations--troubleshooting)
- [Viva Q&A](#viva-qa)
- [Folder Layout & How to Reproduce](#folder-layout--how-to-reproduce)

---

## Concept: Memory Coalescing & Bank Conflicts

A GPU services global-memory loads/stores in wide cache-line transactions per **warp (32 threads)**. When consecutive threads access adjacent addresses (**coalesced**), hardware uses only a few transactions. Strided writes (`stride = N`) force many separate transactions (**uncoalesced**).

![Coalesced vs uncoalesced access](Graphs/01_coalesced_vs_uncoalesced_access.png)

### Key Formulas & Memory Hierarchy

| Quantity | Formula | Memory Type | Location & Role |
| :--- | :--- | :--- | :--- |
| **Transpose Bandwidth** | `(2 × N × N × 4 bytes) / time` | **Global (DRAM)** | Large, slow; holds `in`, `out`, `A`, `B`, `C` |
| **MatMul Throughput** | `(2 × N³) / time` | **Shared Memory** | On-chip per block; holds `tile[32][33]` |
| **Speedup** | `time_uncoalesced / time_coalesced` | **Registers** | Private per thread; holds `sum` & indices |

**Why `[32][33]`?** Shared memory has 32 banks. Reading down a column of a `32 × 32` float tile hits the same bank across all 32 threads (bank conflict). Adding `+1` padding shifts each row by one bank so column reads touch 32 distinct banks.

---

## Aim & Objectives

**Aim:** Measure how global-memory access patterns impact CUDA kernel performance by comparing uncoalesced vs. coalesced matrix transposes and running a naive matrix multiplication.

1. Explain memory coalescing and effective global-memory bandwidth.
2. Launch 2D CUDA kernels using `dim3` grids and blocks.
3. Use padded shared-memory tiling (`__syncthreads()`) to make global writes coalesced.
4. Measure kernel runtime with CUDA events and compute GB/s and GFLOPS.
5. Verify GPU outputs against CPU references.

---

## Environment & Manual Differences

| Property | Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5060 Ti (16,311 MiB, CC 12.0) |
| Driver / Mode | 616.92 (WDDM), CUDA 13.4 |
| CUDA Toolkit | 13.4 (`V13.4.92`) |
| Compiler / Prompt | MSVC 19.52.37029 x64, VS 2026 Developer Prompt v18.12.0 |
| Compile Command | `nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe` |
| Lab Working Folder | `C:\Users\PowerX\Documents\Experiment6_CUDA` |
| Spec Peaks (unmeasured) | 448 GB/s DRAM bandwidth · ~23.7 TFLOP/s FP32 |
| CPU Model | Not captured |

**Deviations from Manual:** Ran on RTX 5060 Ti (manual sample uses Tesla T4); `-arch=sm_120` added; macro/event variable names changed to resolve compile error; `timeTranspose` takes `bool coalesced` instead of a function pointer; `srand(1234)` added; `cudaMemset(out, 0, ...)` omitted before transpose timings (noted in limitations); single run recorded instead of 3; `+1` padding removal ablation not run.

---

## Kernel Design & Launch Config

Full source: [`src/exp6.cu`](src/exp6.cu) (5 parts: headers/macro → transpose kernels → naive matmul → timing/verification → `main`).

| Kernel | Matrix | Block (`dim3`) | Grid (`dim3`) | Total Threads |
| :--- | :---: | :---: | :---: | :---: |
| `transposeNaive` | 4096 × 4096 | 32 × 32 (1,024) | 128 × 128 (16,384) | 16,777,216 |
| `transposeCoalesced` | 4096 × 4096 | 32 × 32 (1,024) | 128 × 128 (16,384) | 16,777,216 |
| `matMulNaive` | 1024 × 1024 | 16 × 16 (256) | 64 × 64 (4,096) | 1,048,576 |

### Coalesced vs. Uncoalesced Transpose

| Aspect | Uncoalesced (`transposeNaive`) | Coalesced (`transposeCoalesced`) |
| :--- | :--- | :--- |
| Global Read | Along row (`in[y*N + x]`) — **coalesced** | Along row into `tile[ty][tx]` — **coalesced** |
| Global Write | Down column (`out[x*N + y]`, stride 4096) — **uncoalesced** | Swapped block coords along row from `tile[tx][ty]` — **coalesced** |
| Shared Memory | None | `32 × 33` floats (~4.2 KB/block) |
| Barrier | None | `__syncthreads()` before writing out |

**Verification:** Both transposes check every element exactly (`out[j*N + i] == in[i*N + j]`). Naive matmul checks 20 random elements against a `double` CPU sum (rel `10⁻³` + abs `10⁻³` tolerance).

---

## Build & Run Output

1. Initial PowerShell checks found `nvidia-smi` and `nvcc 13.4` (`cl.exe` not in PATH outside Developer Prompt).
   ![PowerShell nvidia-smi and nvcc](Screenshots/01_powershell_nvidia_smi_nvcc_version.png)
2. Opened VS 2026 Developer Prompt (`VsDevCmd.bat -arch=x64`) and verified `cl`, `nvidia-smi`.
   ![Developer prompt checks](Screenshots/02_dev_prompt_cl_check_and_nvidia_smi.png)
3. Checked `nvcc --list-gpu-arch` (confirmed `compute_120`); first compile failed on `cudaEventCreate` (line 73).
   ![nvcc arch list and first compile](Screenshots/03_nvcc_arch_list_project_folder_and_compile.png)
4. After renaming conflicting macro/event variables, compilation and execution succeeded:

```text
GPU: NVIDIA GeForce RTX 5060 Ti (compute capability 12.0)

=== PART A: MATRIX TRANSPOSE (N = 4096) ===
Uncoalesced :    0.791 ms |   169.6 GB/s | PASS
Coalesced   :    0.418 ms |   320.9 GB/s | PASS
Speedup (uncoalesced / coalesced) = 1.89x

=== PART B: NAIVE MATRIX MULTIPLICATION (N = 1024) ===
Naive matmul:    1.362 ms |  1576.8 GFLOPS | PASS
```

![Program output](Screenshots/04_exp6_output_transpose_and_matmul.png)

---

## Consolidated Results

### Observation Table ([`Results/timing_results.csv`](Results/timing_results.csv))

| Kernel | `N` | Time (ms) | Speedup | Rate | Spec Peak Share | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Transpose: uncoalesced | 4096 | **0.791** | 1.00× | **169.6 GB/s** | 38% of 448 GB/s | **PASS** |
| Transpose: coalesced | 4096 | **0.418** | **1.89×** | **320.9 GB/s** | 72% of 448 GB/s | **PASS** |
| Naive matrix multiply | 1024 | **1.362** | — | **1576.8 GFLOPS** | 6.7% of ~23.7 TFLOP/s | **PASS** |

### Hand Verification ([`Results/summary_metrics.csv`](Results/summary_metrics.csv))

| Metric | Calculation | Hand-Checked | Printed |
| :--- | :--- | :---: | :---: |
| Transpose data moved | `2 × 4096 × 4096 × 4` | 134,217,728 B (134.2 MB) | — |
| Uncoalesced BW | `134.2 MB / 0.791 ms` | 169.7 GB/s | 169.6 GB/s |
| Coalesced BW | `134.2 MB / 0.418 ms` | 321.1 GB/s | 320.9 GB/s |
| Speedup | `0.791 / 0.418` | 1.892× | 1.89× |
| MatMul FLOPs / Rate | `2 × 1024³ / 1.362 ms` | 1576.7 GFLOPS | 1576.8 GFLOPS |

---

## Graphs & Visual Analysis

Generated by [`Script/generate_graphs.py`](Script/generate_graphs.py).

### Transpose Execution Time
![Transpose execution time](Graphs/02_transpose_execution_time.png)
Moving the exact same 134.2 MB takes **0.418 ms** coalesced vs. **0.791 ms** uncoalesced (**1.89×** faster).

### Transpose Effective Bandwidth
![Transpose effective bandwidth](Graphs/03_transpose_effective_bandwidth.png)
Coalescing raises bandwidth utilization from **169.6 GB/s (38%)** to **320.9 GB/s (72%)** of the 448 GB/s spec peak.

### Naive MatMul vs. GPU Peak
![Naive matmul vs peak](Graphs/04_naive_matmul_vs_peak.png)
Each thread performs 2,048 global reads (`2 × 1024`) with no shared-memory reuse, achieving only **6.7%** of theoretical FP32 compute peak.

### Measured vs. Manual Illustrative Sample (Tesla T4)
![Measured vs manual sample](Graphs/05_measured_vs_manual_sample.png)
Both GPUs show the same qualitative pattern (coalesced clearly wins, naive matmul far below peak). RTX 5060 Ti is faster overall, and its speedup (1.89× vs. 2.57×) is smaller because its uncoalesced transpose already reaches 169.6 GB/s.

---

## Observations, Limitations & Troubleshooting

### Key Observations
- Coalesced writes via shared memory easily outweigh the extra on-chip copy and `__syncthreads()` cost (**1.89×** speedup).
- Naive matmul issues 8.59 GB of load requests in 1.362 ms (~6,307 GB/s if uncached, ~14× above DRAM peak), confirming heavy reliance on L1/L2 caches — yet remains far below compute peak.
- Uncoalesced transpose reached 38% of peak (better than worst-case 1/32), likely aided by L2 write combining (not directly profiled).

### Limitations
- Single recorded run (no variance measurement).
- Missing `cudaMemset(out, 0, ...)` before the second transpose timing means the second PASS check isn't strictly independent of the buffer filled by the first kernel.
- No `+1` padding ablation, no Nsight Compute profiling, and spec-sheet peak values used rather than measured peaks.
- Bottom of the first compile error line was clipped in Screenshot 03.

### Compile Error Encountered
The manual's `CHECK(call)` macro declared `cudaError_t e = (call);`, which shadowed `cudaEvent_t e;` inside `CHECK(cudaEventCreate(&e))`. Renaming the macro variable to `cudaStatus` and events to `startEvent`/`stopEvent` and `matrixStartEvent`/`matrixStopEvent` in [`src/exp6.cu`](src/exp6.cu) fixed compilation.

---

## Viva Q&A

| # | Question | Short Answer |
| :-: | :--- | :--- |
| 1 | What is coalesced access? | All 32 threads in a warp access contiguous addresses, served by few wide memory transactions. |
| 2 | Which access is strided in naive transpose? | The **write** `out[x*N + y]` (consecutive threads jump `N = 4096` floats). |
| 3 | Why is `__syncthreads()` required? | Threads write elements loaded by *other* threads; the barrier guarantees the full tile is loaded first. |
| 4 | What does `+1` padding prevent? | Shared-memory bank conflicts when reading down a column of the `32 × 32` tile. |
| 5 | Why time with CUDA events? | Kernel launches are asynchronous; events record GPU-side execution time. |
| 6 | Global reads per thread in naive matmul (`N=1024`)? | `2 × 1024 = 2,048` global reads per thread. |
| 7 | How does tiling help matmul? | Reusing `16 × 16` tiles in shared memory cuts global loads by roughly **16×**. |

---

## Folder Layout & How to Reproduce

```text
Exp6/
├── README.md
├── Graphs/        # 5 figures (access diagram + 4 benchmark charts)
├── Results/       # system_info.csv, timing_results.csv, summary_metrics.csv, raw/
├── Screenshots/   # 4 screenshots in execution order
├── Script/        # build_and_run.bat, generate_graphs.py
└── src/           # exp6.cu
```

**Reproduce (Windows Developer Command Prompt, from `Exp6/`):**

```bat
nvidia-smi
nvcc --version
where cl

nvcc -O2 -arch=sm_120 src\exp6.cu -o exp6.exe
exp6.exe

:: Or build and run 3 times:
Script\build_and_run.bat

:: Regenerate graphs:
pip install matplotlib pandas
python Script\generate_graphs.py
```

### References
1. NVIDIA *CUDA C++ Programming Guide* & *Best Practices Guide*
2. M. Harris, *An Efficient Matrix Transpose in CUDA C/C++*, NVIDIA Technical Blog
3. Kirk & Hwu, *Programming Massively Parallel Processors* (4th ed., 2022)
4. NVIDIA GeForce RTX 5060 Ti Specifications
5. PGC Lab Manual — *Experiment 6: Memory Optimization in CUDA*
