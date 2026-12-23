# Experiment 5: Neural Network Layers in CUDA

Implementation and evaluation of a two-layer neural network forward pass using custom CUDA kernels (`matrixMulBiasKernel`, `reluKernel`, `sigmoidKernel`) compared against a sequential C++ CPU baseline.

| Field | Details |
| :--- | :--- |
| **Course** | Parallel Computing and GPU Programming (PGC) Lab |
| **Stack** | CUDA C++ (`nvcc -O2 -arch=sm_120`), MSVC `cl.exe` (VS 2026 Developer Command Prompt v18.10.2) |
| **Hardware** | Windows, NVIDIA GeForce RTX 5060 Ti (compute capability 12.0) |
| **Network** | `256 × 128` input → Hidden `64` (ReLU) → Output `10` (Sigmoid), inference only |
| **Repeats** | 20 timed iterations (plus 1 untimed GPU warm-up) |
| **Run Date** | 19 November 2026 |
| **Source** | Adapted and reformatted from [`prathameshkeedigi/Parallel-Computing-and-GPU-programming-`](https://github.com/prathameshkeedigi/Parallel-Computing-and-GPU-programming-) (original lab run & evidence preserved verbatim) |

---

## Quick Summary

- **Correctness:** All three unit kernel tests (`matrixMulBias`, `ReLU`, `Sigmoid`) **PASSED**. GPU forward-pass outputs matched CPU outputs exactly (max absolute difference **0.000000** across all 2,560 values), and the first 10 outputs matched the lab manual reference.
- **Timing (avg. of 20 runs):** CPU **1.164160 ms** vs. GPU kernel-only **0.056790 ms** vs. GPU end-to-end **0.264380 ms**.
- **Speedup:** **20.50×** kernel-only and **4.40×** end-to-end.
- **Main Bottleneck:** Roughly **78.5%** of GPU end-to-end time (0.208 ms out of 0.264 ms) is spent on host↔device transfers, launches, and synchronization rather than kernel execution.
- **Build Fix:** Default `nvcc -O2` failed at runtime with a PTX toolchain mismatch on RTX 5060 Ti; compiling explicitly with `-arch=sm_120` resolved it.

---

## Contents

- [Overview & Architecture](#overview--architecture)
- [Aim & Objectives](#aim--objectives)
- [Core Concepts & Formulas](#core-concepts--formulas)
- [Environment & Deviations from Manual](#environment--deviations-from-manual)
- [Program Structure & Launch Config](#program-structure--launch-config)
- [Build & Run Output](#build--run-output)
- [Results & Verification](#results--verification)
- [Graphs & Visual Analysis](#graphs--visual-analysis)
- [Observations, Limitations & Troubleshooting](#observations-limitations--troubleshooting)
- [Folder Layout & How to Reproduce](#folder-layout--how-to-reproduce)

---

## Overview & Architecture

Each neural network layer performs a matrix multiplication, adds a bias vector, and applies an element-wise activation. Because every output element is independent, a GPU computes all output entries in parallel by assigning one thread per element.

```text
Input X (256 × 128)
   │  Layer 1: Z1 = X · W1 + b1   (matrixMulBiasKernel, 16×16 blocks)
   │           A1 = ReLU(Z1)      (reluKernel, in-place)
   ▼
Hidden A1 (256 × 64)
   │  Layer 2: Z2 = A1 · W2 + b2  (matrixMulBiasKernel, 16×16 blocks)
   │           Y  = Sigmoid(Z2)   (sigmoidKernel, in-place)
   ▼
Output Y (256 × 10)
```

Inputs and weights are generated deterministically using `sin`/`cos` formulas so results are identical across machines.

---

## Aim & Objectives

**Aim:** Implement and benchmark basic neural-network layers in CUDA (matrix multiply + bias, ReLU, sigmoid), execute the same forward pass on CPU and GPU, verify numerical accuracy, and compute GPU speedup.

1. Understand CUDA kernels, grids, blocks, threads, and boundary checks.
2. Implement matrix multiplication with bias, ReLU, and sigmoid kernels.
3. Manage GPU memory allocation and host↔device transfers.
4. Validate GPU results against CPU output and individual kernel tests.
5. Measure kernel-only vs. end-to-end execution times and speedups.

---

## Core Concepts & Formulas

### Layer Operations

| Operation | Formula | Thread Responsibility |
| :--- | :--- | :--- |
| **MatMul + Bias** | `C[row, col] = Σₖ A[row, k] · B[k, col] + bias[col]` | One output element (dot product of length `K`) |
| **ReLU** | `ReLU(x) = max(0, x)` | One element in-place |
| **Sigmoid** | `Sigmoid(x) = 1 / (1 + e^(−x))` | One element in-place |

### Network Dimensions & Metrics

| Constant | Value | Tensor | Shape | Metric | Formula |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `BATCH` | 256 | `X` (input) | 256 × 128 | **Kernel-only speedup** | $T_{\text{CPU}} / T_{\text{GPU kernel-only}}$ |
| `INPUT_SIZE` | 128 | `W1`, `b1` | 128 × 64, 64 | **End-to-end speedup** | $T_{\text{CPU}} / T_{\text{GPU end-to-end}}$ |
| `HIDDEN_SIZE` | 64 | Hidden `A1` | 256 × 64 | **Max abs error** | $\max_i \lvert \text{CPU}_i - \text{GPU}_i \rvert < 10^{-4}$ |
| `OUTPUT_SIZE` | 10 | `W2`, `b2`, `Y` | 64 × 10, 10, 256 × 10 | **REPEATS** | 20 |

### CUDA Terminology Recap

- **Host / Device:** CPU + system RAM vs. GPU + device DRAM.
- **Global Index:** `blockIdx.x * blockDim.x + threadIdx.x` (and `.y` for 2D grids).
- **Boundary Check:** `if (idx < count)` / `if (row < M && col < N)` prevents out-of-bounds writes when grid dimensions are rounded up to whole blocks.
- **CUDA Events:** GPU-side timestamps (`cudaEventRecord`) used to time kernels accurately because kernel launches are asynchronous.
- **Warm-up:** One untimed pass before benchmarking removes one-time initialization overhead.

---

## Environment & Deviations from Manual

### Recorded Setup (Screenshots 01–02)

| Property | Recorded Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5060 Ti (`sm_120`, compute capability 12.0) |
| Developer Prompt | Visual Studio 2026 Developer Command Prompt v18.10.2 (`-arch=amd64`) |
| Host C++ Compiler | MSVC 19.51.36260 for x64 (tools 14.51.36231) |
| Compile Command | `nvcc -O2 -arch=sm_120 neural_network.cu -o neural_network.exe` |
| Lab Working Folder | `C:\Users\user\Documents\Experiment5_CUDA` |
| Driver / CUDA Toolkit / CPU | Not captured in screenshots |

### Manual vs. Actual Run

| Item | Manual | Actual | Impact |
| :--- | :--- | :--- | :--- |
| GPU | RTX 4500 Ada Generation | RTX 5060 Ti | Timings differ; numerical outputs identical |
| Build Tools | VS 2022 Build Tools | VS 2026 Community (v18.10.2) | None |
| Architecture Flag | Omitted | `-arch=sm_120` added | Required to avoid PTX mismatch |
| Repeats (multi-run) | 3 runs noted | 1 run recorded | Run-to-run variance not measured |
| Setup Checks | `nvidia-smi`, `nvcc --version`, `where.exe nvcc` | Not captured | Driver/toolkit versions unknown |

---

## Program Structure & Launch Config

Full source: [`src/neural_network.cu`](src/neural_network.cu) (written in 8 phases: headers/macros → kernels → CPU reference → GPU launch & compare → unit tests → `main` setup/CPU timing → GPU allocation/timing → validation/cleanup).

### Kernel Launch Table ([`Results/launch_configuration.csv`](Results/launch_configuration.csv))

| Step | Kernel | Grid | Block | Launched Threads | Elements | Idle Threads |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `matrixMulBiasKernel` (Layer 1) | 4 × 16 | 16 × 16 | 16,384 | 16,384 (256 × 64) | 0 |
| 2 | `reluKernel` | 64 | 256 | 16,384 | 16,384 | 0 |
| 3 | `matrixMulBiasKernel` (Layer 2) | 1 × 16 | 16 × 16 | 4,096 | 2,560 (256 × 10) | **1,536** |
| 4 | `sigmoidKernel` | 10 | 256 | 2,560 | 2,560 | 0 |

In Step 3, each 16-column block covers 10 valid columns, leaving 6 idle columns per row — guarded by `if (row < M && col < N)`.

### Unit Kernel Tests ([`Results/kernel_tests.csv`](Results/kernel_tests.csv))

| Test | Input | Expected Output | Status |
| :--- | :--- | :--- | :---: |
| MatMul + Bias | `A=[[1,2,3],[4,5,6]]`, `B=[[1,2],[3,4],[5,6]]`, `b=[1,-1]` | `[[23, 27], [50, 63]]` | **PASSED** |
| ReLU | `[-2, 0, 3, -4, 5]` | `[0, 0, 3, 0, 5]` | **PASSED** |
| Sigmoid | `[-2, 0, 2]` | `≈ [0.119203, 0.5, 0.880797]` | **PASSED** |

### Timing Definitions

- **CPU compute:** `std::chrono::steady_clock` averaged over 20 CPU passes.
- **GPU kernel-only:** `cudaEventRecord` around 20 launches of the 4 kernels with data resident on GPU.
- **GPU end-to-end:** `std::chrono::steady_clock` across 20 full cycles (H2D copy of `X, W1, b1, W2, b2` → 4 kernels → sync → D2H copy of `Y`).

---

## Build & Run Output

### Environment Check & Phase 5 Syntax Check

`where cl` and `cl` confirmed MSVC x64, and `nvcc -c neural_network.cu` passed with one expected warning (`REPEATS` unused until `main` is pasted in Phases 6–8).

![Developer Command Prompt and Phase 5 compile check](Screenshots/01_dev_prompt_cl_check_and_phase5_compile_check.png)

### First Build Failure vs. `-arch=sm_120` Fix

Running the default build (`nvcc -O2 neural_network.cu -o neural_network.exe`) halted at the first kernel launch with:

```text
CUDA error: the provided PTX was compiled with an unsupported toolchain.
```

Recompiling directly for compute capability 12.0 succeeded:

```text
> nvcc -O2 -arch=sm_120 neural_network.cu -o neural_network.exe
> neural_network.exe
GPU detected: NVIDIA GeForce RTX 5060 Ti
Matrix multiplication + bias: PASSED
ReLU: PASSED
Sigmoid: PASSED

Average CPU compute time: 1.164160 ms
Average GPU kernel-only time: 0.056790 ms
Average GPU end-to-end time: 0.264380 ms
Kernel-only speedup: 20.499239x
End-to-end speedup: 4.403359x
Maximum absolute output difference: 0.000000
CPU and GPU outputs: MATCH (within tolerance)

First 10 output values (GPU):
0.498196 0.503101 0.508006 0.512911 0.517814 0.497729 0.502638 0.507548 0.512457 0.517364
```

![Build with sm_120 and program output](Screenshots/02_build_sm120_fix_and_program_output.png)

---

## Results & Verification

### Timing & Speedup Summary ([`Results/timing_results.csv`](Results/timing_results.csv))

| Measurement | Measured (RTX 5060 Ti) | Manual Reference (RTX 4500 Ada) | Unit |
| :--- | :---: | :---: | :---: |
| CPU average compute time | **1.164160** | 0.526860 | ms |
| GPU kernel-only time | **0.056790** | 0.026517 | ms |
| GPU end-to-end time | **0.264380** | 0.066010 | ms |
| Kernel-only speedup | **20.499239** | 19.868913 | × |
| End-to-end speedup | **4.403359** | 7.981518 | × |
| Maximum absolute difference | **0.000000** | 0.000000 | — |
| Kernel tests / Output match | **All PASSED / MATCH** | All PASSED / MATCH | — |

### Hand-Check of Speedup

| Metric | Calculation | Hand-Checked | Printed |
| :--- | :--- | :---: | :---: |
| Kernel-only | `1.164160 / 0.056790` | 20.4994× | 20.499239× |
| End-to-end | `1.164160 / 0.264380` | 4.4034× | 4.403359× |

*(Tiny trailing-digit differences arise because printed timings are rounded to 6 decimals while the program divides unrounded floats.)*

### CPU vs. GPU Comparison

| Aspect | CPU | GPU Kernel-Only | GPU End-to-End |
| :--- | :---: | :---: | :---: |
| Time per pass | 1.164160 ms | 0.056790 ms | 0.264380 ms |
| Speedup over CPU | 1× | **20.50×** | **4.40×** |
| Includes transfers? | N/A | No | Yes |
| Validation | Reference | Exact match | Exact match (diff `0.000000`) |

---

## Graphs & Visual Analysis

Generated using [`Script/generate_graphs.py`](Script/generate_graphs.py) (also outputs [`Results/summary_metrics.csv`](Results/summary_metrics.csv)).

### 1. Network Forward Pass Pipeline
![Forward pass](Graphs/01_network_forward_pass.png)
Data moves sequentially across four kernels launched on the default stream: MatMul+Bias → ReLU → MatMul+Bias → Sigmoid.

### 2. Execution Time Comparison
![Execution time](Graphs/02_execution_time_comparison.png)
One forward pass takes **1.164 ms** on CPU, **0.057 ms** in GPU kernels, and **0.264 ms** end-to-end on GPU.

### 3. Kernel-Only vs. End-to-End Speedup
![Speedup](Graphs/03_speedup_kernel_vs_end_to_end.png)
The GPU is **20.50×** faster when excluding copies and **4.40×** faster end-to-end.

### 4. End-to-End GPU Time Breakdown
![End-to-end breakdown](Graphs/04_gpu_end_to_end_breakdown.png)
Only **0.057 ms (21.5%)** is kernel compute; **0.208 ms (78.5%)** is host↔device transfer (~167 KB in, ~10 KB out) plus launch/sync overhead (estimated via `end-to-end − kernel-only` across two clocks).

### 5. Output Validation
![Output validation](Graphs/05_output_validation.png)
The first 10 measured outputs match the manual's reference values identically.

### 6. Measured vs. Manual Reference
![Measured vs reference](Graphs/06_measured_vs_manual_reference.png)
Both CPU (~2.2×) and GPU kernel times (~2.1×) scaled similarly relative to the RTX 4500 Ada reference, keeping kernel-only speedup nearly identical (20.50× vs. 19.87×), while end-to-end time was 4.0× higher (4.40× vs. 7.98× speedup).

---

## Observations, Limitations & Troubleshooting

### Key Observations
1. All three unit tests passed and GPU outputs matched CPU and manual reference values identically (`0.000000` max error).
2. Transfer/launch overhead dominates small networks (**78.5%** of end-to-end time), showing why keeping data GPU-resident across layers and batches matters.
3. Newer GPUs (RTX 50-series) may require explicit `-arch=sm_120` when driver PTX support lags behind the toolkit.

### Limitations
- Only **1 run** captured (manual suggests 3 to estimate variance).
- `nvidia-smi`, `nvcc --version`, `where.exe nvcc`, and CPU model were not captured.
- Small network size and naive (non-shared-memory) matmul kernel limit absolute performance.
- End-to-end and kernel-only timings use different clocks (`steady_clock` vs. CUDA events).

### Troubleshooting Summary

| Issue | Cause & Fix |
| :--- | :--- |
| `warning #177-D: variable "REPEATS" was declared but never referenced` | Expected during Phase 5 check before `main` is added. |
| `CUDA error: the provided PTX was compiled with an unsupported toolchain.` | Default PTX target exceeded installed driver support; compile with `-arch=sm_120` (or update driver). |
| `Cannot find compiler 'cl.exe' in PATH` | Run inside Visual Studio Developer Command Prompt (`VsDevCmd.bat -arch=amd64`). |
| `LNK1104: cannot open file 'neural_network.exe'` | Run in a writable folder (not `System32`) and close prior executables. |

---

## Folder Layout & How to Reproduce

```text
Exp5/
├── README.md
├── Graphs/        # 6 matplotlib figures
├── Results/       # CSV tables + raw/ screenshot transcriptions
├── Screenshots/   # 2 lab execution screenshots
├── Script/        # build_and_run.bat, generate_graphs.py
└── src/           # neural_network.cu
```

**Reproduce (Windows Developer Command Prompt, from `Exp5/`):**

```bat
nvidia-smi
nvcc --version
where cl

nvcc -O2 -arch=sm_120 src\neural_network.cu -o neural_network.exe
neural_network.exe

:: Or compile and run 3 times:
Script\build_and_run.bat

:: Regenerate graphs:
pip install matplotlib pandas
python Script\generate_graphs.py
```

*(Adjust `-arch=sm_120` to match your GPU, e.g., `sm_89` for RTX 40-series or `sm_75` for Tesla T4.)*

### References
1. NVIDIA *CUDA C++ Programming Guide* & *Best Practices Guide*
2. NVIDIA *NVCC* Compiler Documentation (`-arch`, PTX/JIT)
3. Goodfellow, Bengio & Courville, *Deep Learning* (MIT Press, 2016)
4. Kirk & Hwu, *Programming Massively Parallel Processors* (4th ed., 2022)
5. PGC Lab Manual — *Experiment 5: Neural Network Layers in CUDA*
