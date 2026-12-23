# Experiment 8: Mixed Precision Model Training (FP32 vs. AMP)

Benchmarking a ~0.96M-parameter CNN trained on **MNIST** for 5 epochs in **FP32** vs. **Automatic Mixed Precision (`torch.autocast` + `GradScaler`)** across batch sizes `32, 64, 128, 256` — evaluating epoch time, peak GPU memory, and accuracy.

| Field | Details |
| :--- | :--- |
| **Course** | Parallel Computing and GPU Programming (PGC) Lab *(manual header says Experiment 7; course numbering is **Experiment 8**)* |
| **Stack** | Python 3.13.17 · PyTorch `2.14.1+cu132` · torchvision `0.29.1` · matplotlib `3.11.2` |
| **Hardware** | Windows, NVIDIA GeForce RTX 5060 Ti (15.93 GB / 16,311 MiB, CC 12.0, driver 610.88 WDDM) |
| **Dataset** | MNIST (60,000 train / 10,000 test, kept resident on GPU) · 5 epochs (avg. of epochs 2–5) |
| **Run Date** | 30 November 2026 (12:30–13:00) |
| **Source** | Adapted and reformatted from [`prathameshkeedigi/Parallel-Computing-and-GPU-programming-`](https://github.com/prathameshkeedigi/Parallel-Computing-and-GPU-programming-) (original lab run, CSVs & screenshots preserved verbatim) |

---

## Quick Summary

- **Speedup (AMP vs. FP32):** **1.10×–1.30×** faster at batch sizes `64–256` (batch 128: **14.37 s → 11.24 s/epoch, 1.28×**; batch 256: **21.57 s → 16.61 s, 1.30×**). No gain at batch 32 (**0.99×**).
- **Memory Savings:** **43%–61% lower** peak GPU memory at batch `64–256` (batch 128: **832 MB → 449 MB**).
- **Accuracy:** Best-epoch test accuracy reached **98.2%–99.1%** in both modes (AMP within **0.21 pts** of FP32 at every batch size). Final-epoch values fluctuate sharply in both modes.
- **Unexpected Findings:**
  1. Epoch time **increased** with batch size beyond 64 (opposite of manual expectation).
  2. First run in each Python process (`batch=32`) included one-time cuDNN/library memory overhead (**2,673 MB** FP32, **753 MB** AMP), so it is excluded from fair memory comparisons.

---

## Contents

- [Concepts: FP16, AMP & GradScaler](#concepts-fp16-amp--gradscaler)
- [Model & Training Setup](#model--training-setup)
- [Environment & Manual Differences](#environment--manual-differences)
- [Runs & Screenshots](#runs--screenshots)
- [Consolidated Results](#consolidated-results)
- [Graphs & Visual Analysis](#graphs--visual-analysis)
- [Observations, Limitations & Troubleshooting](#observations-limitations--troubleshooting)
- [Discussion Q&A](#discussion-qa)
- [Folder Layout & How to Reproduce](#folder-layout--how-to-reproduce)

---

## Concepts: FP16, AMP & GradScaler

| Property | FP32 | FP16 |
| :--- | :--- | :--- |
| Bits / Size | 32 bits (4 bytes) | 16 bits (**2 bytes**) |
| Max / Min Normal | ~3.4 × 10³⁸ / ~1.2 × 10⁻³⁸ | 65,504 / ~6.1 × 10⁻⁵ |
| Precision | ~7 decimal digits | ~3 decimal digits |
| Tensor Cores | Not used for plain FP32 | **Used** (CC ≥ 7.0) |

- **`torch.autocast("cuda", dtype=torch.float16)`:** Automatically runs compute-heavy ops (convolutions, matmuls) in FP16 while keeping master weights, loss (`cross_entropy`), and sensitive reductions in FP32.
- **`GradScaler`:** Multiplies loss by scale factor `S` before backprop to prevent tiny gradients from underflowing to 0 in FP16, unscales before optimizer step, skips steps on `Inf`/`NaN`, and dynamically adjusts `S`.

```python
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

for i in range(0, n, batch_size):
    idx = order[i:i + batch_size]
    x, y = train_x[idx], train_y[idx]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

---

## Model & Training Setup

```text
Input (1 × 28 × 28)
 → Conv 3×3 (64)  + BN + ReLU              → 64 × 28 × 28
 → Conv 3×3 (128) + BN + ReLU + MaxPool 2  → 128 × 14 × 14
 → Conv 3×3 (256) + BN + ReLU + MaxPool 2  → 256 × 7 × 7
 → Conv 3×3 (256) + BN + ReLU              → 256 × 7 × 7
 → AdaptiveAvgPool + Flatten               → 256
 → Linear (256 → 10)                       → 10 logits
```

- **Parameters:** ~0.96M trainable (959,744 in conv layers). **Optimizer:** Adam (`lr=0.001`). **Loss:** Cross-entropy.
- **Data Placement:** Whole MNIST dataset loaded onto GPU once so host data loading does not bottleneck timing.
- **Timing Rule:** `epoch 1` is treated as warm-up and excluded from `avg_epoch_s` (mean of epochs 2–5). Peak memory = `max_memory_allocated() - base_mem`.
- **Scripts:** `baseline.py` (FP32 sweep) and `amp_train.py` (AMP sweep) execute in **separate Python processes**.

---

## Environment & Manual Differences

| Property | Recorded Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5060 Ti (15.93 GB, CC 12.0 inferred from Exp6) |
| Tensor Cores | Yes (CC ≥ 7.0) |
| Driver / Mode | 610.88 (WDDM), CUDA 13.3 reported |
| Python / pip | 3.13.17 / 26.2.2 in `.venv` |
| Libraries | PyTorch `2.14.1+cu132`, torchvision `0.29.1+cu132`, matplotlib `3.11.2` |
| Lab Working Folder | `C:\Users\PowerX\Documents\Experiment8` |
| CPU Model | Not captured |

**Deviations from Manual:** Used **MNIST** (faster alternative allowed instead of CIFAR-10); skipped `step3_see_autocast.py` dtype printout, extended OOM sweep (`512+`), and `nvidia-smi -l 1` capture; single run per batch size (plus an earlier FP32 `batch=128` row kept in `Results/results.csv`).

---

## Runs & Screenshots

1. **Setup & `step0_check.py`:** Activated `.venv` (after `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`), confirmed CUDA `True`, 15.93 GB GPU.
   ![Python pip and nvidia-smi](Screenshots/01_python_pip_and_nvidia_smi.png)
   ![venv and versions](Screenshots/02_venv_activation_and_package_versions.png)
   ![step0 check](Screenshots/03_package_check_and_step0_check.png)
2. **`lab_common.py` creation & MNIST download:**
   ![lab_common part 1](Screenshots/04_lab_common_part1_data_loading.png)
   ![lab_common part 2](Screenshots/05_lab_common_part2_network_and_evaluate.png)
   ![lab_common part 3](Screenshots/06_lab_common_part3_training_function.png)
   ![lab_common part 4 and MNIST download](Screenshots/07_lab_common_part4_save_and_mnist_download.png)
3. **Training Sweeps & Comparison (`baseline.py`, `amp_train.py`, `compare.py`):**
   ![FP32 sweep](Screenshots/08_fp32_batch_sweep_baseline_py.png)
   ![AMP sweep](Screenshots/09_amp_batch_sweep_amp_train_py.png)
   ![compare.py code](Screenshots/10_compare_py_code.png)
   ![compare.py output](Screenshots/11_compare_py_output.png)

*(Full console transcripts are saved in [`Results/raw/08_09_11_training_and_compare_output.txt`](Results/raw/08_09_11_training_and_compare_output.txt).)*

---

## Consolidated Results

### Batch Size 128 Comparison (FP32 vs. AMP)

| Metric | FP32 | AMP | Change |
| :--- | :---: | :---: | :--- |
| Avg. time per epoch (s) | **14.37** | **11.24** | −3.13 s (−21.8%, **1.28×**) |
| Total time, 5 epochs (s) | 72.36 | 57.11 | −15.25 s (−21.1%) |
| Final test accuracy (%) | 96.15 | 94.51 | −1.64 pts *(noisy final epoch)* |
| Best-epoch accuracy (%) | 98.63 | 98.68 | +0.05 pts |
| Peak GPU memory (MB) | **832** | **449** | −383 MB (**−46%**) |

### Full Batch Size Sweep ([`Results/results.csv`](Results/results.csv), [`Results/comparison.csv`](Results/comparison.csv), [`Results/summary_metrics.csv`](Results/summary_metrics.csv))

| Batch | FP32 Time (s) | FP32 Mem (MB) | FP32 Final / Best (%) | AMP Time (s) | AMP Mem (MB) | AMP Final / Best (%) | AMP Speedup | Mem Saved |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 12.47 | 2,673\* | 98.34 / 99.12 | 12.59 | 753\* | 98.11 / 99.08 | **0.99×** | *(72%\*)* |
| 64 | 12.09 | 784 | 97.93 / 98.76 | **11.01** | **449** | 93.75 / 98.55 | **1.10×** | **43%** |
| 128 | 14.37 | 832 | 96.15 / 98.63 | 11.24 | 449 | 94.51 / 98.68 | **1.28×** | **46%** |
| 256 | 21.57 | 1,381 | 96.78 / 98.22 | 16.61 | 539 | 98.40 / 98.40 | **1.30×** | **61%** |

*\*First run in its Python process: includes one-time cuDNN/library workspace allocation, not directly comparable to later runs.*  
*Largest batch tested: `256` (max 1.38 GB used out of 16 GB; OOM limit sweep `512+` was not run). An earlier FP32 `batch=128` run in `results.csv` recorded `15.22 s`, `92.28%`, `2,673 MB` (~6% runtime variance vs. later 14.37 s).*

---

## Graphs & Visual Analysis

Generated by [`Script/generate_graphs.py`](Script/generate_graphs.py) from `Results/results.csv` and `Results/epoch_log.csv`.

### 1. Time per Epoch (FP32 vs. AMP)
![Time per epoch](Graphs/01_time_per_epoch_fp32_vs_amp.png)
AMP beats FP32 at batches `64–256` (fastest overall: **AMP @ 64 = 11.01 s**). Both modes slow down past batch 64.

### 2. AMP Speedup by Batch Size
![AMP speedup](Graphs/02_amp_speedup_by_batch_size.png)
Speedup grows steadily with batch size (`0.99× → 1.10× → 1.28× → 1.30×`) as Tensor Core work overtakes fixed Python/launch overhead.

### 3. Peak GPU Memory
![Peak GPU memory](Graphs/03_peak_gpu_memory.png)
At batches `64–256`, AMP cuts peak memory **43%–61%** by storing activations in FP16. Hatched `batch=32` bars reflect one-time first-run overhead.

### 4. Test Accuracy per Epoch
![Test accuracy per epoch](Graphs/04_test_accuracy_per_epoch.png)
Both modes hit **98–99%** within 2–4 epochs and fluctuate slightly in epoch 5 (no LR decay), showing no accuracy penalty from FP16.

### Original Lab Chart (`compare.py`)
![comparison_from_lab.png](Results/raw/comparison_from_lab.png)

---

## Observations, Limitations & Troubleshooting

### Key Observations
- **AMP delivered consistent wins** at batches `64–256` (up to **1.30× faster**, **61% less memory**, best accuracy within **0.21 pts** of FP32).
- **Throughput dropped with larger batches:** FP32 throughput was `4,812 / 4,963 / 4,175 / 2,782 images/s` at batch `32 / 64 / 128 / 256` (cause not profiled; likely cuDNN algorithm selection on tiny 28×28 inputs).
- **First-run memory spike:** Both process-initial runs (earlier FP32 `128` and FP32 `32`) logged exactly `2,673 MB`, pointing to ~1.9 GB one-time setup recorded after `base_mem`.

### Limitations & Troubleshooting
- **Limitations:** MNIST instead of CIFAR-10; 1 run per batch setting; no `512+` OOM sweep; no `nvidia-smi -l 1` log; no profiler trace; no LR decay across 5 epochs; PowerShell `Set-Content -Encoding UTF8` inserts a UTF-8 BOM (harmless in Python).
- **PowerShell venv block:** Fixed with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

---

## Discussion Q&A

| # | Question | Short Answer |
| :-: | :--- | :--- |
| 1 | Mixed precision vs. larger batch — which helped more? | **Mixed precision** (up to 1.30× speedup). Larger batches slowed training down (`12.09 → 21.57 s` FP32). |
| 2 | Why didn't accuracy drop with FP16? | Master weights, loss, and reductions stay in FP32, and `GradScaler` prevents gradient underflow (best accuracy within 0.21 pts). |
| 3 | Role of `GradScaler`? | Scales loss up before backward pass so small FP16 gradients don't underflow to zero, unscales before update, and skips `Inf`/`NaN` steps. |
| 4 | Why is batch 32 poor for GPU utilization? | Small work per step exposes fixed launch/Python overhead 1,875 times per epoch, which is why AMP gave `0.99×` at batch 32. |
| 5 | Cloud GPU cost impact? | At batch 128, AMP cuts GPU time (and cost) by **~21%** (72.36 s → 57.11 s); AMP @ 64 vs. FP32 @ 256 roughly **halves** cost and enables smaller-VRAM GPUs. |

---

## Folder Layout & How to Reproduce

```text
Exp8/
├── README.md
├── Graphs/        # 4 matplotlib figures
├── Results/       # results.csv, comparison.csv, epoch_log.csv, system_info.csv, summary_metrics.csv, raw/
├── Screenshots/   # 11 execution screenshots
├── Script/        # run_all.ps1, generate_graphs.py
└── src/           # step0_check.py, lab_common.py, baseline.py, amp_train.py, compare.py
```

**Reproduce (Windows PowerShell, from `Exp8\src/`):**

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install torch torchvision matplotlib --index-url https://download.pytorch.org/whl/cu132

python step0_check.py
python lab_common.py     # downloads MNIST
python baseline.py       # FP32 sweep
python amp_train.py      # AMP sweep
python compare.py

# Regenerate report graphs (from Exp8/):
pip install pandas
python ..\Script\generate_graphs.py
```

*(Delete `results.csv` before re-running, because `save_result()` appends rows.)*

### References
1. Micikevicius et al., *Mixed Precision Training*, ICLR 2018
2. PyTorch Docs — `torch.amp`, `autocast`, `GradScaler`, and CUDA semantics
3. NVIDIA *Train With Mixed Precision* & Tensor Cores Documentation
4. IEEE 754-2019 & LeCun et al., *MNIST Dataset*
5. PGC Lab Manual — *Experiment 7 (course Experiment 8): Mixed Precision Model Training*
