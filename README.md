# Parallel GPU Computing (PGC)

Course laboratory implementations, experiments, and evaluation projects for **Parallel GPU Computing (PGC)** using NVIDIA CUDA, C/C++, OpenMP, and PyTorch.

---

## Repository Structure

| Directory | Topic / Experiment | Description |
| :--- | :--- | :--- |
| [`lab2_evaluation/`](lab2_evaluation/) | **Lab Evaluation 2: Warp Divergence** | Microarchitectural analysis of SIMT branch divergence, active masks, and branch-free predication on NVIDIA RTX 4500 Ada Generation ($N = 2^{24}$ elements). Covers CP1–CP5 with presentation, report, and visualizations. |
| [`lab_eval/`](lab_eval/) | **Lab Evaluation 1: GPU Vector Operations** | CPU vs GPU performance of element-wise vector addition and multiplication on NVIDIA Tesla T4. |
| [`Exp1/`](Exp1/) | **Experiment 1** | Introduction to CUDA programming and GPU device query. |
| [`Exp2/`](Exp2/) | **Experiment 2** | Matrix operations and thread indexing in CUDA. |
| [`Experiment_3/`](Experiment_3/) | **Experiment 3** | Parallel reduction and shared memory optimizations. |
| [`Experiment_4/`](Experiment_4/) | **Experiment 4** | Cache coherence (MSI, MESI, MOESI), false sharing, and NUMA memory access analysis. |
| [`Exp5/`](Exp5/) | **Experiment 5: Neural Network Layers in CUDA** | Two-layer neural network forward pass (MatMul+Bias, ReLU, Sigmoid) comparing CPU vs GPU kernels (20.50× kernel-only, 4.40× end-to-end speedup). |
| [`Exp6/`](Exp6/) | **Experiment 6: Memory Optimization in CUDA** | Uncoalesced vs. shared-memory coalesced matrix transpose (`4096×4096`, 1.89× speedup, 320.9 GB/s) and naive matmul (`1024×1024`). |
| [`Exp7/`](Exp7/) | **Experiment 7: GPU Profiling and Utilization** | `torch.profiler` and `nvidia-smi` analysis with pinned memory, dual CUDA streams, and double buffering (2.02× speedup, 47.1% → 87.3% busy). |
| [`Exp8/`](Exp8/) | **Experiment 8: Mixed Precision Model Training** | FP32 vs. AMP (FP16 `autocast` + `GradScaler`) CNN training on MNIST across batch sizes 32–256 (up to 1.30× faster, 43–61% less memory). |
| [`PGC_COURSE_PROJECT/`](PGC_COURSE_PROJECT/) | **Course Project (Project 23)** | GPU Cluster Scheduling Simulator for AI Workloads — simulator, literature survey, lab runs, Helios trace evaluation, presentation, and web app. |

---

## Lab Evaluation 2 Quick Links
- **Full Report**: [lab2_evaluation/README.md](lab2_evaluation/README.md)
- **CUDA Source**: [lab2_evaluation/src/warp_divergence.cu](lab2_evaluation/src/warp_divergence.cu)
- **PowerPoint Presentation (CP1–CP5)**: [lab2_evaluation/presentation/PGC_Lab2_Warp_Divergence_Evaluation.pptx](lab2_evaluation/presentation/PGC_Lab2_Warp_Divergence_Evaluation.pptx)
- **Performance Graphs**: [lab2_evaluation/graphs/](lab2_evaluation/graphs/)
- **Timing Results**: [lab2_evaluation/results/timing_data.csv](lab2_evaluation/results/timing_data.csv)
