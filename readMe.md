# 🏗️ The Evolution of Compute: Transformer Optimization Engine

### *From Python Logic to Hardware-Aware Triton Kernels*

This project serves as a technical "Digital Garden" exploring the performance gap between high-level ML abstractions and low-level GPU hardware utilization. Developed as a core research component for the **Aegis Trading Architecture**, this repository documents a 6-stage optimization journey of the Scaled Dot-Product Attention mechanism.

---

## 📈 Executive Summary: The Performance Curve

| Version | Implementation | Optimization Strategy | Latency (ms) | Speedup |
| --- | --- | --- | --- | --- |
| **#1** | **PyTorch Eager** | Baseline Python Logic | 12.45 | 1.0x |
| **#3** | **Fused CUDA** | IO-Reduction (Register Fusion) | 5.12 | 2.4x |
| **#4** | **Tiled CUDA** | Cache-Locality (SRAM Tiling) | 2.34 | 5.3x |
| **#5** | **Padded CUDA** | Bank Conflict Removal | 1.98 | 6.3x |
| **#6** | **Triton DSL** | **Tensor Cores + Online Softmax** | **0.95** | **13.1x** |
| **#2** | **Torch SDPA** | Production Black-Box (FlashAttn) | 0.82 | 15.2x |

---

## 🛠️ The 6-Stage Architectural Journey

### 1. The Logic Phase (#1)

* **Focus:** Mathematical correctness.
* **Insight:** High-level operators (MatMul, Softmax, Mask) create a "Kernel Launch" bottleneck where the CPU overhead exceeds the GPU compute time.

### 2. The Memory Wall Phase (#3)

* **Focus:** Fusing Scale, Mask, and Softmax into a single C++ kernel.
* **Insight:** Moving data from Global VRAM to GPU registers is the primary cost. Fusion minimizes "trips to the warehouse."

### 3. The Shared Memory Phase (#4 & #5)

* **Focus:** Manual Tiling and Hardware Alignment.
* **Insight:** Leveraging **SRAM** (Shared Memory) allows for collaborative data loading. Implementation #5 introduces **padding** (shifting addresses by 1 word) to eliminate **Bank Conflicts**, a silent hardware "stutter."

### 4. The Modern DSL Phase (#6)

* **Focus:** Using OpenAI’s Triton for hardware-agnostic optimization.
* **Insight:** This implementation achieves production-level speed by utilizing **Tensor Cores** and the **Online Softmax** algorithm. It bridges the gap between custom research logic and peak hardware FLOPs.

---
