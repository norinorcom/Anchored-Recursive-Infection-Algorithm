# ARIA Engine: Anchored Recursive Infection Algorithm
> **Author:** Nouri Selloum  
> **Core Innovation:** Real-Time Feeling Loss (Anchored Feature Regularization Loss - AFRL)

---

## Executive Summary

**ARIA** (**A**nchored **R**ecursive **I**nfection **A**lgorithm) is a deep learning optimization framework engineered to significantly accelerate neural network convergence without increasing inference overhead or changing model architecture.

In rigorous CUDA benchmarks on an 8x8 solvable maze navigation task (20,000 generated samples), the integration of **Real-Time Feeling Loss** achieved target global accuracy (**90.0%**) in **81 epochs (483.94 seconds)**, outperforming standard Stochastic Gradient Descent (SGD) at **113 epochs (654.53 seconds)**—a **1.35x overall speedup (~26% reduction in training time)**.

---

## Benchmark Results: Real-Time Feeling Loss Wins the Battle

Among all tested variants, the **Baseline + Real-Time Feeling Loss** strategy emerged as the undisputed winner in both training efficiency and total execution time.

| Model Variant | Strategy / Core Mechanism | Target Acc (90%) Epochs / Loops | Total Time (s) | Speedup vs Baseline | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Model A** | Standard SGD (Full Dataset) | 113 Epochs | 654.53s | 1.00x | Reference |
| **Model A+ (ARIA Feeling Loss)** | **Baseline + Real-Time Feeling Loss** | **81 Epochs** | **483.94s** | **1.35x Faster** 🏆 | **WINNER** |
| **Model B** | Infection Engine Only (k_infect=3200) | 143 Loops | 520.26s | 1.26x Faster | Runner-Up |
| **Model C** | Infection Engine + Feeling Loss (Small Chunk) | 245 Loops | 651.68s | 1.00x | Parity |

---

## Why Real-Time Feeling Loss Won

Standard Cross-Entropy Loss evaluates predictions strictly at the output layer against target labels. **Real-Time Feeling Loss** acts as an inline auxiliary regularizer computed dynamically across feature representations during propagation:

1. **Early Trajectory Stabilization:** Prevents gradient overshoot during early epochs (epochs 10–35), allowing the model to jump from ~14.5% to ~77.9% accuracy significantly faster than standard SGD.
2. **Zero Ingestion Overhead:** Unlike chunk-based re-sampling methods, Real-Time Feeling Loss operates on standard mini-batches without data loader or re-indexing overhead.
3. **Smooth Convergence:** Eliminates stagnation during late-stage training, cleanly reaching the 90%+ target at Epoch 81.

---

## The ARIA Nomenclature

The name **ARIA** captures both the mathematical grounding and the conceptual design of the system:

* **A — Anchored:** Representation trajectory anchors that stabilize intermediate feature maps.
* **R — Recursive:** Continuous real-time updating during forward and backward optimization passes.
* **I — Infection:** Selective compulsory re-injection of difficult samples during batch processing.
* **A — Algorithm:** The overarching optimization architecture.

---

## Training Trajectory Log Comparison

```text
Model A (Standard Baseline SGD):
Epoch [005] | Loss: 3.7469 | Global Acc:  2.97% | Time:  29.21s
Epoch [025] | Loss: 3.0868 | Global Acc: 18.34% | Time: 144.60s
Epoch [050] | Loss: 0.5216 | Global Acc: 81.13% | Time: 289.45s
Epoch [113] | Loss: 0.3019 | Global Acc: 90.00% | Time: 654.53s (TARGET REACHED)

Model A+ (Baseline + Real-Time Feeling Loss) -- WINNER:
Epoch [005] | Loss: 3.7475 | Feeling Loss: 0.0023 | Global Acc:  3.10% | Time:  29.82s
Epoch [010] | Loss: 3.1019 | Feeling Loss: 0.1463 | Global Acc: 14.50% | Time:  59.56s
Epoch [025] | Loss: 0.5663 | Feeling Loss: 0.0933 | Global Acc: 77.95% | Time: 149.00s
Epoch [050] | Loss: 0.3728 | Feeling Loss: 0.1192 | Global Acc: 86.80% | Time: 298.64s
Epoch [081] | Loss: 0.2867 | Feeling Loss: 0.3045 | Global Acc: 90.52% | Time: 483.94s (TARGET REACHED)

Citation & Attribution
If you use or reference ARIA or the Real-Time Feeling Loss mechanism in your research or project, please cite:

Code snippet
@misc{selloum2026aria,
  author = {Nouri Selloum},
  title = {ARIA: Anchored Recursive Infection Algorithm with Real-Time Feeling Loss Regularization},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository}
}
License
Distributed under the MIT License. See LICENSE for details.