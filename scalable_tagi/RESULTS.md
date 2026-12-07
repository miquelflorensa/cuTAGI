# Scalable TAGI — Benchmark & Ablation Results

All vision metrics below are evaluated on **strictly raw, unscaled native Bayesian predictions** (no post-hoc Temperature Scaling) from the unified `feat/scalable-tagi` codebase. All source JSON summaries are archived in [`scalable_tagi/results/`](./results/).

## 1. CIFAR-100 ResNet-18 Component Ablations (`45k / 5k / 10k` Leak-Free, 60 Epochs)

| Variant | Top-1 | Top-5 | NLL $\downarrow$ | ECE $\downarrow$ | MCE $\downarrow$ | Brier $\downarrow$ | `bng` `[mean,med,max]` | Fail AUROC (MSP / EpiVar) | Near OOD Ent (C10 / TinyIN) | Far OOD Ent (SVHN / MNIST) | Far OOD Eng (SVHN / MNIST) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full` (Scalable TAGI)** | 75.36% | 94.24% | 0.8624 | 0.0261 | 0.0772 | 0.3384 | `[1.14, 1.11, 1.8]` | 0.8703 / 0.8386 | 0.7770 / 0.8003 | 0.8066 / 0.7640 | 0.8284 / 0.8454 |
| `diagBN` (`lowrank_cov=0`) | 4.85% | 17.75% | 4.2922 | 0.0099 | 0.6748 | 0.9796 | `[1.59, 1.21, 8.4]` | 0.6873 / 0.3328 | 0.5667 / 0.5372 | 0.4814 / 0.6793 | 0.5615 / 0.7540 |
| `noRetract` (`retract=0`) | 72.05% | 92.14% | 1.0542 | 0.0685 | 0.1522 | 0.3878 | `[1.07, 1.04, 1.6]` | 0.8629 / 0.8356 | 0.7621 / 0.7778 | 0.7429 / 0.6868 | 0.8042 / 0.7968 |
| `noHeadPrior` (`head_prior=0`) | 75.05% | 93.89% | 0.9335 | 0.0772 | 0.2037 | 0.3509 | `[1.09, 1.08, 1.8]` | 0.8752 / 0.8549 | 0.7678 / 0.7890 | 0.7449 / 0.8241 | 0.7237 / 0.8372 |
| `diagCat` (`exact_rank1=0`) | 74.78% | 94.04% | 0.8774 | 0.0360 | 0.0838 | 0.3449 | `[1.14, 1.11, 1.8]` | 0.8687 / 0.8419 | 0.7794 / 0.7977 | 0.7839 / 0.7952 | 0.8096 / 0.8689 |
| `noQ0` (`calib_steps=0`) | 75.29% | 93.68% | 0.8772 | 0.0364 | 0.0960 | 0.3419 | `[1.17, 1.12, 1.8]` | 0.8707 / 0.8410 | 0.7754 / 0.7972 | 0.7996 / 0.7601 | 0.8341 / 0.8360 |
| `relu` (vs. Mixture-ReLU) | 75.81% | 93.99% | 0.8761 | 0.0484 | 0.1141 | 0.3378 | `[1.05, 1.04, 1.4]` | 0.8698 / 0.8495 | 0.7767 / 0.7974 | 0.7787 / 0.8046 | 0.8132 / 0.8626 |

## 2. ResNet-18 Vision Benchmarks (Seed 0, Raw Unscaled Test Evaluation)

| Run | Split | Epochs | Wall | Top-1 | Top-5 | NLL $\downarrow$ | ECE $\downarrow$ | MCE $\downarrow$ | Brier $\downarrow$ | `bng` | Fail AUROC (MSP / Epi) | AURC (MSP / Epi) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10 (`final@200`)** | 45k/5k/10k | 200 | 62.0m | 94.97% | 99.81% | 0.1715 | 0.0208 | 0.1620 | 0.0767 | `[1.12, 1.10, 2.5]` | 0.9412 / 0.9408 | 0.0047 / 0.0047 |
| CIFAR-10 (`best_val@181`) | 45k/5k/10k | 200 | — | 94.63% | 99.82% | 0.1825 | 0.0244 | 0.3017 | 0.0809 | — | 0.9423 / 0.9419 | 0.0050 / 0.0050 |
| CIFAR-10 (full train) | 50k/0/10k | 200 | 68.8m | 95.26% | 99.87% | 0.1678 | 0.0228 | 0.3029 | 0.0738 | `[1.12, 1.10, 2.4]` | 0.9418 / 0.9415 | 0.0044 / 0.0044 |
| **CIFAR-100 (`final@200`)** | 45k/5k/10k | 200 | 61.6m | 76.65% | 94.44% | 0.8955 | 0.0757 | 0.1882 | 0.3371 | `[1.38, 1.31, 3.1]` | 0.8725 / 0.8580 | 0.0634 / 0.0663 |
| CIFAR-100 (`best_val@198`) | 45k/5k/10k | 200 | — | 76.76% | 94.39% | 0.8969 | 0.0750 | 0.2010 | 0.3369 | — | 0.8712 / 0.8573 | 0.0633 / 0.0660 |
| CIFAR-100 (full train) | 50k/0/10k | 200 | 69.0m | 78.24% | 94.45% | 0.8620 | 0.0704 | 0.1846 | 0.3172 | `[1.39, 1.32, 3.0]` | 0.8719 / 0.8581 | 0.0578 / 0.0604 |
| CIFAR-100 (full train) | 50k/0/10k | 60 | 20.9m | 76.53% | 94.38% | 0.8250 | 0.0286 | 0.0761 | 0.3258 | `[1.15, 1.12, 1.8]` | 0.8710 / 0.8455 | 0.0645 / 0.0701 |

## 3. Out-of-Distribution Detection — All Four Scores (`AUROC` $\uparrow$ / `FPR@95` $\downarrow$)

### CIFAR-10 Leak-Free (`45k/5k/10k`, 200 ep, `test_final`)

| OOD Dataset | MSP (`1 - max p`) | Entropy (`H[p]`) | EpiVar (`sum var_A`) | Energy (`-LSE(mu_Z)`) |
| :--- | :---: | :---: | :---: | :---: |
| `near:cifar100` | 0.8921 / 0.3527 | 0.8961 / 0.3554 | 0.8890 / 0.3536 | 0.8950 / 0.4354 |
| `near:tinyimagenet` | 0.8839 / 0.4246 | 0.8884 / 0.4251 | 0.8811 / 0.4199 | 0.8905 / 0.4841 |
| `far:svhn` | 0.9387 / 0.1719 | 0.9450 / 0.1701 | 0.9228 / 0.1818 | 0.9548 / 0.1560 |
| `far:mnist` | 0.9384 / 0.1690 | 0.9457 / 0.1654 | 0.9218 / 0.1814 | 0.9616 / 0.1324 |

### CIFAR-100 Leak-Free (`45k/5k/10k`, 200 ep, `test_final`)

| OOD Dataset | MSP (`1 - max p`) | Entropy (`H[p]`) | EpiVar (`sum var_A`) | Energy (`-LSE(mu_Z)`) |
| :--- | :---: | :---: | :---: | :---: |
| `near:cifar10` | 0.7778 / 0.6068 | 0.7885 / 0.6037 | 0.7398 / 0.6065 | 0.7907 / 0.6110 |
| `near:tinyimagenet` | 0.7853 / 0.6048 | 0.7977 / 0.6026 | 0.7489 / 0.6078 | 0.7930 / 0.6299 |
| `far:svhn` | 0.8364 / 0.4984 | 0.8629 / 0.4842 | 0.7288 / 0.5158 | 0.9134 / 0.3346 |
| `far:mnist` | 0.7028 / 0.6370 | 0.7214 / 0.6290 | 0.6616 / 0.6553 | 0.7970 / 0.5184 |

### ImageNet-1k Verification (3 ep, `test_final`)

| OOD Dataset | MSP (`1 - max p`) | Entropy (`H[p]`) | EpiVar (`sum var_A`) | Energy (`-LSE(mu_Z)`) |
| :--- | :---: | :---: | :---: | :---: |
| `near:tinyimagenet` | 0.6891 / 0.7798 | 0.7276 / 0.7127 | 0.4148 / 0.9318 | 0.7545 / 0.6462 |
| `far:svhn` | 0.9911 / 0.0381 | 0.9971 / 0.0064 | 0.0297 / 0.9775 | 0.9982 / 0.0020 |
| `far:mnist` | 0.6338 / 0.7777 | 0.7928 / 0.5133 | 0.1352 / 0.9397 | 0.9299 / 0.1752 |

## 4. Post-Hoc Bayesian Weight Pruning (`45k/5k/10k`, 200 ep, `test_final` Top-1)

### CIFAR-10 (`C10_E200_val5k_s0`)

| Scope : Criterion | 0% | 50% | 70% | 80% | 90% | 95% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_layer:bayesian_snr` | 94.97% | 93.35% | 72.39% | 32.73% | 10.00% | 10.00% |
| `per_layer:magnitude` | 94.97% | 93.41% | 73.95% | 31.70% | 10.00% | 10.00% |
| `per_layer:random` | 94.97% | 10.00% | 10.00% | 10.00% | 10.00% | 10.00% |
| `head_only:bayesian_snr` | 94.97% | 94.82% | 94.69% | 94.76% | 94.73% | 94.13% |
| `head_only:precision` | 94.97% | 94.68% | 94.78% | 93.93% | 76.07% | 45.00% |
| `head_only:magnitude` | 94.97% | 94.84% | 94.71% | 94.69% | 94.07% | 93.43% |
| `head_only:random` | 94.97% | 94.91% | 94.04% | 94.04% | 91.53% | 70.74% |

### CIFAR-100 (`C100_E200_val5k_s0`)

| Scope : Criterion | 0% | 50% | 70% | 80% | 90% | 95% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_layer:bayesian_snr` | 76.65% | 66.48% | 27.93% | 3.21% | 1.00% | 1.00% |
| `per_layer:magnitude` | 76.65% | 66.67% | 27.46% | 3.50% | 1.00% | 1.00% |
| `per_layer:random` | 76.65% | 1.00% | 1.00% | 1.00% | 1.00% | 1.00% |
| `head_only:bayesian_snr` | 76.65% | 76.27% | 76.24% | 76.34% | 75.51% | 72.17% |
| `head_only:precision` | 76.65% | 76.24% | 76.12% | 74.90% | 68.86% | 50.98% |
| `head_only:magnitude` | 76.65% | 76.46% | 76.24% | 75.94% | 75.54% | 71.77% |
| `head_only:random` | 76.65% | 71.05% | 63.42% | 54.06% | 36.85% | 25.14% |

## 5. GPT-2 Causal Language Modeling on FineWeb-Edu (`4L/8H/768D`, $V = 50{,}257$, `seq_len = 64`)

| Run | Steps | Wall | Val CE $\downarrow$ | Val PPL $\downarrow$ | Val Err1 | Val ECE $\downarrow$ | Val Brier $\downarrow$ | `prob_sum` | `qk_max` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GPT2_100k_scalable` (cos $\eta: 0.01\to 0.001$)** | 100k | 63.4m | 4.4831 | 88.51 | 72.55% | 0.0089 | 0.8499 | 1.0000 | 32.5 |
| `GPT2_10k_scalable` (const $\eta=0.01$) | 10k | 7.3m | 5.5245 | 250.77 | 79.62% | 0.0139 | 0.9088 | 1.0000 | 56.8 |
| `GPT2_10k_val_noQ0` (`calib_steps=0`) | 10k | 7.3m | 5.8852 | 359.68 | 82.12% | 0.0089 | 0.9263 | 1.0000 | 73.8 |
| `GPT2_10k_val_diagCat` (`exact_rank1=0`) | 10k | 6.8m | 5.5099 | 247.13 | 79.50% | 0.0155 | 0.9077 | 1.0000 | 73.3 |
| **`GPT2_12L_169M` (`12L/12H/768D`, $T=256$, `mixture_relu`)** | 250k | 560.0m | **3.7783** | **43.74** | **65.55%** | **0.0050** | **0.7868** | 1.0000 | 21.1 |
| PyTorch AdamW (`4L/8H/768D`, $T=64$, `s44`) | 100k | 14.8m | 5.4183 | 225.49 | 73.66% | 0.0126 | 0.8596 | 1.0000 | — |
| PyTorch AdamW Tuned (`4L/8H/768D`, $T=64$, `s44`) | 100k | 14.8m | 5.4223 | 226.39 | 73.50% | 0.0109 | 0.8590 | 1.0000 | — |

## 6. ImageNet-1k ResNet-18 Verification (`IN1K_E3_scalable_g010_B128_eta001`)

- **Runtime:** `159.5` min total (`53.2` min/epoch on single RTX 5090, `0.319 s/it`, `ckpt_every=1`, resumable)
- **50k Val/Test (`final@ep3`, raw unscaled):** **Top-1 `36.38%`**, **Top-5 `62.13%`**, **NLL `2.9425`**, **ECE `0.0088`**, **MCE `0.0295`**, **Brier `0.7714`**, `bng` `[1.08, 0.98, 2.2]`
- **Failure Prediction:** MSP AUROC `0.7981` (SelAcc@80 `42.93%`), Entropy AUROC `0.7724`

| Epoch | Train Err1 | Train CE | `bng` `[mean,med,max]` | Epoch Time |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 83.95% | 4.6034 | `[1.01, 1.00, 2.0]` | 53.0m |
| 2 | 73.08% | 3.5711 | `[1.05, 0.99, 2.0]` | 53.2m |
| 3 | 62.86% | 3.0571 | `[1.08, 0.98, 2.2]` | 53.3m |

## 7. PyTorch Backpropagation Baselines vs. Single-Pass Scalable TAGI (`45k / 5k / 10k` Leak-Free ResNet-18, 200 Epochs)

All models share the identical `45k / 5k / 10k` split (`val_split_seed=42`) and raw unscaled test evaluation (`test_final`), archived in [`scalable_tagi/results/baselines/`](./results/baselines/) with training scripts in [`scalable_tagi/baselines_pytorch/`](./baselines_pytorch/).

### CIFAR-10 (`45k/5k/10k`, 200 Epochs, `test_final`)

| Method | Test Passes | Top-1 $\uparrow$ | Top-5 $\uparrow$ | NLL $\downarrow$ | ECE $\downarrow$ | MCE $\downarrow$ | Brier $\downarrow$ | Fail AUROC (MSP) | Near OOD Ent (C100 / TinyIN) | Far OOD Ent (SVHN / MNIST) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scalable TAGI (analytical)** | 1 | 94.97% | 99.81% | 0.1715 | 0.0208 | 0.1620 | 0.0767 | 0.9412 | 0.8961 / 0.8884 | 0.9450 / 0.9457 |
| PyTorch SGD (`s0`) | 1 | 95.16% | 99.88% | 0.1870 | 0.0267 | 0.4914 | 0.0786 | 0.9277 | 0.8828 / 0.8798 | 0.9491 / 0.9482 |
| PyTorch SGD (5-seed mean) | 1 | 95.00% ± 0.18% | 99.86% | 0.1881 | 0.0273 | 0.3047 | 0.0800 | 0.9331 | 0.8825 / 0.8806 | 0.9417 / 0.9362 |
| PyTorch IVON (`at_mean`) | 1 | 94.29% | 99.80% | 0.2962 | 0.0419 | 0.3689 | 0.0962 | 0.9288 | 0.8618 / 0.8547 | 0.9112 / 0.9336 |
| PyTorch IVON (`32-MC`) | 32 | 94.19% | 99.84% | 0.1791 | 0.0098 | 0.0916 | 0.0857 | 0.9384 | 0.8960 / 0.8846 | 0.9408 / 0.9380 |
| PyTorch MC-Dropout (`32-MC`) | 32 | 94.98% | 99.89% | 0.1672 | 0.0168 | 0.2853 | 0.0771 | 0.9375 | 0.8896 / 0.8854 | 0.9483 / 0.9588 |
| PyTorch Deep Ensemble (`5x SGD`) | 5 | 95.84% | 99.93% | 0.1278 | 0.0093 | 0.3604 | 0.0615 | 0.9510 | 0.9118 / 0.9044 | 0.9673 / 0.9554 |

### CIFAR-100 (`45k/5k/10k`, 200 Epochs, `test_final`)

| Method | Test Passes | Top-1 $\uparrow$ | Top-5 $\uparrow$ | NLL $\downarrow$ | ECE $\downarrow$ | MCE $\downarrow$ | Brier $\downarrow$ | Fail AUROC (MSP) | Near OOD Ent (C10 / TinyIN) | Far OOD Ent (SVHN / MNIST) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scalable TAGI (analytical)** | 1 | 76.65% | 94.44% | 0.8955 | 0.0757 | 0.1882 | 0.3371 | 0.8725 | 0.7885 / 0.7977 | 0.8629 / 0.7214 |
| PyTorch SGD (`s0`) | 1 | 77.17% | 93.40% | 0.9399 | 0.0489 | 0.1235 | 0.3270 | 0.8688 | 0.7903 / 0.8089 | 0.8627 / 0.7265 |
| PyTorch SGD (5-seed mean) | 1 | 77.38% ± 0.27% | 93.72% | 0.9215 | 0.0490 | 0.1377 | 0.3236 | 0.8705 | 0.7934 / 0.8103 | 0.8363 / 0.7521 |
| PyTorch IVON (`at_mean`) | 1 | 75.09% | 92.70% | 1.1998 | 0.1377 | 0.3198 | 0.3822 | 0.8686 | 0.7704 / 0.7869 | 0.7672 / 0.7588 |
| PyTorch IVON (`32-MC`) | 32 | 75.21% | 93.06% | 0.9184 | 0.0367 | 0.0949 | 0.3455 | 0.8675 | 0.7866 / 0.8018 | 0.7773 / 0.7854 |
| PyTorch MC-Dropout (`32-MC`) | 32 | 76.70% | 93.73% | 0.8875 | 0.0370 | 0.1290 | 0.3297 | 0.8686 | 0.7881 / 0.8021 | 0.8422 / 0.7765 |
| PyTorch Deep Ensemble (`5x SGD`) | 5 | 80.20% | 95.24% | 0.7766 | 0.0477 | 0.1658 | 0.2845 | 0.8784 | 0.8136 / 0.8331 | 0.8581 / 0.7626 |
