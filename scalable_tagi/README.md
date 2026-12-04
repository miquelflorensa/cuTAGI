# Scalable TAGI (`feat/scalable-tagi`)

Unified, gradient-free analytical Gaussian inference (**Scalable TAGI**) across deep CNNs (ResNet-18 on CIFAR-10, CIFAR-100, ImageNet-1k) and causal Transformers (GPT-2 on FineWeb-Edu, $V = 50{,}257$), governed by two physical quantities $(g, \eta(t))$:

1. **Exact Rank-1 Multinomial Observation Model** (`OutputUpdater.update_categorical(..., exact_rank1=True)`)
2. **Exact Rank-2 Normalization Cross-Covariance** (`BatchNorm2d`, `RMSNorm`, `LayerNorm` with `lowrank_cov=True`)
3. **Shifted Moment-Matching Softmax** (`ClosedFormSoftmax`, `MultiheadAttention` with `attn_cfsoftmax=True`)
4. **Layer-Local KL-Constrained RTS Smoothing** (`Sequential.step_scalable(eta, g, head_prior_pull, calib_steps, retract)`) with $Q_0$ energy calibration, per-row spherical retraction, and exact fractional Gaussian head prior conditioning.

See [`RESULTS.md`](./RESULTS.md) for the complete benchmark and ablation tables, and [`results/`](./results/) for all archived JSON summaries.

---

## 1. Build & Verification

```bash
# Example build (set CMAKE_CUDA_ARCHITECTURES="120" for RTX 5090, or "80;90" for A100/H100)
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="120" \
  -DPYTHON_EXECUTABLE="$(which python)" \
  -DPython_EXECUTABLE="$(which python)"
cmake --build build -j

export PYTHONPATH="$(pwd)/build:$(pwd):${PYTHONPATH:-}"

# Run all 15 CPU + CUDA unit tests (Rank-1 Multinomial + Scalable TAGI + Conv2d/AvgPool2d parity)
python -m unittest \
  test/py_unit/test_lowrank_cov_categorical.py \
  test/py_unit/test_scalable_tagi.py
```

---

## 2. Reproducing All Experiments

All vision evaluations use a deterministic, **leak-free stratified `45k / 5k / 10k` train/val/test split** (`--val_split 5000`) and report **strictly raw, unscaled native Bayesian predictions** (no Temperature Scaling).

| Experiment | Script |
| :--- | :--- |
| **7-Row CIFAR-100 Component Ablations** (`full`, `diagCat`, `diagBN`, `relu`, `noRetract`, `noHeadPrior`, `noQ0`) | `bash scalable_tagi/scripts/run_ablations_c100.sh` |
| **200-Epoch CIFAR-10 & CIFAR-100** (supports `SEEDS="0 1 2 3 4"`) | `bash scalable_tagi/scripts/run_vision_200ep.sh` |
| **GPT-2 FineWeb-Edu 100k + 10k Ablations** (`noQ0`, `diagCat`) | `bash scalable_tagi/scripts/run_gpt2.sh` |
| **ImageNet-1k ResNet-18 (Local Verification)** | `bash scalable_tagi/scripts/run_imagenet1k.sh` |
| **ImageNet-1k ResNet-18 (90 ep on Narval SLURM)** | `sbatch scalable_tagi/scripts/narval_imagenet1k_90ep.slurm` |

Regenerate [`RESULTS.md`](./RESULTS.md) directly from `scalable_tagi/results/`:

```bash
python scalable_tagi/scripts/generate_results_md.py
```

---

## 3. Running 90-Epoch ImageNet-1k Safely on Compute Canada / Narval

The Narval scripts are designed so they **never write to any shared professor or `$PROJECT` directory**:

1. **Read-only cluster check (on the Narval login node):**
   ```bash
   bash scalable_tagi/scripts/narval_setup_check.sh
   ```
   This checks your SLURM allocation (`def-...`), CUDA/CMake/Python modules, and locates any existing read-only ImageNet-1k copy without modifying anything.
2. **Submit chained 24-hour auto-resuming jobs (all outputs go strictly to `$SCRATCH/scalable_tagi/`):**
   ```bash
   export IMAGENET_SRC=/path/to/readonly/imagenet
   j1=$(sbatch --parsable --account=def-YOUR_PI scalable_tagi/scripts/narval_imagenet1k_90ep.slurm)
   j2=$(sbatch --parsable --account=def-YOUR_PI --dependency=afterany:$j1 scalable_tagi/scripts/narval_imagenet1k_90ep.slurm)
   j3=$(sbatch --parsable --account=def-YOUR_PI --dependency=afterany:$j2 scalable_tagi/scripts/narval_imagenet1k_90ep.slurm)
   ```
   Each job stages ImageNet-1k read-only into node-local NVMe (`$SLURM_TMPDIR/imagenet`), saves a full checkpoint every epoch (`--ckpt_every 1`), and automatically resumes from `${TAG}_latest.{bin,meta.json}` on the next job.

---

## 4. Package Layout

```text
scalable_tagi/
├── models.py          # ResNet-18 (CIFAR/TinyIN/ImageNet-1k) & GPT-2 builders
├── data.py            # Leak-free stratified splits, $SLURM_TMPDIR, Near/Far OOD loaders
├── metrics.py         # Raw calibration, Failure Prediction (AURC/SelAcc), OOD, Bayesian pruning
├── train_vision.py    # Unified Vision training + checkpointing + full UQ evaluation
├── train_gpt2.py      # Unified GPT-2 FineWeb-Edu training + calibration + sampling
├── eval_uq.py         # Standalone checkpoint UQ/OOD/pruning evaluator
├── scripts/           # Reproducible local & Narval SLURM experiment scripts
├── results/           # Compact archived JSON summaries (~1.6 MB; no binary checkpoints)
├── RESULTS.md         # Auto-generated benchmark & ablation summary tables
└── README.md          # This file
```
