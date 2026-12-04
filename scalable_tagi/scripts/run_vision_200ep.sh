#!/usr/bin/env bash
# Reproduce leak-free (45k train / 5k val / 10k test) 200-epoch ResNet-18 benchmarks
# on CIFAR-10 and CIFAR-100. Override SEEDS="0 1 2 3 4" for 5-seed paper runs.
set -euo pipefail

PYTHON="${PYTHON:-python}"
BUILD_DIR="${BUILD_DIR:-$(pwd)/build}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-$HOME/data}"
OUT_ROOT="${OUT_ROOT:-$REPO_DIR/runs}"
SEEDS="${SEEDS:-0}"
VAL_SPLIT="${VAL_SPLIT:-5000}"

export PYTHONPATH="${BUILD_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

for ds in cifar10 cifar100; do
  short=$([ "$ds" = "cifar10" ] && echo "C10" || echo "C100")
  out_dir="$OUT_ROOT/${short,,}_val5k"
  mkdir -p "$out_dir"
  for seed in $SEEDS; do
    tag="${short}_E200_val5k_s${seed}"
    echo "=== Running $tag ==="
    "$PYTHON" -u -m scalable_tagi.train_vision \
      --tag "$tag" --dataset "$ds" --epochs 200 --batch_size 128 --val_batch_size 256 \
      --val_split "$VAL_SPLIT" --seed "$seed" --data_root "$DATA_ROOT" \
      --g 1.0 --g_norm 0.1 --g_head 1.0 --eta 0.03 --eta_final 0.0 --eta_sched hold@0.65 \
      --act mixture_relu --lowrank_cov 1 --exact_rank1 1 --retract 1 --calib_steps 10 \
      --head_prior 1 --tf32 1 --ckpt_every 50 --run_full_uq 1 --skip_pruning 0 \
      --out_dir "$out_dir" 2>&1 | tee "$out_dir/${tag}.log"
  done
done
