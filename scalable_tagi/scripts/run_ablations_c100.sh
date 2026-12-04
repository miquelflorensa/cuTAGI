#!/usr/bin/env bash
# Reproduce the 7-row leak-free (45k train / 5k val / 10k test) CIFAR-100 ResNet-18
# component ablation table for Scalable TAGI (60 epochs, raw unscaled evaluation).
set -euo pipefail

PYTHON="${PYTHON:-python}"
BUILD_DIR="${BUILD_DIR:-$(pwd)/build}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-$HOME/data}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/runs/ablations_c100}"
SEED="${SEED:-0}"

export PYTHONPATH="${BUILD_DIR}:${REPO_DIR}:${PYTHONPATH:-}"
mkdir -p "$OUT_DIR"

BASE=(
  --dataset cifar100 --epochs 60 --batch_size 128 --val_batch_size 256
  --val_split 5000 --seed "$SEED" --data_root "$DATA_ROOT"
  --g 1.0 --g_norm 0.1 --g_head 1.0
  --eta 0.03 --eta_final 0.0 --eta_sched hold@0.65
  --tf32 1 --run_full_uq 1 --skip_pruning 0 --out_dir "$OUT_DIR"
)

run() {
  local tag="$1"; shift
  echo "=== Running $tag ==="
  "$PYTHON" -u -m scalable_tagi.train_vision --tag "$tag" "${BASE[@]}" "$@" \
    2>&1 | tee "$OUT_DIR/${tag}.log"
}

run C100_E60_val5k_full        --act mixture_relu --lowrank_cov 1 --exact_rank1 1 --retract 1 --calib_steps 10 --head_prior 1
run C100_E60_val5k_diagCat     --act mixture_relu --lowrank_cov 1 --exact_rank1 0 --retract 1 --calib_steps 10 --head_prior 1
run C100_E60_val5k_diagBN      --act mixture_relu --lowrank_cov 0 --exact_rank1 1 --retract 1 --calib_steps 10 --head_prior 1
run C100_E60_val5k_relu        --act relu         --lowrank_cov 1 --exact_rank1 1 --retract 1 --calib_steps 10 --head_prior 1
run C100_E60_val5k_noRetract   --act mixture_relu --lowrank_cov 1 --exact_rank1 1 --retract 0 --calib_steps 10 --head_prior 1
run C100_E60_val5k_noHeadPrior --act mixture_relu --lowrank_cov 1 --exact_rank1 1 --retract 1 --calib_steps 10 --head_prior 0
run C100_E60_val5k_noQ0        --act mixture_relu --lowrank_cov 1 --exact_rank1 1 --retract 1 --calib_steps 0  --head_prior 1
