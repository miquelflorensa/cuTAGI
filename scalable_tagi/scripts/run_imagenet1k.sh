#!/usr/bin/env bash
# Reproduce local ImageNet-1k ResNet-18 verification (default 3 epochs, resumable).
set -euo pipefail

PYTHON="${PYTHON:-python}"
BUILD_DIR="${BUILD_DIR:-$(pwd)/build}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-$HOME/data}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/runs/in1k}"
EPOCHS="${EPOCHS:-3}"
ETA_SCHED="${ETA_SCHED:-const}"
ETA_FINAL="${ETA_FINAL:-0.01}"
TAG="${TAG:-IN1K_E${EPOCHS}_scalable_g010_B128_eta001}"

export PYTHONPATH="${BUILD_DIR}:${REPO_DIR}:${PYTHONPATH:-}"
mkdir -p "$OUT_DIR"

RESUME_ARGS=()
if [ -f "$OUT_DIR/${TAG}_latest.meta.json" ] && [ -f "$OUT_DIR/${TAG}_latest.bin" ]; then
  echo "Resuming from $OUT_DIR/${TAG}_latest"
  RESUME_ARGS=(--resume "$OUT_DIR/${TAG}_latest")
fi

"$PYTHON" -u -m scalable_tagi.train_vision \
  --tag "$TAG" --dataset imagenet --epochs "$EPOCHS" --batch_size 128 --val_batch_size 128 \
  --val_split 0 --seed 0 --data_root "$DATA_ROOT" \
  --g 0.1 --g_norm 0.1 --g_head 1.0 --eta 0.01 --eta_final "$ETA_FINAL" --eta_sched "$ETA_SCHED" \
  --act mixture_relu --lowrank_cov 1 --exact_rank1 1 --retract 1 --calib_steps 10 \
  --head_prior 1 --tf32 1 --log_every 1000 --ckpt_every 1 --run_full_uq 1 --skip_pruning 1 \
  --out_dir "$OUT_DIR" "${RESUME_ARGS[@]}" \
  2>&1 | tee -a "$OUT_DIR/${TAG}.log"
