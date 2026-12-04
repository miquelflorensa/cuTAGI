#!/usr/bin/env bash
# Reproduce GPT-2 (4L/8H/768D, V=50,257) on FineWeb-Edu:
#   - 100k-step Scalable TAGI run (cosine eta: 0.01 -> 0.001)
#   - 10k-step reference + noQ0 and diagCat Transformer ablations
set -euo pipefail

PYTHON="${PYTHON:-python}"
BUILD_DIR="${BUILD_DIR:-$(pwd)/build}"
REPO_DIR="${REPO_DIR:-$(pwd)}"
DATA_DIR="${DATA_DIR:-$HOME/data/fineweb_200m}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/runs/gpt2}"

export PYTHONPATH="${BUILD_DIR}:${REPO_DIR}:${PYTHONPATH:-}"
mkdir -p "$OUT_DIR"

COMMON=(
  --data_dir "$DATA_DIR" --batch_size 16 --seq_len 64
  --num_layers 4 --embed_dim 768 --num_heads 8 --ffn_hidden 1024
  --g 0.5 --g_norm 0.5 --g_head 1.0 --embed_scale 0.15 --head_bias 1
  --act relu --eta 0.01 --retract 1 --lowrank_cov 1 --attn_cfsoftmax 1 --tf32 1
  --eval_iters 50 --out_dir "$OUT_DIR"
)

echo "=== [1/4] GPT-2 100k Scalable TAGI ==="
"$PYTHON" -u -m scalable_tagi.train_gpt2 --tag GPT2_100k_scalable_g05_eta001 \
  "${COMMON[@]}" --steps 100000 --log_every 2000 --eval_every 5000 --sample_every 25000 \
  --eta_sched cos --min_frac 0.1 --calib_steps 1 --exact_rank1 1 \
  2>&1 | tee "$OUT_DIR/GPT2_100k_scalable_g05_eta001.log"

echo "=== [2/4] GPT-2 10k Reference ==="
"$PYTHON" -u -m scalable_tagi.train_gpt2 --tag GPT2_10k_scalable_g05_eta001 \
  "${COMMON[@]}" --steps 10000 --log_every 2000 --eval_every 2000 --sample_every 10000 \
  --eta_sched const --calib_steps 1 --exact_rank1 1 \
  2>&1 | tee "$OUT_DIR/GPT2_10k_scalable_g05_eta001.log"

echo "=== [3/4] GPT-2 10k Ablation: noQ0 ==="
"$PYTHON" -u -m scalable_tagi.train_gpt2 --tag GPT2_10k_val_noQ0 \
  "${COMMON[@]}" --steps 10000 --log_every 2000 --eval_every 2000 --sample_every 10000 \
  --eta_sched const --calib_steps 0 --exact_rank1 1 \
  2>&1 | tee "$OUT_DIR/GPT2_10k_val_noQ0.log"

echo "=== [4/4] GPT-2 10k Ablation: diagCat ==="
"$PYTHON" -u -m scalable_tagi.train_gpt2 --tag GPT2_10k_val_diagCat \
  "${COMMON[@]}" --steps 10000 --log_every 2000 --eval_every 2000 --sample_every 10000 \
  --eta_sched const --calib_steps 1 --exact_rank1 0 \
  2>&1 | tee "$OUT_DIR/GPT2_10k_val_diagCat.log"
