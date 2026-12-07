#!/usr/bin/env bash
set -euo pipefail

PY=/home/mf/cap-free/venv_baselines/bin/python
BASE=/home/mf/cap-free/baselines_pytorch
OUT=/home/mf/cap-free/runs_scalable/baselines
mkdir -p "$OUT"

echo "=== [1/3] CIFAR-10 ResNet-18 Baselines (45k/5k/10k, 200 ep, raw unscaled) ==="
for s in 0 1 2 3 4; do
  $PY -u "$BASE/train_vision_baselines.py" \
    --tag "C10_E200_val5k_sgd_s${s}" --method sgd --dataset cifar10 \
    --epochs 200 --batch_size 128 --val_batch_size 256 --val_split 5000 --val_split_seed 42 \
    --seed "$s" --lr 0.1 --weight_decay 5e-4 --out_dir "$OUT"
done

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C10_E200_val5k_ens5_final" --method ensemble --dataset cifar10 \
  --val_batch_size 256 --val_split 5000 --val_split_seed 42 --out_dir "$OUT" \
  --ensemble_ckpts "$OUT/C10_E200_val5k_sgd_s0_final.pt,$OUT/C10_E200_val5k_sgd_s1_final.pt,$OUT/C10_E200_val5k_sgd_s2_final.pt,$OUT/C10_E200_val5k_sgd_s3_final.pt,$OUT/C10_E200_val5k_sgd_s4_final.pt"

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C10_E200_val5k_ens5_best" --method ensemble --dataset cifar10 \
  --val_batch_size 256 --val_split 5000 --val_split_seed 42 --out_dir "$OUT" \
  --ensemble_ckpts "$OUT/C10_E200_val5k_sgd_s0_best.pt,$OUT/C10_E200_val5k_sgd_s1_best.pt,$OUT/C10_E200_val5k_sgd_s2_best.pt,$OUT/C10_E200_val5k_sgd_s3_best.pt,$OUT/C10_E200_val5k_sgd_s4_best.pt"

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C10_E200_val5k_mcdrop_s0" --method mcdropout --dataset cifar10 \
  --epochs 200 --batch_size 128 --val_batch_size 256 --val_split 5000 --val_split_seed 42 \
  --seed 0 --lr 0.1 --weight_decay 5e-4 --drop_p 0.1 --mc_samples 32 --out_dir "$OUT"

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C10_E200_val5k_ivon_s0" --method ivon --dataset cifar10 \
  --epochs 200 --batch_size 128 --val_batch_size 256 --val_split 5000 --val_split_seed 42 \
  --seed 0 --lr 0.2 --weight_decay 2e-4 --ivon_hess_init 0.5 --mc_samples 32 --out_dir "$OUT"

echo "=== [2/3] CIFAR-100 ResNet-18 Baselines (45k/5k/10k, 200 ep, raw unscaled) ==="
for s in 0 1 2 3 4; do
  $PY -u "$BASE/train_vision_baselines.py" \
    --tag "C100_E200_val5k_sgd_s${s}" --method sgd --dataset cifar100 \
    --epochs 200 --batch_size 128 --val_batch_size 256 --val_split 5000 --val_split_seed 42 \
    --seed "$s" --lr 0.1 --weight_decay 5e-4 --out_dir "$OUT"
done

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C100_E200_val5k_ens5_final" --method ensemble --dataset cifar100 \
  --val_batch_size 256 --val_split 5000 --val_split_seed 42 --out_dir "$OUT" \
  --ensemble_ckpts "$OUT/C100_E200_val5k_sgd_s0_final.pt,$OUT/C100_E200_val5k_sgd_s1_final.pt,$OUT/C100_E200_val5k_sgd_s2_final.pt,$OUT/C100_E200_val5k_sgd_s3_final.pt,$OUT/C100_E200_val5k_sgd_s4_final.pt"

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C100_E200_val5k_ens5_best" --method ensemble --dataset cifar100 \
  --val_batch_size 256 --val_split 5000 --val_split_seed 42 --out_dir "$OUT" \
  --ensemble_ckpts "$OUT/C100_E200_val5k_sgd_s0_best.pt,$OUT/C100_E200_val5k_sgd_s1_best.pt,$OUT/C100_E200_val5k_sgd_s2_best.pt,$OUT/C100_E200_val5k_sgd_s3_best.pt,$OUT/C100_E200_val5k_sgd_s4_best.pt"

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C100_E200_val5k_mcdrop_s0" --method mcdropout --dataset cifar100 \
  --epochs 200 --batch_size 128 --val_batch_size 256 --val_split 5000 --val_split_seed 42 \
  --seed 0 --lr 0.1 --weight_decay 5e-4 --drop_p 0.1 --mc_samples 32 --out_dir "$OUT"

$PY -u "$BASE/train_vision_baselines.py" \
  --tag "C100_E200_val5k_ivon_s0" --method ivon --dataset cifar100 \
  --epochs 200 --batch_size 128 --val_batch_size 256 --val_split 5000 --val_split_seed 42 \
  --seed 0 --lr 0.2 --weight_decay 2e-4 --ivon_hess_init 0.5 --mc_samples 32 --out_dir "$OUT"

echo "=== [3/3] GPT-2 FineWeb-Edu 100k AdamW Baseline (4L/8H/768D, FFN=1024, V=50257) ==="
$PY -u "$BASE/train_gpt2_baseline.py" \
  --tag "GPT2_100k_adamw_s44" --steps 100000 --batch_size 16 --seq_len 64 \
  --num_layers 4 --embed_dim 768 --num_heads 8 --ffn_hidden 1024 \
  --lr 3e-4 --min_frac 0.1 --warmup_steps 1000 --weight_decay 0.1 --grad_clip 1.0 \
  --seed 44 --log_every 2000 --eval_every 5000 --eval_iters 50 --out_dir "$OUT"

echo "=== ALL PYTORCH BASELINES COMPLETE ==="
