#!/usr/bin/env bash
# =============================================================================
# Scalable TAGI — ResNet-18 ImageNet-1k (90 Epochs) on Compute Canada / Narval
# =============================================================================
# SAFETY GUARANTEE:
#   - NEVER writes to any shared professor / $PROJECT directory.
#   - Reads ImageNet-1k READ-ONLY from $IMAGENET_SRC and stages it into
#     ephemeral node-local NVMe ($SLURM_TMPDIR/imagenet/{train,val}).
#   - Writes ALL builds, logs, checkpoints, and JSONs strictly to your own
#     $SCRATCH/scalable_tagi/ directory.
#   - Automatically resumes from $OUT_DIR/${TAG}_latest.{bin,meta.json} so you
#     can chain multiple 24h SLURM jobs seamlessly (ckpt_every=1).
#
# USAGE:
#   1. Run `bash scalable_tagi/scripts/narval_setup_check.sh` on the login node
#      to find your SLURM account (`def-...`) and read-only ImageNet path.
#   2. Edit `--account=def-YOUR_PI` below (or pass `--account=...` to sbatch).
#   3. Submit (and optionally chain 3 jobs with afterany):
#        export IMAGENET_SRC=/path/to/readonly/imagenet
#        j1=$(sbatch --parsable --account=def-YOUR_PI scalable_tagi/scripts/narval_imagenet1k_90ep.slurm)
#        j2=$(sbatch --parsable --account=def-YOUR_PI --dependency=afterany:$j1 scalable_tagi/scripts/narval_imagenet1k_90ep.slurm)
#        j3=$(sbatch --parsable --account=def-YOUR_PI --dependency=afterany:$j2 scalable_tagi/scripts/narval_imagenet1k_90ep.slurm)
# =============================================================================
#SBATCH --job-name=tagi_in1k_90ep
#SBATCH --account=def-YOUR_PI
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

# ---- User-configurable paths (all writes go strictly inside $SCRATCH) ----
REPO_DIR="${REPO_DIR:-$SCRATCH/scalable_tagi/cuTAGI}"
BUILD_DIR="${BUILD_DIR:-$SCRATCH/scalable_tagi/build_narval}"
VENV_DIR="${VENV_DIR:-$SCRATCH/scalable_tagi/venv}"
OUT_DIR="${OUT_DIR:-$SCRATCH/scalable_tagi/runs/in1k}"
# IMAGENET_SRC may be:
#   (a) a directory containing `train/` and `val/` ImageFolder trees, OR
#   (b) a directory containing `ILSVRC2012_img_train.tar` & `ILSVRC2012_img_val.tar`, OR
#   (c) a single tarball `imagenet.tar` (containing `imagenet/train` & `imagenet/val`).
IMAGENET_SRC="${IMAGENET_SRC:-$SCRATCH/data/imagenet}"

TAG="${TAG:-IN1K_E90_scalable_g010_B128_eta001}"
EPOCHS="${EPOCHS:-90}"
SEED="${SEED:-0}"

mkdir -p "$OUT_DIR"

echo "=== Job $SLURM_JOB_ID on $(hostname) ($(date -u)) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---- 1. Load Alliance Canada modules ----
module --force purge
module load StdEnv/2023 gcc/12.3 cuda/12.2 cmake/3.27.7 python/3.11

# Activate user-local virtualenv in $SCRATCH
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtualenv in $VENV_DIR..."
  virtualenv --no-download "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  pip install --no-index --upgrade pip
  pip install --no-index numpy scipy torch torchvision pillow pybind11
else
  source "$VENV_DIR/bin/activate"
fi

# ---- 2. Build cuTAGI once inside $SCRATCH (A100=sm_80, H100=sm_90) ----
if [ ! -f "$BUILD_DIR/cutagi.cpython-"*.so ] && [ ! -f "$BUILD_DIR/pytagi/cutagi.cpython-"*.so ]; then
  echo "Building cuTAGI in $BUILD_DIR (CUDA arch 80;90)..."
  mkdir -p "$BUILD_DIR"
  cmake -S "$REPO_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="80;90" \
    -DPYTHON_EXECUTABLE="$(which python)" \
    -DPython_EXECUTABLE="$(which python)"
  cmake --build "$BUILD_DIR" -j "${SLURM_CPUS_PER_TASK:-8}"
fi

export PYTHONPATH="${BUILD_DIR}:${REPO_DIR}:${PYTHONPATH:-}"

# ---- 3. Stage ImageNet-1k READ-ONLY into node-local $SLURM_TMPDIR ----
# scalable_tagi/data.py automatically prefers $SLURM_TMPDIR/imagenet when present.
LOCAL_IN1K="$SLURM_TMPDIR/imagenet"
if [ ! -d "$LOCAL_IN1K/train" ] || [ ! -d "$LOCAL_IN1K/val" ]; then
  echo "Staging ImageNet-1k (read-only) from $IMAGENET_SRC -> $LOCAL_IN1K ..."
  mkdir -p "$LOCAL_IN1K"
  if [ -f "$IMAGENET_SRC" ]; then
    # Single archive containing imagenet/{train,val} or {train,val}
    tar -xf "$IMAGENET_SRC" -C "$SLURM_TMPDIR"
    if [ -d "$SLURM_TMPDIR/train" ] && [ ! -d "$LOCAL_IN1K/train" ]; then
      mv "$SLURM_TMPDIR/train" "$LOCAL_IN1K/train"
      mv "$SLURM_TMPDIR/val"   "$LOCAL_IN1K/val"
    fi
  elif [ -d "$IMAGENET_SRC/train" ] && [ -d "$IMAGENET_SRC/val" ]; then
    # Already-extracted ImageFolder directory (read-only copy to fast local NVMe)
    cp -r "$IMAGENET_SRC/train" "$LOCAL_IN1K/train"
    cp -r "$IMAGENET_SRC/val"   "$LOCAL_IN1K/val"
  elif [ -f "$IMAGENET_SRC/ILSVRC2012_img_train.tar" ] && [ -f "$IMAGENET_SRC/ILSVRC2012_img_val.tar" ]; then
    # Official ILSVRC2012 tarballs -> extract class folders in parallel
    mkdir -p "$LOCAL_IN1K/train" "$LOCAL_IN1K/val"
    tar -xf "$IMAGENET_SRC/ILSVRC2012_img_train.tar" -C "$LOCAL_IN1K/train"
    find "$LOCAL_IN1K/train" -name "*.tar" -print0 | xargs -0 -P "${SLURM_CPUS_PER_TASK:-8}" -I{} bash -c '
      f="$1"; d="${f%.tar}"; mkdir -p "$d"; tar -xf "$f" -C "$d"; rm -f "$f"
    ' _ {}
    tar -xf "$IMAGENET_SRC/ILSVRC2012_img_val.tar" -C "$LOCAL_IN1K/val"
    echo "NOTE: Ensure val/ is organized into 1000 wnid subfolders (ImageFolder format)."
  else
    echo "ERROR: Could not locate ImageNet-1k at IMAGENET_SRC=$IMAGENET_SRC" >&2
    exit 1
  fi
  echo "Staged ImageNet-1k classes: train=$(ls "$LOCAL_IN1K/train" | wc -l) val=$(ls "$LOCAL_IN1K/val" | wc -l)"
fi

# ---- 4. Auto-resume if a prior job wrote a checkpoint ----
RESUME_ARGS=()
if [ -f "$OUT_DIR/${TAG}_latest.meta.json" ] && [ -f "$OUT_DIR/${TAG}_latest.bin" ]; then
  echo "Auto-resuming from $OUT_DIR/${TAG}_latest"
  RESUME_ARGS=(--resume "$OUT_DIR/${TAG}_latest")
fi

# ---- 5. Launch Scalable TAGI ImageNet-1k ResNet-18 ----
python -u -m scalable_tagi.train_vision \
  --tag "$TAG" \
  --dataset imagenet \
  --epochs "$EPOCHS" \
  --batch_size 128 \
  --val_batch_size 128 \
  --val_split 0 \
  --seed "$SEED" \
  --num_workers "${SLURM_CPUS_PER_TASK:-10}" \
  --data_root "$SLURM_TMPDIR" \
  --g 0.1 \
  --g_norm 0.1 \
  --g_head 1.0 \
  --eta 0.01 \
  --eta_final 0.0 \
  --eta_sched hold@0.65 \
  --act mixture_relu \
  --lowrank_cov 1 \
  --exact_rank1 1 \
  --retract 1 \
  --calib_steps 10 \
  --head_prior 1 \
  --tf32 1 \
  --log_every 1000 \
  --ckpt_every 1 \
  --run_full_uq 1 \
  --skip_pruning 1 \
  --out_dir "$OUT_DIR" \
  "${RESUME_ARGS[@]}" \
  2>&1 | tee -a "$OUT_DIR/${TAG}.log"
