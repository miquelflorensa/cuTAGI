#!/usr/bin/env bash
# Strictly READ-ONLY diagnostic script for Compute Canada / Alliance Canada (Narval).
# Safe to run on the login node: inspects quotas, modules, and existing ImageNet paths
# WITHOUT creating, modifying, or deleting any file in shared/project directories.
set -euo pipefail

echo "=== 1. User, Host & Quotas ==="
whoami
hostname
echo "HOME=$HOME"
echo "SCRATCH=${SCRATCH:-unset}"
echo "PROJECT=${PROJECT:-unset}"
command -v diskusage_report >/dev/null 2>&1 && diskusage_report || true

echo ""
echo "=== 2. Searching Read-Only for Existing ImageNet-1k Copies ==="
for base in "${SCRATCH:-}" "${PROJECT:-}" "/project" "$HOME"; do
  [ -n "$base" ] && [ -d "$base" ] || continue
  find "$base" -maxdepth 4 \( -iname "*imagenet*" -o -iname "ILSVRC2012*" \) 2>/dev/null | head -n 30 || true
done

echo ""
echo "=== 3. Available SLURM Accounts ==="
command -v sacctmgr >/dev/null 2>&1 && sacctmgr -n show assoc user="$USER" format=Account%25 || true

echo ""
echo "=== 4. Relevant Toolchain Modules ==="
if command -v module >/dev/null 2>&1; then
  module avail cuda 2>&1 | tail -n 15 || true
  module avail cmake 2>&1 | tail -n 10 || true
  module avail python 2>&1 | tail -n 10 || true
fi
