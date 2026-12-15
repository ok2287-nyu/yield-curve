#!/bin/bash
# E1-mu-B step 1: oracle latents on training windows, one shard per array task (CPU partition, boots instantly).
#   sbatch --array=0-7 scripts/hpc/oracle_targets.sbatch
# Overrides: CKPT (default v4), OUT, N (windows in total), VARIANT (all), EXTRA (more flags, e.g. DAgger:
#   EXTRA="--student_ckpt runs/e1mu_B/last.pt" OUT=runs/oracle_targets_dagger).
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --job-name=otarget
#SBATCH --output=runs/otarget_%A_%a.out
set -euo pipefail
cd /scratch/ok2287/yield/roundabout_wm
source ../venv/bin/activate
export PYTHONUNBUFFERED=1
CKPT=${CKPT:-runs/ab_inv4_01/last.pt}
OUT=${OUT:-runs/oracle_targets_v4}
N=${N:-4000}
VARIANT=${VARIANT:-all}
NSH=${SLURM_ARRAY_TASK_COUNT:-1}
mkdir -p "$OUT"
python scripts/oracle_targets.py --cache ../round_cache --ckpt "$CKPT" --out_dir "$OUT" --n_windows "$N" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" --n_shards "$NSH" --variant "$VARIANT" --iters 40 --lr 0.1 --lam 1e-3 ${EXTRA:-}
