#!/bin/bash
# Yield-line metrics (scripts/yield_line_eval.py) on entry windows of SPLIT (default val), both referees:
# human, the v4 / anchor planners, the v4 / anchor policies. Ring and critical gap are fitted on train (deterministic,
# so both referees use the same t_c).
#   sbatch scripts/hpc/yield_line.sbatch                                          # val
#   sbatch --export=ALL,SPLIT=test --job-name=yl_test scripts/hpc/yield_line.sbatch   # test, once
# Output: runs/yield_line/<split>_{replay,react}.txt + _episodes.csv, _entries.csv, _ring.json
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --job-name=yl_eval
#SBATCH --output=runs/yield_line/slurm_%j.out
set -euo pipefail
source /scratch/ok2287/yield/venv/bin/activate && cd /scratch/ok2287/yield/roundabout_wm
export PYTHONUNBUFFERED=1
SPLIT=${SPLIT:-val}; mkdir -p runs/yield_line
C="--cache ../round_cache --data_dir ../round_data --split $SPLIT --max_windows 300 --horizon 30 --policies human
   --ckpts runs/ab_inv4_01/last.pt runs/ab_anchor/last.pt --planners mpc
   --policy_ckpts runs/pol_v4/best.pt runs/pol_anchor/best.pt"
for R in "" "--reactive"; do T=$([ -z "$R" ] && echo replay || echo react)
  echo "== $SPLIT $T $(date)"
  python scripts/yield_line_eval.py $C $R --out runs/yield_line/${SPLIT}_$T 2>&1 | tee runs/yield_line/${SPLIT}_$T.txt
done
echo "done $(date)"
