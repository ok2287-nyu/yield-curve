#!/bin/bash
# Vehicle-removal probe (scripts/removal_probe.py), no training: erase one observed car from the warm-up, roll out
# with the prior mean, and follow how much of it is left in the state h (dh, and whether it moves with the car) and
# in the picture (drawn). Deterministic stage 1 vs v4 vs open-loop B vs the global latent, same 500 windows.
#   sbatch scripts/hpc/removal_probe.sbatch
#   CKPTS="runs/ab_inv4_01/last.pt runs/ab_inv4_ol20b4/last.pt" TAG=v4_D sbatch scripts/hpc/removal_probe.sbatch
# Output: runs/encoder_eval/removal_$TAG/removal_probe.{txt,csv}  (numbers only)
#SBATCH --job-name=removal_probe
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=runs/removal_probe_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
CKPTS=${CKPTS:-"runs/cnn_det/best.pt runs/ab_inv4_01/last.pt runs/ab_inv4_ol20/last.pt runs/ab_inv4_zg32/last.pt"}
TAG=${TAG:-det_v4_ol20_zg32}
O=runs/encoder_eval/removal_$TAG; mkdir -p "$O"
git log --oneline -1 | tee "$O/commit.txt"
python scripts/removal_probe.py --cache $ROOT/round_cache --data_dir ${DATA:-$ROOT/round_data} --ckpts $CKPTS \
  --n_windows 500 --out "$O/removal_probe.csv" | tee "$O/removal_probe.txt"
echo "done $(date)"
