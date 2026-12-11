#!/bin/bash
# State probe (scripts/state_probe.py), no world-model training: fit small readouts h -> occupancy on posterior- and
# on prior-rollout states (train split), test them on prior-rollout states of validation cars, next to the decoder.
#   CKPT=runs/ab_inv4_01/last.pt sbatch scripts/hpc/state_probe.sbatch
#   CKPT=runs/cnn_det/best.pt TAG=det sbatch scripts/hpc/state_probe.sbatch
# Output: runs/encoder_eval/state_probe_$TAG/state_probe.{txt,csv}  (numbers only)
#SBATCH --job-name=state_probe
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=runs/state_probe_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
CKPT=${CKPT:-runs/ab_inv4_01/last.pt}; TAG=${TAG:-v4}
O=runs/encoder_eval/state_probe_$TAG; mkdir -p "$O"
git log --oneline -1 | tee "$O/commit.txt"
python scripts/state_probe.py --cache $ROOT/round_cache --data_dir ${DATA:-$ROOT/round_data} --ckpt $CKPT \
  --n_train ${N_TRAIN:-2000} --epochs ${EPOCHS:-3} --n_windows 500 --out "$O/state_probe.csv" | tee "$O/state_probe.txt"
echo "done $(date)"
