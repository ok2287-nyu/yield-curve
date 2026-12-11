#!/bin/bash
# Probe ladder on existing checkpoints, no training: zero z, another window's posterior latents, spatially and
# temporally shuffled posterior latents, and a single posterior refresh after 5 / 10 / 15 prior steps (printed just
# before and after it). Same 500 validation windows and seed as the ladder in encoder_eval.sbatch.
#   sbatch scripts/hpc/ladder_probes.sbatch                                        # v4 and the global-latent model
#   CKPTS="runs/ab_inv4_01/last.pt" TAG=v4 sbatch scripts/hpc/ladder_probes.sbatch
# Output: runs/encoder_eval/probes_$TAG/ladder_probes.{txt,csv}  (numbers only)
#SBATCH --job-name=ladder_probes
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=runs/ladder_probes_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
CKPTS=${CKPTS:-"runs/ab_inv4_01/last.pt runs/ab_inv4_zg32/last.pt"}; TAG=${TAG:-v4_zg32}
O=runs/encoder_eval/probes_$TAG; mkdir -p "$O"
git log --oneline -1 | tee "$O/commit.txt"
python scripts/ladder.py --cache $ROOT/round_cache --data_dir ${DATA:-$ROOT/round_data} --ckpts $CKPTS \
  --n_windows 500 --k 4 --probes --out "$O/ladder_probes.csv" | tee "$O/ladder_probes.txt"
echo "done $(date)"
