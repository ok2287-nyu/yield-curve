#!/bin/bash
# Diffusion prior on the frozen v4 world model, then v4 (Gaussian prior) vs v4 + diffusion prior on the existing
# measures. The world model's weights are identical in both checkpoints: the prior is the only change.
#   sbatch scripts/hpc/dp_train.sbatch                    # train (20k steps) + evaluate
#   sbatch --export=ALL,SKIP_TRAIN=1 scripts/hpc/dp_train.sbatch   # evaluate an existing runs/$RUN/last.pt
# Optional: RUN (default ab_inv4_dp), WM (default runs/ab_inv4_01/last.pt), STEPS (default 20000).
# Output: runs/$RUN/{last.pt,log.csv}, runs/$RUN/eval_*.txt, runs/dp_%j.out
#SBATCH --job-name=dp_train
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=10:00:00
#SBATCH --output=runs/dp_%j.out
set -euo pipefail
source /scratch/ok2287/yield/venv/bin/activate && cd /scratch/ok2287/yield/roundabout_wm
export PYTHONUNBUFFERED=1
RUN=${RUN:-ab_inv4_dp}; WM=${WM:-runs/ab_inv4_01/last.pt}; STEPS=${STEPS:-20000}
C="--cache ../round_cache"; D="--data_dir ../round_data"
if [ -z "${SKIP_TRAIN:-}" ]; then
  python -u scripts/train_dprior.py $C --wm "$WM" --run "$RUN" --steps "$STEPS" --workers 10
fi
DP=runs/$RUN/last.pt
echo "== 1. fading and sharpness at 1 / 2 / 4 s (one prior sample, 500 val windows) $(date)"
python scripts/eval_sharpness.py $C --ckpts "$WM" "$DP" | tee runs/$RUN/eval_sharpness.txt
echo "== 2. stopped road users: does the prior IMAGINE who starts? (8 prior rollouts per window) $(date)"
python scripts/yield_starts.py $C $D --ckpts "$WM" "$DP" --n_windows 3000 --k 8 | tee runs/$RUN/eval_yield_starts.txt
echo "== 3. the leash: action gain at 1 / 2 s (should be unchanged: h is the same) $(date)"
python scripts/action_gain.py $C $D --ckpts "$WM" "$DP" --n_windows 300 | tee runs/$RUN/eval_action_gain.txt
echo "done $(date)"
