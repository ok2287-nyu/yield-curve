#!/bin/bash
# Spatial vs global latent (PPUU's design). Hypothesis: our 8x8x8 spatial z gives the posterior one slot per 6 m cell,
# so the dynamics store "this car is still here" in z, and a factorised Gaussian prior cannot give it back -> cars
# fade in prior rollouts (kept ~0.6 at 4 s) while posterior rollouts keep them (~1.0). PPUU's z is ONE vector of 32
# numbers for the whole scene (pytorch-PPUU train_fm.py -nz 32; z_expander MLP onto the feature map), which has little
# room for car-by-car corrections. Prediction: fewer cars lost at 4 s with --z_global 32.
#
# ONE change against v4 (ab_inv4_01): --z_global 32. Same recipe (rebuilt from runs/ab_inv4_01/args.json), same
# deterministic stage 1 (its init_from: the latent is not used in stage 1, so it does not need retraining).
# Then every evaluation of the report for v4 and the new model side by side (encoder_eval.sbatch).
#   sbatch scripts/hpc/zglobal_v4.sbatch
#   NZ=8 RUN=ab_inv4_zg8 sbatch scripts/hpc/zglobal_v4.sbatch      # a smaller global latent
# Output: runs/$RUN/ (training), runs/encoder_eval/$RUN/ (evaluations)
#SBATCH --job-name=zglobal
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=runs/zglobal_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
REF=${REF:-ab_inv4_01}; NZ=${NZ:-32}; RUN=${RUN:-ab_inv4_zg$NZ}
if [ -z "${SKIP_TRAIN:-}" ]; then
  R=$(python scripts/recipe_args.py runs/$REF/args.json --skip z_global transition residual)
  echo "== stage 2, v4 recipe + --z_global $NZ $(date): $R"
  python -u scripts/train_wm.py --cache $ROOT/round_cache --run "$RUN" --workers 10 $R --z_global $NZ
fi
echo "== evaluations $(date)"
CKPTS="runs/$REF/last.pt runs/$RUN/last.pt" TAG="$RUN" bash scripts/hpc/encoder_eval.sbatch
echo "done $(date)"
