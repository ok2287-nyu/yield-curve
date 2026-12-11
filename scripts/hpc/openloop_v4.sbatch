#!/bin/bash
# Does the model fade because h never practises long runs of prior steps? (ladder, v4: one prior step is as good as
# a posterior step, but kept falls with the number of prior steps IN A ROW, 0.95 after 5 / 0.80 after 10 / 0.63 after
# 20, and one posterior step resets it; z-dropout p = 0.5 makes a run of 10 prior steps a 0.1 % event in training.)
# One change at a time against v4 (ab_inv4_01, the control: OL=0, BOK=1), same recipe, v4's loss ON, so the leash is
# measured too. Two runs, submitted as SEPARATE jobs (unequal lengths: never pair them on one 2-GPU node):
#   B, exposure only:        OL=0.2 BOK=1 RUN=ab_inv4_ol20   sbatch scripts/hpc/openloop_v4.sbatch
#   D, exposure + best-of-4: OL=0.2 BOK=4 RUN=ab_inv4_ol20b4 sbatch scripts/hpc/openloop_v4.sbatch
# EXTRA adds flags to the training command (last wins), e.g. EXTRA="--seed 1" RUN=ab_inv4_ol20b4_s1 for a second seed.
# (best-of-K only acts on open-loop sequences in this code, so "best-of without open loop" is not a separate run.
#  It is sequence-level: the closest of K whole rollouts gets the MSE, not the closest per frame.)
# Predictions, written before the runs: kept at 4 s from 0.63 to > 0.9 in both; sharpness about unchanged in B;
# lead gain must be checked (open-loop training without v4 gave the worst leash).
# Output: runs/$RUN/ (training), runs/encoder_eval/$RUN/ (every report evaluation, v4 next to it, + probe ladder)
#SBATCH --job-name=openloop
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=runs/openloop_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
REF=${REF:-ab_inv4_01}; OL=${OL:-0.2}; BOK=${BOK:-1}; RUN=${RUN:-ab_inv4_ol$(python -c "print(int(round($OL*100)))")b$BOK}
if [ -z "${SKIP_TRAIN:-}" ]; then
  R=$(python scripts/recipe_args.py runs/$REF/args.json --skip p_openloop best_of)
  echo "== stage 2, v4 recipe + --p_openloop $OL --best_of $BOK $(date): $R"
  python -u scripts/train_wm.py --cache $ROOT/round_cache --run "$RUN" --workers 10 $R --p_openloop $OL --best_of $BOK ${EXTRA:-}
fi
echo "== evaluations $(date)"
CKPTS="runs/$REF/last.pt runs/$RUN/last.pt" TAG="$RUN" bash scripts/hpc/encoder_eval.sbatch
echo "== probe ladder $(date)"
python scripts/ladder.py --cache $ROOT/round_cache --data_dir ${DATA:-$ROOT/round_data} \
  --ckpts runs/$REF/last.pt runs/$RUN/last.pt --n_windows 500 --k 4 --probes \
  --out runs/encoder_eval/$RUN/ladder_probes.csv | tee runs/encoder_eval/$RUN/ladder_probes.txt
echo "done $(date)"
