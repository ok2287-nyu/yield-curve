#!/bin/bash
# Final architecture run: v4 rebuilt with a gate-free transition (--transition sum) and a residual decoder (--residual),
# through the SAME two stages v4 went through:
#   stage 1  the recipe of v4's warm start (runs/ab_inv4_01/args.json -> init_from -> that run's args.json),
#            deterministic, + --transition sum --residual                                  -> runs/$S1
#   stage 2  ab_inv4_01's recipe, --init_from runs/$S1/last.pt, + --transition sum --residual -> runs/$RUN
# (A GRU checkpoint cannot warm-start the sum cell, and warm-starting all but the cell would leave a decoder trained to
# read a GRU's state.) Then sharpness, ladder, who-starts, action gain and the closed-loop planner vs v4.
#   sbatch scripts/hpc/sumres_train.sbatch
#   sbatch --export=ALL,SKIP_S1=1 scripts/hpc/sumres_train.sbatch     # stage 1 already done
#   sbatch --export=ALL,SKIP_TRAIN=1 scripts/hpc/sumres_train.sbatch  # evaluate only
#   sum cell WITHOUT the residual decoder (ablation):
#   CHANGE="--transition sum" RUN=ab_inv4_sum S1=det_sum sbatch --job-name=sum_nores scripts/hpc/sumres_train.sbatch
#SBATCH --job-name=sumres
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=runs/sumres_%j.out
set -euo pipefail
source /scratch/ok2287/yield/venv/bin/activate && cd /scratch/ok2287/yield/roundabout_wm
export PYTHONUNBUFFERED=1
REF=${REF:-ab_inv4_01}; RUN=${RUN:-ab_inv4_sumres}; S1=${S1:-det_sumres}
CHANGE=${CHANGE:-"--transition sum --residual"}
C="--cache ../round_cache"; D="--data_dir ../round_data"
if [ -z "${SKIP_TRAIN:-}" ]; then
  REF_INIT=$(python scripts/recipe_args.py runs/$REF/args.json --get init_from)
  [ -n "$REF_INIT" ] || { echo "runs/$REF/args.json has no init_from"; exit 1; }
  S1_REF=$(dirname "$REF_INIT")
  echo "v4's warm start: $REF_INIT (recipe $S1_REF/args.json)"
  if [ -z "${SKIP_S1:-}" ]; then
    R1=$(python scripts/recipe_args.py $S1_REF/args.json --skip transition residual)
    echo "== stage 1 $(date): $R1 $CHANGE"
    python -u scripts/train_wm.py $C --run "$S1" --workers 10 $R1 $CHANGE
  fi
  R2=$(python scripts/recipe_args.py runs/$REF/args.json --skip transition residual init_from post_lookahead)
  echo "== stage 2 $(date): $R2 --init_from=runs/$S1/last.pt $CHANGE"
  python -u scripts/train_wm.py $C --run "$RUN" --workers 10 $R2 --init_from=runs/$S1/last.pt $CHANGE
fi
M=runs/$RUN/last.pt; V=runs/$REF/last.pt
echo "== 1. fading and sharpness at 1 / 2 / 4 s $(date)"
python scripts/eval_sharpness.py $C --ckpts "$V" "$M" | tee runs/$RUN/eval_sharpness.txt
echo "== 2. one step vs rollout: kept / invented (ladder) $(date)"
python scripts/ladder.py $C $D --ckpts "$V" "$M" --n_windows 500 --k 4 | tee runs/$RUN/eval_ladder.txt
echo "== 3. stopped road users: who starts? (8 prior rollouts) $(date)"
python scripts/yield_starts.py $C $D --ckpts "$M" --n_windows 3000 --k 8 | tee runs/$RUN/eval_yield_starts.txt
echo "== 4. the leash: action gain $(date)"
python scripts/action_gain.py $C $D --ckpts "$V" "$M" --n_windows 300 | tee runs/$RUN/eval_action_gain.txt
for R in "" "--reactive"; do T=$([ -z "$R" ] && echo replay || echo react)
  echo "== 5. closed loop, planner A, val, $T $(date)"
  python scripts/replay_eval.py $C $D --split val --n_windows 300 --horizon 30 $R --policies human \
    --ckpts "$V" "$M" --planners mpc --out runs/$RUN/eval_closed_$T.csv | tee runs/$RUN/eval_closed_$T.txt
done
echo "done $(date)"
