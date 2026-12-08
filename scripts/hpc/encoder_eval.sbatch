#!/bin/bash
# Every evaluation the report uses, for one or more world-model checkpoints of ANY encoder, on YOUR cache
# (ROOT=/scratch/$USER/yield, as train_wm.sbatch). Same scripts, windows and seeds as the CNN numbers in the report,
# so results are comparable once the window ids match (check the `window` column of eval_closed_*.csv against the
# CNN replay.csv shared by Ojaswi).
#   sbatch --export=ALL,CKPTS="runs/vit_mae_sto_anchor/last.pt",TAG=vit_mae_anchor scripts/hpc/encoder_eval.sbatch
#   + TEST=1 to also run the closed loop and the yield line once on the test split (only for the final models)
# Output: runs/encoder_eval/$TAG/  (text + CSV, numbers only: no frames, safe to share)
#   1. eval_sharpness   mass / sharpness / MSE at 1 / 2 / 4 s
#   2. ladder           4 s: seen cars kept / lost / invented / arrivals
#   3. yield_starts     who starts: AUROC of starters vs stayers (8 prior futures)
#   4. action_gain      THE LEASH: lead / follower / stationary / moving, 1 = correct, 0 = glued to the ego
#   5. replay_eval      planner A closed loop, 300 val windows, log replay and reactive (front / side / rear, progress)
#   6. yield_line_eval  cut-ins / short gaps / missed gaps at the roundabout entry, reactive
#SBATCH --job-name=enc_eval
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=14:00:00
#SBATCH --requeue
#SBATCH --output=%x_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
: "${CKPTS:?set CKPTS, e.g. CKPTS=runs/vit_mae_sto_anchor/last.pt}"
TAG=${TAG:-$(basename "$(dirname "$(echo $CKPTS | cut -d' ' -f1)")")}
O=runs/encoder_eval/$TAG; mkdir -p "$O"
C="--cache $ROOT/round_cache"; D="--data_dir ${DATA:-$ROOT/round_data}"
nvidia-smi --query-gpu=name,memory.total --format=csv
git log --oneline -1 | tee "$O/commit.txt"
echo "== 1. sharpness $(date)"
python scripts/eval_sharpness.py $C --ckpts $CKPTS | tee "$O/sharpness.txt"
echo "== 2. ladder $(date)"
python scripts/ladder.py $C $D --ckpts $CKPTS --n_windows 500 --k 4 | tee "$O/ladder.txt"
echo "== 3. who starts $(date)"
for M in $CKPTS; do
  python scripts/yield_starts.py $C $D --ckpts "$M" --n_windows 3000 --k 8 | tee -a "$O/yield_starts.txt"
done
echo "== 4. action gain (the leash) $(date)"
python scripts/action_gain.py $C $D --ckpts $CKPTS --n_windows 300 | tee "$O/action_gain.txt"
SPLITS="val"; [ -n "${TEST:-}" ] && SPLITS="val test"
for S in $SPLITS; do
  for R in "" "--reactive"; do T=$([ -z "$R" ] && echo replay || echo react)
    echo "== 5. closed loop, planner A, $S, $T $(date)"
    python scripts/replay_eval.py $C $D --split $S --n_windows 300 --horizon 30 $R --policies human,coast \
      --ckpts $CKPTS --planners mpc --out "$O/closed_${S}_$T.csv" | tee "$O/closed_${S}_$T.txt"
  done
  echo "== 6. yield line, $S, reactive $(date)"
  python scripts/yield_line_eval.py $C $D --split $S --max_windows 300 --horizon 30 --reactive --policies human \
    --ckpts $CKPTS --planners mpc --out "$O/yield_${S}_react" | tee "$O/yield_${S}_react.txt"
done
echo "done $(date)"
