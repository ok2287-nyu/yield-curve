#!/bin/bash
# Final architecture run: EXACTLY ab_inv4_01's recipe (rebuilt from runs/ab_inv4_01/args.json) with
#   --transition sum   gate-free Pred, h' = GroupNorm(h + f([h, u])), same parameter count as the ConvGRU
#   --residual         PPUU-style decoder: next green logits = Dec(h) + previous green frame
# Two changes against the control ab_inv4_01 (the residual alone was a null change before: ab_res, ab_fp_res, +-0.01).
# Then: fading / sharpness, ladder, who-starts, the leash (action gain), and the closed-loop planner (val, 300 windows,
# both referees) for v4 and the new model side by side.
#   sbatch scripts/hpc/sumres_train.sbatch
#   sbatch --export=ALL,SKIP_TRAIN=1 scripts/hpc/sumres_train.sbatch      # evaluate an existing run
#SBATCH --job-name=sumres
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=runs/sumres_%j.out
set -euo pipefail
source /scratch/ok2287/yield/venv/bin/activate && cd /scratch/ok2287/yield/roundabout_wm
export PYTHONUNBUFFERED=1
REF=${REF:-ab_inv4_01}; RUN=${RUN:-ab_inv4_sumres}
C="--cache ../round_cache"; D="--data_dir ../round_data"
if [ -z "${SKIP_TRAIN:-}" ]; then
  RECIPE=$(python - "runs/$REF/args.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
skip = {"run", "runs_dir", "cache", "workers", "wandb", "wandb_project", "wandb_entity", "max_windows",
        "transition", "residual"}
neg = {"prior_sg", "teacher_forcing"}
out = []
for k, v in a.items():
    if k in skip or k.startswith(("pf_", "dp_")) or k == "post_lookahead" or v is None:
        continue
    if k in neg:
        out.append(f"--{k}" if v else f"--no-{k}")
    elif isinstance(v, bool):
        if v:
            out.append(f"--{k}")
    else:
        out.append(f"--{k}={v}")
print(" ".join(out))
PY
)
  echo "recipe from $REF: $RECIPE"
  echo "changes: --transition sum --residual"
  python -u scripts/train_wm.py $C --run "$RUN" --workers 10 $RECIPE --transition sum --residual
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
