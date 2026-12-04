#!/bin/bash
# Joint training with a diffusion prior: EXACTLY ab_inv4_01's recipe (rebuilt from runs/ab_inv4_01/args.json) plus
# --dp_joint (the ELBO's KL becomes the diffusion bound; z-dropout uses diffusion-prior samples). One change against
# the control ab_inv4_01. Then the same evaluations as dp_train.sbatch, v4 vs the joint model.
#   sbatch scripts/hpc/dpj_train.sbatch
#   sbatch --export=ALL,SKIP_TRAIN=1 scripts/hpc/dpj_train.sbatch     # evaluate an existing run
#   + look-ahead posterior (next 10 frames after the target, ego-motion-free):
#   sbatch --export=ALL,RUN=ab_inv4_dpj_la10,DP_ARGS="--post_lookahead 10" --job-name=dpj_la10 scripts/hpc/dpj_train.sbatch
# Optional: RUN (default ab_inv4_dpj), REF (default ab_inv4_01), DP_ARGS (extra flags, e.g. "--dp_post_anchor 1e-5").
# --anchor_prior from the recipe is kept in args.json but has no effect with --dp_joint (--dp_post_anchor replaces it).
#SBATCH --job-name=dpj_train
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=runs/dpj_%j.out
set -euo pipefail
source /scratch/ok2287/yield/venv/bin/activate && cd /scratch/ok2287/yield/roundabout_wm
export PYTHONUNBUFFERED=1
REF=${REF:-ab_inv4_01}; RUN=${RUN:-ab_inv4_dpj}; DP_ARGS=${DP_ARGS:-}
C="--cache ../round_cache"; D="--data_dir ../round_data"
if [ -z "${SKIP_TRAIN:-}" ]; then
  RECIPE=$(python - "runs/$REF/args.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))
skip = {"run", "runs_dir", "cache", "workers", "wandb", "wandb_project", "wandb_entity", "max_windows"}
neg = {"prior_sg", "teacher_forcing"}
out = []
for k, v in a.items():
    if k in skip or k.startswith(("pf_", "dp_")) or v is None:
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
  echo "joint diffusion prior: --dp_joint $DP_ARGS"
  python -u scripts/train_wm.py $C --run "$RUN" --workers 10 $RECIPE --dp_joint $DP_ARGS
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
echo "done $(date)"
