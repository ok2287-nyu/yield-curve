#!/bin/bash
# The planner's yield cost (cost.py: w_yield), v4 planner, val. Reactive referee: cut-ins need ring cars that can
# brake. One change against the control: the same planner with w_yield 0 (run here too, so the comparison is within
# one job and one code version).
#   1. yield_line_eval: cut-ins / short gaps / missed gaps / wait, for w_yield 0, 2, 5  (entry windows)
#   2. replay_eval: front / side collisions and progress on all 300 val windows, for w_yield 2, 5 (the price)
#   sbatch scripts/hpc/yield_cost.sbatch
# Output: runs/yield_cost/
#SBATCH --job-name=yield_cost
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=runs/yield_cost/slurm_%j.out
set -euo pipefail
source /scratch/ok2287/yield/venv/bin/activate && cd /scratch/ok2287/yield/roundabout_wm
export PYTHONUNBUFFERED=1
O=runs/yield_cost; mkdir -p $O
C="--cache ../round_cache"; D="--data_dir ../round_data"; V=runs/ab_inv4_01/last.pt
for W in 0 2 5; do
  echo "== yield line, w_yield $W $(date)"
  python scripts/yield_line_eval.py $C $D --split val --max_windows 300 --horizon 30 --reactive --policies human \
    --ckpts $V --planners mpc --w_yield $W --out $O/val_react_w$W | tee $O/val_react_w$W.txt
done
TC=$(python -c "import json; print(json.load(open('$O/val_react_w0_yield.json'))['t_c'])")
RV=$(python -c "import json; print(json.load(open('$O/val_react_w0_yield.json'))['ring_speed'])")
echo "t_c $TC s, ring speed $RV m/s"
for W in 2 5; do
  for R in "" "--reactive"; do T=$([ -z "$R" ] && echo replay || echo react)
    echo "== all val windows, w_yield $W, $T $(date)"
    python scripts/replay_eval.py $C $D --split val --n_windows 300 --horizon 30 $R --policies human \
      --ckpts $V --planners mpc --w_yield $W --yield_ring $O/val_react_w0_ring.json --yield_tc $TC --yield_v $RV \
      --out $O/closed_${T}_w$W.csv | tee $O/closed_${T}_w$W.txt
  done
done
echo "done $(date)"
