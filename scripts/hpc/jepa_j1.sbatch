#!/bin/bash
# J1 (frozen-target JEPA-style dynamics) end to end on one GPU: dynamics, readout decoder, the stage-1 control with the
# same readout, the stage-1 embedding probe, then the ladder and the commitment probe on all three.
#   sbatch scripts/hpc/jepa_j1.sbatch
# Output: runs/j1_dyn, runs/j1, runs/s1_dec, runs/s1_probe; numbers in runs/encoder_eval/jepa_j1/ (no frames).
#SBATCH --job-name=jepa_j1
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=%x_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
C="--cache $ROOT/round_cache"; D="--data_dir ${DATA:-$ROOT/round_data}"
S1=${S1:-runs/cnn_det/best.pt}
O=runs/encoder_eval/jepa_j1; mkdir -p "$O"
git log --oneline -1 | tee "$O/commit.txt"
echo "== J1 dynamics $(date)";     python scripts/train_jepa.py $C --ckpt "$S1" --mode dyn --run j1_dyn | tee "$O/j1_dyn.txt"
echo "== J1 readout $(date)";      python scripts/train_jepa.py $C --ckpt runs/j1_dyn/last.pt --mode decoder --run j1 | tee "$O/j1_dec.txt"
echo "== S1 readout $(date)";      python scripts/train_jepa.py $C --ckpt "$S1" --mode decoder --run s1_dec | tee "$O/s1_dec.txt"
echo "== S1 embed probe $(date)";  python scripts/train_jepa.py $C --ckpt "$S1" --mode probe --run s1_probe | tee "$O/s1_probe.txt"
CK="$S1 runs/s1_dec/last.pt runs/j1/last.pt"
echo "== ladder $(date)";          python scripts/ladder.py $C $D --ckpts $CK --n_windows 500 --k 4 | tee "$O/ladder.txt"
for R in s1:$S1 s1_dec:runs/s1_dec/last.pt j1:runs/j1/last.pt; do N=${R%%:*}; K=${R#*:}
  echo "== commit probe $N $(date)"
  python scripts/commit_probe.py $C $D --ckpt "$K" --n_windows 500 --k 8 --out "$O/commit_$N.csv" | tee "$O/commit_$N.txt"
done
python scripts/compare_cars.py "$O/commit_s1_dec_cars.csv" "$O/commit_j1_cars.csv" | tee "$O/compare_j1_vs_s1dec.txt"
echo "done $(date)"
