#!/bin/bash
# v4 for another encoder: the counterfactual invariance recipe of ab_inv4_01 (ground-truth targets, abduction),
# warm-started from YOUR deterministic stage 1 of that encoder, then every evaluation (encoder_eval.sbatch).
#   needs: runs/ab_inv4_01_args.json  = Ojaswi's runs/ab_inv4_01/args.json (configuration only, no data)
#   sbatch --export=ALL,ENCODER=vit,S1=runs/vit_mae_det/best.pt,RUN=vit_mae_v4,ENC_LR=0.1 scripts/hpc/encoder_v4.sbatch
#   (vit from scratch: S1=runs/vit_det/best.pt,RUN=vit_v4 and drop ENC_LR)
# Steps:
#   0. invariance masks on your cache, if missing: build_inv_masks.py with the defaults v4 used
#      (train split, H 10, lat 2.5, clear 8) -> $ROOT/round_cache/inv_masks
#   1. stage 2 with v4's recipe: every flag from ab_inv4_01's args.json except the encoder, the warm start and the
#      mask path, which are yours. 20k steps.
#   2. encoder_eval on the new model next to your anchor-recipe model (ANCHOR, if it exists)
#SBATCH --job-name=enc_v4
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64GB
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=%x_%j.out
set -euo pipefail
ROOT=${ROOT:-/scratch/$USER/yield}
source "$ROOT/venv/bin/activate" && cd "$ROOT/roundabout_wm"
export PYTHONUNBUFFERED=1
: "${S1:?set S1, your deterministic stage-1 checkpoint, e.g. runs/vit_mae_det/best.pt}"
ENCODER=${ENCODER:-vit}; RUN=${RUN:-${ENCODER}_v4}; RECIPE_JSON=${RECIPE_JSON:-runs/ab_inv4_01_args.json}
MASKS=$ROOT/round_cache/inv_masks
[ -f "$RECIPE_JSON" ] || { echo "missing $RECIPE_JSON: ask Ojaswi for runs/ab_inv4_01/args.json"; exit 1; }
if [ ! -f "$MASKS/info.json" ]; then
  echo "== 0. invariance masks $(date)"
  python scripts/build_inv_masks.py --cache $ROOT/round_cache --data_dir ${DATA:-$ROOT/round_data} --out "$MASKS"
fi
echo "masks: $(cat $MASKS/info.json | tr -d '\n ' | cut -c1-80)"
if [ ! -f "runs/$RUN/last.pt" ] || [ -z "${SKIP_TRAIN:-}" ]; then
  R=$(python scripts/recipe_args.py "$RECIPE_JSON" --skip encoder init_from inv_masks init_encoder enc_lr_mult transition residual)
  X=""; [ -n "${ENC_LR:-}" ] && X="--enc_lr_mult $ENC_LR"
  echo "== 1. stage 2, v4 recipe $(date): $R --encoder $ENCODER --init_from $S1 --inv_masks $MASKS $X"
  python -u scripts/train_wm.py --cache $ROOT/round_cache --run "$RUN" --workers 10 $R \
    --encoder "$ENCODER" --init_from "$S1" --inv_masks "$MASKS" $X
fi
CK="runs/$RUN/last.pt"; [ -n "${ANCHOR:-}" ] && [ -f "$ANCHOR" ] && CK="$ANCHOR $CK"
echo "== 2. evaluations on: $CK $(date)"
CKPTS="$CK" TAG="$RUN" bash scripts/hpc/encoder_eval.sbatch
