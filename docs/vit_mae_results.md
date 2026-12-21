# vit_mae: ViT encoder initialised from MAE pretraining (validation results)

All numbers: validation recordings 18 to 20, one seed (0), the frozen recipe of `docs/training_protocol.md`. No test-set
numbers. Same code, data, seed and flags as `cnn` and `vit`; only the encoder (and its initialisation) differs.
No images, checkpoints or per-scene pictures are in this file (rounD-derived).

## Commands

```bash
# 1. MAE pretraining on single train frames (100k steps, about 0.8 A100-hours) -> runs/mae/encoder.pt
sbatch --export=ALL,STEPS=100000 scripts/hpc/pretrain_mae.sbatch
# 2. stage 1, deterministic (50k steps, 0.159 s/step, 2 h 21 min)
sbatch --export=ALL,ENCODER=vit,RUN=vit_mae_det,STEPS=50000,WANDB=1,INIT=runs/mae/encoder.pt,EXTRA_ARGS="--deterministic" scripts/hpc/train_wm.sbatch
# 3. stage 2, stochastic, frozen Nov 11 recipe (20k steps, about 0.255 s/step, 1 h 30 min)
STAGE2="--pz_init_scale 0.01 --kl_warmup_steps 2000 --beta 1e-4 --anchor_prior 1e-6"
sbatch --export=ALL,ENCODER=vit,RUN=vit_mae_sto_anchor,STEPS=20000,WANDB=1,EXTRA_ARGS="--init_from runs/vit_mae_det/best.pt --enc_lr_mult 0.1 $STAGE2" scripts/hpc/train_wm.sbatch
```

The encoder learning rate is 0.1x in both stages (`--init_encoder` sets it automatically; stage 2 passes it explicitly).
Run names are new for every experiment; the first stage 2 run (`vit_mae_sto`, Nov 4 recipe: no `--anchor_prior`,
50k steps) is superseded, see the end of this file.

## Settings

- 8x8 patches on the 64x64 frame: 64 tokens (8x8 grid), token i = grid cell i, row-major. Width 256, 6 pre-norm blocks,
  8 heads, MLP ratio 2, learned positional embedding, no dropout. Encoder 3,228,928 params; world model 14,139,745.
- MAE: keep 16 of 64 patches (75 percent masked), encoder on visible tokens only, 2-block width-128 decoder with learned
  mask tokens, per-patch-normalised MSE on masked patches only. Batch 256, lr 5e-4, weight decay 0.05, warmup 500.

## MAE pretraining

| | start | end (100k steps) |
|---|---|---|
| masked-patch loss | 0.576 | 0.0506 |
| patches with a road user | 0.725 | 0.262 |
| empty patches | 0.554 | 0.019 |

Reconstructions show the road layout is learned; hidden road users only roughly. Patches with a road user stay about
14x harder than empty ones.

## Stage 1: `vit_mae_det`

Last validation (step 50000; `best.pt` is step 40000):

| | 1 s | 2 s | 4 s |
|---|---|---|---|
| prior | 0.00601 | 0.01087 | 0.01385 |
| empty | 0.01669 | 0.01636 | 0.01484 |
| warp | 0.02150 | 0.02244 | 0.02059 |
| mass | 1.000 | 0.930 | 0.806 |

`act_sens` 0.0211. Curve flat from about 16k to 26k steps (`prior@20` flat to slightly rising after about 30k).

`eval_baselines.py` on 3000 val windows, `best.pt` (MSE; ratio to empty in brackets):

| | 1 s | 2 s | 4 s |
|---|---|---|---|
| empty | 0.01677 (1.00) | 0.01640 (1.00) | 0.01475 (1.00) |
| cv | 0.01124 (0.67) | 0.02119 (1.29) | 0.02174 (1.47) |
| ctrv | 0.00580 (0.35) | 0.01709 (1.04) | 0.02110 (1.43) |
| ctrv_blur | 0.00519 (0.31) | 0.01276 (0.78) | 0.01418 (0.96) |
| model | 0.00594 (0.35) | 0.01081 (0.66) | 0.01351 (0.92) |

Beats cv and ctrv at 2 s and 4 s (protocol requirement). `ctrv_blur` is better at 1 s. Against the `cnn_det` reference
in the protocol (0.0051 / 0.0087 / 0.0108; mass 0.99 / 0.98 / 0.96), prior MSE is 18 / 25 / 28 percent higher and mass at
4 s is lower (0.81); the windows of the two numbers have not been checked to be identical.

## Stage 2: `vit_mae_sto_anchor`

Last validation (step 20000, `last.pt`; `best.pt` by ELBO is step 17000, ELBO 0.00301):

| | 1 s | 2 s | 4 s |
|---|---|---|---|
| prior (one sample) | 0.00625 | 0.01230 | 0.01513 |
| post | 0.00166 | 0.00178 | 0.00228 |
| mass | 0.931 | 0.792 | 0.385 |
| sharp | 0.738 | 0.530 | 0.391 |
| spread | 0.00567 | 0.00991 | 0.00819 |
| kl | 12.4 | 11.8 | 8.6 |

`prior_std` 1.37 to 1.47 throughout, `act_sens` 0.0164, gap(prior-post) 0.0090.

| Check | Result |
|---|---|
| `kl` clearly above 0, not falling to 0 | pass (about 10 to 12 since step 7000) |
| `prior_std` about 1 to 3 | pass (1.37 at the end) |
| `spread@20` above 0 | pass (0.006 to 0.008) |
| `post` < `prior` | pass |
| `act_sens` above 0 | pass (0.016) |
| `elbo` falling, then flat | pass (0.0039 at 4k to 0.0031 at 19k) |
| `mass@20` rising | no: about 0.2 to 0.3 (4 s fading, a known limitation) |

`ladder.py` (500 val windows, `last.pt`), `roll_prior` (kept / lost / sharp / invented):

| | 1 s | 2 s | 4 s |
|---|---|---|---|
| imagination | 0.97 / 0.02 / 0.78 / 0.03 | 0.85 / 0.10 / 0.61 / 0.09 | 0.39 / 0.49 / 0.52 / 0.16 |
| posterior rollout | 1.00 / 0.01 / 0.89 / 0.01 | 1.02 / 0.01 / 0.87 / 0.02 | 1.01 / 0.01 / 0.83 / 0.03 |

Lead road user kept: 0.97 / 0.86 / 0.39. CNN `ab_anchor` in `docs/stage2_findings.md`: 2 s kept 0.90, sharp 0.79; 4 s
kept 0.69, lost 0.20, sharp 0.77, invented 0.12. Closed windows (44): prior-sample mass 0.99 / 0.97 / 0.88 / 0.56 at
1 / 2 / 3 / 4 s (CNN reference at 4 s: 0.80), sharp 0.80 / 0.57 / 0.44 / 0.39.
`eval_sharpness.py` (500 windows, one sample): mass / sharp / MSE 0.94 / 0.74 / 0.0063 (1 s), 0.81 / 0.54 / 0.0124
(2 s), 0.42 / 0.40 / 0.0150 (4 s).

Uncertainty map (`uncertainty_map.py`, 500 windows, 2 s, k=8): sigma_p p5 / median / p95 = 1.03 / 1.15 / 2.17,
within-scene variation 0.26. Within road-user cells (47,207 cell-steps) Spearman of sigma_p with spread 0.69 and with
error 0.71 (CNN reference: 0.69 and 0.67).

Leakage (`leakage.py`, 300 scenes, 136 with receding road users, 2 s): `receding` 0.088 vs floor 0.032 for log:coast,
0.539 vs floor 0.048 for log:brake (net -0.214); no reference from the other encoders.

Manual check (`compare_models.py`, scenes 0 72 145 218 290 363, k=4): the posterior is closest to the truth in all six;
the four prior samples differ, mostly in whether a road user is present or how bright it is; cars stay sharp to about
2 s and dissolve in most samples by 3 to 4 s (scenes 290 and 363 most; 363 also has the known pop-in vehicle).
The spread lights up on moving and entering road users, and also on the car directly behind the ego at 2.4 to 4 s in
scenes 0, 145 and 218, where some samples fade it.

## Superseded: `vit_mae_sto` (Nov 4 recipe)

50k steps, no `--anchor_prior`: `prior_std` rose to about 20 and stayed at 20.086 at every horizon (the variances hit
the clamp, as the protocol says), final prior MSE 0.0080 / 0.0141 / 0.0162, post 0.0033 / 0.0036 / 0.0040, mass
0.91 / 0.76 / 0.53, kl 10.7 / 11.6 / 13.0. Not used in any comparison.

## Not done

Same-window comparison with `cnn` and `vit` (the CNN numbers above are quoted from the docs, not re-run); test-set
numbers; more seeds; a frozen-encoder `vit_mae` run; a per-window review of the remaining front collisions (see `docs/vit_mae_v4_results.md`).
Costs: about 8.1 A100-hours in total, including the superseded run and smoke tests.
