# vit_mae: anchor recipe vs v4 recipe (validation results)

Companion to `docs/vit_mae_results.md` (pretraining, stage 1, stage 2). Numbers only: no images, checkpoints or
per-window files are in the repo (rounD-derived). The raw text outputs and per-window CSVs are in `enc_results.tgz`
(24 files, `runs/encoder_eval/{vit_mae_anchor,vit_mae_v4}/`), sent to the team.

## Setup

| | |
|---|---|
| Models | `vit_mae_sto_anchor` (anchor recipe, `last.pt`, step 20000) and `vit_mae_v4` (v4 recipe, `last.pt`, step 20000) |
| Encoder | ViT initialised from MAE pretraining (`runs/mae/encoder.pt`), `--enc_lr_mult 0.1`, same as `vit_mae_det` |
| Anchor recipe | `--init_from runs/vit_mae_det/best.pt --pz_init_scale 0.01 --kl_warmup_steps 2000 --beta 1e-4 --anchor_prior 1e-6`, 20k steps |
| v4 recipe | every flag of `ab_inv4_01` (`--inv_weight 0.1`, ground-truth targets, abduction, `--anchor_prior 1e-6`) except encoder, warm start and mask path; 20k steps; `scripts/hpc/encoder_v4.sbatch` with `S1=runs/vit_mae_det/best.pt,RUN=vit_mae_v4,ENC_LR=0.1` |
| Evaluation | `scripts/hpc/encoder_eval.sbatch`, repo commit `e02a1fc` (PR #95), A100 |
| Split, seed | validation recordings 18 to 20, seed 0, one run per recipe |
| Windows | 300 closed-loop windows (first ids of recording 18: 46, 91, 141, 253, 276, 281, 282, 378, 446, 484), identical for both models; 235 of them have a road user within 15 m ahead of the human; 500 windows for sharpness, 3000 for `yield_starts` |
| Controller | the shared MPC (`w_yield` 0, `yield_tc` 3.07 s), plans brake / gentle / coast / nudge / go / hold |

## Action gain (`action_gain.py`, 300 windows)

Median gain of the imagined road-user shift between plans, relative to the true shift in the ego frame (1 = correct,
0 = glued to the ego). Lead road user:

| plan | anchor +1 s | v4 +1 s | anchor +2 s | v4 +2 s |
|---|---|---|---|---|
| brake | 0.65 | 0.88 | 0.43 | 0.92 |
| gentle | 0.77 | 0.93 | 0.53 | 0.94 |
| coast | 0.37 (n 1) | 0.46 (n 1) | 0.63 | 0.87 |
| go | 0.92 (n 1) | 0.84 (n 1) | 0.35 | 0.75 |

Follower at 2 s: brake 0.53 -> 0.56, gentle 0.60 -> 0.63, coast 0.78 -> 0.78, go 0.63 -> 0.73 (little change).
Moving road users at 2 s: brake 0.77 -> 0.89, go 0.76 -> 0.87. Stationary: 0.84 to 0.91 -> 0.85 to 0.97.
The IQRs for the lead car are wide for anchor (brake at 2 s: -0.11 to 0.93) and narrow for v4 (0.84 to 1.05).
CNN reference under "go" at 2 s (lead): 0.34 -> 0.65 (team numbers, not re-run here).

## Closed loop (`closed_val_replay`, `closed_val_react`; 300 windows, rates per window)

Replay: other road users follow their logs. Reactive: they respond to the ego.

| replay, all 300 | front | side | rear | gap<2 m | min gap | progress | lag s |
|---|---|---|---|---|---|---|---|
| human | 0.000 | 0.000 | 0.000 | 0.090 | 6.0 | 1.00 | 0.00 |
| coast | 0.033 | 0.017 | 0.210 | 0.157 | 6.1 | 0.86 | 0.84 |
| mpc anchor | 0.123 | 0.020 | 0.023 | 0.260 | 5.8 | 1.03 | -0.20 |
| mpc v4 | 0.033 | 0.020 | 0.040 | 0.207 | 6.0 | 1.00 | -0.11 |

| reactive, all 300 | front | side | rear | gap<2 m | min gap | progress | lag s |
|---|---|---|---|---|---|---|---|
| human | 0.000 | 0.000 | 0.000 | 0.090 | 6.0 | 1.00 | 0.00 |
| coast | 0.037 | 0.027 | 0.117 | 0.167 | 5.9 | 0.87 | 0.86 |
| mpc anchor | 0.130 | 0.020 | 0.023 | 0.270 | 5.7 | 1.04 | -0.23 |
| mpc v4 | 0.033 | 0.020 | 0.037 | 0.207 | 6.0 | 1.01 | -0.12 |

Traffic windows only (235): front 0.157 (37) -> 0.043 (10) replay; 0.166 -> 0.043 reactive. Front collisions over
300 windows: replay 37 -> 10, reactive 39 -> 10. Paired exact McNemar (per-window CSVs): replay 29 anchor-only vs 2
v4-only, p = 4.6e-7; reactive 32 vs 3, p = 4.2e-7. Mean imagined risk of the picked plan: 1.11 -> 0.59 (replay),
0.97 -> 0.47 (reactive). Plan shares (replay, anchor / v4): hold 0.49 / 0.45, nudge 0.23 / 0.26, coast 0.19 / 0.20,
go 0.08 / 0.06.

## Entering the roundabout (`yield_val_react_*`, 300 entry windows, reactive referee)

| controller | entered | accepted lag s | short | forced | cut-in | missed | wait s | front | side |
|---|---|---|---|---|---|---|---|---|---|
| human | 1.00 | 3.54 | 0.36 | 0.06 | 0.03 | 0.00 | 0.07 | 0.000 | 0.000 |
| mpc anchor | 1.00 | 3.48 | 0.39 | 0.23 | 0.12 | 0.00 | 0.06 | 0.007 | 0.000 |
| mpc v4 | 1.00 | 3.47 | 0.39 | 0.24 | 0.12 | 0.00 | 0.06 | 0.003 | 0.000 |

The cut-in rate is 0.12 for both recipes (human 0.03; CNN 0.12 to 0.13): v4 does not change it.

## Forecasting (`eval_sharpness.py`, 500 windows, one prior sample; mass / sharp / MSE)

| | 1 s | 2 s | 4 s |
|---|---|---|---|
| anchor | 0.94 / 0.74 / 0.0063 | 0.80 / 0.54 / 0.0124 | 0.42 / 0.40 / 0.0151 |
| v4 | 0.89 / 0.85 / 0.0073 | 0.70 / 0.77 / 0.0140 | 0.37 / 0.66 / 0.0159 |

v4 is sharper but has slightly higher MSE and less mass at every horizon. These are the values in the evaluation
files; `docs/vit_mae_results.md` quotes anchor 2 s mass 0.81 and 4 s MSE 0.0150, which differ in the last digit (the
same script on the same checkpoint, a different sample).

## Imagination ladder (`ladder.py`, 500 windows, 220 with a lead road user, `roll_prior`)

Imagined rollout from the prior, scored against the truth (kept / lost / sharp / invented; "lead" = lead road user kept):

| | 1 s | 2 s | 4 s |
|---|---|---|---|
| anchor | 0.97 / 0.02 / 0.78 / 0.03, lead 0.96 | 0.85 / 0.10 / 0.60 / 0.09, lead 0.85 | 0.38 / 0.52 / 0.50 / 0.17, lead 0.33 |
| v4 | 0.93 / 0.02 / 0.88 / 0.02, lead 0.94 | 0.80 / 0.09 / 0.81 / 0.04, lead 0.81 | 0.41 / 0.40 / 0.73 / 0.10, lead 0.34 |

The posterior rollout (`roll_post`) keeps about 1.0 at all horizons for both (sharp 0.83 to 0.84 at 4 s). v4 is
sharper and invents less, keeps about the same share of cars at 2 s (slightly fewer), and loses somewhat fewer at 4 s
(0.40 vs 0.52). Both still lose most cars by 4 s (kept 0.38 / 0.41; CNN `ab_anchor` kept 0.69). The anchor row differs
in the last digit from `docs/vit_mae_results.md` (kept 0.39, lost 0.49, sharp 0.52 at 4 s): same script and
checkpoint, a different sample.

## Which stopped road users start (`yield_starts.py`, 3000 windows, 2 s horizon)

795 stopped road users: 297 start within 2 s, 201 start later, 297 stay.

| | anchor | v4 |
|---|---|---|
| sigma_p at step 1, starters vs stayers | 1.544 vs 1.490 | 1.828 vs 1.738 |
| AUROC of sigma_p, start vs stay | 0.61 | 0.62 |
| samples where a true starter drives off within 2 s | 0.93 | 0.89 |
| samples where a true stayer drives off | 0.78 | 0.72 |
| AUROC of the share of driving-off samples | 0.63 | 0.65 |
| imagined start step vs true | 4.3 vs 5.2 | 4.2 vs 5.2 |

Both models imagine stayers driving off in most samples; the separation between starters and stayers is weak.

## Observations

- Same pattern as the CNN: v4 fixes the action gain of the lead car and cuts front collisions about 3.7x
  (37 -> 10), and it does not touch the cut-in rate.
- The remaining front collisions (10 of 300) have not been reviewed one by one.
- One seed and one split. The CNN and scratch-ViT numbers are not re-run on the same windows here; any comparison
  with them is against numbers quoted from other documents.
- No benefit from MAE pretraining was seen, but there is no controlled comparison (same windows, several seeds)
  against a scratch ViT, so this is not a measured effect.
- Imagination at 4 s fades more than the CNN (kept 0.38 anchor, 0.41 v4, vs 0.69 for `ab_anchor`).
