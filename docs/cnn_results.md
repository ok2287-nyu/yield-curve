# cnn: deterministic, anchor and v4, controllers, ablations, uncertainty and the 4 s prior work

Companion to `docs/vit_mae_results.md` and `docs/vit_mae_v4_results.md`, in the same format. Numbers only: no images,
checkpoints or per-window files are in the repo (rounD-derived). The raw text outputs and per-window CSVs stay on HPC
under `runs/` (see "Raw files" at the end) and go to the team as a tgz.

Every number here was measured on HPC and transcribed from the job outputs into the project notes. Reruns of the same
checkpoint can differ by about ±2 front collisions per 300 windows (GPU nondeterminism flips near-tied plan picks),
so compare rows only within the same evaluation run.

## Setup

| | |
|---|---|
| Models | `cnn_det` (`best.pt`, step 50000), `ab_anchor` (`last.pt`, step 20000), `ab_inv4_01` (v4, `last.pt`, step 20000), `e1mu_B` (`last.pt`, from v4) |
| Encoder | CNN, strided convs 64 / 128 / 256 → 256×8×8; trained from scratch |
| Stage 1 | `train_wm.py --encoder cnn --deterministic --steps 50000` (`scripts/hpc/train_wm.sbatch`, job 20906) |
| Anchor recipe | `--init_from runs/cnn_det/best.pt --pz_init_scale 0.01 --kl_warmup_steps 2000 --beta 1e-4 --anchor_prior 1e-6 --p_zdrop 0.5`, sequence dropout masks, 20k steps (`train_wm_pair.sbatch`, jobs 25829 / 25848) |
| v4 recipe | anchor recipe + `--inv_weight 0.1 --inv_target truth --inv_steps 10 --inv_masks ../round_cache/inv_masks` (abduction of the human rollout's posterior z), 20k steps (PR #61) |
| E1-μ-B | `train_prior_mean.py --ckpt runs/ab_inv4_01/last.pt --targets runs/oracle_targets_v4` (4,000 train windows, 3,000 steps; PR #108); targets from `oracle_targets.sbatch` |
| Full flag sets | `runs/<run>/args.json` on HPC |
| Split | train recordings 02–17, validation 18–20, test 21–23; test run once per experiment, after all choices on validation |
| Seed | 0 unless stated; planner seed = seed + 1000·window + t (`--plan_seed` varies it on fixed windows) |
| Windows | 300 closed-loop windows per split; traffic windows (a road user < 15 m ahead of the human) 235 val, 219 test; 500 val windows for sharpness and the 4 s probes (412 target cars); 3,000 val windows for baselines and `yield_starts`; 114 contested windows for plan ranking |
| Controller | shared MPC: brake −3, gentle −1.5, coast 0, nudge +0.75, go +1.5, hold; 4 prior samples × 4 dropout masks; 2 s horizon (`plan_T` 10) unless stated; w_col 10, w_prox 1, w_epi 0.5, w_prog 0.5; replan every 0.2 s, 30 steps |
| Eval commits | the eval scripts do not record the commit. Best estimate is main at the job date: test closed loop (job 43309, Nov 25) `afbef99`; fallback / risk fallback / guard (44126, 44796, 49342; Nov 26 – Dec 1) `45b1be3`; 4 s horizon, seeds, risk sweep, S1 K sweep (79385, 80087, 80088, 80205, 80206; Dec 15–16) `205332f` to `2f29366`. Confirm on HPC with `git reflog --date=iso` |

## Forecasting (`eval_sharpness.py`, 500 val windows, one prior sample)

| model | MSE 1 / 2 / 4 s | mass 1 / 2 / 4 s | sharpness 1 / 2 / 4 s |
|---|---|---|---|
| deterministic | 0.0051 / 0.0083 / 0.0107 | 1.02 / 1.02 / 1.04 | 0.73 / 0.57 / 0.37 |
| anchor | 0.0058 / 0.0114 / 0.0152 | 0.92 / 0.79 / 0.55 | 0.81 / 0.74 / 0.69 |
| v4 | 0.0067 / 0.0125 / 0.0156 | 0.88 / 0.74 / 0.50 | 0.85 / 0.81 / 0.76 |

Mass = Σŷ / Σy; sharpness = (Σŷ² / Σŷ) / (Σy² / Σy).

**Baselines** (`eval_baselines.py`, 3,000 val windows), MSE / empty-frame MSE (empty 0.01677 / 0.01640 / 0.01475):

| predictor | 1 s | 2 s | 4 s |
|---|---|---|---|
| deterministic CNN | 0.30 | 0.52 | 0.72 |
| CTRV + blur (tuned on 1,000 train windows) | 0.31 | 0.78 | 0.96 |
| constant turn rate (CTRV) | 0.35 | 1.04 | 1.43 |
| constant velocity | 0.67 | 1.29 | 1.47 |
| warp previous frame | 1.30 | 1.36 | 1.38 |
| copy last frame | 1.57 | 1.74 | 1.95 |

43 % of the true car area at 4 s comes from road users not visible in the warm-up (`fov_popin.py`).

## Action gain (`action_gain.py`, 300 val windows, 2 s)

| road user, plan | anchor | v4 |
|---|---|---|
| lead, brake | 0.61 | 0.92 |
| lead, go | 0.34 | 0.65–0.69 (reruns) |
| stationary, brake | 0.95 | 0.96 |
| moving, brake | 0.78 | 0.92 |
| follower, brake (data ≈ 0.67) | 0.49 | 0.59 |

Lead brake at 1 s: anchor 0.59, v4 0.85. Data check (`lead_slope.py`, 51,739 train pairs): implied lead gain 0.71
overall (β 0.29); follower slowed 0.67, follower sped up 0.85.

## Plan ranking (`plan_rank.py`, 114 contested val windows, log replay)

| | anchor | v4 | warp (untrained) |
|---|---|---|---|
| picked plan crashes (front) | 9.6 % | 0 % | 0 % |
| brake rated riskier than log (real 6 %) | 56 % | 17 % | 18 % |
| Spearman model vs real, median / mean | 0.30 / 0.16 | 0.90 / 0.78 | 1.00 / 0.80 |
| safest plan matches real safest | 31 % | 76 % | 76 % |
| hit-car coverage | 1.00 | 0.91 | 0.97 |

## Closed loop, validation (`replay_eval.py`, 235 traffic windows; front collisions, replay / reactive)

| controller | front | progress | lag |
|---|---|---|---|
| human | 0 / 0 | 1.00 | 0 |
| coast | 10 / 11 | 0.83 | 0.96 s |
| planner, warp | 7 / 9 | 1.00 | 0 |
| planner, v4 | 8 / 10 | 1.03 | −0.14 s |
| planner, v4, w_epi 10 (threshold 0.1) | 5 / 7 | 1.00 | 0 |
| planner, v4 + uncertainty fallback 0.1 | 3 / 2 | 0.97 | 0.31 s |
| planner, v4 + risk fallback (same firing rate) | 4 / 5 | 1.00 | 0.20 s |
| planner, v4 + headway guard | 6 / 4 | 0.86 | 0.77 s |
| planner, anchor | 44 / 43 | 1.05 | −0.32 s |
| planner, anchor + uncertainty fallback | 23 / 24 | 1.00 | −0.11 s |
| planner, anchor + risk fallback | 24 / 28 | 1.00 | −0.12 s |
| planner, anchor + headway guard | 7 / 5 | 0.89 | 0.65 s |
| policy, v4 (`pol_v4`) | 7 / 5 | 0.93 | 0.45 s |
| policy, v4, no uncertainty term (`pol_v4_nou`) | 6 / 8 | 0.90 | 0.58 s |
| policy, anchor (`pol_anchor`) | 31 / 31 | 1.00 | 0.17 s |

Progress and lag from log replay. Rows for coast and the policies are reconstructed from the logged rates
(1 window ≈ 0.43 %); check them against `runs/planner_eval/*.csv`.

## Closed loop, test (run once; jobs 43309, 44126, 49342; 219 traffic windows)

| controller | front, replay / reactive | progress | lag | gap < 2 m | rear, replay / reactive |
|---|---|---|---|---|---|
| human | 0 / 0 | 1.00 | 0 | 0.09 | — |
| coast | 2 / 5 | 0.82 | 1.00 s | 0.11 | — |
| go | 92 / 90 | 1.32 | −1.40 s | 0.55 | — |
| planner, warp | 3 / 4 | 0.96 | 0.20 s | 0.18 | — |
| planner, v4 | 8 / 9 | 0.98 | 0.08 s | 0.21 | — |
| planner, v4 + uncertainty fallback | 1 / 2 | 0.94 | 0.35 s | 0.11 | 7.8 % / 5.5 % |
| planner, v4 + risk fallback | 1 / 1 | 0.94 | 0.30 s | — | 6.4 % / 6.4 % |
| planner, v4 + guard | 3 / 5 | 0.86 | 0.73 s | — | 13.7 % / 11.0 % |
| planner, anchor | 31 / 31 | 1.01 | −0.20 s | 0.27 | — |
| planner, anchor + uncertainty fallback | 18 / 19 | 0.97 | 0.13 s | 0.18 | — |
| planner, anchor + risk fallback | 18 / 19 | 0.99 | 0.06 s | — | 5.0 % / 2.7 % |
| planner, anchor + guard | 3 / 5 | 0.86 | 0.66 s | — | 12.3 % / 11.0 % |
| policy, v4 | 7 / 6 | 0.90 | 0.55 s | 0.16 | — |
| policy, v4, no uncertainty term | 5 / 5 | 0.88 | 0.66 s | 0.17 | — |
| policy, v4 + guard | 2 / 3 | 0.83 | 0.80 s | — | 13.7 % / 12.3 % |
| policy, anchor | 23 / 21 | 0.95 | 0.29 s | 0.21 | — |
| policy, anchor + guard | 4 / 3 | 0.85 | 0.72 s | — | 14.2 % / 12.3 % |

Counts for coast, go, warp and the no-uncertainty policy are reconstructed from the logged rates
(1 window ≈ 0.46 %); `runs/final_eval/test_{replay,react}*.csv` are the authority.

**Statistics.** Two-sided Fisher's exact test on the counts, windows treated as independent (the same test as the
README rows): planner anchor vs v4 31 vs 8 (p = 0.0002 replay), 31 vs 9 (p = 0.0004 reactive); policy anchor vs v4
23 vs 7 (p = 0.004), 21 vs 6 (p = 0.005). A paired exact McNemar test from the per-window CSVs has not been computed
for the CNN rows yet.

## Roundabout entry (`yield_line_eval.py`, `yield_cost.sbatch`; v4 planner, validation)

| | w_yield 0 | w_yield 2 | w_yield 5 |
|---|---|---|---|
| cut-in rate (human 0.03) | 0.12 | 0.14 | 0.12 |
| short-gap entries (human 0.36) | 0.39 | 0.39 | 0.34 |
| missed gaps | 0.00 | 0.00 | 0.06 |
| mean wait at the line | 0.06 s | 0.07 s | 0.41 s |
| entered the ring within 6 s | 1.00 | 0.99 | 0.90 |
| front collisions, replay / reactive | 7–10 / 9–11 (reruns) | 9 / 8 | 9 / 5 |

Critical gap from human entries 3.07 s (Raff method).

## Uncertainty

**Who starts** (`yield_starts.py`, 3,000 val windows, 795 stopped road users, 8 samples):

| | from scratch (`cnn_b1e-4`) | anchor | v4 |
|---|---|---|---|
| AUROC of share of samples that drive off | 0.73 | 0.84 | 0.78 |
| AUROC of the prior σ | capped | 0.58 | 0.55 |
| AUROC of share of dropout masks that drive off | 0.76 | 0.85 | 0.82 |
| cars where all 8 samples agree | 0.79 | 0.76 | 0.73 |
| real start rate when ≥ 7/8 samples go | — | 0.69 | 0.60 |
| real start rate when ≤ 1/8 samples go | — | 0.04 | 0.06 |
| imagined vs true start step | 3.1 vs 5.2 | 4.9 vs 5.2 | 4.3 vs 5.2 |

**Before crashes** (`crash_uncertainty.py`, v4 planner, 1,000 val windows, 50 front/side crashes):

| time before the hit | epistemic AUROC (gap-matched) | risk AUROC | closeness AUROC | real gap |
|---|---|---|---|---|
| 0.2–1.0 s | 0.97 (0.83) | 0.98 | 0.84 | 2.2 m |
| 1.2–2.0 s | 0.93 | 0.92 | 0.78 | 5.4 m |
| 2.2–3.0 s | 0.81 | 0.81 | 0.66 | 8.9 m |
| 3.2–4.0 s | 0.77 | 0.77 | 0.64 | 9.2 m |

Epistemic term vs risk across decisions: Spearman 0.96; at matched risk it still separates crashes (AUROC 0.73 v4,
0.86 anchor). Per plan (`plan_uncertainty.py`), epistemic / risk is nearly flat (≈ 0.08–0.12 near cars).

## Ablations

**Stage-2 recipe** (from `cnn_det`; `eval_sharpness.py` at 4 s unless marked; KL from the training log):

| run | change | KL (nats) | mass | sharpness | MSE |
|---|---|---|---|---|---|
| cnn_ws | latent projection 0 | 0.01 (collapsed) | — | — | — |
| ws_pz | projection init 0.01 | 0.015 (collapsed) | 0.92 (training log) | — | — |
| ws_warm | KL warm-up 2k | 6.3 | 0.61 (training log) | — | — |
| ws_both | both | 6.5 | 0.72 (training log) | — | — |
| ws_both_long | 50k steps | ~10 | 0.66 | 0.68 | 0.0156 |
| ws_ol10_b / ws_ol20_b | 10 % / 20 % open loop | ~5 | 0.83 / 0.91 | 0.52 / 0.44 | 0.0146 / 0.0140 |
| ab_ctrl | control | — | 0.66 | 0.60 | 0.0153 |
| ab_z1 | 1 latent channel | — | 0.64 | 0.61 | 0.0151 |
| ab_res | residual decoder | — | 0.66 | 0.68 | 0.0154 |
| ab_reenc | re-encode predicted frames | — | 0.72 | 0.59 | 0.0143 |
| ab_nowd | no weight decay on the projection | — | 0.63 | 0.67 | 0.0155 |
| **ab_anchor** | prior anchor 1e-6 | 6.5 | 0.58 | 0.69 | 0.0150 |
| ab_nowarm / ab_bwarm | no warm-up / β warm-up | — | 0.74 / 0.76 | 0.62 / 0.58 | 0.0149 / 0.0146 |

Best ELBO: ab_anchor 0.00246 vs 0.00375–0.00408 for the others. Sharpness varies about ±0.05 between reruns.

**Counterfactual loss ladder** (`action_gain.py`, `plan_rank.py`; 2 s):

| | anchor | v1 (prior mean) | v2 (shared noise) | v3 (+ mass guard) | no z-dropout | v4 |
|---|---|---|---|---|---|---|
| lead gain, brake | 0.61 | 0.74 | 0.66 | 0.20 | 0.70 | 0.92 |
| lead gain, go | 0.34 | 0.38 | 0.52 | 0.13 | 0.50 | 0.69 |
| contested picks that crash | 9.6 % | 0.9 % | 0.9 % | 0 % | 1.8 % | 0 % |
| Spearman (median) | 0.30 | 0.80 | 0.87 | 0.90 | 0.79 | 0.90 |
| failure | — | erases cars at z = mean | fades cars | smears cars; brakes in 50 % of picks | incoherent samples | — |

**Other ablations** (validation):

| variant | result |
|---|---|
| v4 over 4 s (`--inv_steps 20`), 2 seeds | weaker within 2 s (lead gain 0.59–0.61), no better at 4 s |
| v4, λ 0.3 | slightly worse than λ 0.1 everywhere |
| pushforward, k 10 / 19 (`pf_train.sbatch`) | mass at 4 s 0.50 → 0.32 / 0.22; sharpness 0.76 → 0.66 / 0.56 |
| gate-free transition (`sumres_train.sbatch`), 2 seeds | lead go gain 0.79–0.80; front collisions 9, 11 |
| joint diffusion prior (`dpj_train.sbatch`), seeds 0 / 1 | lead go gain 0.87 / 0.85; who-starts AUROC 0.71 / 0.72; front 8 / 7 (seed 0, replay / reactive) |
| frozen diffusion prior (`dp_train.sbatch`) | invents cars (invented occupancy 0.88 of true at 4 s); front 7 / 7 |
| look-ahead posterior | lead gain 0.51 |
| global 1-D latent (`zglobal_v4.sbatch`, 32 / 8 dims) | more mass, as blur (sharpness 0.77 → 0.59–0.60) |

## The 4 s prior work

**Diagnosis** (`commit_probe.py`, `latent_oracle.py`, `kl_decomp.py`; 500 val windows, 412 target cars at 4 s):
v4 commitment (best car-sized box fill) 0.51 for samples, 0.53 for the prior mean, 0.67 for the posterior. Optimising
the latent noise against the true future with the transition and decoder frozen keeps 0.87 of the cars at
commitment 0.64 (|u| ≈ 0.29).

**E1-μ-B vs v4** (`commit_probe.py`, `compare_cars.py`):

| metric | v4 | E1-μ-B |
|---|---|---|
| prior-mean commitment | 0.53 | 0.60 |
| sample commitment | 0.51 | 0.62 |
| prior-mean kept (exact footprint) | 0.34 | 0.42 |
| best of 8 | 0.56 | 0.69 |
| missing | 0.11 | 0.06 |
| mass / sharpness, one sample (planner job 79010) | 0.54 / 0.77 | 0.80 / 0.84 |
| lead go gain at 2 s | 0.68 | 0.68 |

Held-out R² of the distilled correction 0.27.

**Planner horizon** (`replay_eval.py --plan_T`, job 79385, seed 0, 300 windows; front collisions):

| horizon | v4 replay / reactive | E1-μ-B replay / reactive |
|---|---|---|
| 2 s | 7 / 7 | 5 / 7 |
| 3 s | 10 / 13 | 8 / 7 |
| 4 s | 15 / 17 | 5 / 6 |

Three planner seeds at 4 s (job 80088): reactive 17/6, 14/4, 13/5 (44 vs 15); replay 15/5, 14/6, 12/5 (41 vs 16).
These are the same 300 windows each time, not 900 independent scenarios.

**Risk-weight sweep** (`--risk_scale`, jobs 80087 / 80205; reactive, 4 s; front collisions, progress, lag):

| risk weight | v4 | E1-μ-B |
|---|---|---|
| 0.5× | 26, 1.00, 0.15 s | 9, 1.00, 0.16 s |
| 1× | 17, 1.00, 0.20 s | 6, 1.00, 0.20 s |
| 1.44× | 9, 1.00, 0.20 s | 3, 0.98, 0.24 s |
| 2× | 6, 0.99, 0.23 s | 5, 0.97, 0.34 s |
| 3× | 4, 0.98, 0.31 s | 2, 0.96, 0.40 s |

**Crash windows** (`crash_windows.py`, 4 s): v4-only 10 (replay) / 12 (reactive), E1-μ-B-only 0 / 1, both 5; exact
McNemar p = 0.0020 / 0.0034 (windows assumed independent).

**Other prior experiments** (paired vs the starting model, 412 cars at 4 s):

| experiment | result |
|---|---|
| open-loop transition B / best-of-4 D | B: sharpness 0.77 → 0.40; D: commitment −0.15 (diversity collapse) |
| E1-μ-A (pixel MSE on the mean) | parked cars kept +0.32, missing 0.11 → 0.19 |
| M1 (more steps) / M2 (conv μ head, width 128) | kept +0.00 / R² 0.52 but kept −0.19 free-running |
| DAgger round | kept −0.01, commitment −0.01 |
| J1 (frozen-target JEPA) | embedding FVU 0.56 vs 0.64; kept +0.00, commitment +0.03 |
| E1-σ-ES / S1 / S2 (σ only, energy score) | energy score −0.08 / −0.08 / −0.10; kept −0.03 to −0.04 |
| S1 vs E1-μ-B in the 4 s planner, K = 1 / 4 / 8 samples (job 80206) | front 9 vs 10, 5 vs 6, 6 vs 5 |

## Not done / caveats

- No action gain or closed-loop run for the deterministic model.
- One training seed per recipe; closed-loop differences of about ±2 per 300 windows are within rerun noise.
- Only 3 validation and 3 test recordings; windows overlap in time.
- Test numbers exist for the anchor / v4 controllers only; the 4 s prior work, ablations and uncertainty analysis
  are validation only.
- The risk-sweep operating points were chosen on the same windows they are compared on; the advantage at matched
  caution (about 3 per 300) is preliminary.
- The commitment metric scores a bar spanning two close cars as two kept cars; one inspected window showed E1-μ-B
  doing this.
- Paired McNemar statistics are not yet computed for the CNN anchor / v4 closed-loop rows.

## Raw files (HPC, `runs/`, not in the repo)

`runs/<run>/{args.json,log.csv}`; `runs/final_eval/`, `runs/planner_eval/` (closed loop, crash uncertainty);
`runs/encoder_eval/commit_v4c/`, `runs/encoder_eval/e1muB/`, `runs/encoder_eval/horizon/`,
`runs/encoder_eval/horizon2/` (4 s work); Slurm `.out` files per job.
