# Yield Curve — Experiment Results Supplement

This numbers-only supplement accompanies the course report. It preserves the full aggregate experiment record available to the team, including negative results not expanded in the main paper. It contains no trajectories, per-window CSVs, renders, videos, or checkpoints. Source records: Ojaswi's Dec 21 CNN consolidation, Vaibhav's scratch-ViT results note, and Gaurav's [MAE pretraining/stage results](../docs/vit_mae_results.md) and [MAE v4 results](../docs/vit_mae_v4_results.md) (merged PR #122). Repository baseline: `1c4bec2f2e932c404e30d219ee685b2f4fbd9599`. Values are transcribed aggregates; raw HPC outputs were not independently recomputed. Interpretations in the notes are provisional where not supported by matched controls. Closed-loop reruns can differ by approximately two front collisions on the same 300 scenarios. Do not compare across distinct split, seed, checkpoint, or metric protocols as if matched.

## CNN results (team consolidation; aggregate numbers)

### Common setup

All CNN results use the rounD Neuweiler roundabout, recordings 02–17 for training, 18–20 for validation and 21–23 for test. The team notes state that test was run after choices on validation. The test and validation values are not pooled.

| Setting | Value |
| --- | --- |
| Frames | ego-centred bird’s-eye raster, 0.2 s per step; 10 warm-up frames |
| Closed-loop windows | 300 per split, seed 0; “traffic windows” = road user < 15 m ahead of the human (235 val, 219 test) |
| Referees | log replay (others follow their recordings) and reactive (IDM-style followers brake for the ego) |
| Forecasting windows | 500 val windows (sharpness, commitment); 3,000 val windows (baselines, who-starts) |
| 4 s commitment probe | 412 target cars from 500 val windows; paired bootstrap 95 % intervals (`compare_cars.py`) |
| Planner | 6 plans (brake −3, gentle −1.5, coast 0, nudge +0.75, go +1.5, hold) × 4 prior samples × 4 dropout masks; 2 s horizon (`plan_T` 10) unless stated; replans every 0.2 s; w\_col 10, w\_prox 1, w\_epi 0.5, w\_prog 0.5 |
| Planner seed | seed + 1000 · window + t; `--plan_seed` varies it on fixed windows |

**Checkpoints (HPC, `runs/`)**

| Model | Path | Recipe |
| --- | --- | --- |
| Deterministic (stage 1) | `cnn_det/best.pt` | 50k steps, z = 0 |
| Stochastic anchor | `ab_anchor/last.pt` | from cnn\_det, 20k steps, β 1e-4, P\_z init 0.01, KL warm-up 2k, anchor 1e-6 |
| v4 (counterfactual) | `ab_inv4_01/last.pt` | anchor recipe + true-future counterfactual loss with abduction, λ 0.1, 2 s |
| E1-μ-B (best 4 s) | `e1mu_B/last.pt` | v4 + oracle latent corrections distilled into the prior mean |
| Policy (v4 / anchor) | `pol_v4`, `pol_v4_nou`, `pol_anchor` | 10k steps, batch 32, T 10, λ 0.5 (nou: 0) |

Each run folder has `args.json` (full recipe) and `log.csv` (training curves).

### CNN encoder: deterministic, anchor and v4

v4 reduces the leash at the cost of slightly worse pixel error. Lead gain under “go” rises from 0.34 to 0.65–0.69, and planner front collisions fall from 44 to 8 on validation and from 31 to 8 on test.

**Forecasting, validation prior rollouts (one sample; 500 windows), at 1 / 2 / 4 s**

| Model | MSE | Mass (1 = all car area kept) | Sharpness |
| --- | --- | --- | --- |
| Deterministic | 0.0051 / 0.0083 / 0.0107 | 1.02 / 1.02 / 1.04 | 0.73 / 0.57 / 0.37 |
| Anchor | 0.0058 / 0.0114 / 0.0152 | 0.92 / 0.79 / 0.55 | 0.81 / 0.74 / 0.69 |
| v4 | 0.0067 / 0.0125 / 0.0156 | 0.88 / 0.74 / 0.50 | 0.85 / 0.81 / 0.76 |

Reading: the deterministic model keeps all mass but blurs it (it predicts the conditional mean). The stochastic models stay sharp but fade. Every model trades fading against blur; the fraction of solid car area (mass × sharpness) stays at 0.38–0.46 across all twelve stage-2 variants we tried.

**Deterministic model vs baselines, MSE / empty-frame MSE (3,000 val windows), at 1 / 2 / 4 s**

| Predictor | 1 s | 2 s | 4 s |
| --- | --- | --- | --- |
| Deterministic CNN | 0.30 | 0.52 | 0.72 |
| CTRV + tuned blur | 0.31 | 0.78 | 0.96 |
| Constant turn rate (CTRV) | 0.35 | 1.04 | 1.43 |
| Constant velocity | 0.67 | 1.29 | 1.47 |
| Warp previous frame | 1.30 | 1.36 | 1.38 |
| Copy last frame | 1.57 | 1.74 | 1.95 |

Caveat: MSE rewards hedging. Also, 43 % of the true car area at 4 s comes from road users not visible during warm-up, which kinematic baselines cannot predict.

**Action gain at 2 s (1 = matches the data’s response; 0 = the car mirrors the ego)**

| Road user, ego action | Anchor | v4 |
| --- | --- | --- |
| Lead, brake | 0.61 | 0.92 |
| Lead, go | 0.34 | 0.65–0.69 |
| Stationary, brake | 0.95 | 0.96 |
| Moving, brake | 0.78 | 0.92 |
| Follower, brake (data ≈ 0.67) | 0.49 | 0.59 |

Data check: a regression on 51,739 train pairs implies a lead brake gain of 0.71 (β 0.29). Anchor’s 0.6 under braking is close to the data’s confounding. Its 0.34 under “go” goes well beyond it.

**Planning and closed loop (planner A, 2 s)**

|  | Anchor | v4 | Warp (untrained) |
| --- | --- | --- | --- |
| Contested picks that crash (114 windows) | 9.6 % | 0 % | 0 % |
| Brake rated riskier than log (real 6 %) | 56 % | 17 % | 18 % |
| Plan-ranking Spearman vs real, median / mean | 0.30 / 0.16 | 0.90 / 0.78 | 1.00 / 0.80 |
| Front collisions, val, replay / reactive (235) | 44 / 43 | 8 / 10 | 7 / 9 |
| Front collisions, test, replay / reactive (219) | 31 / 31 | 8 / 9 | 3 / 4 |
| Progress, val replay | 1.05 | 1.03 | 1.00 |

Open gap: the notes have no action gain or closed-loop run for the deterministic model. Either mark that cell “not run” in the combined table, or rerun before the freeze.

### CNN ablations

The stage-2 recipe, the counterfactual loss and the transition were each ablated one change at a time against a control. Only v4’s true-future target with abduction substantially reduced the leash without erasing, fading or smearing cars.

**Stage-2 recipe (from cnn\_det, 10–20k steps; 500 val windows, one prior sample at 4 s)**

| Run | Change | KL (nats) | Mass | Sharpness | MSE |
| --- | --- | --- | --- | --- | --- |
| cnn\_det | deterministic | — | 1.04 | 0.37 | 0.0107 |
| cnn\_ws | P\_z weight 0 | 0.01 (collapsed) | — | — | — |
| ws\_pz | P\_z init 0.01 | 0.015 (collapsed) | 0.92 (training log) | — | — |
| ws\_warm | KL warm-up 2k | 6.3 | 0.61 (training log) | — | — |
| ws\_both | P\_z 0.01 + warm-up | 6.5 | 0.72 (training log) | — | — |
| ws\_both\_long | 50k steps | \~10 | 0.66 | 0.68 | 0.0156 |
| ws\_ol10\_b / ws\_ol20\_b | 10 % / 20 % open-loop | \~5 | 0.83 / 0.91 | 0.52 / 0.44 | 0.0146 / 0.0140 |
| ab\_ctrl | control | — | 0.66 | 0.60 | 0.0153 |
| ab\_z1 | 1 latent channel | — | 0.64 | 0.61 | 0.0151 |
| ab\_res | residual decoder | — | 0.66 | 0.68 | 0.0154 |
| ab\_reenc | re-encode predicted frames | — | 0.72 | 0.59 | 0.0143 |
| ab\_nowd | no weight decay on P\_z | — | 0.63 | 0.67 | 0.0155 |
| **ab\_anchor** | prior anchor 1e-6 | 6.5 | 0.58 | 0.69 | 0.0150 |
| ab\_nowarm / ab\_bwarm | no warm-up / β warm-up | — | 0.74 / 0.76 | 0.62 / 0.58 | 0.0149 / 0.0146 |

ab\_anchor has the best ELBO (0.00246 vs 0.00375–0.00408) and the best 1 s numbers (mass 0.93, MSE 0.0057), so it became the anchor. Without the anchor, every prior and posterior log-variance sat at the cap (6.0). Sharpness varies about ±0.05 between reruns of the same recipe.

**Counterfactual (“invariance”) loss ladder, 2 s action gain and planning**

|  | Anchor | v1 (prior mean) | v2 (shared noise) | v3 (+ mass guard) | No z-dropout | **v4 (true future + abduction)** |
| --- | --- | --- | --- | --- | --- | --- |
| Lead gain, brake | 0.61 | 0.74 | 0.66 | 0.20 | 0.70 | 0.92 |
| Lead gain, go | 0.34 | 0.38 | 0.52 | 0.13 | 0.50 | 0.69 |
| Moving gain, brake | 0.78 | 0.84 | 0.64 | 0.17 | 0.86 | 0.92 |
| Contested picks that crash | 9.6 % | 0.9 % | 0.9 % | 0 % | 1.8 % | 0 % |
| Ranking Spearman (median) | 0.30 | 0.80 | 0.87 | 0.90 | 0.79 | 0.90 |
| Hit-car coverage | 1.00 | — | 0.66 | 2.27 | 1.01 | 0.91 |
| How it was gamed | — | erases cars at z = mean | fades cars | smears cars (freezes: brake 50 % of picks) | incoherent samples | — |

v4 with λ 0.3 was slightly worse everywhere than λ 0.1.

**Other ablations (validation)**

| Variant | Result |
| --- | --- |
| v4 trained over 4 s (`inv_steps 20`), 2 seeds | weaker within 2 s (lead gain 0.59–0.61); no better at 4 s |
| Pushforward (k prior steps, then one ELBO step), k 10 / 19 | mass at 4 s 0.50 → 0.32 / 0.22; sharpness 0.76 → 0.66 / 0.56 |
| Gate-free transition (SumCell, no residual decoder), 2 seeds | lead go gain 0.79–0.80; front collisions 9, 11 (v4 7–10); slightly worse fading at 4 s |
| Joint diffusion prior, 2 seeds | lead go gain 0.87 / 0.85; who-starts AUROC 0.71 / 0.72 (v4 0.78); collisions 8 / 7 |
| Frozen diffusion prior on v4 | invents cars (invented occupancy 0.88 of true at 4 s); collisions 7 / 7 |
| Look-ahead posterior | stronger leash (lead gain 0.51) |
| Global 1-D latent (32 or 8 dims) | more mass, as blur |
| Re-encoding / residual decoder (earlier model) | lost more cars (0.24 vs 0.18) / no change (±0.01) |

### Controller results

With either controller, the leashed anchor model hits the car ahead 3–4× as often as v4 on unseen test recordings: planner 31 vs 8 front collisions (Fisher p = 0.0002), policy 23 vs 7 (p = 0.004). A lowest-risk fallback brings v4 to 1–2 crashes at about 4 % less progress.

**Test, recordings 21–23, 219 traffic windows (run once; jobs 43309, 44126, 49342)**

| Controller | Front collisions, replay / reactive | Progress | Lag | Gap < 2 m | Rear, replay / reactive |
| --- | --- | --- | --- | --- | --- |
| Human | 0 / 0 | 1.00 | 0 | 0.09 | — |
| Coast | 2 / 5 | 0.82 | 1.00 s | 0.11 | — |
| Go | 92 / 90 | 1.32 | −1.40 s | 0.55 | — |
| Planner, warp (untrained) | 3 / 4 | 0.96 | 0.20 s | 0.18 | — |
| Planner, v4 | 8 / 9 | 0.98 | 0.08 s | 0.21 | — |
| Planner, v4 + uncertainty fallback | 1 / 2 | 0.94 | 0.35 s | 0.11 | 7.8 % / 5.5 % |
| Planner, v4 + risk fallback | 1 / 1 | 0.94 | 0.30 s | — | 6.4 % / 6.4 % |
| Planner, v4 + headway guard | 3 / 5 | 0.86 | 0.73 s | — | 13.7 % / 11.0 % |
| Planner, anchor | 31 / 31 | 1.01 | −0.20 s | 0.27 | — |
| Planner, anchor + uncertainty fallback | 18 / 19 | 0.97 | 0.13 s | 0.18 | — |
| Planner, anchor + risk fallback | 18 / 19 | 0.99 | 0.06 s | — | 5.0 % / 2.7 % |
| Planner, anchor + headway guard | 3 / 5 | 0.86 | 0.66 s | — | 12.3 % / 11.0 % |
| Policy, v4 | 7 / 6 | 0.90 | 0.55 s | 0.16 | — |
| Policy, v4, no uncertainty term | 5 / 5 | 0.88 | 0.66 s | 0.17 | — |
| Policy, v4 + guard | 2 / 3 | 0.83 | 0.80 s | — | 13.7 % / 12.3 % |
| Policy, anchor | 23 / 21 | 0.95 | 0.29 s | 0.21 | — |
| Policy, anchor + guard | 4 / 3 | 0.85 | 0.72 s | — | 14.2 % / 12.3 % |

Counts for coast, go, warp and the no-uncertainty policy are reconstructed from the logged rates (1 window ≈ 0.46 %); check them against the CSVs. Progress, lag and gap are from log replay.

**Validation, recordings 18–20, 235 traffic windows**

| Controller | Front collisions, replay / reactive | Progress | Lag |
| --- | --- | --- | --- |
| Coast | 10 / 11 | 0.83 | 0.96 s |
| Planner, warp | 7 / 9 | 1.00 | 0 |
| Planner, v4 | 8 / 10 | 1.03 | −0.14 s |
| Planner, v4, w\_epi 10 (threshold 0.1) | 5 / 7 | 1.00 | 0 |
| Planner, v4 + uncertainty fallback | 3 / 2 | 0.97 | 0.31 s |
| Planner, v4 + risk fallback | 4 / 5 | 1.00 | 0.20 s |
| Planner, v4 + guard | 6 / 4 | 0.86 | 0.77 s |
| Planner, anchor | 44 / 43 | 1.05 | −0.32 s |
| Planner, anchor + uncertainty fallback | 23 / 24 | 1.00 | −0.11 s |
| Planner, anchor + risk fallback | 24 / 28 | 1.00 | −0.12 s |
| Planner, anchor + guard | 7 / 5 | 0.89 | 0.65 s |
| Policy, v4 | 7 / 5 | 0.93 | 0.45 s |
| Policy, v4, no uncertainty term | 6 / 8 | 0.90 | 0.58 s |
| Policy, anchor | 31 / 31 | 1.00 | 0.17 s |

**Yield cost on the v4 planner (validation)**

|  | w\_yield 0 | w\_yield 2 | w\_yield 5 |
| --- | --- | --- | --- |
| Cut-in rate (human 0.03) | 0.12 | 0.14 | 0.12 |
| Short-gap entries (human 0.36) | 0.39 | 0.39 | 0.34 |
| Mean wait at the line | 0.06 s | 0.07 s | 0.41 s |
| Front collisions, replay / reactive | 7–10 / 9–11 | 9 / 8 | 9 / 5 |

**Readings**

- The uncertainty fallback is a high-risk safety mode. A trigger on the cheapest plan’s risk at the same firing rate (v4 \~9 % of steps) does as well on val and test.
- A 4 s constant-speed headway guard on observed gaps erases the anchor–v4 gap (3 vs 3 on test). This suggests that short, leash-biased imagination contributes to the failures, although model and controller effects are not fully isolated. The guard costs progress (0.83–0.86) and adds rear collisions (11–14 %).
- PPUU’s pixel-variance term in the policy has no measurable effect (test 7 vs 5). The policy learns within \~500 steps, then plateaus; the collision term gives almost no gradient.
- The policy cuts in where the human yields (not counted by front-collision metrics) and holds \~8 m/s on exits because of the lateral-acceleration cost. H2 (over-yielding) was not supported.

### Uncertainty analysis

The model knows who goes, with AUROC 0.84 for anchor and 0.78 for v4, but that knowledge sits in which future it samples, not in the prior’s width. The planner’s epistemic term warns of crashes 1–3 s ahead, mostly because it tracks risk.

**Where (validation, 2 s): the entry queues.** Hotspots sit 21–29 m from the centre on the W, N and S approach arms. Relative to their motion bin, error there is 1.5–2.1× expected but the prior σ only 1.08–1.16×. Prior samples are under-dispersed: sample spread is about 3–5× smaller than the error of the sample mean (rough pooled factor).

**Stopped road users: who starts within 2 s (795 cars, 3,000 overlapping windows)**

|  | From scratch (cnn\_b1e-4) | Anchor | v4 |
| --- | --- | --- | --- |
| AUROC of share of 8 samples that drive off | 0.73 | 0.84 | 0.78 |
| AUROC of the prior σ | capped | 0.58 | 0.55 |
| AUROC of share of 8 dropout masks that drive off | 0.76 | 0.85 | 0.82 |
| Cars where all 8 samples agree | 0.79 | 0.76 | 0.73 |
| Real start rate when ≥ 7/8 samples go | — | 0.69 | 0.60 |
| Real start rate when ≤ 1/8 samples go | — | 0.04 | 0.06 |
| Imagined vs true start step | 3.1 vs 5.2 | 4.9 vs 5.2 | 4.3 vs 5.2 |
| Masks flag confident latent mistakes (AUROC) | 0.53 | 0.65 | 0.63 |

Readings: go/wait is near-deterministic in every latent model. Single-latent resampling changes a spot’s emptiness by more than 0.5 in only 6–7 % of flips, so the latent adds position jitter. Every model is biased toward “go”; the “stay” end is calibrated. v4 is worse than anchor here, a cost of the invariance training.

**Uncertainty before crashes (v4 planner, 1,000 val windows, 50 front/side crashes)**

| Time before the hit | Epistemic AUROC (gap-matched) | Risk AUROC | Closeness AUROC | Real gap |
| --- | --- | --- | --- | --- |
| 0.2–1.0 s | 0.97 (0.83) | 0.98 | 0.84 | 2.2 m |
| 1.2–2.0 s | 0.93 | 0.92 | 0.78 | 5.4 m |
| 2.2–3.0 s | 0.81 | 0.81 | 0.66 | 8.9 m |
| 3.2–4.0 s | 0.77 | 0.77 | 0.64 | 9.2 m |

- Epistemic term vs risk: Spearman 0.96. At matched risk the epistemic term still separates crashes (AUROC 0.73 v4, 0.86 anchor). PPUU’s pixel variance is weaker (gap-matched 0.68).
- Per plan, epistemic / risk is nearly flat (≈ 0.08–0.12 near cars), so a strong epistemic penalty acts as extra risk weight (val 8 → 5).
- This is why the risk-triggered fallback matches the uncertainty fallback (see Controller results).

**Distributional (σ) training at 4 s (412 target cars, paired vs E1-μ-B)**

| Variant | Energy score | minFDE (m) | Between-sample spread | Kept | Commitment |
| --- | --- | --- | --- | --- | --- |
| E1-σ-ES (σ half only, energy score) | −0.08 \[−0.14, −0.02\] | −0.13 | +1.8 | −0.03 | −0.02 |
| S1 (history-balanced) | −0.08 \[−0.14, −0.03\] | −0.15 | +3.0 | −0.04 | −0.01 |
| S2 (residual σ head, width 48) | −0.10 \[−0.16, −0.03\] | −0.11 | +2.0 | −0.03 | −0.02 |

In the 4 s planner (reactive), S1 vs E1-μ-B front collisions: K = 1: 9 vs 10; K = 4: 5 vs 6; K = 8: 6 vs 5 prior samples per plan. σ training improves calibration metrics but not driving. More samples help both models.

### Long-horizon fading and latent experiments

The prior interventions suggest that v4 fading at 4 s is partly attributable to its prior mean; the state and decoder can still represent cars with suitable latent information. Distilling oracle latent corrections into the prior mean (E1-μ-B) keeps cars of every kind. With the 4 s planner it cuts front collisions from 44 to 15 over three seeds at equal planner weights.

**Diagnosis (v4, 500 val windows)**

- State and removal probes: the state still tracks each car along its real path; exact position is lost only on prior rollouts.
- Latent oracle: optimising the noise u in z = μ + σu against the true future, with the transition and decoder frozen, keeps 0.87 of cars at 4 s (commitment 0.64) at |u| ≈ 0.29. The renderer can draw the cars sharp.
- Commitment at 4 s (best car-sized box fill): v4 samples 0.51, prior mean 0.53, posterior 0.67 (ceiling).
- KL decomposition: the open-loop runs (B, D) collapse the posterior on drifted states, because the KL is applied where z comes from the prior.

**Fixes tried at 4 s (paired vs the starting model, 412 target cars)**

| Experiment | What changes | Result |
| --- | --- | --- |
| Run B / D (open-loop 0.2; best-of-4) | transition trained on prior rollouts | B: sharpness 0.77 → 0.40; D: diversity collapses (commitment −0.15) |
| E1-μ-A | μ half of the prior head, pixel MSE | parked cars kept +0.32, but uncertain cars fade (missing 0.11 → 0.19) |
| **E1-μ-B** | oracle corrections distilled into μ, latent-space loss | see table below; held-out R² 0.27 |
| M1 / M2 | more steps / conv μ head width 128 | kept +0.00 / R² 0.52 but free-running collapse (kept −0.19) |
| DAgger round (dataset aggregation for the latent prior) | relabel E1-μ-B’s own states | kept −0.01, commitment −0.01 |
| J1 (frozen-target JEPA) | embedding-space dynamics | embedding FVU 0.56 vs 0.64; kept +0.00, commitment +0.03 |
| σ variants (E1-σ-ES, S1, S2) | σ half only, energy score | energy score −0.08 to −0.10; no driving gain (see Uncertainty analysis) |

**E1-μ-B vs v4 at 4 s**

| Metric | v4 | E1-μ-B |
| --- | --- | --- |
| Prior-mean commitment | 0.53 | 0.60 |
| Sample commitment | 0.51 | 0.62 |
| Prior-mean kept (exact footprint) | 0.34 | 0.42 |
| Best of 8 | 0.56 | 0.69 |
| Missing | 0.11 | 0.06 |
| Mass / sharpness, one prior sample | 0.54 / 0.77 | 0.80 / 0.84 |
| Lead gain under “go” at 2 s | 0.68 | 0.68 |

Every kind of car (parked, starter, lead, moving) gains 0.10–0.15 in commitment.

**Planner horizon, front collisions of 300 windows, reactive / log replay (risk weight 1×, seed 0)**

| Horizon | v4 | E1-μ-B |
| --- | --- | --- |
| 2 s | 7 / 7 | 7 / 5 |
| 3 s | 13 / 10 | 7 / 8 |
| 4 s | 17 / 15 | 6 / 5 |

Over three planner seeds at 4 s: reactive 44 vs 15, log replay 41 vs 16 (same 300 windows each time, so 900 episodes, not 900 independent scenarios).

**Risk-weight sweep, 4 s, reactive: front collisions, progress, lag**

| Risk weight | v4 | E1-μ-B |
| --- | --- | --- |
| 0.5× | 26, 1.00, 0.15 s | 9, 1.00, 0.16 s |
| 1× | 17, 1.00, 0.20 s | 6, 1.00, 0.20 s |
| 1.44× | 9, 1.00, 0.20 s | 3, 0.98, 0.24 s |
| 2× | 6, 0.99, 0.23 s | 5, 0.97, 0.34 s |
| 3× | 4, 0.98, 0.31 s | 2, 0.96, 0.40 s |

Reading: most of the gap can be reproduced by raising v4’s risk weight. This is consistent with fading making v4 underestimate risk; the sweep scales collision, proximity and epistemic terms together, so it does not isolate which. At matched progress and lag, E1-μ-B keeps about 3 fewer crashes per 300 (v4 1.44×: 9 vs E1-μ-B 1×: 6). That is within single-run noise, so it is preliminary.

**Crash windows (4 s):** v4-only crashes 10 (replay) / 12 (reactive), E1-μ-B-only 0 / 1, both 5 (exact McNemar p = 0.0020 / 0.0034, windows assumed independent). Scoring v4’s observations with E1-μ-B in the last 2 s before v4-only crashes, it would pick a different plan 50–57 % of the time vs 27 % in 28 no-crash controls. The controls are not matched for difficulty, so this suggests a mechanism rather than establishing one.

**Qualitative limitation:** one reviewed example showed merged cars; a merged bar can score as retained for both cars. This was not quantified across windows.

### Negative results and observations

Most negative results share one pattern: when a loss can be satisfied by an empty, faint or blurred prediction, the model finds that shortcut.

| Attempt | Result | Likely reason |
| --- | --- | --- |
| Self-consistency invariance v1–v3 | erased, faded or smeared cars; v3 freezes (brake 50 % of picks) | two imagined futures agree most cheaply when both are empty or blurred |
| Invariance over 4 s | weaker within 2 s, no better at 4 s | at 4 s the targets concern mostly faded cars |
| Pushforward through the ELBO | more fading and blur, worse for larger k | the posterior sees the real next frame and patches the car into z |
| Open-loop training (B), best-of-4 (D) | blur; diversity collapse | MSE on prior rollouts rewards hedging; posterior collapse on drifted states |
| Pixel-MSE mean training (E1-μ-A) | uncertain cars fade | MSE pays for the conditional mean |
| Larger μ head (M2) | R² 0.52 but free-running collapse | exposure bias: trained on oracle states, run on its own |
| DAgger round | no gain | E1-μ-B’s own-state corrections are not predictable from h |
| JEPA-style embedding dynamics (J1) | better embedding prediction, no more cars kept | embedding error does not measure per-car commitment |
| σ training (3 variants) | calibration gain only | the Gaussian latent mostly adjusts positional spread |
| PPUU pixel-variance cost in the policy | no effect (test 7 vs 5) | weaker signal than the risk-based term |
| Strong epistemic penalty | modest (8 → 5) | uncertainty ≈ 0.1 × risk, so it acts as extra risk weight |
| Joint diffusion prior | who-starts AUROC 0.78 → 0.71–0.72 | easy-to-predict latents lost go/wait information |
| No z-dropout | incoherent samples; PPUU’s action-sensitivity finding did not replicate | latent capped by β 1e-4 + anchor |

**Observations worth reporting**

- Every stage-2 variant keeps solid car area at 0.38–0.46 at 4 s: training changes trade fading for blur.
- Untrained predict-then-warp beats every trained fix under log replay, but replay shares its no-reaction assumption, so replay cannot show warp’s errors.
- Crash windows are over-mirroring windows: the lead overreacts in both directions (brake gain −0.42 there vs 0.41 in controls); the hit car is moved, not erased.
- Predictions were recorded before each run; the wrong ones are kept in the project handoff notes.


## Scratch ViT (validation, seed 0)

### Runs and checkpoints

| Run | Checkpoint | Training |
| --- | --- | --- |
| Deterministic | `vit_det_wandb_s0/best.pt`, step 42,000 | Stage one; training continued to 50,000 steps |
| Learned-prior anchor | `vit_sto_wandb_s0/best.pt`, step 19,000 | 20,000-step stage two; initialized from the deterministic best checkpoint |
| Fixed prior | `vit_sto_fixedprior_wandb_s0/best.pt` | 20,000-step stage two, same deterministic initialization |
| Open-loop 10% | `vit_sto_ol10_wandb_s0/best.pt`, step 20,000 | Anchor recipe with `p_openloop=0.10` |
| Invariance v4 | `vit_sto_inv4_wandb_s0/best.pt`, step 20,000 | Anchor recipe plus truth-target counterfactual invariance, weight 0.1 |

The half-weight invariance run (weight 0.05) has no verified result. The initial submission failed on HPC and the replacement outcome was not verified in the available notes.

The stochastic runs use seed 0, `pz_init_scale=0.01`, 2,000 KL warmup steps and beta `1e-4`; learned-prior runs use `anchor_prior=1e-6`. The v4 loss uses the true future as the counterfactual target and reuses detached posterior latents under the changed action. The v4 and earlier runs used different code revisions; the v4 checkout supported the new loss.

### Forecast quality

`eval_sharpness.py`: same 500 seed-0 validation windows, batch 16, one prior sample per stochastic model. Mass is predicted divided by true occupancy; sharpness is relative to truth. A mass near one does not establish correct localization.

| Model | 1 s MSE | 2 s MSE | 2 s mass | 2 s sharpness | 4 s MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deterministic | 0.0061 | 0.0109 | 1.03 | 0.45 | 0.0143 |
| Learned-prior anchor | 0.0061 | 0.0124 | 0.75 | 0.67 | 0.0157 |
| Fixed prior | 0.0070 | 0.0138 | 0.74 | 0.77 | 0.0166 |
| Open-loop 10% | 0.0067 | 0.0118 | 1.04 | 0.38 | 0.0141 |
| Invariance v4 | 0.0074 | 0.0139 | 0.67 | 0.73 | 0.0157 |

The open-loop run improves 2 s mass and MSE relative to the anchor but is less sharp. V4 improves action conditioning below while its single-sample factual MSE and mass worsen at 2 s. These are single-seed, single-sample forecast estimates.

### Action gain

`action_gain.py`: 300 seed-0 validation windows, four samples and four masks. Gain near 1 means a road user shifts in the ego frame as expected under the replayed counterfactual ego action; gain near 0 indicates it remains attached to the ego. Counts below are the intersection of cases scored by all three models, matched on window, track, group, plan and horizon. These are eligible-case counts, not the total number of possible road users.

| 2 s case | Common cases | Anchor median | V4 median | Open-loop median |
| --- | ---: | ---: | ---: | ---: |
| Lead, brake | 69 | 0.507 | 0.955 | 0.030 |
| Lead, go | 72 | 0.371 | 0.761 | 0.110 |
| Stationary, brake | 17 | 0.915 | 0.940 | 0.890 |
| Stationary, go | 26 | 0.863 | 0.866 | 0.805 |
| Follower, brake | 34 | 0.626 | 0.575 | 0.527 |
| Follower, go | 15 | 0.735 | 0.807 | 0.626 |

V4 substantially improves lead gain on the common cases while the stationary controls remain similar. Followers can react to the ego; their gain does not have a known target of 1. A recording-level bootstrap used only three validation recordings, so its intervals should not be treated as precise population-level uncertainty.

### MPC validation

Frozen model-predictive controller, 300 validation windows, seed 0, 30-step episodes, 10-step planning horizon, four samples and four masks. The traffic subset contains 235 windows where the human had a road user within 15 m ahead. Window IDs, recording/ego identities and traffic subset were checked across the CNN and scratch-ViT results. Progress below is the median over the 208 traffic windows with finite progress for all four models. Collision types can overlap.

| Referee | Model | Front | Front or side | Rear | Common-case progress |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary replay | CNN anchor | 44 | 49 | 8 | 1.046 |
| Ordinary replay | CNN v4 | 8 | 13 | 10 | 1.021 |
| Ordinary replay | ViT anchor | 38 | 43 | 8 | 1.050 |
| Ordinary replay | ViT v4 | 8 | 13 | 14 | 1.003 |
| Reactive replay | CNN anchor | 43 | 49 | 7 | 1.044 |
| Reactive replay | CNN v4 | 10 | 14 | 10 | 1.021 |
| Reactive replay | ViT anchor | 39 | 44 | 7 | 1.049 |
| Reactive replay | ViT v4 | 11 | 16 | 6 | 1.007 |

In ordinary replay, front-or-side collisions occurred in 33 traffic windows only for the ViT anchor, three only for ViT v4, and ten for both. In reactive replay the corresponding counts were 31, three and 13. V4 reduces these collisions for both encoders, with a progress and forecast-quality tradeoff; ordinary-replay rear collisions increased for the ViT. CNN checkpoints were `last.pt` at step 20,000; ViT anchor and v4 were selected `best.pt` checkpoints at steps 19,000 and 20,000. Reported GPU rerun variability is a few collisions, so the small CNN–ViT v4 differences do not establish an encoder winner.

The open-loop ViT MPC had 49 front, 52 front-or-side and 10 rear collisions in the ordinary-replay traffic subset, with median progress 1.071 over 207 finite cases. Against the ViT anchor, front-or-side collisions occurred in three windows only for anchor, 12 only for open-loop and 40 for both.


### Held-out result provenance

Scratch ViT per-window test CSVs contain recordings 21-23 and 300 matched windows. Front collisions are 30 to 6 in replay and 31 to 4 in reactive replay, for policies labelled seed 0. The CSVs do not establish a second training seed; the exact evaluation command, checkpoint files, and code revision remain unverified. Keep these results separate from the CNN test comparison until protocols are reconciled. The half-weight invariance run is unverified, not a measured negative result.

## MAE-ViT

Full aggregate tables, protocols, pretraining and stage-1/2 results (including the superseded run, ladder, uncertainty, leakage and baselines) are already in [vit_mae_results.md](../docs/vit_mae_results.md). The [v4 comparison](../docs/vit_mae_v4_results.md) includes lead/follower/stationary action gain, paired replay/reactive metrics, yield-line measures, sharpness, and motion initiation. Those two existing files are the detailed MAE supplement; do not interpret their one-seed validation comparisons as a controlled pretraining study.

## Run coverage and outstanding verification

- CNN deterministic action-gain and MPC results are not available in the consolidation; do not infer them from the stochastic checkpoints.
- Scratch ViT includes deterministic, anchor, fixed-prior, open-loop 10%, and v4; half-weight v4 is unverified. Test collision counts were checked against per-window CSVs; evaluation command, checkpoint files, and code revision need confirmation.
- MAE includes pretraining, deterministic, an older superseded stochastic recipe, anchor, and v4; no held-out evaluations.
- No new training is required to report the established results. For stronger claims, replicate across independently trained seeds and recordings; verify individual residual collisions and the matched-caution trade-off.
