# Scratch ViT results

Validation results use seed 0; held-out CSV counts and their provenance limitations are described separately below.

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

### Verified training commit provenance

The training commits below were recovered from each run's own Weights & Biases `wandb-metadata.json` on HPC. The checkpoint steps were also checked directly when exporting the demo weights on December 22, 2026.

| Recipe | Checkpoint step | W&B-recorded training commit | W&B run ID |
| --- | ---: | --- | --- |
| Learned-prior anchor | 19,000 | `874c3a71c23285e35c8e04968b9a18040b222fbd` | `9899039c352e` |
| Invariance v4 | 20,000 | `45b1be3933125bec63e4b4541146e263dbf1598b` | `e185af5e1443` |

The anchor was trained November 20 in the original checkout; v4 was trained December 7 in a separate checkout. The recorded commits identify the training checkout revisions, not necessarily any uncommitted code changes or the revisions used by later evaluation scripts. Exact evaluation commits remain unverified. Both demo exports contain only `model`, `wm_cfg`, `stats` and `step` (53.98 MiB each); weights are not committed to the repository.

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
