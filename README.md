# Yield Curve: can a world model learned from driving logs predict how others react to us?

An action-conditioned, stochastic video world model of a real roundabout, learned from drone recordings,
with planners that drive inside it. NYU Computer Vision (Prof. Saining Xie), Fall 2026.
Team: Ojaswi Kaushik, Vaibhav Chaudhari, Gaurav Kumar.

**Short answer: mostly no, and we can say why.** A model trained only on logs learns that our car drags
the car ahead along with it, because in human driving both accelerate together. We call this the *leash*.
Planners inside a leashed model crash about 4× as often (3.4–5.5× across encoders and referees). A counterfactual
training objective cuts those crashes about fourfold, reproduced across three encoders. What remains comes from the planner and from cars the model fails
to imagine.

## The model

```mermaid
flowchart LR
    S["10 past frames<br/>64×64, ego-centric"] --> E["Encoder<br/>CNN · ViT · MAE-ViT"]
    E --> G["ConvGRU state h<br/>256×8×8"]
    A["ego action<br/>accel, curvature"] --> U(("+"))
    Z["latent z, 8×8×8<br/>train: posterior q(z|h, next frame)<br/>imagine: prior p(z|h)"] --> U
    U --> G
    G --> D["Decoder"] --> P["next frame:<br/>other road users"]
    G -. "repeat, 4 s" .-> G
```

- **Data:** [rounD](https://levelxdata.com/round-dataset/), Neuweiler roundabout, rendered as 64×64 ego-centric
  frames (red road, green other road users, blue ego). Split by recording, so test traffic is never seen.
- **Training:** deterministic stage (50k steps), then stochastic stage (20k steps) with a per-cell Gaussian
  latent, learned prior, KL loss and z-dropout. See [`docs/training_protocol.md`](docs/training_protocol.md).
- **Planner:** 6 action plans (brake … go) × 4 prior samples × 4 masks over 2 s; cost = collision + proximity
  + progress + comfort; drive the cheapest for 0.2 s, replan. A PPUU-style learned policy is also included.
- **Referees:** closed-loop on held-out recordings, with the logged traffic replayed as recorded, or with
  reactive traffic (a car-following model, so other cars can brake for us).

## The leash and the fix

We measure an **action gain** per road user: change the ego's plan, and compare how far the model moves
another car between the two imagined futures with how far it really moves relative to the ego.
1 is correct; 0 means the car is glued to the ego.

- **Leash:** under "go", only **34%** of the car ahead's real motion survives in the baseline model.
- **Fix (v4):** during training, imagine other ego actions and require road users that cannot react in time
  to follow their **true recorded future** (counterfactual invariance against the truth, plus abduction of
  the latent). Softer versions, which only asked imagined futures to agree with each other, were gamed.

Closed-loop planner front-collision counts. These rows use different splits and window subsets, so they are not a matched comparison of encoder performance:

| Encoder | Baseline | v4 | Split |
| --- | --- | --- | --- |
| CNN | 31 | **8** | test replay, 219 traffic windows (300 total) |
| ViT (from scratch) | 30 | **6** | test replay, 300 windows; seed-0 policy labels; counts checked against CSV; run provenance incomplete |
| MAE-pretrained ViT | 37 | **10** | validation replay, 300 windows (235 with traffic); paired exact McNemar p = 4.6e-7 |

Scratch ViT test reactive replay yields 31 to 4 front collisions over 300 windows in the same seed-0-labeled policies. These CSVs do not establish a second training seed; the exact evaluation command, checkpoint files, and code revision remain unverified.

The matched validation evaluations show a large collision reduction within each encoder. Further loosening the leash in CNN experiments did not clearly improve collision counts.

## What else we found

- **Past v4, a better model stops paying.** Remaining crashes are the planner trading risk for progress.
  Falling back to the lowest-risk plan when risk spikes cuts them 8 → 1.
- **Cut-ins are not the leash.** Every model enters in front of ring traffic about 4× as often as humans
  (0.12–0.13 of entries vs 0.03; Raff critical gap 3.07 s). A yield cost made the planner wait 7× longer,
  with no fewer cut-ins: the model rarely imagines cars arriving from upstream.
- **Cars fade in imagination, and it's the latent.** With the true future in the loop (posterior), cars
  persist; under the factorised prior, a third or more fade within 4 s. A PPUU-style global latent keeps
  more of them (mass 0.54 → 0.68–0.72) but as blur (sharpness 0.77 → 0.59–0.60), with no fewer crashes.
- **Negative results:** we did not observe a clear MAE pretraining benefit (not a controlled comparison); training on the model's own rollouts gave the best
  forecasts and the worst leash.

The full write-up is in the [course report (PDF)](report/Yield_Curve_Report.pdf), with [LaTeX source](report/Yield_Curve_Report.tex), a [detailed results supplement](report/results_supplement.md), and [scratch-ViT results](docs/scratch_vit_results.md). The report distinguishes validation from test results and documents protocols and limitations.

## Demo
An interactive demo of the models (the leash comparison and the closed-loop drives, for 14 validation scenes and 7 models):
**https://gk2839-yield-curve-demo.static.hf.space/**, password: `dzohhwwlwHPplL8s`.
It is pre-rendered, so it needs no data or models. Its images are rendered from the rounD recordings (rounD (c) fka, used
under its licence): for use within the course only, please do not redistribute. The live version, which can run any scene but
needs your own rounD copy and the checkpoints, and the code that builds the page are in [`demo/`](demo/README.md).

## Running it

```bash
pip install numpy pandas opencv-python-headless matplotlib imageio torch pytest
python -m pytest tests
python scripts/build_cache.py --data_dir $DATA --out_dir $SCRATCH/round_cache   # needs your own rounD access
python scripts/train_wm.py ...        # two stages, see docs/training_protocol.md
python scripts/replay_eval.py ...     # closed-loop crashes (--reactive for reactive traffic)
python scripts/action_gain.py ...     # the leash measurement
python scripts/yield_line_eval.py ... # entries, gaps, cut-ins at the yield line
```

The team ran everything with Python 3.9 and torch 2.8 ([`docs/team_setup.md`](docs/team_setup.md)). With a newer torch (checked
with 2.16) the test suite gives 241 passed, 1 skipped and 1 failed: the seeded, stochastic
`tests/test_diffusion_prior.py::test_learns_two_correlated_modes_a_gaussian_cannot`, which covers a side experiment (the diffusion
prior), not the main results.

`scripts/hpc/` contains Slurm scripts for many experiments. See the results documents for run settings and known provenance gaps.
Setup details, conventions and the team workflow: [`docs/team_setup.md`](docs/team_setup.md).

**Where things are.** Everything is on `main`: the code, the report (`report/`), the numbers-only results
(`docs/*_results.md`, `report/results_supplement.md`) and the demo (see **Demo** above; the live Gradio version in [`demo/README.md`](demo/README.md) needs your own rounD copy and
the checkpoints).

## Layout

```
roundabout_wm/   data pipeline, renderer, world model, encoders, controllers (planner, policy, costs), yield-line metrics
scripts/         training, evaluation, diagnostics; scripts/hpc/ = Slurm jobs
tests/           conventions, model contracts (no future leakage), controllers, metrics
docs/            decisions, training protocol, experiment notes and the numbers-only results documents
report/          the report (PDF, LaTeX source and figure) and its results supplement
demo/            the interactive demo: live Gradio app, pre-rendered version and the builder of the shareable page
```

## Data licence

rounD is licensed for non-commercial research and **may not be redistributed**. This repository includes a small rounD-derived illustration in the report; it does not contain the underlying recordings, caches, videos or checkpoints. Confirm the dataset terms for any use or redistribution of derived material. Request your own access from
[levelXdata](https://levelxdata.com/round-dataset/) to run it.

## References

- M. Henaff, A. Canziani, Y. LeCun. *Model-Predictive Policy Learning with Uncertainty Regularization for
  Driving in Dense Traffic* (PPUU). ICLR 2019.
- R. Krajewski et al. *The rounD Dataset: A Drone Dataset of Road User Trajectories at Roundabouts in Germany.*
  ITSC 2020.
