# Yield Curve — interactive research demo

**Website:** [Yield Curve on Netlify](https://lucent-squirrel-2fa873.netlify.app/) (a deployment exists; public access depends on the Netlify visibility setting).

An interactive companion to our NYU Courant Computer Vision research project, [Yield Curve: Diagnosing Action Confounding in Visual World Models for Driving](../report/Yield_Curve_Report.pdf). The public demo illustrates how the anchor and counterfactual-invariance v4 world models respond to different ego actions and how that affects model-predictive control (MPC).

## What can I explore?

- **Concept:** analytic kinematics illustrate action confounding (the leash effect); this is an illustration, not neural inference.
- **Forecast:** compare actual sampled 4-second occupancy forecasts under brake, coast and go action presets, using trained checkpoints.
- **MPC drive:** replay the genuine 6-second closed-loop planner runs under independently scripted traffic; compare speed curves, scrub the timeline and inspect collisions or completed episodes.
- **Results:** all four synthetic scenarios, plus separately labelled aggregate validation results from the course report.

The initial release includes the scratch ViT anchor and v4 models (12 forecast comparisons and four MPC comparisons). CNN and MAE-ViT interactive runs are not yet included; their reported benchmark results remain distinct from the synthetic demo.

## Synthetic demo outcomes

| Scenario | Anchor | Counterfactual v4 |
| --- | --- | --- |
| Lead following | Front collision at 3.4 s | No collision through 6.0 s |
| Curved approach | Front collision at 5.8 s | No collision through 6.0 s |
| Clear road | No collision through 6.0 s | No collision through 6.0 s |
| Crossing traffic | Front collision at 2.0 s | Front collision at 2.2 s |

These are one rollout per model and scenario, using four hand-authored synthetic scenes, seed 0 and non-reactive traffic. They are not rounD benchmark results or estimates of real driving safety. The public site plays precomputed traces; it does not perform live server-side model inference.

## Run locally

From the repository root, using Python 3:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory research-site
```

Visit http://127.0.0.1:8000. No frontend dependencies or GPU are required to view precomputed runs. The Git checkout intentionally excludes generated `runs/`, so concept mode works immediately and forecast/MPC show unavailable states until traces are generated. With a validated release ZIP, you can instead extract it and open `index.html` in a browser without a server. Reload after changes.

## Reproduce model traces (research team)

Use a trusted, team-approved reduced checkpoint pair stored **outside** the web root. Install dependencies (prefer a virtual environment):

```bash
python -m pip install torch numpy pandas opencv-python-headless Pillow
python research-site/export_synthetic.py --anchor /private/vit_anchor_demo.pt --v4 /private/vit_v4_demo.pt --encoder vit --mode both --device cpu --out research-site/runs --approved-checkpoints
python research-site/bundle_offline.py
node research-site/test_ui.cjs
```

Replace the example checkpoint paths with your actual private paths. On Windows use quoted absolute paths, or run the command from PowerShell. To smoke-test a smaller run first, add `--scenes following` and use `--mode forecast`. For other approved checkpoint pairs, `--encoder` also accepts `cnn` and `mae-vit`, but the initial public builder only packages ViT.

The exporter loads the repository's `WorldModel` and `ModelPlanner`, using a synthetic adapter rather than `ReplayEnv`. The original planner searches six acceleration policies with its existing cost configuration, replans at 0.2 s intervals and stops the episode on first overlap. Forecasts are single prior-drawn samples rather than averages or measured action-gain scores. Each trace includes the evaluation revision, checkpoint SHA-256, step, seed and rasterizer; hashes identify files but do not authenticate them.

The released traces used anchor step 19000 and v4 step 20000, seed 0, evaluation revision `dadc8fe5` and the opt-in Pillow synthetic rasterizer. If OpenCV is unavailable, set `YIELD_SYNTHETIC_PIL=1` before running the exporter (PowerShell: `$env:YIELD_SYNTHETIC_PIL = '1'`). This is only a synthetic fallback and can produce small differences at polygon edges; recorded RoadMap rendering still requires OpenCV.

## Build and deploy

```bash
node research-site/test_ui.cjs
python research-site/build_release.py --out ../output/yield-curve-static-v1.zip
```

Use a new filename if a ZIP already exists. The builder validates all sixteen ViT comparisons, copies only allowlisted static files, bundles offline traces and verifies each file against a SHA-256 manifest. No checkpoints or original dataset assets are included.

Upload the generated ZIP to [Netlify Drop](https://app.netlify.com/drop) for a new deployment, or to the existing project's deployment upload control to update it. The deploy root must contain `index.html`. After upload, confirm the intended visibility setting and test the URL in a signed-out browser, including playback and the crossing-traffic failure.

The `research-site/` **source** belongs in version control. Generated `runs/`, checkpoint weights, ZIPs, and private caches are excluded; do not force-add them. Changes to the demo should be reviewed on a feature branch before merging to main. Netlify manual deployment is independent of GitHub, so pushing a branch does not update the hosted demo automatically.

## Data licence and local course demo

All public playground geometry and traffic trajectories are independently synthetic. The world models were trained with the licensed rounD dataset; the public demo does not redistribute original recordings, track coordinates, occupancy renders, real replay assets or model weights. The [separate Gradio course demo](../demo/README.md) uses licensed rounD validation scenes and must remain local/course-only under its documented conditions. Public distribution of those real scenes requires explicit rights-holder permission.

Dataset attribution: R. Krajewski, T. Moers, J. Bock, L. Vater and L. Eckstein, *The rounD Dataset: A Drone Dataset of Road User Trajectories at Roundabouts in Germany*, IEEE ITSC 2020. [rounD dataset](https://www.levelxdata.com/round-dataset/) © fka.

Authors: Ojaswi Kaushik, Vaibhav Chaudhari, Gaurav Kumar — NYU Courant Institute, Fall 2026.
