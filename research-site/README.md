# Interactive research website

A separate dependency-free static frontend for public research communication. Existing `demo/` remains local-only and unchanged. No rounD recordings, coordinates, caches, real replay images, or weights are included here.

## Preview

From the repository root:

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory research-site
```

Open http://127.0.0.1:8000. Concept mode works even by opening `index.html` directly; HTTP is needed for loading model traces. The four independently designed synthetic scenes illustrate a hypothetical zero-gain leash versus independent traffic. They are not trained model predictions. Forecast and MPC views explicitly show unavailable states until trace files exist.

## Generate real synthetic traces (not yet executed with trained checkpoints)

Run on a machine with the repository's model dependencies (torch, numpy, pandas, opencv-python-headless, Pillow) and trusted, team-approved reduced model checkpoints. Checkpoint files must stay outside the web root. This is an out-of-distribution synthetic evaluation, not a reproduction of the rounD benchmark. The exporter loads the original `WorldModel`, uses `imagine` for a single prior-drawn 4-second forecast, and uses `ModelPlanner` for 6-second closed-loop runs against independently scripted traffic. The planner is unchanged; the environment is a new minimal adapter, **not** `ReplayEnv`. No reactive mode is claimed or offered yet. Stop on first overlap; collision classifications reuse the repository geometry. No synthetic gain or benchmark metrics are inferred from these runs.

```bash
python research-site/export_synthetic.py --anchor /private/vit_anchor_demo.pt --v4 /private/vit_v4_demo.pt --encoder vit --scenes following --mode forecast --device cpu --out research-site/runs --approved-checkpoints
```

After inspecting the first forecast, run `--mode both` and omit `--scenes following` for all four scenes; repeat for CNN and MAE-ViT. The exporter produces one JSON per comparison keyed by scenario/encoder/mode/action; the site loads them on selection and validates basic metadata. Forecasts show sampled occupancy, not gain. Drive frames show actual scripted-environment occupancy with the chosen acceleration plan, speed, and per-step collision type. Trace file includes SHA-256 of each checkpoint and repository revision; hashes identify artifacts but do not authenticate them. Review recipe/encoder mappings, provenance, synthetic geometry, metrics and every trace before publishing. Do not put checkpoint files, source dataset, or real-demo caches in this directory. Do not copy `demo_out/` or `demo/` into a hosting bundle.

## Deployment

No deployment or repository push has been performed. Once genuine synthetic runs are reviewed and team permission obtained, publish **only** `index.html`, `style.css`, `app.js` and approved `runs/` JSON files using a static host. Do not publish the local Gradio app. For a public site using actual rounD scenarios, obtain explicit rights-holder permission first. Use the paper/report link for aggregate research results, with limitations stated on the page.
