# Local demo

A Gradio app that runs the trained world models on validation scenes of the rounD roundabout.

* **Drive it yourself:** choose a loaded encoder pair and a validation scene (default 2582), then apply brake, gentle
  brake, coast, go, or a custom acceleration in chunks of up to 0.6 s. Both models reset to the same real context and
  seed and replay the same actions, with deterministic undo, restart, playback, and an optional fixed-action comparison.
  The 4 s horizon is enforced. This is imagined traffic, not actual logged future traffic or MPC.
* **The leash:** the same real 2 s of context, then three ego plans (brake, coast, go) imagined for 4 s, for any set of
  models side by side, plus the report's action-gain diagnostic for the car ahead in that scene.
* **Closed-loop drive:** the model-predictive controller driving 6 s among the logged road users (log replay or reactive),
  shown as the three-panel video of the presentation, with the collision outcome.

## Data licence and attribution
Every frame is rendered from the rounD dataset, **(c) fka**, used under the rounD licence: free for non-commercial research
and teaching; the dataset and modified versions may not be distributed (abstract derivatives such as trained models may);
all other rights are reserved by fka; any work using it must reference it. The course instructor has agreed that the demo
can be shared within the course. So:
* the page footer and a strip on every animation carry the attribution;
* run it on a machine that holds a licensed copy of rounD; it binds to `127.0.0.1`, never creates a share link and keeps
  analytics off; do not host it publicly;
* do not commit checkpoints, caches, GIFs or videos (`.gitignore` already excludes them); share recordings only within
  the course.

Citation: R. Krajewski, T. Moers, J. Bock, L. Vater, L. Eckstein, *The rounD Dataset: A Drone Dataset of Road User
Trajectories at Roundabouts in Germany*, IEEE ITSC 2020. https://www.levelxdata.com/round-dataset

## Run
```bash
python -m venv demo_env && demo_env/bin/pip install torch numpy pandas opencv-python-headless pillow matplotlib imageio gradio
# 1. cache: the validation recordings are enough (about 1.5 GB, seconds)
python scripts/build_cache.py --data_dir /path/to/rounD/data --out_dir ../demo_cache --recs 18 19 20
python - <<'PY'   # split.json for the loader
import json; json.dump({"train": list(range(2, 18)), "val": [18, 19, 20], "test": [21, 22, 23]}, open("../demo_cache/split.json", "w"))
PY
# 2. models: copy the example and point it at your checkpoints (a model whose file is missing is skipped)
cp demo/models.example.json demo/models.json
# 3. start (optionally pre-render the drives first)
python demo/precompute.py --cache ../demo_cache --data_dir /path/to/rounD/data
python demo/app.py        --cache ../demo_cache --data_dir /path/to/rounD/data     # http://127.0.0.1:7860
```
A checkpoint needs only the keys `model`, `wm_cfg`, `stats` and `step`.
The manual tab requires both anchor and v4 for an encoder; absent checkpoints are listed rather than replaced by a fake model.

Run the manual-drive contract tests with `python -m pytest tests/test_manual_drive.py -q` (requires the same installed runtime dependencies).
For a real-data smoke test, select window 2582, start with a complete encoder pair, repeat the Go/Brake sequences from the same seed,
check exact undo, and exercise The leash and Closed-loop drive tabs. Never publish these recordings outside authorized course use.

## Notes
* `scenes.json` holds window numbers only, ordered by how clearly the leash shows in all three encoders (lead-car gain at
  2 s, go plan, measured once for the six anchor and v4 models; only 5 of the 14 scenes have a measurable lead car), then by
  drive-tab contrast, then the scenes where nothing shows or v4 crashes. The first scenes are favourable by construction.
   The labels come from the closed-loop evaluation of the MAE-ViT anchor and v4
  models (replay, seed 0). Labels are about front collisions only; they include scenes where v4 also crashes. One scene is not evidence.
* Planning costs about 1 s per decision on a laptop CPU, so a drive takes about 30 s the first time (then it is cached).
* The gain in the table is the benchmark's own code (`scripts/action_gain.py`) on one window; a single scene is noisy and the gain is undefined when no lead car is measurable.

## Validation
The per-scene gain uses the benchmark's code (`scripts/action_gain.py`, `plan_rank.score_window`). Over the benchmark's
300 validation windows (seed 0), laptop CPU, the lead-car median gain at 2 s (brake / go) is below, next to the report's
numbers (the CNN go gain varies slightly between documented runs):

| Model | Demo | Report |
|---|---|---|
| MAE-ViT anchor | 0.47 / 0.33 | 0.43 / 0.35 |
| MAE-ViT v4 | 0.91 / 0.76 | 0.92 / 0.75 |
| CNN anchor | 0.56 / 0.39 | 0.61 / 0.34 |
| CNN v4 | 0.92 / 0.71 | 0.92 / 0.65-0.69 |
| ViT anchor | 0.49 / 0.37 | 0.51 / 0.37 |
| ViT v4 | 0.94 / 0.78 | 0.96 / 0.76 |

Small differences are a different machine and case sets. The CNN E1-mu-B model (long-horizon prior fix) is included
without a benchmark row: the report evaluates it on 4 s retention, not on this gain.
