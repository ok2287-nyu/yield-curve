# Local demo

A Gradio app that runs the trained world models on validation scenes of the rounD roundabout.

* **The leash:** the same real 2 s of context, then three ego plans (brake, coast, go) imagined for 4 s, for any set of
  models side by side, plus a one-scene readout of how the car ahead responds to the ego.
* **Closed-loop drive:** the model-predictive controller driving 6 s among the logged road users (log replay or reactive),
  shown as the three-panel video of the presentation, with the collision outcome.

## Licence: this demo is local only
Every frame is rendered from rounD. The licence forbids sharing the data or anything derived from it, so:
run the app only on a machine that holds your own copy of rounD; it binds to `127.0.0.1`, never creates a share link and
keeps analytics off; do not host it on a public Space; do not commit checkpoints, caches, GIFs or videos (`.gitignore`
already excludes them).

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

## Notes
* `scenes.json` holds window numbers only. The labels come from the closed-loop evaluation of the MAE-ViT anchor and v4
  models (replay, seed 0). They include scenes where v4 also crashes; one scene is not evidence.
* Planning costs about 1 s per decision on a laptop CPU, so a drive takes about 30 s the first time (then it is cached).
* The "lead response" in the table is a one-scene illustration of the action-gain diagnostic, not the benchmark metric.
