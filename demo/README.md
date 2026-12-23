# Local demo

A Gradio app that runs the trained world models on validation scenes of the rounD roundabout.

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

## What you need (none of it is in the repository)
The code here is not enough to start the demo from a fresh clone. It needs four things that are deliberately left out:

| What | Why it is not in the repo | How to get it |
|---|---|---|
| **The rounD data** (Neuweiler, recordings 02-23) | the licence forbids redistributing it | download it yourself from https://www.levelxdata.com/round-dataset |
| **The cache** of rendered frames | derived from the data, 9.8 GB for all recordings (about 1.5 GB for the validation ones the demo uses) | build it from the data with `scripts/build_cache.py` (below); it reproduces the reference counts in the main README |
| **Trained checkpoints** (seven models, table below) | weights are not committed (`*.pt` is ignored); the licence allows sharing trained models, but they are large | retrain with the recipes named below (hours of A100 time per model), or get the files from the team |
| **`demo/models.json`** | holds this machine's paths | copy `demo/models.example.json` and edit the paths |

Without the data, the cache and the checkpoints, the app cannot run. The report's results are reproducible from the code,
a licensed copy of rounD and the training protocol (`docs/training_protocol.md`); the demo is a convenience on top.

## Checkpoint provenance
Names in the first column are the model names in `demo/models.example.json`. Paths are under `runs/` on the HPC.

| Demo name | Run | Step | Trained by | Recipe / source |
|---|---|---|---|---|
| MAE-ViT anchor | `vit_mae_sto_anchor/last.pt` | 20000 | Gaurav | stage 2 from `vit_mae_det/best.pt`; commands in `docs/vit_mae_results.md` |
| MAE-ViT v4 | `vit_mae_v4/last.pt` | 20000 | Gaurav | `scripts/hpc/encoder_v4.sbatch` with `S1=runs/vit_mae_det/best.pt,RUN=vit_mae_v4,ENC_LR=0.1` and Ojaswi's `runs/ab_inv4_01_args.json`; `docs/vit_mae_v4_results.md` |
| CNN anchor | `ab_anchor/last.pt` | 20000 | Ojaswi | from `cnn_det`; `docs/cnn_results.md` |
| CNN v4 | `ab_inv4_01/last.pt` | 20000 | Ojaswi | anchor recipe plus the counterfactual loss (lambda 0.1); `docs/cnn_results.md` |
| CNN E1-mu-B | `e1mu_B/last.pt` | 20000 | Ojaswi | `train_prior_mean.py --ckpt runs/ab_inv4_01/last.pt --targets runs/oracle_targets_v4`; `docs/cnn_results.md` |
| ViT anchor | `vit_sto_wandb_s0/best.pt` | 19000 | Vaibhav | W&B-recorded training commit `874c3a71c23285e35c8e04968b9a18040b222fbd`; `docs/scratch_vit_results.md` |
| ViT v4 | `vit_sto_inv4_wandb_s0/best.pt` | 20000 | Vaibhav | W&B-recorded training commit `45b1be3933125bec63e4b4541146e263dbf1598b`; `docs/scratch_vit_results.md` |

The demo checkpoints were trimmed to the four keys the app reads (`model`, `wm_cfg`, `stats`, `step`), which makes them
about a third of the size:
```python
import torch
s = torch.load("runs/ab_inv4_01/last.pt", map_location="cpu")
torch.save({k: s[k] for k in ("model", "wm_cfg", "stats", "step")}, "ab_inv4_01_demo.pt")
```
`models.example.json` expects them in a folder `demo_models/` two levels above `demo/` (next to the repository folder),
named `mae_anchor_demo.pt`, `mae_v4_demo.pt`, `ab_anchor_demo.pt`, `ab_inv4_01_demo.pt`, `e1mu_B_demo.pt`,
`vit_anchor_demo.pt` and `vit_v4_demo.pt`; change the paths if yours differ. A model whose file is missing is skipped.
Retrained models will not reproduce the same numbers bit for bit (GPU nondeterminism, different seeds and commits).

## Run
```bash
python -m venv demo_env
source demo_env/bin/activate
python -m pip install -r demo/requirements.txt     # tested versions, see the file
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
A cache built this way has 17,374 validation windows, the reference count; the scene numbers in `scenes.json` are indices into
that split and are only meaningful for it.

## Pre-rendered version and a shareable page
`demo/export_static.py` pre-renders everything the live app can show for the 14 curated scenes and the 7 models (leash
animations and gains for all; closed-loop drives in log replay for all, and in reactive traffic for MAE-ViT and CNN, anchor
and v4). Two things are built from that folder, and neither needs PyTorch, the rounD data or any checkpoint:
* `demo/static_app.py`: the same Gradio page reading the pre-rendered files (`python demo/static_app.py --assets ../space_assets`).
  An animation composed from the stored files is byte-identical to the live app's.
* `demo/build_static_site.py`: a plain HTML and JavaScript page (`demo/static_site/`) that can be hosted anywhere for free. With
  `--password_file` the animations are stored encrypted (AES-GCM, key from the password with PBKDF2) and decrypted in the
  visitor's browser, so a password really protects the files even though the host serves them publicly. That is what a static
  host needs: a password check in JavaScript alone would not stop anyone from opening the files directly.
```bash
python demo/export_static.py     --cache ../demo_cache --data_dir /path/to/rounD/data --out ../space_assets   # about 1.5 h on a laptop CPU
python demo/build_static_site.py --assets ../space_assets --out ../site --password_file ../demo_password.txt
python -m http.server 8090 --directory ../site                                                                # try it locally
```
The static-site builder uses `cryptography`, included in `demo/requirements.txt`. For optional publishing to Hugging Face,
install the Hub client in the activated environment and authenticate with your own account:
```bash
python -m pip install huggingface_hub
hf auth login
```
A free Hugging Face Space can host the folder as a *static* Space (`sdk: static`, the build writes the README with that header):
```python
from huggingface_hub import HfApi                # needs `hf auth login` first
api = HfApi()
api.create_repo("<user>/yield-curve-demo", repo_type="space", space_sdk="static")
api.upload_folder(folder_path="../site", repo_id="<user>/yield-curve-demo", repo_type="space")
# after grading: api.delete_repo("<user>/yield-curve-demo", repo_type="space")
```
(Gradio Spaces need a paid plan on Hugging Face's free tier, which is why the shareable version is a static page.) The rendered
clips are rounD content: the page and every animation carry the attribution, access is by password, and sharing is limited to
the course.

## Notes
* `scenes.json` holds window numbers only, ordered by how clearly the leash shows in all three encoders (lead-car gain at
  2 s, go plan, measured once for the six anchor and v4 models; only 5 of the 14 scenes have a measurable lead car), then by
  drive-tab contrast, then the scenes where nothing shows or v4 crashes. The first scenes are favourable by construction.
  The labels come from the closed-loop evaluation of the MAE-ViT anchor and v4 models (replay, seed 0; the per-window
  outputs are not in the repo). Labels are about front collisions only; they include scenes where v4 also crashes. One scene is
  not evidence.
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
