"""Pre-render everything the live app can show for the curated scenes, so it can be served without the rounD data, the
cache or any model (see demo/static_app.py and demo/build_static_site.py).

    python demo/export_static.py --cache ../demo_cache --data_dir ../round-dataset-v1.1/data --out ../space_assets

Phase "leash" (a few minutes): for every scene and model, the model's row of the comparison animation (stored losslessly at
two tile sizes) and the lead-car action gain. Phase "drive" (about 40 s per episode on a laptop CPU): the closed-loop
video and its outcome, in log replay for every model and in reactive traffic for --reactive_models.
Both phases skip what already exists, so an interrupted run can simply be started again.

Everything written is rendered from rounD: it carries the attribution strip and must be shared within the course only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import core
from ui_common import slug

DEFAULT_REACTIVE = ("MAE-ViT v4", "MAE-ViT anchor", "CNN v4", "CNN anchor")
SCALES = (3, 2)


def log(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def leash_phase(zoo: core.Zoo, scenes: list[dict], out: str):
    os.makedirs(os.path.join(out, "leash"), exist_ok=True)
    gpath = os.path.join(out, "gains.json")
    gains = json.load(open(gpath)) if os.path.exists(gpath) else {}
    total, k = len(scenes) * len(zoo.names), 0
    for sc in scenes:
        w = sc["window"]
        for name in zoo.names:
            k += 1
            files = [os.path.join(out, "leash", f"{slug(name)}_w{w}_s{s}.npz") for s in SCALES]
            key = f"{w}|{name}"
            if all(os.path.exists(f) for f in files) and key in gains:
                continue
            res = core.leash_rollouts(zoo.sim(name), w)
            for s, f in zip(SCALES, files):
                np.savez_compressed(f, frames=core.leash_row_frames(name, res, s))
            g = core.lead_gains(core.scene_gain(zoo, name, w))
            gains[key] = {"go2": g.get(("go", 2)), "brake2": g.get(("brake", 2))}
            json.dump(gains, open(gpath, "w"), indent=0)
            log(f"leash {k}/{total}: scene {w}, {name}: go {gains[key]['go2']}")
    json.dump(gains, open(gpath, "w"), indent=0)


def drive_phase(zoo: core.Zoo, scenes: list[dict], out: str, cache_dir: str, reactive_models: set[str],
                reverse: bool = False):
    os.makedirs(os.path.join(out, "drive"), exist_ok=True)
    jobs = [(sc["window"], name, ref) for sc in scenes for name in zoo.names
            for ref in (["replay"] + (["reactive"] if name in reactive_models else []))]
    if reverse:                      # a second worker can start from the other end; each skips what is done
        jobs = jobs[::-1]
    for i, (w, name, ref) in enumerate(jobs, 1):
        dst = os.path.join(out, "drive", f"{slug(name)}_w{w}_{ref}")
        if os.path.exists(dst + ".gif") and os.path.exists(dst + ".json"):
            continue
        t0 = time.time()
        gif, m = core.drive(zoo, name, w, ref, cache_dir)       # cached by core.drive in cache_dir too
        shutil.copyfile(gif, dst + ".gif")
        json.dump(m, open(dst + ".json", "w"))
        log(f"drive {i}/{len(jobs)}: scene {w}, {name}, {ref} ({time.time() - t0:.0f} s): {core.describe(m)[:70]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--models", default=os.path.join(HERE, "models.json"))
    p.add_argument("--out", required=True, help="folder for the assets (outside the repository)")
    p.add_argument("--phase", choices=("leash", "drive", "all"), default="all")
    p.add_argument("--reactive_models", nargs="*", default=list(DEFAULT_REACTIVE))
    p.add_argument("--limit", type=int, default=None, help="only the first N scenes (testing)")
    p.add_argument("--reverse", action="store_true", help="drive phase from the last job to the first (second worker)")
    a = p.parse_args()
    zoo = core.Zoo(a.models, a.cache, a.data_dir)
    if zoo.missing:
        raise SystemExit(f"checkpoints missing for: {zoo.missing}")
    scenes = json.load(open(os.path.join(HERE, "scenes.json")))["scenes"][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(a.cache)), "demo_out")
    if a.phase in ("leash", "all"):
        leash_phase(zoo, scenes, a.out)
    if a.phase in ("drive", "all"):
        drive_phase(zoo, scenes, a.out, cache_dir, set(a.reactive_models), a.reverse)
    commit = subprocess.run(["git", "-C", os.path.dirname(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {"scenes": scenes, "models": zoo.names, "scales": list(SCALES), "code_commit": commit,
                "checkpoints": {n: {"file": os.path.basename(zoo.entries[n]), "stamp": zoo.ckpt_stamp(n)} for n in zoo.names}}
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
