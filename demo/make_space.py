"""Assemble the folder to upload to a Hugging Face Space from the pre-rendered assets.

    python demo/make_space.py --assets ../space_assets --out ../space

The Space gets: app.py (this repository's demo/static_app.py), its two helper modules, scenes.json, the pre-rendered assets
and a README with the Space metadata. It never gets the rounD data, the cache or any model: the script refuses to include
a file that is not an animation (.gif), a stored animation row (.npz) or a small json file.
"""
from __future__ import annotations

import argparse
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
ALLOWED = {".gif", ".npz", ".json"}

README = """---
title: Yield Curve demo
colorFrom: orange
colorTo: red
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: other
---

# Yield Curve: does a world model learn how other drivers react to the ego car?

A pre-rendered, interactive view of the project's world models on validation scenes of the rounD roundabout: the same real
2 s of context imagined under brake, coast and go for the anchor and v4 models (MAE-ViT, CNN, scratch ViT), the report's
action-gain diagnostic for the car ahead, and closed-loop planning videos. Nothing is computed on this page.

Code, report and the live (non-pre-rendered) demo: https://github.com/ok2287-nyu/yield-curve (folder `demo/`).

**rounD dataset (c) fka.** Every image here is rendered from the rounD recordings and is shown for use within the course
only, for non-commercial research and teaching; please do not redistribute. Krajewski, Moers, Bock, Vater and Eckstein,
*The rounD Dataset: A Drone Dataset of Road User Trajectories at Roundabouts in Germany*, IEEE ITSC 2020.
https://www.levelxdata.com/round-dataset
"""

REQUIREMENTS = """numpy
pandas
pillow
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for need in ("manifest.json", "gains.json", "leash", "drive"):
        if not os.path.exists(os.path.join(a.assets, need)):
            raise SystemExit(f"{a.assets} is incomplete: {need} is missing (run demo/export_static.py first)")
    bad = [os.path.join(r, f) for r, _, fs in os.walk(a.assets) for f in fs if os.path.splitext(f)[1] not in ALLOWED]
    if bad:
        raise SystemExit(f"refusing to package files that are not animations or json: {bad[:5]}")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} already exists; remove it first")
    os.makedirs(a.out)
    shutil.copyfile(os.path.join(HERE, "static_app.py"), os.path.join(a.out, "app.py"))
    for f in ("ui_common.py", "gifs.py", "scenes.json"):
        shutil.copyfile(os.path.join(HERE, f), os.path.join(a.out, f))
    shutil.copytree(a.assets, os.path.join(a.out, "assets"))
    open(os.path.join(a.out, "README.md"), "w").write(README)
    open(os.path.join(a.out, "requirements.txt"), "w").write(REQUIREMENTS)
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(a.out) for f in fs)
    biggest = max((os.path.getsize(os.path.join(r, f)), f) for r, _, fs in os.walk(a.out) for f in fs)
    print(f"wrote {a.out}: {total / 1e6:.0f} MB, largest file {biggest[1]} ({biggest[0] / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
