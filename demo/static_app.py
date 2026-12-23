"""Static version of the demo, for a Hugging Face Space (or any machine without the rounD data, the cache or the models).

It looks and behaves like the live app (demo/app.py) but only shows results pre-rendered by demo/export_static.py for the
curated scenes. No torch, no data: just Gradio, numpy, pandas and Pillow.

    python demo/static_app.py --assets ../space_assets          # http://127.0.0.1:7860

demo/make_space.py assembles the folder to upload to a Space (this file becomes its app.py).
Every image is rendered from rounD (see the attribution on the page): course use only, no redistribution.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gradio as gr
import numpy as np

from gifs import encode_leash, leash_scale
from ui_common import (ATTRIBUTION_HTML, LEGEND_MODELS, LEGEND_PICTURE, describe, gain_table, gif_html, load_scenes,
                       model_order, parse_window, slug)

ASSETS = os.environ.get("DEMO_ASSETS", os.path.join(HERE, "assets"))

INTRO = """## Yield Curve: does a world model learn how other drivers react to the ego car?
A learned world model of roundabout traffic (64x64 ego-centred bird's-eye frames, 0.2 s steps). Given the same real
2 s of context, it imagines what the other road users do for 4 s under different ego actions.
**The leash:** the *anchor* model lets the car ahead move together with the ego, so braking or accelerating hardly
changes the gap. The *v4* recipe (counterfactual invariance) fixes most of it.
*This page shows results pre-rendered with the project's demo code for 14 validation scenes and 7 models; the live app
(`demo/` in the repository) can run any scene.* Everything shown is rendered from the rounD recordings."""

ABOUT = """### How to read this demo
* **The leash tab** shows three ego plans imagined from the same moment and the report's action-gain diagnostic for
  the lead car of this one scene: **1 = correct, 0 = the car moves with the ego, negative = it moves the wrong way.**
  A single scene is noisy (the benchmark is a median over many cases; lead gain under "go" at 2 s: MAE-ViT 0.35 for the
  anchor, 0.75 for v4), and the gain is undefined when there is no measurable lead car.
* **The drive tab** shows the model-predictive controller (6 acceleration plans, replanned every 0.2 s) driving 6 s among
  the logged road users. *Log replay*: others follow their recordings. *Reactive*: others brake for the ego.
  Report numbers over 300 validation windows: front collisions of the MAE-ViT planner 37 (anchor) to 10 (v4).
* Scene labels refer to **front** collisions in log replay. v4 trades them for other behaviour: it often brakes hard and
  is rear-ended or makes little progress, and a few scenes have a front collision with v4 too. One scene is not evidence;
  the statistics are in the report.
* Known limits: cars fade after about 3 s of imagination; cut-ins at roundabout entries are not fixed by v4.
* **What is different here:** nothing is computed on this page. The animations, gain numbers and drive videos were
  rendered once from the trained models, so only the listed scenes and models are available (reactive traffic: only for
  the four models marked in the drive tab)."""


def resolve_assets(assets: str) -> str:
    """The folder written by export_static.py: given directly, or downloaded from a private Hugging Face dataset repo
    (DEMO_ASSETS_REPO, read with the HF_TOKEN secret) when the Space ships the code only."""
    if os.path.exists(os.path.join(assets, "manifest.json")):
        return assets
    repo = os.environ.get("DEMO_ASSETS_REPO")
    if not repo:
        raise SystemExit(f"no pre-rendered assets in {assets}: run demo/export_static.py, or set DEMO_ASSETS_REPO")
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, repo_type="dataset", token=os.environ.get("HF_TOKEN"))


def credentials():
    """(user, password) for the login page, from DEMO_USER / DEMO_PASSWORD. On a Space the password is mandatory: the app
    refuses to start without it, so the rendered clips can never be served openly by mistake."""
    pw = os.environ.get("DEMO_PASSWORD")
    if os.environ.get("SPACE_ID") and not pw:
        raise SystemExit("DEMO_PASSWORD is not set: set it as a Space secret before starting")
    return (os.environ.get("DEMO_USER", "professor"), pw) if pw else None


def build(assets: str) -> gr.Blocks:
    with open(os.path.join(assets, "manifest.json")) as f:
        manifest = json.load(f)
    with open(os.path.join(assets, "gains.json")) as f:
        gains = json.load(f)
    names = sorted(manifest["models"], key=model_order)
    scenes = load_scenes()
    defaults = [n for n in ("MAE-ViT v4", "CNN v4", "MAE-ViT anchor", "CNN anchor") if n in names] or names[:2]
    drive_dir = os.path.join(assets, "drive")
    available = {f[:-4] for f in os.listdir(drive_dir) if f.endswith(".gif")} if os.path.isdir(drive_dir) else set()
    reactive_models = sorted({n for n in names if f"{slug(n)}_w{manifest['scenes'][0]['window']}_reactive" in available},
                             key=model_order)

    def run_leash(scene, chosen):
        w = parse_window(scene)
        if not chosen:
            raise gr.Error("Select at least one model.")
        chosen = sorted(chosen, key=model_order)
        scale = leash_scale(len(chosen))
        try:
            rows = [np.load(os.path.join(assets, "leash", f"{slug(n)}_w{w}_s{scale}.npz"))["frames"] for n in chosen]
        except FileNotFoundError:
            raise gr.Error("That scene is not in this pre-rendered version; pick one from the list.")
        g = {}
        for n in chosen:
            e = gains.get(f"{w}|{n}", {})
            g[n] = {(p, 2): e[f"{p}2"] for p in ("brake", "go") if e.get(f"{p}2") is not None}
        df, foot = gain_table(g)
        view = gif_html(encode_leash(rows))
        if df is None:
            return view, gr.update(visible=False), foot
        return view, gr.update(value=df, visible=True), foot

    def run_drive(scene, name, referee):
        w = parse_window(scene)
        base = os.path.join(drive_dir, f"{slug(name)}_w{w}_{referee}")
        if not (os.path.exists(base + ".gif") and os.path.exists(base + ".json")):
            return "", (f"*Not pre-rendered: reactive traffic is available for {', '.join(reactive_models)}; "
                        f"log replay for every model.*")
        with open(base + ".gif", "rb") as f, open(base + ".json") as m:
            return gif_html(f.read()), describe(json.load(m))

    with gr.Blocks(title="Yield Curve demo", analytics_enabled=False) as demo:
        gr.Markdown(INTRO)
        with gr.Tab("The leash"):
            scene = gr.Dropdown(scenes, value=scenes[0], allow_custom_value=False, label="Scene (validation window)")
            chosen = gr.CheckboxGroup(names, value=defaults, label="Models")
            gr.HTML(LEGEND_MODELS + LEGEND_PICTURE)
            go = gr.Button("Compare brake, coast and go", variant="primary")
            view = gr.HTML()
            gr.Markdown("**Lead-car action gain for this scene** (the report's diagnostic, same code): how far the model "
                        "moves the car ahead relative to how far it really moves between plans. "
                        "1 = correct, 0 = the car moves with the ego, negative = it moves the wrong way.")
            table = gr.Dataframe(interactive=False, wrap=True, visible=False)
            foot = gr.Markdown()
            go.click(run_leash, [scene, chosen], [view, table, foot])
        with gr.Tab("Closed-loop drive"):
            with gr.Row():
                scene2 = gr.Dropdown(scenes, value=scenes[0], allow_custom_value=False, label="Scene (validation window)",
                                     scale=3)
                ref = gr.Radio(["replay", "reactive"], value="replay", label="Other road users", scale=1)
            model2 = gr.Radio(names, value=("MAE-ViT v4" if "MAE-ViT v4" in names else names[0]),
                              label="Planner's world model")
            gr.HTML(LEGEND_MODELS)
            go2 = gr.Button("Show the 6 s drive", variant="primary")
            info = gr.Markdown()
            view2 = gr.HTML()
            go2.click(run_drive, [scene2, model2, ref], [view2, info])
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
        gr.HTML(ATTRIBUTION_HTML)
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default=ASSETS, help="folder written by demo/export_static.py")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    auth = credentials()
    demo = build(resolve_assets(a.assets))
    if os.environ.get("SPACE_ID"):                      # on a Hugging Face Space: its own host and port settings
        demo.launch(auth=auth)
    else:
        demo.launch(server_name="127.0.0.1", server_port=a.port, share=False, auth=auth)


if __name__ == "__main__":
    main()
