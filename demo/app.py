"""Local Gradio demo of the Yield Curve project.

    python demo/app.py --cache ../demo_cache --data_dir ../round-dataset-v1.1/data

Everything on screen is rendered from rounD data, so the app is for the licensed machine only: it binds to localhost,
never creates a public share link, and keeps analytics off. See demo/README.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gradio as gr
import pandas as pd

import core

INTRO = """## Yield Curve: does a world model learn how other drivers react to the ego car?
A learned world model of roundabout traffic (64x64 ego-centred bird's-eye frames, 0.2 s steps). Given the same real
2 s of context, it imagines what the other road users do for 4 s under different ego actions.
**The leash:** the *anchor* model lets the car ahead move together with the ego, so braking or accelerating hardly
changes the gap. The *v4* recipe (counterfactual invariance) fixes most of it.
Everything shown is rendered from the rounD recordings (validation recordings 18-20) and must stay on this machine."""

def _chip(color: str) -> str:
    return (f'<span style="display:inline-block;width:11px;height:11px;border-radius:2px;background:{color};'
            f'margin-right:5px;vertical-align:-1px"></span>')


_COL = "flex:1 1 230px;min-width:200px"
LEGEND_MODELS = (
    '<div style="display:flex;flex-wrap:wrap;gap:8px 28px;font-size:13px;line-height:1.55;margin:2px 0 6px">'
    f'<div style="{_COL}"><b>Training recipe</b><br>'
    "<b>anchor</b>: trained normally; shows the leash<br>"
    "<b>v4</b>: final recipe; the car ahead keeps its place in the world when the ego acts differently<br>"
    "<b>E1-mu-B</b>: CNN v4 plus a long-horizon prior fix</div>"
    f'<div style="{_COL}"><b>Encoder</b><br>'
    "<b>MAE-ViT</b>: ViT pretrained by masked autoencoding<br>"
    "<b>ViT</b>: the same ViT, from scratch<br>"
    "<b>CNN</b>: convolutional encoder</div>"
    "</div>")
LEGEND_PICTURE = (
    '<div style="display:flex;flex-wrap:wrap;gap:8px 28px;font-size:13px;line-height:1.55;margin:0 0 8px">'
    f'<div style="{_COL}"><b>Picture</b><br>' + _chip("#8b1a1a") + "road &nbsp; " + _chip("#39e639")
    + "other road users &nbsp; " + _chip("#4b1fff") + "the ego car<br>"
    "<i>real log</i> shows the road users as they really were; the other columns show what the model imagines</div>"
    f'<div style="{_COL}"><b>Ego plans</b> (along the logged route)<br>'
    "brake: -3 m/s2 &nbsp; coast: 0 &nbsp; go: +1.5 m/s2</div>"
    "</div>")

ATTRIBUTION_HTML = (
    '<div style="margin-top:18px;padding-top:10px;border-top:1px solid rgba(128,128,128,.35);font-size:12px;'
    'line-height:1.5;opacity:.8">'
    "<b>rounD dataset \u00a9 fka.</b> Every image in this demo is rendered from the rounD recordings, used under the "
    "rounD licence for non-commercial research and teaching. Shown here for use within the course only; please do not "
    "redistribute. Krajewski, Moers, Bock, Vater and Eckstein, <i>The rounD Dataset: A Drone Dataset of Road User "
    "Trajectories at Roundabouts in Germany</i>, IEEE ITSC 2020. "
    '<a href="https://www.levelxdata.com/round-dataset" target="_blank" rel="noopener">levelxdata.com/round-dataset</a>'
    "</div>")

ABOUT = """### How to read this demo
* **The leash tab** imagines three ego plans from the same moment and reports the report's action-gain diagnostic for
  the lead car of this one scene: **1 = correct, 0 = the car moves with the ego, negative = it moves the wrong way.**
  A single scene is noisy (the benchmark is a median over many cases; lead gain under "go" at 2 s: MAE-ViT 0.35 for the
  anchor, 0.75 for v4), and the gain is undefined when there is no measurable lead car.
* **The drive tab** runs the model-predictive controller (6 acceleration plans, replanned every 0.2 s) among the
  logged road users for 6 s. *Log replay*: others follow their recordings. *Reactive*: others brake for the ego.
  Report numbers over 300 validation windows: front collisions of the MAE-ViT planner 37 (anchor) to 10 (v4).
* Scene labels refer to **front** collisions in log replay. v4 trades them for other behaviour: it often brakes hard and
  is rear-ended or makes little progress, and a few scenes have a front collision with v4 too. One scene is not evidence;
  the statistics are in the report.
* Known limits: cars fade after about 3 s of imagination; cut-ins at roundabout entries are not fixed by v4."""


def parse_window(text: str) -> int:
    m = re.match(r"\s*(\d+)", str(text))
    if not m:
        raise gr.Error("Pick a scene from the list or type a window number (0 to 17373).")
    return int(m.group(1))


def gif_html(data: bytes) -> str:
    b64 = base64.b64encode(data).decode()
    return (f'<img src="data:image/gif;base64,{b64}" '
            f'style="display:block;margin:0 auto;max-width:100%;height:auto;image-rendering:pixelated"/>')


def manual_pair_html(result: dict) -> str:
    """Two responsive images; raster generation and attribution are handled in core."""
    pictures = []
    for recipe, label in (("anchor", "Anchor"), ("v4", "v4")):
        data = base64.b64encode(core.manual_png(result[recipe]["frames"][-1])).decode()
        pictures.append(f'<img src="data:image/png;base64,{data}" alt="{label} world model" '
                        'style="width:100%;max-width:512px;height:auto;image-rendering:pixelated;min-width:0"/>')
    return ('<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));'
            'gap:12px;max-width:1040px;margin:0 auto">' + "".join(pictures) + '</div>')


def manual_drive_tab(zoo: core.Zoo, scenes: list[str]):
    """Session-local action list; shared sims are always reset and replayed in the serialized queue."""
    encoders, missing = core.manual_encoders(zoo)
    default = "CNN" if "CNN" in encoders else (encoders[0] if encoders else None)
    fixed = {"Brake": -3.0, "Coast": 0.0, "Go": 1.5}
    default_scene = next((s for s in scenes if parse_window(s) == 2582), scenes[0])

    def render(state, comparison):
        if state is None:
            return (None, "", "", "Select a scene and press Start.", "", "",
                    *[gr.update(interactive=False) for _ in range(8)])
        actions = state["actions"]
        n = len(actions)
        result = core.manual_replay(zoo, state["window"], state["seed"], state["encoder"], actions)
        second = ""
        if comparison in fixed:
            other = core.manual_replay(zoo, state["window"], state["seed"], state["encoder"], [fixed[comparison]] * n)
            second = f"<h4>Fixed comparison: {comparison} from the start</h4>" + manual_pair_html(other)
        speeds = {key: val["speeds"][-1] * 3.6 for key, val in result.items()}
        info = (f"**{state['encoder']} · Window {state['window']} · Seed {state['seed']}** | "
                f"Time: **+{n * core.MANUAL_DT:.1f} s of 4.0 s** | "
                f"Ego speed: Anchor **{speeds['anchor']:.1f} km/h** · v4 **{speeds['v4']:.1f} km/h**")
        if n == core.MANUAL_HORIZON:
            info += "  \n**4.0 s horizon reached.** Undo or Restart to continue exploring."
        strips = [f"`{actions[i]:+.1f} m/s² × {len(actions[i:i+core.MANUAL_CHUNK])} steps`"
                  for i in range(0, n, core.MANUAL_CHUNK)]
        history = "**Actions so far:** " + (" → ".join(strips) if strips else "None (last real frame)")
        return (state, manual_pair_html(result), second, info, history, "",
                *[gr.update(interactive=n < core.MANUAL_HORIZON) for _ in range(5)],
                gr.update(interactive=n > 0), gr.update(interactive=True), gr.update(interactive=n > 0))

    def start(scene, seed, encoder, comparison):
        if encoder not in encoders:
            raise gr.Error("Select a complete anchor/v4 checkpoint pair.")
        return render({"window": parse_window(scene), "seed": int(seed), "encoder": encoder, "actions": []}, comparison)

    def update(state, comparison, accel=None, undo=False, restart=False):
        if state is None:
            raise gr.Error("Press Start first.")
        new = dict(state)
        new["actions"] = [] if restart else core.manual_actions(state["actions"], accel, undo=undo)
        return render(new, comparison)

    def play(state):
        if state is None or not state["actions"]:
            raise gr.Error("Start a drive and apply an action first.")
        result = core.manual_replay(zoo, state["window"], state["seed"], state["encoder"], state["actions"])
        return gif_html(core.manual_gif(result))

    with gr.Tab("Drive it yourself"):
        gr.Markdown("**Try Go for 2 s, restart, then Brake for 2 s. Watch the gap to the car ahead.**")
        gr.Markdown("You control the ego's acceleration along the recorded route; the pictures after Start are the "
                    "models' imagined road users, not the recorded future or a closed-loop controller.")
        if missing:
            gr.Markdown("**Unavailable checkpoints:** " + ", ".join(missing) + ".")
        if not encoders:
            gr.Markdown("No complete anchor/v4 checkpoint pair is loaded. Configure both checkpoints in the model list.")
        with gr.Row():
            scene = gr.Dropdown(scenes, value=default_scene, label="Scene (validation window)", scale=3)
            encoder = gr.Dropdown(encoders, value=default, label="Encoder", interactive=bool(encoders))
            seed = gr.Number(0, precision=0, label="Sample seed", scale=1)
        with gr.Row():
            start_button = gr.Button("Start", variant="primary", interactive=bool(encoders))
            comparison = gr.Dropdown(["None", "Brake", "Coast", "Go"], value="None", label="Compare with")
        state = gr.State(None)
        images = gr.HTML()
        compare_images = gr.HTML()
        info = gr.Markdown("Select a scene and press Start.")
        history = gr.Markdown()
        with gr.Row():
            brake = gr.Button("Brake (−3)", interactive=False)
            gentle = gr.Button("Gentle brake (−1.5)", interactive=False)
            coast = gr.Button("Coast (0)", interactive=False)
            go = gr.Button("Go (+1.5)", variant="primary", interactive=False)
        with gr.Row():
            slider = gr.Slider(-3, 1.5, value=0, step=0.1, label="Acceleration (m/s²)")
            apply = gr.Button("Apply", interactive=False)
        gr.Markdown("Each press advances up to 3 steps (0.6 s). The last press stops exactly at 4.0 s.")
        with gr.Row():
            undo = gr.Button("Undo last action", interactive=False)
            restart = gr.Button("Restart", interactive=False)
            play_button = gr.Button("Play my drive", interactive=False)
        animation = gr.HTML()
        gr.HTML(_chip("#39e639") + "green = other road users &nbsp; " + _chip("#4b1fff") + "blue = you &nbsp; "
                + _chip("#8b1a1a") + "red = road")
        gr.Markdown("One scene is an example; the report has the statistics.")
        outputs = [state, images, compare_images, info, history, animation, brake, gentle, coast, go, apply, undo,
                   restart, play_button]
        # Use the same queue group as the other tabs so two users never interleave mutations of one Zoo's sims.
        event = dict(concurrency_id="zoo-sim", concurrency_limit=1)
        start_button.click(start, [scene, seed, encoder, comparison], outputs, **event)
        def action_callback(accel):
            def action(s, c):
                return update(s, c, accel=accel)
            return action

        for button, accel in ((brake, -3.), (gentle, -1.5), (coast, 0.), (go, 1.5)):
            button.click(action_callback(accel), [state, comparison], outputs, **event)
        apply.click(lambda s, c, a: update(s, c, accel=a), [state, comparison, slider], outputs, **event)
        undo.click(lambda s, c: update(s, c, undo=True), [state, comparison], outputs, **event)
        restart.click(lambda s, c: update(s, c, restart=True), [state, comparison], outputs, **event)
        comparison.change(render, [state, comparison], outputs, **event)
        play_button.click(play, [state], [animation], **event)


def build(zoo: core.Zoo, out_dir: str) -> gr.Blocks:
    with open(os.path.join(HERE, "scenes.json")) as f:
        scenes = [s["label"] for s in json.load(f)["scenes"]]
    def order(n: str):                                   # all v4 models, then E1-mu-B, then all anchors; each by encoder
        enc = {"MAE-ViT": 0, "CNN": 1, "ViT": 2}.get(n.rsplit(" ", 1)[0], 3)
        kind = {"v4": 0, "anchor": 2}.get(n.rsplit(" ", 1)[-1], 1)
        return kind, enc

    names = sorted(zoo.names, key=order)
    defaults = [n for n in ("MAE-ViT v4", "CNN v4", "MAE-ViT anchor", "CNN anchor") if n in names] or names[:2]

    def run_leash(scene, chosen, seed, progress=gr.Progress()):
        w = parse_window(scene)
        if not chosen:
            raise gr.Error("Select at least one model.")
        results = []
        for i, n in enumerate(sorted(chosen, key=order)):
            progress((i + 0.2) / len(chosen), desc=f"imagining with {n}")
            results.append((n, core.leash_rollouts(zoo.sim(n), w, int(seed))))
        gains = {}
        for i, (n, r) in enumerate(results):
            progress((i + 0.7) / len(results), desc=f"action gain for {n}")
            gains[n] = core.lead_gains(core.scene_gain(zoo, n, w))
        shown = [(plan, label) for plan, label in (("brake", "brake"), ("go", "go"))
                 if any((plan, 2) in g for g in gains.values())]
        view_html = gif_html(core.leash_gif(results))
        if not shown:
            return (view_html, gr.update(visible=False), "",
                    "*The lead-car gain cannot be measured in this scene (no lead car in the lane, or it is out of view "
                    "or has faded). Compare the pictures instead, or pick scene 2582 or 7056.*")
        df = pd.DataFrame([[n] + [f"{g[(p, 2)]:+.2f}" if (p, 2) in g else "n/a" for p, _ in shown]
                           for n, g in gains.items()], columns=["Model"] + [f"Lead-car gain, {l}, 2 s" for _, l in shown])
        missing = [l for l in ("brake", "go") if l not in [x for _, x in shown]]
        foot = ("*Not shown for " + " and ".join(missing) + ": not measurable in this scene. The gain compares the "
                "plan with the human's own plan, so it is undefined when the ego moves almost the same under both "
                "(for example the human is already stopped), or when the lead car is out of view or has faded.*"
                if missing else "")
        return view_html, gr.update(value=df, visible=True), "", foot

    def run_drive(scene, name, referee, progress=gr.Progress()):
        w = parse_window(scene)
        if not name:
            raise gr.Error("Select a model.")
        path, m = core.drive(zoo, name, w, referee, out_dir, progress)
        with open(path, "rb") as f:
            return gif_html(f.read()), core.describe(m)

    with gr.Blocks(title="Yield Curve demo", analytics_enabled=False) as demo:
        gr.Markdown(INTRO)
        manual_drive_tab(zoo, scenes)
        with gr.Tab("The leash"):
            with gr.Row():
                scene = gr.Dropdown(scenes, value=scenes[0], allow_custom_value=True, label="Scene (validation window)",
                                    scale=3)
                seed = gr.Number(0, precision=0, label="Sample seed", scale=1)
            chosen = gr.CheckboxGroup(names, value=defaults, label="Models")
            gr.HTML(LEGEND_MODELS + LEGEND_PICTURE)
            go = gr.Button("Compare brake, coast and go", variant="primary")
            status = gr.Markdown(min_height=56)        # the progress bar lives here, above the animation
            view = gr.HTML()
            gr.Markdown("**Lead-car action gain for this scene** (the report's diagnostic, same code): how far the model "
                        "moves the car ahead relative to how far it really moves between plans. "
                        "1 = correct, 0 = the car moves with the ego, negative = it moves the wrong way.")
            table = gr.Dataframe(interactive=False, wrap=True, visible=False)   # appears after the first run
            foot = gr.Markdown()
            go.click(run_leash, [scene, chosen, seed], [view, table, status, foot], show_progress_on=[status],
                     concurrency_id="zoo-sim", concurrency_limit=1)
        with gr.Tab("Closed-loop drive"):
            with gr.Row():
                scene2 = gr.Dropdown(scenes, value=scenes[0], allow_custom_value=True, label="Scene (validation window)",
                                     scale=3)
                ref = gr.Radio(["replay", "reactive"], value="replay", label="Other road users", scale=1)
            model2 = gr.Radio(names, value=("MAE-ViT v4" if "MAE-ViT v4" in names else names[0]),
                              label="Planner's world model")
            gr.HTML(LEGEND_MODELS)
            go2 = gr.Button("Drive 6 s", variant="primary")
            gr.Markdown("<small>The first run of a scene takes about 30 s; repeating it is instant.</small>")
            info = gr.Markdown(min_height=56)           # progress bar, then the outcome, above the video
            view2 = gr.HTML()
            go2.click(run_drive, [scene2, model2, ref], [view2, info], show_progress_on=[info],
                      concurrency_id="zoo-sim", concurrency_limit=1)
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
            gr.Markdown("**Models loaded:** " + ", ".join(names) + (
                f".  \n*Not loaded (checkpoint file not found): {', '.join(zoo.missing)}.*" if zoo.missing else "."))
        gr.HTML(ATTRIBUTION_HTML)
    demo.queue(default_concurrency_limit=1)
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, help="cache built by scripts/build_cache.py (validation recordings are enough)")
    p.add_argument("--data_dir", required=True, help="the rounD data folder")
    p.add_argument("--models", default=os.path.join(HERE, "models.json"))
    p.add_argument("--out_dir", default=None, help="where finished drives are cached (default: next to the cache)")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    if not os.path.exists(a.models):
        raise SystemExit(f"{a.models} not found: copy demo/models.example.json to demo/models.json and edit the paths")
    zoo = core.Zoo(a.models, a.cache, a.data_dir)
    if not zoo.names:
        raise SystemExit("no checkpoint found; check the paths in " + a.models)
    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.cache)), "demo_out")
    demo = build(zoo, out_dir)
    demo.launch(server_name="127.0.0.1", server_port=a.port, share=False)


if __name__ == "__main__":
    main()
