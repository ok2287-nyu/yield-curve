"""Pieces shared by the live app (app.py) and the static Space app (static_app.py). No torch in here."""
from __future__ import annotations

import base64
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

ATTRIBUTION = "rounD dataset © fka · non-commercial, course use only · levelxdata.com/round-dataset"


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
    "<b>rounD dataset © fka.</b> Every image in this demo is rendered from the rounD recordings, used under the "
    "rounD licence for non-commercial research and teaching. Shown here for use within the course only; please do not "
    "redistribute. Krajewski, Moers, Bock, Vater and Eckstein, <i>The rounD Dataset: A Drone Dataset of Road User "
    "Trajectories at Roundabouts in Germany</i>, IEEE ITSC 2020. "
    '<a href="https://www.levelxdata.com/round-dataset" target="_blank" rel="noopener">levelxdata.com/round-dataset</a>'
    "</div>")


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


def model_order(n: str):
    """All v4 models, then E1-mu-B, then all anchors; each group by encoder."""
    enc = {"MAE-ViT": 0, "CNN": 1, "ViT": 2}.get(n.rsplit(" ", 1)[0], 3)
    kind = {"v4": 0, "anchor": 2}.get(n.rsplit(" ", 1)[-1], 1)
    return kind, enc


def load_scenes() -> list[str]:
    with open(os.path.join(HERE, "scenes.json")) as f:
        return [s["label"] for s in json.load(f)["scenes"]]


def parse_window(text: str) -> int:
    import gradio as gr
    m = re.match(r"\s*(\d+)", str(text))
    if not m:
        raise gr.Error("Pick a scene from the list or type a window number (0 to 17373).")
    return int(m.group(1))


def gif_html(data: bytes) -> str:
    b64 = base64.b64encode(data).decode()
    return (f'<img src="data:image/gif;base64,{b64}" '
            f'style="display:block;margin:0 auto;max-width:100%;height:auto;image-rendering:pixelated"/>')


def gain_table(gains: dict[str, dict]):
    """gains: {model name: {("brake"|"go", seconds): gain}} -> (DataFrame or None, footnote).
    Only columns with a value in at least one model are shown; the reason for anything missing is said once."""
    shown = [p for p in ("brake", "go") if any((p, 2) in g for g in gains.values())]
    if not shown:
        return None, ("*The lead-car gain cannot be measured in this scene (no lead car in the lane, or it is out of "
                      "view or has faded). Compare the pictures instead, or pick scene 2582 or 7056.*")
    df = pd.DataFrame([[n] + [f"{g[(p, 2)]:+.2f}" if (p, 2) in g else "n/a" for p in shown] for n, g in gains.items()],
                      columns=["Model"] + [f"Lead-car gain, {p}, 2 s" for p in shown])
    missing = [p for p in ("brake", "go") if p not in shown]
    foot = ("*Not shown for " + " and ".join(missing) + ": not measurable in this scene. The gain compares the "
            "plan with the human's own plan, so it is undefined when the ego moves almost the same under both "
            "(for example the human is already stopped), or when the lead car is out of view or has faded.*"
            if missing else "")
    return df, foot


def describe(m: dict) -> str:
    hits = [c for c in ("front", "side", "rear") if m.get(f"col_{c}")]
    if hits:
        first = min((m[f"t_{c}"] for c in hits if m.get(f"t_{c}") is not None), default=None)
        crash = f"**collision: {'/'.join(hits)}**" + (f" at {first:.1f} s" if first is not None else "")
    else:
        crash = "**no collision**"
    prog = f"{m['progress']:.2f}" if m.get("progress") is not None else "n/a"
    gap = f"{m['min_gap']:.1f} m" if m.get("min_gap") is not None else "n/a"
    return (f"{crash} | episode ended: {m.get('reason')} after {m.get('steps')} steps | "
            f"progress vs the human: {prog} | minimum gap: {gap}")
