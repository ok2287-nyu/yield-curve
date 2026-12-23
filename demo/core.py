"""Engine of the local demo: model registry, the "leash" comparison and the closed-loop drive.

No Gradio in here, so everything can be run and tested from a script. Everything it draws is rendered from rounD data:
it must stay on the machine that holds the licensed data (see demo/README.md).
"""
from __future__ import annotations

import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from roundabout_wm.controller.cost import CostConfig
from roundabout_wm.controller.planner import ModelPlanner
from roundabout_wm.controller.replay import ReplayEnv
from roundabout_wm.sim import ImaginedDrive, to_rgb

ATTRIBUTION = "rounD dataset \u00a9 fka \u00b7 non-commercial, course use only \u00b7 levelxdata.com/round-dataset"
RENDER_VERSION = "2"        # part of the drive cache key: bump it whenever the drawing changes
PLANS = (("brake -3 m/s2", -3.0), ("coast 0", 0.0), ("go +1.5 m/s2", 1.5))
STEPS = 20           # 4 s: the horizon the models are trained for


# ---- model registry ----------------------------------------------------------------------------------------------
class Zoo:
    """The models listed in a JSON file ([{"name": ..., "ckpt": path relative to the JSON}]); missing files are skipped
    and reported, so models can be added as their checkpoints arrive."""

    def __init__(self, models_json: str, cache: str, data_dir: str, device: str = "cpu"):
        self.cache, self.data_dir, self.device = cache, data_dir, device
        base = os.path.dirname(os.path.abspath(models_json))
        self.entries, self.missing, self._sims = {}, [], {}
        self._gain_env, self.real_cache = None, {}
        with open(models_json) as f:
            entries = json.load(f)
        for e in entries:
            path = os.path.normpath(os.path.join(base, e["ckpt"]))
            (self.entries.__setitem__(e["name"], path) if os.path.exists(path) else self.missing.append(e["name"]))
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    @property
    def names(self) -> list[str]:
        return list(self.entries)

    def sim(self, name: str) -> ImaginedDrive:
        if name not in self._sims:
            self._sims[name] = ImaginedDrive.load(self.entries[name], self.cache, self.data_dir, "val", self.device)
        return self._sims[name]

    def gain_env(self, sim: ImaginedDrive) -> ReplayEnv:
        """One replay environment (10-step horizon) shared by every model: the normalisation statistics are identical."""
        if self._gain_env is None:
            with open(os.path.join(self.cache, "split.json")) as f:
                split = json.load(f)["val"]
            self._gain_env = ReplayEnv(self.cache, self.data_dir, split, sim.cfg, sim.stats, horizon=10)
        return self._gain_env

    def ckpt_stamp(self, name: str) -> str:
        return str(int(os.path.getmtime(self.entries[name])))


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


# ---- the leash comparison ----------------------------------------------------------------------------------------
@torch.no_grad()
def leash_rollouts(sim: ImaginedDrive, window: int, seed: int = 0) -> dict:
    """Same real 2 s warm-up, then three ego plans imagined for 4 s, plus the real log for reference."""
    sim.reset(window, seed=seed)
    warm = list(sim.history)
    sim.save("demo_start")
    out = {"warm": warm, "plans": {}, "window": window, "rec": sim.rec}
    for label, acc in PLANS:
        sim.restore("demo_start")
        sim.reseed(seed)
        out["plans"][label] = dict(frames=[sim.step(accel=acc, curvature=None) for _ in range(STEPS)])
    sim.restore("demo_start")
    truth = []
    for k in range(STEPS):
        sim.t = k + 1
        truth.append(sim.truth())
    sim.restore("demo_start")
    out["truth"] = truth
    return out


def scene_gain(zoo: "Zoo", name: str, window: int, samples: int = 4, masks: int = 4) -> list[dict]:
    """The report's action-gain diagnostic (scripts/action_gain.py, same code) for one window: for every road user and
    every constant-acceleration plan, how far the model moves it in the ego's frame relative to how far it really
    moves in the log (1 = correct, 0 = glued to the ego). Rows: group, plan, t, gain, shift_true."""
    import action_gain as ag
    from plan_rank import score_window
    sim = zoo.sim(name)
    env = zoo.gain_env(sim)
    torch.manual_seed(0)                      # the dropout masks are drawn from the global generator: fix them
    r = score_window(sim.model, {"stats": sim.stats}, env, int(window), 10, samples, masks, 0, CostConfig(), sim.cfg,
                     zoo.device, zoo.real_cache, name)
    return [] if r is None else ag.cases(env, r[1], sim.cfg.render, 2.0, 0.3)


def lead_gains(rows: list[dict]) -> dict:
    """{(plan, seconds): gain} for the lead road user, from scene_gain rows."""
    out = {}
    for r in rows:
        if r["group"] == "lead":
            out[(r["plan"], round(r["t"]))] = r["gain"]
    return out


def _font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)       # a scalable font (Pillow >= 10.1): proper letter spacing
    except TypeError:
        return ImageFont.load_default()


def _tile(frame, caption: str, scale: int, sub: str = "") -> Image.Image:
    if frame is None:
        body = np.zeros((64 * scale, 64 * scale, 3), np.uint8)
    else:
        body = to_rgb(frame, scale)
    cap = 18
    im = Image.new("RGB", (64 * scale, 64 * scale + cap), (22, 22, 22))
    im.paste(Image.fromarray(body), (0, cap))
    d, f = ImageDraw.Draw(im), _font(12)
    d.text((4, 2), caption, fill=(235, 235, 235), font=f)
    if sub:
        d.text((4, cap + 3), sub, fill=(255, 205, 90), font=f)
    return im


def _footer(width: int) -> np.ndarray:
    """A thin strip carrying the dataset attribution, so a screenshot or a recording of any animation has it too."""
    im = Image.new("RGB", (width, 18), (30, 30, 30))
    ImageDraw.Draw(im).text((6, 3), ATTRIBUTION, fill=(190, 190, 190), font=_font(11))
    return np.asarray(im)


def _banner(text: str, width: int) -> np.ndarray:
    im = Image.new("RGB", (width, 20), (44, 44, 62))
    ImageDraw.Draw(im).text((6, 3), text, fill=(255, 255, 255), font=_font(13))
    return np.asarray(im)


def leash_gif(results: list[tuple[str, dict]], scale: int | None = None) -> bytes:
    """Rows = models (one banner each); columns = the real log, then each plan. 10 real warm-up frames, then 20 imagined
    ones. Four or more models use smaller tiles so the picture stays on one screen."""
    scale = scale or (3 if len(results) <= 3 else 2)
    n_warm = len(results[0][1]["warm"])
    frames = []
    for t in range(n_warm + STEPS):
        rows = []
        for name, res in results:
            k = t - n_warm
            sub = "real warm-up" if k < 0 else f"+{(k + 1) * 0.2:.1f} s"
            tiles = [_tile(res["warm"][t] if k < 0 else res["truth"][k], "real log", scale, sub)]
            for label, _ in PLANS:
                fr = res["warm"][t] if k < 0 else res["plans"][label]["frames"][k]
                tiles.append(_tile(fr, label, scale, sub))
            strip = np.concatenate([np.asarray(x) for x in tiles], 1)
            rows.append(np.concatenate([_banner(name, strip.shape[1]), strip], 0))
        body = np.concatenate(rows, 0)
        frames.append(Image.fromarray(np.concatenate([body, _footer(body.shape[1])], 0)))
    dur = [200] * len(frames)
    dur[0], dur[n_warm - 1], dur[-1] = 600, 500, 1500
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=dur, loop=0)
    return buf.getvalue()


# ---- closed-loop drive -------------------------------------------------------------------------------------------
def _background(data_dir: str, rec: int, cfg):
    import cv2
    meta = pd.read_csv(os.path.join(data_dir, f"{rec:02d}_recordingMeta.csv"))
    m = float(meta["orthoPxToMeter"].iloc[0]) * cfg.data.background_scale_down
    return cv2.imread(os.path.join(data_dir, f"{rec:02d}_background.png"), cv2.IMREAD_GRAYSCALE), m


def drive(zoo: Zoo, name: str, window: int, referee: str, out_dir: str, progress=None) -> tuple[str, dict]:
    """One closed-loop MPC episode (6 s) among the logged road users, drawn as the three-panel video of the
    presentation. Results are cached on disk, so a repeated request is instant. -> (gif path, metrics)."""
    import drive_video as dv
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"drive_{slug(name)}_{zoo.ckpt_stamp(name)}_w{window}_{referee}_v{RENDER_VERSION}")
    if os.path.exists(stem + ".gif") and os.path.exists(stem + ".json"):
        with open(stem + ".json") as f:
            return stem + ".gif", json.load(f)
    sim = zoo.sim(name)
    model, stats, cfg = sim.model, sim.stats, sim.cfg
    with open(os.path.join(zoo.cache, "split.json")) as f:
        split = json.load(f)["val"]
    env = ReplayEnv(zoo.cache, zoo.data_dir, split, cfg, stats, horizon=30, reactive=(referee == "reactive"))
    pol = ModelPlanner(model, stats, cfg, name=f"mpc:{name}")
    if progress is not None:
        progress(0.03, desc="planning and driving (about 1 s per decision)")
        act, done = pol.act, [0]

        def act_with_progress(e, obs):                      # one planner decision per 0.2 s step: report each
            done[0] += 1
            progress(0.03 + 0.57 * min(done[0] / env.horizon, 1.0),
                     desc=f"planning and driving: step {done[0]} of {env.horizon}")
            return act(e, obs)
        pol.act = act_with_progress
    steps = dv.run_recorded(env, pol, int(window))
    m = env.metrics()
    if progress is not None:
        progress(0.62, desc="imagining the model's view")
    imag, anchor_of = dv.imagination(model, stats, cfg, env, steps, 10, 4, 0)
    bg, bg_m = _background(zoo.data_dir, env.rec_id, cfg)
    if progress is not None:
        progress(0.78, desc="drawing the frames")
    import matplotlib
    with matplotlib.rc_context({"axes.facecolor": "#666666"}):       # outside the map image: grey, not white
        frames = dv.frames_for_episode(env, steps, imag, anchor_of, f"MPC: {name}", bg, bg_m, cfg, "samples",
                                       f"   ({'reactive' if referee == 'reactive' else 'log replay'})")
    ims = []
    for f in frames:
        small = np.asarray(Image.fromarray(f).resize((f.shape[1] * 2 // 3, f.shape[0] * 2 // 3)))
        ims.append(Image.fromarray(np.concatenate([small, _footer(small.shape[1])], 0)))
    dur = [250] * len(ims)
    dur[0], dur[-1] = 800, 2500
    ims[0].save(stem + ".gif", save_all=True, append_images=ims[1:], duration=dur, loop=0)
    keep = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in m.items()}
    keep = {k: (v.item() if hasattr(v, "item") else v) for k, v in keep.items()}
    with open(stem + ".json", "w") as f:
        json.dump(keep, f)
    return stem + ".gif", keep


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
