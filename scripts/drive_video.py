"""Three-panel driving video per window (the final-presentation format, context doc: "three-panel video per scene").

    python scripts/drive_video.py --cache ../round_cache --data_dir ../round_data \
        --controller mpc:ab_inv4_01 --ckpts runs/ab_inv4_01/last.pt --planners mpc --imag_ckpt runs/ab_inv4_01/last.pt \
        --windows 9570 14494 --reactive --out_dir runs/videos
    # or pick windows from a CSV: replay_eval (--select crash | differ) or yield_line_eval episodes (--select cut_in |
    # missed_gap | short_gap: rows where that column is true)
    ... --csv runs/yield_line/val_react_episodes.csv --select cut_in --n 3

Panels, one frame per 0.2 s control step (window's last warm-up frame first, the last frame held):
    human        what the real driver did: the logged road users (grey) and the human's car (blue), from the log
    controller   the controller's car (orange, red from its first collision) among the replayed road users (grey; with
                 --reactive the IDM referee's, and road users it is forcing to slow down off their log in magenta);
                 the human's car as a faint blue outline. Same ~60 m view, centred between the two cars, as panel 1
    imagination  what the world model (--imag_ckpt) predicted at the last ANCHOR for this moment: the model is warmed
                 on the last n_cond frames the controller's ego really saw (as the planner does), then rolled out under
                 the accelerations and steering the controller really applied next. Re-anchored every --reanchor s
                 (default 2.0 s, the horizon the model is trusted to). Ego view (ego at the blue box, pointing up).
                 --imag_view samples: a 2 x 2 grid of 4 prior samples (aleatoric spread); mean: their average.
                 The real road users at that moment are outlined in yellow, so misses and inventions show.
Panels 1-2 come from the replay harness and the high-resolution background photo, not from the model, so they stay
sharp however blurry the model is (as in PPUU's videos). The images contain rounD: keep them on HPC or your machine.

Outputs per window: <out_dir>/<controller>_w<window>.mp4 and .gif, plus a contact sheet .png of every 5th frame.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

from roundabout_wm.config import Config
from roundabout_wm.controller.imagine import imagine
from roundabout_wm.controller.planner import ModelPlanner
from roundabout_wm.controller.replay import ReplayEnv
from roundabout_wm.models.world_model import WMConfig, WorldModel
from roundabout_wm.render import car_corners

FLAG_SELECT = ("cut_in", "missed_gap", "short_gap", "forced_brake")


# ---- running and recording ---------------------------------------------------------------------------------------
def run_recorded(env, pol, window):
    """One closed-loop episode. -> list of per-step records: obs (as the controller saw it), others (the road users
    the controller drove among), log_others (the logged road users: what really happened), delayed (reactive)."""
    obs = env.reset(window)
    pol.reset(env)

    def rec(o):
        return dict(obs=o, others=env.others_at(env.t), log_others=env.R.others(env.frame_at(env.t), env.ego_id),
                    delayed=list(env.sim.delayed()) if env.sim is not None else [])
    steps = [rec(obs)]
    while not env.done:
        obs = env.step(pol.act(env, obs))
        steps.append(rec(obs))
    if hasattr(pol, "episode_summary"):
        pol.episode_summary()
    return steps


def anchor_states(buf, env, steps, t_a):
    """The planner-style buffers at step t_a: reset on the window's warm-up, then every frame / action / speed the ego
    really had up to t_a. -> h (1, C, 8, 8), prev green (1, 1, 64, 64). buf: a ModelPlanner used only for buffers."""
    buf.reset(env)
    for k in range(1, t_a + 1):
        buf._observe(steps[k]["obs"])
    return buf.warm()


def executed_paths(env, t_a, K):
    """The ego's real state and applied (acc, curv) for steps t_a .. t_a + K - 1, in imagine()'s format (P = 1)."""
    L = env.log
    K = min(K, len(L) - 1 - t_a)
    st = np.array([[L[t_a + k][c] for c in ("x", "y", "heading", "v")] for k in range(K + 1)], dtype=np.float64)
    acc = np.array([L[t_a + k + 1]["acc"] for k in range(K)], dtype=np.float64)
    curv = np.array([L[t_a + k + 1]["curv"] for k in range(K)], dtype=np.float64)
    return {"state": st[None], "acc": acc[None], "curv": curv[None]}, K


@torch.no_grad()
def imagination(m, stats, cfg, env, steps, reanchor, samples, seed):
    """-> green (T_ep, S, 64, 64) float: for every episode step t >= 1 the model's prediction for frame t made at the
    last anchor before it (anchors at 0, reanchor, 2 * reanchor, ... steps); anchor_of (T_ep,) the anchor step.
    Index 0 is the real frame at the start (no prediction)."""
    T_ep = len(steps)
    buf = ModelPlanner(m, stats, cfg, samples=1, masks=1)
    out = np.zeros((T_ep, samples, 64, 64), np.float32)
    out[0] = steps[0]["obs"]["image"][1] / 255.0
    anchor_of = np.zeros(T_ep, int)
    for t_a in range(0, T_ep - 1, reanchor):
        h, prev = anchor_states(buf, env, steps, t_a)
        paths, K = executed_paths(env, t_a, reanchor)
        if K <= 0:
            break
        g = imagine(m, h, paths, stats, cfg, n_samples=samples, n_masks=1, seed=seed + t_a, prev0=prev)["green"]
        out[t_a + 1:t_a + 1 + K] = g[0, :, 0].permute(1, 0, 2, 3).float().cpu().numpy()   # (K, S, 64, 64)
        anchor_of[t_a + 1:t_a + 1 + K] = t_a
    return out, anchor_of


# ---- drawing -----------------------------------------------------------------------------------------------------
def outline(fp, thr=0.3):
    import cv2
    m = (fp > thr).astype(np.uint8)
    return (cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0) & ~(m > 0)


def imag_image(g, real_img, view):
    """g (S, 64, 64) predicted green; real_img uint8 (3, 64, 64) the real frame -> RGB float (H, W, 3):
    red = road (dimmed), green = prediction, blue = ego, yellow = outline of the real road users."""
    road, ego, real = real_img[0] / 255.0, real_img[2] / 255.0, real_img[1] / 255.0
    o = outline(real)

    def tile(gr):
        x = np.stack([road * 0.45, np.clip(gr, 0, 1), ego], -1)
        x[o] = (1.0, 1.0, 0.0)
        return x
    if view == "mean" or g.shape[0] == 1:
        return tile(g.mean(0))
    t = [tile(g[i]) for i in range(min(4, g.shape[0]))]
    while len(t) < 4:
        t.append(np.zeros_like(t[0]))
    sep = np.full((64, 1, 3), 0.5)
    hsep = np.full((1, 129, 3), 0.5)
    return np.concatenate([np.concatenate([t[0], sep, t[1]], 1), hsep, np.concatenate([t[2], sep, t[3]], 1)], 0)


def draw_cars(ax, o, ids_hi=(), fc="0.35"):
    if not len(o["x"]):
        return
    sized = (o["length"] > 0.1) & (o["width"] > 0.1)
    hi = np.isin(o["trackId"], list(ids_hi)) if len(ids_hi) else np.zeros(len(o["x"]), bool)
    for i in np.where(sized)[0]:
        c = car_corners(o["x"][i], o["y"][i], o["heading"][i], o["length"][i], o["width"][i])[0]
        ax.fill(c[:, 0], c[:, 1], fc="tab:purple" if hi[i] else fc, ec="magenta" if hi[i] else "none",
                lw=1.2, alpha=0.9)
    if (~sized).any():
        ax.plot(o["x"][~sized], o["y"][~sized], "o", ms=3, color=fc)


def frames_for_episode(env, steps, imag, anchor_of, ctrl_name, bg, bg_m, cfg, view, title_extra=""):
    """-> list of RGB uint8 frames (H, W, 3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dt = cfg.data.dt
    path = env.path
    L = pd.DataFrame(env.log)
    ext = [0, bg.shape[1] * bg_m, -bg.shape[0] * bg_m, 0]
    hit = L[L.hits.apply(len) > 0]
    t_hit = int(hit.t.iloc[0]) if len(hit) else None
    hit_cls = "/".join(sorted({c for _, c in hit.hits.iloc[0]})) if len(hit) else ""
    frames = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1, 1, 1]})
    for t in range(len(steps)):
        for ax in axes:
            ax.clear()
        th = min(t, len(path.s) - 1)
        hx, hy, hh = path.xy[th, 0], path.xy[th, 1], path.heading[th]
        cx, cy, ch = L.x.iloc[t], L.y.iloc[t], L.heading.iloc[t]
        mx, my = (hx + cx) / 2, (hy + cy) / 2
        hc = car_corners(hx, hy, hh, *env.ego_size)[0]
        cc = car_corners(cx, cy, ch, *env.ego_size)[0]
        # 1. human
        ax = axes[0]
        ax.imshow(bg, cmap="gray", extent=ext, alpha=0.6)
        draw_cars(ax, steps[t]["log_others"])
        ax.fill(hc[:, 0], hc[:, 1], fc="tab:blue", ec="k", lw=0.5)
        ax.set_title(f"human (log)   {path.speed[th]:.1f} m/s", fontsize=11)
        # 2. controller
        ax = axes[1]
        ax.imshow(bg, cmap="gray", extent=ext, alpha=0.6)
        draw_cars(ax, steps[t]["others"], ids_hi=steps[t]["delayed"])
        ax.fill(hc[:, 0], hc[:, 1], fc="none", ec="tab:blue", lw=1.2, alpha=0.6)
        crashed = t_hit is not None and t >= t_hit
        ax.fill(cc[:, 0], cc[:, 1], fc="tab:red" if crashed else "tab:orange", ec="k", lw=0.5)
        ttl = f"{ctrl_name}   {L.v.iloc[t]:.1f} m/s"
        if crashed:
            ttl += f"   {hit_cls.upper()} HIT"
        ax.set_title(ttl, fontsize=11, color="tab:red" if crashed else "k")
        for ax in axes[:2]:
            ax.set_xlim(mx - 30, mx + 30); ax.set_ylim(my - 30, my + 30)
            ax.set_xticks([]); ax.set_yticks([])
        # 3. imagination
        ax = axes[2]
        ax.imshow(imag_image(imag[t], steps[t]["obs"]["image"], view), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if t == 0:
            ax.set_title("imagination: (start, real frame)", fontsize=11)
        else:
            a = anchor_of[t]
            ax.set_title(f"imagination: predicted at {a * dt:.1f} s for +{(t - a) * dt:.1f} s", fontsize=11)
        fig.suptitle(f"window {env.window}, recording {env.rec_id}   t = {t * dt:.1f} s{title_extra}\n"
                     "grey = road users, blue = human, orange = controller (magenta = road user forced to slow)."
                     "  Imagination: green = predicted road users, yellow outline = real ones", fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return frames


def write_video(stem, frames, ms):
    import cv2
    from PIL import Image
    ims = [Image.fromarray(f) for f in frames]
    dur = [ms] * len(ims)
    dur[0], dur[-1] = 3 * ms, 6 * ms                                     # pause on the start and the end
    small = [im.resize((im.width // 2, im.height // 2)) for im in ims]
    small[0].save(stem + ".gif", save_all=True, append_images=small[1:], duration=dur, loop=0)
    h, w = frames[0].shape[:2]
    h, w = h - h % 2, w - w % 2
    vw = cv2.VideoWriter(stem + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1000.0 / ms, (w, h))
    for f, d in zip(frames, dur):
        for _ in range(max(1, round(d / ms))):
            vw.write(cv2.cvtColor(np.ascontiguousarray(f[:h, :w]), cv2.COLOR_RGB2BGR))
    vw.release()
    sheet = np.concatenate([frames[i] for i in range(0, len(frames), 5)][:7], 0)
    Image.fromarray(sheet).save(stem + "_sheet.png")


# ---- selection ---------------------------------------------------------------------------------------------------
def pick_windows(a):
    if a.windows:
        return list(a.windows)
    if not a.csv:
        raise SystemExit("give --windows or --csv with --select")
    df = pd.read_csv(a.csv)
    if a.select in FLAG_SELECT:
        d = df[df.policy == a.controller]
        if a.select not in d:
            raise SystemExit(f"{a.select} is not a column of {a.csv}")
        d = d[d[a.select].fillna(False).astype(bool)]
        return d.window.astype(int).head(a.n).tolist()
    from episode_sheet import select
    return select(df, a.controller, a.select, a.n).window.astype(int).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--controller", required=True, help="human, coast, ..., mpc:<run>, pol:<run>")
    p.add_argument("--windows", type=int, nargs="*", default=None)
    p.add_argument("--csv", default=None, help="replay_eval CSV or yield_line_eval *_episodes.csv")
    p.add_argument("--select", default="crash", choices=("crash", "differ") + FLAG_SELECT)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--reactive", action="store_true")
    p.add_argument("--ckpts", nargs="*", default=[])
    p.add_argument("--planners", default="mpc")
    p.add_argument("--policy_ckpts", nargs="*", default=[])
    p.add_argument("--samples", type=int, default=4, help="the controller planner's samples")
    p.add_argument("--masks", type=int, default=4)
    p.add_argument("--plan_T", type=int, default=10)
    p.add_argument("--w_prog", type=float, default=0.5)
    p.add_argument("--imag_ckpt", default=None, help="world model for panel 3 (default: the first --ckpts)")
    p.add_argument("--imag_view", choices=("samples", "mean"), default="samples")
    p.add_argument("--imag_samples", type=int, default=4)
    p.add_argument("--reanchor", type=float, default=2.0, help="s between imagination anchors")
    p.add_argument("--ms", type=int, default=250, help="ms per 0.2 s step (200 = real time)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="runs/videos")
    a = p.parse_args()
    cfg = Config()
    dt = cfg.data.dt
    imag_ckpt = a.imag_ckpt or (a.ckpts[0] if a.ckpts else None)
    if imag_ckpt is None:
        p.error("give --imag_ckpt (or --ckpts)")
    windows = pick_windows(a)
    if not windows:
        print("no windows selected"); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = torch.load(imag_ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    env = ReplayEnv(a.cache, a.data_dir, split, cfg, s["stats"], horizon=a.horizon, reactive=a.reactive)
    from episode_sheet import build_controller
    pol = build_controller(a, cfg)
    from uncertainty_map import background
    os.makedirs(a.out_dir, exist_ok=True)
    tag = a.controller.replace(":", "_")
    imag_run = os.path.basename(os.path.dirname(os.path.abspath(imag_ckpt)))
    reanchor = max(1, int(round(a.reanchor / dt)))
    bgs = {}
    for w in windows:
        steps = run_recorded(env, pol, int(w))
        imag, anchor_of = imagination(m, s["stats"], cfg, env, steps, reanchor, a.imag_samples, a.seed)
        if env.rec_id not in bgs:
            bgs[env.rec_id] = background(a.data_dir, env.rec_id, cfg)
        bg, bg_m = bgs[env.rec_id]
        extra = f"   ({'reactive' if a.reactive else 'log replay'}; imagination: {imag_run})"
        frames = frames_for_episode(env, steps, imag, anchor_of, a.controller, bg, bg_m, cfg, a.imag_view, extra)
        stem = os.path.join(a.out_dir, f"{tag}_w{w}{'_react' if a.reactive else ''}")
        write_video(stem, frames, a.ms)
        print(f"window {w}: {len(steps) - 1} steps, end {env.reason} -> {stem}.mp4 / .gif / _sheet.png")


if __name__ == "__main__":
    main()
