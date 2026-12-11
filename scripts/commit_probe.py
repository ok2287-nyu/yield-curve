"""Do prior samples COMMIT to a position for an observed car, or do they all hedge like the prior mean?

    python scripts/commit_probe.py --cache ../round_cache --data_dir ../round_data --ckpt runs/ab_inv4_01/last.pt

Same targets as removal_probe.py (a car present in every warm-up frame and in view for all 4 s). For each window:
K prior-sample rollouts, the prior-mean rollout and the posterior-mean rollout (reference). Per target and step:
    kept    decoded green on the car's exact true footprint / its area
            pmean (the prior mean), sample (average over the K samples), best (the best of the K samples), post
    peak    the brightest predicted pixel within 6 m of the car's true footprint (1 = a solid car drawn somewhere
            near it, low = only a faint smear): a committed sample is bright even when it is in the wrong place
    div     mean pixel-wise |difference| between pairs of samples within that 6 m area / the car's area: how much
            the samples disagree about where the car is (0 = all the same)
Reading at 4 s: best >> sample and peak_sample >> peak_pmean -> samples commit, mostly to the wrong place (the prior
picks positions badly); best ~ sample ~ pmean and low peak / div -> samples do not commit at all: every sample is the
same hedge, and the latent carries no positional choice.
Numbers only; rendered rounD data stays on HPC / your own machine.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import pandas as pd
import torch

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import WMConfig, WorldModel

REPORT = (1, 5, 10, 15, 20)


def car_scores(preds, fp, near):
    """preds (K, H, W) sample pictures of one step; fp the car's true footprint; near (H, W) bool, the area within
    6 m of it. -> (kept per sample (K,), peak per sample (K,), div: mean pairwise |diff| in `near` / area)."""
    m = fp > 0.1
    area = max(float(fp[m].sum()), 1e-6)
    kept = preds[:, m].sum(1) / area
    peak = preds[:, near].max(1) if near.any() else np.zeros(len(preds))
    K = len(preds)
    if K < 2:
        return kept, peak, 0.0
    v = preds[:, near]
    d = [np.abs(v[i] - v[j]).sum() for i in range(K) for j in range(i + 1, K)]
    return kept, peak, float(np.mean(d) / area)


def main():
    from ladder import render_poses, scheduled_rollout, window_geometry
    from leakage import WindowTracks
    from removal_probe import pick_target
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n_windows", type=int, default=500)
    p.add_argument("--k", type=int, default=8, help="prior samples per window")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--near_m", type=float, default=6.0, help="radius around the true footprint for peak / div")
    p.add_argument("--min_area", type=float, default=4.0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), min(a.n_windows, len(ds)), replace=False))
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=ds, rec_ids=split), a.cache, a.data_dir)
    r = int(round(a.near_m / rc.m_per_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    jobs = []
    for i in idx:
        win, st = tracks.window(int(i))
        _, cars = window_geometry(win, st, cfg, None, tol=0, dilate=0)
        present = set.intersection(*[set(win[j].index) for j in range(n)])
        ti = pick_target(cars, present, a.min_area)
        if ti is None:
            continue
        tid = cars[ti]["id"]
        pose = lambda j: tuple(win[j].loc[tid, ["x", "y", "heading", "length", "width"]])
        fps = np.stack([render_poses([pose(n + t)], st[n + t], rc) for t in range(T)])
        near = np.stack([cv2.dilate((f > 0.1).astype(np.uint8), kernel) > 0 for f in fps])
        jobs.append((int(i), fps, near))
    print(f"{len(idx)} {a.split} windows | {len(jobs)} target cars | K = {a.k} prior samples each")

    keys = ("kept_pmean", "kept_sample", "kept_best", "kept_post", "peak_pmean", "peak_sample", "peak_post", "div")
    acc = {(k, t): [] for k in keys for t in range(T)}
    with torch.no_grad():
        for j in range(0, len(jobs), a.batch):
            chunk = jobs[j:j + a.batch]
            items = [ds[w] for w, _, _ in chunk]
            b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
            torch.manual_seed(a.seed + j)
            samples = torch.stack([scheduled_rollout(m, b, n, T, lambda s_: "prior") for _ in range(a.k)], 1)
            pmean = scheduled_rollout(m, b, n, T, lambda s_: "pmean")
            post = scheduled_rollout(m, b, n, T, lambda s_: "post")       # posterior samples, the reference
            samples, pmean, post = (x.clamp(0, 1).cpu().numpy() for x in (samples, pmean, post))
            for bi, (_, fps, near) in enumerate(chunk):
                for t in range(T):
                    ks, pk, dv = car_scores(samples[bi, :, t], fps[t], near[t])
                    k0, p0, _ = car_scores(pmean[bi, t][None], fps[t], near[t])
                    k1, p1, _ = car_scores(post[bi, t][None], fps[t], near[t])
                    for key, v in (("kept_pmean", k0[0]), ("kept_sample", ks.mean()), ("kept_best", ks.max()),
                                   ("kept_post", k1[0]), ("peak_pmean", p0[0]), ("peak_sample", pk.mean()),
                                   ("peak_post", p1[0]), ("div", dv)):
                        acc[(key, t)].append(float(v))
    name = f"{os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))}/{os.path.basename(a.ckpt)}"
    print(f"\n{name}: kept on the exact footprint (pmean / sample avg / best of {a.k} / posterior), peak within "
          f"{a.near_m:.0f} m (pmean / sample / posterior), div between samples")
    print(f"{'time':>5s} {'k_pmean':>8s} {'k_samp':>7s} {'k_best':>7s} {'k_post':>7s} {'pk_pmean':>9s} {'pk_samp':>8s} "
          f"{'pk_post':>8s} {'div':>6s}")
    rows = []
    for t in range(T):
        rr = dict(step=t + 1, time_s=round((t + 1) * cfg.data.dt, 2),
                  **{k: float(np.mean(acc[(k, t)])) for k in keys}, n=len(acc[("div", t)]))
        rows.append(rr)
        if t + 1 in REPORT:
            print(f"{rr['time_s']:4.1f}s {rr['kept_pmean']:8.2f} {rr['kept_sample']:7.2f} {rr['kept_best']:7.2f} "
                  f"{rr['kept_post']:7.2f} {rr['peak_pmean']:9.2f} {rr['peak_sample']:8.2f} {rr['peak_post']:8.2f} "
                  f"{rr['div']:6.2f}")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "commit_probe.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
