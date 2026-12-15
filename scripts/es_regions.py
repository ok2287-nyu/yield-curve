"""Per-car association regions for the distributional (energy-score) prior training. (Precompute, CPU; numbers and
masks only, nothing rendered is written as an image.)

    python scripts/es_regions.py --cache ../round_cache --data_dir ../round_data --split train --n_windows 4000 \
        --out runs/es_regions/train.pt
    python scripts/es_regions.py ... --split val --n_windows 300 --out runs/es_regions/val.pt

For each window, up to --max_cars road users that are seen in every warm-up frame and stay visible (area >=
--min_area px) for the whole future, lead first, then by size. For each such car and future step: its association
region, as in commit_probe.py / latent_oracle.py (the true footprint dilated by --assoc_m, minus every other road
user's footprint, plus the footprint itself), and the car's footprint centroid at the last warm-up frame (the
fallback position when a prediction holds no mass: known at prediction time, so no future leak). The training loss
reads the model's predicted green frames inside these regions; the regions themselves use the recorded future, as
any loss does.
Saved: idx (N,), regions packed bits (N, M, T, 64, 8) uint8, valid (N, M) bool, c0 (N, M, 2) pixel (x, y),
kind (N, M) codes (0 parked, 1 starter, 2 lead, 3 moving, -1 none; uses the recorded future: for reporting only),
hist (N, M, 3) warm-up features (last speed m/s, mean speed m/s, acceleration m/s^2 over the warm-up) and hcat (N, M)
history category codes (HCATS; known at prediction time, so safe for loss weighting; -1 none).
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
import torch

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows

KINDS = ("parked", "starter", "lead", "moving")
HCATS = ("lead", "stopped", "decelerating", "moving")           # from the warm-up only, in this order of precedence


def history_category(sp_warm, lead, dt, v_stop=0.5, a_dec=-0.5):
    """Warm-up speeds (n,) m/s and the lead flag (both known at prediction time) -> (category index, features)."""
    v_last, v_mean = float(sp_warm[-1]), float(np.mean(sp_warm))
    acc = float((sp_warm[-1] - sp_warm[0]) / max((len(sp_warm) - 1) * dt, 1e-6))
    c = 0 if lead else 1 if v_last < v_stop else 2 if acc < a_dec else 3
    return c, (v_last, v_mean, acc)


def pick_cars(cars, present_warmup, min_area, max_cars):
    """Indices into window_geometry's cars: seen, in every warm-up frame, visible for the whole future; lead first,
    then by mean future area."""
    ok = [i for i, c in enumerate(cars) if c["seen"] and c["id"] in present_warmup and (c["area"] >= min_area).all()]
    ok.sort(key=lambda i: (not cars[i]["lead"], -float(np.mean(cars[i]["area"]))))
    return ok[:max_cars]


def centroid(fp):
    """(H, W) float -> (x, y) pixel centroid (column, row)."""
    ys, xs = np.mgrid[:fp.shape[0], :fp.shape[1]]
    s = fp.sum()
    return (float((fp * xs).sum() / s), float((fp * ys).sum() / s)) if s > 0 else (fp.shape[1] / 2, fp.shape[0] / 2)


def main():
    from commit_probe import car_kind
    from ladder import render_poses, window_geometry
    from leakage import WindowTracks
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--n_windows", type=int, default=4000)
    p.add_argument("--max_cars", type=int, default=4)
    p.add_argument("--min_area", type=float, default=4.0)
    p.add_argument("--assoc_m", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = Config()
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    ds = RounDWindows(a.cache, split, cfg, None, n_pred=T)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), min(a.n_windows, len(ds)), replace=False))
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=ds, rec_ids=split), a.cache, a.data_dir)
    r = int(round(a.assoc_m / rc.m_per_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    M, S = a.max_cars, rc.size
    regions = np.zeros((len(idx), M, T, S, S // 8), np.uint8)
    valid = np.zeros((len(idx), M), bool)
    c0 = np.zeros((len(idx), M, 2), np.float32)
    kind = np.full((len(idx), M), -1, np.int8)
    hist = np.zeros((len(idx), M, 3), np.float32)
    hcat = np.full((len(idx), M), -1, np.int8)
    for wi, i in enumerate(idx):
        win, st = tracks.window(int(i))
        _, cars = window_geometry(win, st, cfg, None, tol=0, dilate=0)
        present = set.intersection(*[set(win[j].index) for j in range(n)])
        for ci, k in enumerate(pick_cars(cars, present, a.min_area, M)):
            tid = cars[k]["id"]
            pose = lambda j, t_: tuple(win[j].loc[t_, ["x", "y", "heading", "length", "width"]])
            for t in range(T):
                j = n + t
                fp = render_poses([pose(j, tid)], st[j], rc)
                others = render_poses([pose(j, o) for o in win[j].index if o != tid], st[j], rc)
                reg = ((cv2.dilate((fp > 0.1).astype(np.uint8), kernel) > 0) & ~(others > 0.1)) | (fp > 0.1)
                regions[wi, ci, t] = np.packbits(reg, axis=-1)
            c0[wi, ci] = centroid(render_poses([pose(n - 1, tid)], st[n - 1], rc))
            path = np.array([pose(j, tid)[:2] if tid in win[j].index else (np.nan, np.nan) for j in range(n + T)])
            sp = np.nan_to_num(np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)] / cfg.data.dt)
            sp[0] = sp[1]
            kind[wi, ci] = KINDS.index(car_kind(sp, cars[k]["lead"], n))
            hcat[wi, ci], hist[wi, ci] = history_category(sp[:n], cars[k]["lead"], cfg.data.dt)
            valid[wi, ci] = True
        if (wi + 1) % 200 == 0 or wi + 1 == len(idx):
            print(f"  {wi + 1}/{len(idx)} windows | {int(valid[:wi + 1].sum())} cars")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(idx=torch.from_numpy(idx).long(), regions=torch.from_numpy(regions), valid=torch.from_numpy(valid),
                    c0=torch.from_numpy(c0), kind=torch.from_numpy(kind), hist=torch.from_numpy(hist),
                    hcat=torch.from_numpy(hcat), split=a.split, assoc_m=a.assoc_m,
                    m_per_px=rc.m_per_px), a.out)
    counts = {KINDS[q]: int((kind == q).sum()) for q in range(4)}
    hcounts = {HCATS[q]: int((hcat == q).sum()) for q in range(4)}
    print(f"{a.split}: {len(idx)} windows, {int(valid.sum())} cars | by future kind {counts} | by history {hcounts} | "
          f"wrote {a.out}")


if __name__ == "__main__":
    main()
