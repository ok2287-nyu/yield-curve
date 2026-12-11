"""Where does an observed car get lost: in the state h, or between h and the picture?

    python scripts/removal_probe.py --cache ../round_cache --data_dir ../round_data \
        --ckpts runs/cnn_det/best.pt runs/ab_inv4_01/last.pt --n_windows 500

For each validation window, pick ONE target road user that is present in every warm-up frame and stays in view for
the whole 4 s target (the lead if it qualifies, else the largest). Run the model twice from the same window:
    with      the real warm-up frames
    without   the same frames with the target erased (its footprint repainted with whatever else is there)
and roll both out with the PRIOR MEAN (no sampling, the same ego actions): the deterministic part of imagination.
The difference between the two runs is what the model still holds about that one car.

Per rollout step (0 = the end of the warm-up), averaged over windows:
    dh        ||h_with - h_without|| / the same at step 0: how much of the car's imprint on the state is left
    dh_local  share of that difference within the 3x3 cells around the target's TRUE position at that step: does
              the imprint move with the car (1 = all of it there, 9/64 = spread evenly over the 8x8 grid)?
    drawn     (decoded green with - without) inside the target's true footprint / its true area: how much of the car
              the picture still shows because the model saw it (1 = the whole car, 0 = as if never seen)
    kept      decoded green inside the target's true footprint / its true area, "with" run only
    moved_now / moved_start   only targets whose true cell is >= 2 cells from their cell at the end of the warm-up:
              share around the CURRENT cell vs around the START cell. The car ahead barely moves relative to the ego,
              so dh_loc alone cannot tell "follows the car" from "stays where it was"; these can
              Also the share around a CONSTANT-VELOCITY extrapolation of the car from the end of the warm-up (cv),
              and the same three split by kind at 4 s: lead / parked (< 0.5 m/s throughout) / other
Reading: dh stays high while drawn falls -> the state holds the car, the decoder or the transition's readout loses
it; both fall together -> the state itself forgets the car. Compare with a deterministic (stage-1) model.
Writes removal_probe.csv (ckpt, step, means) next to the first checkpoint unless --out. Rendered rounD data:
run on HPC / your own machine only.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel

REPORT = (0, 1, 5, 10, 15, 20)


# ---- geometry (pure numpy; tested) ----------------------------------------------------------------------------
def pick_target(cars, present_warmup, min_area):
    """cars: window_geometry's list (id, seen, lead, area (T,)); present_warmup: set of ids present in every warm-up
    frame. -> index of the target car, or None: the lead if it qualifies, else the largest qualifying car."""
    ok = [i for i, c in enumerate(cars) if c["seen"] and c["id"] in present_warmup and (c["area"] >= min_area).all()]
    if not ok:
        return None
    lead = [i for i in ok if cars[i]["lead"]]
    return lead[0] if lead else max(ok, key=lambda i: cars[i]["area"].mean())


def erase(green, target_fp, others_fp, thr=0.02):
    """green (H, W): a real green frame; target_fp / others_fp: the target's and every other road user's rendered
    footprints in that frame. -> the frame without the target: its footprint repainted with what else is there."""
    out = green.copy()
    m = target_fp > thr
    out[m] = others_fp[m]
    return out


def cell_of(fp, grid=8):
    """Footprint (H, W) -> (row, col) of its centre of mass on the grid x grid latent/state map."""
    r, c = np.nonzero(fp > 0.1)
    if len(r) == 0:
        return None
    w = fp[r, c]
    H, W = fp.shape
    return (min(grid - 1, int((r * w).sum() / w.sum() * grid / H)), min(grid - 1, int((c * w).sum() / w.sum() * grid / W)))


def local_share(dh, cell, radius=1):
    """dh (C, 8, 8) state difference; cell (row, col) -> share of its squared norm in the (2r+1)^2 cells around cell."""
    e = (dh.astype(np.float64) ** 2).sum(0)
    tot = e.sum()
    if cell is None or tot <= 0:
        return float("nan")
    r, c = cell
    return float(e[max(0, r - radius):r + radius + 1, max(0, c - radius):c + radius + 1].sum() / tot)


# ---- model ---------------------------------------------------------------------------------------------------
@torch.no_grad()
def pmean_rollout(m, b, n, T):
    """Prior-mean rollout (z = 0 for a deterministic model) that also returns the states.
    -> (states (B, T+1, ...) with step 0 = after the warm-up, greens (B, T, 64, 64))."""
    if m.cfg.reencode or m.cfg.z_seq:
        raise ValueError("removal probe: per-step-latent models without reencode only")
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    B = imgs.shape[0]
    e = m.encode(imgs[:, :n])
    h, _ = m.warmup(e, act, spd)
    prev = imgs[:, n - 1, GREEN:GREEN + 1]
    hs, out = [h], []
    for k in range(T):
        i = n - 1 + k
        z = m.zero_z(B, h.device) if m.cfg.deterministic else m.prior_params(h)[0]
        h, g = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
        hs.append(h); out.append(g); prev = g
    return torch.stack(hs, 1).float(), torch.stack(out, 1)[:, :, 0].float()


def main():
    from leakage import WindowTracks
    from ladder import render_poses, window_geometry
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n_windows", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min_area", type=float, default=4.0, help="px of true footprint at every target step")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]

    # targets and erased warm-ups once (same windows as ladder.py with the same seed)
    s0 = torch.load(a.ckpts[0], map_location="cpu")
    ds0 = RounDWindows(a.cache, split, cfg, s0["stats"], n_pred=T)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds0), min(a.n_windows, len(ds0)), replace=False))
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=ds0, rec_ids=split), a.cache, a.data_dir)
    jobs, n_lead = [], 0                                         # (window, erased warm-up greens, target dict)
    for c, i in enumerate(idx):
        win, st = tracks.window(int(i))
        _, cars = window_geometry(win, st, cfg, None, tol=0, dilate=0)
        present = set.intersection(*[set(win[j].index) for j in range(n)]) if n else set()
        ti = pick_target(cars, present, a.min_area)
        if ti is None:
            continue
        tid = cars[ti]["id"]
        green = ds0[int(i)]["images"][:, GREEN].numpy()
        pose = lambda j, t: tuple(win[j].loc[t, ["x", "y", "heading", "length", "width"]])
        erased = np.stack([erase(green[j], render_poses([pose(j, tid)], st[j], rc),
                                 render_poses([pose(j, o) for o in win[j].index if o != tid], st[j], rc))
                           for j in range(n)])
        fps = [render_poses([pose(n + t, tid)], st[n + t], rc) for t in range(T)]
        cells = [cell_of(render_poses([pose(n - 1, tid)], st[n - 1], rc))] + [cell_of(f) for f in fps]
        x1, y1, hd, ln, wd = pose(n - 1, tid)
        x0, y0 = pose(n - 2, tid)[:2]
        vx, vy = (x1 - x0), (y1 - y0)                                   # per step
        cv = [cells[0]] + [cell_of(render_poses([(x1 + vx * t, y1 + vy * t, hd, ln, wd)], st[n - 1 + t], rc))
                           for t in range(1, T + 1)]
        path = np.array([pose(j, tid)[:2] for j in range(n + T) if tid in win[j].index])
        speed = np.linalg.norm(np.diff(path, axis=0), axis=1).max() / cfg.data.dt if len(path) > 1 else 0.0
        kind = "lead" if cars[ti]["lead"] else ("parked" if speed < 0.5 else "other")
        jobs.append((int(i), erased, dict(fps=np.stack(fps), cells=cells, cv=cv, lead=cars[ti]["lead"], kind=kind)))
        n_lead += cars[ti]["lead"]
        if (c + 1) % 100 == 0:
            print(f"  targets {c + 1}/{len(idx)} windows")
    print(f"{len(idx)} {a.split} windows | {len(jobs)} with a target present in the whole warm-up and in view "
          f"for all {T} steps ({n_lead} of them the lead)")

    rows = []
    for path in a.ckpts:
        s = torch.load(path, map_location=dev)
        m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
        m.load_state_dict(s["model"])
        ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
        acc = {k: [[] for _ in range(T + 1)] for k in ("dh", "dh_local", "drawn", "kept", "moved_now", "moved_start",
                                                       "moved_cv")}
        by_kind = {}
        for j in range(0, len(jobs), a.batch):
            chunk = jobs[j:j + a.batch]
            items = [ds[w] for w, _, _ in chunk]
            b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
            b_wo = dict(b, images=b["images"].clone())
            b_wo["images"][:, :n, GREEN] = torch.from_numpy(np.stack([e for _, e, _ in chunk])).to(dev)
            torch.manual_seed(a.seed + j)
            h1, g1 = pmean_rollout(m, b, n, T)
            h0, g0 = pmean_rollout(m, b_wo, n, T)
            dh = (h1 - h0).cpu().numpy()                            # (B, T+1, C, 8, 8) or (B, T+1, C)
            g1, g0 = g1.cpu().numpy(), g0.cpu().numpy()
            for bi, (_, _, tg) in enumerate(chunk):
                base = np.linalg.norm(dh[bi, 0])
                for t in range(T + 1):
                    acc["dh"][t].append(np.linalg.norm(dh[bi, t]) / base if base > 0 else np.nan)
                    if dh.ndim == 5:
                        acc["dh_local"][t].append(local_share(dh[bi, t], tg["cells"][t]))
                        c0, ct = tg["cells"][0], tg["cells"][t]
                        if c0 is not None and ct is not None and max(abs(c0[0] - ct[0]), abs(c0[1] - ct[1])) >= 2:
                            sh = (local_share(dh[bi, t], ct), local_share(dh[bi, t], c0),
                                  local_share(dh[bi, t], tg["cv"][t]))
                            for q, v in zip(("moved_now", "moved_start", "moved_cv"), sh):
                                acc[q][t].append(v)
                            if t == T:
                                by_kind.setdefault(tg["kind"], []).append(sh)
                    if t > 0:
                        fp = tg["fps"][t - 1]
                        acc["drawn"][t].append(((g1[bi, t - 1] - g0[bi, t - 1]) * (fp > 0.1)).sum() / fp.sum())
                        acc["kept"][t].append((g1[bi, t - 1] * (fp > 0.1)).sum() / fp.sum())
        name = f"{os.path.basename(os.path.dirname(os.path.abspath(path)))}/{os.path.basename(path)}"
        kind = "deterministic" if m.cfg.deterministic else "stochastic, prior mean"
        print(f"\n{name} ({kind}, step {s.get('step', '?')}, {len(jobs)} targets)")
        print(f"{'step':>4s} {'time':>5s} {'dh':>6s} {'dh_loc':>7s} {'drawn':>6s} {'kept':>6s}   moved: n  now  start    cv")
        for t in range(T + 1):
            mean = {k: float(np.nanmean(v[t])) if len(v[t]) else float("nan") for k, v in acc.items()}
            rows.append(dict(ckpt=name, step=t, time_s=round(t * cfg.data.dt, 2), **mean, n=len(acc["dh"][t])))
            if t in REPORT:
                print(f"{t:4d} {t * cfg.data.dt:4.1f}s {mean['dh']:6.2f} {mean['dh_local']:7.2f} "
                      f"{mean['drawn']:6.2f} {mean['kept']:6.2f}   {len(acc['moved_now'][t]):8d} {mean['moved_now']:4.2f} "
                      f"{mean['moved_start']:5.2f} {mean['moved_cv']:5.2f}")
        kinds = {k: dict(n=len(v), now=float(np.nanmean([x[0] for x in v])), start=float(np.nanmean([x[1] for x in v])),
                         cv=float(np.nanmean([x[2] for x in v]))) for k, v in sorted(by_kind.items())}
        print("  moved targets at 4 s by kind (share of the state difference around current / start / cv cell): " +
              "  ".join(f"{k} n={d['n']} {d['now']:.2f}/{d['start']:.2f}/{d['cv']:.2f}" for k, d in kinds.items()))
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpts[0])), "removal_probe.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}  (dh_loc: 1 = all of the difference around the car, {9 / 64:.2f} = spread evenly)")


if __name__ == "__main__":
    main()
