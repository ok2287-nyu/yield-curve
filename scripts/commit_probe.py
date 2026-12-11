"""Do prior samples COMMIT to positions for an observed car, do they EXPLORE, and are they RIGHT?

    python scripts/commit_probe.py --cache ../round_cache --data_dir ../round_data --ckpt runs/ab_inv4_01/last.pt

Same targets as removal_probe.py (a car present in every warm-up frame and in view for all 4 s). Per window: K prior
samples (one rollout each), the prior mean and a posterior rollout (reference). Everything is measured inside the
car's ASSOCIATION REGION: within --assoc_m of its true footprint, minus the true footprints of the other road users
(so a neighbour is not counted as this car). Per sample and step, the car-sized box (the true footprint's shape) is
slid over the region to find where the sample draws the most car:
    commitment   C  occupancy inside that best box / box area: is a solid car drawn SOMEWHERE (1) or a smear (low)?
                 Q  occupancy in the best box / all occupancy in the region: is it compact?
    diversity    Vb mean squared distance (m^2) of the samples' best-box centres from their mean: do samples explore?
                 Vw occupancy-weighted spatial variance (m^2) around each sample's own centroid: does a sample hedge?
                    (Vt: the same for the true footprint, the floor for a solid car)
                 rho = Vb / (Vb + Vw)
    accuracy     kept on the exact true footprint: average sample, and the oracle (best) of 1 / 2 / 4 / 8 samples
                 (expected best over random subsets of the same K rollouts); minFDE (m) of the box centres
    calibration  energy score (m) of the box centres at that step (lower is better)
    missing      share of samples drawing under 20 % of the car's area in the region (counted, never dropped: the
                 box centre is still defined, so FDE / ES include them)
    gap          dC = mean C of the samples - C of their AVERAGE picture (not the prior-mean rollout): a working
                 stochastic model has sharp samples whose average is blurry (dC > 0, larger where the future is uncertain)
Aggregate ratios at print time: rho_agg = mean Vb / (mean Vb + mean Vw) and the extent-adjusted
rho_adj = mean Vb / (mean Vb + max(0, mean Vw - mean Vt)) (the per-car mean "rho" column is kept for reference).
At 4 s everything is also split by kind of car (diversity should grow only where the future is uncertain):
    parked   under 0.5 m/s for the whole window          starter  under 0.5 m/s at the end of the warm-up, then moves
    lead     the car ahead (moving)                       moving   any other moving car
Whole trajectory: minADE (one sample for all 20 steps) and the trajectory energy score (20 centres concatenated).
Reading (4 s): oracle rises with K and C high -> samples explore plausible positions; C high, oracle flat -> they
commit with poor coverage or bias; oracle rises, C low -> some diversity but each sample still hedges; oracle flat,
C low, Vb small -> the latent does not resolve position at all.
Numbers only; rendered rounD data stays on HPC / your own machine.
"""
import argparse
import json
import os
import sys
from math import comb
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
ORACLE_K = (1, 2, 4, 8)


# ---- geometry and scores (pure numpy; tested) ------------------------------------------------------------------
def expected_max(values, k):
    """Expected maximum of a uniformly random k-subset of `values` (exact, no sampling)."""
    v = np.sort(np.asarray(values, np.float64))
    K = len(v)
    k = min(k, K)
    w = np.array([comb(i, k - 1) for i in range(K)], np.float64) / comb(K, k)
    return float((v * w).sum())


def fit_box(pred, kernel, region):
    """Best placement of a car-shaped kernel inside `region`. pred (H, W) occupancy; kernel (h, w) 0/1 car shape.
    -> (box sum, (row, col) centre of the best placement in px)."""
    x = (pred * region).astype(np.float32)
    s = cv2.filter2D(x, -1, kernel.astype(np.float32), borderType=cv2.BORDER_CONSTANT)
    s[~region] = -1.0
    r, c = np.unravel_index(int(np.argmax(s)), s.shape)
    return float(s[r, c]), (float(r), float(c))


def centroid_var(w):
    """Occupancy-weighted centroid (row, col) and spatial variance (px^2) of w (H, W) >= 0."""
    tot = w.sum()
    if tot <= 1e-9:
        return None, 0.0
    rr, cc = np.indices(w.shape)
    mr, mc = (rr * w).sum() / tot, (cc * w).sum() / tot
    return (mr, mc), float((((rr - mr) ** 2 + (cc - mc) ** 2) * w).sum() / tot)


def energy_score(points, truth):
    """points (K, D), truth (D,) -> sample energy score (lower is better; Euclidean, U-statistic form)."""
    P = np.asarray(points, np.float64)
    K = len(P)
    a = np.linalg.norm(P - truth, axis=1).mean()
    if K < 2:
        return float(a)
    d = sum(np.linalg.norm(P[i] - P[j]) for i in range(K) for j in range(i + 1, K))
    return float(a - d / (K * (K - 1)))


def car_kind(speeds, lead, n):
    """speeds (n+T,) m/s of one car over the window; n warm-up frames. -> parked / starter / lead / moving."""
    if speeds.max() < 0.5:
        return "parked"
    if speeds[n - 1] < 0.5 and speeds[n:].max() > 1.0:
        return "starter"
    return "lead" if lead else "moving"


def car_kernel(fp):
    m = fp > 0.1
    r, c = np.nonzero(m)
    return m[r.min():r.max() + 1, c.min():c.max() + 1].astype(np.uint8)


def step_scores(preds, fp, region, m_per_px, miss_frac=0.2):
    """preds (K, H, W) sample pictures at one step; fp the car's true footprint; region its association region.
    -> dict of per-sample arrays and per-step numbers (centres in metres)."""
    kern = car_kernel(fp)
    box_area = float(kern.sum())
    mtrue = fp > 0.1
    area = max(float(fp[mtrue].sum()), 1e-6)
    tc, vt = centroid_var(fp * mtrue)
    out = dict(C=[], Q=[], Vw=[], kept=[], centre=[], missing=[])
    for y in preds:
        bs, ctr = fit_box(y, kern, region)
        inreg = float((y * region).sum())
        _, vw = centroid_var(y * region)
        out["C"].append(bs / box_area)
        out["Q"].append(bs / (inreg + 1e-6))
        out["Vw"].append(vw * m_per_px ** 2)
        out["kept"].append(float(y[mtrue].sum() / area))
        out["centre"].append((ctr[0] * m_per_px, ctr[1] * m_per_px))
        out["missing"].append(inreg < miss_frac * area)
    out = {k: np.asarray(v) for k, v in out.items()}
    out["truth"] = np.array(tc) * m_per_px
    out["Vt"] = vt * m_per_px ** 2
    return out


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
    p.add_argument("--assoc_m", type=float, default=8.0, help="association region: within this many m of the car")
    p.add_argument("--min_area", type=float, default=4.0)
    p.add_argument("--sample_every", type=int, default=1,
                   help="draw a prior sample only every N steps and use the prior mean in between (1 = every step)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    mpp = rc.m_per_px
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), min(a.n_windows, len(ds)), replace=False))
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=ds, rec_ids=split), a.cache, a.data_dir)
    r = int(round(a.assoc_m / mpp))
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
        pose = lambda j, t_: tuple(win[j].loc[t_, ["x", "y", "heading", "length", "width"]])
        fps, regions = [], []
        for t in range(T):
            j = n + t
            fp = render_poses([pose(j, tid)], st[j], rc)
            others = render_poses([pose(j, o) for o in win[j].index if o != tid], st[j], rc)
            reg = (cv2.dilate((fp > 0.1).astype(np.uint8), kernel) > 0) & ~(others > 0.1)
            fps.append(fp); regions.append(reg | (fp > 0.1))
        path = np.array([pose(j, tid)[:2] if tid in win[j].index else (np.nan, np.nan) for j in range(n + T)])
        sp = np.nan_to_num(np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)] / cfg.data.dt)
        sp[0] = sp[1] if len(sp) > 1 else 0.0
        jobs.append((int(i), np.stack(fps), np.stack(regions), car_kind(sp, cars[ti]["lead"], n)))
    print(f"{len(idx)} {a.split} windows | {len(jobs)} target cars | K = {a.k} prior samples | association region "
          f"{a.assoc_m:.0f} m" + (f" | prior sampled every {a.sample_every} steps, mean in between"
                                   if a.sample_every > 1 else ""))

    per = {t: [] for t in range(T)}                          # per step: list of per-car dicts
    traj = []                                                # per car: (minADE, ES_traj)
    with torch.no_grad():
        for j in range(0, len(jobs), a.batch):
            chunk = jobs[j:j + a.batch]
            items = [ds[w] for w, _, _, _ in chunk]
            b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
            torch.manual_seed(a.seed + j)
            src = lambda s_: "prior" if s_ % a.sample_every == 0 else "pmean"
            samples = torch.stack([scheduled_rollout(m, b, n, T, src) for _ in range(a.k)], 1)
            pmean = scheduled_rollout(m, b, n, T, lambda s_: "pmean")
            post = scheduled_rollout(m, b, n, T, lambda s_: "post")
            samples, pmean, post = (x.clamp(0, 1).cpu().numpy() for x in (samples, pmean, post))
            for bi, (win_id, fps, regs, kind) in enumerate(chunk):
                cents, truths = [], []
                for t in range(T):
                    sc = step_scores(samples[bi, :, t], fps[t], regs[t], mpp)
                    pm = step_scores(pmean[bi, t][None], fps[t], regs[t], mpp)
                    av = step_scores(samples[bi, :, t].mean(0)[None], fps[t], regs[t], mpp)
                    po = step_scores(post[bi, t][None], fps[t], regs[t], mpp)
                    c = sc["centre"]
                    vb = float(((c - c.mean(0)) ** 2).sum(1).mean())
                    vw = float(sc["Vw"].mean())
                    per[t].append(dict(
                        window=win_id, kind=kind, C=sc["C"].mean(), C_pmean=pm["C"][0], C_post=po["C"][0], dC=sc["C"].mean() - av["C"][0],
                        Q=sc["Q"].mean(),
                        Vb=vb, Vw=vw, Vt=sc["Vt"], rho=vb / (vb + vw + 1e-9),
                        kept=sc["kept"].mean(), kept_pmean=pm["kept"][0], kept_post=po["kept"][0],
                        **{f"oracle{k}": expected_max(sc["kept"], k) for k in ORACLE_K if k <= a.k},
                        minFDE=float(np.linalg.norm(c - sc["truth"], axis=1).min()),
                        ES=energy_score(c, sc["truth"]), missing=float(sc["missing"].mean())))
                    cents.append(c); truths.append(sc["truth"])
                C = np.stack(cents, 1)                       # (K, T, 2)
                tr = np.stack(truths)                        # (T, 2)
                ade = np.linalg.norm(C - tr, axis=2).mean(1)
                traj.append((float(ade.min()), energy_score(C.reshape(len(C), -1), tr.reshape(-1))))
    name = f"{os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))}/{os.path.basename(a.ckpt)}"
    rows = []
    for t in range(T):
        d = pd.DataFrame(per[t]).drop(columns=["kind", "window"]).mean().to_dict()
        rows.append(dict(step=t + 1, time_s=round((t + 1) * cfg.data.dt, 2), n=len(per[t]), **d))
    df = pd.DataFrame(rows)
    ok = [k for k in ORACLE_K if k <= a.k]
    print(f"\n{name}: {len(jobs)} target cars")
    print("commitment (C: best car-sized box fill; Q: share of the region's occupancy in that box) and diversity (m^2)")
    print(f"{'time':>5s} {'C samp':>7s} {'C pmean':>8s} {'C post':>7s} {'dC':>6s} {'Q samp':>7s} {'Vb':>6s} {'Vw':>6s} "
          f"{'Vt':>5s} {'rho':>5s} {'rho_agg':>8s} {'rho_adj':>8s} {'missing':>8s}")
    for _, r_ in df[df.step.isin(REPORT)].iterrows():
        agg = r_.Vb / (r_.Vb + r_.Vw + 1e-9)
        adj = r_.Vb / (r_.Vb + max(0.0, r_.Vw - r_.Vt) + 1e-9)
        print(f"{r_.time_s:4.1f}s {r_.C:7.2f} {r_.C_pmean:8.2f} {r_.C_post:7.2f} {r_.dC:6.3f} {r_.Q:7.2f} {r_.Vb:6.1f} "
              f"{r_.Vw:6.1f} {r_.Vt:5.1f} {r_.rho:5.2f} {agg:8.2f} {adj:8.2f} {r_.missing:8.2f}")
    print("accuracy (kept on the exact footprint; oracle = best of k samples) and calibration (m)")
    print(f"{'time':>5s} {'pmean':>6s} {'samp':>6s} " + " ".join(f"{'best' + str(k):>6s}" for k in ok) +
          f" {'post':>6s} {'minFDE':>7s} {'ES':>6s}")
    for _, r_ in df[df.step.isin(REPORT)].iterrows():
        print(f"{r_.time_s:4.1f}s {r_.kept_pmean:6.2f} {r_.kept:6.2f} " +
              " ".join(f"{r_[f'oracle{k}']:6.2f}" for k in ok) + f" {r_.kept_post:6.2f} {r_.minFDE:7.2f} {r_.ES:6.2f}")
    last = pd.DataFrame(per[T - 1])
    print(f"by kind of car at {T * cfg.data.dt:.0f} s:")
    print(f"{'kind':>8s} {'n':>4s} {'C samp':>7s} {'C post':>7s} {'dC':>6s} {'Vb':>6s} {'Vw-Vt':>6s} {'rho_adj':>8s} "
          f"{'samp':>6s} " + " ".join(f"{'best' + str(k):>6s}" for k in ok) + f" {'minFDE':>7s}")
    for kind, g in last.groupby("kind"):
        mg = g.drop(columns=["kind", "window"]).mean()
        ex = max(0.0, mg.Vw - mg.Vt)
        print(f"{kind:>8s} {len(g):4d} {mg.C:7.2f} {mg.C_post:7.2f} {mg.dC:6.3f} {mg.Vb:6.1f} {ex:6.1f} "
              f"{mg.Vb / (mg.Vb + ex + 1e-9):8.2f} {mg.kept:6.2f} " + " ".join(f"{mg[f'oracle{k}']:6.2f}" for k in ok)
              + f" {mg.minFDE:7.2f}")
    ta = np.array(traj)
    print(f"whole 4 s trajectory: minADE {ta[:, 0].mean():.2f} m, trajectory energy score {ta[:, 1].mean():.2f} m "
          f"(box centres, one sample for all steps)")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "commit_probe.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.assign(minADE=ta[:, 0].mean(), ES_traj=ta[:, 1].mean()).to_csv(out, index=False)
    cars_out = out[:-4] + "_cars.csv" if out.endswith(".csv") else out + "_cars.csv"
    last.assign(minADE=ta[:, 0], ES_traj=ta[:, 1]).to_csv(cars_out, index=False)
    print(f"wrote {out} and {cars_out} (one row per car at {T * cfg.data.dt:.0f} s, keyed by window: pair models on it)")


if __name__ == "__main__":
    main()
