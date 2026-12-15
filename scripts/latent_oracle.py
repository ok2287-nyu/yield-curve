"""Oracle latents: can the FROZEN transition carry observed cars precisely if it is given the right z? (no training)

    python scripts/latent_oracle.py --cache ../round_cache --data_dir ../round_data --ckpt runs/ab_inv4_01/last.pt

For each window, every network is frozen and only the latent sequence is optimised against the TRUE future (this
uses the future, so it is a capacity test, not a forecasting method). z is parameterised around the prior:
    z_t = mu(h_t) + sigma(h_t) * u_t,   loss = mean squared error of the green frames + lam * mean_t ||u_t||^2
with mu, sigma recomputed along the current rollout; u starts at 0 (= the prior-mean rollout). Which u are free:
    first   only u_1 (one latent at the start, then prior means)
    second  u at the first step of every second (steps 1, 6, 11, 16)
    all     all 20 u
Scored on the same targets and kinds as commit_probe.py (parked / starter / lead / moving), at 1 / 2 / 4 s:
kept on the exact true footprint and commitment C (best car-sized box fill), for the prior mean (u = 0) and each
variant, plus how far the optimised latents are from the prior: mean |u| over the free steps (|u| ~ 1 is an
ordinary prior sample; much larger = outside the prior's support).
Reading: parked kept recovering toward the deterministic model's 0.86 with |u| ~ 1 -> the transition can carry them
with in-support latents, so the prior's mean is the problem (E1-mu); recovery only with very large |u| -> the prior's
support is wrong; recovery only with "all" -> the latent works as a per-step observation correction; no recovery
-> the transition / representation is the bottleneck.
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
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel

KINDS = ("parked", "starter", "lead", "moving")
REPORT = (5, 10, 20)


def free_steps(variant, T):
    if variant == "first":
        return [0]
    if variant == "second":
        return list(range(0, T, 5))
    if variant == "all":
        return list(range(T))
    raise ValueError(variant)


def rollout_u(m, b, n, T, u, free):
    """Differentiable rollout with z_t = mu(h_t) + sigma(h_t) * u_t for t in `free`, else z_t = mu(h_t).
    u: (T, *zshape) tensor (only rows in `free` matter). -> greens (B, T, 64, 64)."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    with torch.no_grad():
        e = m.encode(imgs[:, :n])
        h0, _ = m.warmup(e, act, spd)
    h, prev, out = h0, imgs[:, n - 1, GREEN:GREEN + 1], []
    fs = set(free)
    for k in range(T):
        i = n - 1 + k
        mu, lv = m.prior_params(h)
        z = mu + (0.5 * lv).exp() * u[k] if k in fs else mu
        h, g = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
        out.append(g); prev = g
    return torch.stack(out, 1)[:, :, 0].float()


def fit_u(m, b, n, T, free, iters, lr, lam):
    """Optimise the normalised latents u against the true future (whole frame). -> (u (T, B, *zshape) detached, with
    the rows outside `free` set to 0, i.e. the prior mean; greens after optimisation (B, T, 64, 64), clamped)."""
    truth = b["images"][:, n:n + T, GREEN].float()
    with torch.no_grad():
        zs = m.prior_params(m.warmup(m.encode(b["images"][:, :n]), b["actions"], b["speed"])[0])[0].shape
    u = torch.zeros((T,) + tuple(zs), device=truth.device, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(iters):
        g = rollout_u(m, b, n, T, u, free)
        rec = ((g - truth) ** 2).mean()
        reg = (u[free] ** 2).flatten(2).mean(2).mean()            # per-step mean square, averaged
        loss = rec + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        g = rollout_u(m, b, n, T, u, free).clamp(0, 1)
        keep = torch.zeros(T, dtype=torch.bool, device=u.device)
        keep[free] = True
        u = torch.where(keep.view(-1, *([1] * (u.dim() - 1))), u, torch.zeros_like(u)).detach()
    return u, g


def optimise(m, b, n, T, free, iters, lr, lam):
    """-> (greens after optimisation (B, T, 64, 64), mean |u| over free steps per window (B,))."""
    u, g = fit_u(m, b, n, T, free, iters, lr, lam)
    return g, u[free].abs().flatten(2).mean(2).mean(0)


def target_jobs(ds, idx, split, cfg, cache, data_dir, assoc_m=8.0, min_area=4.0):
    """For each window with a target car (removal_probe.pick_target): (window, true footprints (T, 64, 64),
    association regions (T, 64, 64) bool, kind). Shared with ts_diag.py."""
    from commit_probe import car_kind
    from ladder import render_poses, window_geometry
    from leakage import WindowTracks
    from removal_probe import pick_target
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=ds, rec_ids=split), cache, data_dir)
    r = int(round(assoc_m / rc.m_per_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    jobs = []
    for i in idx:
        win, st = tracks.window(int(i))
        _, cars = window_geometry(win, st, cfg, None, tol=0, dilate=0)
        present = set.intersection(*[set(win[j].index) for j in range(n)])
        ti = pick_target(cars, present, min_area)
        if ti is None:
            continue
        tid = cars[ti]["id"]
        pose = lambda j, t_: tuple(win[j].loc[t_, ["x", "y", "heading", "length", "width"]])
        fps, regions = [], []
        for t in range(T):
            j = n + t
            fp = render_poses([pose(j, tid)], st[j], rc)
            others = render_poses([pose(j, o) for o in win[j].index if o != tid], st[j], rc)
            regions.append(((cv2.dilate((fp > 0.1).astype(np.uint8), kernel) > 0) & ~(others > 0.1)) | (fp > 0.1))
            fps.append(fp)
        path = np.array([pose(j, tid)[:2] if tid in win[j].index else (np.nan, np.nan) for j in range(n + T)])
        sp = np.nan_to_num(np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)] / cfg.data.dt)
        sp[0] = sp[1]
        jobs.append((int(i), np.stack(fps), np.stack(regions), car_kind(sp, cars[ti]["lead"], n)))
    return jobs


def main():
    from commit_probe import step_scores
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n_windows", type=int, default=300)
    p.add_argument("--variants", nargs="+", default=["first", "second", "all"])
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1e-3, help="weight of the prior-distance penalty on u")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assoc_m", type=float, default=8.0)
    p.add_argument("--min_area", type=float, default=4.0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    if m.cfg.deterministic or m.cfg.z_seq or m.cfg.z_global or m.cfg.reencode:
        raise SystemExit("latent oracle: stochastic per-cell latent models only")
    for q in m.parameters():
        q.requires_grad_(False)
    ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), min(a.n_windows, len(ds)), replace=False))
    jobs = target_jobs(ds, idx, split, cfg, a.cache, a.data_dir, a.assoc_m, a.min_area)
    counts = pd.Series([j[-1] for j in jobs]).value_counts().to_dict()
    print(f"{len(idx)} {a.split} windows | {len(jobs)} target cars {counts} | {a.iters} Adam steps, lr {a.lr}, "
          f"lam {a.lam}")

    rows = []
    for j in range(0, len(jobs), a.batch):
        chunk = jobs[j:j + a.batch]
        items = [ds[w] for w, _, _, _ in chunk]
        b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
        res = {}
        with torch.no_grad():
            res["prior_mean"] = (rollout_u(m, b, n, T, torch.zeros(1, device=dev), []).clamp(0, 1), None)
        for v in a.variants:
            res[v] = optimise(m, b, n, T, free_steps(v, T), a.iters, a.lr, a.lam)
        for name, (g, mag) in res.items():
            g = g.detach().cpu().numpy()
            for bi, (_, fps, regs, kind) in enumerate(chunk):
                for t in REPORT:
                    sc = step_scores(g[bi, t - 1][None], fps[t - 1], regs[t - 1], cfg.render.m_per_px)
                    rows.append(dict(variant=name, kind=kind, step=t, kept=float(sc["kept"][0]), C=float(sc["C"][0]),
                                     u=float(mag[bi]) if mag is not None else 0.0))
        print(f"  {min(j + a.batch, len(jobs))}/{len(jobs)} targets")
    d = pd.DataFrame(rows)
    name = f"{os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))}/{os.path.basename(a.ckpt)}"
    variants = ["prior_mean"] + list(a.variants)
    print(f"\n{name}: kept on the exact footprint / commitment C at 1 / 2 / 4 s; |u| = mean |u| over free steps")
    for kind in KINDS + ("all",):
        g_ = d if kind == "all" else d[d.kind == kind]
        if g_.empty:
            continue
        print(f"  {kind} (n {g_[(g_.variant == 'prior_mean') & (g_.step == REPORT[0])].shape[0]})")
        for v in variants:
            x = g_[g_.variant == v]
            cells = "  ".join(f"{x[x.step == t].kept.mean():.2f}/{x[x.step == t].C.mean():.2f}" for t in REPORT)
            print(f"    {v:>10s}: {cells}   |u| {x.u.mean():.2f}")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "latent_oracle.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    d.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
