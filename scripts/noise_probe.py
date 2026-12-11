"""Where does the prior's noise go, and does each kind of car want more or less of it? (no training)

    python scripts/noise_probe.py --cache ../round_cache --data_dir ../round_data --ckpt runs/ab_inv4_01/last.pt

Same targets as commit_probe.py (a car in every warm-up frame and in view for all 4 s), split by kind: parked
(< 0.5 m/s throughout) / starter (stopped at the end of the warm-up, then moves) / lead / moving. Three checks:
  A  sigma     prior sigma (exp(logvar/2), mean over z channels; also the 10th / 90th percentile over channels) in the
               latent cell under the car, along a prior rollout (alpha = 1), at 0 / 1 / 2 / 3 / 4 s; next to it the
               posterior's sigma at the SAME state (so the two heads see identical conditioning)
  B  1-step    from that rollout's state at 0 / 1 / 2 / 3 s, draw --m prior samples, take ONE step each, and measure the
               variance (m^2) of where the car-sized box lands: how strongly the transition turns latent noise into
               motion right away (versus what accumulates over a rollout)
  C  scaling   z = mu + alpha * sigma * eps for alpha in --alphas, the same eps for every alpha (alpha = 0 is the prior
               mean); for each kind at 4 s: commitment C, between-sample spread Vb, within-sample excess Vw - Vt, kept
               per sample, best of K, energy score of box centres
Reading: parked cars improving as alpha falls while starters improve as it rises -> context-dependent noise would
help, and a better-calibrated prior (same parameterisation) is the fix; sigma A similar across kinds but 1-step
spread B different -> the transition, not the prior, modulates the noise.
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
SIG_STEPS = (0, 5, 10, 15, 20)                         # rollout steps at which sigma is read (0 = after the warm-up)
ONE_STEP = (0, 5, 10, 15)


@torch.no_grad()
def alpha_rollout(m, b, n, T, eps, alpha, keep_states=False):
    """Prior rollout with z = mu + alpha * sigma * eps[k]. eps: list of T tensors shaped like z.
    -> greens (B, T, 64, 64), and (if keep_states) the states before each step (T+1 entries) and prior/post logvars."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    e = m.encode(imgs[:, :n + T])
    h, _ = m.warmup(e[:, :n], act, spd)
    prev = imgs[:, n - 1, GREEN:GREEN + 1]
    out, hs, lvp, lvq = [], [h], [], []
    for k in range(T):
        i = n - 1 + k
        mu, lv = m.prior_params(h)
        if keep_states:
            lvp.append(lv); lvq.append(m.post_params(h, e[:, i + 1])[1])
        z = mu + alpha * (0.5 * lv).exp() * eps[k]
        h, g = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
        out.append(g); prev = g
        if keep_states:
            hs.append(h)
    if keep_states:
        mu, lv = m.prior_params(h)                          # the state after the last step, for sigma at 4 s
        lvp.append(lv); lvq.append(torch.full_like(lv, float("nan")))    # no next frame after the last step
    g = torch.stack(out, 1)[:, :, 0].float().clamp(0, 1)
    return (g, hs, lvp, lvq) if keep_states else g


def sigma_at(lv, cell):
    """lv (C, 8, 8) logvar at one state; cell (row, col). -> (mean, p10, p90) of sigma over channels in that cell."""
    s = np.exp(0.5 * np.asarray(lv)[:, cell[0], cell[1]])
    return float(s.mean()), float(np.percentile(s, 10)), float(np.percentile(s, 90))


def main():
    from commit_probe import car_kind, energy_score, expected_max, step_scores
    from ladder import render_poses, window_geometry
    from leakage import WindowTracks
    from removal_probe import cell_of, pick_target
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n_windows", type=int, default=500)
    p.add_argument("--k", type=int, default=8, help="prior samples per window for the scaling check")
    p.add_argument("--m", type=int, default=8, help="one-step samples per state")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 1.5])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assoc_m", type=float, default=8.0)
    p.add_argument("--min_area", type=float, default=4.0)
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
    if m.cfg.deterministic or m.cfg.z_seq or m.cfg.z_global or m.cfg.reencode:
        raise SystemExit("noise probe: stochastic per-cell latent models only")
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
            regions.append(((cv2.dilate((fp > 0.1).astype(np.uint8), kernel) > 0) & ~(others > 0.1)) | (fp > 0.1))
            fps.append(fp)
        cells = [cell_of(render_poses([pose(n - 1, tid)], st[n - 1], rc))] + [cell_of(f) for f in fps]
        path = np.array([pose(j, tid)[:2] if tid in win[j].index else (np.nan, np.nan) for j in range(n + T)])
        sp = np.nan_to_num(np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)] / cfg.data.dt)
        sp[0] = sp[1]
        jobs.append((int(i), np.stack(fps), np.stack(regions), cells, car_kind(sp, cars[ti]["lead"], n)))
    counts = pd.Series([j[-1] for j in jobs]).value_counts().to_dict()
    print(f"{len(idx)} {a.split} windows | {len(jobs)} target cars {counts} | K = {a.k}, alphas {a.alphas}")

    sig, one, scal = [], [], []
    for j in range(0, len(jobs), a.batch):
        chunk = jobs[j:j + a.batch]
        items = [ds[w] for w, _, _, _, _ in chunk]
        b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
        B = len(chunk)
        g = torch.Generator(device="cpu").manual_seed(a.seed + j)
        zshape = m.prior_params(m.warmup(m.encode(b["images"][:, :n]), b["actions"], b["speed"])[0])[0].shape
        eps = [[torch.randn(zshape, generator=g).to(dev) for _ in range(T)] for _ in range(a.k)]
        # A + B: one alpha = 1 rollout with states and both heads' logvars
        g1, hs, lvp, lvq = alpha_rollout(m, b, n, T, eps[0], 1.0, keep_states=True)
        lvp = [x.cpu().numpy() for x in lvp]; lvq = [x.cpu().numpy() for x in lvq]
        with torch.no_grad():
            for s0 in ONE_STEP:
                h = hs[s0]
                i = n - 1 + s0
                mu, lv = m.prior_params(h)
                prev_img = (b["images"][:, n - 1, GREEN:GREEN + 1] if s0 == 0 else
                            g1[:, s0 - 1][:, None].to(b["images"].dtype))   # the rollout's previous picture
                ones = []
                for _ in range(a.m):
                    z = mu + (0.5 * lv).exp() * torch.randn(mu.shape, generator=g).to(dev)
                    _, gg = m.rollout_step(h, z, b["actions"][:, i], b["speed"][:, i], None, prev_img)
                    ones.append(gg[:, 0].float().clamp(0, 1).cpu().numpy())
                ones = np.stack(ones, 1)                                # (B, m, 64, 64)
                for bi, (_, fps, regs, cells, kind) in enumerate(chunk):
                    sc = step_scores(ones[bi], fps[s0], regs[s0], mpp)
                    c = sc["centre"]
                    one.append(dict(kind=kind, step=s0, var=float(((c - c.mean(0)) ** 2).sum(1).mean())))
        for bi, (_, fps, regs, cells, kind) in enumerate(chunk):
            for s0 in SIG_STEPS:
                if cells[s0] is None:
                    continue
                pm, p10, p90 = sigma_at(lvp[s0][bi], cells[s0])
                qm = sigma_at(lvq[s0][bi], cells[s0])[0] if s0 < T else float("nan")
                sig.append(dict(kind=kind, step=s0, prior=pm, p10=p10, p90=p90, post=qm))
        # C: noise scaling, same eps for every alpha
        for al in a.alphas:
            reps = 1 if al == 0 else a.k
            preds = np.stack([alpha_rollout(m, b, n, T, eps[k], al).cpu().numpy() for k in range(reps)], 1)
            for bi, (_, fps, regs, cells, kind) in enumerate(chunk):
                sc = step_scores(preds[bi, :, T - 1], fps[T - 1], regs[T - 1], mpp)
                c = sc["centre"]
                scal.append(dict(kind=kind, alpha=al, C=sc["C"].mean(), Vb=float(((c - c.mean(0)) ** 2).sum(1).mean()),
                                 excess=max(0.0, float(sc["Vw"].mean()) - sc["Vt"]), kept=sc["kept"].mean(),
                                 best=expected_max(sc["kept"], reps), ES=energy_score(c, sc["truth"])))
    S, O, Cd = pd.DataFrame(sig), pd.DataFrame(one), pd.DataFrame(scal)
    name = f"{os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))}/{os.path.basename(a.ckpt)}"
    print(f"\n{name}")
    print("A  sigma in the car's latent cell along a prior rollout: prior mean [p10, p90 over channels] | posterior "
          "(same state)")
    for kind in KINDS:
        g_ = S[S.kind == kind]
        if g_.empty:
            continue
        cells_ = []
        for s0 in SIG_STEPS:
            x = g_[g_.step == s0]
            post = f"{x.post.mean():.2f}" if x.post.notna().any() else "  - "
            cells_.append(f"{s0 * cfg.data.dt:.0f}s {x.prior.mean():.2f} [{x.p10.mean():.2f},{x.p90.mean():.2f}] | {post}")
        print(f"  {kind:>8s} (n {g_[g_.step == 0].shape[0]:3d}):  " + "   ".join(cells_))
    print("B  one step of prior noise from the rollout's state: variance of the car box centre (m^2)")
    print("  " + f"{'kind':>8s} " + " ".join(f"{s0 * cfg.data.dt:>5.0f}s" for s0 in ONE_STEP))
    for kind in KINDS:
        g_ = O[O.kind == kind]
        if not g_.empty:
            print("  " + f"{kind:>8s} " + " ".join(f"{g_[g_.step == s0]['var'].mean():6.2f}" for s0 in ONE_STEP))
    print(f"C  noise scaling at {T * cfg.data.dt:.0f} s (alpha 0 = prior mean): C / Vb / excess / kept / best of K / ES")
    for kind in KINDS:
        g_ = Cd[Cd.kind == kind]
        if g_.empty:
            continue
        print(f"  {kind}")
        for al in a.alphas:
            x = g_[g_.alpha == al].mean(numeric_only=True)
            print(f"    alpha {al:4.2f}:  C {x.C:.2f}  Vb {x.Vb:5.1f}  excess {x.excess:5.1f}  kept {x.kept:.2f}  "
                  f"best {x.best:.2f}  ES {x.ES:.2f}")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "noise_probe.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pd.concat([S.assign(part="sigma"), O.assign(part="one_step"), Cd.assign(part="scaling")]).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
