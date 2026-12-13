"""Why did the prior narrow? Decompose the KL-optimal prior variance into posterior variance and mean mismatch.

    python scripts/kl_decomp.py --cache ../round_cache --data_dir ../round_data \
        --ckpt runs/ab_inv4_01/last.pt runs/ab_inv4_ol20/last.pt runs/ab_inv4_ol20b4/last.pt

For a diagonal Gaussian prior p = N(mu_p, sigma_p^2) trained only by KL(q || p), the optimal prior variance per latent
element given the state h is
    sigma_p^2*(h) = E[sigma_q^2 | h] + E[(mu_q - mu_p)^2 | h]          ( = A + B )
and, if mu_p is also optimal, B = Var(mu_q | h) (law of total variance). For every element (z channel x 8 x 8 cell) we
evaluate p and q on the SAME state h, along two kinds of rollout of each checkpoint (q always reads the true next
frame; it is defined for any h):
    post   z drawn from the posterior (the states the model is trained on)
    prior  z drawn from the prior (the states the planner uses)
and report, per stratum (cells occupied in the true next frame / background / the target car's cells by kind) and
horizon (0.2 / 1 / 2 / 4 s and all steps):
    A = mean sigma_q^2,  B = mean (mu_q - mu_p)^2,  A+B,  S = mean sigma_p^2 (arithmetic variances, per element,
    never exp of an averaged log-variance),  B/(A+B),  R = mean((sigma_q^2 + (mu_q - mu_p)^2) / sigma_p^2) (1 at the
    KL optimum),  KL per element.
Control for prior-head fitting error: B mixes Var(mu_q | h) with the prior's own error (E[mu_q | h] - mu_p)^2. A
small conv probe is fitted to predict mu_q from h on the first half of the windows (both rollout kinds) and scored on
the other half: Bprobe = mean (mu_q - probe(h))^2 is an approximate upper bound on Var(mu_q | h) (probe-capacity
dependent). B >> Bprobe: the prior is mis-predicting posterior means; B ~ Bprobe: the mismatch is irreducible spread.
Do not compare latent channels across checkpoints; compare the decomposition. Numbers only.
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
import torch.nn as nn
import torch.nn.functional as F

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel

SOURCES = ("post", "prior")
REPORT = (1, 5, 10, 20)
KINDS = ("parked", "starter", "lead", "moving")


def element_stats(mu_q, lv_q, mu_p, lv_p):
    """Per-element maps (B, z_ch, 8, 8), fp32: A = sigma_q^2, Bm = (mu_q - mu_p)^2, S = sigma_p^2, R, KL."""
    mu_q, lv_q, mu_p, lv_p = (t.float() for t in (mu_q, lv_q, mu_p, lv_p))
    A, Bm, S = lv_q.exp(), (mu_q - mu_p) ** 2, lv_p.exp()
    return dict(A=A, B=Bm, S=S, R=(A + Bm) / S, KL=0.5 * (lv_p - lv_q + (A + Bm) / S - 1))


@torch.no_grad()
def rollout_stats(m, b, n, T, source):
    """One rollout of kind `source`; at every step, p and q on the same state.
    -> (dict of per-cell channel-means (B, T, 8, 8) for A, B, S, R, KL;  states h (B, T, C, 8, 8);  mu_q (B, T, z_ch, 8, 8))."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    e = m.encode(imgs[:, :n + T])
    h, _ = m.warmup(e[:, :n], act, spd)
    prev = imgs[:, n - 1, GREEN:GREEN + 1]
    maps, hs, mqs = {k: [] for k in ("A", "B", "S", "R", "KL")}, [], []
    for k in range(T):
        i = n - 1 + k
        mu_p, lv_p = m.prior_params(h)
        mu_q, lv_q = m.post_params(h, e[:, i + 1])
        st = element_stats(mu_q, lv_q, mu_p, lv_p)
        for key in maps:
            maps[key].append(st[key].mean(1))                          # channel mean -> (B, 8, 8)
        hs.append(h); mqs.append(mu_q)
        z = m._sample(mu_q, lv_q) if source == "post" else m.prior_sample(h, torch.randn_like(mu_p))
        h, prev = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
    return {k: torch.stack(v, 1) for k, v in maps.items()}, torch.stack(hs, 1), torch.stack(mqs, 1)


def occupied_cells(imgs, n, T, thresh=0.1):
    """True next-frame occupancy per latent cell: (B, T, 8, 8) bool (any green pixel of the 8x8 block > thresh)."""
    g = imgs[:, n:n + T, GREEN].float()
    B = g.shape[0]
    return F.max_pool2d(g.reshape(B * T, 1, *g.shape[-2:]), g.shape[-1] // 8).reshape(B, T, 8, 8) > thresh


class MuProbe(nn.Module):
    """h (C, 8, 8) -> mu_q (z_ch, 8, 8): two 3x3 convs and a 1x1 readout."""

    def __init__(self, c_in, z_ch, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c_in, hidden, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, z_ch, 1))

    def forward(self, h):
        return self.net(h)


def fit_probe(H, MQ, epochs, seed, batch=256, lr=1e-3):
    """Least-squares conv probe mu_q ~ probe(h) on stacked states (N, C, 8, 8) float16 -> trained probe (eval)."""
    torch.manual_seed(seed)
    p = MuProbe(H.shape[1], MQ.shape[1])
    opt = torch.optim.Adam(p.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(H), generator=g).split(batch):
            loss = ((p(H[idx].float()) - MQ[idx].float()) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return p.eval()


def target_cells(ds, idx, cfg, data_dir, cache, split, n, T):
    """For each window: (64x64 footprints of the target car per step -> (T, 8, 8) cell mask, kind) or None."""
    from commit_probe import car_kind
    from ladder import render_poses, window_geometry
    from leakage import WindowTracks
    from removal_probe import pick_target
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=ds, rec_ids=split), cache, data_dir)
    out = {}
    for i in idx:
        win, st = tracks.window(int(i))
        _, cars = window_geometry(win, st, cfg, None, tol=0, dilate=0)
        present = set.intersection(*[set(win[j].index) for j in range(n)])
        ti = pick_target(cars, present, 4.0)
        if ti is None:
            continue
        tid = cars[ti]["id"]
        pose = lambda j: tuple(win[j].loc[tid, ["x", "y", "heading", "length", "width"]])
        fps = np.stack([render_poses([pose(n + t)], st[n + t], cfg.render) if tid in win[n + t].index
                        else np.zeros((cfg.render.size,) * 2, np.float32) for t in range(T)])
        cells = F.max_pool2d(torch.from_numpy(fps)[:, None], fps.shape[-1] // 8)[:, 0] > 0.1
        path = np.array([pose(j)[:2] if tid in win[j].index else (np.nan, np.nan) for j in range(n + T)])
        sp = np.nan_to_num(np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)] / cfg.data.dt)
        sp[0] = sp[1]
        out[int(i)] = (cells, car_kind(sp, cars[ti]["lead"], n))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", default=None, help="raw rounD (for the target-car-by-kind strata); optional")
    p.add_argument("--ckpt", nargs="+", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n_windows", type=int, default=400)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--probe_epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/encoder_eval/kl_decomp/kl_decomp.csv")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    n, T = cfg.data.n_cond, cfg.data.n_pred
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    rows = []
    for ck in a.ckpt:
        torch.manual_seed(a.seed)
        s = torch.load(ck, map_location=dev)
        m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
        m.load_state_dict(s["model"])
        if m.cfg.deterministic or m.cfg.z_seq or m.cfg.z_global or m.cfg.reencode or m.dprior is not None:
            raise SystemExit(f"{ck}: Gaussian per-cell latent models only")
        ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
        idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), min(a.n_windows, len(ds)), replace=False))
        tgt = target_cells(ds, idx, cfg, a.data_dir, a.cache, split, n, T) if a.data_dir else {}
        half = len(idx) // 2
        H = {src: [] for src in SOURCES}; MQ = {src: [] for src in SOURCES}; per = []
        for j in range(0, len(idx), a.batch):
            w = idx[j:j + a.batch]
            items = [ds[int(i)] for i in w]
            b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
            occ = occupied_cells(b["images"], n, T)
            for src in SOURCES:
                maps, hs, mqs = rollout_stats(m, b, n, T, src)
                H[src].append(hs.half().cpu()); MQ[src].append(mqs.half().cpu())
                per.append((src, w, {k: v.cpu() for k, v in maps.items()}, occ.cpu()))
            print(f"  {os.path.basename(os.path.dirname(ck))}: {min(j + a.batch, len(idx))}/{len(idx)} windows")
        # probe on the first half's states (both rollout kinds), scored per element on the second half
        Hc = {src: torch.cat(H[src]) for src in SOURCES}; Mc = {src: torch.cat(MQ[src]) for src in SOURCES}
        flat = lambda x, sl: x[sl].flatten(0, 1)
        probe = fit_probe(torch.cat([flat(Hc[s_], slice(0, half)) for s_ in SOURCES]),
                          torch.cat([flat(Mc[s_], slice(0, half)) for s_ in SOURCES]), a.probe_epochs, a.seed)
        bprobe = {}
        with torch.no_grad():
            for src in SOURCES:
                hh, mm = Hc[src][half:], Mc[src][half:]
                pred = torch.cat([probe(x.float()) for x in hh.flatten(0, 1).split(512)]).view(mm.shape)
                bprobe[src] = ((pred - mm.float()) ** 2).mean(2)          # (N-half, T, 8, 8)
        start = {}
        for src, w, maps, occ in per:
            off = start.get(src, 0); start[src] = off + len(w)
            for bi, wi in enumerate(w):
                gi = off + bi
                strata = {"occupied": occ[bi], "background": ~occ[bi]}
                if int(wi) in tgt:
                    cells, kind = tgt[int(wi)]
                    strata[f"car:{kind}"] = cells
                for name, mask in strata.items():
                    for t in range(T):
                        mk = mask[t]
                        c = int(mk.sum())
                        if c == 0:
                            continue
                        r = dict(ckpt=ck, source=src, stratum=name, step=t + 1, cnt=c,
                                 **{k: float(maps[k][bi, t][mk].sum()) for k in maps})
                        if gi >= half:
                            r["Bprobe"] = float(bprobe[src][gi - half, t][mk].sum()); r["cnt_probe"] = c
                        else:
                            r["Bprobe"] = 0.0; r["cnt_probe"] = 0
                        rows.append(r)
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    d.to_csv(a.out, index=False)
    print("\nper latent element, channel-averaged; A = E[sigma_q^2], B = E[(mu_q - mu_p)^2], S = E[sigma_p^2] "
          "(arithmetic), R = E[(A+B)/S] (1 at the KL optimum), Bprobe = held-out probe residual (~Var(mu_q|h))")
    strata = ["occupied", "background"] + [f"car:{k}" for k in KINDS]
    for ck in a.ckpt:
        dd = d[d.ckpt == ck]
        print(f"\n{os.path.basename(os.path.dirname(ck))}/{os.path.basename(ck)}")
        print(f"  {'states':>6s} {'stratum':>12s} {'t':>5s}  {'A':>6s} {'B':>6s} {'A+B':>6s} {'S':>6s} {'B/(A+B)':>7s} "
              f"{'R':>5s} {'KL':>6s} {'Bprobe':>6s} {'n':>7s}")
        for src in SOURCES:
            for st in strata:
                x = dd[(dd.source == src) & (dd.stratum == st)]
                if x.empty:
                    continue
                for t in list(REPORT) + ["all"]:
                    y = x if t == "all" else x[x.step == t]
                    if y.empty:
                        continue
                    cnt, cp = y.cnt.sum(), y.cnt_probe.sum()
                    A, B, S = y.A.sum() / cnt, y.B.sum() / cnt, y.S.sum() / cnt
                    lab = "all" if t == "all" else f"{t * cfg.data.dt:.1f}s"
                    print(f"  {src:>6s} {st:>12s} {lab:>5s}  {A:6.3f} {B:6.3f} {A + B:6.3f} {S:6.3f} {B / (A + B):7.2f} "
                          f"{y.R.sum() / cnt:5.2f} {y.KL.sum() / cnt:6.3f} "
                          f"{(y.Bprobe.sum() / cp) if cp else float('nan'):6.3f} {int(cnt):7d}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
