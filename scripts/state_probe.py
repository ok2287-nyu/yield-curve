"""Is an observed car still READABLE from the state h after a long imagined rollout, or only from the decoder's side?

    python scripts/state_probe.py --cache ../round_cache --data_dir ../round_data --ckpt runs/ab_inv4_01/last.pt

The removal probe showed that a car's imprint on h survives 4 s of prior-mean rollout while the decoded picture
loses it. This asks whether that imprint still says "a car, here": small readouts h -> 64x64 occupancy are trained
on the TRAIN split, the model frozen, and tested on validation cars that stay in view for the whole 4 s:
    probes  lin   1x1 conv (C -> 64) + pixel shuffle 8: a linear readout per 6 m cell
            conv  3x3 conv (C -> 128), ReLU, 1x1 conv (128 -> 64) + pixel shuffle 8
    trained on the states of   post   posterior-mean rollouts (the states the decoder is trained on)
                               prior  prior-mean rollouts (the drifted states of imagination)
Every probe and the model's own decoder is scored on PRIOR-mean states, at 0.2 / 1 / 2 / 3 / 4 s:
    kept   predicted occupancy inside the target car's true footprint / its area (the removal probe's "kept")
    prec   share of all predicted occupancy that lies on any true road user (a probe that paints everything fails)
Reading (target cars, 4 s):
    prior-trained probe keeps the car, post-trained probe does not -> distribution shift: the car is in h but
        encoded differently from the states the decoder learned on (retrain / regularise the decoder)
    both probes keep it                                            -> the decoder's own readout is the weak part
    neither keeps it                                               -> the state itself degrades (fix the transition)
Also printed: the mean per-cell norm of h along both rollouts (does the state shrink or grow as it drifts?).
Numbers only; rendered rounD data stays on HPC / your own machine.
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

REPORT = (1, 5, 10, 15, 20)
SOURCES = ("post", "prior")
KINDS = ("lin", "conv")


class Probe(nn.Module):
    """(B, C, 8, 8) state -> (B, 64, 64) occupancy logits."""

    def __init__(self, c, kind):
        super().__init__()
        self.net = (nn.Conv2d(c, 64, 1) if kind == "lin" else
                    nn.Sequential(nn.Conv2d(c, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 64, 1)))

    def forward(self, h):
        return F.pixel_shuffle(self.net(h), 8)[:, 0]


@torch.no_grad()
def rollout_states(m, b, n, T, mode):
    """mode "post": z = posterior mean (sees the true next frame); "prior": z = prior mean (z = 0 if deterministic).
    -> states (B, T, C, 8, 8) after each step, decoded greens (B, T, 64, 64)."""
    if m.cfg.reencode or m.cfg.z_seq or m.look_enc is not None:
        raise ValueError("state probe: per-step-latent models without reencode / look-ahead only")
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    B = imgs.shape[0]
    e = m.encode(imgs[:, :n + T])
    h, _ = m.warmup(e[:, :n], act, spd)
    prev = imgs[:, n - 1, GREEN:GREEN + 1]
    hs, out = [], []
    for k in range(T):
        i = n - 1 + k
        if m.cfg.deterministic:
            z = m.zero_z(B, h.device)
        elif mode == "post":
            z = m.post_params(h, e[:, i + 1])[0]
        else:
            z = m.prior_params(h)[0]
        h, g = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
        hs.append(h); out.append(g); prev = g
    return torch.stack(hs, 1).float(), torch.stack(out, 1)[:, :, 0].float()


def footprint_scores(occ, fp, truth, thr=0.1):
    """occ (H, W) predicted occupancy in [0, 1]; fp the target's true footprint; truth the true green frame.
    -> (kept, prec): occupancy on the target / its area, and the share of all occupancy on any true road user."""
    m = fp > thr
    kept = float(occ[m].sum() / max(fp[m].sum(), 1e-6))
    tot = occ.sum()
    prec = float(occ[truth > thr].sum() / tot) if tot > 0 else float("nan")
    return kept, prec


def batches(ds, idx, bs, dev):
    for j in range(0, len(idx), bs):
        items = [ds[int(i)] for i in idx[j:j + bs]]
        yield {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}


def main():
    from leakage import WindowTracks
    from ladder import render_poses, window_geometry
    from removal_probe import pick_target
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_train", type=int, default=2000, help="train-split windows for fitting the probes")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--n_windows", type=int, default=500, help="validation windows (the removal probe's targets)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min_area", type=float, default=4.0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n, T, rc = cfg.data.n_cond, cfg.data.n_pred, cfg.render
    splits = json.load(open(os.path.join(a.cache, "split.json")))
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    for q in m.parameters():
        q.requires_grad_(False)
    C = m.cfg.hidden if hasattr(m.cfg, "hidden") else None

    # ---- fit the probes on train-split windows (states from both rollouts, every step) ----
    tr = RounDWindows(a.cache, splits["train"], cfg, s["stats"], n_pred=T)
    rng = np.random.default_rng(a.seed)
    tidx = rng.choice(len(tr), min(a.n_train, len(tr)), replace=False)
    probes, opts = {}, {}
    for ep in range(a.epochs):
        rng.shuffle(tidx)
        tot, cnt = {}, 0
        for b in batches(tr, tidx, a.batch, dev):
            truth = b["images"][:, n:n + T, GREEN].float().flatten(0, 1)
            for src in SOURCES:
                hs, _ = rollout_states(m, b, n, T, src)
                hs = hs.flatten(0, 1)
                if not probes:
                    C = hs.shape[1]
                for kind in KINDS:
                    key = (src, kind)
                    if key not in probes:
                        probes[key] = Probe(C, kind).to(dev)
                        opts[key] = torch.optim.Adam(probes[key].parameters(), lr=a.lr)
                    loss = F.binary_cross_entropy_with_logits(probes[key](hs), truth)
                    opts[key].zero_grad(); loss.backward(); opts[key].step()
                    tot[key] = tot.get(key, 0.0) + loss.item()
            cnt += 1
        print(f"  epoch {ep + 1}/{a.epochs}: " + "  ".join(f"{s_}/{k}: {v / cnt:.4f}" for (s_, k), v in tot.items()))
    for pr in probes.values():
        pr.eval()

    # ---- evaluate on validation targets (the removal probe's choice: in the whole warm-up, in view for 4 s) ----
    va_ids = splits["val"]
    va = RounDWindows(a.cache, va_ids, cfg, s["stats"], n_pred=T)
    vidx = np.sort(np.random.default_rng(a.seed).choice(len(va), min(a.n_windows, len(va)), replace=False))
    tracks = WindowTracks(SimpleNamespace(cfg=cfg, ds=va, rec_ids=va_ids), a.cache, a.data_dir)
    jobs = []
    for i in vidx:
        win, st = tracks.window(int(i))
        _, cars = window_geometry(win, st, cfg, None, tol=0, dilate=0)
        present = set.intersection(*[set(win[j].index) for j in range(n)])
        ti = pick_target(cars, present, a.min_area)
        if ti is None:
            continue
        tid = cars[ti]["id"]
        pose = lambda j: tuple(win[j].loc[tid, ["x", "y", "heading", "length", "width"]])
        jobs.append((int(i), np.stack([render_poses([pose(n + t)], st[n + t], rc) for t in range(T)])))
    print(f"{len(vidx)} val windows | {len(jobs)} target cars")
    names = ["decoder"] + [f"{k}_{s_}" for s_ in SOURCES for k in KINDS]
    acc = {(nm, t, q): [] for nm in names + ["decoder_post"] for t in range(T) for q in ("kept", "prec")}
    hnorm = {(src, t): [] for src in SOURCES for t in range(T)}
    with torch.no_grad():
        for j in range(0, len(jobs), a.batch):
            chunk = jobs[j:j + a.batch]
            b = next(batches(va, [w for w, _ in chunk], len(chunk), dev))
            truth = b["images"][:, n:n + T, GREEN].float().cpu().numpy()
            h_post, g_post = rollout_states(m, b, n, T, "post")
            h_pri, g_pri = rollout_states(m, b, n, T, "prior")
            occ = {"decoder": g_pri.clamp(0, 1).cpu().numpy(), "decoder_post": g_post.clamp(0, 1).cpu().numpy()}
            for (src, kind), pr in probes.items():
                occ[f"{kind}_{src}"] = torch.sigmoid(pr(h_pri.flatten(0, 1))).view(len(chunk), T, 64, 64).cpu().numpy()
            for src, hs in (("post", h_post), ("prior", h_pri)):
                cell = hs.norm(dim=2).mean((2, 3)).cpu().numpy()           # (B, T) mean per-cell norm
                for t in range(T):
                    hnorm[(src, t)] += list(cell[:, t])
            for bi, (_, fps) in enumerate(chunk):
                for t in range(T):
                    for nm, o in occ.items():
                        kept, prec = footprint_scores(o[bi, t], fps[t], truth[bi, t])
                        acc[(nm, t, "kept")].append(kept); acc[(nm, t, "prec")].append(prec)
    mean = lambda v: float(np.nanmean(v)) if len(v) else float("nan")
    name = f"{os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))}/{os.path.basename(a.ckpt)}"
    print(f"\n{name}: target cars scored on PRIOR-mean states (decoder_post = the decoder on posterior states, "
          f"for reference)")
    cols = ["decoder_post"] + names
    print(f"{'time':>5s} " + " ".join(f"{c:>13s}" for c in cols) + "   |h| post / prior")
    rows = []
    for t in range(T):
        r = dict(step=t + 1, time_s=round((t + 1) * cfg.data.dt, 2),
                 hnorm_post=mean(hnorm[("post", t)]), hnorm_prior=mean(hnorm[("prior", t)]))
        for c in cols:
            r[f"{c}_kept"] = mean(acc[(c, t, "kept")]); r[f"{c}_prec"] = mean(acc[(c, t, "prec")])
        rows.append(r)
        if t + 1 in REPORT:
            print(f"{(t + 1) * cfg.data.dt:4.1f}s " + " ".join(f"{r[c + '_kept']:5.2f} / {r[c + '_prec']:4.2f} " for c in cols)
                  + f"  {r['hnorm_post']:6.2f} / {r['hnorm_prior']:6.2f}")
    print("cells: kept / prec  (kept: occupancy on the target car / its area; prec: share of all occupancy on a "
          "true road user)")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "state_probe.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
