"""Teacher/student diagnostic: does E1-mu-B predict the needed latent corrections as well on its OWN rollout states as on
the oracle's states it was trained on? (CPU; numbers only)

    python scripts/ts_diag.py --cache ../round_cache --data_dir ../round_data \
        --ref_ckpt runs/ab_inv4_01/last.pt --student_ckpt runs/e1mu_B/last.pt --n_windows 100

Corrections are measured around the REFERENCE prior (v4), as in oracle_targets.py: z = mu_ref(h) + sigma_ref(h) * u.
The student's implied correction at a state h is u_hat(h) = (mu_student(h) - mu_ref(h)) / sigma_ref(h).
For each window (with a target car, as in latent_oracle.py) and starting step t0 (--t0, default 5 / 10 / 15 = 1 / 2 /
3 s), the state h_t0 comes from three rollouts of the same warm-up:
    oracle    the teacher's states: z from the oracle fitted over the whole 4 s (variant "all")
    v4        the reference prior's mean rollout
    student   the student's own prior-mean rollout (what it meets in imagination)
From h_t0 the next --L steps (default 5 = 1 s) of u are optimised against the recorded future (u*, all networks
frozen), and reported per source and t0:
    |u*|      rms of the needed correction (how much correction that state requires)
    R^2       1 - sum (u_hat - u*)^2 / sum u*^2 along the optimised trajectory (does the student predict it?)
    kept / C  of the target car at t0 + L for the student's mean rollout, the reference mean rollout and the optimised
              one; "recoverable" = optimised - student (useful correction the student misses)
Reading (reviewer, Dec 15): high R^2 on oracle states but low on student states, or much larger |u*| on student
states -> one DAgger round (oracle labels on student states); similar on both -> the rest is hard to predict from h:
distributional training. Low R^2 is not failure by itself (many u give the same picture): read it with recoverable.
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

from latent_oracle import fit_u, target_jobs
from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel

SOURCES = ("oracle", "v4", "student")


def load(ck, dev):
    s = torch.load(ck, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    for q in m.parameters():
        q.requires_grad_(False)
    return m, s


@torch.no_grad()
def prefix(ref, stu, b, n, k0, source, u_full):
    """Roll k0 steps from the warm-up. -> (h at frame n-1+k0, its green frame (B, 1, 64, 64))."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    h, _ = ref.warmup(ref.encode(imgs[:, :n]), act, spd)
    prev = imgs[:, n - 1, GREEN:GREEN + 1]
    for k in range(k0):
        i = n - 1 + k
        if source == "oracle":
            mu, lv = ref.prior(h)
            z = mu + (0.5 * lv).exp() * u_full[k]
        else:
            z = (ref if source == "v4" else stu).prior(h)[0]
        h, prev = ref.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
    return h, prev


def roll_from(ref, prior, h, prev, b, i0, L, u=None):
    """L steps from (h, prev) starting at action index i0. z = mu_prior(h) [+ sigma_ref(h) * u_k, mu from ref, if u
    is given]. -> greens (B, L, 64, 64), states visited (list of L h's, before each step)."""
    act, spd = b["actions"], b["speed"]
    gs, hs = [], []
    for k in range(L):
        hs.append(h)
        if u is None:
            z = prior(h)[0]
        else:
            mu, lv = ref.prior(h)
            z = mu + (0.5 * lv).exp() * u[k]
        h, prev = ref.rollout_step(h, z, act[:, i0 + k], spd[:, i0 + k], None, prev)
        gs.append(prev)
    return torch.stack(gs, 1)[:, :, 0].float(), hs


def fit_local(ref, h0, prev0, b, i0, L, truth, iters, lr, lam):
    """Optimise u over L steps from a fixed state against truth (B, L, 64, 64). -> u (L, B, z_ch, 8, 8)."""
    with torch.no_grad():
        zs = ref.prior(h0)[0].shape
    u = torch.zeros((L,) + tuple(zs), device=h0.device, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    for _ in range(iters):
        g, _ = roll_from(ref, None, h0, prev0, b, i0, L, u)
        loss = ((g - truth) ** 2).mean() + lam * (u ** 2).flatten(2).mean(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return u.detach()


@torch.no_grad()
def implied_u(ref, stu, hs):
    """Student's correction at each state, in the reference prior's sigma units. -> (L, B, z_ch, 8, 8)."""
    out = []
    for h in hs:
        mu_r, lv_r = ref.prior(h)
        out.append((stu.prior(h)[0] - mu_r) / (0.5 * lv_r).exp())
    return torch.stack(out)


def main():
    from commit_probe import step_scores
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ref_ckpt", required=True)
    p.add_argument("--student_ckpt", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n_windows", type=int, default=100)
    p.add_argument("--t0", type=int, nargs="+", default=[5, 10, 15])
    p.add_argument("--L", type=int, default=5)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/encoder_eval/ts_diag/ts_diag.csv")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n, T, mpp = cfg.data.n_cond, cfg.data.n_pred, cfg.render.m_per_px
    if max(a.t0) + a.L > T:
        raise SystemExit(f"t0 + L must be <= {T}")
    ref, s = load(a.ref_ckpt, dev)
    stu, _ = load(a.student_ckpt, dev)
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(ds), min(a.n_windows, len(ds)), replace=False))
    jobs = target_jobs(ds, idx, split, cfg, a.cache, a.data_dir)
    print(f"{len(idx)} {a.split} windows | {len(jobs)} target cars | t0 {a.t0} steps | next {a.L} steps | "
          f"{a.iters} Adam steps")
    rows = []
    for j in range(0, len(jobs), a.batch):
        chunk = jobs[j:j + a.batch]
        items = [ds[w] for w, _, _, _ in chunk]
        b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
        u_full, _ = fit_u(ref, b, n, T, list(range(T)), a.iters, a.lr, a.lam)      # the teacher's whole-window oracle
        for k0 in a.t0:
            i0 = n - 1 + k0
            truth = b["images"][:, n + k0:n + k0 + a.L, GREEN].float()
            for src in SOURCES:
                h0, prev0 = prefix(ref, stu, b, n, k0, src, u_full)
                u = fit_local(ref, h0, prev0, b, i0, a.L, truth, a.iters, a.lr, a.lam)
                with torch.no_grad():
                    g_opt, hs = roll_from(ref, None, h0, prev0, b, i0, a.L, u)
                    g_stu, _ = roll_from(ref, stu.prior, h0, prev0, b, i0, a.L)
                    g_ref, _ = roll_from(ref, ref.prior, h0, prev0, b, i0, a.L)
                uh = implied_u(ref, stu, hs)
                sse = ((uh - u) ** 2).flatten(2).sum(2).sum(0).cpu().numpy()            # (B,)
                sst = (u ** 2).flatten(2).sum(2).sum(0).cpu().numpy()
                rms = (u ** 2).flatten(2).mean(2).mean(0).sqrt().cpu().numpy()
                t_end = k0 + a.L - 1                                                   # footprint index of the last step
                for bi, (w, fps, regs, kind) in enumerate(chunk):
                    sc = {name: step_scores(g[bi, -1].clamp(0, 1).cpu().numpy()[None], fps[t_end], regs[t_end], mpp)
                          for name, g in (("opt", g_opt), ("student", g_stu), ("ref", g_ref))}
                    rows.append(dict(window=w, kind=kind, t0=k0, source=src, sse=float(sse[bi]), sst=float(sst[bi]),
                                     u_rms=float(rms[bi]),
                                     **{f"kept_{k}": float(v["kept"][0]) for k, v in sc.items()},
                                     **{f"C_{k}": float(v["C"][0]) for k, v in sc.items()}))
        print(f"  {min(j + a.batch, len(jobs))}/{len(jobs)} targets")
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    d.to_csv(a.out, index=False)
    dt = cfg.data.dt
    print(f"\ncorrections around {a.ref_ckpt}'s prior; student {a.student_ckpt}; scored at t0 + {a.L * dt:.1f} s")
    print(f"  {'t0':>4s} {'states':>8s} {'|u*|':>6s} {'R^2':>6s}   {'kept stu/ref/opt':>18s} {'recov':>6s}   "
          f"{'C stu/ref/opt':>16s} {'recov':>6s}")
    for k0 in a.t0:
        for src in SOURCES:
            x = d[(d.t0 == k0) & (d.source == src)]
            r2 = 1 - x.sse.sum() / max(x.sst.sum(), 1e-12)
            print(f"  {k0 * dt:3.0f}s {src:>8s} {x.u_rms.mean():6.3f} {r2:6.3f}   "
                  f"{x.kept_student.mean():.2f}/{x.kept_ref.mean():.2f}/{x.kept_opt.mean():.2f}   "
                  f"{(x.kept_opt - x.kept_student).mean():+6.3f}   "
                  f"{x.C_student.mean():.2f}/{x.C_ref.mean():.2f}/{x.C_opt.mean():.2f} "
                  f"{(x.C_opt - x.C_student).mean():+6.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
