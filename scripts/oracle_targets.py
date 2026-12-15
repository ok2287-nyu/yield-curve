"""E1-mu-B, step 1: find the oracle latents on TRAINING windows and save them as targets for the prior's mean.

    python scripts/oracle_targets.py --cache ../round_cache --ckpt runs/ab_inv4_01/last.pt \
        --out_dir runs/oracle_targets_v4 --n_windows 4000 --shard 0 --n_shards 8

Same oracle as latent_oracle.py (frozen model; z_t = mu(h_t) + sigma(h_t) * u_t; whole-frame squared error of the
green frames vs the TRUE future + lam * mean ||u||^2; u starts at 0 = the prior-mean rollout), but on the train split,
for every window (no target car needed: the loss is the whole frame), and it SAVES u. Default variant "all" (one u
per step), since the prior acts at every step; steps outside the variant's free set are saved as u = 0.
Windows: a fixed random draw of --n_windows from the split (--seed), sliced into --n_shards; run one job per shard
and point train_prior_mean.py --targets at --out_dir. Each shard file holds the dataset indices, u (float16,
(N, T, z_ch, 8, 8)) and the frame MSE of the prior-mean and oracle rollouts per window.
Numbers only; no frames are written.

DAgger (--student_ckpt): the targets are found on the STUDENT's own states. Each window's first k0 steps
(--start_steps, assigned round-robin; default 1 / 2 / 3 s) follow the student's prior mean; the oracle then fits the
remaining T - k0 steps from that state (around --ckpt's prior, as always). The saved u for the first k0 steps is the
student's own correction (mu_student - mu_ref) / sigma_ref, so replaying z = mu_ref + sigma_ref * u reproduces the
student's path exactly; a per-step mask (saved as "mask") marks only steps >= k0 as targets. Without
--student_ckpt the mask is all ones.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from latent_oracle import fit_u, free_steps, rollout_u
from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel


def shard_indices(n_total, n_windows, seed, shard, n_shards):
    """The fixed draw of windows, then this shard's slice (sorted, disjoint, covering the draw)."""
    idx = np.sort(np.random.default_rng(seed).choice(n_total, min(n_windows, n_total), replace=False))
    return np.array_split(idx, n_shards)[shard]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--n_windows", type=int, default=4000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--variant", default="all", choices=["first", "second", "all"])
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--student_ckpt", default=None, help="DAgger: label states reached by this model's prior mean")
    p.add_argument("--start_steps", type=int, nargs="+", default=[5, 10, 15])
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n, T = cfg.data.n_cond, cfg.data.n_pred
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    if m.cfg.deterministic or m.cfg.z_seq or m.cfg.z_global or m.cfg.reencode:
        raise SystemExit("oracle targets: stochastic per-cell latent models only")
    for q in m.parameters():
        q.requires_grad_(False)
    ds = RounDWindows(a.cache, split, cfg, s["stats"], n_pred=T)
    idx = shard_indices(len(ds), a.n_windows, a.seed, a.shard, a.n_shards)
    free = free_steps(a.variant, T)
    print(f"shard {a.shard}/{a.n_shards}: {len(idx)} {a.split} windows | variant {a.variant} | {a.iters} Adam steps, "
          f"lr {a.lr}, lam {a.lam} | {dev}")
    stu = None
    if a.student_ckpt:
        ss = torch.load(a.student_ckpt, map_location=dev)
        stu = WorldModel(WMConfig(**ss["wm_cfg"])).to(dev).eval()
        stu.load_state_dict(ss["model"])
        for q in stu.parameters():
            q.requires_grad_(False)
        if max(a.start_steps) >= T or min(a.start_steps) < 1:
            raise SystemExit(f"--start_steps must lie in [1, {T - 1}]")
        groups = [(k0, idx[g::len(a.start_steps)]) for g, k0 in enumerate(a.start_steps)]
        print(f"DAgger: states from {a.student_ckpt}'s prior mean at steps {a.start_steps}")
    else:
        groups = [(0, idx)]
    us, masks, mse0, mse1, order, t0, done = [], [], [], [], [], time.time(), 0
    for k0, gidx in groups:
        for j in range(0, len(gidx), a.batch):
            wi = gidx[j:j + a.batch]
            items = [ds[int(i)] for i in wi]
            b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
            truth = b["images"][:, n:n + T, GREEN].float()
            B = truth.shape[0]
            if stu is None:
                with torch.no_grad():
                    g0 = rollout_u(m, b, n, T, torch.zeros(1, device=dev), []).clamp(0, 1)
                u, g = fit_u(m, b, n, T, free, a.iters, a.lr, a.lam)
                mask = torch.ones(B, T, dtype=torch.bool)
            else:
                from ts_diag import fit_local, roll_from
                with torch.no_grad():                         # the student's own path for k0 steps
                    h, _ = m.warmup(m.encode(b["images"][:, :n]), b["actions"], b["speed"])
                    prev, u_pre = b["images"][:, n - 1, GREEN:GREEN + 1], []
                    for k in range(k0):
                        mu_r, lv_r = m.prior(h)
                        mu_s = stu.prior(h)[0]
                        u_pre.append((mu_s - mu_r) / (0.5 * lv_r).exp())
                        h, prev = m.rollout_step(h, mu_s, b["actions"][:, n - 1 + k], b["speed"][:, n - 1 + k],
                                                 None, prev)
                L = T - k0
                u_fit = fit_local(m, h, prev, b, n - 1 + k0, L, truth[:, k0:], a.iters, a.lr, a.lam)
                with torch.no_grad():
                    g_fit, _ = roll_from(m, None, h, prev, b, n - 1 + k0, L, u_fit)
                    g_stu, _ = roll_from(m, stu.prior, h, prev, b, n - 1 + k0, L)
                u = torch.cat([torch.stack(u_pre), u_fit])
                mask = torch.zeros(B, T, dtype=torch.bool); mask[:, k0:] = True
                g0, g = g_stu.clamp(0, 1), g_fit.clamp(0, 1)
                truth = truth[:, k0:]
            us.append(u.transpose(0, 1).half().cpu())                # (B, T, z_ch, 8, 8)
            masks.append(mask)
            order.append(torch.as_tensor(np.asarray(wi)))
            mse0.append(((g0 - truth) ** 2).flatten(1).mean(1).cpu())
            mse1.append(((g - truth) ** 2).flatten(1).mean(1).cpu())
            done += B
            print(f"  {done}/{len(idx)} windows | {(time.time() - t0) / done:.2f} s/window")
    u, mse0, mse1 = torch.cat(us), torch.cat(mse0), torch.cat(mse1)
    mask, idx = torch.cat(masks), torch.cat(order).numpy()
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"targets_{a.shard:02d}.pt")
    torch.save(dict(idx=torch.from_numpy(idx).long(), u=u, mask=mask, mse_pmean=mse0, mse_oracle=mse1,
                    variant="dagger" if stu is not None else a.variant, student=a.student_ckpt,
                    start_steps=a.start_steps if stu is not None else None, split=a.split, ckpt=a.ckpt,
                    iters=a.iters, lr=a.lr, lam=a.lam), out)
    uf = u.float()[mask] if stu is not None else u[:, free].float()
    lab = "student mean" if stu is not None else "prior mean"
    print(f"frame MSE {lab} {mse0.mean():.5f} -> oracle {mse1.mean():.5f} (target steps) | mean |u| "
          f"{uf.abs().mean():.3f}, rms u {uf.pow(2).mean().sqrt():.3f} | wrote {out}")


if __name__ == "__main__":
    main()
