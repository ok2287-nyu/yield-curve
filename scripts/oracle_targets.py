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
    us, mse0, mse1, t0 = [], [], [], time.time()
    for j in range(0, len(idx), a.batch):
        items = [ds[int(i)] for i in idx[j:j + a.batch]]
        b = {k: torch.stack([it[k] for it in items]).to(dev) for k in items[0]}
        truth = b["images"][:, n:n + T, GREEN].float()
        with torch.no_grad():
            g0 = rollout_u(m, b, n, T, torch.zeros(1, device=dev), []).clamp(0, 1)
        u, g = fit_u(m, b, n, T, free, a.iters, a.lr, a.lam)
        us.append(u.transpose(0, 1).half().cpu())                    # (B, T, z_ch, 8, 8)
        mse0.append(((g0 - truth) ** 2).flatten(1).mean(1).cpu())
        mse1.append(((g - truth) ** 2).flatten(1).mean(1).cpu())
        done = min(j + a.batch, len(idx))
        print(f"  {done}/{len(idx)} windows | {(time.time() - t0) / done:.2f} s/window")
    u, mse0, mse1 = torch.cat(us), torch.cat(mse0), torch.cat(mse1)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"targets_{a.shard:02d}.pt")
    torch.save(dict(idx=torch.from_numpy(idx).long(), u=u, mse_pmean=mse0, mse_oracle=mse1, variant=a.variant,
                    split=a.split, ckpt=a.ckpt, iters=a.iters, lr=a.lr, lam=a.lam), out)
    uf = u[:, free].float()
    print(f"frame MSE prior mean {mse0.mean():.5f} -> oracle {mse1.mean():.5f} | mean |u| {uf.abs().mean():.3f}, "
          f"rms u {uf.pow(2).mean().sqrt():.3f} | wrote {out}")


if __name__ == "__main__":
    main()
