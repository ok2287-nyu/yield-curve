"""E1-mu: can the prior's MEAN learn, from history alone, the small latent nudges the oracle found?

    python scripts/train_prior_mean.py --cache ../round_cache --ckpt runs/ab_inv4_01/last.pt --run e1mu_A

Starts from a trained model (v4) and freezes EVERYTHING except the half of the prior head's output layer that
produces mu (the shared body and the log-variance half stay fixed; their gradients are masked). It trains with the
model's own frame loss on PRIOR-MEAN rollouts (z_t = mu(h_t), no noise, no posterior) of --horizon steps:
    loss = mean squared error of the green frames vs the recorded future
         + lam * mean_t || (mu(h_t) - mu_old(h_t)) / sigma_old(h_t) ||^2
where mu_old / sigma_old come from a frozen copy of the original prior head, evaluated on the CURRENT rollout's
states. Only which parameters receive rollout gradients changes (no v4 loss, no KL, no best-of-K), as the reviewer
proposed for the first diagnostic. Train split only; validation prints the prior-mean rollout MSE on a fixed set of
validation windows. Saves runs/<run>/last.pt in the usual checkpoint format, so every probe runs on it unchanged.
Expect mean dynamics to sharpen for predictable cars and possibly blur ambiguous ones (MSE averages futures):
evaluate with commit_probe.py / noise_probe.py / latent_oracle.py, parked cars first.
"""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel


def mean_only(m):
    """Freeze every parameter except the prior head's output layer, and mask that layer's gradient to its mu half.
    -> the trainable parameters."""
    if m.cfg.z_global or m.cfg.z_seq or m.cfg.fixed_prior or not hasattr(m.prior, "out"):
        raise SystemExit("E1-mu: per-cell Gaussian prior head (GaussHead) only")
    for q in m.parameters():
        q.requires_grad_(False)
    out = m.prior.out
    zc = out.out_channels // 2
    mw = torch.zeros_like(out.weight); mw[:zc] = 1
    mb = torch.zeros_like(out.bias); mb[:zc] = 1
    out.weight.requires_grad_(True); out.bias.requires_grad_(True)
    out.weight.register_hook(lambda g: g * mw)
    out.bias.register_hook(lambda g: g * mb)
    return [out.weight, out.bias]


def pmean_loss(m, old_prior, b, n, T, lam):
    """Prior-mean rollout of T steps with gradients into the prior's mu. -> (total, frame mse, reg)."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    with torch.no_grad():
        e = m.encode(imgs[:, :n])
        h, _ = m.warmup(e, act, spd)
    prev, outs, regs = imgs[:, n - 1, GREEN:GREEN + 1], [], []
    for k in range(T):
        i = n - 1 + k
        mu, _ = m.prior(h)
        with torch.no_grad():
            mu0, lv0 = old_prior(h)
        regs.append((((mu - mu0) / (0.5 * lv0).exp()) ** 2).mean())
        h, g = m.rollout_step(h, mu, act[:, i], spd[:, i], None, prev)
        outs.append(g); prev = g
    g = torch.stack(outs, 1)[:, :, 0].float()
    mse = ((g - imgs[:, n:n + T, GREEN].float()) ** 2).mean()
    reg = torch.stack(regs).mean()
    return mse + lam * reg, mse, reg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True, help="the trained model to start from (v4)")
    p.add_argument("--run", required=True)
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--horizon", type=int, default=None, help="rollout steps (default: the data config's n_pred, 20)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=1e-3, help="weight of the penalty on moving mu away from the original")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--val_windows", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n = cfg.data.n_cond
    T = a.horizon or cfg.data.n_pred
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
    m.load_state_dict(s["model"])
    old_prior = copy.deepcopy(m.prior).eval()
    for q in old_prior.parameters():
        q.requires_grad_(False)
    params = mean_only(m)
    opt = torch.optim.Adam(params, lr=a.lr)
    splits = json.load(open(os.path.join(a.cache, "split.json")))
    tr = RounDWindows(a.cache, splits["train"], cfg, s["stats"], n_pred=T)
    va = RounDWindows(a.cache, splits["val"], cfg, s["stats"], n_pred=T)
    vidx = np.random.default_rng(a.seed).choice(len(va), min(a.val_windows, len(va)), replace=False)
    loader = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed))
    vloader = DataLoader(Subset(va, vidx), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    out_dir = os.path.join(a.runs_dir, a.run)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a) | {"start_ckpt": a.ckpt}, open(os.path.join(out_dir, "args.json"), "w"), indent=1)
    w0 = m.prior.out.weight.detach().clone()

    def validate():
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for b in vloader:
                b = {k: v.to(dev) for k, v in b.items()}
                tot += pmean_loss(m, old_prior, b, n, T, a.lam)[1].item() * len(b["images"]); cnt += len(b["images"])
        return tot / cnt

    print(f"E1-mu from {a.ckpt}: {sum(q.numel() for q in params)} params in the prior's output layer, gradients to the "
          f"mu half only | horizon {T} | lam {a.lam} | lr {a.lr} | {dev}")
    print(f"step 0 | val prior-mean mse {validate():.5f}")
    step, t0 = 0, time.time()
    while step < a.steps:
        for b in loader:
            b = {k: v.to(dev) for k, v in b.items()}
            loss, mse, reg = pmean_loss(m, old_prior, b, n, T, a.lam)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step} | mse {mse.item():.5f} reg {reg.item():.4f} | {(time.time() - t0) / step:.2f} s/step")
            if step % a.val_every == 0 or step == a.steps:
                print(f"step {step} | val prior-mean mse {validate():.5f}")
                torch.save(dict(s, model=m.state_dict(), step=s.get("step", 0), e1mu=dict(vars(a), steps_done=step)),
                           os.path.join(out_dir, "last.pt"))
            if step >= a.steps:
                break
    zc = m.prior.out.out_channels // 2
    dw = (m.prior.out.weight.detach() - w0)
    print(f"done: mu half changed by {dw[:zc].abs().max().item():.2e} (max), log-variance half by "
          f"{dw[zc:].abs().max().item():.2e} (must be 0) | wrote {out_dir}/last.pt")


if __name__ == "__main__":
    main()
