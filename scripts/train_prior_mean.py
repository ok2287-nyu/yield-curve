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

E1-mu-B (--targets DIR, from oracle_targets.py): same trainable parameters, but the loss is in LATENT space, not
pixels. Each target window is rolled out along the ORACLE's trajectory (frozen original prior, z_t = mu_old + sigma_old
* u*_t, no gradient), and at every step the new mean is regressed onto the oracle's latent:
    loss = mean_t || (mu(h_t) - mu_old(h_t)) / sigma_old(h_t) - u*_t ||^2
(the oracle's nudge in units of the old prior's sigma; no lam needed). E1-mu-A showed that pixel MSE on a prior-mean
rollout teaches the mean to fade uncertain cars; averaging latents is not averaging pixels, which is the question here.
It prints R^2 = 1 - loss / mean(u*^2) on train batches and on held-out target windows (--holdout): the share of the
oracle's nudges the state can predict. Caveats: teacher forcing (states come from the oracle trajectory, not the
new prior's own rollout); multimodal nudges are still averaged, in latent space.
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
    params = [out.weight, out.bias]
    if m.prior.mu_res is not None:                           # the residual conv mean head (WMConfig.prior_mu_res)
        for q in m.prior.mu_res.parameters():
            q.requires_grad_(True)
        params += list(m.prior.mu_res.parameters())
    return params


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


def load_targets(dirs):
    """All targets_*.pt shards in one or more directories -> (dataset indices (N,), u* (N, T, z_ch, 8, 8) float16,
    per-step target mask (N, T) bool (all ones for plain oracle targets; DAgger shards mark only the student-state
    steps), the first shard's metadata)."""
    parts = []
    for d in ([dirs] if isinstance(dirs, str) else dirs):
        fs = sorted(f for f in os.listdir(d) if f.startswith("targets_") and f.endswith(".pt"))
        if not fs:
            raise SystemExit(f"no targets_*.pt in {d}")
        parts += [torch.load(os.path.join(d, f), map_location="cpu") for f in fs]
    if len({p["split"] for p in parts}) != 1 or parts[0]["split"] != "train":
        raise SystemExit("targets must all come from the train split")
    mask = torch.cat([p.get("mask", torch.ones(p["u"].shape[:2], dtype=torch.bool)) for p in parts])
    return torch.cat([p["idx"] for p in parts]), torch.cat([p["u"] for p in parts]), mask, parts[0]


class TargetWindows(torch.utils.data.Dataset):
    """Windows of ds with their oracle latents attached as "u_star" (T, z_ch, 8, 8)."""

    def __init__(self, ds, idx, u, mask=None):
        self.ds, self.idx, self.u = ds, idx, u
        self.mask = mask if mask is not None else torch.ones(u.shape[:2], dtype=torch.bool)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        return dict(self.ds[int(self.idx[j])], u_star=self.u[j].float(), u_mask=self.mask[j].float())


def distil_loss(m, old_prior, b, n, T):
    """Regress the new mean onto the oracle latents along the oracle's trajectory. -> (loss, mean u*^2)."""
    imgs, act, spd, us = b["images"], b["actions"], b["speed"], b["u_star"]
    hs, mu0s, sd0s = [], [], []
    with torch.no_grad():
        h, _ = m.warmup(m.encode(imgs[:, :n]), act, spd)
        prev = imgs[:, n - 1, GREEN:GREEN + 1]
        for k in range(T):
            i = n - 1 + k
            mu0, lv0 = old_prior(h)
            sd0 = (0.5 * lv0).exp()
            hs.append(h); mu0s.append(mu0); sd0s.append(sd0)
            h, prev = m.rollout_step(h, mu0 + sd0 * us[:, k], act[:, i], spd[:, i], None, prev)
    H, mu0, sd0 = (torch.cat(x) for x in (hs, mu0s, sd0s))           # (T*B, ...), step-major
    target = us.transpose(0, 1).reshape(mu0.shape)
    pred = (m.prior(H)[0] - mu0) / sd0
    w = b["u_mask"].transpose(0, 1) if "u_mask" in b else torch.ones(T, us.shape[0], device=us.device)  # (T, B)
    per = lambda x: x.view(T, us.shape[0], -1).mean(-1)                  # (T, B): mean over latent elements
    return (per((pred - target) ** 2) * w).sum() / w.sum(), (per(target ** 2) * w).sum() / w.sum()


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
    p.add_argument("--targets", nargs="+", default=None,
                   help="E1-mu-B: one or more directories of oracle_targets.py shards (latent-space loss); DAgger: "
                        "add the student-state directory to the original one")
    p.add_argument("--holdout", type=float, default=0.1, help="E1-mu-B: share of target windows held out for R^2")
    p.add_argument("--ref_ckpt", default=None,
                   help="checkpoint whose prior is the reference mu_old / sigma_old (the prior the oracle targets were "
                        "found around, and the anchor of A's penalty); default --ckpt. Continuing E1-mu-B: --ckpt "
                        "runs/e1mu_B/last.pt --ref_ckpt runs/ab_inv4_01/last.pt")
    p.add_argument("--mu_res", type=int, default=0,
                   help="> 0: add a zero-initialised residual conv head of this width to the prior's mean and train "
                        "it with the mu half (M2); kept if the starting checkpoint already has one")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n = cfg.data.n_cond
    T = a.horizon or cfg.data.n_pred
    s = torch.load(a.ckpt, map_location=dev)
    wcfg = dict(s["wm_cfg"])
    if a.mu_res:
        wcfg["prior_mu_res"] = a.mu_res
    m = WorldModel(WMConfig(**wcfg)).to(dev).eval()
    missing, unexpected = m.load_state_dict(s["model"], strict=False)
    if unexpected or any(not k.startswith("prior.mu_res.") for k in missing):
        raise SystemExit(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    s = dict(s, wm_cfg=vars(m.cfg))                          # saved checkpoints rebuild the residual head
    if a.ref_ckpt:
        r = torch.load(a.ref_ckpt, map_location=dev)
        ref = WorldModel(WMConfig(**r["wm_cfg"])).to(dev).eval()
        ref.load_state_dict(r["model"])
        old_prior = ref.prior
    else:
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
    hloader = None
    if a.targets:
        tidx, tu, tmask, meta = load_targets(a.targets)
        if tu.shape[1] != T:
            raise SystemExit(f"targets have {tu.shape[1]} steps, horizon is {T}")
        perm = torch.from_numpy(np.random.default_rng(a.seed).permutation(len(tidx)))
        nh = int(round(a.holdout * len(tidx)))
        hold, fit = perm[:nh], perm[nh:]
        loader = DataLoader(TargetWindows(tr, tidx[fit], tu[fit], tmask[fit]), batch_size=a.batch, shuffle=True,
                            num_workers=a.workers, drop_last=True, generator=torch.Generator().manual_seed(a.seed))
        if nh:
            hloader = DataLoader(TargetWindows(tr, tidx[hold], tu[hold], tmask[hold]), batch_size=a.batch, shuffle=False,
                                 num_workers=a.workers)
        print(f"E1-mu-B targets: {len(tidx)} train windows from {meta['ckpt']} (variant {meta['variant']}, "
              f"{meta['iters']} iters) | {len(fit)} fit, {nh} held out | target steps {int(tmask.sum())} of "
              f"{tmask.numel()} ({int((~tmask.all(1)).sum())} windows with student-state (DAgger) targets)")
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

    def holdout_r2():
        if hloader is None:
            return float("nan")
        se, base = 0.0, 0.0
        with torch.no_grad():
            for b in hloader:
                b = {k: v.to(dev) for k, v in b.items()}
                l, b0 = distil_loss(m, old_prior, b, n, T)
                se += l.item() * len(b["images"]); base += b0.item() * len(b["images"])
        return 1 - se / base

    print(f"E1-mu from {a.ckpt}: {sum(q.numel() for q in params)} params in the prior's output layer, gradients to the "
          f"mu half only | horizon {T} | lam {a.lam} | lr {a.lr} | {dev}")
    def report(step):
        r2 = f" | held-out R^2 {holdout_r2():.3f}" if a.targets else ""
        print(f"step {step} | val prior-mean mse {validate():.5f}{r2}")

    report(0)
    step, t0 = 0, time.time()
    while step < a.steps:
        for b in loader:
            b = {k: v.to(dev) for k, v in b.items()}
            if a.targets:
                loss, base = distil_loss(m, old_prior, b, n, T)
            else:
                loss, mse, reg = pmean_loss(m, old_prior, b, n, T, a.lam)
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 50 == 0:
                rate = f"{(time.time() - t0) / step:.2f} s/step"
                if a.targets:
                    print(f"step {step} | latent mse {loss.item():.4f} (u*^2 {base.item():.4f}, "
                          f"R^2 {1 - loss.item() / base.item():.3f}) | {rate}")
                else:
                    print(f"step {step} | mse {mse.item():.5f} reg {reg.item():.4f} | {rate}")
            if step % a.val_every == 0 or step == a.steps:
                report(step)
                torch.save(dict(s, model=m.state_dict(), step=s.get("step", 0), e1mu=dict(vars(a), steps_done=step, mode="B" if a.targets else "A")),
                           os.path.join(out_dir, "last.pt"))
            if step >= a.steps:
                break
    zc = m.prior.out.out_channels // 2
    dw = (m.prior.out.weight.detach() - w0)
    print(f"done: mu half changed by {dw[:zc].abs().max().item():.2e} (max), log-variance half by "
          f"{dw[zc:].abs().max().item():.2e} (must be 0) | wrote {out_dir}/last.pt")


if __name__ == "__main__":
    main()
