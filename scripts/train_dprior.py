"""Train a diffusion prior p(z | h) on a FROZEN world model; write a combined checkpoint every script can load.

    python scripts/train_dprior.py --cache ../round_cache --wm runs/ab_inv4_01/last.pt --run ab_inv4_dp \
        --steps 20000

Data: for each training window, warm up on the 10 real frames, then roll 20 steps. At every step i:
    target   z_q ~ q(z | h_i, encoded real frame i+1)      (the posterior, which reproduces the real future)
    state    h_i
and the rollout continues with z_q or, with probability --p_prior (default 0.5 = v4's z-dropout), with a sample of
the Gaussian prior, so the states include the drifted ones the prior will meet in imagination. The world model is in
eval mode (no dropout) and gets no gradient. The diffusion prior (models/diffusion_prior.py) learns to denoise z_q
given h (epsilon prediction, cosine schedule), with an EMA of its weights (--ema) used for validation and saving.

Validation (every --val_every steps, fixed val windows): the denoising loss at fixed timesteps t = 0.05, 0.25, 0.5,
0.75 x T (val_t05 ... val_t75; lower = better p(z | h)), and a sampling check: per-channel mean / std of DDIM samples vs the posterior
samples at the same states (a prior that matches q's marginals has ratio ~1), next to the Gaussian prior's.

Output runs/<run>/:
    last.pt       the world model's checkpoint (same keys, stats, ...) with wm_cfg["diffusion_prior"] set and the
                  dprior.* weights (EMA) added: WorldModel(WMConfig(**wm_cfg)).load_state_dict(model) gives v4 whose
                  prior_sample() draws from the diffusion prior. Every eval script that loads checkpoints this way
                  (eval_sharpness, ladder, yield_starts, action_gain, replay_eval, ...) can use it unchanged.
    log.csv       step, loss, val losses, sample stats
    args.json
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader, Subset

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.diffusion_prior import DiffusionPrior, DPConfig
from roundabout_wm.models.world_model import WMConfig, WorldModel

VAL_F = (0.05, 0.25, 0.5, 0.75)                     # validation timesteps, as fractions of T


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--wm", required=True, help="frozen world model checkpoint (spatial learned prior, e.g. v4)")
    p.add_argument("--run", required=True)
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--n_pred", type=int, default=20)
    p.add_argument("--p_prior", type=float, default=0.5, help="share of rollout steps continued with a Gaussian-prior "
                                                             "sample instead of the posterior's")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32, help="windows per step (x n_pred (h, z) pairs)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--n_blocks", type=int, default=4)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--sample_steps", type=int, default=25)
    p.add_argument("--norm_batches", type=int, default=20, help="batches of posterior samples for the z mean / std")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_windows", type=int, default=0, help="debug: cap the windows per split")
    return p.parse_args()


def load_wm(path, dev):
    s = torch.load(path, map_location="cpu", weights_only=False)
    wc = dict(s["wm_cfg"])
    if wc.get("diffusion_prior"):
        raise SystemExit(f"{path} already carries a diffusion prior: pass the plain world model")
    m = WorldModel(WMConfig(**wc)).to(dev).eval()
    m.load_state_dict(s["model"])
    if m.cfg.deterministic or m.cfg.z_global or m.cfg.z_seq or m.cfg.fixed_prior or m.cfg.reencode or m.cfg.residual:
        raise SystemExit("train_dprior: spatial learned-prior model without reencode / residual only")
    for q in m.parameters():
        q.requires_grad_(False)
    return m, s


@torch.no_grad()
def collect(m, b, n_pred, p_prior, gen=None):
    """-> (H, Z, Zp): states h_i (N, C, 8, 8), posterior samples z_q (N, z_ch, 8, 8) and Gaussian prior samples at the
    same states, N = B * n_pred. The rollout continues with z_q or (prob p_prior, per window and step) a prior
    sample. World model in eval mode."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    n = m.cfg.n_cond
    e = m.encode(imgs[:, :n + n_pred])
    h, _ = m.warmup(e[:, :n], act, spd)
    B = h.shape[0]
    Hs, Zq, Zp = [], [], []
    for k in range(n_pred):
        i = n - 1 + k
        mu_p, lv_p = m.prior_params(h)
        mu_q, lv_q = m.posterior(torch.cat([h, e[:, i + 1]], 1))
        z_q = mu_q + (0.5 * lv_q).exp() * torch.randn(mu_q.shape, generator=gen, device=h.device)
        z_p = mu_p + (0.5 * lv_p).exp() * torch.randn(mu_p.shape, generator=gen, device=h.device)
        Hs.append(h.float()); Zq.append(z_q.float()); Zp.append(z_p.float())
        use_p = (torch.rand(B, generator=gen, device=h.device) < p_prior).view(B, 1, 1, 1)
        h, _ = m.rollout_step(h, torch.where(use_p, z_p, z_q), act[:, i], spd[:, i])
    return torch.cat(Hs), torch.cat(Zq), torch.cat(Zp)


def to(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def validate(dp, m, val_loader, a, dev):
    """Denoising loss at fixed t; sample std / mean vs the posterior's, per channel, for DDIM and the Gaussian."""
    gen = torch.Generator(device=dev).manual_seed(1234)
    ts = {f: max(1, round(f * dp.cfg.T)) for f in VAL_F}
    losses = {f: [] for f in VAL_F}
    zq_all, zd_all, zp_all = [], [], []
    for j, b in enumerate(val_loader):
        if j >= a.val_batches:
            break
        H, Zq, Zp = collect(m, to(b, dev), a.n_pred, a.p_prior, gen)
        for f, t in ts.items():
            torch.manual_seed(t)
            losses[f].append(dp.loss(Zq, H, t=torch.full((H.shape[0],), t, device=dev, dtype=torch.long)).item())
        eps = torch.randn(Zq.shape, generator=gen, device=dev)
        zd_all.append(dp.sample(H, eps).float()); zq_all.append(Zq); zp_all.append(Zp)
    zq, zd, zp = (torch.cat(x).transpose(0, 1).flatten(1) for x in (zq_all, zd_all, zp_all))
    out = {f"val_t{round(f * 100):02d}": sum(v) / len(v) for f, v in losses.items()}
    out["std_ratio_diff"] = (zd.std(1) / zq.std(1)).mean().item()        # 1 = samples as spread as the posterior's
    out["std_ratio_gauss"] = (zp.std(1) / zq.std(1)).mean().item()
    out["mean_gap_diff"] = ((zd.mean(1) - zq.mean(1)).abs() / zq.std(1)).mean().item()
    out["mean_gap_gauss"] = ((zp.mean(1) - zq.mean(1)).abs() / zq.std(1)).mean().item()
    return out


def save(dp_ema, s_wm, a, path):
    s = copy.copy(s_wm)
    wc = dict(s_wm["wm_cfg"])
    wc["diffusion_prior"] = dp_ema.cfg.to_dict()
    state = dict(s_wm["model"])
    state.update({f"dprior.{k}": v.detach().cpu() for k, v in dp_ema.state_dict().items()})
    s.update(model=state, wm_cfg=wc, dprior_args=vars(a))
    tmp = path + ".tmp"
    torch.save(s, tmp)
    os.replace(tmp, path)


def main():
    a = args_()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join(a.runs_dir, a.run)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out_dir, "args.json"), "w"), indent=1)
    m, s_wm = load_wm(a.wm, dev)
    cfg = Config()
    split = json.load(open(os.path.join(a.cache, "split.json")))
    tr = RounDWindows(a.cache, split["train"], cfg, s_wm.get("stats"), n_pred=a.n_pred)
    va = RounDWindows(a.cache, split["val"], cfg, s_wm.get("stats"), n_pred=a.n_pred)
    if a.max_windows:
        tr, va = Subset(tr, range(min(a.max_windows, len(tr)))), Subset(va, range(min(a.max_windows, len(va))))
    kw = dict(batch_size=a.batch, num_workers=a.workers, drop_last=True, pin_memory=dev == "cuda",
              persistent_workers=a.workers > 0)
    tl = DataLoader(tr, shuffle=True, generator=torch.Generator().manual_seed(a.seed), **kw)
    vl = DataLoader(va, shuffle=True, generator=torch.Generator().manual_seed(4321), **kw)
    print(f"world model {a.wm} frozen; train {len(tr)} windows, val {len(va)}; device {dev}")

    dp = DiffusionPrior(DPConfig(z_ch=m.cfg.z_ch, h_ch=m.cfg.hidden, width=a.width, n_blocks=a.n_blocks, T=a.T,
                                 sample_steps=a.sample_steps)).to(dev)
    zs = []
    for j, b in enumerate(tl):                                         # z mean / std from posterior samples
        if j >= a.norm_batches:
            break
        zs.append(collect(m, to(b, dev), a.n_pred, a.p_prior)[1])
    dp.set_norm(torch.cat(zs))
    print("z mean (per channel):", [round(x, 3) for x in dp.z_mean.tolist()])
    print("z std  (per channel):", [round(x, 3) for x in dp.z_std.tolist()])
    ema = copy.deepcopy(dp).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(dp.parameters(), lr=a.lr, weight_decay=0.0)
    n_par = sum(q.numel() for q in dp.parameters())
    print(f"diffusion prior: {n_par / 1e6:.2f} M parameters")

    log_path = os.path.join(out_dir, "log.csv")
    fields = ["step", "loss", "time"] + [f"val_t{round(f * 100):02d}" for f in VAL_F] + \
        ["std_ratio_diff", "std_ratio_gauss", "mean_gap_diff", "mean_gap_gauss"]
    with open(log_path, "w", newline="") as fh:
        csv.DictWriter(fh, fields).writeheader()
    step, t0, run_loss = 0, time.time(), []
    while step < a.steps:
        for b in tl:
            H, Zq, _ = collect(m, to(b, dev), a.n_pred, a.p_prior)
            loss = dp.loss(Zq, H)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dp.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, p_ in zip(ema.parameters(), dp.parameters()):
                    pe.lerp_(p_, 1 - a.ema)
            run_loss.append(loss.item())
            step += 1
            row = None
            if step % 100 == 0:
                row = {"step": step, "loss": sum(run_loss) / len(run_loss), "time": time.time() - t0}
                print(f"step {step} | loss {row['loss']:.4f} | {row['time'] / step:.3f} s/step", flush=True)
                run_loss = []
            if step % a.val_every == 0 or step == a.steps:
                v = validate(ema, m, vl, a, dev)
                print("VAL " + " ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
                row = (row or {"step": step, "time": time.time() - t0}) | v
                save(ema, s_wm, a, os.path.join(out_dir, "last.pt"))
            if row:
                with open(log_path, "a", newline="") as fh:
                    csv.DictWriter(fh, fields).writerow({k: row.get(k, "") for k in fields})
            if step >= a.steps:
                break
    print(f"done: {os.path.join(out_dir, 'last.pt')}")


if __name__ == "__main__":
    main()
