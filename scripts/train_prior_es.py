"""E1-sigma-ES / E1-musigma-ES: train the prior's distribution with an energy score on per-car features, the rest of
the world model frozen.

    python scripts/train_prior_es.py --cache ../round_cache --ckpt runs/e1mu_B/last.pt --run e1sig_ES \
        --regions runs/es_regions/train.pt --val_regions runs/es_regions/val.pt --train sigma

Starts from E1-mu-B. --train sigma: only the log-variance half of the prior's output layer learns (mu half, prior
body, encoder, posterior, transition, decoder frozen; gradients masked), so the prior-MEAN rollout is unchanged by
construction (z = mu never reads sigma). --train both: both halves of the output layer.
Each step draws K reparameterised prior-sample rollouts per window (z_t = mu(h_t) + sigma(h_t) * eps_t; gradients flow
through the frozen transition and decoder into sigma / mu) and scores each car's predicted green inside its
association region (es_regions.py) with features
    p_t  soft centroid (metres; with no predicted mass it falls back to the car's last warm-up position)
    m_t  predicted mass / true mass in the region (1 = the car is fully there; 0 = it vanished)
    w_t  spatial spread (metres)
over the 20 steps. Each feature group is divided by its scale (estimated at the start from the initial model's mean
per-group error, so the groups start equally weighted; or --scales), and the energy score per car is
    ES = mean_k ||Phi(Y_k) - Phi(X)|| - 1/(K(K-1)) sum_{k<l} ||Phi(Y_k) - Phi(Y_l)||      (unsquared distances)
averaged over cars. Regulariser (trust region toward the starting prior, NOT toward the posterior, which is unreliable
on drifted states): lam * mean KL(p_start || p_new) on the rollout states. Logs per-group ES and per-group gradient
norms; validation ES (K=--val_k) on held-out val windows. Saves runs/<run>/last.pt in the usual format.

Rebalancing (reviewer, Dec 15; needs regions from es_regions.py with history categories):
    --balance sqrt|inv   weight each car by f_c^-1/2 (or f_c^-1) of its HISTORY category (lead / stopped /
                         decelerating / moving, from the warm-up only, never from the recorded future), normalised to
                         mean 1 over training cars; the ES is the weighted mean over cars.
    --group_weights      multiply each feature group (pos mass spread) after scaling, e.g. 1 0.5 1 halves mass.
Logs the cosine between the feature groups' gradients (do they pull sigma in conflicting directions?) and the
validation ES (unweighted, comparable across runs) also per history category.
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
from torch.utils.data import DataLoader

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel

GROUPS = ("pos", "mass", "spread")
HCATS = ("lead", "stopped", "decelerating", "moving")            # es_regions.py history categories


def trainable_head(m, mode):
    """Freeze everything but the prior's output layer; mask its gradient to the log-variance half (sigma) or keep
    both halves (both). -> parameters."""
    if m.cfg.z_global or m.cfg.z_seq or m.cfg.fixed_prior or not hasattr(m.prior, "out"):
        raise SystemExit("per-cell Gaussian prior head (GaussHead) only")
    for q in m.parameters():
        q.requires_grad_(False)
    if mode == "lv_res":                             # S2: only the dedicated residual log-variance head learns
        if m.prior.lv_res is None:
            raise SystemExit("--train lv_res needs --lv_res W")
        ps = list(m.prior.lv_res.parameters())
        for q in ps:
            q.requires_grad_(True)
        return ps
    out = m.prior.out
    zc = out.out_channels // 2
    mw, mb = torch.zeros_like(out.weight), torch.zeros_like(out.bias)
    rows = slice(zc, None) if mode == "sigma" else slice(None)
    mw[rows] = 1; mb[rows] = 1
    out.weight.requires_grad_(True); out.bias.requires_grad_(True)
    out.weight.register_hook(lambda g: g * mw)
    out.bias.register_hook(lambda g: g * mb)
    return [out.weight, out.bias]


class RegionWindows(torch.utils.data.Dataset):
    """Windows with their per-car regions (M, T, 64, 64) float, valid (M,), c0 (M, 2)."""

    def __init__(self, ds, reg):
        self.ds, self.r = ds, reg

    def __len__(self):
        return len(self.r["idx"])

    def __getitem__(self, j):
        bits = self.r["regions"][j].numpy()
        regions = torch.from_numpy(np.unpackbits(bits, axis=-1)[..., :bits.shape[-1] * 8].astype(np.float32))
        hcat = self.r["hcat"][j].long() if "hcat" in self.r else torch.full_like(self.r["valid"][j], -1, dtype=torch.long)
        return dict(self.ds[int(self.r["idx"][j])], regions=regions, valid=self.r["valid"][j], c0=self.r["c0"][j],
                    hcat=hcat)


def car_features(g, R, c0, mpp, area=None, eps=1.0):
    """g (P, T, H, W) green in [0, 1]; R (P, T, H, W) region; c0 (P, 2) fallback pixel position.
    -> dict pos (P, T, 2) metres, mass (P, T) (divided by `area` (P, T) if given), spread (P, T) metres; and the raw
    in-region mass (P, T)."""
    H, W = g.shape[-2:]
    ys, xs = torch.meshgrid(torch.arange(H, dtype=g.dtype, device=g.device),
                            torch.arange(W, dtype=g.dtype, device=g.device), indexing="ij")
    wgt = g * R
    raw = wgt.sum((-1, -2))
    den = raw + eps
    cx = ((wgt * xs).sum((-1, -2)) + eps * c0[:, None, 0]) / den
    cy = ((wgt * ys).sum((-1, -2)) + eps * c0[:, None, 1]) / den
    var = (wgt * ((xs - cx[..., None, None]) ** 2 + (ys - cy[..., None, None]) ** 2)).sum((-1, -2)) / den
    mass = raw / area if area is not None else raw
    return dict(pos=torch.stack([cx, cy], -1) * mpp, mass=mass, spread=(var + 1e-6).sqrt() * mpp), raw


def feature_vector(f, scales, groups=GROUPS):
    """dict of per-car features -> (P, D) concatenated, each group divided by its scale."""
    return torch.cat([f[k].flatten(1) / scales[k] for k in groups], 1)


def energy_score(Y, X):
    """Y (K, P, D) samples, X (P, D) truth -> (P,) energy score with unsquared Euclidean distances."""
    K = Y.shape[0]
    fit = (Y - X[None]).norm(dim=-1).mean(0)
    if K < 2:
        return fit
    d = (Y[:, None] - Y[None]).norm(dim=-1)                                   # (K, K, P)
    return fit - d.sum((0, 1)) / (2 * K * (K - 1))


def sample_rollouts(m, b, n, T, K, old_prior):
    """K reparameterised prior-sample rollouts per window, with gradients into the prior head.
    -> greens (K, B, T, 64, 64), mean KL(p_start || p_new) per element over the rollout states."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    B = imgs.shape[0]
    with torch.no_grad():
        h0, _ = m.warmup(m.encode(imgs[:, :n]), act, spd)
    rep = lambda x: x.repeat(K, *([1] * (x.dim() - 1)))
    h, prev = rep(h0), rep(imgs[:, n - 1, GREEN:GREEN + 1])
    act, spd = rep(act), rep(spd)
    outs, kls = [], []
    for k in range(T):
        i = n - 1 + k
        mu, lv = m.prior(h)
        with torch.no_grad():
            mu0, lv0 = old_prior(h.detach())
        kls.append((0.5 * (lv - lv0 + (lv0.exp() + (mu0 - mu) ** 2) / lv.exp() - 1)).mean())
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        h, g = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
        outs.append(g); prev = g
    G = torch.stack(outs, 1)[:, :, 0].float().clamp(0, 1)                     # (K*B, T, 64, 64)
    return G.view(K, B, *G.shape[1:]), torch.stack(kls).mean()


def batch_features(G, b, n, T, mpp):
    """G (K, B, T, H, W) -> (per-sample feature dicts over valid cars (K x dict of (P, ...)), truth features,
    history category per car (P,))."""
    R, valid, c0 = b["regions"], b["valid"], b["c0"]                          # (B, M, T, H, W), (B, M), (B, M, 2)
    bi, ci = valid.nonzero(as_tuple=True)
    hcat = b["hcat"][bi, ci]
    Rv, c0v = R[bi, ci], c0[bi, ci]                                           # (P, T, H, W), (P, 2)
    truth = b["images"][:, n:n + T, GREEN].float()[bi]
    ftrue, tmass = car_features(truth, Rv, c0v, mpp)
    area = tmass.clamp_min(1.0)
    ftrue["mass"] = tmass / area
    fsamp = [car_features(G[k][bi], Rv, c0v, mpp, area)[0] for k in range(G.shape[0])]
    return fsamp, ftrue, hcat


def es_terms(fsamp, ftrue, scales, w=None, per_car=False):
    """-> total ES (weighted mean over cars; w (P,) or uniform) and per-group ES (each group alone, scaled by its own
    scale); with per_car, the unweighted per-car total ES (P,) as a third output."""
    wm = (lambda x: x.mean()) if w is None else (lambda x: (w * x).sum() / w.sum())
    Y = torch.stack([feature_vector(f, scales) for f in fsamp])
    X = feature_vector(ftrue, scales)
    per = {g: wm(energy_score(torch.stack([feature_vector(f, scales, (g,)) for f in fsamp]),
                              feature_vector(ftrue, scales, (g,)))) for g in GROUPS}
    es = energy_score(Y, X)
    return (wm(es), per, es) if per_car else (wm(es), per)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True, help="start (E1-mu-B)")
    p.add_argument("--run", required=True)
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--regions", required=True, help="es_regions.py output for the train split")
    p.add_argument("--val_regions", default=None)
    p.add_argument("--train", default="sigma", choices=["sigma", "both", "lv_res"],
                   help="sigma: log-variance half of prior.out; both: both halves; lv_res: only the dedicated residual "
                        "log-variance head (S2, needs --lv_res; prior.out frozen, so mu and the prior-mean rollout "
                        "are untouched)")
    p.add_argument("--lv_res", type=int, default=0,
                   help="> 0: add a zero-initialised residual conv head of this width to the prior's log-variance")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--val_k", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=1e-2, help="weight of KL(p_start || p_new)")
    p.add_argument("--scales", type=float, nargs=3, default=None, help="pos / mass / spread scales (default: estimated)")
    p.add_argument("--scale_batches", type=int, default=8)
    p.add_argument("--balance", default="none", choices=["none", "sqrt", "inv"],
                   help="weight cars by f^-1/2 (sqrt) or f^-1 (inv) of their warm-up history category")
    p.add_argument("--group_weights", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   help="pos / mass / spread multipliers after scaling (reviewer: 1 0.5 1)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n, T, mpp = cfg.data.n_cond, cfg.data.n_pred, cfg.render.m_per_px
    s = torch.load(a.ckpt, map_location=dev)
    wcfg = dict(s["wm_cfg"])
    if a.lv_res:
        wcfg["prior_lv_res"] = a.lv_res
    m = WorldModel(WMConfig(**wcfg)).to(dev).eval()
    missing, unexpected = m.load_state_dict(s["model"], strict=False)
    if unexpected or any(not k.startswith("prior.lv_res.") for k in missing):
        raise SystemExit(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    s = dict(s, wm_cfg=vars(m.cfg))                          # saved checkpoints rebuild the head
    old_prior = copy.deepcopy(m.prior).eval()
    for q in old_prior.parameters():
        q.requires_grad_(False)
    params = trainable_head(m, a.train)
    opt = torch.optim.Adam(params, lr=a.lr)
    splits = json.load(open(os.path.join(a.cache, "split.json")))
    reg = torch.load(a.regions)
    if reg["split"] != "train":
        raise SystemExit("--regions must come from the train split")
    tr = RegionWindows(RounDWindows(a.cache, splits["train"], cfg, s["stats"], n_pred=T), reg)
    loader = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed))
    vloader = None
    if a.val_regions:
        vreg = torch.load(a.val_regions)
        vloader = DataLoader(RegionWindows(RounDWindows(a.cache, splits[vreg["split"]], cfg, s["stats"], n_pred=T), vreg),
                             batch_size=a.batch, shuffle=False, num_workers=a.workers)
    to = lambda b: {k: v.to(dev) for k, v in b.items()}

    if a.scales:
        scales = dict(zip(GROUPS, a.scales))
    else:                                                    # each group's mean sample-to-truth distance, unit scale
        acc = {g: [] for g in GROUPS}
        with torch.no_grad():
            for j, b in enumerate(loader):
                if j >= a.scale_batches:
                    break
                b = to(b)
                G, _ = sample_rollouts(m, b, n, T, a.k, old_prior)
                fs, ft, _ = batch_features(G, b, n, T, mpp)
                for g in GROUPS:
                    Y = torch.stack([f[g].flatten(1) for f in fs]); X = ft[g].flatten(1)
                    acc[g].append((Y - X[None]).norm(dim=-1).mean().item())
        scales = {g: max(float(np.mean(acc[g])), 1e-6) for g in GROUPS}
    scales = {g: scales[g] / max(w, 1e-6) for g, w in zip(GROUPS, a.group_weights)}   # weight w = scale / w
    cat_w = torch.ones(len(HCATS), device=dev)
    if a.balance != "none":
        if "hcat" not in reg:
            raise SystemExit("--balance needs regions with history categories: rerun es_regions.py")
        hc = reg["hcat"][reg["valid"]].long()
        f = torch.bincount(hc[hc >= 0], minlength=len(HCATS)).float().clamp_min(1) / max(int((hc >= 0).sum()), 1)
        cw = f ** (-0.5 if a.balance == "sqrt" else -1.0)
        cw = cw / (cw[hc[hc >= 0]].mean())                                           # mean weight 1 over cars
        cat_w = cw.to(dev)
        print("history categories (share / weight): " + " ".join(f"{HCATS[c]} {f[c]:.2f}/{cw[c]:.2f}"
                                                                for c in range(len(HCATS))))
    car_w = lambda hcat: torch.where(hcat >= 0, cat_w[hcat.clamp_min(0)], torch.ones_like(hcat, dtype=torch.float))
    print(f"start {a.ckpt} | train {a.train} | {len(tr)} windows, {int(reg['valid'].sum())} cars | K {a.k} | "
          f"lam {a.lam} | lr {a.lr} | balance {a.balance} | scales (after group weights) " + " ".join(f"{g} {scales[g]:.3f}" for g in GROUPS))

    def validate():
        if vloader is None:
            return ""
        tot, per, cnt = 0.0, {g: 0.0 for g in GROUPS}, 0
        cat_sum, cat_n = torch.zeros(len(HCATS) + 1), torch.zeros(len(HCATS) + 1)
        state = torch.get_rng_state()                       # same validation noise every time; training noise untouched
        with torch.no_grad():
            torch.manual_seed(a.seed + 1)
            for b in vloader:
                b = to(b)
                G, _ = sample_rollouts(m, b, n, T, a.val_k, old_prior)
                fs, ft, hcat = batch_features(G, b, n, T, mpp)
                es, pg, es_car = es_terms(fs, ft, scales, per_car=True)
                hc = hcat.cpu()
                cat_sum.index_add_(0, hc.clamp_min(-1) % (len(HCATS) + 1), es_car.cpu())
                cat_n.index_add_(0, hc.clamp_min(-1) % (len(HCATS) + 1), torch.ones_like(es_car.cpu()))
                P = int(b["valid"].sum())
                tot += es.item() * P; cnt += P
                for g in GROUPS:
                    per[g] += pg[g].item() * P
        torch.set_rng_state(state)
        by = " ".join(f"{HCATS[c]} {cat_sum[c] / cat_n[c]:.3f}" for c in range(len(HCATS)) if cat_n[c] > 0)
        return (f" | val ES {tot / cnt:.4f} (" + " ".join(f"{g} {per[g] / cnt:.4f}" for g in GROUPS) + ")" +
                (f" | by history: {by}" if by else ""))

    out_dir = os.path.join(a.runs_dir, a.run)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a) | {"scales": scales}, open(os.path.join(out_dir, "args.json"), "w"), indent=1)
    w0 = m.prior.out.weight.detach().clone()
    print(f"step 0{validate()}")
    step, t0 = 0, time.time()
    while step < a.steps:
        for b in loader:
            b = to(b)
            G, kl = sample_rollouts(m, b, n, T, a.k, old_prior)
            fs, ft, hcat = batch_features(G, b, n, T, mpp)
            es, per = es_terms(fs, ft, scales, car_w(hcat) if a.balance != "none" else None)
            loss = es + a.lam * kl
            log = step % 50 == 49
            if log:                                           # gradient size and agreement of the feature groups
                gv = {g: torch.cat([x.flatten() for x in torch.autograd.grad(per[g], params, retain_graph=True)])
                      for g in GROUPS}
                gn = {g: gv[g].norm().item() for g in GROUPS}
                cos = {f"{g}-{h}": torch.nn.functional.cosine_similarity(gv[g], gv[h], dim=0).item()
                       for g, h in (("pos", "mass"), ("pos", "spread"), ("mass", "spread"))}
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if log:
                print(f"step {step} | ES {es.item():.4f} (" + " ".join(f"{g} {per[g].item():.4f}" for g in GROUPS) +
                      f") | KL {kl.item():.4f} | grad " + " ".join(f"{g} {gn[g]:.2e}" for g in GROUPS) +
                      " | cos " + " ".join(f"{k} {v:+.2f}" for k, v in cos.items()) +
                      f" | {(time.time() - t0) / step:.2f} s/step")
            if step % a.val_every == 0 or step == a.steps:
                print(f"step {step}{validate()}")
                torch.save(dict(s, model=m.state_dict(), es=dict(vars(a), scales=scales, steps_done=step)),
                           os.path.join(out_dir, "last.pt"))
            if step >= a.steps:
                break
    zc = m.prior.out.out_channels // 2
    dw = m.prior.out.weight.detach() - w0
    print(f"done: mu half changed by {dw[:zc].abs().max().item():.2e}, log-variance half by "
          f"{dw[zc:].abs().max().item():.2e} (max) | wrote {out_dir}/last.pt")


if __name__ == "__main__":
    main()
