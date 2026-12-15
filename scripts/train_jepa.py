"""J1: frozen-target JEPA-style dynamics. Does predicting future ENCODER EMBEDDINGS, instead of future pixels, make
deterministic dynamics keep cars better? (GPU or CPU)

    # 1. dynamics: start from the stage-1 deterministic model, learn to predict embeddings (decoder unused)
    python scripts/train_jepa.py --cache ../round_cache --ckpt runs/cnn_det/best.pt --mode dyn --run j1_dyn
    # 2. readout: freeze those dynamics, retrain only the decoder on its own open-loop states (pixels)
    python scripts/train_jepa.py --cache ../round_cache --ckpt runs/j1_dyn/last.pt --mode decoder --run j1
    # control: the SAME decoder retraining on the original stage-1 dynamics
    python scripts/train_jepa.py --cache ../round_cache --ckpt runs/cnn_det/best.pt --mode decoder --run s1_dec
    # (optional) how predictable are embeddings from stage-1's own states? train only the head
    python scripts/train_jepa.py --cache ../round_cache --ckpt runs/cnn_det/best.pt --mode probe --run s1_probe

Target: s_t = E(x_t), the model's own encoder output (C x 8 x 8), FROZEN (no EMA, no collapse risk), normalised per
channel with statistics measured at the start. Prediction: s_hat_t = P(h_t), a small conv head on the recurrent state.
Rollouts are open loop over the whole horizon (no future frame enters the transition; z = 0, deterministic).
    dyn      trains the transition (pred, action map, P_e, P_z) + P on  mean_t || (P(h_t) - sg(s_t)) / std ||^2
    probe    trains only P on the same loss, dynamics frozen (a baseline for the embedding error)
    decoder  trains only the decoder on pixel MSE of open-loop rollouts, dynamics frozen (a readout for pictures and
             the usual probes; the same protocol for J1 and the stage-1 control, so decoder quality does not confound)
Validation prints the embedding error as a fraction of the target variance (FVU) at 1 / 2 / 4 s (dyn, probe) or
the pixel MSE (decoder). No v4 counterfactual loss on either side: compare J1 against stage 1, not against v4.
Saves runs/<run>/last.pt in the usual format (the head under "jepa"), so ladder.py / commit_probe.py run on it.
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
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel

REPORT = (5, 10, 20)


class Head(nn.Module):
    """h (C, 8, 8) -> predicted embedding (C, 8, 8)."""

    def __init__(self, C):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(C, C, 1))

    def forward(self, h):
        return self.net(h)


def dynamics_params(m):
    return [*m.pred.parameters(), *m.A.parameters(), *m.P_e.parameters(), *m.P_z.parameters()]


def rollout_states(m, b, n, T, grad):
    """Open-loop deterministic rollout. -> states (B, T, C, 8, 8) [h after each step], greens (B, T, 64, 64)."""
    imgs, act, spd = b["images"], b["actions"], b["speed"]
    with torch.set_grad_enabled(grad):
        with torch.no_grad():
            e = m.encode(imgs[:, :n])
        h, _ = m.warmup(e, act, spd)
        z = m.zero_z(imgs.shape[0], imgs.device)
        prev, hs, gs = imgs[:, n - 1, GREEN:GREEN + 1], [], []
        for k in range(T):
            i = n - 1 + k
            h, g = m.rollout_step(h, z, act[:, i], spd[:, i], None, prev)
            hs.append(h); gs.append(g); prev = g
    return torch.stack(hs, 1), torch.stack(gs, 1)[:, :, 0].float()


def target_embeddings(enc_model, b, n, T):
    with torch.no_grad():
        return enc_model.encode(b["images"][:, n:n + T]).float()           # (B, T, C, 8, 8)


def embed_loss(head, H, S, mean, std):
    """The head predicts the per-channel standardised target; squared error averaged over channels and cells, so a
    constant (mean) prediction scores ~1 (fraction of variance unexplained). -> (B, T)."""
    pred = head(H.flatten(0, 1)).unflatten(0, H.shape[:2]).float()
    return ((pred - (S - mean) / std) ** 2).mean((2, 3, 4))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--mode", required=True, choices=["dyn", "probe", "decoder"])
    p.add_argument("--run", required=True)
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--steps", type=int, default=None, help="default: dyn 8000, probe 2000, decoder 3000")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: dyn 1e-4, probe 1e-3, decoder 3e-4")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--val_every", type=int, default=500)
    p.add_argument("--val_windows", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    steps = a.steps or dict(dyn=8000, probe=2000, decoder=3000)[a.mode]
    lr = a.lr or dict(dyn=1e-4, probe=1e-3, decoder=3e-4)[a.mode]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    cfg = Config()
    n, T = cfg.data.n_cond, cfg.data.n_pred
    s = torch.load(a.ckpt, map_location=dev)
    m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()                 # eval: no dropout anywhere
    m.load_state_dict(s["model"])
    if not m.cfg.deterministic or m.cfg.reencode:
        raise SystemExit("J1: start from a deterministic (stage-1) model without reencode")
    for q in m.parameters():
        q.requires_grad_(False)
    enc_model = copy.deepcopy(m).eval()                                    # frozen target encoder
    C = m.cfg.hidden
    head = Head(C).to(dev)
    if "jepa" in s and s["jepa"].get("head"):
        head.load_state_dict(s["jepa"]["head"])
    if a.mode == "dyn":
        params = dynamics_params(m) + list(head.parameters())
    elif a.mode == "probe":
        params = list(head.parameters())
    else:
        params = list(m.dec.parameters())
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    splits = json.load(open(os.path.join(a.cache, "split.json")))
    tr = RounDWindows(a.cache, splits["train"], cfg, s["stats"], n_pred=T)
    va = RounDWindows(a.cache, splits["val"], cfg, s["stats"], n_pred=T)
    vidx = np.random.default_rng(a.seed).choice(len(va), min(a.val_windows, len(va)), replace=False)
    loader = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        generator=torch.Generator().manual_seed(a.seed))
    vloader = DataLoader(Subset(va, vidx), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    to = lambda b: {k: v.to(dev) for k, v in b.items()}

    mean = std = None
    if a.mode != "decoder":                                                # per-channel target statistics
        acc = []
        for j, b in enumerate(loader):
            if j >= 8:
                break
            acc.append(target_embeddings(enc_model, to(b), n, T).transpose(1, 2).flatten(2))   # (B, C, T*64)
        x = torch.cat([t.transpose(0, 1).flatten(1) for t in acc], 1)                      # (C, N)
        mean = x.mean(1).view(1, 1, C, 1, 1); std = x.std(1).clamp_min(1e-6).view(1, 1, C, 1, 1)

    def step_loss(b, grad):
        if a.mode == "decoder":
            with torch.no_grad():
                H, _ = rollout_states(m, b, n, T, grad=False)
            prev, gs = b["images"][:, n - 1, GREEN:GREEN + 1], []
            for k in range(T):
                g = m.decode(H[:, k], prev); gs.append(g); prev = g
            G = torch.stack(gs, 1)[:, :, 0].float()
            return ((G - b["images"][:, n:n + T, GREEN].float()) ** 2).mean((2, 3))          # (B, T)
        H, _ = rollout_states(m, b, n, T, grad=(a.mode == "dyn"))
        return embed_loss(head, H, target_embeddings(enc_model, b, n, T), mean, std)          # (B, T) FVU-like

    def validate():
        tot, cnt = torch.zeros(T), 0
        with torch.no_grad():
            for b in vloader:
                b = to(b)
                tot += step_loss(b, False).sum(0).cpu(); cnt += len(b["images"])
        v = tot / cnt
        name = "pixel mse" if a.mode == "decoder" else "embedding FVU"
        return f"val {name} " + " ".join(f"{t * cfg.data.dt:.0f}s {v[t - 1]:.4f}" for t in REPORT) + f" | all {v.mean():.4f}"

    out_dir = os.path.join(a.runs_dir, a.run)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a) | {"start_ckpt": a.ckpt, "steps": steps, "lr": lr}, open(os.path.join(out_dir, "args.json"), "w"),
              indent=1)
    print(f"J1 {a.mode} from {a.ckpt} | {sum(q.numel() for q in params)} trainable | lr {lr} | {steps} steps | {dev}")
    print(f"step 0 | {validate()}")
    step, t0 = 0, time.time()

    def save():
        torch.save(dict(s, model=m.state_dict(), jepa=dict(vars(a), mode=a.mode, steps_done=step,
                                                          head=head.state_dict() if a.mode != "decoder" else
                                                          s.get("jepa", {}).get("head"))),
                   os.path.join(out_dir, "last.pt"))

    while step < steps:
        for b in loader:
            b = to(b)
            loss = step_loss(b, True).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} | loss {loss.item():.5f} | {(time.time() - t0) / step:.3f} s/step")
            if step % a.val_every == 0 or step == steps:
                print(f"step {step} | {validate()}")
                save()
            if step >= steps:
                break
    print(f"done | wrote {out_dir}/last.pt")


if __name__ == "__main__":
    main()
