"""Look at imagined futures side by side: several checkpoints on the same windows, same noise. (CPU or GPU; images
contain rounD: keep them on HPC / your own machine, never share or upload them.)

    python scripts/compare_sheet.py --cache ../round_cache \
        --ckpts runs/ab_inv4_01/last.pt runs/e1mu_A/last.pt runs/e1mu_B/last.pt --names v4 E1muA E1muB \
        --cars runs/encoder_eval/commit_v4c/commit_probe_cars.csv --kind lead --n 4 --out_dir runs/compare_sheets

One PNG per window. Columns: the last warm-up frame, then +1 / +2 / +3 / +4 s (--times). Rows:
    truth                the recorded future
    <name> | mean        that checkpoint's prior-mean rollout (z = mu every step)
    <name> | sample j    prior-sample rollouts; sample j uses the SAME noise seed for every checkpoint
Red = road (from the recorded frames, as context), blue = ego, green = road users (the model's prediction).
Windows: --windows (val dataset indices), or --n drawn from a commit_probe *_cars.csv (optionally one --kind:
parked / starter / lead / moving), or --n drawn at random from the split.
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

from inspect_wm import compose, labelled_grid, to_img
from ladder import scheduled_rollout
from roundabout_wm.config import Config
from roundabout_wm.dataset import RounDWindows
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel


def pick_windows(a, n_total):
    if a.windows:
        return [int(w) for w in a.windows], {}
    rng = np.random.default_rng(a.seed)
    if a.cars:
        d = pd.read_csv(a.cars)
        if a.kind:
            d = d[d.kind == a.kind]
        d = d.drop_duplicates("window")
        rows = d.iloc[rng.choice(len(d), min(a.n, len(d)), replace=False)]
        return rows.window.astype(int).tolist(), dict(zip(rows.window.astype(int), rows.kind))
    return sorted(int(i) for i in rng.choice(n_total, min(a.n, n_total), replace=False)), {}


@torch.no_grad()
def rollouts(m, b, n, T, k, seed):
    """-> list of (label suffix, greens (T, 64, 64)): prior mean, then k prior samples with fixed seeds."""
    out = [("mean", scheduled_rollout(m, b, n, T, lambda s: "pmean")[0])]
    for j in range(k):
        torch.manual_seed(seed + j)
        out.append((f"sample {j + 1}", scheduled_rollout(m, b, n, T, lambda s: "prior")[0]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--names", nargs="+", default=None)
    p.add_argument("--split", default="val")
    p.add_argument("--windows", nargs="+", default=None)
    p.add_argument("--cars", default=None, help="commit_probe *_cars.csv to pick windows from (with --kind)")
    p.add_argument("--kind", default=None, choices=["parked", "starter", "lead", "moving"])
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--k", type=int, default=2, help="prior samples per checkpoint")
    p.add_argument("--times", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="runs/compare_sheets")
    a = p.parse_args()
    names = a.names or [os.path.basename(os.path.dirname(os.path.abspath(c))) for c in a.ckpts]
    if len(names) != len(a.ckpts):
        raise SystemExit("--names must match --ckpts")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    n, T = cfg.data.n_cond, cfg.data.n_pred
    steps = [int(round(t / cfg.data.dt)) for t in a.times]
    if max(steps) > T or min(steps) < 1:
        raise SystemExit(f"--times must lie in (0, {T * cfg.data.dt:.1f}] s")
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    models = []
    for ck in a.ckpts:
        s = torch.load(ck, map_location=dev)
        m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
        m.load_state_dict(s["model"])
        models.append((m, s["stats"]))
    ds = RounDWindows(a.cache, split, cfg, models[0][1], n_pred=T)
    wins, kinds = pick_windows(a, len(ds))
    os.makedirs(a.out_dir, exist_ok=True)
    for w in wins:
        item = ds[w]
        b = {k: v[None].to(dev) for k, v in item.items()}
        imgs = b["images"][0].cpu().float()                               # (n+T, 3, 64, 64)
        cols = [n - 1] + [n - 1 + s_ for s_ in steps]                     # frame indices: last warm-up, then horizons
        road, ego = imgs[cols, 0:1], imgs[cols, 2:3]

        def row(greens_at_cols):
            return to_img(compose(greens_at_cols, road, ego))

        rows, labels = [row(imgs[cols, GREEN:GREEN + 1])], ["truth"]
        for (m, _), name in zip(models, names):
            for lab, g in rollouts(m, b, n, T, a.k, a.seed):
                g = g.cpu().float().clamp(0, 1)                           # (T, 64, 64); g[s-1] = frame n-1+s
                frames = torch.stack([imgs[n - 1, GREEN]] + [g[s_ - 1] for s_ in steps])[:, None]
                rows.append(row(frames)); labels.append(f"{name} | {lab}")
        grid = labelled_grid(rows, labels, [0.0] + list(a.times))
        kind = f"_{kinds[w]}" if w in kinds else ""
        path = os.path.join(a.out_dir, f"w{w}{kind}.png")
        grid.save(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
