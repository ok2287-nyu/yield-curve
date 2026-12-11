"""scripts/latent_oracle.py and scripts/compare_cars.py."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

from compare_cars import paired
from ladder import scheduled_rollout
from latent_oracle import free_steps, optimise, rollout_u
from roundabout_wm.config import Config
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel


def _setup(T=5):
    cfg = Config()
    n = cfg.data.n_cond
    g = torch.Generator().manual_seed(0)
    b = {"images": (torch.rand(2, n + T, 3, 64, 64, generator=g) > 0.9).float(),
         "actions": torch.randn(2, n + T - 1, 2, generator=g), "speed": torch.randn(2, n + T, 1, generator=g)}
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=n)).eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m, b, n, T


def test_free_steps():
    assert free_steps("first", 20) == [0] and free_steps("second", 20) == [0, 5, 10, 15]
    assert free_steps("all", 3) == [0, 1, 2]


def test_zero_u_is_the_prior_mean_and_optimising_fits_better():
    m, b, n, T = _setup()
    with torch.no_grad():
        g0 = rollout_u(m, b, n, T, torch.zeros(1), [])
    assert torch.allclose(g0, scheduled_rollout(m, b, n, T, lambda s: "pmean"), atol=1e-5)
    truth = b["images"][:, n:n + T, GREEN].float()
    g, mag = optimise(m, b, n, T, list(range(T)), iters=15, lr=0.1, lam=1e-3)
    assert ((g - truth) ** 2).mean() < ((g0.clamp(0, 1) - truth) ** 2).mean()
    assert mag.shape == (2,) and (mag > 0).all()


def test_paired_bootstrap():
    a = pd.DataFrame(dict(window=range(50), x=np.zeros(50)))
    b = pd.DataFrame(dict(window=range(50), x=np.full(50, 0.3)))
    nn, mean, lo, hi = paired(a, b, "x")
    assert nn == 50 and abs(mean - 0.3) < 1e-9 and lo <= mean <= hi


def test_end_to_end_on_a_fake_recording():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    wc = WMConfig(n_cond=cfg.data.n_cond)
    ck = os.path.join(root, "runs", "fake", "last.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats}, ck)
    out = os.path.join(root, "x", "oracle.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "latent_oracle.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpt", ck, "--n_windows", "4", "--iters", "3", "--batch", "4",
                        "--out", out], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(out)
    assert set(d.variant) == {"prior_mean", "first", "second", "all"}
    cars = os.path.join(root, "y", "c.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "commit_probe.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpt", ck, "--n_windows", "4", "--k", "2", "--batch", "4", "--out", cars],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr[-3000:]
    per = cars[:-4] + "_cars.csv"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "compare_cars.py"), per, per],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0 and "kept +0.00" in r.stdout, r.stdout + r.stderr
