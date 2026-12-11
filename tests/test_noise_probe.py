"""scripts/noise_probe.py: the alpha rollout (alpha 0 = prior mean, alpha 1 = a prior sample with the given noise),
the per-cell sigma summary, and an end-to-end run on the synthetic recording."""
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

from ladder import scheduled_rollout
from noise_probe import alpha_rollout, sigma_at
from roundabout_wm.config import Config
from roundabout_wm.models.world_model import WMConfig, WorldModel


def test_alpha_rollout_limits():
    cfg = Config()
    n, T = cfg.data.n_cond, 4
    g = torch.Generator().manual_seed(0)
    b = {"images": (torch.rand(2, n + T, 3, 64, 64, generator=g) > 0.9).float(),
         "actions": torch.randn(2, n + T - 1, 2, generator=g), "speed": torch.randn(2, n + T, 1, generator=g)}
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=n)).eval()
    zs = m.prior_params(m.warmup(m.encode(b["images"][:, :n]), b["actions"], b["speed"])[0])[0].shape
    eps = [torch.randn(zs, generator=g) for _ in range(T)]
    g0 = alpha_rollout(m, b, n, T, eps, 0.0)
    assert torch.allclose(g0, scheduled_rollout(m, b, n, T, lambda s: "pmean").clamp(0, 1), atol=1e-5)
    g1, hs, lvp, lvq = alpha_rollout(m, b, n, T, eps, 1.0, keep_states=True)
    assert len(hs) == T + 1 and len(lvp) == T + 1 and torch.isnan(lvq[-1]).all() and not torch.isnan(lvq[0]).any()
    assert not torch.allclose(g0, g1) and torch.allclose(g1, alpha_rollout(m, b, n, T, eps, 1.0))


def test_sigma_at():
    lv = np.zeros((10, 8, 8)); lv[:, 3, 4] = np.log(np.linspace(0.1, 1.0, 10) ** 2)
    mean, p10, p90 = sigma_at(lv, (3, 4))
    assert abs(mean - 0.55) < 1e-9 and p10 < mean < p90
    assert sigma_at(np.zeros((4, 8, 8)), (0, 0)) == (1.0, 1.0, 1.0)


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
    out = os.path.join(root, "x", "noise.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "noise_probe.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpt", ck, "--n_windows", "6", "--k", "3", "--m", "3",
                        "--alphas", "0", "1", "--batch", "4", "--out", out], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(out)
    assert set(d.part) == {"sigma", "one_step", "scaling"}
    sc = d[d.part == "scaling"]
    assert (sc[sc.alpha == 0].Vb.abs() < 1e-9).all()                     # the prior mean: one rollout, no spread
