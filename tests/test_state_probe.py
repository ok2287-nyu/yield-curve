"""scripts/state_probe.py: the state rollouts, the probes' shape, the footprint scores, and an end-to-end run."""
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
from roundabout_wm.config import Config
from roundabout_wm.models.world_model import WMConfig, WorldModel
from state_probe import Probe, footprint_scores, rollout_states


def _batch(n, T):
    g = torch.Generator().manual_seed(0)
    return {"images": (torch.rand(2, n + T, 3, 64, 64, generator=g) > 0.9).float(),
            "actions": torch.randn(2, n + T - 1, 2, generator=g), "speed": torch.randn(2, n + T, 1, generator=g)}


def test_prior_rollout_matches_ladder_and_posterior_differs():
    cfg = Config()
    n, T = cfg.data.n_cond, 5
    b = _batch(n, T)
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=n)).eval()
    hs, gs = rollout_states(m, b, n, T, "prior")
    assert hs.shape[:2] == (2, T) and gs.shape == (2, T, 64, 64)
    assert torch.allclose(gs, scheduled_rollout(m, b, n, T, lambda s: "pmean"), atol=1e-5)
    hp, _ = rollout_states(m, b, n, T, "post")
    assert not torch.allclose(hp, hs)
    for kind in ("lin", "conv"):
        assert Probe(hs.shape[2], kind)(hs[:, 0]).shape == (2, 64, 64)


def test_footprint_scores():
    fp = np.zeros((64, 64), np.float32); fp[10:14, 10:20] = 1
    truth = fp.copy(); truth[40:44, 40:44] = 1
    assert footprint_scores(fp, fp, truth) == (1.0, 1.0)
    paint = np.ones_like(fp)
    kept, prec = footprint_scores(paint, fp, truth)
    assert kept == 1.0 and abs(prec - truth.sum() / paint.sum()) < 1e-6
    assert footprint_scores(np.zeros_like(fp), fp, truth)[0] == 0.0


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
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "state_probe.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpt", ck, "--n_train", "4", "--epochs", "1", "--n_windows", "6",
                        "--batch", "2"], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(os.path.join(os.path.dirname(ck), "state_probe.csv"))
    assert len(d) == cfg.data.n_pred
    for c in ("decoder@prior_kept", "lin_prior@prior_kept", "conv_mixed@post_kept", "d_refresh", "hn_prior"):
        assert d[c].notna().all(), c
