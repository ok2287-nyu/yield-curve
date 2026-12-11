"""scripts/removal_probe.py: target choice, erasing a car from a frame, where a state difference sits, and the
prior-mean rollout with states (same pictures as the ladder's roll_pmean)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import numpy as np
import torch

from ladder import scheduled_rollout
from removal_probe import cell_of, erase, local_share, pick_target, pmean_rollout
from roundabout_wm.config import Config
from roundabout_wm.models.world_model import WMConfig, WorldModel


def test_pick_target_prefers_a_qualifying_lead():
    T = 4
    car = lambda i, seen=True, lead=False, a=10.0: dict(id=i, seen=seen, lead=lead, area=np.full(T, a))
    cars = [car(1, a=30.0), car(2, lead=True), car(3, seen=False, a=50.0)]
    assert pick_target(cars, {1, 2, 3}, 4.0) == 1                  # the lead
    assert pick_target(cars, {1, 3}, 4.0) == 0                     # lead not in the whole warm-up: the largest seen
    cars[0]["area"][2] = 1.0
    assert pick_target(cars, {1, 3}, 4.0) is None                  # leaves the view; 3 is not seen


def test_erase_keeps_overlapping_cars_and_everything_else():
    g = np.zeros((64, 64), np.float32)
    tgt = np.zeros_like(g); tgt[10:14, 10:20] = 1
    oth = np.zeros_like(g); oth[12:16, 18:24] = 1; oth[40:44, 40:44] = 1
    g = np.maximum(tgt, oth)
    out = erase(g, tgt, oth)
    assert out[10:12, 10:18].sum() == 0                             # the target is gone
    assert out[12:16, 18:24].min() == 1 and out[40:44, 40:44].min() == 1   # the others are untouched


def test_cell_and_local_share():
    fp = np.zeros((64, 64), np.float32); fp[50:54, 20:24] = 1
    assert cell_of(fp) == (6, 2) and cell_of(np.zeros_like(fp)) is None
    dh = np.zeros((4, 8, 8), np.float32); dh[:, 6, 2] = 1.0
    assert abs(local_share(dh, (6, 2)) - 1) < 1e-9
    assert abs(local_share(np.ones((4, 8, 8), np.float32), (4, 4)) - 9 / 64) < 1e-9


def test_pmean_rollout_matches_ladder():
    cfg = Config()
    n, T = cfg.data.n_cond, 5
    g = torch.Generator().manual_seed(0)
    b = {"images": (torch.rand(2, n + T, 3, 64, 64, generator=g) > 0.9).float(),
         "actions": torch.randn(2, n + T - 1, 2, generator=g), "speed": torch.randn(2, n + T, 1, generator=g)}
    for kw in ({}, {"deterministic": True}, {"z_global": 8}):
        torch.manual_seed(0)
        m = WorldModel(WMConfig(n_cond=n, **kw)).eval()
        hs, gs = pmean_rollout(m, b, n, T)
        assert hs.shape[:2] == (2, T + 1) and gs.shape == (2, T, 64, 64)
        ref = scheduled_rollout(m, b, n, T, lambda s: "pmean")
        assert torch.allclose(gs, ref, atol=1e-5), kw


def test_end_to_end_on_a_fake_recording():
    """The whole script on the synthetic straight road: the leader is in every warm-up frame and stays in view, so
    every window gets a target; at step 0 the state difference is the reference (dh = 1)."""
    import subprocess
    import tempfile
    import pandas as pd
    import fake_round
    from roundabout_wm.dataset import compute_stats
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    wc = WMConfig(n_cond=cfg.data.n_cond)
    ck = os.path.join(root, "runs", "fake", "last.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats}, ck)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "removal_probe.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpts", ck, "--n_windows", "6", "--batch", "4"],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(os.path.join(os.path.dirname(ck), "removal_probe.csv"))
    assert len(d) == cfg.data.n_pred + 1 and d.n.iloc[0] > 0
    assert abs(d.dh.iloc[0] - 1) < 1e-6 and d.drawn.iloc[1:].notna().all()
