"""scripts/commit_probe.py: per-car scores of K sample pictures, and an end-to-end run on the synthetic recording."""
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

from commit_probe import car_scores


def test_committed_vs_hedged_samples():
    fp = np.zeros((64, 64), np.float32); fp[30:34, 30:36] = 1
    near = np.zeros((64, 64), bool); near[22:42, 22:44] = True
    right = fp.copy()
    wrong = np.zeros_like(fp); wrong[24:28, 30:36] = 1                 # a solid car, 8 px off
    hedge = np.zeros_like(fp); hedge[24:34, 30:36] = 0.4               # a faint smear over both places
    kept, peak, div = car_scores(np.stack([right, wrong]), fp, near)
    assert kept.tolist() == [1.0, 0.0] and peak.tolist() == [1.0, 1.0] and div > 1.5
    kept, peak, div = car_scores(np.stack([hedge, hedge]), fp, near)
    assert np.allclose(kept, 0.4) and np.allclose(peak, 0.4) and div == 0.0


def test_end_to_end_on_a_fake_recording():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    from roundabout_wm.models.world_model import WMConfig, WorldModel
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    wc = WMConfig(n_cond=cfg.data.n_cond)
    ck = os.path.join(root, "runs", "fake", "last.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats}, ck)
    out = os.path.join(root, "new_dir", "commit.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "commit_probe.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpt", ck, "--n_windows", "6", "--k", "3", "--batch", "4", "--out", out],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(out)
    assert len(d) == cfg.data.n_pred and (d.kept_best >= d.kept_sample - 1e-9).all() and d.n.iloc[0] > 0
