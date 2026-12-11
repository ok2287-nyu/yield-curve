"""scripts/commit_probe.py: box fitting, commitment / diversity / accuracy / calibration scores, and an end-to-end run
on the synthetic recording."""
import os
import subprocess
import sys
import tempfile
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch

from commit_probe import car_kind, energy_score, expected_max, fit_box, step_scores


def _scene():
    fp = np.zeros((64, 64), np.float32); fp[30:34, 30:36] = 1
    region = np.zeros((64, 64), bool); region[18:46, 18:48] = True
    return fp, region


def test_expected_max_matches_enumeration():
    v = [0.1, 0.5, 0.3, 0.9, 0.2]
    for k in (1, 2, 3, 5):
        ref = np.mean([max(c) for c in combinations(v, k)])
        assert abs(expected_max(v, k) - ref) < 1e-12


def test_fit_box_finds_a_misplaced_solid_car():
    fp, region = _scene()
    y = np.zeros_like(fp); y[22:26, 24:30] = 1                      # same car, 8 px up and 6 px left
    s, (r, c) = fit_box(y, np.ones((4, 6), np.uint8), region)
    assert s == 24.0 and abs(r - 24) <= 1 and abs(c - 27) <= 1


def test_committed_samples_vs_hedged_samples():
    fp, region = _scene()
    right = fp.copy()
    wrong = np.zeros_like(fp); wrong[22:26, 30:36] = 1
    hedge = np.zeros_like(fp); hedge[22:34, 30:36] = 1 / 3           # same mass, smeared over both places
    com = step_scores(np.stack([right, wrong]), fp, region, 0.75)
    hed = step_scores(np.stack([hedge, hedge]), fp, region, 0.75)
    assert np.allclose(com["C"], 1.0) and np.all(hed["C"] < 0.5)      # solid car somewhere vs smear
    assert com["kept"].tolist() == [1.0, 0.0] and np.allclose(hed["kept"], 1 / 3)
    vb = lambda c: ((c - c.mean(0)) ** 2).sum(1).mean()
    assert vb(com["centre"]) > 5 and vb(hed["centre"]) < 1e-9         # committed samples differ, hedges do not
    assert hed["Vw"].mean() > com["Vw"].mean()                        # a hedge spreads within itself
    assert not com["missing"].any()


def test_energy_score_prefers_the_truth_and_rewards_spread():
    t = np.zeros(2)
    assert energy_score([[0, 0], [0, 0]], t) == 0.0
    assert energy_score([[3, 0], [3, 0]], t) > energy_score([[3, 0], [-3, 0]], t)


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
                        "--data_dir", raw, "--ckpt", ck, "--n_windows", "6", "--k", "4", "--batch", "4", "--out", out],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(out)
    assert len(d) == cfg.data.n_pred and d.n.iloc[0] > 0
    assert (d.oracle4 >= d.oracle2 - 1e-9).all() and (d.oracle2 >= d.oracle1 - 1e-9).all()
    assert (abs(d.oracle1 - d.kept) < 1e-6).all() and d.minADE.notna().all() and d.dC.notna().all()


def test_car_kind():
    n = 10
    assert car_kind(np.zeros(30), False, n) == "parked"
    assert car_kind(np.r_[np.zeros(n), np.linspace(0, 5, 20)], False, n) == "starter"
    assert car_kind(np.full(30, 7.0), True, n) == "lead" and car_kind(np.full(30, 7.0), False, n) == "moving"


def test_average_of_committed_samples_is_blurrier():
    fp, region = _scene()
    right = fp.copy()
    wrong = np.zeros_like(fp); wrong[22:26, 30:36] = 1
    sc = step_scores(np.stack([right, wrong]), fp, region, 0.75)
    av = step_scores(np.stack([right, wrong]).mean(0)[None], fp, region, 0.75)
    assert sc["C"].mean() - av["C"][0] > 0.4
