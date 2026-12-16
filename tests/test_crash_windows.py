"""scripts/crash_windows.py: crash-set bookkeeping, and a shadowed rerun on a fake recording."""
import json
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

from crash_windows import crash_sets, summarise
from roundabout_wm.models.world_model import WMConfig, WorldModel


def test_crash_sets_and_summary():
    d = pd.DataFrame(dict(policy=["mpc:A", "mpc:B"] * 4, window=[1, 1, 2, 2, 3, 3, 4, 4],
                          col_front=[True, False, False, True, True, True, False, False],
                          t_front=[2.0, np.nan, np.nan, 3.0, 1.0, 1.2, np.nan, np.nan]))
    s, n = crash_sets(d, "A", "B")
    assert n == 4 and list(s["a_only"].index) == [1] and list(s["b_only"].index) == [2] and list(s["both"].index) == [3]
    steps = pd.DataFrame(dict(window=[1, 1, 1], t=[5, 9, 10], t_col=[2.0] * 3, pick=["go", "go", "coast"],
                              shadow_pick=["go", "brake", "brake"], d_risk_go=[0.1, 0.2, 0.0], s_risk_go=[0.5, 0.1, 0.0],
                              d_risk_coast=[0.0, 0.0, 0.3], s_risk_coast=[0.0, 0.0, 0.9]))
    out = summarise(steps, dt=0.2, window_s=1.0)              # steps at t >= 1.0 s: t = 5, 9, 10
    assert out["steps"] == 3 and abs(out["shadow_differs"] - 2 / 3) < 1e-9 and abs(out["shadow_riskier"] - 2 / 3) < 1e-9


def test_shadowed_rerun_on_a_fake_recording():
    import fake_round
    from roundabout_wm.controller.replay import ReplayEnv
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    split = json.load(open(os.path.join(cache, "split.json")))["val"]
    env = ReplayEnv(cache, raw, split, cfg, stats=stats, horizon=4)
    w = fake_round.ego_window(env)
    cks = []
    for name in ("A", "B"):
        torch.manual_seed(len(cks))
        m = WorldModel(WMConfig(n_cond=cfg.data.n_cond)).eval()
        ck = os.path.join(root, "runs", name, "last.pt")
        os.makedirs(os.path.dirname(ck))
        torch.save({"model": m.state_dict(), "wm_cfg": vars(m.cfg), "stats": stats}, ck)
        cks.append(ck)
    closed = os.path.join(root, "closed.csv")
    pd.DataFrame(dict(policy=["mpc:A", "mpc:B"], window=[w, w], col_front=[True, False],
                      t_front=[0.4, np.nan])).to_csv(closed, index=False)
    out = os.path.join(root, "steps.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "crash_windows.py"), "--closed", closed,
                        "--a", "A", "--b", "B", "--rerun", "--cache", cache, "--data_dir", raw, "--ckpts", *cks,
                        "--horizon", "4", "--plan_T", "3", "--samples", "1", "--masks", "2", "--out", out],
                       capture_output=True, text=True, cwd=root, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    st = pd.read_csv(out)
    assert len(st) > 0 and (st.window == w).all() and (st.driver == "A").all()
    assert {"pick", "shadow_pick", "d_risk_go", "s_risk_go"} <= set(st.columns)
    # control: the same window, but neither model crashed in the CSV -> rerun as a control with A driving
    pd.DataFrame(dict(policy=["mpc:A", "mpc:B"], window=[w, w], col_front=[False, False],
                      t_front=[np.nan, np.nan])).to_csv(closed, index=False)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "crash_windows.py"), "--closed", closed,
                        "--a", "A", "--b", "B", "--rerun", "--control", "3", "--cache", cache, "--data_dir", raw,
                        "--ckpts", *cks, "--horizon", "4", "--plan_T", "3", "--samples", "1", "--masks", "2",
                        "--window_s", "10", "--out", out],
                       capture_output=True, text=True, cwd=root, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    st = pd.read_csv(out)
    assert set(st.set) == {"control"} and (st.driver == "A").all() and "control window" in r.stdout


def test_mcnemar_and_cluster_bootstrap():
    from crash_windows import cluster_bootstrap_diff, mcnemar_exact
    assert abs(mcnemar_exact(12, 1) - 0.0034) < 1e-3 and abs(mcnemar_exact(10, 0) - 0.0020) < 1e-3   # reviewer's values
    assert mcnemar_exact(3, 3) == 1.0 and mcnemar_exact(0, 0) == 1.0
    xa, xb = np.array([0.6, 0.5, 0.55, 0.5]), np.array([0.3, 0.25, 0.2, 0.3, 0.3])
    d, ci = cluster_bootstrap_diff(xa, xb, np.arange(4), np.arange(5), n_boot=500)
    assert abs(d - (xa.mean() - xb.mean())) < 1e-12 and ci[0] > 0 and ci[0] <= d <= ci[1]


def test_from_steps_summarises_without_a_rerun():
    root = tempfile.mkdtemp()
    closed = os.path.join(root, "c.csv")
    pd.DataFrame(dict(policy=["mpc:A", "mpc:B"] * 3, window=[1, 1, 2, 2, 3, 3], rec=[0, 0, 0, 0, 1, 1],
                      col_front=[True, False, False, False, False, False],
                      t_front=[1.0, np.nan, np.nan, np.nan, np.nan, np.nan])).to_csv(closed, index=False)
    rows = []
    for w, st, picks in ((1, "a_only", ["go", "go"]), (2, "control", ["coast", "coast"]), (3, "control", ["go", "go"])):
        for t, sp in zip((3, 4), picks):
            rows.append(dict(set=st, window=w, driver="A", t_col=1.0, reproduced=True, t=t, pick="go", shadow_pick=sp,
                             d_risk_go=1.0, s_risk_go=2.0))
    steps = os.path.join(root, "s.csv")
    pd.DataFrame(rows).to_csv(steps, index=False)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "crash_windows.py"), "--closed", closed,
                        "--a", "A", "--b", "B", "--from_steps", steps, "--window_s", "1.0"],
                       capture_output=True, text=True, cwd=root, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "per-window disagreement: crash windows 0.00 (n 1) vs control 0.50 (n 2)" in r.stdout
    assert "resampling recordings" in r.stdout and "McNemar" in r.stdout
