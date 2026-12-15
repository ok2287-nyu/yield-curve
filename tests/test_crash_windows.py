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
