"""The global-latent experiment's path: v4's stage 2 (invariance with truth targets and abduction) with --z_global 32,
warm-started from a deterministic stage 1, then the planner imagining with it."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from roundabout_wm.models.world_model import WMConfig, WorldModel
from test_invariance import _setup as inv_setup


def test_v4_recipe_with_global_latent_trains_and_plans():
    S = inv_setup()
    run = os.path.join(S["root"], "runs_zg")
    env = dict(os.environ, PYTHONPATH=ROOT)
    base = [sys.executable, os.path.join(ROOT, "scripts", "train_wm.py"), "--cache", S["cache"], "--runs_dir", run,
            "--steps", "2", "--batch", "4", "--workers", "0", "--val_every", "1000", "--val_batches", "1"]
    r = subprocess.run(base + ["--run", "det", "--deterministic"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    r = subprocess.run(base + ["--run", "zg", "--init_from", os.path.join(run, "det", "last.pt"), "--z_global", "32",
                               "--pz_init_scale", "0.01", "--inv_weight", "0.1", "--inv_target", "truth",
                               "--inv_masks", S["inv"]], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    ck = torch.load(os.path.join(run, "zg", "last.pt"), map_location="cpu")
    assert ck["wm_cfg"]["z_global"] == 32
    m = WorldModel(WMConfig(**ck["wm_cfg"])).eval()
    m.load_state_dict(ck["model"])
    assert m.zero_z(3, "cpu").shape == (3, 32)
    # the planner imagines with it (prior samples of the right shape, epistemic term finite)
    from test_drive_video import _setup as env_setup
    from roundabout_wm.controller.planner import ModelPlanner
    E = env_setup()
    pl = ModelPlanner(m, ck["stats"], E["cfg"], samples=2, masks=2)
    obs = E["env"].reset(E["w"])
    pl.reset(E["env"])
    paths, cm = pl.score(obs)
    assert torch.isfinite(cm["total"]).all() and torch.isfinite(cm["epistemic"]).all()
