"""scripts/drive_video.py: the imagination panel uses exactly the planner's warm-up and the executed actions, and the
script writes a video on the synthetic recording."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import fake_round
from drive_video import anchor_states, executed_paths, imagination, imag_image, run_recorded
from roundabout_wm.controller.imagine import imagine
from roundabout_wm.controller.planner import ModelPlanner
from roundabout_wm.controller.replay import Constant, ReplayEnv
from roundabout_wm.dataset import compute_stats
from roundabout_wm.models.world_model import WMConfig, WorldModel

_S = {}


def _setup():
    if not _S:
        root = tempfile.mkdtemp()
        cfg, raw, cache = fake_round.make(root)
        stats = compute_stats(cache, [0], cfg)
        env = ReplayEnv(cache, raw, [0], cfg, stats=stats, horizon=12)
        torch.manual_seed(0)
        m = WorldModel(WMConfig(n_cond=cfg.data.n_cond)).eval()
        ck = os.path.join(root, "runs", "fake", "last.pt")
        os.makedirs(os.path.dirname(ck))
        torch.save({"model": m.state_dict(), "wm_cfg": vars(m.cfg), "stats": stats}, ck)
        _S.update(root=root, cfg=cfg, raw=raw, cache=cache, stats=stats, env=env, m=m, ck=ck,
                  w=fake_round.ego_window(env))
    return _S


def test_anchor_state_equals_the_planners_own_state_in_closed_loop():
    """Re-building the buffers after the episode gives the same h the planner had at that step, and the executed
    paths are the controller's real states and actions."""
    S = _setup()
    env, cfg, m = S["env"], S["cfg"], S["m"]
    live = ModelPlanner(m, S["stats"], cfg, samples=1, masks=1)
    obs = env.reset(S["w"]); live.reset(env)
    hs = []
    while not env.done:
        a = live.act(env, obs)                              # act() observes, then warms: record that h
        hs.append(live.warm()[0])
        obs = env.step(a)
    env2 = ReplayEnv(S["cache"], S["raw"], [0], cfg, stats=S["stats"], horizon=12)
    steps = run_recorded(env2, ModelPlanner(m, S["stats"], cfg, samples=1, masks=1), S["w"])
    buf = ModelPlanner(m, S["stats"], cfg, samples=1, masks=1)
    for t_a in (0, 3, 7):
        h, _ = anchor_states(buf, env2, steps, t_a)
        assert torch.allclose(h, hs[t_a], atol=1e-5), t_a
    paths, K = executed_paths(env2, 3, 5)
    assert K == 5 and paths["state"].shape == (1, 6, 4)
    L = env2.log
    assert np.isclose(paths["state"][0, 0, 3], L[3]["v"]) and np.isclose(paths["acc"][0, 0], L[4]["acc"])
    # the kinematics agree with the log: x after the first executed step is the logged x
    assert np.isclose(paths["state"][0, 1, 0], L[4]["x"])


def test_imagination_matches_imagine_at_each_anchor_and_reanchors():
    S = _setup()
    env, cfg, m = S["env"], S["cfg"], S["m"]
    steps = run_recorded(env, Constant(0.0), S["w"])
    T_ep = len(steps)
    imag, anchor_of = imagination(m, S["stats"], cfg, env, steps, reanchor=5, samples=3, seed=7)
    assert imag.shape == (T_ep, 3, 64, 64)
    assert anchor_of[1] == 0 and anchor_of[5] == 0 and anchor_of[6] == 5 and anchor_of[T_ep - 1] == 5 * ((T_ep - 2) // 5)
    buf = ModelPlanner(m, S["stats"], cfg, samples=1, masks=1)
    h, prev = anchor_states(buf, env, steps, 5)
    paths, K = executed_paths(env, 5, 5)
    g = imagine(m, h, paths, S["stats"], cfg, n_samples=3, n_masks=1, seed=7 + 5, prev0=prev)["green"]
    assert np.allclose(imag[6:6 + K], g[0, :, 0].permute(1, 0, 2, 3).numpy(), atol=1e-6)
    assert np.allclose(imag[0, 0], steps[0]["obs"]["image"][1] / 255.0)
    rgb = imag_image(imag[3], steps[3]["obs"]["image"], "samples")
    assert rgb.shape == (129, 129, 3) and imag_image(imag[3], steps[3]["obs"]["image"], "mean").shape == (64, 64, 3)


def test_video_end_to_end():
    S = _setup()
    env = dict(os.environ, PYTHONPATH=ROOT)
    out = os.path.join(S["root"], "vid")
    for extra in ([], ["--reactive"]):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "drive_video.py"), "--cache", S["cache"],
                            "--data_dir", S["raw"], "--controller", "mpc:fake", "--ckpts", S["ck"], "--samples", "1",
                            "--masks", "1", "--windows", str(S["w"]), "--horizon", "8", "--split", "test",
                            "--out_dir", out] + extra, capture_output=True, text=True, env=env, cwd=S["root"])
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
        stem = os.path.join(out, f"mpc_fake_w{S['w']}{'_react' if extra else ''}")
        for ext in (".mp4", ".gif", "_sheet.png"):
            assert os.path.getsize(stem + ext) > 1000, ext
