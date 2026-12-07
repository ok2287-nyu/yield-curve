"""--transition sum (gate-free Pred) and its combination with --residual: defaults unchanged, old checkpoints load,
the state's scale stays fixed over long rollouts, the v4 recipe (abduction invariance loss, truth target) trains."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import torch

from roundabout_wm.models.world_model import ConvGRUCell, SumCell, WMConfig, WorldModel
from test_invariance import _setup as inv_setup
from test_world_model import N_COND, _batch

N_PRED = 4


def test_default_is_the_gru_and_old_checkpoints_load():
    assert WMConfig().transition == "gru"
    torch.manual_seed(0)
    old = WorldModel(WMConfig(n_cond=N_COND))
    assert isinstance(old.pred, ConvGRUCell)
    cfg = {k: v for k, v in vars(old.cfg).items() if k != "transition"}      # a checkpoint saved before the flag
    m = WorldModel(WMConfig(**cfg))
    m.load_state_dict(old.state_dict())
    assert isinstance(m.pred, ConvGRUCell)


def test_sum_cell_matches_the_gru_size_and_is_gate_free():
    g, s = ConvGRUCell(256), SumCell(256)
    n_g, n_s = (sum(p.numel() for p in c.parameters()) for c in (g, s))
    assert abs(n_s - n_g) / n_g < 0.01
    assert not any("gate" in k or "conv_h" in k for k, _ in s.named_parameters())


def test_sum_residual_forward_backward_and_residual_decode():
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=N_COND, transition="sum", residual=True))
    assert isinstance(m.pred, SumCell)
    b = _batch()
    out = m(b["images"], b["actions"], b["speed"], N_PRED)
    assert out["green"].shape[1] == N_PRED
    loss = m.loss(b, N_PRED)
    (loss[0] if isinstance(loss, tuple) else loss).backward()
    assert m.pred.conv1.weight.grad is not None and m.pred.conv1.weight.grad.abs().sum() > 0
    m.eval()
    h = torch.randn(2, 256, 8, 8)
    prev = torch.zeros(2, 1, 64, 64)
    prev[:, :, 10:20, 10:20] = 5.0
    with torch.no_grad():
        a, b_ = m.decode(h, None), m.decode(h, prev)
    assert (b_[:, :, 10:20, 10:20] > a[:, :, 10:20, 10:20]).all()             # previous frame added to the logits
    assert torch.allclose(b_[:, :, 30:, 30:], a[:, :, 30:, 30:])


def test_state_scale_stays_fixed_over_a_long_rollout():
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=N_COND, transition="sum")).eval()
    h = torch.zeros(2, 256, 8, 8)
    norms = []
    with torch.no_grad():
        for _ in range(60):
            h = m.pred(h, torch.randn(2, 256, 8, 8) * 3)
            norms.append(h.pow(2).mean().sqrt().item())
    assert max(norms) < 3.0 and min(norms[5:]) > 0.1


def test_train_wm_v4_recipe_with_sum_and_residual():
    """The v4 recipe's invariance pieces (truth target, abduction masks) + --transition sum --residual, 2 steps."""
    S = inv_setup()
    run = os.path.join(S["root"], "runs")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_wm.py"), "--cache", S["cache"],
                        "--run", "sumres", "--runs_dir", run, "--steps", "2", "--batch", "4", "--workers", "0",
                        "--val_every", "1000", "--val_batches", "1", "--inv_weight", "0.1", "--inv_target", "truth",
                        "--inv_masks", S["inv"], "--transition", "sum", "--residual"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    ck = torch.load(os.path.join(run, "sumres", "last.pt"), map_location="cpu")
    assert ck["wm_cfg"]["transition"] == "sum" and ck["wm_cfg"]["residual"] is True
    m = WorldModel(WMConfig(**ck["wm_cfg"]))
    m.load_state_dict(ck["model"])
    assert isinstance(m.pred, SumCell)
    assert "inv" in pd.read_csv(os.path.join(run, "sumres", "log.csv")).columns


def test_two_stage_from_scratch_and_recipe_args():
    """The path sumres_train.sbatch takes: a deterministic stage 1 with the sum cell from random weights, then stage 2
    (latent + v4's invariance settings) warm-started from it; recipe_args rebuilds a recipe without the skipped keys."""
    S = inv_setup()
    run = os.path.join(S["root"], "runs2")
    env = dict(os.environ, PYTHONPATH=ROOT)
    base = [sys.executable, os.path.join(ROOT, "scripts", "train_wm.py"), "--cache", S["cache"], "--runs_dir", run,
            "--steps", "2", "--batch", "4", "--workers", "0", "--val_every", "1000", "--val_batches", "1",
            "--transition", "sum", "--residual"]
    r = subprocess.run(base + ["--run", "s1", "--deterministic"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    s1 = os.path.join(run, "s1", "last.pt")
    r = subprocess.run(base + ["--run", "s2", "--init_from", s1, "--pz_init_scale", "0.01", "--inv_weight", "0.1",
                               "--inv_target", "truth", "--inv_masks", S["inv"]], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "warm start from" in r.stdout
    a, b = torch.load(s1, map_location="cpu")["model"], torch.load(os.path.join(run, "s2", "last.pt"),
                                                                    map_location="cpu")["model"]
    assert "pred.conv1.weight" in a and a["pred.conv1.weight"].shape == b["pred.conv1.weight"].shape
    # recipe_args: rebuild s2's recipe without transition / residual / init_from
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "recipe_args.py"),
                          os.path.join(run, "s2", "args.json"), "--skip", "transition", "residual", "init_from"],
                         capture_output=True, text=True).stdout
    assert "--inv_target=truth" in out and "--pz_init_scale=0.01" in out
    assert "transition" not in out and "--residual" not in out and "init_from" not in out and "--run" not in out
    got = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "recipe_args.py"),
                          os.path.join(run, "s2", "args.json"), "--get", "init_from"], capture_output=True, text=True)
    assert got.stdout.strip() == s1
