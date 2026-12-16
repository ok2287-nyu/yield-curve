"""E1-sigma-ES: features, the energy score, region precompute, and sigma-only training leaves the mean rollout intact."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from roundabout_wm.models.world_model import WMConfig, WorldModel
from train_prior_es import car_features, energy_score, es_terms


def test_features_of_a_block():
    g = torch.zeros(1, 1, 64, 64)
    g[0, 0, 10:14, 20:22] = 1.0                                   # 4 rows x 2 cols, centre (x 20.5, y 11.5)
    R = torch.zeros_like(g); R[0, 0, 5:20, 15:30] = 1
    f, raw = car_features(g, R, torch.tensor([[0.0, 0.0]]), mpp=1.0, eps=1e-6)
    assert abs(raw.item() - 8) < 1e-5
    assert torch.allclose(f["pos"][0, 0], torch.tensor([20.5, 11.5]), atol=1e-3)
    f2, _ = car_features(g, R, torch.tensor([[0.0, 0.0]]), mpp=1.0, area=raw, eps=1e-6)
    assert abs(f2["mass"].item() - 1) < 1e-5
    # outside the region: no mass, position falls back to c0, spread ~0
    out = torch.zeros_like(g); out[0, 0, 40:44, 40:44] = 1
    f3, raw3 = car_features(out, R, torch.tensor([[7.0, 9.0]]), mpp=0.75)
    assert raw3.item() == 0 and torch.allclose(f3["pos"][0, 0], torch.tensor([7.0 * 0.75, 9.0 * 0.75]))


def test_energy_score():
    X = torch.randn(5, 6)
    assert energy_score(X[None].repeat(4, 1, 1), X).abs().max() < 1e-6          # all samples = truth -> 0
    Y = X[None] + torch.randn(1, 5, 6)
    assert torch.allclose(energy_score(Y, X), (Y[0] - X).norm(dim=-1))           # K = 1: plain distance
    # a spread ensemble around the truth beats every sample collapsed onto one wrong point (proper scoring)
    off = torch.randn(4, 5, 6)
    assert (energy_score(X[None] + off, X) < energy_score((X + off[0])[None].repeat(4, 1, 1), X)).float().mean() > 0.5


def test_regions_and_sigma_only_training():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    from ladder import scheduled_rollout
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    wc = WMConfig(n_cond=cfg.data.n_cond)
    ck = os.path.join(root, "runs", "e1b", "last.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats, "step": 3}, ck)
    regs = {}
    for split in ("train", "val"):
        regs[split] = os.path.join(root, "reg", f"{split}.pt")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "es_regions.py"), "--cache", cache,
                            "--data_dir", raw, "--split", split, "--n_windows", "6", "--out", regs[split]],
                           capture_output=True, text=True, cwd=root)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    reg = torch.load(regs["train"])
    assert reg["valid"].any() and reg["regions"].shape[-1] == 8
    assert ((reg["hcat"] >= 0) == reg["valid"]).all()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_prior_es.py"), "--cache", cache,
                        "--ckpt", ck, "--run", "es", "--runs_dir", os.path.join(root, "runs"), "--regions",
                        regs["train"], "--val_regions", regs["val"], "--train", "sigma", "--steps", "4", "--batch",
                        "2", "--k", "2", "--val_k", "2", "--workers", "0", "--val_every", "2", "--scale_batches", "1",
                        "--lr", "1e-2", "--balance", "sqrt", "--group_weights", "1", "0.5", "1"],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "val ES" in r.stdout and "history categories" in r.stdout
    old = torch.load(ck, map_location="cpu")
    new = torch.load(os.path.join(root, "runs", "es", "last.pt"), map_location="cpu")
    for k, v in old["model"].items():
        w = new["model"][k]
        if k.startswith("prior.out."):
            half = v.shape[0] // 2
            assert torch.equal(v[:half], w[:half]), k                  # mu half untouched
            assert not torch.equal(v[half:], w[half:]), k              # log-variance half trained
        else:
            assert torch.equal(v, w), k
    # the prior-mean rollout is bit-identical (it never reads sigma)
    from roundabout_wm.dataset import RounDWindows
    import json
    ds = RounDWindows(cache, json.load(open(os.path.join(cache, "split.json")))["val"], cfg, stats,
                      n_pred=cfg.data.n_pred)
    b = {k: v[None] for k, v in ds[0].items()}
    outs = []
    for sd in (old, new):
        m = WorldModel(WMConfig(**sd["wm_cfg"])).eval(); m.load_state_dict(sd["model"])
        with torch.no_grad():
            outs.append(scheduled_rollout(m, b, cfg.data.n_cond, cfg.data.n_pred, lambda s: "pmean"))
    assert torch.equal(outs[0], outs[1])


def test_history_category_and_weighted_es():
    import numpy as np
    from es_regions import history_category
    assert history_category(np.array([5.0, 5.0, 5.0]), True, 0.2)[0] == 0           # lead first
    assert history_category(np.array([3.0, 1.0, 0.1]), False, 0.2)[0] == 1         # stopped
    assert history_category(np.array([8.0, 6.0, 4.0]), False, 0.2)[0] == 2         # decelerating (-10 m/s^2)
    assert history_category(np.array([5.0, 5.1, 5.0]), False, 0.2)[0] == 3         # moving
    g = torch.Generator().manual_seed(0)
    mk = lambda: dict(pos=torch.randn(6, 4, 2, generator=g), mass=torch.rand(6, 4, generator=g),
                      spread=torch.rand(6, 4, generator=g))
    fs, ft = [mk() for _ in range(3)], mk()
    sc = dict(pos=1.0, mass=1.0, spread=1.0)
    a, pa = es_terms(fs, ft, sc)
    b, pb = es_terms(fs, ft, sc, torch.full((6,), 2.0))
    assert torch.allclose(a, b) and all(torch.allclose(pa[k], pb[k]) for k in pa)


def test_dedicated_sigma_head_trains_only_itself():
    """S2: --train lv_res --lv_res W adds a zero-initialised residual log-variance head and trains only it."""
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    wc = WMConfig(n_cond=cfg.data.n_cond)
    ck = os.path.join(root, "runs", "e1b", "last.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats}, ck)
    reg = os.path.join(root, "reg.pt")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "es_regions.py"), "--cache", cache, "--data_dir",
                        raw, "--split", "train", "--n_windows", "6", "--out", reg], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_prior_es.py"), "--cache", cache, "--ckpt", ck,
                        "--run", "s2", "--runs_dir", os.path.join(root, "runs"), "--regions", reg, "--train", "lv_res",
                        "--lv_res", "16", "--steps", "3", "--batch", "2", "--k", "2", "--workers", "0", "--val_every",
                        "3", "--scale_batches", "1", "--lr", "1e-2", "--balance", "sqrt"],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    old = torch.load(ck, map_location="cpu")["model"]
    new = torch.load(os.path.join(root, "runs", "s2", "last.pt"), map_location="cpu")
    assert new["wm_cfg"]["prior_lv_res"] == 16
    assert all(torch.equal(v, new["model"][k]) for k, v in old.items())          # everything else untouched
    assert any(not torch.equal(v, torch.zeros_like(v)) for k, v in new["model"].items()
               if k.startswith("prior.lv_res.") and k.endswith("4.weight"))
    m = WorldModel(WMConfig(**new["wm_cfg"])); m.load_state_dict(new["model"])
