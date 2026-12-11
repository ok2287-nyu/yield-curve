"""scripts/train_prior_mean.py (E1-mu): only the mu half of the prior's output layer changes, the checkpoint loads
in the usual format, and commit_probe.py --sample_every runs."""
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

_S = {}


def _setup():
    if not _S:
        import fake_round
        from roundabout_wm.dataset import compute_stats
        root = tempfile.mkdtemp()
        cfg, raw, cache = fake_round.make(root)
        stats = compute_stats(cache, [0], cfg)
        torch.manual_seed(0)
        wc = WMConfig(n_cond=cfg.data.n_cond)
        ck = os.path.join(root, "runs", "v4", "last.pt")
        os.makedirs(os.path.dirname(ck))
        torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats, "step": 7}, ck)
        _S.update(root=root, cfg=cfg, raw=raw, cache=cache, ck=ck)
    return _S


def test_only_the_mu_half_changes():
    S = _setup()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_prior_mean.py"), "--cache", S["cache"],
                        "--ckpt", S["ck"], "--run", "e1", "--runs_dir", os.path.join(S["root"], "runs"),
                        "--steps", "6", "--batch", "2", "--workers", "0", "--val_every", "3", "--val_windows", "4",
                        "--horizon", "4", "--lr", "1e-2"], capture_output=True, text=True, cwd=S["root"])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    old = torch.load(S["ck"], map_location="cpu")
    new = torch.load(os.path.join(S["root"], "runs", "e1", "last.pt"), map_location="cpu")
    assert new["step"] == 7 and new["e1mu"]["steps_done"] == 6
    for k, v in old["model"].items():
        w = new["model"][k]
        if k.startswith("prior.out."):
            half = v.shape[0] // 2
            assert not torch.equal(v[:half], w[:half]), k                # mu half trained
            assert torch.equal(v[half:], w[half:]), k                    # log-variance half untouched
        else:
            assert torch.equal(v, w), k                                  # everything else frozen
    m = WorldModel(WMConfig(**new["wm_cfg"]))
    m.load_state_dict(new["model"])


def test_commit_probe_sparse_sampling_runs():
    S = _setup()
    out = os.path.join(S["root"], "sparse", "c.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "commit_probe.py"), "--cache", S["cache"],
                        "--data_dir", S["raw"], "--ckpt", S["ck"], "--n_windows", "4", "--k", "2", "--batch", "4",
                        "--sample_every", "5", "--out", out], capture_output=True, text=True, cwd=S["root"])
    assert r.returncode == 0 and "every 5 steps" in r.stdout, r.stdout[-1500:] + r.stderr[-2000:]
