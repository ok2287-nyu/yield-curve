"""scripts/train_jepa.py (J1): which parameters each mode trains, and the checkpoints load and run in the probes."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from roundabout_wm.models.world_model import WMConfig, WorldModel


def _run(args, root):
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_jepa.py"), *args, "--batch", "2",
                        "--workers", "0", "--val_every", "2", "--val_windows", "4", "--steps", "3",
                        "--runs_dir", os.path.join(root, "runs")], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def test_modes_train_the_right_parts():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    wc = WMConfig(n_cond=cfg.data.n_cond, deterministic=True)
    ck = os.path.join(root, "runs", "det", "best.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats, "step": 5}, ck)
    out = _run(["--cache", cache, "--ckpt", ck, "--mode", "dyn", "--run", "j1_dyn", "--lr", "1e-2"], root)
    assert "embedding FVU" in out
    old = torch.load(ck)["model"]
    dyn = torch.load(os.path.join(root, "runs", "j1_dyn", "last.pt"))
    changed = {k for k in old if not torch.equal(old[k], dyn["model"][k])}
    assert changed and all(k.split(".")[0] in ("pred", "A", "P_e", "P_z") for k in changed), changed
    assert dyn["jepa"]["head"] is not None
    _run(["--cache", cache, "--ckpt", os.path.join(root, "runs", "j1_dyn", "last.pt"), "--mode", "decoder",
          "--run", "j1", "--lr", "1e-2"], root)
    dec = torch.load(os.path.join(root, "runs", "j1", "last.pt"))
    changed = {k for k in dyn["model"] if not torch.equal(dyn["model"][k], dec["model"][k])}
    assert changed and all(k.startswith("dec.") for k in changed), changed
    _run(["--cache", cache, "--ckpt", ck, "--mode", "probe", "--run", "probe", "--lr", "1e-2"], root)
    pr = torch.load(os.path.join(root, "runs", "probe", "last.pt"))
    assert all(torch.equal(old[k], pr["model"][k]) for k in old)
    m = WorldModel(WMConfig(**dec["wm_cfg"])); m.load_state_dict(dec["model"])
