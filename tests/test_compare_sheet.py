"""scripts/compare_sheet.py runs end to end on a fake recording and writes one PNG per window."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import torch

from roundabout_wm.models.world_model import WMConfig, WorldModel


def test_end_to_end():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    cks = []
    for name in ("a", "b"):
        torch.manual_seed(len(cks))
        wc = WMConfig(n_cond=cfg.data.n_cond)
        ck = os.path.join(root, "runs", name, "last.pt")
        os.makedirs(os.path.dirname(ck))
        torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats}, ck)
        cks.append(ck)
    cars = os.path.join(root, "cars.csv")
    pd.DataFrame(dict(window=[0, 1, 2], kind=["lead", "parked", "lead"])).to_csv(cars, index=False)
    out = os.path.join(root, "sheets")
    T = cfg.data.n_pred * cfg.data.dt
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "compare_sheet.py"), "--cache", cache,
                        "--ckpts", *cks, "--names", "A", "B", "--cars", cars, "--kind", "lead", "--n", "2",
                        "--k", "1", "--times", str(T / 2), str(T), "--out_dir", out],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    files = sorted(os.listdir(out))
    assert files == ["w0_lead.png", "w2_lead.png"], files
