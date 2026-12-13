"""scripts/kl_decomp.py: the per-element decomposition, occupancy strata and an end-to-end run."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import torch

from kl_decomp import element_stats, occupied_cells
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel, gauss_kl


def test_element_stats_matches_the_kl_and_its_optimum():
    g = torch.Generator().manual_seed(0)
    mu_q, lv_q, mu_p, lv_p = (torch.randn(2, 4, 8, 8, generator=g) for _ in range(4))
    st = element_stats(mu_q, lv_q, mu_p, lv_p)
    assert torch.allclose(st["KL"].flatten(1).sum(1), gauss_kl(mu_q, lv_q, mu_p, lv_p), atol=1e-4)
    assert torch.allclose(st["A"], lv_q.exp()) and torch.allclose(st["S"], lv_p.exp())
    same = element_stats(mu_q, lv_q, mu_q, lv_q)                 # q == p: KL 0, R 1
    assert same["KL"].abs().max() < 1e-6 and (same["R"] - 1).abs().max() < 1e-6
    # sigma_p^2 = A + B is the per-element KL minimiser over sigma_p (A, B fixed)
    A, B = st["A"][0, 0, 0, 0], st["B"][0, 0, 0, 0]
    kl = lambda S: 0.5 * (torch.log(S) - lv_q[0, 0, 0, 0] + (A + B) / S - 1)
    S0 = A + B
    assert kl(S0) <= kl(S0 * 1.1) and kl(S0) <= kl(S0 * 0.9)


def test_occupied_cells():
    imgs = torch.zeros(1, 6, 3, 64, 64)
    imgs[0, 4, GREEN, 10, 20] = 1.0                              # frame n+0 with n=4: cell (1, 2)
    occ = occupied_cells(imgs, 4, 2)
    assert occ.shape == (1, 2, 8, 8) and occ[0, 0, 1, 2] and occ.sum() == 1


def test_end_to_end_on_a_fake_recording():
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
    out = os.path.join(root, "kl", "kl.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "kl_decomp.py"), "--cache", cache,
                        "--data_dir", raw, "--ckpt", *cks, "--n_windows", "4", "--batch", "2", "--probe_epochs", "1",
                        "--out", out], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(out)
    assert set(d.source) == {"post", "prior"} and d.ckpt.nunique() == 2
    assert {"occupied", "background"} & set(d.stratum)
    assert (d.A >= 0).all() and (d.B >= 0).all() and (d.S > 0).all()
    assert (d.cnt_probe > 0).any() and "Bprobe" in r.stdout
