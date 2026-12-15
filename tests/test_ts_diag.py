"""scripts/ts_diag.py: the student's implied correction is 0 when it equals the reference, and an end-to-end run."""
import copy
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

from roundabout_wm.models.world_model import WMConfig, WorldModel
from ts_diag import implied_u


def test_implied_u():
    torch.manual_seed(0)
    ref = WorldModel(WMConfig(n_cond=4)).eval()
    stu = copy.deepcopy(ref)
    hs = [torch.randn(2, ref.cfg.hidden, 8, 8) for _ in range(3)]
    assert implied_u(ref, stu, hs).abs().max() == 0
    with torch.no_grad():
        zc = stu.prior.out.out_channels // 2
        stu.prior.out.bias[:zc] += 1.0                       # student mean = reference mean + 1
    u = implied_u(ref, stu, hs)
    with torch.no_grad():
        sd = torch.stack([(0.5 * ref.prior(h)[1]).exp() for h in hs])
    assert torch.allclose(u, 1.0 / sd, atol=1e-5)


def test_end_to_end():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    cks = []
    for name in ("ref", "stu"):
        torch.manual_seed(0 if name == "ref" else 1)
        wc = WMConfig(n_cond=cfg.data.n_cond)
        ck = os.path.join(root, "runs", name, "last.pt")
        os.makedirs(os.path.dirname(ck))
        torch.save({"model": WorldModel(wc).state_dict(), "wm_cfg": vars(wc), "stats": stats}, ck)
        cks.append(ck)
    T = cfg.data.n_pred
    out = os.path.join(root, "ts", "ts.csv")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "ts_diag.py"), "--cache", cache, "--data_dir", raw,
                        "--ref_ckpt", cks[0], "--student_ckpt", cks[1], "--n_windows", "4", "--t0", "1", str(T // 2),
                        "--L", "2", "--iters", "2", "--batch", "4", "--out", out],
                       capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    d = pd.read_csv(out)
    assert set(d.source) == {"oracle", "v4", "student"} and set(d.t0) == {1, T // 2}
    assert (d.sst >= 0).all() and (d.u_rms >= 0).all()
