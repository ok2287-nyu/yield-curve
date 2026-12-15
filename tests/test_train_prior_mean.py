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


def test_oracle_targets_and_latent_distillation():
    """oracle_targets.py writes per-shard u (zeros off the free steps); --targets trains only the mu half and
    prints the held-out R^2."""
    S = _setup()
    td = os.path.join(S["root"], "targets")
    for shard in (0, 1):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "oracle_targets.py"), "--cache", S["cache"],
                            "--ckpt", S["ck"], "--out_dir", td, "--n_windows", "8", "--shard", str(shard),
                            "--n_shards", "2", "--variant", "second", "--iters", "3", "--batch", "4"],
                           capture_output=True, text=True, cwd=S["root"])
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    t0 = torch.load(os.path.join(td, "targets_00.pt"))
    t1 = torch.load(os.path.join(td, "targets_01.pt"))
    assert len(set(t0["idx"].tolist()) & set(t1["idx"].tolist())) == 0
    u = t0["u"].float()
    T = u.shape[1]
    off = [k for k in range(T) if k % 5]
    assert u[:, off].abs().max() == 0 and u[:, [0]].abs().max() > 0
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_prior_mean.py"), "--cache", S["cache"],
                        "--ckpt", S["ck"], "--run", "e1b", "--runs_dir", os.path.join(S["root"], "runs"),
                        "--targets", td, "--holdout", "0.25", "--steps", "4", "--batch", "2", "--workers", "0",
                        "--val_every", "2", "--val_windows", "4", "--lr", "1e-2"],
                       capture_output=True, text=True, cwd=S["root"])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "held-out R^2" in r.stdout
    old = torch.load(S["ck"], map_location="cpu")
    new = torch.load(os.path.join(S["root"], "runs", "e1b", "last.pt"), map_location="cpu")
    assert new["e1mu"]["mode"] == "B"
    for k, v in old["model"].items():
        w = new["model"][k]
        if k.startswith("prior.out."):
            half = v.shape[0] // 2
            assert not torch.equal(v[:half], w[:half]) and torch.equal(v[half:], w[half:]), k
        else:
            assert torch.equal(v, w), k


def test_distil_loss_is_zero_when_the_mean_already_predicts_the_targets():
    from train_prior_mean import distil_loss
    import copy
    from roundabout_wm.config import Config
    cfg = Config()
    n, T = cfg.data.n_cond, 3
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=n)).eval()
    b = {"images": (torch.rand(2, n + T, 3, 64, 64, generator=g) > 0.9).float(),
         "actions": torch.randn(2, n + T - 1, 2, generator=g), "speed": torch.randn(2, n + T, 1, generator=g)}
    with torch.no_grad():
        zs = m.prior(m.warmup(m.encode(b["images"][:, :n]), b["actions"], b["speed"])[0])[0].shape[1:]
    b["u_star"] = torch.zeros(2, T, *zs)
    loss, base = distil_loss(m, copy.deepcopy(m.prior), b, n, T)
    assert loss.item() < 1e-10 and base.item() == 0
    b["u_star"] = torch.ones(2, T, *zs)
    loss, base = distil_loss(m, copy.deepcopy(m.prior), b, n, T)
    assert abs(loss.item() - 1) < 1e-5 and abs(base.item() - 1) < 1e-6


def test_residual_mu_head_starts_as_a_no_op():
    torch.manual_seed(0)
    base = WorldModel(WMConfig(n_cond=4)).eval()
    res = WorldModel(WMConfig(n_cond=4, prior_mu_res=16, prior_lv_res=16)).eval()
    missing, unexpected = res.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("prior.mu_res.", "prior.lv_res.")) for k in missing)
    h = torch.randn(2, base.cfg.hidden, 8, 8)
    with torch.no_grad():
        for x, y in zip(base.prior(h), res.prior(h)):
            assert torch.equal(x, y)


def test_continue_with_reference_prior_and_residual_head():
    """M1/M2: start from a distilled checkpoint, keep the ORIGINAL prior as the reference, add the residual head."""
    S = _setup()
    td = os.path.join(S["root"], "targets_m2")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "oracle_targets.py"), "--cache", S["cache"],
                        "--ckpt", S["ck"], "--out_dir", td, "--n_windows", "6", "--iters", "2", "--batch", "3"],
                       capture_output=True, text=True, cwd=S["root"])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    run = lambda name, ck, extra: subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "train_prior_mean.py"), "--cache", S["cache"], "--ckpt", ck,
         "--run", name, "--runs_dir", os.path.join(S["root"], "runs"), "--targets", td, "--holdout", "0.34",
         "--steps", "3", "--batch", "2", "--workers", "0", "--val_every", "3", "--val_windows", "4", "--lr", "1e-2",
         *extra], capture_output=True, text=True, cwd=S["root"])
    r = run("m_first", S["ck"], [])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    first = os.path.join(S["root"], "runs", "m_first", "last.pt")
    r = run("m2", first, ["--ref_ckpt", S["ck"], "--mu_res", "16"])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    a = torch.load(first, map_location="cpu")
    b = torch.load(os.path.join(S["root"], "runs", "m2", "last.pt"), map_location="cpu")
    assert b["wm_cfg"]["prior_mu_res"] == 16
    m = WorldModel(WMConfig(**b["wm_cfg"]))
    m.load_state_dict(b["model"])                                      # strict: the head is rebuilt
    assert any(not torch.equal(v, torch.zeros_like(v)) for k, v in b["model"].items()
               if k.startswith("prior.mu_res.") and k.endswith("4.weight"))
    for k, v in a["model"].items():
        if k.startswith("prior.out."):
            half = v.shape[0] // 2
            assert torch.equal(v[half:], b["model"][k][half:]), k     # log-variance half untouched
        else:
            assert torch.equal(v, b["model"][k]), k
