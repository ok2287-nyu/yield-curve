"""models/diffusion_prior.py, its wiring into WorldModel (prior_sample, combined checkpoints), train_dprior.py."""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from roundabout_wm.models.diffusion_prior import DiffusionPrior, DPConfig, cosine_alpha_bar
from roundabout_wm.models.world_model import WMConfig, WorldModel

SMALL = dict(z_ch=8, h_ch=256, width=32, n_blocks=2, T=200, sample_steps=20)


def test_schedule_and_timesteps():
    ab = cosine_alpha_bar(1000)
    assert ab.shape == (1001,) and abs(ab[0] - 1) < 1e-6 and ab[-1] < 1e-3 and (ab[1:] <= ab[:-1]).all()
    dp = DiffusionPrior(DPConfig(**SMALL))
    ts = dp.timesteps()
    assert ts[0] == 200 and ts[-1] == 1 and len(ts) == 20 and (ts[1:] < ts[:-1]).all()


def test_sample_is_a_deterministic_map_of_the_noise():
    torch.manual_seed(0)
    dp = DiffusionPrior(DPConfig(**SMALL)).eval()
    h = torch.randn(3, 256, 8, 8)
    eps = torch.randn(3, 8, 8, 8)
    z1, z2 = dp.sample(h, eps), dp.sample(h, eps)
    assert z1.shape == (3, 8, 8, 8) and torch.equal(z1, z2)
    assert not torch.allclose(dp.sample(h, torch.randn_like(eps)), z1)
    loss = dp.loss(torch.randn(3, 8, 8, 8), h)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in dp.parameters() if p.requires_grad)


def test_learns_two_correlated_modes_a_gaussian_cannot():
    """Target: every cell of z = +2 or every cell = -2 (prob 1/2 each), whatever h is. A diagonal Gaussian fitted to
    this has mean 0, std 2 and independent cells: its samples' cell-average sits near 0. The diffusion prior's samples
    should split into the two modes, with all cells of a sample agreeing in sign."""
    torch.manual_seed(0)
    dp = DiffusionPrior(DPConfig(z_ch=2, h_ch=4, width=32, n_blocks=2, T=200, sample_steps=25))
    h = torch.zeros(256, 4, 8, 8)

    def draw(n):
        s = (torch.randint(0, 2, (n, 1, 1, 1)) * 2 - 1).float()
        return 2.0 * s.expand(n, 2, 8, 8).clone() + 0.1 * torch.randn(n, 2, 8, 8)

    dp.set_norm(draw(2048))
    opt = torch.optim.Adam(dp.parameters(), lr=2e-3)
    for _ in range(600):
        loss = dp.loss(draw(256), h)
        opt.zero_grad()
        loss.backward()
        opt.step()
    dp.eval()
    z = dp.sample(h, torch.randn(256, 2, 8, 8))
    avg = z.mean((1, 2, 3))
    assert (avg.abs() > 1.0).float().mean() > 0.9, avg            # almost no sample in the middle
    pos = (avg > 0).float().mean()
    assert 0.25 < pos < 0.75, pos                                  # both modes used
    agree = ((z > 0) == (avg > 0)[:, None, None, None]).float().mean()
    assert agree > 0.95, agree                                     # cells of one sample share the mode
    g = 2.0 * torch.randn(256, 2, 8, 8)                            # the Gaussian fit: mean 0, std 2, independent
    assert (g.mean((1, 2, 3)).abs() > 1.0).float().mean() < 0.05


def _wm(dp=None):
    torch.manual_seed(0)
    return WorldModel(WMConfig(n_cond=4, diffusion_prior=dp)).eval()


def test_world_model_routes_prior_samples_and_loads_combined_checkpoints():
    plain = _wm()
    assert plain.dprior is None
    h = torch.randn(2, 256, 8, 8)
    eps = torch.randn(2, 8, 8, 8)
    mu, lv = plain.prior_params(h)
    assert torch.allclose(plain.prior_sample(h, eps), mu + (0.5 * lv).exp() * eps)
    dpm = _wm(dict(SMALL))
    assert dpm.dprior is not None
    assert torch.equal(dpm.prior_sample(h, eps), dpm.dprior.sample(h, eps))
    # combined checkpoint: plain weights + dprior.* -> strict load through the usual loader path
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import argparse
    from train_dprior import save
    root = tempfile.mkdtemp()
    s_wm = {"model": plain.state_dict(), "wm_cfg": vars(plain.cfg), "stats": {"x": 1}}
    ema = DiffusionPrior(DPConfig(**SMALL))
    ema.z_std.fill_(3.0)
    path = os.path.join(root, "last.pt")
    save(ema, s_wm, argparse.Namespace(run="t"), path)
    s = torch.load(path, map_location="cpu", weights_only=False)
    m = WorldModel(WMConfig(**s["wm_cfg"])).eval()
    m.load_state_dict(s["model"])                                  # strict
    assert s["stats"] == {"x": 1} and m.dprior is not None and float(m.dprior.z_std[0]) == 3.0
    for k, v in plain.state_dict().items():
        assert torch.equal(m.state_dict()[k], v), k                # the world model itself is untouched
    assert vars(plain.cfg)["diffusion_prior"] is None             # the source config was not mutated


def test_forward_prior_rollout_uses_the_diffusion_prior():
    m = _wm(dict(SMALL))
    B, n, T = 2, 4, 3
    imgs = torch.rand(B, n + T, 3, 64, 64)
    act, spd = torch.zeros(B, n + T, 2), torch.zeros(B, n + T, 1)
    calls = []
    orig = m.dprior.sample
    m.dprior.sample = lambda h, eps, steps=None: calls.append(1) or orig(h, eps, steps)
    out = m(imgs, act, spd, T, z_source="prior")
    assert out["green"].shape == (B, T, 1, 64, 64) and len(calls) == T


def test_train_dprior_smoke_and_the_output_loads_in_yield_starts():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    stats = compute_stats(cache, [0], cfg)
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=cfg.data.n_cond))
    ck = os.path.join(root, "runs", "wm", "last.pt")
    os.makedirs(os.path.dirname(ck))
    torch.save({"model": m.state_dict(), "wm_cfg": vars(m.cfg), "stats": stats}, ck)
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_dprior.py"), "--cache", cache,
                        "--wm", ck, "--run", "dp", "--runs_dir", os.path.join(root, "runs"), "--steps", "4",
                        "--batch", "2", "--workers", "0", "--width", "32", "--n_blocks", "1", "--T", "100",
                        "--sample_steps", "5", "--norm_batches", "2", "--val_every", "2", "--val_batches", "1",
                        "--n_pred", "6"], capture_output=True, text=True, env=env, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "VAL val_t05" in r.stdout and "std_ratio_diff" in r.stdout
    out = os.path.join(root, "runs", "dp", "last.pt")
    s = torch.load(out, map_location="cpu", weights_only=False)
    assert s["wm_cfg"]["diffusion_prior"]["sample_steps"] == 5 and s["stats"] == stats
    log = open(os.path.join(root, "runs", "dp", "log.csv")).read()
    assert "val_t05" in log.splitlines()[0]
    assert json.load(open(os.path.join(root, "runs", "dp", "args.json")))["wm"] == ck
    # an existing evaluation script loads it unchanged and rolls out with the diffusion prior
    r2 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "yield_starts.py"), "--cache", cache,
                         "--data_dir", raw, "--ckpts", out, "--n_windows", "4", "--k", "2", "--batch", "2"],
                        capture_output=True, text=True, env=env, cwd=root)
    assert r2.returncode == 0, r2.stdout[-2000:] + r2.stderr[-3000:]
    # the closed-loop planner (imagine -> prior_sample) runs on it too
    r4 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "replay_eval.py"), "--cache", cache,
                         "--data_dir", raw, "--n_windows", "1", "--horizon", "2", "--policies", "human",
                         "--ckpts", out, "--planners", "mpc", "--samples", "1", "--masks", "2",
                         "--out", os.path.join(root, "re.csv")], capture_output=True, text=True, env=env, cwd=root)
    assert r4.returncode == 0 and "mpc:dp" in r4.stdout, r4.stdout[-2000:] + r4.stderr[-3000:]
    # refuses a checkpoint that already has a diffusion prior
    r3 = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_dprior.py"), "--cache", cache,
                         "--wm", out, "--run", "dp2", "--runs_dir", os.path.join(root, "runs"), "--steps", "1",
                         "--workers", "0"], capture_output=True, text=True, env=env, cwd=root)
    assert r3.returncode != 0 and "already carries a diffusion prior" in (r3.stdout + r3.stderr)


def test_every_eval_rollout_draws_prior_latents_through_prior_sample():
    """Regression (Dec 4): ladder.scheduled_rollout (used by yield_starts --k) and uncertainty_map.dropout_rollouts
    sampled mu + sigma * eps directly, so a diffusion prior was silently ignored there."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from ladder import scheduled_rollout
    from uncertainty_map import dropout_rollouts
    m = _wm(dict(SMALL))
    B, n, T = 2, 4, 3
    b = {"images": torch.rand(B, n + T, 3, 64, 64), "actions": torch.zeros(B, n + T, 2),
         "speed": torch.zeros(B, n + T, 1)}
    calls = []
    orig = m.dprior.sample
    m.dprior.sample = lambda h, eps, steps=None: calls.append(1) or orig(h, eps, steps)
    with torch.no_grad():
        scheduled_rollout(m, b, n, T, lambda s: "prior")
    assert len(calls) == T, calls
    calls.clear()
    with torch.no_grad():
        dropout_rollouts(m, b, n, T, 2)
    assert len(calls) == 2 * T, calls


def test_vdm_bound_equals_the_entropy_for_an_oracle_denoiser():
    """x ~ N(0, 1) per element, the optimal denoiser E[eps | z_u] = sigma_u z_u: the bound on -log p(x) must be
    tight up to the schedule's ends, i.e. E[CE] = the entropy of N(0, 1) = 0.5 log(2 pi e) = 1.41894 nats per
    element (analytically 1.41890 for gamma in [-13.3, 5]). Then KL(q || p) for q = N(0, 1) = CE - H = 0."""
    import math
    torch.manual_seed(0)
    dp = DiffusionPrior(DPConfig(z_ch=8, h_ch=8, width=16, n_blocks=1, schedule="vdm"))

    def oracle(x_t, t, h):
        u = t.float() / dp.cfg.T
        return torch.sigmoid(dp.gamma(u))[:, None, None, None].sqrt() * x_t
    dp.eps_hat = oracle
    N, D = 4096, 8 * 8 * 8
    x = torch.randn(N, 8, 8, 8)
    ce = dp.ce_bound(x, torch.zeros(N, 8, 8, 8)) / D
    H = 0.5 * math.log(2 * math.pi * math.e)
    assert abs(ce.mean().item() - 1.41890) < 0.02, ce.mean()
    assert abs(ce.mean().item() - H) < 0.02
    # a useless denoiser (eps_hat = 0): a looser but valid bound, 0.5 * 18.3 * E[eps^2] + 0.003 - 5.231 = 3.92
    dp.eps_hat = lambda x_t, t, h: torch.zeros_like(x_t)
    loose = (dp.ce_bound(x, torch.zeros(N, 8, 8, 8)) / D).mean().item()
    assert abs(loose - 3.92) < 0.05, loose


def test_vdm_sampler_reproduces_the_oracle_distribution():
    """With the oracle denoiser for N(0, 1) data, DDIM samples should be ~N(0, 1)."""
    torch.manual_seed(1)
    dp = DiffusionPrior(DPConfig(z_ch=2, h_ch=8, width=16, n_blocks=1, schedule="vdm", sample_steps=50,
                                 clip_x0=50.0))
    dp.eps_hat = lambda x_t, t, h: torch.sigmoid(dp.gamma(t.float() / dp.cfg.T))[:, None, None, None].sqrt() * x_t
    z = dp.sample(torch.zeros(2000, 8, 8, 8), torch.randn(2000, 2, 8, 8))
    assert abs(z.mean().item()) < 0.05 and abs(z.std().item() - 1) < 0.05, (z.mean(), z.std())


# ---- joint training (WMConfig.dp_joint) ------------------------------------------------------------------------
JOINT = dict(z_ch=8, h_ch=256, width=32, n_blocks=1, schedule="vdm", sample_steps=6, clip_x0=20.0)


def _batch(B=2, n=4, T=3):
    torch.manual_seed(1)
    return {"images": torch.rand(B, n + T, 3, 64, 64), "actions": torch.randn(B, n + T, 2),
            "speed": torch.rand(B, n + T, 1)}


def test_joint_loss_trains_posterior_prior_and_state():
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=4, beta=1e-2, diffusion_prior=dict(JOINT), dp_joint=True, dp_post_anchor=1e-3,
                            dp_train_steps=3)).train()
    calls = []
    orig = m.dprior.sample
    m.dprior.sample = lambda h, eps, steps=None: calls.append(steps) or orig(h, eps, steps)
    loss, logs = m.loss(_batch(), 3)
    assert torch.isfinite(loss) and abs(logs["kl"]) < 1e6 and logs["kl_anchor"] > 0
    assert calls == [3, 3, 3], calls                          # z-dropout prior samples: diffusion, 3 DDIM steps
    loss.backward()
    for name in ("posterior", "dprior", "pred", "dec", "P_z"):
        g = [p.grad for p in getattr(m, name).parameters() if p.grad is not None]
        assert g and any(x.abs().sum() > 0 for x in g), f"no gradient into {name}"
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.prior.parameters()), \
        "the Gaussian prior head is unused in joint mode"


def test_joint_mode_validation_and_warm_start():
    for bad in (dict(dp_joint=True), dict(dp_joint=True, diffusion_prior=dict(SMALL))):     # no dp / cosine dp
        try:
            WorldModel(WMConfig(n_cond=4, **bad))
            raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass
    torch.manual_seed(0)
    det = WorldModel(WMConfig(n_cond=4, deterministic=True))
    m = WorldModel(WMConfig(n_cond=4, diffusion_prior=dict(JOINT), dp_joint=True))
    kept = m.load_warm_start(det.state_dict(), pz_init_scale=0.01)
    assert not any(k.startswith("dprior.") for k in kept)
    for k, v in det.state_dict().items():                    # everything but the fresh heads is copied
        if not k.startswith(WorldModel.FRESH):
            assert torch.equal(m.state_dict()[k], v), k
    try:
        m.pushforward_loss(_batch(), k=1, n_pred=3)
        raise AssertionError("pushforward accepted with dp_joint")
    except ValueError:
        pass


def test_train_wm_smoke_dp_joint_on_the_v4_recipe():
    import fake_round
    from roundabout_wm.dataset import compute_stats
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    json.dump(compute_stats(cache, [0], cfg), open(os.path.join(cache, "stats.json"), "w"))
    det = WorldModel(WMConfig(n_cond=cfg.data.n_cond, deterministic=True))
    ck = os.path.join(root, "det.pt")
    torch.save({"model": det.state_dict(), "wm_cfg": vars(det.cfg), "step": 0}, ck)
    run = os.path.join(root, "runs")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_wm.py"), "--cache", cache,
                        "--run", "dpj", "--runs_dir", run, "--steps", "3", "--batch", "2", "--workers", "0",
                        "--val_every", "1000", "--val_batches", "1", "--init_from", ck, "--pz_init_scale", "0.01",
                        "--beta", "1e-4", "--kl_warmup_steps", "1", "--dp_joint", "--dp_width", "32",
                        "--dp_blocks", "1", "--dp_train_steps", "2", "--dp_sample_steps", "3", "--n_pred", "6"],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    s = torch.load(os.path.join(run, "dpj", "last.pt"), map_location="cpu", weights_only=False)
    assert s["wm_cfg"]["dp_joint"] and s["wm_cfg"]["diffusion_prior"]["schedule"] == "vdm"
    m = WorldModel(WMConfig(**s["wm_cfg"]))
    m.load_state_dict(s["model"])                                  # strict: loads in every eval script
    bad = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "train_wm.py"), "--cache", cache,
                          "--run", "x", "--runs_dir", run, "--dp_joint", "--residual"],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), cwd=root)
    assert bad.returncode != 0 and "dp_joint" in bad.stderr
