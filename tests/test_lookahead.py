"""WMConfig.post_lookahead: the ego-motion-free look-ahead posterior."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from roundabout_wm.config import RenderConfig
from roundabout_wm.models.world_model import GREEN, WMConfig, WorldModel
from roundabout_wm.wm_eval import warp_previous

N, T, K = 4, 6, 3


def _scene(ego_speed=6.0, car_speed=0.0, seed=0):
    """A world with one car; the ego drives straight along +x at ego_speed, the car along +x at car_speed.
    Returns images (1, N+T, 3, 64, 64) (green = the car seen from each ego pose) and ego_state (1, N+T, 4)."""
    rc = RenderConfig()
    L = N + T
    t = torch.arange(L, dtype=torch.float64) * 0.2
    pose = torch.stack([ego_speed * t, torch.zeros(L, dtype=torch.float64), torch.zeros(L, dtype=torch.float64)], -1)
    base = torch.zeros(1, 1, 64, 64)
    base[..., 18:24, 30:34] = 1.0                       # the car ~16 m ahead of the ego at t = 0
    frames = []
    for j in range(L):
        src = pose[0].clone()
        src[0] -= car_speed * t[j]                      # a car moving +x looks like the source pose moving back
        frames.append(warp_previous(base, src[None], pose[j][None, None], rc)[0, 0])
    green = torch.stack(frames, 0)[None]                # (1, L, 1, 64, 64)
    images = torch.zeros(1, L, 3, 64, 64)
    images[:, :, GREEN:GREEN + 1] = green
    state = torch.cat([pose, torch.full((L, 1), ego_speed, dtype=torch.float64)], -1)[None].float()
    return images, state


def _model(**kw):
    torch.manual_seed(0)
    return WorldModel(WMConfig(n_cond=N, post_lookahead=K, **kw))


def _centroid(g):
    ys, xs = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing="ij")
    w = g.float()
    return torch.stack([(w * ys).sum(), (w * xs).sum()]) / w.sum(), w.sum()


def test_lookahead_removes_the_egos_own_motion():
    """A world-static car seen from a moving ego shifts down the frames; after the warp, every look-ahead channel
    shows it where frame i+1 does (centre within 0.2 px, same mass within 3 %; bilinear resampling blurs edges a
    little), whatever the ego's speed: no trace of the ego's future motion. Unwarped, it moves by pixels."""
    m = _model()
    for v in (0.0, 6.0, 12.0):
        imgs, st = _scene(ego_speed=v)
        x = m.lookahead_frames(imgs, st, T, K)          # (1, T, K, 64, 64)
        for k in range(T - K - 1):
            c_t, m_t = _centroid(imgs[0, N + k, GREEN])
            for d in range(K):
                c, mass = _centroid(x[0, k, d])
                assert (c - c_t).abs().max() < 0.2 and abs(mass / m_t - 1) < 0.03, (v, k, d, c, c_t, mass, m_t)
            if v > 0:
                c_raw, _ = _centroid(imgs[0, N + k + K, GREEN])
                assert (c_raw - c_t).abs().max() > 1.5 * v / 6      # unwarped: the ego's motion is plainly visible


def test_lookahead_keeps_other_road_users_motion():
    """A car that really moves keeps moving in the warped look-ahead frames."""
    m = _model()
    imgs, st = _scene(ego_speed=6.0, car_speed=8.0)
    x = m.lookahead_frames(imgs, st, T, K)
    c, _ = _centroid(x[0, 0, K - 1])
    c_t, _ = _centroid(imgs[0, N, GREEN])
    assert (c - c_t).abs().max() > 2.0, (c, c_t)        # 8 m/s x 0.6 s = 4.8 m = 6.4 px along the road


def test_offsets_past_the_window_are_zero_and_shapes():
    m = _model()
    imgs, st = _scene()
    x = m.lookahead_frames(imgs, st, T, K)
    assert x.shape == (1, T, K, 64, 64)
    assert x[0, T - 1].abs().sum() == 0                   # last target frame: nothing after it
    assert m.lookahead(imgs, st, T).shape == (1, T, 256, 8, 8)


def test_training_uses_the_lookahead_and_evaluation_paths_still_run():
    m = _model(beta=1e-3).train()
    imgs, st = _scene()
    b = {"images": imgs, "actions": torch.zeros(1, N + T - 1, 2), "speed": torch.zeros(1, N + T, 1), "ego_state": st}
    loss, _ = m.loss(b, T)
    loss.backward()
    g = [p.grad for p in m.look_enc.parameters() if p.grad is not None]
    assert g and any(x.abs().sum() > 0 for x in g), "look_enc gets no gradient in training"
    m.eval()
    with torch.no_grad():
        out = m(imgs, b["actions"], b["speed"], T, z_source="post")            # no poses: zero summary
        assert out["green"].shape == (1, T, 1, 64, 64)
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from ladder import scheduled_rollout
        scheduled_rollout(m, b, N, T, lambda s: "post")


def test_with_joint_diffusion_prior_and_warm_start():
    torch.manual_seed(0)
    m = WorldModel(WMConfig(n_cond=N, post_lookahead=K, dp_joint=True, dp_train_steps=2,
                            diffusion_prior=dict(z_ch=8, h_ch=256, width=32, n_blocks=1, schedule="vdm",
                                                 sample_steps=3, clip_x0=20.0))).train()
    imgs, st = _scene()
    b = {"images": imgs, "actions": torch.zeros(1, N + T - 1, 2), "speed": torch.zeros(1, N + T, 1), "ego_state": st}
    loss, logs = m.loss(b, T)
    assert torch.isfinite(loss)
    det = WorldModel(WMConfig(n_cond=N, deterministic=True))
    kept = m.load_warm_start(det.state_dict(), pz_init_scale=0.01)
    assert not any(k.startswith(("look_enc.", "posterior.", "dprior.")) for k in kept)
