"""roundabout_wm/yieldline.py on a synthetic roundabout: centre (50, -50), ring radius 20 m, counter-clockwise."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from roundabout_wm.yieldline import Ring, entry_step, episode_metrics, fit_ring, human_entries, lag, raff

CX, CY, R, DT = 50.0, -50.0, 20.0, 0.2


def ring_track(phi0, v=8.0, n=60, direction=1, r=R):
    t = np.arange(n) * DT
    phi = phi0 + direction * v * t / r
    x, y = CX + r * np.cos(phi), CY + r * np.sin(phi)
    h = phi + direction * math.pi / 2
    return x, y, h, np.full(n, v)


def spoke_track(phi, v=8.0, n=40, r0=45.0):
    """Straight radial approach toward the centre along angle phi."""
    t = np.arange(n) * DT
    r = r0 - v * t
    x, y = CX + r * math.cos(phi), CY + r * math.sin(phi)
    return x, y, np.full(n, phi + math.pi), np.full(n, v)


def _ring():
    return Ring(CX, CY, 17.0, 23.0, 20.0, 1)


def test_fit_ring_recovers_centre_radius_direction():
    rng = np.random.default_rng(0)
    tracks = [ring_track(p, v=7 + rng.random() * 3, r=R + rng.normal(0, 1)) for p in np.linspace(0, 6, 12)]
    tracks += [spoke_track(p) for p in (0.3, 1.9, 3.5, 5.1)]           # approaches add no tangential points
    g = fit_ring(tracks, DT)
    assert abs(g.cx - CX) < 1.0 and abs(g.cy - CY) < 1.0, (g.cx, g.cy)
    assert abs(g.r_mid - R) < 1.0 and g.r_in < R < g.r_out and g.r_out - g.r_in < 6, g
    assert g.direction == 1
    cw = fit_ring([ring_track(p, direction=-1) for p in np.linspace(0, 6, 12)], DT)
    assert cw.direction == -1


def test_lag_by_hand():
    g = _ring()
    # a ring car 0.5 rad upstream (counter-clockwise travel: upstream = smaller angle) at 10 m/s: 0.5 * 20 / 10 = 1 s
    phi_e = 1.0
    x, y = CX + R * math.cos(0.5), CY + R * math.sin(0.5)
    h = 0.5 + math.pi / 2                                              # circulating counter-clockwise
    assert abs(lag(g, phi_e, [x], [y], [10.0], [h]) - 1.0) < 1e-9
    # the same place but heading inward (a car entering from an approach): not ring traffic
    assert lag(g, phi_e, [x], [y], [10.0], [0.5 + math.pi]) == 10.0
    # the same car just PAST the entry (downstream) is leaving: no lag -> cap
    x2, y2 = CX + R * math.cos(1.5), CY + R * math.sin(1.5)
    assert lag(g, phi_e, [x2], [y2], [10.0], [1.5 + math.pi / 2]) == 10.0
    # off the ring (on an approach road) or stopped: ignored
    assert lag(g, phi_e, [CX + 40 * math.cos(0.5)], [CY + 40 * math.sin(0.5)], [10.0], [h]) == 10.0
    assert lag(g, phi_e, [x], [y], [0.5], [h]) == 10.0
    # the nearer of two cars counts
    x3, y3 = CX + R * math.cos(0.9), CY + R * math.sin(0.9)
    assert abs(lag(g, phi_e, [x, x3], [y, y3], [10.0, 10.0], [h, 0.9 + math.pi / 2]) - 0.2) < 1e-9
    assert lag(g, phi_e, [], [], [], []) == 10.0


def test_raff_on_known_distributions():
    rng = np.random.default_rng(1)
    acc = rng.uniform(3, 8, 4000)              # 1 - F_acc(t) = (8 - t) / 5 on [3, 8]
    rej = rng.uniform(1, 5, 4000)              # F_rej(t) = (t - 1) / 4 on [1, 5]; equal where 32 - 4t = 5t - 5: t = 37/9
    assert abs(raff(acc, rej) - 37 / 9) < 0.1
    assert abs(raff(list(acc) + [10.0] * 500, rej) - 37 / 9) < 0.1     # free entries (capped) are ignored
    assert math.isnan(raff([], rej)) and math.isnan(raff(acc, []))


def test_entry_step():
    g = _ring()
    x, y, _, _ = spoke_track(0.0, v=10.0, r0=40.0)                     # r = 40 - 2 k: <= 23 from k = 9
    assert entry_step(g, x, y) == 9
    assert entry_step(g, x[12:], y[12:]) is None                        # starts inside
    assert entry_step(g, x[:5], y[:5]) is None                          # never gets there


def _waiting_scene():
    """A car approaches along phi_e = 0, waits 2 s at the line (r = 25) while a ring car passes, then enters.
    Ring car: starts 1 rad upstream at 10 m/s -> reaches phi_e at t = 2 s."""
    g = _ring()
    n = 30
    r = np.concatenate([np.linspace(35, 25, 5), np.full(10, 25.0), 25 - 2.0 * np.arange(1, 16)])
    v = np.concatenate([np.full(5, 8.0), np.zeros(10), np.full(15, 10.0)])
    ex, ey = CX + r, np.full(n, CY)
    ring_phi = -1.0 + 10.0 * np.arange(n) * DT / R
    rx, ry = CX + R * np.cos(ring_phi), CY + R * np.sin(ring_phi)
    return g, ex, ey, v, rx, ry


def test_human_entries_accepted_and_rejected():
    g, ex, ey, v, rx, ry = _waiting_scene()
    fr = np.arange(len(ex))
    tracks = {1: (fr, ex, ey, v)}
    rh = -1.0 + 10.0 * fr * DT / R + math.pi / 2
    frames = {int(f): (np.array([1, 2]), np.array([ex[f], rx[f]]), np.array([ey[f], ry[f]]), np.array([v[f], 10.0]),
                       np.array([math.pi, rh[f]])) for f in fr}
    (e,) = human_entries(g, tracks, frames, wait_zone=6.0, wait_v=1.5)
    k = entry_step(g, ex, ey)
    assert e["frame"] == k and abs(e["phi_e"]) < 1e-9
    # crossing at k = 15 (r = 23). Waiting steps 5..13; the ring car's lag is 2 - 0.2 j until it passes at j = 10,
    # then free. Rejections: waiting steps still waiting 1 s later (j <= 8): lags 1.0, 0.8, 0.6, 0.4 -> max 1.0. The
    # free lag at j = 11..13 is within the reaction time before moving off: not a rejection
    assert abs(e["rejected"] - 1.0) < 1e-6, e
    # the ring car passed at t = 2 s, so the lag at crossing is free (cap)
    assert e["accepted"] == 10.0 and abs(e["waited_s"] - 1.8) < 1e-9          # waiting steps 5..13


def test_episode_metrics_short_gap_cut_in_and_missed_gap():
    g, ex, ey, v, rx, ry = _waiting_scene()
    n = len(ex)
    path = np.stack([ex, ey], 1)
    others = [dict(trackId=np.array([2]), x=np.array([rx[j]]), y=np.array([ry[j]]), v=np.array([10.0]),
                   h=np.array([-1.0 + 10.0 * j * DT / R + math.pi / 2])) for j in range(n)]
    # (a) the human-like episode: waits, ring car passes, enters free -> no short gap; t_c 3 s: the largest lag while
    #     waiting was 1 s < t_c + margin -> no missed gap
    m = episode_metrics(g, 3.0, path, v, others, None, path)
    assert m["entered"] and m["short_gap"] is False and m["missed_gap"] is False and abs(m["wait_s"] - 2.0) < 1e-9
    assert math.isnan(m["forced_brake"]) and math.isnan(m["cut_in"])
    # (b) a controller that does NOT wait: enters at once, in front of the ring car (lag ~1 s) -> short gap; under
    #     the reactive referee the ring car is slowed -> cut-in
    r2 = np.concatenate([np.linspace(35, 25, 5), 25 - 2.0 * np.arange(1, 26)])
    xy2 = np.stack([CX + r2, np.full(n, CY)], 1)
    delayed = [[] for _ in range(n)]
    for j in range(6, 12):
        delayed[j] = [2]
    m2 = episode_metrics(g, 3.0, xy2, np.full(n, 8.0), others, delayed, path)
    assert m2["entered"] and m2["short_gap"] and m2["lag_accepted"] < 3.0
    assert m2["forced_brake"] == 1 and m2["cut_in"] is True
    # (c) a controller that stays at the line forever with an empty ring -> missed gap (freezing)
    xy3 = np.stack([CX + np.concatenate([np.linspace(35, 25, 5), np.full(25, 25.0)]), np.full(n, CY)], 1)
    empty = [dict(trackId=np.zeros(0), x=np.zeros(0), y=np.zeros(0), v=np.zeros(0), h=np.zeros(0)) for _ in range(n)]
    m3 = episode_metrics(g, 3.0, xy3, np.concatenate([np.full(5, 8.0), np.zeros(25)]), empty, None, path)
    assert not m3["entered"] and m3["missed_gap"] and m3["wait_s"] > 4
    # (d) an episode whose human path never enters is not an entry episode
    assert episode_metrics(g, 3.0, xy3, v, empty, None, xy3) is None


def test_yield_line_eval_end_to_end_on_the_fake_recording():
    """Straight road along +x at y = -50; a ring centred at (60, -50) with band 15-25 m, so the ego (x = 20.8 at the
    window's last warm-up frame, 6 m/s) crosses r_out at x = 35 within 4 s. The other cars drive radially (entering,
    not circulating), so they are not ring traffic and every lag is free. (This is the case the circulating test
    fixes: a car entering just ahead of the ego used to count as lag 0.)"""
    import json
    import subprocess
    import tempfile
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fake_round
    root = tempfile.mkdtemp()
    cfg, raw, cache = fake_round.make(root)
    ring = os.path.join(root, "ring.json")
    json.dump(dict(cx=60.0, cy=-50.0, r_in=15.0, r_out=25.0, r_mid=20.0, direction=1, n_points=0), open(ring, "w"))
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "yl", "val")
    for extra in ([], ["--reactive"]):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "yield_line_eval.py"), "--cache", cache,
                            "--data_dir", raw, "--ring_json", ring, "--t_c", "3.0", "--policies", "human,coast,brake",
                            "--max_windows", "5", "--out", out] + extra,
                           capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), cwd=root)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        assert "entry windows" in r.stdout and "critical gap t_c = 3.00 s (given)" in r.stdout
        df = pd.read_csv(out + "_episodes.csv")
        assert len(df) and set(df.policy) == {"human", "coast", "brake"}
        h = df[df.policy == "human"]
        assert h.entered.all() and (h.lag_accepted == 10.0).all() and not h.short_gap.astype(bool).any()
        assert df[df.policy == "coast"].entered.all()
        assert df[df.policy == "brake"].entered.mean() < h.entered.mean()   # braking stops short where the line is far
        if extra:
            assert (h.forced_brake == 0).all()
    ent = pd.read_csv(out + "_entries.csv")
    assert 1 in set(ent.trackId)                                     # the ego track enters the fake ring
