"""The planner's yield term: an entering plan pays for an imagined ring road user upstream of its entry point within
the critical gap; a plan that waits, a downstream car or a far upstream car cost nothing; default config unchanged."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from roundabout_wm.config import Config
from roundabout_wm.controller.cost import CostConfig, plan_costs, yield_cost, yield_masks
from roundabout_wm.render import world_to_ego_px
from roundabout_wm.yieldline import Ring

RC = Config().render
RING = Ring(cx=0.0, cy=0.0, r_in=15.0, r_out=25.0, r_mid=20.0, direction=1)      # counter-clockwise
DT, T = 0.2, 10


def _plans():
    """Ego on the -y axis heading +y (towards the centre): 'go' at 6 m/s crosses r_out = 25 at step 9; 'wait' stays.
    -> state (2, T + 1, 4)."""
    st = np.zeros((2, T + 1, 4))
    for t in range(T + 1):
        st[0, t] = (0.0, -35.0 + 6.0 * DT * t, math.pi / 2, 6.0)
        st[1, t] = (0.0, -35.0, math.pi / 2, 0.0)
    return st


def _green_with_car(state, phi, r=20.0):
    """(1, 1, P, T, 64, 64) green with a 3 x 3 car at ring angle phi (world), seen from each plan's ego pose."""
    P = state.shape[0]
    g = torch.zeros(1, 1, P, T, RC.size, RC.size)
    car = np.array([r * math.cos(phi), r * math.sin(phi)])
    for p in range(P):
        for t in range(T):
            x, y, h = state[p, t + 1, :3]
            c, rr = world_to_ego_px(car, x, y, h, RC).round().astype(int)
            if 1 <= c < RC.size - 1 and 1 <= rr < RC.size - 1:
                g[0, 0, p, t, rr - 1:rr + 2, c - 1:c + 2] = 1.0
    return g


def test_masks_only_for_the_entering_plan_from_its_entry_step():
    st = _plans()
    Y, entering = yield_masks(st, RING, RC, CostConfig(w_yield=1.0))
    assert entering.tolist() == [True, False]
    assert Y[1].sum() == 0                                                    # waiting: nothing
    d = np.hypot(st[0, 1:, 0], st[0, 1:, 1])
    k = int(np.argmax(d <= RING.r_out))
    assert Y[0, :k].sum() == 0 and Y[0, k:].sum() > 0


def test_upstream_car_costs_the_entering_plan_only():
    st = _plans()
    cc = CostConfig(w_yield=1.0, yield_tc=3.0, yield_v=7.0)                  # zone: 21 m of arc upstream
    phi_e = -math.pi / 2
    up = _green_with_car(st, phi_e - 0.5)                                     # 10 m upstream: inside the zone
    c = yield_cost(up, st, RING, RC, cc)
    assert c[0] > 0.9 and c[1] == 0
    down = _green_with_car(st, phi_e + 0.5)                                   # already past the entry point
    assert yield_cost(down, st, RING, RC, cc)[0] == 0
    far = _green_with_car(st, phi_e - 1.5)                                    # 30 m upstream: a long enough gap
    assert yield_cost(far, st, RING, RC, cc)[0] == 0


def test_plan_costs_default_has_no_yield_term_and_weight_adds_it():
    st = _plans()
    g = _green_with_car(st, -math.pi / 2 - 0.5)
    speed = st[:, :, 3]
    acc = np.zeros((2, T))
    curv = np.zeros((2, T))
    base = plan_costs(g, speed, acc, curv, RC, CostConfig(), state=st, ring=RING)
    assert torch.all(base["yield"] == 0)
    on = plan_costs(g, speed, acc, curv, RC, CostConfig(w_yield=5.0), state=st, ring=RING)
    assert torch.allclose(on["total"] - base["total"], 5.0 * on["yield"])
    assert on["yield"][0] > 0.9 and on["yield"][1] == 0
    # without a ring the weight does nothing
    none = plan_costs(g, speed, acc, curv, RC, CostConfig(w_yield=5.0), state=st, ring=None)
    assert torch.allclose(none["total"], base["total"])


def test_planner_scores_with_the_yield_term_on_the_fake_recording():
    from test_drive_video import _setup
    from roundabout_wm.controller.planner import ModelPlanner
    S = _setup()
    env, cfg = S["env"], S["cfg"]
    pl = ModelPlanner(S["m"], S["stats"], cfg, cc=CostConfig(w_yield=5.0), samples=1, masks=1)
    pl.ring = Ring(cx=60.0, cy=-50.0, r_in=15.0, r_out=25.0, r_mid=20.0, direction=1)
    obs = env.reset(S["w"])
    pl.reset(env)
    paths, cm = pl.score(obs)
    assert cm["yield"].shape == (len(pl.names),) and torch.all(cm["yield"] >= 0)
    a = pl.act(env, obs)
    assert np.isfinite(a).all() if hasattr(a, "__len__") else np.isfinite(a)
