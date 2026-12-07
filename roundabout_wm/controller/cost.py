"""Cost of an imagined (or real) future for the ego, computed on the green channel around the ego's fixed pixel.

Per step t (frame t+1 after the action):
    collision   sum(green * F) / sum(F), F = the ego's footprint (soft, as rendered)              weight w_col
    proximity   max over pixels of green * Prox_v, Prox_v = 1 alongside the ego, falling linearly to 0 at
                prox_base + prox_time * v metres ahead of its front and at prox_half_width metres to the side;
                nothing behind the ego (followers are not the ego's fault)                         weight w_prox
    progress    max(0, 1 - v / v_ref)^2,  v_ref = min(v_max, sqrt(a_lat / |curvature|))           weight w_prog
    comfort     acc^2 and ((acc_t - acc_{t-1}) / dt)^2                                            w_acc, w_jerk
    yield       (off unless w_yield > 0 and the planner has a ring) only for a plan that ENTERS the ring (the ego is
                outside r_out at the plan's start and inside it at some step): from the entry step on, max over
                pixels of green * Y, Y = 1 on the ring band upstream of the entry point within yield_tc * yield_v
                metres of arc (a ring road user that close reaches the entry point in less than the critical gap,
                so entering in front of it forces it to brake), tapering to 0 over the last quarter; max over those
                steps, averaged over samples and masks. PPUU's and our proximity zone only look ahead in the ego's
                lane, so nothing else in the cost sees that car.                                   weight w_yield
Per plan: the risk (collision + proximity terms) and progress / comfort are summed over the T steps and the risk is
averaged over prior samples (aleatoric outcomes are planned for, not penalised as spread). Epistemic: the std of
the summed risk over dropout masks (same prior noise in every mask), penalised only above epi_thresh
(calibrate: about the 90th percentile under the human's own actions), weight w_epi.
Weights are starting values (Fable 5.2's plan, Nov 11); calibrate before trusting them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..render import _fill_rects


@dataclass
class CostConfig:
    w_col: float = 10.0
    w_prox: float = 1.0
    w_prog: float = 0.2
    w_acc: float = 0.02
    w_jerk: float = 0.01
    w_epi: float = 0.5
    epi_thresh: float = 0.0
    prox_base: float = 4.0         # m ahead of the ego's front at standstill
    prox_time: float = 0.5         # s: the zone grows by this many seconds of travel
    prox_half_width: float = 2.5   # m to each side of the ego's centre line
    v_max: float = 10.0            # m/s, progress reference on straight road
    a_lat: float = 2.0             # m/s^2, comfortable lateral acceleration for the reference speed in turns
    ego_length: float = 4.5
    ego_width: float = 1.8
    w_yield: float = 0.0           # 0 = off (default): no yield term
    yield_tc: float = 3.07         # s, critical gap (Raff, from human entries on the train recordings)
    yield_v: float = 7.0           # m/s, typical circulating speed (yield_line_eval measures it)

    def to_dict(self):
        return asdict(self)


def ego_footprint(rc, cc: CostConfig):
    """(64, 64) soft footprint of the ego at its fixed pixel, pointing up."""
    m = rc.m_per_px
    hl, hw = cc.ego_length / 2 / m, cc.ego_width / 2 / m
    c, r = rc.ego_col, rc.ego_row
    corners = np.array([[[c - hw, r - hl], [c + hw, r - hl], [c + hw, r + hl], [c - hw, r + hl]]])
    return torch.from_numpy(_fill_rects(corners, rc).astype(np.float32) / 255.0)


def proximity_mask(speed, rc, cc: CostConfig):
    """speed (...,) m/s -> (..., 64, 64) proximity weights."""
    speed = torch.as_tensor(speed, dtype=torch.float32)
    idx = torch.arange(rc.size, dtype=torch.float32, device=speed.device)     # on the speed's device (GPU eval)
    fwd = (rc.ego_row - idx)[:, None].expand(rc.size, rc.size) * rc.m_per_px          # metres ahead of the centre
    lat = (rc.ego_col - idx)[None, :].expand(rc.size, rc.size).abs() * rc.m_per_px    # metres to the side
    front, back, hw = cc.ego_length / 2, -cc.ego_length / 2, cc.ego_width / 2
    reach = (cc.prox_base + cc.prox_time * speed)[..., None, None]                      # (..., 1, 1)
    w_long = torch.clamp(1 - (fwd - front) / reach, 0, 1)
    w_long = torch.where(fwd <= front, torch.ones_like(w_long), w_long)
    w_long = torch.where(fwd < back, torch.zeros_like(w_long), w_long)
    w_lat = torch.clamp(1 - (lat - hw) / (cc.prox_half_width - hw), 0, 1)
    return w_long * w_lat


def yield_masks(state, ring, rc, cc: CostConfig):
    """state (P, T + 1, 4) world x, y, heading, speed of each plan; ring a yieldline.Ring.
    -> Y (P, T, 64, 64) float32 weights for frames 1..T, zero except for an entering plan from its entry step on
    (see the module doc), and entering (P,) bool."""
    state = np.asarray(state, dtype=np.float64)
    P, T1, _ = state.shape
    T = T1 - 1
    d_all, phi_all = ring.polar(state[..., 0], state[..., 1])                     # (P, T + 1)
    entering = (d_all[:, 0] > ring.r_out) & (d_all[:, 1:] <= ring.r_out).any(1)
    Y = np.zeros((P, T, rc.size, rc.size), np.float32)
    if not entering.any():
        return Y, entering
    idx = np.arange(rc.size, dtype=np.float64)
    fwd = (rc.ego_row - idx)[:, None] * rc.m_per_px                               # (64, 1) metres ahead
    left = (rc.ego_col - idx)[None, :] * rc.m_per_px                               # (1, 64) metres to the left
    s_max = cc.yield_tc * cc.yield_v
    for p in np.where(entering)[0]:
        k = int(np.argmax(d_all[p, 1:] <= ring.r_out))                            # entry: frame k + 1
        phi_e = phi_all[p, k + 1]
        for t in range(k, T):
            x, y, h = state[p, t + 1, :3]
            c, sn = np.cos(h), np.sin(h)
            wx, wy = x + fwd * c - left * sn, y + fwd * sn + left * c              # pixel -> world (render.py)
            d, phi = ring.polar(wx, wy)
            arc = np.mod(ring.direction * (phi_e - phi), 2 * np.pi) * ring.r_mid   # metres still to travel to phi_e
            w = np.clip((s_max - arc) / (0.25 * s_max), 0, 1)
            Y[p, t] = np.where(ring.in_band(d, slack=0.5), w, 0.0)
    return Y, entering


def yield_cost(green, state, ring, rc, cc: CostConfig):
    """green (M, S, P, T, 64, 64) -> (P,) yield term (before w_yield), averaged over masks and samples."""
    Y, _ = yield_masks(state, ring, rc, cc)
    Yt = torch.from_numpy(Y).to(green.device)
    per_step = (green.float() * Yt).flatten(-2).amax(-1)                          # (M, S, P, T)
    return per_step.amax(-1).mean((0, 1))


def reference_speed(curv, cc: CostConfig):
    k = np.abs(np.asarray(curv, dtype=np.float64))
    return np.minimum(cc.v_max, np.sqrt(cc.a_lat / np.maximum(k, 1e-6)))


def step_risk(green, speed_after, rc, cc: CostConfig):
    """green (..., T, 64, 64); speed_after (P, T) or broadcastable to green's (..., T). -> (collision, proximity),
    each (..., T)."""
    F = ego_footprint(rc, cc).to(green.device)
    col = (green * F).sum((-1, -2)) / F.sum()
    prox_m = proximity_mask(speed_after, rc, cc).to(green.device)
    prox = (green * prox_m).flatten(-2).amax(-1)
    return col, prox


def plan_costs(green, speed, acc, curv, rc, cc: CostConfig, acc_prev: float = 0.0, dt: float = 0.2,
               state=None, ring=None):
    """green (M, S, P, T, 64, 64); speed (P, T + 1); acc, curv (P, T); state (P, T + 1, 4) and ring: only for the
    yield term (w_yield > 0). -> dict of per-plan tensors (P,): total, risk (mean over masks and samples),
    epistemic (std over masks), progress, comfort, yield; plus per-step collision and proximity (M, S, P, T)."""
    dev = green.device
    v_after = torch.as_tensor(speed[:, 1:], dtype=torch.float32, device=dev)          # (P, T)
    col, prox = step_risk(green, v_after, rc, cc)                                      # (M, S, P, T)
    risk_ms = (cc.w_col * col + cc.w_prox * prox).sum(-1)                              # (M, S, P)
    risk = risk_ms.mean((0, 1))
    epi = risk_ms.mean(1).std(0, unbiased=True) if risk_ms.shape[0] > 1 else torch.zeros_like(risk)
    v_ref = torch.as_tensor(reference_speed(curv, cc), dtype=torch.float32, device=dev)
    prog = (torch.clamp(1 - v_after / v_ref, min=0) ** 2).sum(-1)
    a = torch.as_tensor(acc, dtype=torch.float32, device=dev)
    da = torch.diff(torch.cat([torch.full_like(a[:, :1], acc_prev), a], 1), dim=1) / dt
    comfort = cc.w_acc * (a ** 2).sum(-1) + cc.w_jerk * (da ** 2).sum(-1)
    total = risk + cc.w_epi * torch.clamp(epi - cc.epi_thresh, min=0) + cc.w_prog * prog + comfort
    yld = torch.zeros_like(risk)
    if cc.w_yield > 0 and ring is not None and state is not None:
        yld = yield_cost(green, state, ring, rc, cc)
        total = total + cc.w_yield * yld
    return {"total": total, "risk": risk, "epistemic": epi, "progress": prog, "comfort": comfort, "yield": yld,
            "collision": col, "proximity": prox}


# ---- headway check (a safety layer that does not need the model to draw a collision) ----------------------------
def predicted_gap(green, rc, cc: CostConfig, thresh: float = 0.25, corridor: float = 0.5):
    """green (..., 64, 64) -> (...,) metres from the ego's front to the nearest pixel with green > thresh in its lane
    corridor (|lateral| < ego half width + corridor), from the ego's rear forward; inf if none. A car on the ego
    gives 0."""
    idx = torch.arange(rc.size, dtype=torch.float32, device=green.device)
    fwd = (rc.ego_row - idx)[:, None].expand(rc.size, rc.size) * rc.m_per_px
    lat = (rc.ego_col - idx)[None, :].expand(rc.size, rc.size).abs() * rc.m_per_px
    zone = (lat < cc.ego_width / 2 + corridor) & (fwd > -cc.ego_length / 2)
    dist = torch.clamp(fwd - cc.ego_length / 2, min=0)
    d = torch.where((green > thresh) & zone, dist, torch.full_like(dist, float("inf")))
    return d.flatten(-2).amin(-1)


def headway_violation(gap, speed_after, d0=2.0, tau=1.0, lead_vmax=None, dt=0.2):
    """gap (..., T) predicted gaps (predicted_gap per step); speed_after (..., T) ego speed at those steps.
    Violation if at any step gap < d0 + tau * v. lead_vmax (m/s): if set, a lead seen at one step cannot pull away
    faster than lead_vmax: gap_t is capped at gap_{t-1} + (lead_vmax - v_t) * dt, so a car the model lets fade or
    vanish while the ego closes in still counts. -> (...,) bool, and the (capped) gaps."""
    gap = torch.as_tensor(gap, dtype=torch.float32)
    v = torch.as_tensor(speed_after, dtype=torch.float32, device=gap.device).expand_as(gap)
    if lead_vmax is not None:
        g = [gap[..., 0]]
        for t in range(1, gap.shape[-1]):
            g.append(torch.minimum(gap[..., t], g[-1] + (lead_vmax - v[..., t]) * dt))
        gap = torch.stack(g, -1)
    return (gap < d0 + tau * v).any(-1), gap
