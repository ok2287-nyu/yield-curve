"""Yield-line metrics for the roundabout: ring geometry, the lag a driver accepts, the critical gap, cut-ins, freezing.

Definitions (the proposal's, made concrete):
    ring          the circulating carriageway: centre (cx, cy), radial band r_in .. r_out, direction of travel
                  (+1 counter-clockwise, -1 clockwise in world x / y). Estimated from the tracks (fit_ring).
    entry         a road user's distance to the centre drops from outside r_out to r_out or less; the entry angle
                  phi_e is its polar angle at that moment (the conflict point on the ring).
    lag           at time t, for entry angle phi_e: the time until the next ring road user (inside the band,
                  CIRCULATING: heading along the ring in its direction, direction x sin(heading - phi) > `tang`, so a
                  car entering just ahead of the ego is not counted; upstream of phi_e by at most half a turn; moving
                  faster than min_speed) reaches phi_e, at its current speed:
                  (angle still to travel) x r_mid / speed. Capped at `cap` (no ring traffic = a free entry).
    critical gap  Raff's method on human entries: accepted lag (the lag just before the driver crossed r_out)
                  against the largest lag the same driver rejected: offered while it waited at the yield line (within
                  `wait_zone` m outside r_out, slower than `wait_v`) and still waiting `react` s later (a gap that
                  opens as a ring car passes needs a reaction time to be taken, so the last `react` s before moving
                  off do not count as rejections). t_c is where 1 - F_accepted(t) = F_rejected(t). Free entries
                  (accepted lag = cap) are left out.
    short-gap entry   an entry with accepted lag < t_c.
    forced brake  (reactive referee only) a ring road user is slowed off its log by the ego within `after` s of the
                  ego's entry.
    cut-in        a short-gap entry that forces a ring road user to brake (reactive referee); under log replay
                  nobody can brake, so only the short-gap entry is reported.
    missed gap    (freezing) while waiting at the yield line, a lag >= t_c + margin was available and the ego still
                  had not crossed r_out `react` s later.
All lengths in metres, times in seconds, angles in radians.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

TWO_PI = 2 * math.pi


@dataclass
class Ring:
    cx: float
    cy: float
    r_in: float
    r_out: float
    r_mid: float
    direction: int               # +1 counter-clockwise (polar angle increases along travel), -1 clockwise
    n_points: int = 0

    def polar(self, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        return np.hypot(x - self.cx, y - self.cy), np.arctan2(y - self.cy, x - self.cx)

    def in_band(self, d, slack=1.0):
        return (d >= self.r_in - slack) & (d <= self.r_out + slack)

    def to_json(self, path):
        json.dump(asdict(self), open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path):
        return cls(**json.load(open(path)))


def _wrap(a):
    return (a + math.pi) % TWO_PI - math.pi


def fit_ring(tracks, dt=0.2, v_min=3.0, r_range=(8.0, 40.0), tang_cos=0.35, band=8.0):
    """tracks: iterable of (x, y, heading, speed) arrays per road user, in time order at step dt (vehicles only).
    Centre: median over turning points of position + (v / yaw rate) x left normal (each point's turning centre).
    Band: points moving tangentially (|cos(heading, radial)| < tang_cos) at a radius in r_range; r_mid their median,
    r_in / r_out the 5th / 95th percentiles of those within r_mid +- band. Direction: the sign of sin(heading - phi)
    on band points (+1 = counter-clockwise)."""
    cxs, cys = [], []
    for x, y, h, v in tracks:
        if len(x) < 3:
            continue
        w = np.diff(np.unwrap(h)) / dt
        vm = 0.5 * (v[1:] + v[:-1])
        hm = h[:-1] + 0.5 * np.diff(np.unwrap(h))
        ok = (vm > v_min) & (np.abs(w) > 1e-3)
        R = np.where(ok, vm / np.where(ok, w, 1.0), 0.0)              # signed: > 0 turning left
        ok &= (np.abs(R) >= r_range[0]) & (np.abs(R) <= r_range[1])
        xm, ym = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
        cxs.append((xm - R * np.sin(hm))[ok])
        cys.append((ym + R * np.cos(hm))[ok])
    cx, cy = np.concatenate(cxs), np.concatenate(cys)
    if len(cx) < 20:
        raise ValueError(f"fit_ring: only {len(cx)} turning points; is this a roundabout?")
    cx, cy = float(np.median(cx)), float(np.median(cy))
    ds, ss = [], []
    for x, y, h, v in tracks:
        d = np.hypot(x - cx, y - cy)
        phi = np.arctan2(y - cy, x - cx)
        tang = np.abs(np.cos(h - phi)) < tang_cos
        m = (v > v_min) & tang & (d >= r_range[0] - 2) & (d <= r_range[1] + 5)
        ds.append(d[m])
        ss.append(np.sign(np.sin(h[m] - phi[m])))
    d, s = np.concatenate(ds), np.concatenate(ss)
    if len(d) < 20:
        raise ValueError("fit_ring: no tangential motion around the fitted centre")
    r_mid = float(np.median(d))
    near = np.abs(d - r_mid) <= band
    r_in, r_out = (float(q) for q in np.percentile(d[near], [5, 95]))
    direction = 1 if np.median(s[near]) >= 0 else -1
    return Ring(cx, cy, r_in, r_out, float(np.median(d[near])), direction, int(near.sum()))


def lag(ring, phi_e, ox, oy, ov, oh, cap=10.0, min_speed=1.0, exclude_mask=None, tang=0.5):
    """Time until the next circulating ring road user reaches the conflict angle phi_e (capped at `cap`); see the
    module doc. oh: headings (rad)."""
    ox, oy, ov, oh = (np.asarray(a, dtype=np.float64) for a in (ox, oy, ov, oh))
    if ox.size == 0:
        return cap
    d, phi = ring.polar(ox, oy)
    dphi = np.mod(ring.direction * (phi_e - phi), TWO_PI)            # angle still to travel to reach phi_e
    circ = ring.direction * np.sin(oh - phi) > tang                   # moving along the ring, not entering / leaving
    ok = ring.in_band(d) & circ & (dphi <= math.pi) & (ov > min_speed)
    if exclude_mask is not None:
        ok &= ~np.asarray(exclude_mask, dtype=bool)
    if not ok.any():
        return cap
    return float(min(cap, np.min(dphi[ok] * ring.r_mid / ov[ok])))


def entry_step(ring, x, y):
    """First index k with distance <= r_out after starting outside r_out; None if the path starts inside or never
    enters."""
    d, _ = ring.polar(x, y)
    if len(d) == 0 or d[0] <= ring.r_out:
        return None
    k = np.nonzero(d <= ring.r_out)[0]
    return int(k[0]) if len(k) else None


def raff(accepted, rejected, cap=10.0, step=0.01):
    """Critical gap by Raff's method: t where 1 - F_acc(t) = F_rej(t) (empirical CDFs), linearly interpolated.
    Free entries (accepted >= cap) are dropped. NaN if either side is empty."""
    a = np.asarray([x for x in accepted if x < cap], dtype=np.float64)
    r = np.asarray(list(rejected), dtype=np.float64)
    if len(a) == 0 or len(r) == 0:
        return float("nan")
    t = np.arange(0.0, cap + step, step)
    diff = 1.0 - np.searchsorted(np.sort(a), t, side="right") / len(a) - np.searchsorted(np.sort(r), t, side="right") / len(r)
    k = np.nonzero(diff <= 0)[0]
    if not len(k):
        return float("nan")
    k = int(k[0])
    if k == 0:
        return float(t[0])
    d0, d1 = diff[k - 1], diff[k]
    return float(t[k - 1] + (t[k] - t[k - 1]) * d0 / (d0 - d1)) if d0 != d1 else float(t[k])


def human_entries(ring, tracks, frames, wait_zone=6.0, wait_v=1.5, cap=10.0, min_speed=1.0, react=1.0, dt=0.2):
    """Entries of logged road users. tracks: {trackId: (frame, x, y, speed) arrays in time order} (entering
    candidates, e.g. cars); frames: {frame: (trackId, x, y, speed, heading) arrays} (everyone who can be ring
    traffic).
    -> list of dicts: trackId, frame (of the crossing), phi_e, accepted (lag one step before crossing), rejected
    (largest lag offered while waiting at the yield line and still waiting `react` s later; NaN if none), waited_s."""
    out = []
    for tid, (fr, x, y, v) in tracks.items():
        k = entry_step(ring, x, y)
        if k is None or k < 2:
            continue
        d, phi = ring.polar(x, y)
        phi_e = float(phi[k])

        def lag_at(j):
            f = frames.get(int(fr[j]))
            if f is None:
                return cap
            otid, ox, oy, ov, oh = f
            return lag(ring, phi_e, ox, oy, ov, oh, cap, min_speed, exclude_mask=(otid == tid))

        waiting = [j for j in range(k - 1) if d[j] - ring.r_out <= wait_zone and v[j] < wait_v]
        still = int(round(react / dt))
        declined = [j for j in waiting if all(q in waiting for q in range(j, j + still + 1))]
        rej = max((lag_at(j) for j in declined), default=float("nan"))
        out.append(dict(trackId=int(tid), frame=int(fr[k]), phi_e=phi_e, accepted=lag_at(k - 1), rejected=rej,
                        waited_s=len(waiting) * dt))
    return out


def episode_metrics(ring, t_c, ego_xy, ego_v, others, delayed, path_xy, dt=0.2, wait_zone=6.0, wait_v=1.5,
                    margin=0.5, react=1.0, after=3.0, cap=10.0, min_speed=1.0):
    """One closed-loop episode.
    ego_xy (T+1, 2), ego_v (T+1,): the controller's ego at every step; others: per step a dict with trackId, x, y,
    v (speeds) and h (headings); delayed: per step the trackIds the reactive referee has slowed off their log (None = log replay);
    path_xy: the human's path (its entry point is the conflict point, also for controllers that never enter).
    -> dict: entered, lag_accepted, short_gap, forced_brake (count), cut_in, missed_gap, wait_s."""
    nan = float("nan")
    out = dict(entered=False, lag_accepted=nan, short_gap=nan, forced_brake=nan, cut_in=nan, missed_gap=False,
               wait_s=0.0)
    kp = entry_step(ring, path_xy[:, 0], path_xy[:, 1])
    if kp is None:
        return None                                                    # the human path never enters: not an entry episode
    _, phip = ring.polar(path_xy[kp, 0], path_xy[kp, 1])
    phi_e = float(phip)
    d, _ = ring.polar(ego_xy[:, 0], ego_xy[:, 1])
    if d[0] <= ring.r_out:
        return None
    k = entry_step(ring, ego_xy[:, 0], ego_xy[:, 1])

    def lag_at(j):
        o = others[j]
        return lag(ring, phi_e, o["x"], o["y"], o["v"], o["h"], cap, min_speed)

    last = len(ego_xy) - 1 if k is None else k
    react_steps = int(round(react / dt))
    waiting = [j for j in range(last) if d[j] - ring.r_out <= wait_zone and ego_v[j] < wait_v]
    out["wait_s"] = len(waiting) * dt
    for j in waiting:
        if lag_at(j) >= t_c + margin and (k is None or k > j + react_steps) and j + react_steps < len(ego_xy):
            out["missed_gap"] = True
            break
    if k is None:
        return out
    out["entered"] = True
    la = lag_at(k - 1)
    out["lag_accepted"] = la
    out["short_gap"] = bool(la < t_c)
    if delayed is not None:
        ring_ids = set()
        for j in range(k, min(len(delayed), k + int(round(after / dt)) + 1)):
            o = others[j]
            if not len(delayed[j]) or not len(o["trackId"]):
                continue
            dd, _ = ring.polar(o["x"], o["y"])
            inb = ring.in_band(dd)
            for tid in delayed[j]:
                m = (o["trackId"] == tid) & inb
                if m.any():
                    ring_ids.add(int(tid))
        out["forced_brake"] = len(ring_ids)
        out["cut_in"] = bool(out["short_gap"] and ring_ids)
    return out


class TraceRecorder:
    """Wraps a ReplayEnv controller and records, at every step it is asked to act, the ego's position and speed, the
    road users (with speeds by finite differences) and the reactive referee's delayed list. Call finish(env) after
    run_episode to add the last state."""

    def __init__(self, base):
        self.base, self.name = base, getattr(base, "name", "ctrl")
        self.trace = []

    def __getattr__(self, k):                     # summary(), episode_summary(), acc_prev, ... of the base
        return getattr(self.base, k)

    def reset(self, env):
        self.trace = []
        self.base.reset(env)

    def _rec(self, env):
        o = env.others_at(env.t)
        self.trace.append(dict(x=float(env.log[-1]["x"]), y=float(env.log[-1]["y"]), v=float(env.log[-1]["v"]),
                               trackId=np.asarray(o["trackId"]), ox=np.asarray(o["x"], dtype=np.float64),
                               oy=np.asarray(o["y"], dtype=np.float64), oh=np.asarray(o["heading"], dtype=np.float64),
                               delayed=(list(env.sim.delayed()) if getattr(env, "sim", None) is not None else None)))

    def act(self, env, obs):
        self._rec(env)
        return self.base.act(env, obs)

    def finish(self, env):
        self._rec(env)

    def arrays(self, dt):
        """-> ego_xy, ego_v, others (with finite-difference speeds), delayed (None under log replay)."""
        tr = self.trace
        ego_xy = np.array([[r["x"], r["y"]] for r in tr])
        ego_v = np.array([r["v"] for r in tr])
        others = []
        for j, r in enumerate(tr):
            nb = tr[j + 1] if j + 1 < len(tr) else (tr[j - 1] if j > 0 else None)
            v = np.zeros(len(r["trackId"]))
            if nb is not None and len(r["trackId"]):
                pos = {int(t): (x, y) for t, x, y in zip(nb["trackId"], nb["ox"], nb["oy"])}
                for i, t in enumerate(r["trackId"]):
                    p = pos.get(int(t))
                    if p is not None:
                        v[i] = math.hypot(p[0] - r["ox"][i], p[1] - r["oy"][i]) / dt
            others.append(dict(trackId=r["trackId"], x=r["ox"], y=r["oy"], v=v, h=r["oh"]))
        delayed = None if tr and tr[0]["delayed"] is None else [r["delayed"] for r in tr]
        return ego_xy, ego_v, others, delayed
