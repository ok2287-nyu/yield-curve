"""Yield-line metrics: cut-ins and freezing at the roundabout entry, for the human and the controllers.

    python scripts/yield_line_eval.py --cache ../round_cache --data_dir ../round_data --max_windows 300 \
        --ckpts runs/ab_inv4_01/last.pt runs/ab_anchor/last.pt --planners mpc \
        --policy_ckpts runs/pol_v4/best.pt runs/pol_anchor/best.pt [--reactive] --out runs/yield_line/val

Definitions: roundabout_wm/yieldline.py. Steps:
  1. Ring geometry (centre, band, direction) fitted on the --geom_split recordings (default train); written to
     <out>_ring.json; per-recording fits printed as a consistency check. --ring_json uses a given ring instead.
  2. Critical gap t_c by Raff's method on every car entering the ring in those recordings (accepted lag vs the
     largest lag the driver declined while waiting); entries written to <out>_entries.csv. --t_c overrides.
  3. Entry windows of --split: the human ego starts outside the ring (within --approach m of it) and crosses r_out
     within the window's 4 s future. Up to --max_windows of them (seed).
  4. Every controller drives each entry window in closed loop (log replay, or --reactive). Per episode: entered,
     accepted lag, short-gap entry (lag < t_c), ring road users forced to brake within --after s (reactive only),
     cut-in (short gap AND a ring road user forced to brake), missed gap (freezing: waited at the line while a lag
     >= t_c + --margin was available and still had not entered --react s later), time waited, collisions.
     Rows to <out>_episodes.csv; a summary per controller is printed.
Under log replay nobody brakes for the ego, so cut-in is reported as short-gap entries only.
Rendered rounD data: run on HPC / your own machine only.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from roundabout_wm.config import Config
from roundabout_wm.controller.replay import ReplayEnv, run_episode
from roundabout_wm.round_io import load_recording
from roundabout_wm.yieldline import Ring, TraceRecorder, episode_metrics, fit_ring, human_entries, raff
from replay_eval import POLICIES, load_planners, load_policies

NOT_TRAFFIC = ("pedestrian",)          # never ring traffic for the lag
EGO_CLASSES = ("car",)                 # human entries for the critical gap (the ego class)


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--geom_split", default="train", help="recordings for the ring fit and the critical gap")
    p.add_argument("--ring_json", default=None, help="use this ring instead of fitting one")
    p.add_argument("--t_c", type=float, default=None, help="use this critical gap (s) instead of estimating it")
    p.add_argument("--max_windows", type=int, default=300)
    p.add_argument("--approach", type=float, default=30.0, help="m outside r_out the ego may start")
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--reactive", action="store_true")
    p.add_argument("--wait_zone", type=float, default=6.0)
    p.add_argument("--wait_v", type=float, default=1.5)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--react", type=float, default=1.0)
    p.add_argument("--after", type=float, default=3.0)
    p.add_argument("--cap", type=float, default=10.0)
    p.add_argument("--out", default="yield_line")
    p.add_argument("--seed", type=int, default=0)
    # controllers (same meaning as in replay_eval.py)
    p.add_argument("--policies", default="human")
    p.add_argument("--ckpts", nargs="*", default=[])
    p.add_argument("--planners", default="mpc")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--masks", type=int, default=4)
    p.add_argument("--plan_T", type=int, default=10)
    p.add_argument("--w_prog", type=float, default=0.5)
    p.add_argument("--w_epi", type=float, default=None)
    p.add_argument("--w_yield", type=float, default=None, help="planner yield-cost weight (0 / unset = off)")
    p.add_argument("--yield_tc", type=float, default=None, help="default: the t_c estimated here")
    p.add_argument("--yield_v", type=float, default=None, help="default: the median circulating speed measured here")
    p.add_argument("--epi_thresh", type=float, default=None)
    p.add_argument("--fallback_thresh", type=float, default=None)
    p.add_argument("--fallback_on", choices=["epi", "risk"], default="epi")
    p.add_argument("--policy_ckpts", nargs="*", default=[])
    return p.parse_args()


def vehicle_ids(rec, classes=None, exclude=NOT_TRAFFIC):
    cls = rec.tracks_meta["class"].astype(str) if "class" in rec.tracks_meta else None
    ids = rec.tracks["trackId"].unique()
    if cls is None:
        return set(int(i) for i in ids)
    keep = cls[cls.isin(classes)] if classes else cls[~cls.isin(exclude)]
    return set(int(i) for i in keep.index) & set(int(i) for i in ids)


def geometry_and_gap(a, cfg, recs):
    """-> ring, t_c (fitted / estimated on recs unless given)."""
    loaded = {r: load_recording(a.data_dir, r, step=cfg.data.step) for r in recs}
    if a.ring_json:
        ring = Ring.from_json(a.ring_json)
        print(f"ring from {a.ring_json}: {ring}")
    else:
        def tracks_of(rec):
            veh = vehicle_ids(rec)
            return [(g.x.to_numpy(), g.y.to_numpy(), g.heading.to_numpy(), g.speed.to_numpy())
                    for t, g in rec.tracks.groupby("trackId") if int(t) in veh]
        ring = fit_ring([tr for r in recs for tr in tracks_of(loaded[r])], cfg.data.dt)
        print(f"ring (fitted on {len(recs)} recordings): centre ({ring.cx:.1f}, {ring.cy:.1f}) m, band "
              f"{ring.r_in:.1f}-{ring.r_out:.1f} m (mid {ring.r_mid:.1f}), direction "
              f"{'counter-clockwise' if ring.direction > 0 else 'clockwise'}, {ring.n_points} band points")
        for r in recs[:4]:
            try:
                g = fit_ring(tracks_of(loaded[r]), cfg.data.dt)
                print(f"   rec {r:02d} alone: centre ({g.cx:.1f}, {g.cy:.1f}), band {g.r_in:.1f}-{g.r_out:.1f}, "
                      f"direction {g.direction:+d}")
            except ValueError as e:
                print(f"   rec {r:02d}: {e}")
        ring.to_json(a.out + "_ring.json")
    rows = []
    for r in recs:
        rec = loaded[r]
        ego = vehicle_ids(rec, classes=EGO_CLASSES)
        traffic = vehicle_ids(rec)
        tr = rec.tracks[rec.tracks.trackId.isin(traffic)]
        frames = {int(f): (g.trackId.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), g.speed.to_numpy(),
                           g.heading.to_numpy()) for f, g in tr.groupby("frame")}
        tracks = {int(t): (g.frame.to_numpy(), g.x.to_numpy(), g.y.to_numpy(), g.speed.to_numpy())
                  for t, g in tr.groupby("trackId") if int(t) in ego}
        for e in human_entries(ring, tracks, frames, a.wait_zone, a.wait_v, a.cap, react=a.react, dt=cfg.data.dt):
            rows.append(dict(rec=r, **e))
    ent = pd.DataFrame(rows)
    ent.to_csv(a.out + "_entries.csv", index=False)
    acc, rej = ent.accepted.to_numpy(), ent.rejected.dropna().to_numpy()
    t_c = a.t_c if a.t_c is not None else raff(acc, rej, a.cap)
    vs = []
    for r in recs:
        tr = loaded[r].tracks
        tr = tr[tr.trackId.isin(vehicle_ids(loaded[r]))]
        d, phi = ring.polar(tr.x.to_numpy(), tr.y.to_numpy())
        circ = ring.direction * np.sin(tr.heading.to_numpy() - phi) > 0.5
        v = tr.speed.to_numpy()
        vs.append(v[ring.in_band(d, slack=0.0) & circ & (v > 1.0)])
    allv = np.concatenate(vs) if vs else np.zeros(0)
    ring_v = float(np.median(allv)) if allv.size >= 20 else float("nan")
    if np.isfinite(ring_v):
        print(f"circulating speed (band, moving along the ring): median {ring_v:.1f} m/s ({allv.size} points)")
    else:
        from roundabout_wm.controller.cost import CostConfig
        ring_v = CostConfig().yield_v
        print(f"circulating speed: too few points ({allv.size}); using the default {ring_v:.1f} m/s")
    a.ring_speed = ring_v
    json.dump({"t_c": t_c, "ring_speed": ring_v}, open(a.out + "_yield.json", "w"))
    free = (acc >= a.cap).mean() if len(acc) else float("nan")
    print(f"human entries: {len(ent)} cars ({free:.0%} free: no ring traffic within {a.cap:g} s); "
          f"{len(rej)} waited and declined a lag; accepted lag (non-free) median "
          f"{np.median(acc[acc < a.cap]) if (acc < a.cap).any() else float('nan'):.2f} s, rejected median "
          f"{np.median(rej) if len(rej) else float('nan'):.2f} s")
    print(f"critical gap t_c = {t_c:.2f} s{' (given)' if a.t_c is not None else ' (Raff)'}; human short-gap entries "
          f"(accepted < t_c) {np.mean(acc < t_c):.1%} of all entries")
    return ring, t_c


def entry_windows(a, cfg, env, ring):
    """Window indices whose human ego starts outside the ring (within --approach m) and crosses r_out in the
    window's future frames."""
    n, L = cfg.data.n_cond, cfg.data.n_cond + cfg.data.n_pred
    states = {}
    out = []
    for w in range(len(env.ds)):
        k, s_row = (int(x) for x in env.ds.index[w])
        rid = env.rec_ids[k]
        if rid not in states:
            states[rid] = np.load(os.path.join(a.cache, f"rec_{rid:02d}", "states.npy"), mmap_mode="r")
        xy = np.asarray(states[rid][s_row + n - 1:s_row + L, :2], dtype=np.float64)
        d, _ = ring.polar(xy[:, 0], xy[:, 1])
        if ring.r_out < d[0] <= ring.r_out + a.approach and (d[1:] <= ring.r_out).any():
            out.append(w)
    rng = np.random.default_rng(a.seed)
    if len(out) > a.max_windows:
        out = sorted(rng.choice(out, a.max_windows, replace=False).tolist())
    return out


def summarise(df, t_c, reactive):
    print(f"\n{'controller':32s} {'n':>4s} {'entered':>7s} {'lag acc':>7s} {'short':>6s} {'forced':>6s} "
          f"{'cut-in':>6s} {'missed':>6s} {'wait s':>6s} {'front':>6s} {'side':>6s}")
    for name, g in df.groupby("policy", sort=False):
        e = g[g.entered]
        short = e.short_gap.astype(float).mean() if len(e) else float("nan")
        forced = (e.forced_brake > 0).mean() if reactive and len(e) else float("nan")
        cut = e.cut_in.astype(float).mean() if reactive and len(e) else float("nan")
        print(f"{name:32s} {len(g):4d} {g.entered.mean():7.2f} {e.lag_accepted.median() if len(e) else float('nan'):7.2f} "
              f"{short:6.2f} {forced:6.2f} {cut:6.2f} {g.missed_gap.astype(float).mean():6.2f} {g.wait_s.mean():6.2f} "
              f"{g.col_front.mean():6.3f} {g.col_side.mean():6.3f}")
    print(f"  entered = share of episodes that crossed into the ring; lag acc = median accepted lag (s, cap = free);"
          f"\n  short = entries with lag < t_c ({t_c:.2f} s); forced = entries after which a ring road user was slowed "
          f"(reactive only);\n  cut-in = short AND forced (reactive only); missed = episodes with a missed gap "
          f"(freezing); wait s = mean time waiting at the line")


def main():
    a = args_()
    cfg = Config()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    split = json.load(open(os.path.join(a.cache, "split.json")))
    ring, t_c = geometry_and_gap(a, cfg, list(split[a.geom_split]))
    env = ReplayEnv(a.cache, a.data_dir, split[a.split], cfg, horizon=a.horizon, reactive=a.reactive)
    wins = entry_windows(a, cfg, env, ring)
    print(f"\n{len(wins)} {a.split} entry windows ({'reactive referee' if a.reactive else 'log replay'})")
    a._ring_later = True
    if a.w_yield:
        a.yield_tc = a.yield_tc if a.yield_tc is not None else t_c
        a.yield_v = a.yield_v if a.yield_v is not None else a.ring_speed
        print(f"yield term for planners: w_yield {a.w_yield:g}, t_c {a.yield_tc:.2f} s, v {a.yield_v:.1f} m/s "
              f"-> zone {a.yield_tc * a.yield_v:.1f} m of ring upstream of the entry")
    planners = load_planners(a, cfg)
    for pl in planners.values():
        pl.ring = ring
    ctrls = {**planners, **load_policies(a, cfg)}
    names = [x for x in a.policies.split(",") if x] + list(ctrls)
    rows = []
    for j, w in enumerate(wins):
        for name in names:
            base = ctrls[name] if name in ctrls else POLICIES[name]()
            rec = TraceRecorder(base)
            m = run_episode(env, rec, int(w))
            rec.finish(env)
            ego_xy, ego_v, others, delayed = rec.arrays(cfg.data.dt)
            em = episode_metrics(ring, t_c, ego_xy, ego_v, others, delayed, np.asarray(env.path.xy), cfg.data.dt,
                                 a.wait_zone, a.wait_v, a.margin, a.react, a.after, a.cap)
            if em is None:
                continue
            rows.append(dict(policy=name, window=int(w), col_front=m["col_front"], col_side=m["col_side"],
                             col_rear=m["col_rear"], progress=m.get("progress", np.nan), **em))
        if (j + 1) % 25 == 0:
            print(f"  {j + 1}/{len(wins)} windows", end="\r")
    df = pd.DataFrame(rows)
    df.to_csv(a.out + "_episodes.csv", index=False)
    summarise(df, t_c, a.reactive)
    print(f"\nwrote {a.out}_ring.json, {a.out}_entries.csv, {a.out}_episodes.csv")


if __name__ == "__main__":
    main()
