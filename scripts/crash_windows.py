"""Which windows does each world model crash in, and did the OTHER model see the danger? (numbers only)

    # 1. sets of crash windows from closed-loop CSVs already written by replay_eval.py (seconds, no rerun)
    python scripts/crash_windows.py --closed runs/encoder_eval/horizon/closed_T20--reactive.csv \
        --baseline runs/encoder_eval/e1muB/closed_val_react.csv
    # 2. mechanism: rerun those windows with the crashing model driving and the other model "shadowing" (GPU)
    python scripts/crash_windows.py --closed runs/encoder_eval/horizon/closed_T20--reactive.csv --rerun \
        --cache ../round_cache --data_dir ../round_data --ckpts runs/ab_inv4_01/last.pt runs/e1mu_B/last.pt \
        --plan_T 20 --reactive --out runs/encoder_eval/horizon/crash_T20_react.csv

Part 1 splits the front-collision windows of the two model planners (--a / --b, substrings of the policy names) into
A only / B only / both, with the time of the collision, and (--baseline, e.g. the 2 s planner run) whether the same
model also crashed there with the shorter horizon.
Part 2 (--rerun) replays every "only" window with the crashing model's planner driving (the same seeds as
replay_eval.py, so the episode reproduces) while the other model scores exactly the same observation history at every
step ("shadow"; same plans, cost weights, acc_prev). Per step it records the driver's pick and both models' imagined
risk for every plan. Reported over the last --window_s seconds before the collision:
    pick risk     the driver's imagined risk of the plan it picked, and the shadow's risk for that same plan
    shadow riskier share of steps where the shadow rated the driver's pick as riskier
    shadow differs share of steps where the shadow would have picked another plan
If v4 crashes because its imagined cars fade by 3-4 s, the shadow (E1-mu-B) should rate v4's picks as riskier in the
seconds before v4's collisions, and not the other way round.
Control (--control N): N windows where NEITHER model crashed, with A driving and B shadowing, summarised over the same
time span (the --window_s seconds before A's median collision time). If B rates A's picks riskier and disagrees with
them about as often there, the crash-window numbers are just a difference in scale between the models, not a sign
that B saw a danger A missed.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on the discordant pair counts b, c (binomial, p = 1/2)."""
    from math import comb
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def window_disagreement(steps, dt, window_s):
    """Per window: share of steps (in the last window_s before t_col) where the shadow would pick another plan."""
    x = steps[(steps.t * dt >= steps.t_col - window_s) & (steps.t * dt <= steps.t_col)]
    return x.groupby("window").apply(lambda g: float((g.shadow_pick != g.pick).mean()))


def cluster_bootstrap_diff(xa, xb, ca, cb, n_boot=4000, seed=0):
    """Mean(xa) - mean(xb) with a 95% interval, resampling clusters (e.g. recordings) within each group."""
    rng = np.random.default_rng(seed)
    ga = {c: xa[ca == c] for c in np.unique(ca)}
    gb = {c: xb[cb == c] for c in np.unique(cb)}
    ka, kb = list(ga), list(gb)
    out = []
    for _ in range(n_boot):
        sa = np.concatenate([ga[k] for k in rng.choice(ka, len(ka))])
        sb = np.concatenate([gb[k] for k in rng.choice(kb, len(kb))])
        out.append(sa.mean() - sb.mean())
    return float(xa.mean() - xb.mean()), np.percentile(out, [2.5, 97.5])


def crash_sets(d, a, b):
    """d: replay_eval rows. -> dict name -> DataFrame (window, t_a, t_b) for a_only / b_only / both."""
    pa = d[d.policy.str.contains(a, regex=False)].set_index("window")
    pb = d[d.policy.str.contains(b, regex=False)].set_index("window")
    if pa.empty or pb.empty:
        raise SystemExit(f"no rows for {a!r} or {b!r}; policies: {sorted(d.policy.unique())}")
    w = pa.index.intersection(pb.index)
    j = pd.DataFrame(dict(ca=pa.loc[w, "col_front"].astype(bool), cb=pb.loc[w, "col_front"].astype(bool),
                          t_a=pa.loc[w, "t_front"], t_b=pb.loc[w, "t_front"]))
    return {"a_only": j[j.ca & ~j.cb], "b_only": j[~j.ca & j.cb], "both": j[j.ca & j.cb],
            "neither": j[~j.ca & ~j.cb]}, len(w)


class Shadowed:
    """The driver planner acts; the shadow planner scores the same observations at every step."""

    def __init__(self, driver, shadow):
        self.d, self.s, self.rows = driver, shadow, []
        driver.record_trace = True

    def reset(self, env):
        self.d.reset(env); self.s.reset(env)
        self.d.trace, self.rows = [], []

    def act(self, env, obs):
        import torch
        if obs["t"] > 0:
            self.s._observe(obs)
        self.s.acc_prev = self.d.acc_prev
        _, cs = self.s.score(obs)
        a = self.d.act(env, obs)
        tr = self.d.trace[-1]
        names = self.d.names
        self.rows.append(dict(t=int(obs["t"]), pick=tr["pick"],
                              shadow_pick=names[int(torch.argmin(cs["total"]))],
                              **{f"d_risk_{n}": tr[f"risk_{n}"] for n in names},
                              **{f"s_risk_{n}": float(cs["risk"][i]) for i, n in enumerate(names)}))
        return a


def summarise(steps, dt, window_s):
    """steps: per-step rows of one set (with t_col). -> dict of the last-seconds statistics."""
    x = steps[(steps.t * dt >= steps.t_col - window_s) & (steps.t * dt <= steps.t_col)]
    if x.empty:
        return {}
    dr = np.array([r[f"d_risk_{r['pick']}"] for _, r in x.iterrows()])
    sr = np.array([r[f"s_risk_{r['pick']}"] for _, r in x.iterrows()])
    return dict(steps=len(x), windows=x.window.nunique(), pick_risk_driver=float(dr.mean()),
                pick_risk_shadow=float(sr.mean()), shadow_riskier=float((sr > dr).mean()),
                shadow_differs=float((x.shadow_pick != x.pick).mean()))


def report(st, d, a, dt):
    """Print the last-seconds summaries per set, and the per-window disagreement of crash vs control windows."""
    sets, _ = crash_sets(d, a.a, a.b)
    t_ref = float(sets["a_only"].t_a.median()) if len(sets["a_only"]) else 2.5
    print(f"\nlast {a.window_s:.1f} s before each reproduced collision (driver = the model that crashed; "
          f"shadow = the other, same observations):")
    for k in ("a_only", "b_only", "control"):
        x = st[(st.set == k) & st.reproduced] if len(st) else st
        s_ = summarise(x, dt, a.window_s) if len(x) else {}
        if s_:
            drv = a.b if k == "b_only" else a.a
            lab = f"control, {a.window_s:.1f} s before {t_ref:.1f} s" if k == "control" else k
            print(f"  {lab} (driver {drv}): {s_['windows']} windows, {s_['steps']} steps | imagined risk of the pick: "
                  f"driver {s_['pick_risk_driver']:.3f}, shadow {s_['pick_risk_shadow']:.3f} | shadow rates the pick "
                  f"riskier {s_['shadow_riskier']:.2f} | shadow would pick differently {s_['shadow_differs']:.2f}")
    if len(st) and (st.set == "control").any() and (st.set == "a_only").any():
        rec = d.drop_duplicates("window").set_index("window")["rec"] if "rec" in d.columns else None
        da = window_disagreement(st[(st.set == "a_only") & st.reproduced], dt, a.window_s)
        dc = window_disagreement(st[(st.set == "control") & st.reproduced], dt, a.window_s)
        cl = (lambda w: rec.loc[w].to_numpy()) if rec is not None else (lambda w: np.asarray(w))
        diff, ci = cluster_bootstrap_diff(da.to_numpy(), dc.to_numpy(), cl(da.index), cl(dc.index), seed=a.seed)
        unit = "recordings" if rec is not None else "windows"
        print(f"  per-window disagreement: crash windows {da.mean():.2f} (n {len(da)}) vs control {dc.mean():.2f} "
              f"(n {len(dc)}) | difference {diff:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] (95%, resampling {unit})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--closed", required=True, help="replay_eval.py CSV (both model planners in the same run)")
    p.add_argument("--baseline", default=None, help="another replay_eval CSV of the same windows (e.g. the 2 s run)")
    p.add_argument("--a", default="ab_inv4_01")
    p.add_argument("--b", default="e1mu_B")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--cache", default=None)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--ckpts", nargs=2, default=None, help="checkpoints of A and B, in that order")
    p.add_argument("--split", default="val")
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--reactive", action="store_true")
    p.add_argument("--plan_T", type=int, default=20)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--masks", type=int, default=4)
    p.add_argument("--w_prog", type=float, default=0.5, help="as replay_eval.py's default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window_s", type=float, default=2.0)
    p.add_argument("--control", type=int, default=0, help="also rerun N windows where neither model crashed")
    p.add_argument("--from_steps", default=None,
                   help="skip the rerun: summarise a per-step CSV written by an earlier --rerun --out (CPU, seconds)")
    p.add_argument("--out", default=None, help="per-step CSV of the reruns")
    a = p.parse_args()

    d = pd.read_csv(a.closed)
    sets, n = crash_sets(d, a.a, a.b)
    print(f"{a.closed}: {n} windows | front collisions: {a.a} only {len(sets['a_only'])}, {a.b} only "
          f"{len(sets['b_only'])}, both {len(sets['both'])} | exact McNemar p = "
          f"{mcnemar_exact(len(sets['a_only']), len(sets['b_only'])):.4f} (assumes independent windows)")
    for k, v in sets.items():
        if len(v):
            col = "t_a" if k != "b_only" else "t_b"
            print(f"  {k:7s} windows {sorted(v.index.tolist())} | collision at {v[col].median():.1f} s (median)")
    if a.baseline:
        base = pd.read_csv(a.baseline)
        bs, _ = crash_sets(base, a.a, a.b)
        crashed = {m: set(bs["both"].index) | set(bs[f"{m}_only"].index) for m in ("a", "b")}
        for k, m in (("a_only", "a"), ("b_only", "b")):
            w = set(sets[k].index)
            if w:
                print(f"  of the {len(w)} {k} windows, {len(w & crashed[m])} also crashed with the baseline run")

    if not a.rerun and not a.from_steps:
        return
    if a.from_steps:
        from roundabout_wm.config import Config
        report(pd.read_csv(a.from_steps), d, a, Config().data.dt)
        return
    import torch
    from roundabout_wm.config import Config
    from roundabout_wm.controller.cost import CostConfig
    from roundabout_wm.controller.planner import ModelPlanner
    from roundabout_wm.controller.replay import ReplayEnv, run_episode
    from roundabout_wm.models.world_model import WMConfig, WorldModel
    if not (a.cache and a.data_dir and a.ckpts):
        raise SystemExit("--rerun needs --cache, --data_dir and --ckpts A B")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    split = json.load(open(os.path.join(a.cache, "split.json")))[a.split]
    env = ReplayEnv(a.cache, a.data_dir, split, cfg, horizon=a.horizon, reactive=a.reactive)
    cc = CostConfig(w_prog=a.w_prog)
    planners = []
    for path in a.ckpts:
        s = torch.load(path, map_location=dev)
        m = WorldModel(WMConfig(**s["wm_cfg"])).to(dev).eval()
        m.load_state_dict(s["model"])
        planners.append(lambda m=m, s=s: ModelPlanner(m, s["stats"], cfg, cc=cc, T=a.plan_T, samples=a.samples,
                                                      masks=a.masks, seed=a.seed, device=dev))
    rows, dt = [], cfg.data.dt
    runs = [("a_only", w) for w in sorted(sets["a_only"].index)] + [("b_only", w) for w in sorted(sets["b_only"].index)]
    t_ref = float(sets["a_only"].t_a.median()) if len(sets["a_only"]) else 2.5
    if a.control:
        pool = sorted(sets["neither"].index)
        pick = np.random.default_rng(a.seed).choice(pool, min(a.control, len(pool)), replace=False)
        runs += [("control", int(w)) for w in sorted(pick)]
    for k, w in runs:
        drv, shd = (1, 0) if k == "b_only" else (0, 1)
        pol = Shadowed(planners[drv](), planners[shd]())
        met = run_episode(env, pol, int(w))
        if k == "control":                                 # no collision expected: use A's median crash time
            t_col, ok = t_ref, not met["col_front"]
        else:
            t_col, ok = (met["t_front"] if met["col_front"] else np.nan), bool(met["col_front"])
        for r in pol.rows:
            rows.append(dict(set=k, window=int(w), driver=a.a if drv == 0 else a.b, t_col=t_col,
                             reproduced=ok, **r))
        if k == "control":
            print(f"  control window {w}: {'no collision' if ok else 'COLLISION (excluded)'}")
        else:
            print(f"  {k} window {w}: front collision {'reproduced' if ok else 'NOT reproduced'}"
                  + (f" at {t_col:.1f} s" if ok else ""))
    st = pd.DataFrame(rows)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        st.to_csv(a.out, index=False)
    report(st, d, a, dt)
    if a.out:
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
