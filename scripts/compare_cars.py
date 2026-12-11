"""Paired, per-car comparison of two commit_probe runs (the *_cars.csv files: one row per target car at 4 s).

    python scripts/compare_cars.py runs/encoder_eval/commit_v4c/commit_probe_cars.csv \
        runs/encoder_eval/commit_D/commit_probe_cars.csv

Cars are matched on their window (both runs use the same windows and targets). For each kind (and all cars) and each
metric: the mean of B - A over the matched cars with a bootstrap 95 % interval (resampling cars). Numbers only.
"""
import argparse

import numpy as np
import pandas as pd

METRICS = ("kept", "oracle8", "C", "dC", "Vb", "excess", "minFDE", "ES", "missing")


def paired(a, b, metric, n_boot=2000, seed=0):
    """-> (n, mean of b - a, low, high) over cars present in both (bootstrap 95 % interval)."""
    j = a[["window", metric]].merge(b[["window", metric]], on="window", suffixes=("_a", "_b")).dropna()
    d = (j[f"{metric}_b"] - j[f"{metric}_a"]).to_numpy()
    if len(d) == 0:
        return 0, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return len(d), float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--n_boot", type=int, default=2000)
    a_ = p.parse_args()
    A, B = pd.read_csv(a_.a), pd.read_csv(a_.b)
    for d in (A, B):
        d["excess"] = (d["Vw"] - d["Vt"]).clip(lower=0)
    metrics = [m for m in METRICS if m in A.columns and m in B.columns]
    print(f"B - A per car (mean [95% bootstrap interval]); A = {a_.a}, B = {a_.b}")
    for kind in ["all"] + sorted(A.kind.unique()):
        a = A if kind == "all" else A[A.kind == kind]
        b = B if kind == "all" else B[B.kind == kind]
        cells = []
        for mtr in metrics:
            nn, mean, lo, hi = paired(a, b, mtr, a_.n_boot)
            cells.append(f"{mtr} {mean:+.2f} [{lo:+.2f},{hi:+.2f}]")
        print(f"  {kind} (n {nn}): " + "  ".join(cells))


if __name__ == "__main__":
    main()
