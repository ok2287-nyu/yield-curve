"""The open-loop experiment's path: v4's stage 2 (invariance with truth targets and abduction) with --p_openloop and
sequence-level --best_of, warm-started from a deterministic stage 1."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from test_invariance import _setup as inv_setup


def test_v4_recipe_with_open_loop_and_best_of_trains():
    S = inv_setup()
    run = os.path.join(S["root"], "runs_ol")
    env = dict(os.environ, PYTHONPATH=ROOT)
    base = [sys.executable, os.path.join(ROOT, "scripts", "train_wm.py"), "--cache", S["cache"], "--runs_dir", run,
            "--steps", "2", "--batch", "4", "--workers", "0", "--val_every", "1000", "--val_batches", "1"]
    r = subprocess.run(base + ["--run", "det", "--deterministic"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    for name, extra in (("ol", ["--p_openloop", "1.0"]), ("olb", ["--p_openloop", "1.0", "--best_of", "2"])):
        r = subprocess.run(base + ["--run", name, "--init_from", os.path.join(run, "det", "last.pt"),
                                   "--pz_init_scale", "0.01", "--inv_weight", "0.1", "--inv_target", "truth",
                                   "--inv_masks", S["inv"]] + extra, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        ck = torch.load(os.path.join(run, name, "last.pt"), map_location="cpu")
        assert ck["wm_cfg"]["p_openloop"] == 1.0 and ck["wm_cfg"]["best_of"] == (2 if name == "olb" else 1)


def test_job_scripts_parse():
    for f in ("openloop_v4.sbatch", "ladder_probes.sbatch"):
        r = subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", "hpc", f)], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)
