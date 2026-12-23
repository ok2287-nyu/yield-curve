"""Pre-render the closed-loop drives of every curated scene, so the live demo answers instantly.

    python demo/precompute.py --cache ../demo_cache --data_dir ../round-dataset-v1.1/data [--referee replay reactive]

About 30 s per scene, model and referee on a laptop CPU. Output goes to the same folder the app reads (demo_out next to
the cache), and is derived from rounD: keep it on this machine.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--models", default=os.path.join(HERE, "models.json"))
    p.add_argument("--referee", nargs="+", default=["replay"], choices=["replay", "reactive"])
    p.add_argument("--limit", type=int, default=None, help="only the first N scenes")
    a = p.parse_args()
    zoo = core.Zoo(a.models, a.cache, a.data_dir)
    out = os.path.join(os.path.dirname(os.path.abspath(a.cache)), "demo_out")
    scenes = json.load(open(os.path.join(HERE, "scenes.json")))["scenes"][:a.limit]
    for s in scenes:
        for name in zoo.names:
            for ref in a.referee:
                path, m = core.drive(zoo, name, s["window"], ref, out)
                print(f"{s['window']:>6} {name:16s} {ref:9s} {core.describe(m)}")


if __name__ == "__main__":
    main()
