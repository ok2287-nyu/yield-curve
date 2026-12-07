"""Print a run's training recipe (its args.json) as train_wm.py flags, leaving out the keys given with --skip and any
key starting with a --skip_prefix. Used by HPC scripts to rerun a recipe with one change.
    python scripts/recipe_args.py runs/ab_inv4_01/args.json --skip transition residual init_from
"""
import argparse
import json

ALWAYS_SKIP = {"run", "runs_dir", "cache", "workers", "wandb", "wandb_project", "wandb_entity", "max_windows"}
NEG = {"prior_sg", "teacher_forcing"}          # BooleanOptionalAction flags: --x / --no-x


def flags(a, skip=(), skip_prefix=()):
    out = []
    for k, v in a.items():
        if k in ALWAYS_SKIP or k in skip or k.startswith(tuple(skip_prefix)) or v is None:
            continue
        if k in NEG:
            out.append(f"--{k}" if v else f"--no-{k}")
        elif isinstance(v, bool):
            if v:
                out.append(f"--{k}")
        else:
            out.append(f"--{k}={v}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("args_json")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--skip_prefix", nargs="*", default=["pf_", "dp_"])
    p.add_argument("--get", default=None, help="print only this key's value")
    a = p.parse_args()
    d = json.load(open(a.args_json))
    print(d.get(a.get, "") if a.get else " ".join(flags(d, a.skip, a.skip_prefix)))
