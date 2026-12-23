"""Build the static site (for a free "static" Hugging Face Space, or any web server) from the assets written by
demo/export_static.py.

    python demo/build_static_site.py --assets ../space_assets --out ../site                         # plain, public
    python demo/build_static_site.py --assets ../space_assets --out ../site --password_file pw.txt  # password-protected

The page (demo/static_site/) is plain HTML and JavaScript, with no server code. With --password_file every rendered
animation is stored encrypted (AES-256-GCM, key derived from the password by PBKDF2-SHA256) and the page decrypts it in the
visitor's browser, so the files are unreadable without the password. Without it the files are stored as they are. Either way
every animation carries the rounD attribution strip.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)

from gifs import footer
from ui_common import ATTRIBUTION_HTML, LEGEND_MODELS, LEGEND_PICTURE, model_order, slug

ITERATIONS = 600_000
import base64 as _b64  # noqa: F401
SCALES = (3, 2)

README = """---
title: Yield Curve demo
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: other
---

# Yield Curve: does a world model learn how other drivers react to the ego car?

A pre-rendered, interactive view of the project's world models on validation scenes of the rounD roundabout. The page is
password-protected: the rendered animations in this repository are encrypted and are decrypted in the browser with the
password (ask the authors). Nothing is computed on the page.

Code, report and the live (non-pre-rendered) demo: https://github.com/ok2287-nyu/yield-curve (folder `demo/`).

**rounD dataset (c) fka.** Every image here is rendered from the rounD recordings and is shown for use within the course
only, for non-commercial research and teaching; please do not redistribute. Krajewski, Moers, Bock, Vater and Eckstein,
*The rounD Dataset: A Drone Dataset of Road User Trajectories at Roundabouts in Germany*, IEEE ITSC 2020.
https://www.levelxdata.com/round-dataset
"""


README_PLAIN = README.replace(
    "A pre-rendered, interactive view of the project's world models on validation scenes of the rounD roundabout. The page is\n"
    "password-protected: the rendered animations in this repository are encrypted and are decrypted in the browser with the\n"
    "password (ask the authors). Nothing is computed on the page.",
    "A pre-rendered, interactive view of the project's world models on validation scenes of the rounD roundabout. Nothing is\n"
    "computed on the page.")


class Vault:
    def __init__(self, password: str):
        self.salt = os.urandom(16)
        self.key = hashlib.pbkdf2_hmac("sha256", password.encode(), self.salt, ITERATIONS, 32)
        self.aes = AESGCM(self.key)

    def seal(self, data: bytes) -> bytes:
        iv = os.urandom(12)
        return iv + self.aes.encrypt(iv, data, None)            # iv | ciphertext | tag: what WebCrypto decrypts


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True, compress_level=9)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--password_file", default=None, help="optional: encrypt the animations with this password")
    a = p.parse_args()
    password = open(a.password_file).read().strip() if a.password_file else None
    if password is not None and len(password) < 12:
        raise SystemExit("use a password of at least 12 characters")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} already exists; remove it first")
    gains = json.load(open(os.path.join(a.assets, "gains.json")))
    scenes = json.load(open(os.path.join(HERE, "scenes.json")))["scenes"]
    models = sorted({k.split("|", 1)[1] for k in gains}, key=model_order)
    vault = Vault(password) if password else None
    seal = vault.seal if vault else (lambda b: b)
    data = os.path.join(a.out, "data")
    for sub in ("leash", "drive"):
        os.makedirs(os.path.join(data, sub))

    # leash rows: one PNG sheet per model, scene and tile size (the T frames stacked), encrypted
    dims = {}
    n = 0
    for sc in scenes:
        for m in models:
            for s in SCALES:
                f = os.path.join(a.assets, "leash", f"{slug(m)}_w{sc['window']}_s{s}.npz")
                frames = np.load(f)["frames"]                    # (T, H, W, 3)
                T, H, W, _ = frames.shape
                dims[str(s)] = {"T": T, "h": H, "w": W}
                with open(os.path.join(data, "leash", f"{slug(m)}_w{sc['window']}_s{s}.bin"), "wb") as out:
                    out.write(seal(png_bytes(frames.reshape(T * H, W, 3))))
                n += 1
    # the attribution strips are text only: stored in the clear
    for s in SCALES:
        Image.fromarray(footer(dims[str(s)]["w"])).save(os.path.join(data, f"footer_s{s}.png"))

    # drives: the video encrypted; the outcome numbers stay readable
    drives = {}
    dsrc = os.path.join(a.assets, "drive")
    for fn in sorted(os.listdir(dsrc)):
        if not fn.endswith(".gif"):
            continue
        base = fn[:-4]
        meta = json.load(open(os.path.join(dsrc, base + ".json")))
        name = next(m for m in models if base.startswith(slug(m) + "_w"))
        rest = base[len(slug(name)) + 2:]
        w, ref = rest.split("_", 1)
        with open(os.path.join(dsrc, fn), "rb") as src, open(os.path.join(data, "drive", base + ".bin"), "wb") as out:
            out.write(seal(src.read()))
        drives.setdefault(name, {}).setdefault(w, {})[ref] = meta

    if vault:
        with open(os.path.join(data, "check.bin"), "wb") as f:
            f.write(vault.seal(b"yield-curve-ok"))
    config = {
        "kdf": {"salt": base64.b64encode(vault.salt).decode(), "iterations": ITERATIONS} if vault else None,
        "scenes": scenes, "models": models, "gains": gains, "leash": dims, "drives": drives,
        "html": {"attribution": ATTRIBUTION_HTML, "legend_models": LEGEND_MODELS, "legend_picture": LEGEND_PICTURE},
    }
    with open(os.path.join(data, "config.json"), "w") as f:
        json.dump(config, f)
    for fn in ("index.html", "style.css", "app.js"):
        shutil.copyfile(os.path.join(HERE, "static_site", fn), os.path.join(a.out, fn))
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(README if vault else README_PLAIN)
    files = [os.path.join(r, f) for r, _, fs in os.walk(a.out) for f in fs]
    total = sum(os.path.getsize(f) for f in files)
    print(f"wrote {a.out}: {total / 1e6:.0f} MB in {len(files)} files; {n} leash sheets, "
          f"{sum(len(v) for d in drives.values() for v in d.values())} drive videos, models {models}")


if __name__ == "__main__":
    main()
