"""Animation helpers with no torch: used by the live engine (core.py), the exporter and the static Space app."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ui_common import ATTRIBUTION

STEPS = 20           # 4 s: the horizon the models are trained for


def font(size: int = 12):
    try:
        return ImageFont.load_default(size=size)       # a scalable font (Pillow >= 10.1): proper letter spacing
    except TypeError:
        return ImageFont.load_default()


def footer(width: int) -> np.ndarray:
    """A thin strip carrying the dataset attribution, so a screenshot or a recording of any animation has it too."""
    im = Image.new("RGB", (width, 18), (30, 30, 30))
    ImageDraw.Draw(im).text((6, 3), ATTRIBUTION, fill=(190, 190, 190), font=font(11))
    return np.asarray(im)


def banner(text: str, width: int) -> np.ndarray:
    im = Image.new("RGB", (width, 20), (44, 44, 62))
    ImageDraw.Draw(im).text((6, 3), text, fill=(255, 255, 255), font=font(13))
    return np.asarray(im)


def encode_leash(rows: list[np.ndarray]) -> bytes:
    """Stack the models' rows (same scale), add the attribution strip, and encode the animated GIF."""
    T = rows[0].shape[0]
    n_warm = T - STEPS
    frames = []
    for t in range(T):
        body = np.concatenate([r[t] for r in rows], 0)
        frames.append(Image.fromarray(np.concatenate([body, footer(body.shape[1])], 0)))
    dur = [200] * len(frames)
    dur[0], dur[n_warm - 1], dur[-1] = 600, 500, 1500
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=dur, loop=0)
    return buf.getvalue()


def leash_scale(n_models: int) -> int:
    """Four or more models use smaller tiles so the picture stays on one screen."""
    return 3 if n_models <= 3 else 2
