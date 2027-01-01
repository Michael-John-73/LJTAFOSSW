"""Mixing and post-processing on sRGB images (가설_실험계획.md §5.4).

Y = T(alpha*X_a + (1-alpha)*X_b), computed in float on [0,1], quantized to 8-bit
(the composite is an ordinary image file), then T is applied with Pillow.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .manifests import TRANSFORMS


def load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def mix(xa: np.ndarray, xb: np.ndarray | None, alpha: float) -> np.ndarray:
    if xb is None:
        return xa.copy()
    y = alpha * xa.astype(np.float32) + (1.0 - alpha) * xb.astype(np.float32)
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def jpeg(x: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format="JPEG", quality=quality, subsampling=2, optimize=False)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def resize_half(x: np.ndarray) -> np.ndarray:
    h, w = x.shape[:2]
    im = Image.fromarray(x)
    small = im.resize((w // 2, h // 2), Image.BICUBIC, reducing_gap=None)
    return np.asarray(small.resize((w, h), Image.BICUBIC), dtype=np.uint8)


def apply(x: np.ndarray, t: int | str) -> np.ndarray:
    name = TRANSFORMS[t] if isinstance(t, (int, np.integer)) else t
    if name == "none":
        return x
    if name == "jpeg80":
        return jpeg(x, 80)
    if name == "jpeg50":
        return jpeg(x, 50)
    if name == "jpeg35":
        return jpeg(x, 35)
    if name == "resize05":
        return resize_half(x)
    if name == "resize05_jpeg50":
        return jpeg(resize_half(x), 50)
    raise ValueError(name)
