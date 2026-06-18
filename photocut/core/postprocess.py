from __future__ import annotations

import numpy as np
from PIL import Image


def trim_transparent(image: Image.Image, alpha_threshold: int = 1) -> Image.Image:
    rgba = np.array(image.convert("RGBA"))
    alpha = rgba[..., 3]
    mask = alpha > alpha_threshold
    if not mask.any():
        return image.convert("RGBA")

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(cols[0]), int(cols[-1]) + 1
    return Image.fromarray(rgba[top:bottom, left:right], mode="RGBA")


def add_padding(image: Image.Image, padding: int) -> Image.Image:
    if padding <= 0:
        return image
    width, height = image.size
    padded = Image.new(
        "RGBA",
        (width + padding * 2, height + padding * 2),
        (0, 0, 0, 0),
    )
    padded.paste(image, (padding, padding))
    return padded


def has_white_edge_warning(image: Image.Image, threshold: int = 250) -> bool:
    rgba = np.array(image.convert("RGBA"))
    if rgba.shape[0] < 2 or rgba.shape[1] < 2:
        return False

    alpha = rgba[..., 3]
    edge_slices = [
        (rgba[0, :, :3], alpha[0, :]),
        (rgba[-1, :, :3], alpha[-1, :]),
        (rgba[:, 0, :3], alpha[:, 0]),
        (rgba[:, -1, :3], alpha[:, -1]),
    ]
    for rgb_edge, alpha_edge in edge_slices:
        opaque = alpha_edge > 200
        if not np.any(opaque):
            continue
        visible = rgb_edge[opaque]
        if np.any(np.all(visible >= threshold, axis=-1)):
            return True
    return False
