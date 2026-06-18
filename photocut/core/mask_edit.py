from __future__ import annotations

import cv2
import numpy as np


def paint_brush(
    mask: np.ndarray,
    x: int,
    y: int,
    radius: int,
    *,
    remove: bool,
) -> None:
    height, width = mask.shape
    radius = max(1, radius)
    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(height, y + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    circle = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    patch = mask[y0:y1, x0:x1]
    if remove:
        patch[circle] = True
    else:
        patch[circle] = False


def paint_brush_stroke(
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    *,
    remove: bool,
) -> None:
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for step in range(steps + 1):
        t = step / steps
        x = int(round(x0 + (x1 - x0) * t))
        y = int(round(y0 + (y1 - y0) * t))
        paint_brush(mask, x, y, radius, remove=remove)


def fill_polygon(
    mask: np.ndarray,
    points: list[tuple[int, int]],
    *,
    remove: bool,
) -> None:
    if len(points) < 3:
        return
    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    fill = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(fill, [pts], 1)
    region = fill.astype(bool)
    if remove:
        mask[region] = True
    else:
        mask[region] = False
