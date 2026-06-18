from __future__ import annotations

import numpy as np
from PIL import Image
from PySide6.QtGui import QImage, QPixmap


def checkerboard_preview(image: Image.Image, max_size: int = 160) -> QPixmap:
    src = image.convert("RGBA")
    width, height = src.size
    scale = min(1.0, max_size / max(width, height, 1))
    if scale < 1.0:
        width = max(1, int(width * scale))
        height = max(1, int(height * scale))
        src = src.resize((width, height), Image.Resampling.LANCZOS)

    tile = 8
    background = np.zeros((height, width, 3), dtype=np.uint8)
    light, dark = 210, 170
    for y in range(height):
        for x in range(width):
            background[y, x] = (light, light, light) if ((x // tile) + (y // tile)) % 2 else (
                dark,
                dark,
                dark,
            )

    rgba = np.array(src)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    composed = (rgba[..., :3].astype(np.float32) * alpha + background * (1.0 - alpha)).astype(
        np.uint8
    )
    qimage = QImage(
        composed.data,
        width,
        height,
        width * 3,
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimage)


def removal_mask_to_qimage(removal_mask: np.ndarray) -> QImage:
    height, width = removal_mask.shape
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[removal_mask] = (255, 55, 55, 130)
    return QImage(
        overlay.data,
        width,
        height,
        width * 4,
        QImage.Format.Format_RGBA8888,
    ).copy()
