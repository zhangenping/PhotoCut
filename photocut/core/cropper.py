from __future__ import annotations

from PIL import Image

from photocut.models.project import Bounds


def crop_region(image: Image.Image, bounds: Bounds) -> Image.Image:
    width, height = image.size
    clamped = bounds.clamp(width, height)
    box = (
        clamped.x,
        clamped.y,
        clamped.x + clamped.w,
        clamped.y + clamped.h,
    )
    return image.crop(box)
