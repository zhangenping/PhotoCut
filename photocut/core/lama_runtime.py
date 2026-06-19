from __future__ import annotations

from PIL import Image

_lama_instance = None


def get_lama():
    global _lama_instance
    if _lama_instance is None:
        from simple_lama_inpainting import SimpleLama

        _lama_instance = SimpleLama()
    return _lama_instance


def resize_image(image: Image.Image, size: tuple[int, int], *, resample: int) -> Image.Image:
    if image.size == size:
        return image
    return image.resize(size, resample)


def resize_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    return resize_image(mask, size, resample=Image.Resampling.NEAREST)
