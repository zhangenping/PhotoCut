from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def matting_mask_rel_path(region_id: str) -> str:
    return f"masks/{region_id}.png"


def matting_mask_path(project_dir: Path, region_id: str) -> Path:
    return project_dir / matting_mask_rel_path(region_id)


def save_matting_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (mask.astype(np.uint8) * 255)
    Image.fromarray(data, mode="L").save(path, format="PNG")


def load_matting_mask(
    path: Path,
    expected_size: tuple[int, int],
) -> np.ndarray | None:
    if not path.is_file():
        return None
    with Image.open(path) as image:
        gray = image.convert("L")
        if gray.size != expected_size:
            return None
        arr = np.array(gray)
    return arr >= 128


def delete_matting_mask(path: Path) -> None:
    if path.is_file():
        path.unlink()
