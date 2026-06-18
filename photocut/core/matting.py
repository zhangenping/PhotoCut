from __future__ import annotations

import io
import logging
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from photocut.models.project import Region

logger = logging.getLogger(__name__)

MATTING_MODES = ("none", "auto_corner", "colorkey", "ai")
MATTING_PREVIEW_MODES = ("hybrid", "border")
MAX_CARD_TOLERANCE = 44
DEFAULT_CARD_TOLERANCE = 32
FOREGROUND_PROTECT_MARGIN = 12
DEFAULT_EDGE_FEATHER = 1
SOFT_ALPHA_LOW_MARGIN = 4
SOFT_ALPHA_HIGH_EXTRA = 4


@dataclass
class MattingPreviewResult:
    result: Image.Image
    removal_mask: np.ndarray
    local_background: tuple[int, int, int]
    removed_ratio: float


@dataclass(frozen=True)
class MattingReference:
    background_rgb: tuple[int, int, int]
    tolerance: int


@lru_cache(maxsize=1)
def _rembg_session():
    from rembg import new_session

    return new_session("u2net")


def is_auto_region(region: Region) -> bool:
    if "sample" in region.tags:
        return False
    if region.suggested:
        return True
    tags = set(region.tags)
    return bool(tags & {"auto", "ref"})


def extract_border_background(image: Image.Image) -> tuple[int, int, int]:
    rgba = np.array(image.convert("RGBA"))
    border = np.concatenate(
        [
            rgba[0, :, :3],
            rgba[-1, :, :3],
            rgba[:, 0, :3],
            rgba[:, -1, :3],
        ],
        axis=0,
    )
    return tuple(int(channel) for channel in np.median(border, axis=0))


def _border_connected_bg_mask(
    rgb: np.ndarray,
    background: tuple[int, int, int],
    tolerance: int,
) -> np.ndarray:
    """True where pixels are similar to background AND connected to image border."""
    height, width = rgb.shape[:2]
    bg = np.array(background[:3], dtype=np.int16)
    similar = np.max(np.abs(rgb.astype(np.int16) - bg), axis=-1) <= tolerance

    remove = np.zeros((height, width), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    def try_seed(y: int, x: int) -> None:
        if similar[y, x] and not remove[y, x]:
            remove[y, x] = True
            queue.append((y, x))

    for x in range(width):
        try_seed(0, x)
        try_seed(height - 1, x)
    for y in range(height):
        try_seed(y, 0)
        try_seed(y, width - 1)

    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width and similar[ny, nx] and not remove[ny, nx]:
                remove[ny, nx] = True
                queue.append((ny, nx))

    return remove


def _center_opaque_ratio(alpha: np.ndarray) -> float:
    height, width = alpha.shape
    center_y, center_x = height // 2, width // 2
    radius = max(4, min(height, width) // 8)
    patch = alpha[
        center_y - radius : center_y + radius,
        center_x - radius : center_x + radius,
    ]
    if patch.size == 0:
        return 1.0
    return float((patch > 200).mean())


def calibrate_card_tolerance(
    sample_crop: Image.Image,
    bg: tuple[int, int, int],
    default: int = DEFAULT_CARD_TOLERANCE,
) -> int:
    rgb = np.array(sample_crop.convert("RGB"), dtype=np.int16)
    height, width = rgb.shape[:2]
    center_y, center_x = height // 2, width // 2
    radius = max(8, min(height, width) // 8)

    best = min(max(default, 16), MAX_CARD_TOLERANCE)
    for tolerance in range(16, MAX_CARD_TOLERANCE + 1, 2):
        bg_mask = _border_connected_bg_mask(rgb, bg, tolerance)
        center_removed = bg_mask[
            center_y - radius : center_y + radius,
            center_x - radius : center_x + radius,
        ].mean()
        if center_removed > 0.08:
            break
        best = tolerance
    return best


def build_matting_reference(sample: Region, source_image: Image.Image) -> MattingReference:
    from photocut.core.cropper import crop_region

    crop = crop_region(source_image, sample.bounds)
    background = extract_border_background(crop)
    tolerance = calibrate_card_tolerance(
        crop,
        background,
        default=min(max(sample.export.tolerance, DEFAULT_CARD_TOLERANCE), MAX_CARD_TOLERANCE),
    )
    return MattingReference(background_rgb=background, tolerance=tolerance)


def colorkey_rgba(
    image: Image.Image,
    key_rgb: tuple[int, int, int],
    tolerance: int = 16,
) -> Image.Image:
    rgba = np.array(image.convert("RGBA"), dtype=np.int16)
    key = np.array(key_rgb[:3], dtype=np.int16)
    dist = np.max(np.abs(rgba[..., :3] - key), axis=-1)
    rgba[..., 3] = np.where(dist <= tolerance, 0, rgba[..., 3])
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def sample_corner_color(image: Image.Image) -> tuple[int, int, int]:
    rgba = image.convert("RGBA")
    width, height = rgba.size
    pixels = [
        rgba.getpixel((0, 0))[:3],
        rgba.getpixel((width - 1, 0))[:3],
        rgba.getpixel((0, height - 1))[:3],
        rgba.getpixel((width - 1, height - 1))[:3],
    ]
    return tuple(int(sum(channel) / len(pixels)) for channel in zip(*pixels))


def compute_removal_mask(
    image: Image.Image,
    *,
    tolerance: int,
    mode: str = "hybrid",
    background_rgb: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return bool mask (True = remove) and the local background color used."""
    local_bg = background_rgb or extract_border_background(image)
    rgba = np.array(image.convert("RGBA"))
    rgb = rgba[..., :3]

    if mode == "border":
        return _border_connected_bg_mask(rgb, local_bg, tolerance), local_bg

    rgb_i = rgb.astype(np.int16)
    bg_i = np.array(local_bg, dtype=np.int16)
    dist = np.max(np.abs(rgb_i - bg_i), axis=-1)
    remove = dist <= tolerance
    protect = dist > tolerance + FOREGROUND_PROTECT_MARGIN
    return remove & ~protect, local_bg


def _color_distance(rgb: np.ndarray, background: tuple[int, int, int]) -> np.ndarray:
    bg_i = np.array(background[:3], dtype=np.int16)
    return np.max(np.abs(rgb.astype(np.int16) - bg_i), axis=-1).astype(np.float32)


def _feather_alpha_edges(alpha: np.ndarray, radius_px: int) -> np.ndarray:
    if radius_px <= 0:
        return alpha
    import cv2

    normalized = alpha.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(normalized, (0, 0), radius_px * 0.6 + 0.25)
    opaque = (normalized >= 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge = cv2.morphologyEx(opaque, cv2.MORPH_GRADIENT, kernel) > 0
    merged = np.where(edge, blurred, normalized)
    return (np.clip(merged, 0.0, 1.0) * 255.0).astype(np.uint8)


def _soft_keep_alpha(
    rgb: np.ndarray,
    original_alpha: np.ndarray,
    background: tuple[int, int, int],
    tolerance: int,
    removal_mask: np.ndarray,
    *,
    edge_feather: int = DEFAULT_EDGE_FEATHER,
) -> np.ndarray:
    dist = _color_distance(rgb, background)
    t0 = float(max(0, tolerance - SOFT_ALPHA_LOW_MARGIN))
    t1 = float(tolerance + SOFT_ALPHA_HIGH_EXTRA + max(0, edge_feather) * 2)
    soft = np.clip((dist - t0) / max(1.0, t1 - t0), 0.0, 1.0)

    orig = original_alpha.astype(np.float32) / 255.0
    keep = soft * orig
    keep = np.where(removal_mask & (dist <= float(tolerance)), 0.0, keep)
    keep = np.where(
        (~removal_mask) | (dist >= float(tolerance + FOREGROUND_PROTECT_MARGIN)),
        np.maximum(keep, orig),
        keep,
    )
    alpha = (np.clip(keep, 0.0, 1.0) * 255.0).astype(np.uint8)
    return _feather_alpha_edges(alpha, edge_feather)


def apply_removal_mask(
    image: Image.Image,
    removal_mask: np.ndarray,
    *,
    background_rgb: tuple[int, int, int] | None = None,
    tolerance: int | None = None,
    edge_feather: int = DEFAULT_EDGE_FEATHER,
) -> Image.Image:
    rgba = np.array(image.convert("RGBA"))
    out = rgba.copy()
    use_soft = (
        background_rgb is not None
        and tolerance is not None
        and edge_feather > 0
    )
    if use_soft:
        out[..., 3] = _soft_keep_alpha(
            rgba[..., :3],
            rgba[..., 3],
            background_rgb,
            tolerance,
            removal_mask,
            edge_feather=edge_feather,
        )
    else:
        out[..., 3] = np.where(removal_mask, 0, rgba[..., 3])
        if edge_feather > 0:
            out[..., 3] = _feather_alpha_edges(out[..., 3], edge_feather)
    return Image.fromarray(out, mode="RGBA")


def preview_matting(
    image: Image.Image,
    *,
    tolerance: int,
    mode: str = "hybrid",
    edge_feather: int = DEFAULT_EDGE_FEATHER,
) -> MattingPreviewResult:
    removal_mask, local_bg = compute_removal_mask(
        image,
        tolerance=tolerance,
        mode=mode,
    )
    result = apply_removal_mask(
        image,
        removal_mask,
        background_rgb=local_bg,
        tolerance=tolerance,
        edge_feather=edge_feather,
    )
    alpha = np.array(result)[..., 3]
    removed_ratio = float((alpha < 128).mean()) if alpha.size else 0.0
    return MattingPreviewResult(
        result=result,
        removal_mask=removal_mask,
        local_background=local_bg,
        removed_ratio=removed_ratio,
    )


def local_card_matting(
    image: Image.Image,
    reference: MattingReference,
    *,
    mode: str = "hybrid",
    edge_feather: int = DEFAULT_EDGE_FEATHER,
) -> Image.Image:
    """Remove UI card background using this crop's own border color."""
    local_bg = extract_border_background(image)
    tolerance = min(reference.tolerance, MAX_CARD_TOLERANCE)
    removal_mask, _ = compute_removal_mask(
        image,
        tolerance=tolerance,
        mode=mode,
        background_rgb=local_bg,
    )
    result = apply_removal_mask(
        image,
        removal_mask,
        background_rgb=local_bg,
        tolerance=tolerance,
        edge_feather=edge_feather,
    )

    if mode == "hybrid" and _center_opaque_ratio(np.array(result)[..., 3]) < 0.85:
        logger.info(
            "Hybrid matting damaged center, falling back to border-only (local bg=%s)",
            local_bg,
        )
        removal_mask, _ = compute_removal_mask(
            image,
            tolerance=tolerance,
            mode="border",
            background_rgb=local_bg,
        )
        result = apply_removal_mask(
            image,
            removal_mask,
            background_rgb=local_bg,
            tolerance=tolerance,
            edge_feather=edge_feather,
        )

    return result


def border_flood_remove(
    image: Image.Image,
    tolerance: int = 36,
    *,
    background_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    if background_rgb is None:
        background_rgb = extract_border_background(image)
    removal_mask, _ = compute_removal_mask(
        image,
        tolerance=tolerance,
        mode="border",
        background_rgb=background_rgb,
    )
    return apply_removal_mask(image, removal_mask)


def _rembg_remove(image: Image.Image) -> Image.Image:
    from rembg import remove

    rgba = image.convert("RGBA")
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG")
    result = remove(buffer.getvalue(), session=_rembg_session())
    if isinstance(result, bytes):
        return Image.open(io.BytesIO(result)).convert("RGBA")
    return result.convert("RGBA")


def ai_remove_background(image: Image.Image) -> Image.Image:
    try:
        return _rembg_remove(image)
    except Exception as exc:
        logger.warning("AI model unavailable, using border flood fallback: %s", exc)
        return border_flood_remove(image)


def _matting_removed_enough(image: Image.Image, tolerance: int) -> bool:
    result = local_card_matting(
        image,
        MattingReference(extract_border_background(image), tolerance),
    )
    alpha = np.array(result.split()[3])
    return float((alpha == 0).mean()) >= 0.08


def apply_matting(
    image: Image.Image,
    matting: str,
    key_color: list[int] | None = None,
    tolerance: int = 16,
    *,
    reference: MattingReference | None = None,
) -> Image.Image:
    if matting == "none":
        return image.convert("RGBA")
    if matting == "colorkey":
        if key_color is None or len(key_color) < 3:
            raise ValueError("colorkey matting requires keyColor [R, G, B]")
        return colorkey_rgba(image, tuple(key_color[:3]), tolerance)
    if matting == "auto_corner":
        key = sample_corner_color(image)
        return colorkey_rgba(image, key, tolerance)
    if matting == "ai":
        ref = reference or MattingReference(
            extract_border_background(image),
            min(max(tolerance, DEFAULT_CARD_TOLERANCE), MAX_CARD_TOLERANCE),
        )
        return local_card_matting(image, ref)
    raise ValueError(f"Unknown matting mode: {matting}")


def apply_region_matting(
    image: Image.Image,
    region: Region,
    reference: MattingReference | None = None,
    *,
    manual_removal_mask: np.ndarray | None = None,
) -> Image.Image:
    export = region.export
    matting = export.matting or "ai"

    if manual_removal_mask is not None:
        mask = manual_removal_mask
        if mask.shape[:2] != (image.height, image.width):
            raise ValueError(
                f"Manual matting mask size {mask.shape[:2]} "
                f"does not match crop {image.width}x{image.height}"
            )
        return apply_removal_mask(
            image,
            mask,
            edge_feather=max(0, int(getattr(export, "edge_feather", DEFAULT_EDGE_FEATHER))),
        )

    if matting == "none" and not is_auto_region(region):
        return image.convert("RGBA")

    ref = reference or _reference_from_region(image, region)

    if is_auto_region(region) or matting == "ai":
        local_bg = extract_border_background(image)
        mode = getattr(region.export, "matting_mode", "hybrid") or "hybrid"
        logger.info(
            "Local card matting %s local_bg=%s tolerance=%s mode=%s",
            region.name,
            local_bg,
            ref.tolerance,
            mode,
        )
        return local_card_matting(
            image,
            ref,
            mode=mode,
            edge_feather=max(0, int(getattr(export, "edge_feather", DEFAULT_EDGE_FEATHER))),
        )

    return apply_matting(
        image,
        matting,
        export.key_color,
        export.tolerance,
        reference=ref,
    )


def _reference_from_region(image: Image.Image, region: Region) -> MattingReference:
    export = region.export
    if export.key_color and len(export.key_color) >= 3:
        background = tuple(int(channel) for channel in export.key_color[:3])
    else:
        background = extract_border_background(image)
    return MattingReference(
        background_rgb=background,
        tolerance=min(max(export.tolerance, DEFAULT_CARD_TOLERANCE), MAX_CARD_TOLERANCE),
    )
