from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def feather_mask(mask: Image.Image, sigma: float) -> np.ndarray:
    arr = np.array(mask.convert("L"), dtype=np.float32)
    if sigma <= 0:
        return arr
    k = int(max(3, round(sigma * 2)) | 1)
    return cv2.GaussianBlur(arr, (k, k), sigma)


def erode_mask_image(mask: Image.Image, pixels: int) -> Image.Image:
    if pixels <= 0:
        return mask
    arr = np.array(mask.convert("L"), dtype=np.uint8)
    kernel = np.ones((pixels * 2 + 1, pixels * 2 + 1), np.uint8)
    eroded = cv2.erode(arr, kernel, iterations=1)
    return Image.fromarray(eroded, mode="L")


def _sample_ring(mask: np.ndarray, width: int = 12) -> np.ndarray:
    binary = (mask > 127).astype(np.uint8)
    if not np.any(binary):
        return np.zeros_like(binary, dtype=bool)
    dilated = cv2.dilate(binary, np.ones((width, width), np.uint8), iterations=1)
    ring = dilated.astype(bool) & ~binary.astype(bool)
    return ring


def _soft_weight(mask: Image.Image, feather_sigma: float) -> np.ndarray:
    return np.clip(feather_mask(mask, feather_sigma) / 255.0, 0.0, 1.0)


def harmonize_colors_soft(
    image: Image.Image,
    mask: Image.Image,
    *,
    strength: float = 0.65,
    feather_sigma: float = 14.0,
) -> Image.Image:
    """Match repair-area colors to surroundings using soft weights (no hard rectangles)."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        return image

    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    mask_arr = np.array(mask.convert("L"), dtype=np.uint8)
    soft = _soft_weight(mask, feather_sigma)
    if float(soft.max()) < 0.02:
        return image

    ring = _sample_ring(mask_arr, width=16)
    if np.count_nonzero(ring) < 64:
        return image

    core = soft > 0.35
    if np.count_nonzero(core) < 32:
        core = soft > 0.15

    out = rgb.copy()
    for channel in range(3):
        ref = rgb[..., channel][ring]
        tgt = rgb[..., channel][core]
        ref_mean = float(ref.mean())
        ref_std = max(float(ref.std()), 4.0)
        tgt_mean = float(tgt.mean())
        tgt_std = max(float(tgt.std()), 1.0)
        adjusted = (rgb[..., channel] - tgt_mean) * (ref_std / tgt_std) + ref_mean
        weight = soft * strength
        out[..., channel] = rgb[..., channel] * (1.0 - weight) + adjusted * weight

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def match_grain_soft(
    image: Image.Image,
    mask: Image.Image,
    *,
    strength: float = 0.5,
    feather_sigma: float = 14.0,
) -> Image.Image:
    """Add grain weighted by soft mask to avoid visible selection rectangles."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        return image

    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    mask_arr = np.array(mask.convert("L"), dtype=np.uint8)
    soft = _soft_weight(mask, feather_sigma)
    ring = _sample_ring(mask_arr, width=12)
    if float(soft.max()) < 0.02 or np.count_nonzero(ring) < 32:
        return image

    ring_vals = rgb[ring]
    noise_std = max(float(ring_vals.std()), 2.0) * 0.3
    rng = np.random.default_rng(int(mask_arr.sum()) % (2**31))
    noise = rng.normal(0.0, noise_std, size=rgb.shape[:2])
    weight = soft * strength
    out = rgb + noise[..., None] * weight[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def soften_seams_soft(
    image: Image.Image,
    mask: Image.Image,
    *,
    strength: float = 0.45,
    feather_sigma: float = 12.0,
) -> Image.Image:
    """Smooth transitions along mask boundary with soft falloff."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        return image

    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    soft = _soft_weight(mask, feather_sigma)
    edge = (soft > 0.04) & (soft < 0.92)
    if np.count_nonzero(edge) < 16:
        return image

    blurred = cv2.bilateralFilter(rgb, d=5, sigmaColor=18, sigmaSpace=18)
    blend = np.clip(soft * strength, 0.0, 1.0)
    out = rgb.astype(np.float32)
    out[edge] = (
        rgb[edge].astype(np.float32) * (1.0 - blend[edge, None])
        + blurred[edge].astype(np.float32) * blend[edge, None]
    )
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def polish_repair_zone_soft(
    image: Image.Image,
    mask: Image.Image,
    *,
    strength: float = 0.5,
    feather_sigma: float = 20.0,
) -> Image.Image:
    """Bilateral smooth inside repair zone with soft weights."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        return image

    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    soft = _soft_weight(mask, feather_sigma)
    if float(soft.max()) < 0.02:
        return image

    polished = cv2.bilateralFilter(rgb, d=7, sigmaColor=22, sigmaSpace=22)
    weight = np.clip(soft * strength, 0.0, 1.0)
    out = rgb.astype(np.float32)
    out = out * (1.0 - weight[..., None]) + polished.astype(np.float32) * weight[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _align_mask_to_image(image: Image.Image, mask: Image.Image) -> Image.Image:
    if mask.size == image.size:
        return mask
    return mask.resize(image.size, Image.Resampling.NEAREST)


def ai_refine_lama(image: Image.Image, mask: Image.Image) -> Image.Image | None:
    try:
        from photocut.core.lama_runtime import get_lama, resize_image

        target_size = image.size
        mask = _align_mask_to_image(image, mask)
        lama = get_lama()
        result = lama(image.convert("RGB"), mask.convert("L"))
        if isinstance(result, Image.Image):
            out = result.convert("RGB")
        else:
            out = Image.fromarray(np.array(result)).convert("RGB")
        return resize_image(out, target_size, resample=Image.Resampling.LANCZOS)
    except Exception as exc:
        logger.warning("LaMa refine failed: %s", exc)
        return None


def beautify_background(
    image: Image.Image,
    mask: Image.Image,
    *,
    strength: float = 0.65,
    use_lama_refine: bool = False,
    light_mode: bool = False,
) -> Image.Image:
    """
    Post-process repaired background.

    light_mode: for LaMa / hybrid — only soft edge blending (avoids rectangular shadows).
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        return image

    mask = _align_mask_to_image(image, mask)
    work = image.convert("RGB")

    if use_lama_refine and not light_mode:
        refined = ai_refine_lama(work, mask)
        if refined is not None:
            alpha = _soft_weight(mask, 14.0)
            base = np.array(work, dtype=np.float32)
            ref = np.array(refined, dtype=np.float32)
            merged = base * (1.0 - alpha[..., None]) + ref * alpha[..., None]
            work = Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), mode="RGB")

    if light_mode:
        work = polish_repair_zone_soft(work, mask, strength=strength * 0.55, feather_sigma=22.0)
        work = harmonize_colors_soft(work, mask, strength=strength * 0.45, feather_sigma=22.0)
        work = soften_seams_soft(work, mask, strength=strength * 0.7, feather_sigma=18.0)
    else:
        work = harmonize_colors_soft(work, mask, strength=strength * 0.55, feather_sigma=14.0)
        work = match_grain_soft(work, mask, strength=strength * 0.35, feather_sigma=14.0)
        work = soften_seams_soft(work, mask, strength=strength * 0.4, feather_sigma=12.0)

    if image.mode == "RGBA":
        alpha = image.split()[3]
        work.putalpha(alpha)
        return work.convert("RGBA")
    return work.convert("RGBA")
