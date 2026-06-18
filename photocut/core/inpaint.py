from __future__ import annotations

import logging
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from photocut.core.cropper import crop_region
from photocut.core.matting import apply_region_matting, is_auto_region
from photocut.models.project import Project, Region

logger = logging.getLogger(__name__)

InpaintMethod = Literal["opencv", "lama"]
RepairMaskMode = Literal["bounds", "alpha"]


def _region_alpha_mask(
    region: Region,
    source_image: Image.Image,
    *,
    matting_ref=None,
) -> np.ndarray:
    cropped = crop_region(source_image, region.bounds)
    matted = apply_region_matting(cropped, region, matting_ref)
    alpha = np.array(matted.convert("RGBA"))[..., 3]
    if region.export.matting == "none" and not is_auto_region(region):
        return np.full(alpha.shape, 255, dtype=np.uint8)
    return (alpha > 32).astype(np.uint8) * 255


def _region_bounds_mask(region: Region, width: int, height: int) -> np.ndarray:
    bounds = region.bounds.clamp(width, height)
    patch = np.zeros((bounds.h, bounds.w), dtype=np.uint8)
    patch[:, :] = 255
    return patch


def build_removal_mask(
    source_image: Image.Image,
    regions: list[Region],
    *,
    mask_mode: RepairMaskMode = "bounds",
    dilate: int = 3,
) -> Image.Image:
    width, height = source_image.size
    mask = np.zeros((height, width), dtype=np.uint8)

    for region in regions:
        if region.suggested:
            continue
        bounds = region.bounds.clamp(width, height)
        y1, y2 = bounds.y, bounds.y + bounds.h
        x1, x2 = bounds.x, bounds.x + bounds.w

        if mask_mode == "alpha":
            patch = _region_alpha_mask(region, source_image)
            patch_h, patch_w = patch.shape[:2]
            target_h, target_w = y2 - y1, x2 - x1
            if patch_h != target_h or patch_w != target_w:
                patch = np.array(
                    Image.fromarray(patch).resize(
                        (target_w, target_h),
                        Image.Resampling.NEAREST,
                    )
                )
        else:
            patch = _region_bounds_mask(region, width, height)

        mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], patch)

    if dilate > 0:
        kernel = np.ones((dilate, dilate), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

    return Image.fromarray(mask, mode="L")


def estimate_mask_warnings(
    source_image: Image.Image,
    regions: list[Region],
    *,
    mask_mode: RepairMaskMode = "bounds",
) -> list[str]:
    warnings: list[str] = []
    total = source_image.size[0] * source_image.size[1]
    mask = np.array(build_removal_mask(source_image, regions, mask_mode=mask_mode))
    covered = int(np.count_nonzero(mask))
    if covered > total * 0.15:
        warnings.append(
            f"修复区域占全图 {covered * 100 // total}%，建议按单个入口分别框选（每个约 200×250），效果更自然。"
        )
    if mask_mode == "alpha":
        warnings.append(
            "当前使用「icon 轮廓」蒙版，文字标签可能被保留；背景修复请改用「整块选区」蒙版。"
        )
    for region in regions:
        if region.suggested:
            continue
        area = region.bounds.w * region.bounds.h
        if area > 200_000:
            warnings.append(
                f"区域 {region.name} 过大（{region.bounds.w}×{region.bounds.h}），修复易出现色块/糊斑。"
            )
    return warnings


def _adaptive_radius(mask_arr: np.ndarray) -> int:
    covered = int(np.count_nonzero(mask_arr))
    if covered > 300_000:
        return 12
    if covered > 100_000:
        return 9
    if covered > 30_000:
        return 7
    return 5


def _inpaint_multiscale(image: Image.Image, mask: Image.Image) -> Image.Image:
    rgb = np.array(image.convert("RGB"))
    mask_arr = np.array(mask.convert("L"))
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    result = bgr.copy()

    for scale in (0.25, 0.5, 1.0):
        if scale < 1.0:
            sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
            small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(
                mask_arr,
                (sw, sh),
                interpolation=cv2.INTER_NEAREST,
            )
        else:
            small_bgr = result
            small_mask = mask_arr

        if not np.any(small_mask):
            continue

        radius = max(3, int(_adaptive_radius(small_mask) * scale))
        inpainted = cv2.inpaint(
            small_bgr,
            small_mask,
            radius,
            cv2.INPAINT_NS,
        )

        if scale < 1.0:
            upscaled = cv2.resize(inpainted, (w, h), interpolation=cv2.INTER_LINEAR)
            blend = mask_arr > 0
            result[blend] = upscaled[blend]
        else:
            result = inpainted

    rgb_out = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_out, mode="RGB").convert("RGBA")


def _inpaint_opencv(image: Image.Image, mask: Image.Image) -> Image.Image:
    mask_arr = np.array(mask.convert("L"))
    covered = int(np.count_nonzero(mask_arr))
    if covered > 50_000:
        return _inpaint_multiscale(image, mask)

    rgb = np.array(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    radius = _adaptive_radius(mask_arr)
    filled = cv2.inpaint(bgr, mask_arr, radius, cv2.INPAINT_NS)
    rgb_out = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_out, mode="RGB").convert("RGBA")


def _inpaint_lama(image: Image.Image, mask: Image.Image) -> Image.Image:
    from simple_lama_inpainting import SimpleLama

    lama = SimpleLama()
    result = lama(image.convert("RGB"), mask.convert("L"))
    if isinstance(result, Image.Image):
        return result.convert("RGBA")
    return Image.fromarray(np.array(result)).convert("RGBA")


def _blend_repair(base: Image.Image, repaired: Image.Image, mask: Image.Image) -> Image.Image:
    base_arr = np.array(base.convert("RGBA"), dtype=np.float32)
    rep_arr = np.array(repaired.convert("RGBA"), dtype=np.float32)
    mask_arr = np.array(mask.convert("L"), dtype=np.float32)
    feather = cv2.GaussianBlur(mask_arr, (0, 0), 2.5)
    alpha = np.clip(feather / 255.0, 0.0, 1.0)[..., None]
    out = base_arr * (1.0 - alpha) + rep_arr * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")


def repair_background(
    source_image: Image.Image,
    regions: list[Region],
    *,
    method: InpaintMethod = "opencv",
    mask_mode: RepairMaskMode = "bounds",
    dilate: int = 6,
) -> tuple[Image.Image, Image.Image]:
    """
    Remove exported regions from the full screenshot and inpaint the holes.

    mask_mode:
      - bounds: full selection rectangle (removes icons + text labels)
      - alpha: icon silhouette from matting only (may leave text behind)
    """
    exportable = [r for r in regions if r.enabled]
    if not exportable:
        return source_image.convert("RGBA"), Image.new("L", source_image.size, 0)

    mask = build_removal_mask(
        source_image,
        exportable,
        mask_mode=mask_mode,
        dilate=dilate,
    )
    base = source_image.convert("RGBA")

    if method == "lama":
        try:
            repaired_rgb = _inpaint_lama(base, mask)
        except Exception as exc:
            logger.warning("LaMa inpaint failed, falling back to OpenCV: %s", exc)
            repaired_rgb = _inpaint_opencv(base, mask)
    else:
        repaired_rgb = _inpaint_opencv(base, mask)

    merged = _blend_repair(base, repaired_rgb, mask)
    return merged, mask


def repair_project_background(
    project: Project,
    source_image: Image.Image,
    *,
    method: InpaintMethod | None = None,
    mask_mode: RepairMaskMode | None = None,
) -> tuple[Image.Image, Image.Image]:
    use_method: InpaintMethod = "opencv"
    if method in ("opencv", "lama"):
        use_method = method
    elif project.meta.inpaint_method in ("opencv", "lama"):
        use_method = project.meta.inpaint_method  # type: ignore[assignment]

    use_mask: RepairMaskMode = "bounds"
    meta_mode = getattr(project.meta, "repair_mask_mode", "bounds")
    if mask_mode in ("bounds", "alpha"):
        use_mask = mask_mode
    elif meta_mode in ("bounds", "alpha"):
        use_mask = meta_mode  # type: ignore[assignment]

    return repair_background(
        source_image,
        project.active_regions(),
        method=use_method,
        mask_mode=use_mask,
        dilate=6 if use_mask == "bounds" else 3,
    )
