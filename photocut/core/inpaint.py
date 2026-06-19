from __future__ import annotations

import logging
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from photocut.core.bg_beautify import beautify_background, erode_mask_image, feather_mask
from photocut.core.cropper import crop_region
from photocut.core.lama_runtime import get_lama, resize_image, resize_mask
from photocut.core.matting import apply_region_matting, is_auto_region
from photocut.models.project import Bounds, Project, Region

logger = logging.getLogger(__name__)

InpaintMethod = Literal["opencv", "lama", "hybrid"]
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
    erode: int = 0,
) -> Image.Image:
    width, height = source_image.size
    mask = np.zeros((height, width), dtype=np.uint8)

    for region in regions:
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

    result = Image.fromarray(mask, mode="L")
    if erode > 0:
        result = erode_mask_image(result, erode)
    return result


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
    target_size = image.size
    w, h = target_size
    max_dim = 1024
    work_img = image
    work_mask = mask
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
        work_img = image.resize((sw, sh), Image.Resampling.LANCZOS)
        work_mask = mask.resize((sw, sh), Image.Resampling.NEAREST)

    lama = get_lama()
    result = lama(work_img.convert("RGB"), work_mask.convert("L"))
    if isinstance(result, Image.Image):
        out = result.convert("RGBA")
    else:
        out = Image.fromarray(np.array(result)).convert("RGBA")
    return resize_image(out, target_size, resample=Image.Resampling.LANCZOS)


def _blend_repair(
    base: Image.Image,
    repaired: Image.Image,
    mask: Image.Image,
    *,
    feather_sigma: float = 8.0,
) -> Image.Image:
    size = base.size
    repaired = resize_image(repaired, size, resample=Image.Resampling.LANCZOS)
    mask = resize_mask(mask, size)
    base_arr = np.array(base.convert("RGBA"), dtype=np.float32)
    rep_arr = np.array(repaired.convert("RGBA"), dtype=np.float32)
    alpha = feather_mask(mask, feather_sigma) / 255.0
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    out = base_arr * (1.0 - alpha) + rep_arr * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")


def _expand_bounds(bounds: Bounds, pad: int, img_w: int, img_h: int) -> Bounds:
    x1 = max(0, bounds.x - pad)
    y1 = max(0, bounds.y - pad)
    x2 = min(img_w, bounds.x + bounds.w + pad)
    y2 = min(img_h, bounds.y + bounds.h + pad)
    return Bounds(x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def _inpaint_core(
    image: Image.Image,
    mask: Image.Image,
    method: InpaintMethod,
) -> Image.Image:
    if method == "lama":
        try:
            return _inpaint_lama(image, mask)
        except Exception as exc:
            logger.warning("LaMa inpaint failed, falling back to OpenCV: %s", exc)
            return _inpaint_opencv(image, mask)
    if method == "hybrid":
        opencv_result = _inpaint_opencv(image, mask)
        try:
            lama_result = _inpaint_lama(image, mask)
            return _blend_repair(opencv_result, lama_result, mask, feather_sigma=6.0)
        except Exception as exc:
            logger.warning("LaMa hybrid step failed, using OpenCV only: %s", exc)
            return opencv_result
    return _inpaint_opencv(image, mask)


def _apply_patch_to_composite(
    composite: np.ndarray,
    patch_arr: np.ndarray,
    patch_mask: Image.Image,
    px: int,
    py: int,
    *,
    feather_sigma: float,
) -> None:
    ph, pw = patch_arr.shape[:2]
    alpha = feather_mask(patch_mask, feather_sigma) / 255.0
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    if not np.any(alpha > 0.01):
        return
    existing = composite[py:py + ph, px:px + pw]
    composite[py:py + ph, px:px + pw] = existing * (1.0 - alpha) + patch_arr * alpha


def _inpaint_by_patches(
    source_image: Image.Image,
    regions: list[Region],
    *,
    method: InpaintMethod,
    mask_mode: RepairMaskMode,
    dilate: int,
    erode: int,
    feather_sigma: float,
    patch_pad: int = 24,
) -> tuple[Image.Image, Image.Image]:
    width, height = source_image.size
    base = source_image.convert("RGBA")
    composite = np.array(base, dtype=np.float32)
    full_mask = np.zeros((height, width), dtype=np.uint8)

    for region in regions:
        expanded = _expand_bounds(region.bounds, patch_pad, width, height)
        patch_img = crop_region(base, expanded)
        local_bounds = Bounds(
            region.bounds.x - expanded.x,
            region.bounds.y - expanded.y,
            region.bounds.w,
            region.bounds.h,
        ).clamp(expanded.w, expanded.h)
        local_region = Region.from_dict(region.to_dict())
        local_region.bounds = local_bounds
        patch_mask = build_removal_mask(
            patch_img,
            [local_region],
            mask_mode=mask_mode,
            dilate=dilate,
            erode=erode,
        )
        if not np.any(np.array(patch_mask)):
            continue

        repaired_patch = _inpaint_core(patch_img, patch_mask, method)
        merged_patch = _blend_repair(
            patch_img,
            repaired_patch,
            patch_mask,
            feather_sigma=feather_sigma,
        )

        px, py = expanded.x, expanded.y
        ph, pw = expanded.h, expanded.w
        merged_patch = resize_image(
            merged_patch,
            (pw, ph),
            resample=Image.Resampling.LANCZOS,
        )
        patch_arr = np.array(merged_patch.convert("RGBA"), dtype=np.float32)
        _apply_patch_to_composite(
            composite,
            patch_arr,
            patch_mask,
            px,
            py,
            feather_sigma=feather_sigma,
        )

        mask_arr = np.array(patch_mask.convert("L"), dtype=np.uint8)
        full_mask[py:py + ph, px:px + pw] = np.maximum(
            full_mask[py:py + ph, px:px + pw],
            mask_arr,
        )

    return Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8), mode="RGBA"), Image.fromarray(
        full_mask, mode="L"
    )


def repair_background(
    source_image: Image.Image,
    regions: list[Region],
    *,
    method: InpaintMethod = "opencv",
    mask_mode: RepairMaskMode = "bounds",
    dilate: int = 6,
    erode: int = 2,
    feather_sigma: float = 8.0,
    patch_mode: bool = True,
    ai_beautify: bool = False,
    beautify_strength: float = 0.65,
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

    use_dilate = dilate if mask_mode == "bounds" else max(1, dilate // 2)
    # LaMa / 混合需要整图上下文；分块仅用于 OpenCV 多选区
    use_patch = patch_mode and method == "opencv" and len(exportable) > 1

    if use_patch:
        merged, mask = _inpaint_by_patches(
            source_image,
            exportable,
            method=method,
            mask_mode=mask_mode,
            dilate=use_dilate,
            erode=erode,
            feather_sigma=feather_sigma,
        )
    else:
        mask = build_removal_mask(
            source_image,
            exportable,
            mask_mode=mask_mode,
            dilate=use_dilate,
            erode=erode,
        )
        base = source_image.convert("RGBA")
        repaired_rgb = _inpaint_core(base, mask, method)
        merged = _blend_repair(base, repaired_rgb, mask, feather_sigma=feather_sigma)

    if ai_beautify:
        light_beautify = method in ("lama", "hybrid")
        merged = beautify_background(
            merged,
            mask,
            strength=beautify_strength,
            use_lama_refine=method == "opencv",
            light_mode=light_beautify,
        )

    return merged, mask


def repair_project_background(
    project: Project,
    source_image: Image.Image,
    *,
    method: InpaintMethod | None = None,
    mask_mode: RepairMaskMode | None = None,
    ai_beautify: bool | None = None,
) -> tuple[Image.Image, Image.Image]:
    use_method: InpaintMethod = "opencv"
    if method in ("opencv", "lama", "hybrid"):
        use_method = method
    elif project.meta.inpaint_method in ("opencv", "lama", "hybrid"):
        use_method = project.meta.inpaint_method  # type: ignore[assignment]

    use_mask: RepairMaskMode = "bounds"
    meta_mode = getattr(project.meta, "repair_mask_mode", "bounds")
    if mask_mode in ("bounds", "alpha"):
        use_mask = mask_mode
    elif meta_mode in ("bounds", "alpha"):
        use_mask = meta_mode  # type: ignore[assignment]

    do_beautify = project.meta.ai_beautify if ai_beautify is None else ai_beautify
    erode = max(0, int(getattr(project.meta, "repair_mask_erode", 2)))
    feather = float(getattr(project.meta, "repair_blend_feather", 8.0))
    patch_mode = bool(getattr(project.meta, "repair_patch_mode", True))
    strength = float(getattr(project.meta, "beautify_strength", 0.65))

    return repair_background(
        source_image,
        project.active_regions(),
        method=use_method,
        mask_mode=use_mask,
        dilate=6 if use_mask == "bounds" else 3,
        erode=erode,
        feather_sigma=feather,
        patch_mode=patch_mode,
        ai_beautify=do_beautify,
        beautify_strength=strength,
    )
