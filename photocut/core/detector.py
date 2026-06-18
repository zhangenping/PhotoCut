from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from photocut.core.bounds_align import align_bounds_grid
from photocut.core.cropper import crop_region
from photocut.models.project import Bounds, Region, copy_export_settings

# Common game UI icon presets (width, height)
ICON_SIZE_PRESETS: dict[str, list[tuple[int, int]]] = {
    "auto": [
        (80, 80),
        (96, 96),
        (100, 100),
        (128, 128),
        (144, 144),
        (100, 120),
        (128, 160),
        (200, 240),
        (220, 260),
        (256, 256),
    ],
    "80": [(80, 80), (80, 100)],
    "100": [(100, 100), (100, 120)],
    "128": [(128, 128), (128, 160)],
}


@dataclass
class DetectionConfig:
    size_mode: str = "auto"
    bg_tolerance: int = 28
    min_side: int = 40
    min_area: int = 2500
    max_area_ratio: float = 0.08
    merge_kernel: int = 15


def _estimate_background(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    strip = max(4, min(h, w) // 40)
    samples = np.concatenate(
        [
            rgb[:strip, :, :].reshape(-1, 3),
            rgb[-strip:, :, :].reshape(-1, 3),
            rgb[:, :strip, :].reshape(-1, 3),
            rgb[:, -strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0)


def _foreground_mask(rgb: np.ndarray, bg: np.ndarray, tolerance: int) -> np.ndarray:
    dist = np.max(np.abs(rgb.astype(np.float32) - bg), axis=-1)
    fg = (dist > tolerance).astype(np.uint8) * 255
    return fg


def _snap_bounds(
    cx: float,
    cy: float,
    bw: int,
    bh: int,
    presets: list[tuple[int, int]],
    img_w: int,
    img_h: int,
) -> Bounds:
    best: tuple[int, int] | None = None
    best_score = float("inf")
    for pw, ph in presets:
        if pw < bw * 0.65 or ph < bh * 0.65:
            continue
        score = abs(pw - bw) + abs(ph - bh) + (pw * ph - bw * bh) * 0.001
        if score < best_score:
            best_score = score
            best = (pw, ph)

    if best is None:
        side = int(max(80, min(256, round(max(bw, bh) / 8) * 8)))
        best = (side, side)

    pw, ph = best
    x = int(round(cx - pw / 2))
    y = int(round(cy - ph / 2))
    return Bounds(x, y, pw, ph).clamp(img_w, img_h)


def _iou(a: Bounds, b: Bounds) -> float:
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(by2, ay2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / max(union, 1)


def _nms_bounds(items: list[tuple[Bounds, float]], iou_threshold: float = 0.35) -> list[Bounds]:
    items = sorted(items, key=lambda x: x[1], reverse=True)
    kept: list[Bounds] = []
    for bounds, _ in items:
        if all(_iou(bounds, existing) < iou_threshold for existing in kept):
            kept.append(bounds)
    return kept


def _bounds_from_center(cx: float, cy: float, w: int, h: int, img_w: int, img_h: int) -> Bounds:
    return Bounds(int(round(cx - w / 2)), int(round(cy - h / 2)), w, h).clamp(img_w, img_h)


def _foreground_ratio_in_bounds(rgb: np.ndarray, bg: np.ndarray, bounds: Bounds, tolerance: int) -> float:
    img_h, img_w = rgb.shape[:2]
    b = bounds.clamp(img_w, img_h)
    patch = rgb[b.y : b.y + b.h, b.x : b.x + b.w]
    if patch.size == 0:
        return 0.0
    dist = np.max(np.abs(patch.astype(np.float32) - bg), axis=-1)
    return float(np.mean(dist > tolerance))


def _template_match_regions(
    gray: np.ndarray,
    template: np.ndarray,
    rw: int,
    rh: int,
    img_w: int,
    img_h: int,
    *,
    min_score: float = 0.52,
) -> list[tuple[Bounds, float]]:
    if template.shape[0] > gray.shape[0] or template.shape[1] > gray.shape[1]:
        return []

    result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    peak = float(result.max()) if result.size else 0.0
    threshold = max(min_score, peak * 0.72)
    ys, xs = np.where(result >= threshold)

    candidates: list[tuple[Bounds, float]] = []
    for y, x in zip(ys.tolist(), xs.tolist()):
        score = float(result[y, x])
        bounds = Bounds(int(x), int(y), rw, rh).clamp(img_w, img_h)
        candidates.append((bounds, score))

    return candidates


def _foreground_blob_regions(
    rgb: np.ndarray,
    bg: np.ndarray,
    ref: Bounds,
    img_w: int,
    img_h: int,
    *,
    tolerance: int = 28,
) -> list[tuple[Bounds, float]]:
    fg = _foreground_mask(rgb, bg, tolerance)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rw, rh = ref.w, ref.h
    ref_area = rw * rh
    candidates: list[tuple[Bounds, float]] = []

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if area < ref_area * 0.35 or area > ref_area * 2.5:
            continue
        cx = x + bw / 2
        cy = y + bh / 2
        bounds = _bounds_from_center(cx, cy, rw, rh, img_w, img_h)
        ratio = _foreground_ratio_in_bounds(rgb, bg, bounds, tolerance)
        if ratio < 0.12:
            continue
        candidates.append((bounds, area * ratio))

    return candidates


def _cluster_rows(centers: list[tuple[float, float, Bounds]], row_tol: float) -> list[list[tuple[float, float, Bounds]]]:
    if not centers:
        return []
    centers = sorted(centers, key=lambda c: c[1])
    rows: list[list[tuple[float, float, Bounds]]] = []
    for cx, cy, bounds in centers:
        placed = False
        for row in rows:
            if abs(cy - row[0][1]) <= row_tol:
                row.append((cx, cy, bounds))
                placed = True
                break
        if not placed:
            rows.append([(cx, cy, bounds)])
    for row in rows:
        row.sort(key=lambda c: c[0])
    return rows


def _median_step(values: list[float], fallback: float) -> float:
    if len(values) < 1:
        return fallback
    return float(np.median(values))


def _extrapolate_grid_from_seeds(
    seeds: list[Bounds],
    ref: Bounds,
    rgb: np.ndarray,
    bg: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    tolerance: int = 28,
) -> list[Bounds]:
    if not seeds:
        return [ref]

    rw, rh = ref.w, ref.h
    centers = [(b.x + b.w / 2, b.y + b.h / 2, b) for b in seeds]
    rows = _cluster_rows(centers, row_tol=rh * 0.45)

    ref_cx = ref.x + rw / 2
    ref_cy = ref.y + rh / 2

    col_steps: list[float] = []
    row_steps: list[float] = []
    row_ys: list[float] = []

    for row in rows:
        if len(row) >= 2:
            for i in range(len(row) - 1):
                step = row[i + 1][0] - row[i][0]
                if rw * 0.65 <= step <= rw * 1.6:
                    col_steps.append(step)
        row_ys.append(float(np.mean([item[1] for item in row])))

    if len(row_ys) >= 2:
        row_ys.sort()
        for i in range(len(row_ys) - 1):
            step = row_ys[i + 1] - row_ys[i]
            if rh * 0.65 <= step <= rh * 1.6:
                row_steps.append(step)

    col_step = _median_step(col_steps, rw * 1.05)
    row_step = _median_step(row_steps, rh * 1.05)

    y_min = max(int(img_h * 0.3), min(b.y for b in seeds) - int(row_step))
    y_max = min(int(img_h * 0.92), max(b.y + b.h for b in seeds) + int(row_step))
    x_min = max(0, min(b.x for b in seeds) - int(col_step))
    x_max = min(img_w, max(b.x + b.w for b in seeds) + int(col_step))

    generated: list[Bounds] = []
    for row_offset in range(-3, 4):
        row_cy = ref_cy + row_offset * row_step
        for col_offset in range(-4, 5):
            cx = ref_cx + col_offset * col_step
            bounds = _bounds_from_center(cx, row_cy, rw, rh, img_w, img_h)
            if bounds.w < int(rw * 0.95) or bounds.h < int(rh * 0.95):
                continue
            if bounds.y < y_min or bounds.y + bounds.h > y_max:
                continue
            if bounds.x < x_min or bounds.x + bounds.w > x_max:
                continue
            if _foreground_ratio_in_bounds(rgb, bg, bounds, tolerance) < 0.18:
                continue
            generated.append(bounds)

    if len(generated) < 2:
        return _nms_bounds([(b, float(b.w * b.h)) for b in seeds], iou_threshold=0.3)

    return generated


def detect_from_reference(
    image: Image.Image,
    reference: Region,
    module: str = "common",
    *,
    config: DetectionConfig | None = None,
) -> list[Region]:
    """
    Use a user-selected region as sample: match similar cells and extrapolate grid.
    All outputs use the reference width/height.
    """
    config = config or DetectionConfig()
    rgba = np.array(image.convert("RGBA"))
    img_h, img_w = rgba.shape[:2]
    rgb = rgba[..., :3]
    ref = reference.bounds.clamp(img_w, img_h)
    rw, rh = ref.w, ref.h

    bg = _estimate_background(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ref_crop = crop_region(image, ref)
    ref_gray = cv2.cvtColor(np.array(ref_crop.convert("RGB")), cv2.COLOR_RGB2GRAY)

    candidates: list[tuple[Bounds, float]] = []
    candidates.append((ref, 1e6))
    candidates.extend(_foreground_blob_regions(rgb, bg, ref, img_w, img_h, tolerance=config.bg_tolerance))
    if len(candidates) < 4:
        candidates.extend(_template_match_regions(gray, ref_gray, rw, rh, img_w, img_h))

    seed_bounds = _nms_bounds(candidates, iou_threshold=0.25)
    grid_bounds = _extrapolate_grid_from_seeds(
        seed_bounds,
        ref,
        rgb,
        bg,
        img_w,
        img_h,
        tolerance=config.bg_tolerance,
    )
    final_bounds = _nms_bounds(
        [(b, float(b.w * b.h)) for b in grid_bounds],
        iou_threshold=0.35,
    )
    final_bounds = align_bounds_grid(final_bounds, ref=ref, img_w=img_w, img_h=img_h)
    final_bounds = _nms_bounds([(b, 1.0) for b in final_bounds], iou_threshold=0.45)
    final_bounds.sort(key=lambda b: (b.y // max(1, rh // 2), b.x))

    regions: list[Region] = []
    for index, bounds in enumerate(final_bounds, start=1):
        region = Region.create(
            bounds,
            name=f"{module}_icon_{index:02d}",
            module=module,
        )
        region.suggested = True
        region.enabled = True
        region.tags = ["icon", "auto", "ref"]
        region.export = copy_export_settings(reference.export)
        regions.append(region)

    return regions


def apply_reference_detection(
    project_regions: list[Region],
    reference_id: str,
    detected: list[Region],
) -> list[Region]:
    manual = [r for r in project_regions if not r.suggested and r.id != reference_id]
    reference = next((r for r in project_regions if r.id == reference_id), None)
    if reference is None:
        return manual + detected

    reference.suggested = False
    reference.enabled = True
    reference.tags = list(dict.fromkeys([*reference.tags, "sample"]))

    others: list[Region] = []
    for region in detected:
        if _iou(region.bounds, reference.bounds) >= 0.5:
            continue
        region.export = copy_export_settings(reference.export)
        others.append(region)

    return manual + [reference] + others


def detect_icon_regions(
    image: Image.Image,
    module: str = "common",
    config: DetectionConfig | None = None,
) -> list[Region]:
    """
    Separate foreground (icons / portraits) from background and propose crop boxes.
    """
    config = config or DetectionConfig()
    rgba = np.array(image.convert("RGBA"))
    img_h, img_w = rgba.shape[:2]
    rgb = rgba[..., :3]

    merge_kernel = max(config.merge_kernel, min(img_w, img_h) // 45)
    min_area = max(config.min_area, (img_w * img_h) // 600)
    max_area = img_w * img_h * config.max_area_ratio

    bg = _estimate_background(rgb)
    fg = _foreground_mask(rgb, bg, config.bg_tolerance)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (merge_kernel, merge_kernel),
    )
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg = cv2.morphologyEx(
        fg,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    presets = ICON_SIZE_PRESETS.get(config.size_mode, ICON_SIZE_PRESETS["auto"])

    y_band_min = int(img_h * 0.32)
    y_band_max = int(img_h * 0.88)
    x_band_min = int(img_w * 0.03)
    x_band_max = int(img_w * 0.97)

    candidates: list[tuple[Bounds, float]] = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        if bw < config.min_side or bh < config.min_side:
            continue
        aspect = bw / max(bh, 1)
        if aspect > 2.5 or aspect < 0.35:
            continue

        cx = x + bw / 2
        cy = y + bh / 2
        if not (x_band_min <= cx <= x_band_max and y_band_min <= cy <= y_band_max):
            continue

        bounds = _snap_bounds(cx, cy, bw, bh, presets, img_w, img_h)
        candidates.append((bounds, float(area)))

    bounds_list = _nms_bounds(candidates, iou_threshold=0.25)
    bounds_list = align_bounds_grid(bounds_list, img_w=img_w, img_h=img_h)
    bounds_list = _nms_bounds([(b, 1.0) for b in bounds_list], iou_threshold=0.45)
    bounds_list.sort(key=lambda b: (b.y // 100, b.x))

    regions: list[Region] = []
    for index, bounds in enumerate(bounds_list, start=1):
        region = Region.create(
            bounds,
            name=f"{module}_icon_{index:02d}",
            module=module,
        )
        region.suggested = True
        region.enabled = True
        region.tags = ["icon", "auto"]
        regions.append(region)

    return regions


def apply_smart_regions(
    project_regions: list[Region],
    detected: list[Region],
    *,
    replace_suggested: bool = True,
) -> list[Region]:
    manual = [r for r in project_regions if not r.suggested]
    if replace_suggested:
        return manual + detected
    return project_regions + detected
