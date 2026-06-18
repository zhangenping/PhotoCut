from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Literal

from photocut.core.bounds_align import align_bounds_grid
from photocut.models.project import Bounds, Region, copy_export_settings

Direction = Literal["up", "down", "left", "right"]


@dataclass
class DuplicateResult:
    clones: list[Region]
    removed: list[Region]


def estimate_grid_steps(regions: list[Region]) -> tuple[int, int]:
    if not regions:
        return 1, 1
    widths = [region.bounds.w for region in regions]
    heights = [region.bounds.h for region in regions]
    col_step = max(1, int(round(sorted(widths)[len(widths) // 2])))
    row_step = max(1, int(round(sorted(heights)[len(heights) // 2])))
    x_values = [region.bounds.x for region in regions]
    y_values = [region.bounds.y for region in regions]
    if len(set(x_values)) >= 2:
        diffs = sorted(set(x_values))
        x_diffs = [b - a for a, b in zip(diffs, diffs[1:]) if b - a > 0]
        if x_diffs:
            col_step = max(col_step, int(round(float(sorted(x_diffs)[len(x_diffs) // 2]))))
    if len(set(y_values)) >= 2:
        diffs = sorted(set(y_values))
        y_diffs = [b - a for a, b in zip(diffs, diffs[1:]) if b - a > 0]
        if y_diffs:
            row_step = max(row_step, int(round(float(sorted(y_diffs)[len(y_diffs) // 2]))))
    return col_step, row_step


def _bounds_iou(a: Bounds, b: Bounds) -> float:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _find_replace_target(
    bounds: Bounds,
    regions: list[Region],
    *,
    exclude_ids: set[str],
    min_iou: float = 0.35,
) -> Region | None:
    best: Region | None = None
    best_iou = 0.0
    for region in regions:
        if region.id in exclude_ids:
            continue
        iou = _bounds_iou(bounds, region.bounds)
        if iou >= min_iou and iou > best_iou:
            best = region
            best_iou = iou
    return best


def _unique_name(base: str, existing_names: set[str]) -> str:
    normalized = base.strip() or "region"
    if normalized not in existing_names:
        return normalized
    match = re.match(r"^(.*?)(?:_(\d+))?$", normalized)
    stem = match.group(1) if match else normalized
    for index in range(2, 1000):
        candidate = f"{stem}_{index}"
        if candidate not in existing_names:
            return candidate
    return f"{stem}_{uuid.uuid4().hex[:4]}"


def clone_region(source: Region, bounds: Bounds, *, module: str) -> Region:
    data = source.to_dict()
    new_id = f"region_{uuid.uuid4().hex[:8]}"
    data["id"] = new_id
    data["bounds"] = bounds.to_dict()
    region = Region.from_dict(data)
    region.export = copy_export_settings(source.export)
    region.matting_mask_path = ""
    region.matting_mask_manual = False
    region.suggested = False
    return region


def shift_bounds(
    bounds: Bounds,
    direction: Direction,
    *,
    col_step: int,
    row_step: int,
) -> Bounds:
    if direction == "left":
        return Bounds(bounds.x - col_step, bounds.y, bounds.w, bounds.h)
    if direction == "right":
        return Bounds(bounds.x + col_step, bounds.y, bounds.w, bounds.h)
    if direction == "up":
        return Bounds(bounds.x, bounds.y - row_step, bounds.w, bounds.h)
    return Bounds(bounds.x, bounds.y + row_step, bounds.w, bounds.h)


def duplicate_region_bounds_list(
    sources: list[Region],
    *,
    direction: Direction | None,
    all_regions: list[Region],
    img_w: int,
    img_h: int,
    offset: int = 16,
) -> list[Bounds]:
    if not sources:
        return []

    col_step, row_step = estimate_grid_steps(all_regions or sources)
    shifted: list[Bounds] = []
    for source in sources:
        if direction is None:
            shifted.append(
                Bounds(
                    source.bounds.x + offset,
                    source.bounds.y + offset,
                    source.bounds.w,
                    source.bounds.h,
                ).clamp(img_w, img_h)
            )
        else:
            shifted.append(
                shift_bounds(
                    source.bounds,
                    direction,
                    col_step=col_step,
                    row_step=row_step,
                ).clamp(img_w, img_h)
            )

    if direction is not None and len(shifted) > 1:
        ref = shifted[0]
        return align_bounds_grid(shifted, ref=Bounds(ref.x, ref.y, ref.w, ref.h), img_w=img_w, img_h=img_h)
    if direction is not None and len(shifted) == 1:
        return align_bounds_grid(shifted, img_w=img_w, img_h=img_h)
    return shifted


def duplicate_regions(
    sources: list[Region],
    *,
    direction: Direction | None,
    all_regions: list[Region],
    img_w: int,
    img_h: int,
    module: str,
    replace_at_target: bool = False,
) -> DuplicateResult:
    bounds_list = duplicate_region_bounds_list(
        sources,
        direction=direction,
        all_regions=all_regions,
        img_w=img_w,
        img_h=img_h,
    )
    source_ids = {source.id for source in sources}
    existing_names = {region.name for region in all_regions}
    removed: list[Region] = []
    removed_ids: set[str] = set()
    clones: list[Region] = []

    for source, bounds in zip(sources, bounds_list):
        replaced: Region | None = None
        if replace_at_target and direction is not None:
            replaced = _find_replace_target(
                bounds,
                all_regions,
                exclude_ids=source_ids | removed_ids,
            )

        clone = clone_region(source, bounds, module=module)
        if replaced is not None:
            clone.id = replaced.id
            clone.name = replaced.name
            removed.append(replaced)
            removed_ids.add(replaced.id)
            existing_names.discard(replaced.name)
        else:
            clone.name = _unique_name(f"{source.name}_copy", existing_names)

        existing_names.add(clone.name)
        clones.append(clone)

    return DuplicateResult(clones=clones, removed=removed)
