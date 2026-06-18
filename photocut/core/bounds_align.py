from __future__ import annotations

import numpy as np

from photocut.models.project import Bounds


def _cluster_anchors(values: list[int], tolerance: float) -> list[int]:
    if not values:
        return []
    sorted_vals = sorted(values)
    clusters: list[list[int]] = []
    for value in sorted_vals:
        if not clusters or value - clusters[-1][-1] > tolerance:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    return [int(round(float(np.median(cluster)))) for cluster in clusters]


def _nearest_anchor(value: int, anchors: list[int]) -> int:
    return min(anchors, key=lambda anchor: abs(anchor - value))


def _estimate_grid_step(values: list[int], unit: int) -> int:
    if len(values) < 2:
        return max(unit, 1)
    sorted_vals = sorted(set(values))
    diffs = [
        sorted_vals[index + 1] - sorted_vals[index]
        for index in range(len(sorted_vals) - 1)
    ]
    valid = [diff for diff in diffs if unit * 0.65 <= diff <= unit * 2.5]
    if not valid:
        return max(unit, 1)
    return max(1, int(round(float(np.median(valid)))))


def _align_bounds_to_reference_grid(
    bounds_list: list[Bounds],
    ref: Bounds,
    img_w: int | None,
    img_h: int | None,
) -> list[Bounds]:
    rw, rh = ref.w, ref.h
    x_values = [bounds.x for bounds in bounds_list] + [ref.x]
    y_values = [bounds.y for bounds in bounds_list] + [ref.y]
    col_step = _estimate_grid_step(x_values, rw)
    row_step = _estimate_grid_step(y_values, rh)

    aligned: list[Bounds] = []
    for bounds in bounds_list:
        col = int(round((bounds.x - ref.x) / col_step))
        row = int(round((bounds.y - ref.y) / row_step))
        next_bounds = Bounds(
            ref.x + col * col_step,
            ref.y + row * row_step,
            rw,
            rh,
        )
        if img_w is not None and img_h is not None:
            next_bounds = next_bounds.clamp(img_w, img_h)
        aligned.append(next_bounds)
    return aligned


def align_bounds_grid(
    bounds_list: list[Bounds],
    *,
    ref: Bounds | None = None,
    img_w: int | None = None,
    img_h: int | None = None,
) -> list[Bounds]:
    """Snap detected regions to shared row/column anchors and uniform size."""
    if len(bounds_list) <= 1:
        return list(bounds_list)

    if ref is not None:
        return _align_bounds_to_reference_grid(bounds_list, ref, img_w, img_h)

    rw = int(round(float(np.median([b.w for b in bounds_list]))))
    rh = int(round(float(np.median([b.h for b in bounds_list]))))
    row_tol = max(4.0, rh * 0.35)
    col_tol = max(4.0, rw * 0.35)

    x_anchors = _cluster_anchors([b.x for b in bounds_list], col_tol)
    y_anchors = _cluster_anchors([b.y for b in bounds_list], row_tol)

    aligned: list[Bounds] = []
    for bounds in bounds_list:
        next_bounds = Bounds(
            _nearest_anchor(bounds.x, x_anchors),
            _nearest_anchor(bounds.y, y_anchors),
            rw,
            rh,
        )
        if img_w is not None and img_h is not None:
            next_bounds = next_bounds.clamp(img_w, img_h)
        aligned.append(next_bounds)
    return aligned


def collect_snap_targets(
    others: list[Bounds],
    *,
    img_w: int | None = None,
    img_h: int | None = None,
) -> tuple[list[int], list[int]]:
    xs: list[int] = []
    ys: list[int] = []
    for bounds in others:
        xs.extend([bounds.x, bounds.x + bounds.w, bounds.x + bounds.w // 2])
        ys.extend([bounds.y, bounds.y + bounds.h, bounds.y + bounds.h // 2])
    if img_w is not None:
        xs.extend([0, img_w])
    if img_h is not None:
        ys.extend([0, img_h])
    return xs, ys


def _best_snap_delta(values: list[int], targets: list[int], threshold: float) -> int:
    best_delta = 0
    best_dist = threshold + 1
    for value in values:
        for target in targets:
            delta = target - value
            dist = abs(delta)
            if dist <= threshold and dist < best_dist:
                best_dist = dist
                best_delta = delta
    return best_delta


def snap_bounds_move(
    bounds: Bounds,
    others: list[Bounds],
    threshold: float = 10,
    *,
    img_w: int | None = None,
    img_h: int | None = None,
) -> Bounds:
    if not others and img_w is None and img_h is None:
        return bounds

    xs, ys = collect_snap_targets(others, img_w=img_w, img_h=img_h)
    x, y, w, h = bounds.x, bounds.y, bounds.w, bounds.h
    dx = _best_snap_delta([x, x + w, x + w // 2], xs, threshold)
    dy = _best_snap_delta([y, y + h, y + h // 2], ys, threshold)
    return Bounds(x + dx, y + dy, w, h)


def _snap_edge(value: int, targets: list[int], threshold: float) -> int:
    best = value
    best_dist = threshold + 1
    for target in targets:
        dist = abs(target - value)
        if dist <= threshold and dist < best_dist:
            best_dist = dist
            best = target
    return best


def snap_bounds_resize(
    bounds: Bounds,
    handle: str,
    others: list[Bounds],
    threshold: float = 10,
    *,
    img_w: int | None = None,
    img_h: int | None = None,
) -> Bounds:
    if not others and img_w is None and img_h is None:
        return bounds

    xs, ys = collect_snap_targets(others, img_w=img_w, img_h=img_h)
    x, y, w, h = bounds.x, bounds.y, bounds.w, bounds.h

    if "l" in handle or handle in ("tl", "bl"):
        nx = _snap_edge(x, xs, threshold)
        w = max(1, w + (x - nx))
        x = nx
    if "r" in handle or handle in ("tr", "br"):
        nr = _snap_edge(x + w, xs, threshold)
        w = max(1, nr - x)
    if "t" in handle or handle in ("tl", "tr"):
        ny = _snap_edge(y, ys, threshold)
        h = max(1, h + (y - ny))
        y = ny
    if "b" in handle or handle in ("bl", "br"):
        nb = _snap_edge(y + h, ys, threshold)
        h = max(1, nb - y)

    return Bounds(x, y, w, h)
