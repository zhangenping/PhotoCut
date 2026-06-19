from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)

from photocut.core.bounds_align import snap_bounds_move, snap_bounds_resize
from photocut.core.mask_edit import fill_polygon, paint_brush_stroke
from photocut.gui.matting_preview import removal_mask_to_qimage
from photocut.models.project import Bounds, Region

HANDLE_MARGIN = 10


class RegionRectItem(QGraphicsRectItem):
    def __init__(self, region: Region) -> None:
        super().__init__()
        self.region = region
        self.setRect(0, 0, region.bounds.w, region.bounds.h)
        self.setPos(region.bounds.x, region.bounds.y)
        self._selected = False
        self._update_style()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._update_style()

    def _update_style(self) -> None:
        if not self.region.enabled:
            color = QColor("#888888")
            pen = QPen(color, 2, Qt.PenStyle.DashLine)
        elif self.region.suggested:
            color = QColor("#7CFC00") if self._selected else QColor("#32CD32")
            pen = QPen(color, 2, Qt.PenStyle.DashLine)
        elif self._selected:
            color = QColor("#00BFFF")
            pen = QPen(color, 2, Qt.PenStyle.SolidLine)
        else:
            color = QColor("#FF6B35")
            pen = QPen(color, 2, Qt.PenStyle.SolidLine)
        self.setPen(pen)
        fill = QColor(color)
        fill.setAlpha(15 if not self.region.enabled else (50 if self._selected else 20))
        self.setBrush(fill)

    def sync_from_bounds(self) -> None:
        bounds = self.region.bounds
        self.setRect(0, 0, bounds.w, bounds.h)
        self.setPos(bounds.x, bounds.y)
        self._update_style()

    def bounds_from_item(self) -> Bounds:
        rect = self.rect()
        pos = self.pos()
        return Bounds(
            int(round(pos.x())),
            int(round(pos.y())),
            max(1, int(round(rect.width()))),
            max(1, int(round(rect.height()))),
        )


class ImageCanvas(QGraphicsView):
    region_created = Signal(object)
    region_selected = Signal(str)
    regions_selection_changed = Signal(list)
    region_updated = Signal(str)
    region_edit_started = Signal(str)
    cursor_moved = Signal(int, int)
    matting_mask_edited = Signal()
    matting_mask_edit_started = Signal()

    ZOOM_LEVELS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor("#2B2B2B"))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._region_items: dict[str, RegionRectItem] = {}
        self._zoom_index = 3
        self._draw_mode = True
        self._drawing = False
        self._start_pos: QPointF | None = None
        self._rubber_band: QGraphicsRectItem | None = None
        self._selected_ids: set[str] = set()
        self._primary_id: str | None = None
        self._anchor_id: str | None = None
        self._marquee_selecting = False
        self._marquee_modifiers = Qt.KeyboardModifier.NoModifier
        self._panning = False
        self._pan_start = QPointF()

        self._moving_id: str | None = None
        self._resizing: tuple[str, str] | None = None
        self._edit_start_pos: QPointF | None = None
        self._edit_start_bounds: Bounds | None = None
        self._matting_overlay: QGraphicsPixmapItem | None = None
        self._matting_mask: np.ndarray | None = None
        self._matting_edit_bounds: Bounds | None = None
        self._matting_edit_active = False
        self._matting_tool = "brush_remove"
        self._matting_brush_size = 16
        self._mask_painting = False
        self._mask_last_local: tuple[int, int] | None = None
        self._lasso_points: list[QPointF] = []
        self._lasso_lines: list[QGraphicsLineItem] = []
        self._mask_edit_checkpoint_sent = False
        self._region_borders_visible = True

    def set_region_borders_visible(self, visible: bool) -> None:
        self._region_borders_visible = visible
        for item in self._region_items.values():
            item.setVisible(visible)

    def replace_base_image(self, image: QImage) -> None:
        if image.isNull():
            return
        if self._pixmap_item is None:
            self.set_image(image)
            return
        self._pixmap_item.setPixmap(QPixmap.fromImage(image))

    @property
    def zoom_factor(self) -> float:
        return self.ZOOM_LEVELS[self._zoom_index]

    def set_image(self, image: QImage) -> None:
        self._scene.clear()
        self._region_items.clear()
        self._pixmap_item = QGraphicsPixmapItem(QPixmap.fromImage(image))
        self._scene.addItem(self._pixmap_item)
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self.resetTransform()
        self._zoom_index = 3
        self._apply_zoom()
        self.fit_in_view()

    def image_size(self) -> tuple[int, int]:
        if self._pixmap_item:
            rect = self._pixmap_item.boundingRect()
            return int(rect.width()), int(rect.height())
        return 0, 0

    def fit_in_view(self) -> None:
        if self._pixmap_item:
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_regions(self, regions: list[Region], *, select_id: str | None = None) -> None:
        self.clear_matting_overlay()
        for item in self._region_items.values():
            self._scene.removeItem(item)
        self._region_items.clear()

        for region in regions:
            item = RegionRectItem(region)
            item.setVisible(self._region_borders_visible)
            self._scene.addItem(item)
            self._region_items[region.id] = item

        self._selected_ids = set()
        self._primary_id = None
        self._anchor_id = None
        if select_id:
            self.set_selection([select_id], primary=select_id, emit_signal=False)
        else:
            self._refresh_selection()

    def selected_region_ids(self) -> list[str]:
        if not self._selected_ids:
            return []
        if self._primary_id and self._primary_id in self._selected_ids:
            return [self._primary_id] + sorted(
                rid for rid in self._selected_ids if rid != self._primary_id
            )
        return sorted(self._selected_ids)

    def set_selection(
        self,
        region_ids: list[str],
        *,
        primary: str | None = None,
        emit_signal: bool = True,
    ) -> None:
        valid = {rid for rid in region_ids if rid in self._region_items}
        self._selected_ids = valid
        if primary and primary in valid:
            self._primary_id = primary
        elif valid:
            self._primary_id = next(iter(valid))
        else:
            self._primary_id = None
        if self._primary_id:
            self._anchor_id = self._primary_id
        self._refresh_selection()
        if emit_signal:
            self._emit_selection_changed()

    def select_region(self, region_id: str | None) -> None:
        if region_id:
            self.set_selection([region_id], primary=region_id)
        else:
            self.set_selection([])

    @property
    def selected_region_id(self) -> str | None:
        return self._primary_id

    def _emit_selection_changed(self) -> None:
        ids = self.selected_region_ids()
        if ids:
            self.region_selected.emit(ids[0])
        self.regions_selection_changed.emit(ids)

    def _region_order(self) -> list[str]:
        return list(self._region_items.keys())

    def _single_select(self, region_id: str) -> None:
        self._selected_ids = {region_id}
        self._primary_id = region_id
        self._anchor_id = region_id

    def _toggle_select(self, region_id: str) -> None:
        if region_id in self._selected_ids:
            self._selected_ids.discard(region_id)
            if self._primary_id == region_id:
                self._primary_id = next(iter(self._selected_ids), None)
        else:
            self._selected_ids.add(region_id)
            self._primary_id = region_id
        self._anchor_id = region_id

    def _shift_select(self, region_id: str) -> None:
        order = self._region_order()
        if region_id not in order:
            return
        anchor = self._anchor_id or self._primary_id
        if not anchor or anchor not in order:
            self._single_select(region_id)
            return
        start = order.index(anchor)
        end = order.index(region_id)
        if start > end:
            start, end = end, start
        self._selected_ids = set(order[start : end + 1])
        self._primary_id = region_id

    def _apply_selection_modifiers(self, region_id: str, modifiers: Qt.KeyboardModifier) -> None:
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            self._shift_select(region_id)
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            self._toggle_select(region_id)
        else:
            self._single_select(region_id)

    def _regions_in_rect(self, rect: QRectF) -> list[str]:
        normalized = rect.normalized()
        hits: list[str] = []
        for region_id, item in self._region_items.items():
            if item.sceneBoundingRect().intersects(normalized):
                hits.append(region_id)
        return hits

    def _apply_marquee_selection(
        self,
        rect: QRectF,
        modifiers: Qt.KeyboardModifier,
    ) -> None:
        hits = self._regions_in_rect(rect)
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            for region_id in hits:
                self._toggle_select(region_id)
        elif modifiers & Qt.KeyboardModifier.ShiftModifier:
            self._selected_ids.update(hits)
            if hits:
                self._primary_id = hits[-1]
                self._anchor_id = self._primary_id
        else:
            self._selected_ids = set(hits)
            self._primary_id = hits[0] if hits else None
            if self._primary_id:
                self._anchor_id = self._primary_id

    def _begin_marquee(self, pos: QPointF, modifiers: Qt.KeyboardModifier) -> None:
        self._marquee_selecting = True
        self._marquee_modifiers = modifiers
        self._start_pos = pos
        if self._rubber_band:
            self._scene.removeItem(self._rubber_band)
        self._rubber_band = QGraphicsRectItem()
        pen = QPen(QColor("#00BFFF"), 2, Qt.PenStyle.DashLine)
        self._rubber_band.setPen(pen)
        fill = QColor("#00BFFF")
        fill.setAlpha(25)
        self._rubber_band.setBrush(fill)
        self._rubber_band.setZValue(110)
        self._scene.addItem(self._rubber_band)

    def set_draw_mode(self, enabled: bool) -> None:
        self._draw_mode = enabled

    def zoom_in(self) -> None:
        if self._zoom_index < len(self.ZOOM_LEVELS) - 1:
            self._zoom_index += 1
            self._apply_zoom()

    def zoom_out(self) -> None:
        if self._zoom_index > 0:
            self._zoom_index -= 1
            self._apply_zoom()

    def _apply_zoom(self) -> None:
        factor = self.ZOOM_LEVELS[self._zoom_index]
        self.resetTransform()
        self.scale(factor, factor)

    def _refresh_selection(self) -> None:
        for rid, item in self._region_items.items():
            item.set_selected(rid in self._selected_ids)
            item._update_style()

    def _scene_pos(self, event) -> QPointF:
        return self.mapToScene(event.position().toPoint())

    def _scene_rect(self) -> QRectF:
        if self._pixmap_item:
            return self._pixmap_item.boundingRect()
        return QRectF()

    def _clamp_bounds(self, bounds: Bounds) -> Bounds:
        img_w, img_h = self.image_size()
        if img_w <= 0 or img_h <= 0:
            return bounds
        return bounds.clamp(img_w, img_h)

    def _clamp_bounds_rect(self, rect: QRectF) -> Bounds:
        normalized = rect.normalized()
        return self._clamp_bounds(
            Bounds(
                int(round(normalized.x())),
                int(round(normalized.y())),
                max(1, int(round(normalized.width()))),
                max(1, int(round(normalized.height()))),
            )
        )

    def _hit_region(self, pos: QPointF) -> str | None:
        items = self._scene.items(pos)
        for item in items:
            if isinstance(item, RegionRectItem):
                return item.region.id
        return None

    def _hit_handle(self, item: RegionRectItem, pos: QPointF) -> str | None:
        box = item.sceneBoundingRect()
        x, y, w, h = box.x(), box.y(), box.width(), box.height()
        px, py = pos.x(), pos.y()
        m = HANDLE_MARGIN

        corner_checks = (
            ("tl", x, y),
            ("tr", x + w, y),
            ("bl", x, y + h),
            ("br", x + w, y + h),
        )
        for name, hx, hy in corner_checks:
            if abs(px - hx) <= m and abs(py - hy) <= m:
                return name

        if abs(py - y) <= m and x <= px <= x + w:
            return "t"
        if abs(py - (y + h)) <= m and x <= px <= x + w:
            return "b"
        if abs(px - x) <= m and y <= py <= y + h:
            return "l"
        if abs(px - (x + w)) <= m and y <= py <= y + h:
            return "r"
        if box.contains(pos):
            return "move"
        return None

    def _snap_threshold(self) -> float:
        return max(4.0, 10.0 / self.zoom_factor)

    def _other_bounds(self, exclude_id: str) -> list[Bounds]:
        return [
            item.region.bounds
            for region_id, item in self._region_items.items()
            if region_id != exclude_id
        ]

    def _snap_move_bounds(self, bounds: Bounds, region_id: str) -> Bounds:
        img_w, img_h = self.image_size()
        snapped = snap_bounds_move(
            bounds,
            self._other_bounds(region_id),
            self._snap_threshold(),
            img_w=img_w or None,
            img_h=img_h or None,
        )
        return self._clamp_bounds(snapped)

    def _snap_resize_bounds(self, bounds: Bounds, region_id: str, handle: str) -> Bounds:
        img_w, img_h = self.image_size()
        snapped = snap_bounds_resize(
            bounds,
            handle,
            self._other_bounds(region_id),
            self._snap_threshold(),
            img_w=img_w or None,
            img_h=img_h or None,
        )
        return self._clamp_bounds(snapped)

    def _apply_bounds_to_item(self, region_id: str, bounds: Bounds) -> None:
        item = self._region_items.get(region_id)
        if not item:
            return
        item.region.bounds = bounds
        item.sync_from_bounds()

    def _set_cursor_for_handle(self, handle: str | None) -> None:
        mapping = {
            "tl": Qt.CursorShape.SizeFDiagCursor,
            "br": Qt.CursorShape.SizeFDiagCursor,
            "tr": Qt.CursorShape.SizeBDiagCursor,
            "bl": Qt.CursorShape.SizeBDiagCursor,
            "t": Qt.CursorShape.SizeVerCursor,
            "b": Qt.CursorShape.SizeVerCursor,
            "l": Qt.CursorShape.SizeHorCursor,
            "r": Qt.CursorShape.SizeHorCursor,
            "move": Qt.CursorShape.SizeAllCursor,
        }
        if handle:
            self.setCursor(mapping.get(handle, Qt.CursorShape.ArrowCursor))
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _resize_bounds(
        self,
        start: Bounds,
        handle: str,
        current: QPointF,
        origin: QPointF,
    ) -> Bounds:
        dx = current.x() - origin.x()
        dy = current.y() - origin.y()
        x, y, w, h = start.x, start.y, start.w, start.h

        if "l" in handle or handle == "tl" or handle == "bl":
            x = int(round(x + dx))
            w = int(round(w - dx))
        if "r" in handle or handle == "tr" or handle == "br":
            w = int(round(w + dx))
        if "t" in handle or handle == "tl" or handle == "tr":
            y = int(round(y + dy))
            h = int(round(h - dy))
        if "b" in handle or handle == "bl" or handle == "br":
            h = int(round(h + dy))

        if w < 1:
            if handle in ("l", "tl", "bl"):
                x = start.x + start.w - 1
            w = 1
        if h < 1:
            if handle in ("t", "tl", "tr"):
                y = start.y + start.h - 1
            h = 1

        return self._clamp_bounds(Bounds(x, y, w, h))

    def mousePressEvent(self, event) -> None:
        pos = self._scene_pos(event)
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            if (
                self._matting_edit_active
                and event.button() == Qt.MouseButton.RightButton
                and self._lasso_points
            ):
                self._clear_lasso_preview()
                return
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton and self._matting_edit_active:
            local = self._scene_to_mask_local(pos)
            if local is not None:
                if self._matting_tool.startswith("brush"):
                    self._begin_mask_edit_checkpoint()
                    self._mask_painting = True
                    self._mask_last_local = None
                    self._paint_mask_at(local)
                    return
                if self._matting_tool.startswith("lasso"):
                    self._add_lasso_point(pos)
                    return

        if event.button() == Qt.MouseButton.LeftButton:
            modifiers = event.modifiers()
            hit = self._hit_region(pos)
            if hit:
                item = self._region_items[hit]
                handle = self._hit_handle(item, pos)
                if handle and handle != "move":
                    if hit not in self._selected_ids or not (
                        modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
                    ):
                        self._apply_selection_modifiers(hit, modifiers)
                        self._refresh_selection()
                        self._emit_selection_changed()
                    self._resizing = (hit, handle)
                    self._edit_start_pos = pos
                    self._edit_start_bounds = Bounds(
                        item.region.bounds.x,
                        item.region.bounds.y,
                        item.region.bounds.w,
                        item.region.bounds.h,
                    )
                    self.region_edit_started.emit(hit)
                    return
                if handle == "move":
                    if hit not in self._selected_ids or not (
                        modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
                    ):
                        self._apply_selection_modifiers(hit, modifiers)
                        self._refresh_selection()
                        self._emit_selection_changed()
                    self._moving_id = hit
                    self._edit_start_pos = pos
                    self._edit_start_bounds = Bounds(
                        item.region.bounds.x,
                        item.region.bounds.y,
                        item.region.bounds.w,
                        item.region.bounds.h,
                    )
                    self.region_edit_started.emit(hit)
                    return
                self._apply_selection_modifiers(hit, modifiers)
                self._refresh_selection()
                self._emit_selection_changed()
                return

            if self._draw_mode and not (
                modifiers & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)
            ):
                self._drawing = True
                self._start_pos = pos
                if self._rubber_band:
                    self._scene.removeItem(self._rubber_band)
                self._rubber_band = QGraphicsRectItem()
                pen = QPen(QColor("#7CFC00"), 2, Qt.PenStyle.DashLine)
                self._rubber_band.setPen(pen)
                self._scene.addItem(self._rubber_band)
                return

            self._begin_marquee(pos, modifiers)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = self._scene_pos(event)
        if self._pixmap_item:
            self.cursor_moved.emit(int(pos.x()), int(pos.y()))

        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            return

        if self._moving_id and self._edit_start_bounds and self._edit_start_pos:
            dx = pos.x() - self._edit_start_pos.x()
            dy = pos.y() - self._edit_start_pos.y()
            start = self._edit_start_bounds
            bounds = Bounds(
                int(round(start.x + dx)),
                int(round(start.y + dy)),
                start.w,
                start.h,
            )
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                bounds = self._clamp_bounds(bounds)
            else:
                bounds = self._snap_move_bounds(bounds, self._moving_id)
            self._apply_bounds_to_item(self._moving_id, bounds)
            return

        if self._resizing and self._edit_start_bounds and self._edit_start_pos:
            region_id, handle = self._resizing
            bounds = self._resize_bounds(
                self._edit_start_bounds,
                handle,
                pos,
                self._edit_start_pos,
            )
            bounds = self._snap_resize_bounds(bounds, region_id, handle)
            self._apply_bounds_to_item(region_id, bounds)
            return

        if self._mask_painting and self._matting_edit_active:
            local = self._scene_to_mask_local(pos)
            if local is not None:
                self._paint_mask_at(local)
            return

        if self._drawing and self._start_pos and self._rubber_band:
            rect = QRectF(self._start_pos, pos).normalized()
            self._rubber_band.setRect(rect)
            return

        if self._marquee_selecting and self._start_pos and self._rubber_band:
            rect = QRectF(self._start_pos, pos).normalized()
            self._rubber_band.setRect(rect)
            return

        if not self._drawing and not self._moving_id and not self._resizing and not self._mask_painting and not self._marquee_selecting:
            if self._matting_edit_active:
                local = self._scene_to_mask_local(pos)
                if local is not None:
                    self._update_matting_cursor()
                else:
                    self.setCursor(Qt.CursorShape.ArrowCursor)
            else:
                hit = self._hit_region(pos)
                if hit:
                    handle = self._hit_handle(self._region_items[hit], pos)
                    self._set_cursor_for_handle(handle)
                else:
                    self.setCursor(Qt.CursorShape.ArrowCursor)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        if self._moving_id and event.button() == Qt.MouseButton.LeftButton:
            self.region_updated.emit(self._moving_id)
            self._moving_id = None
            self._edit_start_pos = None
            self._edit_start_bounds = None
            return

        if self._resizing and event.button() == Qt.MouseButton.LeftButton:
            region_id, _ = self._resizing
            self.region_updated.emit(region_id)
            self._resizing = None
            self._edit_start_pos = None
            self._edit_start_bounds = None
            return

        if self._mask_painting and event.button() == Qt.MouseButton.LeftButton:
            self._mask_painting = False
            self._mask_last_local = None
            self._mask_edit_checkpoint_sent = False
            self._refresh_matting_overlay_from_mask()
            self.matting_mask_edited.emit()
            return

        if self._drawing and event.button() == Qt.MouseButton.LeftButton:
            self._drawing = False
            if self._start_pos and self._rubber_band:
                bounds = self._clamp_bounds_rect(self._rubber_band.rect())
                self._scene.removeItem(self._rubber_band)
                self._rubber_band = None
                if bounds.w >= 2 and bounds.h >= 2:
                    self.region_created.emit(bounds)
            self._start_pos = None
            return

        if self._marquee_selecting and event.button() == Qt.MouseButton.LeftButton:
            self._marquee_selecting = False
            if self._start_pos and self._rubber_band:
                rect = self._rubber_band.rect().normalized()
                self._scene.removeItem(self._rubber_band)
                self._rubber_band = None
                if rect.width() >= 2 and rect.height() >= 2:
                    self._apply_marquee_selection(rect, self._marquee_modifiers)
                    self._refresh_selection()
                    self._emit_selection_changed()
                elif not (
                    self._marquee_modifiers
                    & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)
                ):
                    self._selected_ids.clear()
                    self._primary_id = None
                    self._anchor_id = None
                    self._refresh_selection()
                    self._emit_selection_changed()
            self._start_pos = None
            return

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.angleDelta().y() > 0:
                self.zoom_in()
            else:
                self.zoom_out()
            return
        super().wheelEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if (
            self._matting_edit_active
            and self._matting_tool.startswith("lasso")
            and self._lasso_points
        ):
            self._finish_lasso()
            return
        super().mouseDoubleClickEvent(event)

    def update_region_item(self, region: Region) -> None:
        item = self._region_items.get(region.id)
        if item:
            item.region = region
            item.sync_from_bounds()

    def get_region_bounds(self, region_id: str) -> Bounds | None:
        item = self._region_items.get(region_id)
        if not item:
            return None
        return item.bounds_from_item()

    def set_region_bounds(self, region_id: str, bounds: Bounds) -> None:
        clamped = self._clamp_bounds(bounds)
        self._apply_bounds_to_item(region_id, clamped)
        if self._matting_overlay is not None and self._primary_id == region_id:
            self._matting_overlay.setPos(clamped.x, clamped.y)

    def set_matting_overlay(self, bounds: Bounds, overlay_image: QImage | None) -> None:
        if self._matting_overlay is not None:
            self._scene.removeItem(self._matting_overlay)
            self._matting_overlay = None
        if overlay_image is None or overlay_image.isNull():
            return
        self._matting_overlay = QGraphicsPixmapItem(QPixmap.fromImage(overlay_image))
        self._matting_overlay.setPos(bounds.x, bounds.y)
        self._matting_overlay.setZValue(100)
        self._matting_overlay.setOpacity(0.95)
        self._scene.addItem(self._matting_overlay)
        self._matting_edit_bounds = bounds

    def clear_matting_overlay(self) -> None:
        if self._matting_overlay is not None:
            self._scene.removeItem(self._matting_overlay)
            self._matting_overlay = None
        self._matting_mask = None
        self._matting_edit_bounds = None
        self._clear_lasso_preview()

    def configure_matting_edit(
        self,
        *,
        active: bool,
        tool: str = "brush_remove",
        brush_size: int = 16,
        bounds: Bounds | None = None,
        mask: np.ndarray | None = None,
    ) -> None:
        self._matting_edit_active = active and mask is not None and bounds is not None
        self._matting_tool = tool
        self._matting_brush_size = max(1, brush_size)
        self._matting_edit_bounds = bounds
        if mask is not None:
            self._matting_mask = mask.copy()
        if not self._matting_edit_active:
            self._mask_painting = False
            self._mask_last_local = None
            self._mask_edit_checkpoint_sent = False
            self._clear_lasso_preview()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        self._refresh_matting_overlay_from_mask()
        self._update_matting_cursor()

    def get_matting_mask(self) -> np.ndarray | None:
        if self._matting_mask is None:
            return None
        return self._matting_mask.copy()

    def set_matting_mask_data(self, bounds: Bounds, mask: np.ndarray) -> None:
        self._matting_edit_bounds = bounds
        self._matting_mask = mask.copy()
        self._refresh_matting_overlay_from_mask()

    def _refresh_matting_overlay_from_mask(self) -> None:
        if self._matting_mask is None or self._matting_edit_bounds is None:
            return
        overlay = removal_mask_to_qimage(self._matting_mask)
        self.set_matting_overlay(self._matting_edit_bounds, overlay)

    def _update_matting_cursor(self) -> None:
        if not self._matting_edit_active:
            return
        if self._matting_tool.startswith("lasso"):
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self._matting_tool == "brush_keep":
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)

    def _clear_lasso_preview(self) -> None:
        for line in self._lasso_lines:
            self._scene.removeItem(line)
        self._lasso_lines.clear()
        self._lasso_points.clear()

    def _scene_to_mask_local(self, pos: QPointF) -> tuple[int, int] | None:
        if self._matting_edit_bounds is None or self._matting_mask is None:
            return None
        bounds = self._matting_edit_bounds
        lx = int(round(pos.x() - bounds.x))
        ly = int(round(pos.y() - bounds.y))
        height, width = self._matting_mask.shape
        if lx < 0 or ly < 0 or lx >= width or ly >= height:
            return None
        return lx, ly

    def _mask_tool_remove(self) -> bool:
        return self._matting_tool in ("brush_remove", "lasso_remove")

    def _paint_mask_at(self, local: tuple[int, int]) -> None:
        if self._matting_mask is None:
            return
        lx, ly = local
        radius = self._matting_brush_size
        remove = self._mask_tool_remove()
        if self._mask_last_local is None:
            paint_brush_stroke(
                self._matting_mask,
                lx,
                ly,
                lx,
                ly,
                radius,
                remove=remove,
            )
        else:
            paint_brush_stroke(
                self._matting_mask,
                self._mask_last_local[0],
                self._mask_last_local[1],
                lx,
                ly,
                radius,
                remove=remove,
            )
        self._mask_last_local = local
        self._refresh_matting_overlay_from_mask()

    def _begin_mask_edit_checkpoint(self) -> None:
        if not self._mask_edit_checkpoint_sent:
            self._mask_edit_checkpoint_sent = True
            self.matting_mask_edit_started.emit()

    def _finish_lasso(self) -> None:
        if self._matting_mask is None or len(self._lasso_points) < 3:
            self._clear_lasso_preview()
            return
        self._begin_mask_edit_checkpoint()
        bounds = self._matting_edit_bounds
        if bounds is None:
            self._clear_lasso_preview()
            return
        local_points: list[tuple[int, int]] = []
        for point in self._lasso_points:
            lx = int(round(point.x() - bounds.x))
            ly = int(round(point.y() - bounds.y))
            local_points.append((lx, ly))
        fill_polygon(
            self._matting_mask,
            local_points,
            remove=self._mask_tool_remove(),
        )
        self._clear_lasso_preview()
        self._refresh_matting_overlay_from_mask()
        self._mask_edit_checkpoint_sent = False
        self.matting_mask_edited.emit()

    def _add_lasso_point(self, pos: QPointF) -> None:
        if len(self._lasso_points) >= 3:
            first = self._lasso_points[0]
            if abs(pos.x() - first.x()) <= 8 and abs(pos.y() - first.y()) <= 8:
                self._finish_lasso()
                return
        if self._lasso_points:
            last = self._lasso_points[-1]
            line = QGraphicsLineItem(last.x(), last.y(), pos.x(), pos.y())
            pen = QPen(QColor("#FFD700"), 2, Qt.PenStyle.DashLine)
            line.setPen(pen)
            line.setZValue(120)
            self._scene.addItem(line)
            self._lasso_lines.append(line)
        self._lasso_points.append(pos)

    def keyPressEvent(self, event) -> None:
        if (
            self._matting_edit_active
            and self._matting_tool.startswith("lasso")
            and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        ):
            self._finish_lasso()
            return
        if (
            self._matting_edit_active
            and event.key() == Qt.Key.Key_Escape
            and self._lasso_points
        ):
            self._clear_lasso_preview()
            return
        if not self._matting_edit_active:
            if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                parent = self.window()
                if parent is not None and hasattr(parent, "_delete_selected_regions"):
                    parent._delete_selected_regions()  # type: ignore[attr-defined]
                    return
            if event.key() == Qt.Key.Key_F2:
                parent = self.window()
                if parent is not None and hasattr(parent, "_rename_selected_region"):
                    parent._rename_selected_region()  # type: ignore[attr-defined]
                    return
        super().keyPressEvent(event)
