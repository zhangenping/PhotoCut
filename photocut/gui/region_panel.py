from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from photocut.models.project import Bounds, Region


class ScalablePreviewLabel(QLabel):
    """去背效果预览，随容器大小缩放显示。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source: QPixmap | None = None
        self.setMinimumSize(80, 80)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "QLabel { background: #1e1e1e; border: 1px solid #444; color: #888; }"
        )

    def set_preview_pixmap(self, pixmap: QPixmap | None) -> None:
        self._source = pixmap if pixmap is not None and not pixmap.isNull() else None
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source is None:
            if self.pixmap() is None or self.pixmap().isNull():
                self.setText("预览")
            return
        w, h = max(1, self.width()), max(1, self.height())
        self.setPixmap(
            self._source.scaled(
                w,
                h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class RegionPanel(QWidget):
    region_selected = Signal(str)
    regions_selection_changed = Signal(list)
    region_changed = Signal(str)
    region_delete_requested = Signal(str)
    region_enabled_changed = Signal(str, bool)
    smart_detect_requested = Signal()
    clear_suggested_requested = Signal()
    open_project_folder_requested = Signal()
    matting_preview_toggled = Signal(bool)
    matting_preview_changed = Signal(int, str, int)
    matting_apply_requested = Signal()
    matting_edit_toggled = Signal(bool)
    matting_tool_changed = Signal(str)
    matting_brush_size_changed = Signal(int)
    matting_mask_reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._regions: list[Region] = []
        self._current_id: str | None = None
        self._selected_ids: set[str] = set()
        self._block_signals = False
        self._image_width = 4096
        self._image_height = 4096

        hint = QLabel(
            "1. 框选样本 → 2. 以样本分析 → 3. 勾选导出\n"
            "Delete 删除 | F2 重命名 | 右侧栏可拖拽分隔条调整高度，预览区可上下拖动"
        )
        hint.setWordWrap(True)

        self.btn_open_folder = QPushButton("打开工程文件夹")
        self.btn_open_folder.setToolTip("在资源管理器中打开当前工程目录")
        self.btn_open_folder.clicked.connect(self.open_project_folder_requested.emit)
        self.btn_open_folder.setEnabled(False)

        btn_row = QHBoxLayout()
        self.btn_detect = QPushButton("以样本分析")
        self.btn_detect.setToolTip("根据当前选中的样本选区，识别其余相似切图")
        self.btn_detect.clicked.connect(self.smart_detect_requested.emit)
        self.btn_clear = QPushButton("清除智能选区")
        self.btn_clear.clicked.connect(self.clear_suggested_requested.emit)
        btn_row.addWidget(self.btn_detect)
        btn_row.addWidget(self.btn_clear)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list_widget.itemSelectionChanged.connect(self._on_list_selection_changed)
        self.list_widget.itemChanged.connect(self._on_item_check_changed)

        self.name_edit = QLineEdit()
        self.name_edit.editingFinished.connect(self._emit_change)
        self.name_edit.setToolTip("F2 快速重命名")

        self.subfolder_edit = QLineEdit()
        self.subfolder_edit.setPlaceholderText("留空则使用 module / tags")
        self.subfolder_edit.editingFinished.connect(self._emit_change)

        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("button, icon, lobby")
        self.tags_edit.editingFinished.connect(self._emit_change)

        self.x_spin = QSpinBox()
        self.y_spin = QSpinBox()
        self.w_spin = QSpinBox()
        self.h_spin = QSpinBox()
        for spin in (self.x_spin, self.y_spin, self.w_spin, self.h_spin):
            spin.setRange(0, 4096)
            spin.valueChanged.connect(self._on_bounds_spin_changed)

        self.trim_combo = QComboBox()
        self.trim_combo.addItems(["裁剪透明边", "保留原框"])
        self.trim_combo.currentIndexChanged.connect(self._emit_change)

        self.padding_spin = QSpinBox()
        self.padding_spin.setRange(0, 64)
        self.padding_spin.valueChanged.connect(self._emit_change)

        self.matting_combo = QComboBox()
        for label, value in (
            ("AI 智能去背（推荐）", "ai"),
            ("不去背", "none"),
            ("角落色键（纯色背景）", "auto_corner"),
            ("指定色键", "colorkey"),
        ):
            self.matting_combo.addItem(label, value)
        self.matting_combo.currentIndexChanged.connect(self._emit_change)

        form = QFormLayout()
        form.addRow("名称", self.name_edit)
        form.addRow("子目录", self.subfolder_edit)
        form.addRow("标签", self.tags_edit)

        bounds_row1 = QHBoxLayout()
        bounds_row1.addWidget(QLabel("X"))
        bounds_row1.addWidget(self.x_spin)
        bounds_row1.addWidget(QLabel("Y"))
        bounds_row1.addWidget(self.y_spin)
        form.addRow("位置", bounds_row1)

        bounds_row2 = QHBoxLayout()
        bounds_row2.addWidget(QLabel("宽"))
        bounds_row2.addWidget(self.w_spin)
        bounds_row2.addWidget(QLabel("高"))
        bounds_row2.addWidget(self.h_spin)
        form.addRow("尺寸", bounds_row2)

        form.addRow("透明边", self.trim_combo)
        form.addRow("Padding", self.padding_spin)
        form.addRow("去背", self.matting_combo)

        detail_group = QGroupBox("区域属性")
        detail_group.setLayout(form)

        self.delete_btn = QPushButton("删除选中区域")
        self.delete_btn.setToolTip("删除当前选中的一个或多个区域（Delete）")
        self.delete_btn.clicked.connect(self._on_delete)

        detail_panel = QWidget()
        detail_layout = QVBoxLayout(detail_panel)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.addWidget(detail_group)
        detail_layout.addWidget(self.delete_btn)

        matting_form = QFormLayout()

        self.chk_matting_preview = QCheckBox("开启预览（画布红色=将消除）")
        self.chk_matting_preview.toggled.connect(self._on_preview_toggled)

        self.tolerance_slider = QSlider(Qt.Orientation.Horizontal)
        self.tolerance_slider.setRange(16, 52)
        self.tolerance_slider.setValue(32)
        self.tolerance_slider.valueChanged.connect(self._on_matting_preview_changed)

        self.tolerance_label = QLabel("32")
        tolerance_row = QHBoxLayout()
        tolerance_row.addWidget(self.tolerance_slider)
        tolerance_row.addWidget(self.tolerance_label)

        self.matting_mode_combo = QComboBox()
        self.matting_mode_combo.addItem("本地混合（推荐）", "hybrid")
        self.matting_mode_combo.addItem("仅边框连通", "border")
        self.matting_mode_combo.currentIndexChanged.connect(self._on_matting_preview_changed)

        self.preview_thumb = ScalablePreviewLabel()

        self.preview_info = QLabel("选中区域后开启预览")
        self.preview_info.setWordWrap(True)

        self.btn_apply_matting = QPushButton("应用当前去背设置")
        self.btn_apply_matting.setToolTip("将容差、模式和蒙版保存到当前区域，导出时生效")
        self.btn_apply_matting.clicked.connect(self.matting_apply_requested.emit)

        self.chk_matting_edit = QCheckBox("蒙版编辑（在选区内涂抹/套索）")
        self.chk_matting_edit.toggled.connect(self._on_matting_edit_toggled)

        self.tool_brush_remove = QRadioButton("画笔消除")
        self.tool_brush_keep = QRadioButton("橡皮保留")
        self.tool_lasso_remove = QRadioButton("套索消除")
        self.tool_lasso_keep = QRadioButton("套索保留")
        self.tool_brush_remove.setChecked(True)
        self._matting_tool_group = QButtonGroup(self)
        for button in (
            self.tool_brush_remove,
            self.tool_brush_keep,
            self.tool_lasso_remove,
            self.tool_lasso_keep,
        ):
            self._matting_tool_group.addButton(button)
            button.toggled.connect(self._on_matting_tool_changed)

        tool_row1 = QHBoxLayout()
        tool_row1.addWidget(self.tool_brush_remove)
        tool_row1.addWidget(self.tool_brush_keep)
        tool_row2 = QHBoxLayout()
        tool_row2.addWidget(self.tool_lasso_remove)
        tool_row2.addWidget(self.tool_lasso_keep)

        self.brush_size_spin = QSpinBox()
        self.brush_size_spin.setRange(1, 64)
        self.brush_size_spin.setValue(16)
        self.brush_size_spin.valueChanged.connect(self.matting_brush_size_changed.emit)

        self.edge_feather_spin = QSpinBox()
        self.edge_feather_spin.setRange(0, 3)
        self.edge_feather_spin.setValue(1)
        self.edge_feather_spin.setToolTip("边缘 alpha 平滑（像素），减轻锯齿")
        self.edge_feather_spin.valueChanged.connect(self._on_matting_preview_changed)

        self.btn_reset_mask = QPushButton("重置为自动蒙版")
        self.btn_reset_mask.clicked.connect(self.matting_mask_reset_requested.emit)

        self.matting_edit_hint = QLabel("套索：逐点点击，双击或 Enter 闭合")
        self.matting_edit_hint.setWordWrap(True)

        matting_form.addRow("", self.chk_matting_preview)
        matting_form.addRow("容差", tolerance_row)
        matting_form.addRow("模式", self.matting_mode_combo)
        matting_form.addRow("边缘平滑", self.edge_feather_spin)
        matting_form.addRow("", self.chk_matting_edit)
        matting_form.addRow("工具", tool_row1)
        matting_form.addRow("", tool_row2)
        matting_form.addRow("笔刷", self.brush_size_spin)
        matting_form.addRow("", self.matting_edit_hint)
        matting_form.addRow("", self.btn_reset_mask)
        matting_form.addRow("", self.btn_apply_matting)

        matting_group = QGroupBox("去背预览")
        matting_group.setLayout(matting_form)

        matting_scroll = QScrollArea()
        matting_scroll.setWidget(matting_group)
        matting_scroll.setWidgetResizable(True)
        matting_scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.addWidget(QLabel("效果预览（可拖动分隔条调整大小）"))
        preview_layout.addWidget(self.preview_thumb, stretch=1)
        preview_layout.addWidget(self.preview_info)

        self.matting_preview_splitter = QSplitter(Qt.Orientation.Vertical)
        self.matting_preview_splitter.setChildrenCollapsible(False)
        self.matting_preview_splitter.addWidget(matting_scroll)
        self.matting_preview_splitter.addWidget(preview_panel)
        self.matting_preview_splitter.setStretchFactor(0, 3)
        self.matting_preview_splitter.setStretchFactor(1, 2)
        self.matting_preview_splitter.setSizes([280, 160])

        matting_panel = QWidget()
        matting_layout = QVBoxLayout(matting_panel)
        matting_layout.setContentsMargins(0, 0, 0, 0)
        matting_layout.addWidget(self.matting_preview_splitter)

        list_panel = QWidget()
        list_layout = QVBoxLayout(list_panel)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.addWidget(QLabel("区域列表（勾选导出）"))
        list_layout.addWidget(self.list_widget)

        self.panel_splitter = QSplitter(Qt.Orientation.Vertical)
        self.panel_splitter.setChildrenCollapsible(False)
        self.panel_splitter.addWidget(list_panel)
        self.panel_splitter.addWidget(detail_panel)
        self.panel_splitter.addWidget(matting_panel)
        self.panel_splitter.setStretchFactor(0, 2)
        self.panel_splitter.setStretchFactor(1, 2)
        self.panel_splitter.setStretchFactor(2, 3)
        self.panel_splitter.setSizes([220, 240, 320])

        layout = QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addWidget(self.btn_open_folder)
        layout.addLayout(btn_row)
        layout.addWidget(self.panel_splitter, stretch=1)

        self._set_detail_enabled(False)
        self._preview_active = False
        self._matting_edit_active = False
        self._set_matting_edit_controls_enabled(False)

    def begin_rename(self) -> bool:
        if not self._current_id or len(self._selected_ids) > 1:
            return False
        self.name_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.name_edit.selectAll()
        return True

    def set_image_size(self, width: int, height: int) -> None:
        self._image_width = max(1, width)
        self._image_height = max(1, height)
        self.x_spin.setMaximum(max(0, self._image_width - 1))
        self.y_spin.setMaximum(max(0, self._image_height - 1))
        self.w_spin.setMaximum(self._image_width)
        self.h_spin.setMaximum(self._image_height)

    def set_regions(self, regions: list[Region], *, select_id: str | None = None) -> None:
        self._regions = list(regions)
        self._block_signals = True
        self.list_widget.clear()
        for region in regions:
            self._add_list_item(region)
        self._block_signals = False

        target_id = select_id or self._current_id
        if target_id:
            self.set_selection([target_id], primary=target_id)
        elif regions:
            first = regions[0].id
            self.set_selection([first], primary=first)
        else:
            self._current_id = None
            self._selected_ids.clear()
            self._set_detail_enabled(False)

    def selected_region_ids(self) -> list[str]:
        if not self._selected_ids:
            return []
        if self._current_id and self._current_id in self._selected_ids:
            return [self._current_id] + sorted(
                rid for rid in self._selected_ids if rid != self._current_id
            )
        return sorted(self._selected_ids)

    def set_selection(
        self,
        region_ids: list[str],
        *,
        primary: str | None = None,
        emit_signal: bool = True,
    ) -> None:
        valid = {rid for rid in region_ids if self._find(rid) is not None}
        self._selected_ids = valid
        primary_id = primary if primary in valid else (next(iter(valid)) if valid else None)
        self._current_id = primary_id

        self._block_signals = True
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if not item:
                continue
            region_id = item.data(Qt.ItemDataRole.UserRole)
            item.setSelected(region_id in valid)
            if region_id == primary_id:
                self.list_widget.setCurrentItem(item)
        self._block_signals = False

        self._apply_selection_detail()
        if emit_signal:
            ids = self.selected_region_ids()
            if ids:
                self.region_selected.emit(ids[0])
            self.regions_selection_changed.emit(ids)

    def select_region(self, region_id: str) -> None:
        self.set_selection([region_id], primary=region_id)

    def _apply_selection_detail(self) -> None:
        ids = self.selected_region_ids()
        if not ids:
            self._set_detail_enabled(False)
            return
        if len(ids) == 1:
            region = self._find(ids[0])
            if region:
                self._load_region(region)
            return
        self._load_multi_selection(len(ids))

    def _load_multi_selection(self, count: int) -> None:
        self._block_signals = True
        self.name_edit.setText(f"已选中 {count} 个区域")
        self.subfolder_edit.clear()
        self.tags_edit.clear()
        self._block_signals = False
        self._set_detail_enabled(True, multi_select=True)

    def refresh_region_row(self, region: Region) -> None:
        for row in range(self.list_widget.count()):
            item = self.list_widget.item(row)
            if item and item.data(Qt.ItemDataRole.UserRole) == region.id:
                self._block_signals = True
                item.setText(self._format_list_text(region))
                self._block_signals = False
                break

    def _format_list_text(self, region: Region) -> str:
        prefix = "[智能] " if region.suggested else ""
        state = "✓" if region.enabled else "✗"
        return f"{state} {prefix}{region.name}  ({region.bounds.w}×{region.bounds.h})"

    def _add_list_item(self, region: Region) -> None:
        item = QListWidgetItem(self._format_list_text(region))
        item.setData(Qt.ItemDataRole.UserRole, region.id)
        item.setFlags(
            item.flags()
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
        )
        item.setCheckState(
            Qt.CheckState.Checked if region.enabled else Qt.CheckState.Unchecked
        )
        self.list_widget.addItem(item)

    def _on_item_check_changed(self, item: QListWidgetItem) -> None:
        if self._block_signals:
            return
        region_id = item.data(Qt.ItemDataRole.UserRole)
        region = self._find(region_id)
        if not region:
            return
        enabled = item.checkState() == Qt.CheckState.Checked
        self.region_enabled_changed.emit(region_id, enabled)

    def set_project_folder_enabled(self, enabled: bool) -> None:
        self.btn_open_folder.setEnabled(enabled)

    def _on_list_selection_changed(self) -> None:
        if self._block_signals:
            return
        items = self.list_widget.selectedItems()
        ids = [item.data(Qt.ItemDataRole.UserRole) for item in items]
        current = self.list_widget.currentItem()
        primary = None
        if current and current.isSelected():
            primary = current.data(Qt.ItemDataRole.UserRole)
        elif ids:
            primary = ids[0]

        self._selected_ids = set(ids)
        self._current_id = primary
        self._apply_selection_detail()

        ordered = self.selected_region_ids()
        if ordered:
            self.region_selected.emit(ordered[0])
        self.regions_selection_changed.emit(ordered)

    def _load_region(self, region: Region) -> None:
        self._block_signals = True
        self.name_edit.setText(region.name)
        self.subfolder_edit.setText(region.subfolder)
        self.tags_edit.setText(", ".join(region.tags))
        b = region.bounds
        self.x_spin.setValue(b.x)
        self.y_spin.setValue(b.y)
        self.w_spin.setValue(b.w)
        self.h_spin.setValue(b.h)
        self.trim_combo.setCurrentIndex(0 if region.export.trim_alpha else 1)
        self.padding_spin.setValue(region.export.padding)
        idx = self.matting_combo.findData(region.export.matting)
        self.matting_combo.setCurrentIndex(max(0, idx))
        tolerance = max(16, min(52, region.export.tolerance or 32))
        self.tolerance_slider.setValue(tolerance)
        self.tolerance_label.setText(str(tolerance))
        mode_idx = self.matting_mode_combo.findData(region.export.matting_mode or "hybrid")
        self.matting_mode_combo.setCurrentIndex(max(0, mode_idx))
        self.edge_feather_spin.setValue(max(0, min(3, region.export.edge_feather or 1)))
        self._block_signals = False
        self._set_detail_enabled(True)
        if self._preview_active:
            self._emit_matting_preview_changed()

    def _on_bounds_spin_changed(self) -> None:
        if self._block_signals or not self._current_id:
            return
        region = self._find(self._current_id)
        if not region:
            return
        bounds = Bounds(
            self.x_spin.value(),
            self.y_spin.value(),
            self.w_spin.value(),
            self.h_spin.value(),
        ).clamp(self._image_width, self._image_height)
        region.bounds = bounds
        self._block_signals = True
        self.x_spin.setValue(bounds.x)
        self.y_spin.setValue(bounds.y)
        self.w_spin.setValue(bounds.w)
        self.h_spin.setValue(bounds.h)
        self._block_signals = False
        self.refresh_region_row(region)
        self.region_changed.emit(self._current_id)

    def apply_to_region(self, region: Region) -> None:
        if self._block_signals:
            return
        region.name = self.name_edit.text().strip() or region.name
        region.subfolder = self.subfolder_edit.text().strip()
        region.tags = [t.strip() for t in self.tags_edit.text().split(",") if t.strip()]
        region.bounds = Bounds(
            self.x_spin.value(),
            self.y_spin.value(),
            self.w_spin.value(),
            self.h_spin.value(),
        ).clamp(self._image_width, self._image_height)
        region.export.trim_alpha = self.trim_combo.currentIndex() == 0
        region.export.padding = self.padding_spin.value()
        region.export.matting = self.matting_combo.currentData() or "ai"
        region.export.tolerance = self.tolerance_slider.value()
        region.export.matting_mode = self.matting_mode_combo.currentData() or "hybrid"
        region.export.edge_feather = self.edge_feather_spin.value()

    def get_matting_preview_params(self) -> tuple[int, str, int]:
        return (
            self.tolerance_slider.value(),
            self.matting_mode_combo.currentData() or "hybrid",
            self.edge_feather_spin.value(),
        )

    def is_matting_preview_active(self) -> bool:
        return self._preview_active

    def set_matting_preview_result(self, pixmap: QPixmap | None, info: str) -> None:
        self.preview_thumb.set_preview_pixmap(pixmap)
        self.preview_info.setText(info)

    def is_matting_edit_active(self) -> bool:
        return self._matting_edit_active

    def get_matting_tool(self) -> str:
        if self.tool_lasso_keep.isChecked():
            return "lasso_keep"
        if self.tool_lasso_remove.isChecked():
            return "lasso_remove"
        if self.tool_brush_keep.isChecked():
            return "brush_keep"
        return "brush_remove"

    def get_matting_brush_size(self) -> int:
        return self.brush_size_spin.value()

    def _on_matting_edit_toggled(self, checked: bool) -> None:
        if self._block_signals:
            return
        self._matting_edit_active = checked
        self.matting_edit_toggled.emit(checked)

    def _on_matting_tool_changed(self) -> None:
        if self._block_signals:
            return
        self.matting_tool_changed.emit(self.get_matting_tool())

    def _set_matting_edit_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.chk_matting_edit,
            self.tool_brush_remove,
            self.tool_brush_keep,
            self.tool_lasso_remove,
            self.tool_lasso_keep,
            self.brush_size_spin,
            self.btn_reset_mask,
            self.matting_edit_hint,
        ):
            widget.setEnabled(enabled)
        if not enabled:
            self._block_signals = True
            self.chk_matting_edit.setChecked(False)
            self._matting_edit_active = False
            self._block_signals = False

    def _on_preview_toggled(self, checked: bool) -> None:
        if self._block_signals:
            return
        self._preview_active = checked
        self._set_matting_edit_controls_enabled(checked)
        self.matting_preview_toggled.emit(checked)
        if checked:
            self._emit_matting_preview_changed()
        elif self._matting_edit_active:
            self._block_signals = True
            self.chk_matting_edit.setChecked(False)
            self._matting_edit_active = False
            self._block_signals = False
            self.matting_edit_toggled.emit(False)

    def _on_matting_preview_changed(self) -> None:
        if self._block_signals:
            return
        self.tolerance_label.setText(str(self.tolerance_slider.value()))
        if self._preview_active:
            self._emit_matting_preview_changed()

    def _emit_matting_preview_changed(self) -> None:
        tolerance, mode, edge_feather = self.get_matting_preview_params()
        self.matting_preview_changed.emit(tolerance, mode, edge_feather)

    def update_bounds_fields(self, region: Region) -> None:
        self._block_signals = True
        self.x_spin.setValue(region.bounds.x)
        self.y_spin.setValue(region.bounds.y)
        self.w_spin.setValue(region.bounds.w)
        self.h_spin.setValue(region.bounds.h)
        self._block_signals = False
        self.refresh_region_row(region)

    def _emit_change(self) -> None:
        if self._block_signals or not self._current_id:
            return
        self.region_changed.emit(self._current_id)

    def _on_delete(self) -> None:
        ids = self.selected_region_ids()
        if ids:
            self.region_delete_requested.emit(ids[0])

    def _find(self, region_id: str) -> Region | None:
        for region in self._regions:
            if region.id == region_id:
                return region
        return None

    def _set_detail_enabled(self, enabled: bool, *, multi_select: bool = False) -> None:
        editable = enabled and not multi_select
        self.name_edit.setEnabled(editable)
        self.subfolder_edit.setEnabled(editable)
        self.tags_edit.setEnabled(editable)
        self.x_spin.setEnabled(editable)
        self.y_spin.setEnabled(editable)
        self.w_spin.setEnabled(editable)
        self.h_spin.setEnabled(editable)
        self.trim_combo.setEnabled(editable)
        self.padding_spin.setEnabled(editable)
        self.matting_combo.setEnabled(editable)
        self.chk_matting_preview.setEnabled(editable)
        self.tolerance_slider.setEnabled(editable)
        self.matting_mode_combo.setEnabled(editable)
        self.edge_feather_spin.setEnabled(editable)
        self.btn_apply_matting.setEnabled(editable)
        self._set_matting_edit_controls_enabled(editable and self._preview_active)
        if not enabled:
            self._block_signals = True
            self.chk_matting_preview.setChecked(False)
            self._preview_active = False
            self.chk_matting_edit.setChecked(False)
            self._matting_edit_active = False
            self._block_signals = False
            self._set_matting_edit_controls_enabled(False)
            self.preview_thumb.set_preview_pixmap(None)
            self.preview_info.setText("选中区域后开启预览")
        self.delete_btn.setEnabled(enabled)
