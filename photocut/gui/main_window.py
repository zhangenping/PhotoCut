from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QImage, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QLineEdit,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QToolBar,
)
from photocut.core.detector import (
    DetectionConfig,
    apply_reference_detection,
    apply_smart_regions,
    detect_from_reference,
    detect_icon_regions,
)
from photocut.core.exporter import export_project
from photocut.core.importer import create_project, load_image, verify_source_hash
from photocut.core.mask_storage import (
    delete_matting_mask,
    load_matting_mask,
    matting_mask_rel_path,
    save_matting_mask,
)
from photocut.core.matting import apply_removal_mask, preview_matting
from photocut.core.region_duplicate import duplicate_regions
from photocut.core.validator import validate_output
from photocut.gui.canvas import ImageCanvas
from photocut.gui.matting_preview import checkerboard_preview, removal_mask_to_qimage
from photocut.gui.region_panel import RegionPanel
from photocut.gui.undo_stack import (
    EditSnapshot,
    UndoStack,
    clone_meta,
    clone_regions,
    clone_session_masks,
)
from photocut.models.project import Bounds, Project, Region


class MainWindow(QMainWindow):
    def __init__(self, project_dir: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("PhotoCut")
        self.resize(1280, 800)

        self._project: Project | None = None
        self._project_dir: Path | None = None
        self._dirty = False
        self._source_image = None
        self._session_masks: dict[str, object] = {}
        self._session_mask_manual: set[str] = set()
        self._undo_stack = UndoStack()
        self._undo_restoring = False
        self._syncing_selection = False
        self._canvas_view_mode = "operation"
        self._operation_qimage: QImage | None = None
        self._repaired_bg_qimage: QImage | None = None
        self.canvas = ImageCanvas()
        self.panel = RegionPanel()

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.addWidget(self.canvas)
        self.main_splitter.addWidget(self.panel)
        self.main_splitter.setStretchFactor(0, 4)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([960, 320])
        self.setCentralWidget(self.main_splitter)

        self._cursor_label = QLabel("x: -, y: -")
        status = QStatusBar()
        status.addWidget(self._cursor_label)
        status.addPermanentWidget(
            QLabel("Ctrl+E 导出 | Delete 删除 | F2 重命名 | Ctrl+1 操作图 Ctrl+2 导出背景")
        )
        self.setStatusBar(status)

        self._build_menus()
        self._build_toolbar()
        self._connect_signals()

        if project_dir:
            self.open_project(project_dir)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("文件(&F)")

        self.act_new = QAction("新建工程(&N)...", self)
        self.act_open = QAction("打开工程(&O)...", self)
        self.act_save = QAction("保存(&S)", self)
        self.act_export = QAction("导出(&E)...", self)
        self.act_validate = QAction("校验输出(&V)", self)
        self.act_open_folder = QAction("打开工程文件夹(&P)", self)

        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_new.setShortcut(QKeySequence.StandardKey.New)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))

        file_menu.addAction(self.act_new)
        file_menu.addAction(self.act_open)
        file_menu.addAction(self.act_save)
        file_menu.addSeparator()
        file_menu.addAction(self.act_export)
        file_menu.addAction(self.act_validate)
        file_menu.addAction(self.act_open_folder)
        file_menu.addSeparator()
        self.act_quit = QAction("退出(&Q)", self)
        self.act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        file_menu.addAction(self.act_quit)

        edit_menu = self.menuBar().addMenu("编辑(&E)")
        self.act_undo = QAction("撤销(&U)", self)
        self.act_redo = QAction("重做(&R)", self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.act_undo.setEnabled(False)
        self.act_redo.setEnabled(False)
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()

        self.act_delete = QAction("删除选区(&D)", self)
        self.act_delete.setShortcut(QKeySequence.StandardKey.Delete)
        self.act_delete.setToolTip("删除当前选中的一个或多个区域")
        edit_menu.addAction(self.act_delete)

        self.act_rename = QAction("重命名(&N)", self)
        self.act_rename.setShortcut(QKeySequence("F2"))
        self.act_rename.setToolTip("编辑当前选中区域的名称")
        edit_menu.addAction(self.act_rename)
        edit_menu.addSeparator()

        self.act_duplicate = QAction("复制选区", self)
        self.act_duplicate.setShortcut(QKeySequence("Shift+D"))
        self.act_duplicate.setToolTip("复制当前选中的一个或多个区域（轻微偏移）")
        edit_menu.addAction(self.act_duplicate)

        duplicate_align_menu = edit_menu.addMenu("对齐复制选区 (Ctrl+Shift+方向键)")
        self.act_duplicate_up = QAction("向上对齐复制", self)
        self.act_duplicate_down = QAction("向下对齐复制", self)
        self.act_duplicate_left = QAction("向左对齐复制", self)
        self.act_duplicate_right = QAction("向右对齐复制", self)
        for action, shortcut in (
            (self.act_duplicate_up, "Ctrl+Shift+Up"),
            (self.act_duplicate_down, "Ctrl+Shift+Down"),
            (self.act_duplicate_left, "Ctrl+Shift+Left"),
            (self.act_duplicate_right, "Ctrl+Shift+Right"),
        ):
            action.setShortcut(QKeySequence(shortcut))
            duplicate_align_menu.addAction(action)

        self.act_duplicate.triggered.connect(lambda: self._duplicate_selection(None))
        self.act_duplicate_up.triggered.connect(lambda: self._duplicate_selection("up"))
        self.act_duplicate_down.triggered.connect(lambda: self._duplicate_selection("down"))
        self.act_duplicate_left.triggered.connect(lambda: self._duplicate_selection("left"))
        self.act_duplicate_right.triggered.connect(lambda: self._duplicate_selection("right"))

        view_menu = self.menuBar().addMenu("视图(&V)")
        self.act_zoom_in = QAction("放大", self)
        self.act_zoom_out = QAction("缩小", self)
        self.act_fit = QAction("适应窗口", self)
        self.act_draw = QAction("新建框选", self)
        self.act_draw.setCheckable(True)
        self.act_draw.setChecked(True)
        self.act_draw.setToolTip("开启后可在空白处拖拽创建新选区")

        self.act_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.act_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)

        view_menu.addAction(self.act_draw)
        view_menu.addSeparator()
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addAction(self.act_fit)
        view_menu.addSeparator()

        display_menu = view_menu.addMenu("画布显示")
        self._view_display_group = QActionGroup(self)
        self.act_view_operation = QAction("操作图（截屏原图）", self)
        self.act_view_operation.setCheckable(True)
        self.act_view_operation.setChecked(True)
        self.act_view_operation.setToolTip("显示当前截屏原图，用于框选与编辑")
        self.act_view_repaired_bg = QAction("导出主界面背景", self)
        self.act_view_repaired_bg.setCheckable(True)
        self.act_view_repaired_bg.setToolTip("显示已导出的主界面修复背景（需先导出）")
        self._view_display_group.addAction(self.act_view_operation)
        self._view_display_group.addAction(self.act_view_repaired_bg)
        display_menu.addAction(self.act_view_operation)
        display_menu.addAction(self.act_view_repaired_bg)
        self.act_view_operation.setShortcut(QKeySequence("Ctrl+1"))
        self.act_view_repaired_bg.setShortcut(QKeySequence("Ctrl+2"))

        tools_menu = self.menuBar().addMenu("工具(&T)")
        self.act_smart = QAction("样本智能分析", self)
        self.act_smart.setToolTip("先选中一个准确选区作为样本，再分析其余相似切图")
        tools_menu.addAction(self.act_smart)
        self.act_beautify_bg = QAction("AI 美化主界面背景", self)
        self.act_beautify_bg.setToolTip(
            "按当前选区重新生成修复背景，并应用 AI 美化（无需重新导出全部 icon）"
        )
        tools_menu.addAction(self.act_beautify_bg)

        self.act_new.triggered.connect(self.new_project)
        self.act_open.triggered.connect(self.open_project_dialog)
        self.act_save.triggered.connect(self.save_project)
        self.act_export.triggered.connect(self.export_assets)
        self.act_validate.triggered.connect(self.validate_assets)
        self.act_open_folder.triggered.connect(self.open_project_folder)
        self.act_quit.triggered.connect(self.close)
        self.act_undo.triggered.connect(self.undo)
        self.act_redo.triggered.connect(self.redo)
        self.act_delete.triggered.connect(self._delete_selected_regions)
        self.act_rename.triggered.connect(self._rename_selected_region)
        self.addAction(self.act_delete)
        self.addAction(self.act_rename)
        self.addAction(self.act_export)
        self.act_smart.triggered.connect(lambda: self.run_smart_detect())
        self.act_beautify_bg.triggered.connect(self.beautify_repaired_background)
        self.act_zoom_in.triggered.connect(self.canvas.zoom_in)
        self.act_zoom_out.triggered.connect(self.canvas.zoom_out)
        self.act_fit.triggered.connect(self.canvas.fit_in_view)
        self.act_draw.toggled.connect(self.canvas.set_draw_mode)
        self.act_view_operation.triggered.connect(lambda: self._set_canvas_view_mode("operation"))
        self.act_view_repaired_bg.triggered.connect(lambda: self._set_canvas_view_mode("repaired_bg"))

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("工具")
        self.addToolBar(toolbar)

        toolbar.addAction(self.act_smart)
        toolbar.addSeparator()

        self.icon_size_combo = QComboBox()
        self.icon_size_combo.setToolTip("智能切图时对齐的游戏常用尺寸")
        for label, value in (
            ("尺寸: 自动", "auto"),
            ("尺寸: 80×80", "80"),
            ("尺寸: 100×100", "100"),
            ("尺寸: 128×128", "128"),
        ):
            self.icon_size_combo.addItem(label, value)
        self.icon_size_combo.currentIndexChanged.connect(self._on_icon_size_changed)
        toolbar.addWidget(self.icon_size_combo)

        self.chk_repair_bg = QCheckBox("导出时修复主界面背景")
        self.chk_repair_bg.setToolTip(
            "切出 icon 后，在原截屏上智能填补空缺，生成无入口按钮的完整背景图"
        )
        self.chk_repair_bg.stateChanged.connect(self._on_repair_bg_toggled)
        toolbar.addWidget(self.chk_repair_bg)

        self.repair_mask_combo = QComboBox()
        self.repair_mask_combo.setToolTip(
            "整块选区：去掉 icon+文字（推荐）；icon 轮廓：仅去 AI 识别的主体，会残留文字"
        )
        for label, value in (
            ("修复蒙版: 整块选区", "bounds"),
            ("修复蒙版: icon 轮廓", "alpha"),
        ):
            self.repair_mask_combo.addItem(label, value)
        self.repair_mask_combo.currentIndexChanged.connect(self._on_repair_mask_changed)
        toolbar.addWidget(self.repair_mask_combo)

        self.inpaint_combo = QComboBox()
        self.inpaint_combo.setToolTip(
            "背景修复算法：混合=OpenCV+LaMa；LaMa 需 pip install simple-lama-inpainting"
        )
        for label, value in (
            ("修复: 混合(推荐)", "hybrid"),
            ("修复: OpenCV", "opencv"),
            ("修复: LaMa", "lama"),
        ):
            self.inpaint_combo.addItem(label, value)
        self.inpaint_combo.currentIndexChanged.connect(self._on_inpaint_method_changed)
        toolbar.addWidget(self.inpaint_combo)

        self.chk_ai_beautify = QCheckBox("AI 美化")
        self.chk_ai_beautify.setToolTip(
            "混合/LaMa：仅柔化接缝；OpenCV：色调统一+噪点匹配+可选 LaMa 精修"
        )
        self.chk_ai_beautify.stateChanged.connect(self._on_ai_beautify_toggled)
        toolbar.addWidget(self.chk_ai_beautify)

        toolbar.addSeparator()
        toolbar.addAction(self.act_draw)
        toolbar.addAction(self.act_zoom_in)
        toolbar.addAction(self.act_zoom_out)
        toolbar.addAction(self.act_fit)

    def _connect_signals(self) -> None:
        self.canvas.region_created.connect(self._on_region_created)
        self.canvas.regions_selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.region_updated.connect(self._on_region_updated)
        self.canvas.region_edit_started.connect(self._push_undo_checkpoint)
        self.canvas.cursor_moved.connect(self._on_cursor_moved)

        self.panel.regions_selection_changed.connect(self._on_panel_selection_changed)
        self.panel.region_changed.connect(self._on_region_changed)
        self.panel.region_delete_requested.connect(self._delete_region)
        self.panel.region_enabled_changed.connect(self._on_region_enabled_changed)
        self.panel.smart_detect_requested.connect(self.run_smart_detect)
        self.panel.clear_suggested_requested.connect(self._clear_suggested_regions)
        self.panel.open_project_folder_requested.connect(self.open_project_folder)
        self.panel.matting_preview_toggled.connect(self._on_matting_preview_toggled)
        self.panel.matting_preview_changed.connect(self._on_matting_preview_changed)
        self.panel.matting_apply_requested.connect(self._on_matting_apply_requested)
        self.panel.matting_edit_toggled.connect(self._on_matting_edit_toggled)
        self.panel.matting_tool_changed.connect(self._on_matting_tool_changed)
        self.panel.matting_brush_size_changed.connect(self._on_matting_brush_size_changed)
        self.panel.matting_mask_reset_requested.connect(self._on_matting_mask_reset)
        self.canvas.matting_mask_edited.connect(self._on_matting_mask_edited)
        self.canvas.matting_mask_edit_started.connect(self._push_undo_checkpoint)

    def _on_canvas_selection_changed(self, region_ids: list) -> None:
        if self._syncing_selection:
            return
        self._syncing_selection = True
        try:
            primary = region_ids[0] if region_ids else None
            self.panel.set_selection(region_ids, primary=primary, emit_signal=False)
            if primary and self.panel.is_matting_preview_active():
                self._refresh_matting_preview()
            elif not region_ids:
                self.canvas.clear_matting_overlay()
                self.panel.set_matting_preview_result(None, "选中区域后开启预览")
        finally:
            self._syncing_selection = False

    def _on_panel_selection_changed(self, region_ids: list) -> None:
        if self._syncing_selection:
            return
        self._syncing_selection = True
        try:
            primary = region_ids[0] if region_ids else None
            self.canvas.set_selection(region_ids, primary=primary, emit_signal=False)
            if primary and self.panel.is_matting_preview_active():
                self._refresh_matting_preview()
            elif not region_ids:
                self.canvas.clear_matting_overlay()
                self.panel.set_matting_preview_result(None, "选中区域后开启预览")
        finally:
            self._syncing_selection = False

    def _capture_snapshot(self) -> EditSnapshot:
        assert self._project is not None
        return EditSnapshot(
            regions=clone_regions(self._project.regions),
            meta=clone_meta(self._project.meta),
            session_masks=clone_session_masks(self._session_masks),
            session_mask_manual=set(self._session_mask_manual),
            selected_id=self.panel._current_id or self.canvas.selected_region_id,
        )

    def _push_undo_checkpoint(self) -> None:
        if self._undo_restoring or not self._project:
            return
        self._undo_stack.push(self._capture_snapshot())
        self._update_undo_actions()

    def _update_undo_actions(self) -> None:
        self.act_undo.setEnabled(self._undo_stack.can_undo())
        self.act_redo.setEnabled(self._undo_stack.can_redo())

    def _restore_snapshot(self, snapshot: EditSnapshot) -> None:
        if not self._project:
            return
        self._undo_restoring = True
        try:
            self._project.regions = clone_regions(snapshot.regions)
            self._project.meta = clone_meta(snapshot.meta)
            self._session_masks = clone_session_masks(snapshot.session_masks)
            self._session_mask_manual = set(snapshot.session_mask_manual)
            self._sync_toolbar_from_meta()
            self._refresh_regions(select_id=snapshot.selected_id)
            self.canvas.clear_matting_overlay()
            self.canvas.configure_matting_edit(active=False, bounds=None, mask=None)
            if self.panel.is_matting_preview_active() and snapshot.selected_id:
                self._refresh_matting_preview()
            else:
                self.panel.set_matting_preview_result(None, "选中区域后开启预览")
        finally:
            self._undo_restoring = False

    def _sync_toolbar_from_meta(self) -> None:
        if not self._project:
            return
        self.icon_size_combo.blockSignals(True)
        self.chk_repair_bg.blockSignals(True)
        self.repair_mask_combo.blockSignals(True)
        self.inpaint_combo.blockSignals(True)
        self.chk_ai_beautify.blockSignals(True)
        self.chk_repair_bg.setChecked(self._project.meta.repair_background)
        idx = self.repair_mask_combo.findData(self._project.meta.repair_mask_mode)
        self.repair_mask_combo.setCurrentIndex(max(0, idx))
        inpaint_idx = self.inpaint_combo.findData(self._project.meta.inpaint_method)
        self.inpaint_combo.setCurrentIndex(max(0, inpaint_idx))
        self.chk_ai_beautify.setChecked(self._project.meta.ai_beautify)
        size_idx = self.icon_size_combo.findData(self._project.meta.icon_size_mode)
        self.icon_size_combo.setCurrentIndex(max(0, size_idx))
        self.icon_size_combo.blockSignals(False)
        self.chk_repair_bg.blockSignals(False)
        self.repair_mask_combo.blockSignals(False)
        self.inpaint_combo.blockSignals(False)
        self.chk_ai_beautify.blockSignals(False)

    def _region_shortcuts_enabled(self) -> bool:
        focus = QApplication.focusWidget()
        if focus is None:
            return True
        if isinstance(focus, QLineEdit):
            return False
        if isinstance(focus, (QAbstractSpinBox, QComboBox)):
            return False
        return True

    def _delete_selected_regions(self) -> None:
        if not self._project or not self._region_shortcuts_enabled():
            return
        ids = self.canvas.selected_region_ids()
        if not ids:
            return
        self._delete_region(ids[0])

    def _rename_selected_region(self) -> None:
        if not self._project or not self._region_shortcuts_enabled():
            return
        if not self.canvas.selected_region_ids():
            return
        self.panel.begin_rename()

    def undo(self) -> None:
        if not self._project or not self._undo_stack.can_undo():
            return
        snapshot = self._undo_stack.undo(self._capture_snapshot())
        if snapshot is None:
            return
        self._restore_snapshot(snapshot)
        self._mark_dirty()
        self._update_undo_actions()
        self.statusBar().showMessage("已撤销", 2000)

    def redo(self) -> None:
        if not self._project or not self._undo_stack.can_redo():
            return
        snapshot = self._undo_stack.redo(self._capture_snapshot())
        if snapshot is None:
            return
        self._restore_snapshot(snapshot)
        self._mark_dirty()
        self._update_undo_actions()
        self.statusBar().showMessage("已重做", 2000)

    def open_project_folder(self) -> None:
        if not self._project_dir or not self._project_dir.is_dir():
            QMessageBox.information(self, "提示", "请先打开工程。")
            return
        path = str(self._project_dir.resolve())
        try:
            if sys.platform == "win32":
                os.startfile(path)  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.run(["open", path], check=False)
            else:
                subprocess.run(["xdg-open", path], check=False)
        except OSError as exc:
            QMessageBox.warning(self, "无法打开文件夹", str(exc))

    def _duplicate_selection(self, direction: str | None) -> None:
        if not self._project or self._source_image is None:
            return
        selected_ids = self.canvas.selected_region_ids()
        if not selected_ids:
            QMessageBox.information(self, "提示", "请先选中要复制的区域。")
            return

        sources = [
            region
            for region_id in selected_ids
            if (region := self._project.get_region(region_id)) is not None
        ]
        if not sources:
            return

        img_w, img_h = self._source_image.size
        module = self._project.meta.module or "common"
        self._push_undo_checkpoint()

        result = duplicate_regions(
            sources,
            direction=direction,  # type: ignore[arg-type]
            all_regions=self._project.regions,
            img_w=img_w,
            img_h=img_h,
            module=module,
            replace_at_target=direction is not None,
        )
        removed_ids = {region.id for region in result.removed}
        if removed_ids:
            self._project.regions = [
                region for region in self._project.regions if region.id not in removed_ids
            ]
            for region in result.removed:
                self._session_masks.pop(region.id, None)
                self._session_mask_manual.discard(region.id)

        clones = result.clones
        for source, clone in zip(sources, clones):
            self._copy_region_matting_mask(source, clone)

        self._project.regions.extend(clones)
        new_ids = [clone.id for clone in clones]
        self._mark_dirty()
        self._refresh_regions(select_id=new_ids[0])
        self._syncing_selection = True
        try:
            self.canvas.set_selection(new_ids, primary=new_ids[0], emit_signal=False)
            self.panel.set_selection(new_ids, primary=new_ids[0], emit_signal=False)
        finally:
            self._syncing_selection = False

        if direction is None:
            message = f"已复制 {len(clones)} 个选区"
        else:
            labels = {"up": "上", "down": "下", "left": "左", "right": "右"}
            replaced_note = f"，替换 {len(result.removed)} 个" if result.removed else ""
            message = (
                f"已向{labels.get(direction, direction)}对齐复制 {len(clones)} 个选区{replaced_note}"
            )
        self.statusBar().showMessage(message, 3000)

    def _copy_region_matting_mask(self, source: Region, target: Region) -> None:
        if not self._project_dir:
            return

        mask = None
        if source.id in self._session_masks:
            mask = self._session_masks[source.id]
        elif source.matting_mask_path:
            mask_path = self._project_dir / source.matting_mask_path.replace("\\", "/")
            mask = load_matting_mask(mask_path, (source.bounds.w, source.bounds.h))

        rel_path = matting_mask_rel_path(target.id)
        mask_file = self._project_dir / rel_path
        if mask is None:
            if mask_file.is_file():
                delete_matting_mask(mask_file)
            target.matting_mask_path = ""
            target.matting_mask_manual = False
            return

        save_matting_mask(mask_file, mask)
        target.matting_mask_path = rel_path
        target.matting_mask_manual = (
            source.matting_mask_manual or source.id in self._session_mask_manual
        )

    def _on_cursor_moved(self, x: int, y: int) -> None:
        self._cursor_label.setText(f"x: {x}, y: {y}")

    def new_project(self) -> None:
        source, _ = QFileDialog.getOpenFileName(
            self,
            "选择截屏图片",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not source:
            return

        out_dir = QFileDialog.getExistingDirectory(self, "选择工程目录")
        if not out_dir:
            return

        self._project = create_project(Path(source), Path(out_dir))
        self._project_dir = Path(out_dir)
        self._project.meta.repair_background = True
        self._load_project_into_ui()

    def open_project_dialog(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "打开工程目录")
        if out_dir:
            self.open_project(Path(out_dir))

    def open_project(self, project_dir: Path) -> None:
        try:
            project = Project.load(project_dir)
            source_path = project.resolve_source_path()
            if not verify_source_hash(project, source_path):
                QMessageBox.warning(
                    self,
                    "源图已变更",
                    "截屏文件与工程记录 hash 不一致，请确认是否替换了源图。",
                )
        except (FileNotFoundError, OSError, ValueError) as exc:
            QMessageBox.critical(self, "打开失败", str(exc))
            return

        self._project = project
        self._project_dir = Path(project_dir)
        self._load_project_into_ui()

    def _load_project_into_ui(self) -> None:
        if not self._project or not self._project_dir:
            return

        source_path = self._project.resolve_source_path()
        pil_image = load_image(source_path)
        self._source_image = pil_image
        qimage = QImage(
            pil_image.tobytes("raw", "RGBA"),
            pil_image.size[0],
            pil_image.size[1],
            QImage.Format.Format_RGBA8888,
        )
        self.canvas.set_image(qimage)
        img_w, img_h = pil_image.size
        self.panel.set_image_size(img_w, img_h)
        self.canvas.set_regions(self._project.regions)
        self.panel.set_regions(self._project.regions)
        self._sync_toolbar_from_meta()
        self._dirty = False
        self._update_title()
        self._undo_stack.clear()
        self._update_undo_actions()
        self._session_masks.clear()
        self._session_mask_manual.clear()
        self.canvas.clear_matting_overlay()
        self.canvas.configure_matting_edit(active=False, bounds=None, mask=None)
        self.panel.set_matting_preview_result(None, "选中区域后开启预览")
        self.panel.set_project_folder_enabled(True)
        self.act_open_folder.setEnabled(True)
        self._operation_qimage = qimage.copy()
        self._refresh_repaired_background_cache()
        self._canvas_view_mode = "operation"
        self.act_view_operation.setChecked(True)
        self.act_view_repaired_bg.setChecked(False)

    def _find_exported_background_path(self) -> Path | None:
        if not self._project_dir:
            return None
        out_dir = self._project_dir / "output"
        manifest_path = out_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            background = manifest.get("background")
            if isinstance(background, dict) and background.get("file"):
                path = out_dir / str(background["file"]).replace("\\", "/")
                if path.is_file():
                    return path
        module = (self._project.meta.module if self._project else None) or "common"
        fallback = out_dir / module / f"{module}_bg_repaired.png"
        if fallback.is_file():
            return fallback
        return None

    def _load_repaired_background_qimage(self) -> QImage | None:
        path = self._find_exported_background_path()
        if not path:
            return None
        try:
            pil_image = load_image(path)
            if pil_image.mode != "RGBA":
                pil_image = pil_image.convert("RGBA")
            return QImage(
                pil_image.tobytes("raw", "RGBA"),
                pil_image.size[0],
                pil_image.size[1],
                QImage.Format.Format_RGBA8888,
            ).copy()
        except (OSError, ValueError):
            return None

    def _refresh_repaired_background_cache(self) -> None:
        self._repaired_bg_qimage = self._load_repaired_background_qimage()

    def _set_canvas_view_mode(self, mode: str) -> None:
        if mode not in ("operation", "repaired_bg"):
            return
        if mode == "repaired_bg":
            self._refresh_repaired_background_cache()
            if self._repaired_bg_qimage is None:
                self.act_view_operation.setChecked(True)
                self.act_view_repaired_bg.setChecked(False)
                self.statusBar().showMessage(
                    "尚未导出主界面背景，请先点击「文件 → 导出」",
                    4000,
                )
                return
            self.canvas.replace_base_image(self._repaired_bg_qimage)
            self.canvas.set_region_borders_visible(False)
            self.canvas.clear_matting_overlay()
            self.canvas.configure_matting_edit(active=False, bounds=None, mask=None)
            if self.act_draw.isChecked():
                self.act_draw.setChecked(False)
                self.canvas.set_draw_mode(False)
        else:
            self.canvas.set_region_borders_visible(True)
            if self._operation_qimage is not None:
                self.canvas.replace_base_image(self._operation_qimage)
            if self.panel.is_matting_preview_active() and self.panel._current_id:
                self._refresh_matting_preview()

        self._canvas_view_mode = mode
        self.act_view_operation.setChecked(mode == "operation")
        self.act_view_repaired_bg.setChecked(mode == "repaired_bg")
        label = "操作图（截屏原图）" if mode == "operation" else "导出主界面背景"
        self.statusBar().showMessage(f"画布显示：{label}", 3000)

    def _on_matting_preview_toggled(self, enabled: bool) -> None:
        if not enabled:
            self.canvas.configure_matting_edit(active=False, bounds=None, mask=None)
            self.canvas.clear_matting_overlay()
            self.panel.set_matting_preview_result(None, "预览已关闭")
            return
        self._refresh_matting_preview()

    def _on_matting_preview_changed(self, tolerance: int, mode: str, edge_feather: int) -> None:
        if self.panel.is_matting_preview_active():
            self._refresh_matting_preview(
                tolerance=tolerance,
                mode=mode,
                edge_feather=edge_feather,
            )

    def _on_matting_edit_toggled(self, enabled: bool) -> None:
        if enabled:
            self.act_draw.setChecked(False)
            self.canvas.set_draw_mode(False)
            self.canvas.setFocus()
        if self.panel.is_matting_preview_active():
            self._sync_matting_edit_mode()

    def _on_matting_tool_changed(self, tool: str) -> None:
        if self.panel.is_matting_edit_active():
            self._sync_matting_edit_mode(tool=tool)

    def _on_matting_brush_size_changed(self, size: int) -> None:
        if self.panel.is_matting_edit_active():
            self._sync_matting_edit_mode(brush_size=size)

    def _on_matting_mask_edited(self) -> None:
        if not self.panel._current_id:
            return
        mask = self.canvas.get_matting_mask()
        if mask is None:
            return
        region_id = self.panel._current_id
        self._session_masks[region_id] = mask
        self._session_mask_manual.add(region_id)
        self._update_matting_preview_display(region_id, mask)
        self._mark_dirty()

    def _on_matting_mask_reset(self) -> None:
        if not self._project or not self.panel._current_id or not self._project_dir:
            return
        region = self._project.get_region(self.panel._current_id)
        if not region:
            return
        self._push_undo_checkpoint()
        region_id = region.id
        self._session_masks.pop(region_id, None)
        self._session_mask_manual.discard(region_id)
        region.matting_mask_manual = False
        region.matting_mask_path = ""
        if region_id:
            delete_matting_mask(self._project_dir / matting_mask_rel_path(region_id))
        self._refresh_matting_preview(force_auto=True)
        self._mark_dirty()
        self.statusBar().showMessage("已重置为自动蒙版", 3000)

    def _on_matting_apply_requested(self) -> None:
        if not self._project or not self.panel._current_id or not self._project_dir:
            return
        region = self._project.get_region(self.panel._current_id)
        if not region:
            return
        self.panel.apply_to_region(region)
        self._persist_region_matting_mask(region)
        self._mark_dirty()
        manual_note = "，含手动蒙版" if region.matting_mask_manual else ""
        self.statusBar().showMessage(
            f"已应用去背设置：容差 {region.export.tolerance}，"
            f"模式 {region.export.matting_mode}{manual_note}",
            4000,
        )

    def _persist_region_matting_mask(self, region: Region) -> None:
        if not self._project_dir:
            return
        if not (region.matting_mask_manual or region.id in self._session_mask_manual):
            return
        mask = self.canvas.get_matting_mask()
        if mask is None and region.id in self._session_masks:
            mask = self._session_masks[region.id]
        if mask is None:
            return
        if region.id == self.panel._current_id:
            self._session_masks.pop(region.id, None)
            self._session_mask_manual.discard(region.id)
        rel_path = matting_mask_rel_path(region.id)
        save_matting_mask(self._project_dir / rel_path, mask)
        region.matting_mask_path = rel_path
        region.matting_mask_manual = True

    def _persist_session_matting_masks(self) -> None:
        if not self._project or not self._project_dir:
            return
        current_id = self.panel._current_id
        if current_id:
            mask = self.canvas.get_matting_mask()
            if mask is not None and current_id in self._session_mask_manual:
                self._session_masks[current_id] = mask
        for region_id in list(self._session_mask_manual):
            region = self._project.get_region(region_id)
            mask = self._session_masks.get(region_id)
            if region and mask is not None:
                rel_path = matting_mask_rel_path(region.id)
                save_matting_mask(self._project_dir / rel_path, mask)
                region.matting_mask_path = rel_path
                region.matting_mask_manual = True
        self._session_masks.clear()
        self._session_mask_manual.clear()

    def _resolve_matting_mask(self, region: Region, auto_mask, crop_size: tuple[int, int]):
        import numpy as np

        width, height = crop_size
        if region.id in self._session_masks:
            session = self._session_masks[region.id]
            if session.shape[:2] == (height, width):
                return session.copy()

        if region.matting_mask_manual and region.matting_mask_path and self._project_dir:
            loaded = load_matting_mask(
                self._project_dir / region.matting_mask_path.replace("\\", "/"),
                (width, height),
            )
            if loaded is not None:
                return loaded

        return auto_mask.copy()

    def _is_manual_matting_mask(self, region: Region) -> bool:
        return region.matting_mask_manual or region.id in self._session_mask_manual

    def _sync_matting_edit_mode(
        self,
        *,
        tool: str | None = None,
        brush_size: int | None = None,
        bounds=None,
        mask=None,
    ) -> None:
        if not self._project or not self.panel._current_id:
            self.canvas.configure_matting_edit(active=False, bounds=None, mask=None)
            return
        region = self._project.get_region(self.panel._current_id)
        if not region:
            return
        if bounds is None:
            bounds = region.bounds
        if mask is None:
            mask = self.canvas.get_matting_mask()
        if mask is None:
            return
        active = (
            self.panel.is_matting_preview_active()
            and self.panel.is_matting_edit_active()
            and region.export.matting != "none"
        )
        self.canvas.configure_matting_edit(
            active=active,
            tool=tool or self.panel.get_matting_tool(),
            brush_size=brush_size or self.panel.get_matting_brush_size(),
            bounds=bounds,
            mask=mask,
        )

    def _update_matting_preview_display(self, region_id: str, mask) -> None:
        if not self._project or self._source_image is None:
            return
        region = self._project.get_region(region_id)
        if not region:
            return
        from photocut.core.cropper import crop_region

        crop = crop_region(self._source_image, region.bounds)
        tolerance, mode, edge_feather = self.panel.get_matting_preview_params()
        result = apply_removal_mask(
            crop,
            mask,
            edge_feather=edge_feather,
        )
        overlay = removal_mask_to_qimage(mask)
        self.canvas.set_matting_overlay(region.bounds, overlay)
        thumb = checkerboard_preview(result)
        manual = self._is_manual_matting_mask(region)
        info = (
            f"将消除 {float(mask.mean()):.0%} 像素\n"
            f"容差 {tolerance} · 模式 {'本地混合' if mode == 'hybrid' else '仅边框'}"
            f" · 平滑 {edge_feather}px"
        )
        if manual:
            info += "\n（手动蒙版，记得点「应用」保存）"
        self.panel.set_matting_preview_result(thumb, info)
        self._sync_matting_edit_mode(bounds=region.bounds, mask=mask)

    def _invalidate_region_matting_mask(self, region: Region) -> None:
        region_id = region.id
        self._session_masks.pop(region_id, None)
        self._session_mask_manual.discard(region_id)
        region.matting_mask_manual = False
        region.matting_mask_path = ""
        if self._project_dir:
            delete_matting_mask(self._project_dir / matting_mask_rel_path(region_id))

    def _refresh_matting_preview(
        self,
        *,
        tolerance: int | None = None,
        mode: str | None = None,
        edge_feather: int | None = None,
        force_auto: bool = False,
    ) -> None:
        if self._canvas_view_mode != "operation":
            return
        if not self._project or not self.panel._current_id or self._source_image is None:
            return
        region = self._project.get_region(self.panel._current_id)
        if not region:
            return
        if region.export.matting == "none":
            self.canvas.configure_matting_edit(active=False, bounds=None, mask=None)
            self.canvas.clear_matting_overlay()
            self.panel.set_matting_preview_result(None, "当前区域设置为「不去背」")
            return

        if tolerance is None or mode is None or edge_feather is None:
            tolerance, mode, edge_feather = self.panel.get_matting_preview_params()

        from photocut.core.cropper import crop_region

        crop = crop_region(self._source_image, region.bounds)
        preview = preview_matting(
            crop,
            tolerance=tolerance,
            mode=mode,
            edge_feather=edge_feather,
        )
        auto_mask = preview.removal_mask

        if force_auto or not self._is_manual_matting_mask(region):
            mask = auto_mask.copy()
            result = preview.result
        else:
            mask = self._resolve_matting_mask(region, auto_mask, crop.size)
            result = apply_removal_mask(
                crop,
                mask,
                background_rgb=preview.local_background,
                tolerance=tolerance,
                edge_feather=edge_feather,
            )

        overlay = removal_mask_to_qimage(mask)
        self.canvas.set_matting_overlay(region.bounds, overlay)

        thumb = checkerboard_preview(result)
        bg = preview.local_background
        manual = self._is_manual_matting_mask(region)
        alpha = np.array(result)[..., 3]
        removed_ratio = float((alpha < 128).mean()) if alpha.size else 0.0
        info = (
            f"将消除 {removed_ratio:.0%} 像素\n"
            f"本格背景色 RGB{bg}\n"
            f"容差 {tolerance} · 模式 {'本地混合' if mode == 'hybrid' else '仅边框'}"
            f" · 平滑 {edge_feather}px"
        )
        if manual:
            info += "\n（手动蒙版）"
        self.panel.set_matting_preview_result(thumb, info)
        self._sync_matting_edit_mode(bounds=region.bounds, mask=mask)

    def run_smart_detect(self, *, silent: bool = False) -> None:
        if not self._project or not self._project_dir:
            QMessageBox.information(self, "提示", "请先创建或打开工程。")
            return

        reference_id = self.panel._current_id or self.canvas.selected_region_id
        if not reference_id:
            if not silent:
                QMessageBox.information(
                    self,
                    "请先选择样本",
                    "请先在画布上框选并选中 **一个准确的选区** 作为样本，"
                    "再点击「样本智能分析」。\n\n"
                    "系统会按该选区的位置和尺寸，识别其余应切出的 icon。",
                )
            return

        reference = self._project.get_region(reference_id)
        if not reference:
            return

        self.panel.apply_to_region(reference)

        source_path = self._project.resolve_source_path()
        image = load_image(source_path)
        module = self._project.meta.module or "common"
        config = DetectionConfig(size_mode=self._project.meta.icon_size_mode)

        detected = detect_from_reference(image, reference, module=module, config=config)
        self._push_undo_checkpoint()
        self._project.regions = apply_reference_detection(
            self._project.regions,
            reference_id,
            detected,
        )
        self._project.prepare_auto_matting(image)

        if not self._project.meta.repair_background:
            self._project.meta.repair_background = True
            self.chk_repair_bg.setChecked(True)

        self._refresh_regions(select_id=reference_id)
        self._mark_dirty()

        if not silent:
            enabled = len(self._project.active_regions())
            QMessageBox.information(
                self,
                "样本分析完成",
                f"已根据样本「{reference.name}」（{reference.bounds.w}×{reference.bounds.h}）"
                f"识别到 {len(detected)} 个相似选区。\n\n"
                f"当前启用 {enabled} 个，可在右侧列表取消勾选不需要的区域。\n\n"
                "样本选区为蓝色实线；其余为绿色虚线。\n"
                "导出时智能选区将沿用样本背景色自动去背。",
            )
        else:
            self.statusBar().showMessage(
                f"已根据样本识别 {len(detected)} 个选区",
                5000,
            )

    def _clear_suggested_regions(self) -> None:
        if not self._project:
            return
        self._push_undo_checkpoint()
        self._project.regions = [r for r in self._project.regions if not r.suggested]
        self._refresh_regions()
        self._mark_dirty()

    def _refresh_regions(self, *, select_id: str | None = None) -> None:
        if not self._project:
            return
        if select_id is None and self._project.regions:
            remaining = [
                rid
                for rid in self.canvas.selected_region_ids()
                if self._project.get_region(rid)
            ]
            select_id = remaining[0] if remaining else self._project.regions[0].id
        self.canvas.set_regions(self._project.regions, select_id=select_id)
        self.panel.set_regions(self._project.regions, select_id=select_id)

    def _on_region_enabled_changed(self, region_id: str, enabled: bool) -> None:
        if not self._project:
            return
        region = self._project.get_region(region_id)
        if not region:
            return
        self._push_undo_checkpoint()
        region.enabled = enabled
        self.canvas.update_region_item(region)
        self.panel.refresh_region_row(region)
        self._mark_dirty()

    def _on_icon_size_changed(self) -> None:
        if not self._project:
            return
        mode = self.icon_size_combo.currentData()
        if mode in ("auto", "80", "100", "128"):
            self._push_undo_checkpoint()
            self._project.meta.icon_size_mode = mode
            self._mark_dirty()

    def _on_repair_bg_toggled(self) -> None:
        if not self._project:
            return
        self._push_undo_checkpoint()
        self._project.meta.repair_background = self.chk_repair_bg.isChecked()
        self._mark_dirty()

    def _on_repair_mask_changed(self) -> None:
        if not self._project:
            return
        mode = self.repair_mask_combo.currentData()
        if mode in ("bounds", "alpha"):
            self._push_undo_checkpoint()
            self._project.meta.repair_mask_mode = mode
            self._mark_dirty()

    def _sync_repair_settings_from_toolbar(self) -> None:
        """Export 前从工具栏同步修复选项，避免 UI 与 meta 不一致。"""
        if not self._project:
            return
        self._project.meta.repair_background = self.chk_repair_bg.isChecked()
        mode = self.repair_mask_combo.currentData()
        if mode in ("bounds", "alpha"):
            self._project.meta.repair_mask_mode = mode
        method = self.inpaint_combo.currentData()
        if method in ("opencv", "lama", "hybrid"):
            self._project.meta.inpaint_method = method
        self._project.meta.ai_beautify = self.chk_ai_beautify.isChecked()

    def _on_inpaint_method_changed(self) -> None:
        if not self._project:
            return
        method = self.inpaint_combo.currentData()
        if method in ("opencv", "lama", "hybrid"):
            self._push_undo_checkpoint()
            self._project.meta.inpaint_method = method
            self._mark_dirty()

    def _on_ai_beautify_toggled(self) -> None:
        if not self._project:
            return
        self._push_undo_checkpoint()
        self._project.meta.ai_beautify = self.chk_ai_beautify.isChecked()
        self._mark_dirty()

    def _regenerate_repaired_background(self):
        from photocut.core.inpaint import repair_project_background

        if not self._project or self._source_image is None:
            return None
        return repair_project_background(self._project, self._source_image)

    def _save_repaired_background_files(self, repaired, mask) -> Path:
        assert self._project_dir is not None
        out_dir = self._project_dir / "output"
        module = self._project.meta.module or "common"
        bg_dir = out_dir / module
        bg_dir.mkdir(parents=True, exist_ok=True)
        bg_path = bg_dir / f"{module}_bg_repaired.png"
        mask_path = bg_dir / f"{module}_bg_removal_mask.png"
        repaired.save(bg_path, format="PNG")
        mask.save(mask_path, format="PNG")
        return bg_path

    def beautify_repaired_background(self) -> None:
        if not self._project or not self._project_dir:
            QMessageBox.information(self, "提示", "请先创建或打开工程。")
            return
        if not self._project.active_regions():
            QMessageBox.information(self, "提示", "没有可修复的选区，请先框选入口。")
            return
        if not self._project.meta.repair_background:
            self._project.meta.repair_background = True
            self.chk_repair_bg.setChecked(True)

        self._sync_repair_settings_from_toolbar()
        self._project.meta.ai_beautify = True
        self.chk_ai_beautify.setChecked(True)

        self.statusBar().showMessage("正在 AI 美化主界面背景（LaMa 模式可能需数十秒）...")
        try:
            from PySide6.QtWidgets import QApplication

            QApplication.processEvents()
            result = self._regenerate_repaired_background()
            if result is None:
                return
            repaired, mask = result
            bg_path = self._save_repaired_background_files(repaired, mask)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "美化失败", str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(
                self,
                "美化失败",
                f"{exc}\n\n若使用 LaMa，请先安装：pip install simple-lama-inpainting",
            )
            return

        self._refresh_repaired_background_cache()
        if self._canvas_view_mode == "repaired_bg" and self._repaired_bg_qimage is not None:
            self.canvas.replace_base_image(self._repaired_bg_qimage)
        QMessageBox.information(
            self,
            "美化完成",
            f"已生成/更新主界面背景:\n{bg_path}\n\n"
            f"算法: {self._project.meta.inpaint_method}"
            f" · AI美化: {'开' if self._project.meta.ai_beautify else '关'}\n"
            "按 Ctrl+2 可预览背景。",
        )
        self.statusBar().showMessage("主界面背景 AI 美化完成", 5000)
        self._mark_dirty()

    def save_project(self) -> None:
        if not self._project or not self._project_dir:
            QMessageBox.information(self, "提示", "请先创建或打开工程。")
            return
        self._persist_session_matting_masks()
        self._project.save()
        self._dirty = False
        self._update_title()
        self.statusBar().showMessage("工程已保存", 3000)

    def export_assets(self) -> None:
        if not self._project or not self._project_dir:
            QMessageBox.information(self, "提示", "请先创建或打开工程。")
            return
        if self._dirty:
            self.save_project()

        if self._project and self.panel._current_id:
            current = self._project.get_region(self.panel._current_id)
            if current:
                self.panel.apply_to_region(current)
                self._persist_region_matting_mask(current)

        self._persist_session_matting_masks()

        self._sync_repair_settings_from_toolbar()

        out_dir = self._project_dir / "output"
        repair_note = ""
        if self._project.meta.repair_background:
            repair_note = (
                f" · 修复:{self._project.meta.inpaint_method}"
                f" · AI美化:{'开' if self._project.meta.ai_beautify else '关'}"
            )
        self.statusBar().showMessage(f"正在导出（AI 去背可能需数秒）{repair_note}...")
        try:
            from PySide6.QtWidgets import QApplication

            QApplication.processEvents()
            summary = export_project(self._project, out_dir)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return

        warning_text = ""
        if summary.warnings:
            warning_text = "\n\n注意：\n" + "\n".join(f"• {w}" for w in summary.warnings)

        QMessageBox.information(
            self,
            "导出完成",
            f"已导出 {len(summary.results)} 个区域到:\n{out_dir}\n\n"
            f"清单: {summary.manifest_path.name}\n\n"
            "提示：导出 PNG 已自动去背（透明背景）。"
            + (
                f"\n\n已生成修复背景:\n"
                f"{out_dir / self._project.meta.module / (self._project.meta.module + '_bg_repaired.png')}"
                f"\n算法: {self._project.meta.inpaint_method}"
                f" · AI美化: {'开' if self._project.meta.ai_beautify else '关'}"
                if self._project.meta.repair_background
                else ""
            )
            + warning_text,
        )
        self.statusBar().showMessage("导出完成", 5000)
        self._refresh_repaired_background_cache()

    def validate_assets(self) -> None:
        if not self._project_dir:
            QMessageBox.information(self, "提示", "请先打开工程。")
            return
        out_dir = self._project_dir / "output"
        report = validate_output(out_dir, self._project)
        lines: list[str] = []
        for issue in report.warnings:
            lines.append(f"⚠ {issue.message}")
        for issue in report.errors:
            lines.append(f"✗ {issue.message}")
        if not lines:
            lines.append("全部检查通过。")
        QMessageBox.information(self, "校验结果", "\n".join(lines))

    def _on_region_created(self, bounds: Bounds) -> None:
        if not self._project:
            return
        self._push_undo_checkpoint()
        module = self._project.meta.module or "common"
        region = Region.create(bounds, module=module)
        self._project.regions.append(region)
        self._mark_dirty()
        self._refresh_regions(select_id=region.id)

    def _on_region_changed(self, region_id: str) -> None:
        if not self._project:
            return
        region = self._project.get_region(region_id)
        if not region:
            return
        self._push_undo_checkpoint()
        self.panel.apply_to_region(region)
        self.canvas.set_region_bounds(region_id, region.bounds)
        self._mark_dirty()
        self.panel.refresh_region_row(region)
        if self.panel.is_matting_preview_active() and region_id == self.panel._current_id:
            self._refresh_matting_preview()

    def _on_region_updated(self, region_id: str) -> None:
        if not self._project:
            return
        region = self._project.get_region(region_id)
        bounds = self.canvas.get_region_bounds(region_id)
        if not region or bounds is None:
            return
        old = region.bounds
        region.bounds = bounds
        if old.w != bounds.w or old.h != bounds.h:
            self._invalidate_region_matting_mask(region)
        self.panel.update_bounds_fields(region)
        self._mark_dirty()
        if self.panel.is_matting_preview_active() and region_id == self.panel._current_id:
            self._refresh_matting_preview()

    def _delete_region(self, region_id: str) -> None:
        if not self._project:
            return
        ids = set(self.canvas.selected_region_ids())
        if not ids:
            ids = {region_id}
        self._push_undo_checkpoint()
        for rid in ids:
            self._session_masks.pop(rid, None)
            self._session_mask_manual.discard(rid)
            if self._project_dir:
                delete_matting_mask(self._project_dir / matting_mask_rel_path(rid))
        self._project.regions = [r for r in self._project.regions if r.id not in ids]
        self._mark_dirty()
        self._refresh_regions()

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._update_title()

    def _update_title(self) -> None:
        name = self._project_dir.name if self._project_dir else "PhotoCut"
        dirty = " *" if self._dirty else ""
        self.setWindowTitle(f"{name}{dirty} — PhotoCut")

    def closeEvent(self, event) -> None:
        if self._dirty:
            answer = QMessageBox.question(
                self,
                "未保存的更改",
                "是否保存当前工程？",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Save:
                self.save_project()
            elif answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
        event.accept()
