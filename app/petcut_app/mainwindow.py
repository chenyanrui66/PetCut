"""Main window: menus, tool panel, pet list, canvas, preview and status."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL.ImageQt import ImageQt
from PySide6.QtCore import Qt, QSettings, Signal, QStandardPaths, QSize
from PySide6.QtGui import QIcon, QAction, QColor, QImage, QKeySequence, QPen, QPixmap, QPainter, QPainterPath
from PySide6.QtCore import QPoint, QPointF
from PySide6.QtWidgets import (
    QScrollArea, QSizePolicy, QApplication, QInputDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPushButton, QSlider, QSpinBox, QSplitter,
    QTextEdit, QVBoxLayout, QWidget, QToolButton, QCheckBox,
)

from .backend import Backend
from .canvas import Canvas
from .merge import MergeDialog
from .transfer import PETCUT_MIME, copy_rgba, drag_file
from .exporting import DragStager, crop_rgba, default_name, save_current
from .imaging import load_gray, load_rgba, rgba_preview
from .session import ImageState, Pet, Session

log = logging.getLogger(__name__)

PET_COLORS = ["#E5484D", "#3B82F6", "#30A46C", "#F5A623", "#9B59B6",
              "#E91E8C", "#0EA5E9", "#84CC16"]
SELECTED_COLOR = QColor("#FFCF36")


class ToolPanel(QWidget):
    blankClicked = Signal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.blankClicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class BrushSize(QSpinBox):
    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.clearFocus()


class MainWindow(QMainWindow):
    def __init__(self, backend: Backend, session: Session):
        super().__init__()
        self.backend = backend
        self.session = session
        self.selected_pet: int | None = None
        self.refine = False
        self.brush_radius = 16          # image px (32 px display diameter)
        self.tool = "select"
        self.show_points = True
        self.view_mode = "original"
        self._displayed_image = None
        self._outlines = {}
        self._rgba_cache: dict[int, str] = {}   # pet_id -> rgba path (current rev)
        self._rgba_key = None                  # (image_id, revision, refine)
        self._rgba_pending = False
        self.settings = QSettings("PetCut", "Desktop")
        self._fixed_dir = self.settings.value("exportDir", "", type=str)
        self.names = {}
        self._known_ids = set()
        self._batch_dir = None
        self.stager = DragStager()
        self._build_ui()
        self._bind()
        self._update_buttons()

    # -- UI construction ----------------------------------------------------

    def _build_ui(self):
        self.setWindowTitle("PetCut")
        self.resize(1280, 800)

        self.setAcceptDrops(True)
        self.canvas = Canvas()
        self.canvas.setAcceptDrops(False)
        self.canvas.viewport().setAcceptDrops(False)
        self.pet_list = QListWidget()
        self.pet_list.setMinimumHeight(60)
        self.pet_list.setMaximumHeight(170)
        self.status = QLabel("就绪")
        self.statusBar().addPermanentWidget(self.status)

        # tool panel
        panel = ToolPanel()
        panel.blankClicked.connect(self._select_from_blank)
        pv = QVBoxLayout(panel)
        self.tool_buttons: dict[str, QToolButton] = {}
        for name, label in [
            ("select", "选择/拖出 (V)"), ("add_pet", "新增宠物 (A)"),
            ("add_point1", "保留点 + (P)"), ("add_point0", "排除点 − (N)"),
            ("move_point", "移动点 (M)"), ("remove_point", "删除点 (D)"),
            ("brush1", "补回笔 (B)"), ("brush0", "擦除笔 (E)"),
        ]:
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, n=name: self.set_tool(n))
            pv.addWidget(b)
            self.tool_buttons[name] = b

        self.brush_size = BrushSize()
        self.brush_size.setKeyboardTracking(True)
        self.brush_size.setRange(2, 180)
        self.brush_size.setValue(32)
        self.brush_size.valueChanged.connect(self._brush_changed)
        pv.addWidget(QLabel("画笔直径"))
        pv.addWidget(self.brush_size)

        self.undo_btn = QPushButton("撤销 (Ctrl+Z)")
        self.redo_btn = QPushButton("重做 (Ctrl+Y)")
        self.reset_btn = QPushButton("重置当前对象")
        self.undo_btn.clicked.connect(self.session.undo)
        self.redo_btn.clicked.connect(self.session.redo)
        self.reset_btn.clicked.connect(lambda: self._edit("reset_pet", self.selected_pet))
        pv.addWidget(self.undo_btn)
        pv.addWidget(self.redo_btn)
        pv.addWidget(self.reset_btn)

        self.refine_box = QCheckBox("边缘精细化")
        self.refine_box.toggled.connect(self._refine_toggled)
        pv.addWidget(self.refine_box)

        self.export_btn = QPushButton("导出当前 PNG")
        self.export_all_btn = QPushButton("导出全部")
        self.merge_btn = QPushButton("合并导出…")
        self.merge_btn.setToolTip("勾选对象，临时修正并合并为一张透明 PNG")
        self.merge_btn.clicked.connect(self.export_merged)
        self.export_btn.clicked.connect(self.export_current)
        self.export_all_btn.clicked.connect(self.export_all)
        self.crop_box = QCheckBox("导出时裁掉透明留白")
        self.crop_box.setChecked(True)
        self.crop_box.setToolTip("只裁去四周完全透明的区域，保留半透明毛发。取消勾选可保留原图尺寸。")
        self.crop_box.toggled.connect(self._refresh_rgba)
        pv.addWidget(self.crop_box)
        pv.addWidget(self.export_btn)
        export_row = QHBoxLayout()
        export_row.addWidget(self.export_all_btn)
        export_row.addWidget(self.merge_btn)
        pv.addLayout(export_row)

        # View mode buttons
        pv.addWidget(QLabel("视图模式"))
        self.view_original = QPushButton("原图")
        self.view_transparent = QPushButton("透明结果")
        for btn in (self.view_original, self.view_transparent):
            btn.setCheckable(True)
        self.view_original.setChecked(True)
        self.view_original.clicked.connect(lambda: self._set_view_mode("original"))
        self.view_transparent.clicked.connect(lambda: self._set_view_mode("transparent"))
        pv.addWidget(self.view_original)
        pv.addWidget(self.view_transparent)
        self.outline_box = QCheckBox("显示框线")
        self.outline_box.setChecked(True)
        self.outline_box.toggled.connect(self._refresh_outlines)
        pv.addWidget(self.outline_box)
        self.fit_btn = QPushButton("重置视图 (0)")
        self.fit_btn.clicked.connect(self.canvas.fit_window)
        pv.addWidget(self.fit_btn)
        pv.addWidget(QLabel("按住右键拖动平移"))
        pv.addWidget(QLabel("选择模式下，左键拖出宠物导出"))
        pv.addWidget(QLabel("Ctrl+C 复制当前抠图"))

        pv.addStretch(1)

        # preview (checkerboard)
        self.preview = QLabel()
        self.preview.setMinimumSize(150, 95)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)

        left = ToolPanel()
        left.blankClicked.connect(self._select_from_blank)
        lv = QVBoxLayout(left)
        lv.addWidget(panel)
        split = QSplitter()
        tools = QScrollArea()
        tools.setFocusPolicy(Qt.NoFocus)
        tools.setWidgetResizable(True)
        tools.setWidget(left)
        tools.setMinimumWidth(left.minimumSizeHint().width() + 24)
        tools.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        split.addWidget(tools)
        split.addWidget(self.canvas)
        right = QWidget()
        right.setMinimumWidth(244)
        right.setMaximumWidth(328)
        rv = QVBoxLayout(right)
        rv.setSpacing(6)
        pet_header = QHBoxLayout()
        pet_header.addWidget(QLabel("宠物列表"))
        self.add_pet_btn = QPushButton("+")
        self.add_pet_btn.setMaximumWidth(30)
        self.add_pet_btn.setToolTip("新增宠物 (A)")
        self.add_pet_btn.clicked.connect(lambda: self.set_tool("add_pet"))
        self.remove_pet_btn = QPushButton("×")
        self.remove_pet_btn.setMaximumWidth(30)
        self.remove_pet_btn.setToolTip("删除选中宠物")
        self.remove_pet_btn.clicked.connect(self._remove_selected_pet)
        pet_header.addWidget(self.add_pet_btn)
        pet_header.addWidget(self.remove_pet_btn)
        self.rename_btn = QPushButton("重命名")
        self.rename_btn.setShortcut(QKeySequence("F2"))
        self.rename_btn.setToolTip("重命名当前对象 (F2)")
        self.rename_btn.clicked.connect(self.rename_pet)
        pet_header.addWidget(self.rename_btn)
        pet_header.addStretch()
        rv.addLayout(pet_header)
        rv.addWidget(self.pet_list)
        rv.addWidget(QLabel("当前对象预览"))
        rv.addWidget(self.preview, stretch=1)
        self.candidate_panel = QWidget()
        choices = QVBoxLayout(self.candidate_panel)
        choices.setContentsMargins(0, 0, 0, 0)
        choices.setSpacing(3)
        choices.addWidget(QLabel("候选掩膜 · 点击切换"))
        row = QHBoxLayout()
        row.setSpacing(4)
        choices.addLayout(row)
        self.candidate_buttons = []
        for index in range(3):
            button = QToolButton()
            button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            button.setFixedHeight(76)
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            button.setIconSize(QSize(56, 44))
            button.setCheckable(True)
            button.setStyleSheet("""
                QToolButton { border: 1px solid #888; border-radius: 5px; padding: 1px; }
                QToolButton:hover { border-color: #4394e5; }
                QToolButton:checked { border: 2px solid #2684da; background: rgba(38,132,218,38); }
            """)
            button.clicked.connect(lambda _, i=index: self._choose_candidate(i))
            row.addWidget(button, 1)
            self.candidate_buttons.append(button)
        self.candidate_panel.hide()
        rv.addWidget(self.candidate_panel)
        self.output_size = QLabel()
        rv.addWidget(self.output_size)
        self.dir_btn = QPushButton("设置导出目录")
        self.dir_btn.clicked.connect(self.choose_directory)
        directory_buttons = QHBoxLayout()
        directory_buttons.addWidget(self.dir_btn)
        self.reset_dir_btn = QPushButton("恢复默认")
        self.reset_dir_btn.setToolTip("重新跟随当前原图所在目录")
        self.reset_dir_btn.clicked.connect(self.reset_directory)
        directory_buttons.addWidget(self.reset_dir_btn)
        rv.addLayout(directory_buttons)
        self.dir_label = QLabel()
        self.dir_label.setMaximumWidth(240)
        rv.addWidget(self.dir_label)
        self._show_directory()
        split.addWidget(right)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setSizes([tools.minimumWidth(), 740, 274])
        self.setCentralWidget(split)

        self._make_menu()

    def rename_pet(self):
        pid = self.selected_pet
        if pid is None:
            return
        name, ok = QInputDialog.getText(self, "重命名对象", "名称（留空恢复默认）",
                                        text=self.names.get(pid, ""))
        if not ok:
            return
        name = name.strip()
        if name and (len(name) > 80 or name.endswith(".") or
                     any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name) or
                     name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL",
                         *(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10))}):
            QMessageBox.warning(self, "名称无效", "请使用不超过 80 个字符的有效文件名。")
            return
        if name:
            self.names[pid] = name
        else:
            self.names.pop(pid, None)
        self._sync_pet_list(self.session.image)

    @property
    def export_dir(self):
        img = self.session.image
        if self._fixed_dir or not img:
            return self._fixed_dir
        if img.source_path is None:
            return QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
        return str(img.source_path.parent)

    def _show_directory(self):
        mode = "已固定" if self._fixed_dir else "跟随原图"
        if not self._fixed_dir and self.session.image and self.session.image.source_path is None:
            mode = "系统图片目录"
        path = self.export_dir
        short = self.dir_label.fontMetrics().elidedText(path, Qt.ElideMiddle, 215)
        self.dir_label.setText(f"导出目录（{mode}）" + (f"\n{short}" if path else ""))
        self.dir_label.setToolTip(path)
        self.reset_dir_btn.setVisible(bool(self._fixed_dir))

    def choose_directory(self):
        path = QFileDialog.getExistingDirectory(self, "设置导出目录", self.export_dir)
        if path:
            self._fixed_dir = path
            self.settings.setValue("exportDir", path)
            self.settings.sync()
            self._show_directory()

    def reset_directory(self):
        self._fixed_dir = ""
        self.settings.remove("exportDir")
        self.settings.sync()
        self._show_directory()

    def _remove_selected_pet(self):
        """Remove currently selected pet."""
        if self.selected_pet is not None:
            reply = QMessageBox.question(
                self, "删除宠物", f"确定删除宠物 #{self._pet_number(self.selected_pet)}？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                self._edit("remove_pet", self.selected_pet)

    def _make_menu(self):
        m = self.menuBar().addMenu("文件(&F)")
        act_open = QAction("打开图片…", self)
        act_open.setShortcut(QKeySequence.StandardKey.Open)
        act_open.triggered.connect(self.open_image)
        m.addAction(act_open)
        paste = m.addAction("粘贴图片")
        paste.setShortcut(QKeySequence("Ctrl+V"))
        paste.triggered.connect(self.paste_image)
        self.close_image_action = m.addAction("关闭图片")
        self.close_image_action.setShortcut(QKeySequence("Ctrl+W"))
        self.close_image_action.triggered.connect(self.close_image)
        m.addSeparator()
        act_quit = QAction("退出", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)
        m.addAction(act_quit)

        # Add keyboard shortcuts for tools
        from PySide6.QtGui import QShortcut
        QShortcut(QKeySequence.StandardKey.Copy, self, self.copy_current)
        QShortcut(QKeySequence("V"), self, lambda: self.set_tool("select"))
        QShortcut(QKeySequence("A"), self, lambda: self.set_tool("add_pet"))
        QShortcut(QKeySequence("P"), self, lambda: self.set_tool("add_point1"))
        QShortcut(QKeySequence("N"), self, lambda: self.set_tool("add_point0"))
        QShortcut(QKeySequence("M"), self, lambda: self.set_tool("move_point"))
        QShortcut(QKeySequence("D"), self, lambda: self.set_tool("remove_point"))
        QShortcut(QKeySequence("B"), self, lambda: self.set_tool("brush1"))
        QShortcut(QKeySequence("E"), self, lambda: self.set_tool("brush0"))
        QShortcut(QKeySequence("H"), self, self._toggle_points)
        QShortcut(QKeySequence("0"), self, self.canvas.fit_window)
        QShortcut(QKeySequence("["), self, lambda: self._adjust_brush(-4))
        QShortcut(QKeySequence("]"), self, lambda: self._adjust_brush(4))
        QShortcut(QKeySequence("Ctrl+Z"), self, self.session.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.session.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, self.session.redo)

    def _toggle_points(self):
        self.show_points = not self.show_points
        if self.session.image:
            self._draw_overlays(self.session.image)

    def _adjust_brush(self, delta: int):
        new_val = self.brush_size.value() + delta
        self.brush_size.setValue(max(2, min(180, new_val)))

    # -- state bindings -----------------------------------------------------

    def _bind(self):
        self.session.stateChanged.connect(self.on_state)
        self.session.loadFailed.connect(
            lambda msg: QMessageBox.warning(self, "打开失败", msg))
        self.session.requestFailed.connect(
            lambda msg: QMessageBox.warning(self, "操作失败", msg))
        self.session.staleRevision.connect(self._on_stale)
        self.session.selectArrived.connect(self._on_select)
        self.session.selectFailed.connect(self._on_select_failed)
        self.session.backendDied.connect(self._on_backend_died)
        self.session.busyChanged.connect(lambda b: self._update_buttons())
        self.canvas.blankClicked.connect(self._select_from_blank)
        self.canvas.clicked.connect(self._on_canvas_click)
        self.canvas.dragReleased.connect(self._on_brush_stroke)
        self.canvas.dragOutRequested.connect(self._on_drag_out)
        self.canvas.pointGrabbed.connect(self._on_point_move)
        self.canvas.zoomChanged.connect(
            lambda z: self.status.setText(f"缩放 {z * 100:.0f}%"))
        self.pet_list.itemClicked.connect(self._on_pet_list_click)
        self.canvas.set_mode("select")

    def _on_pet_list_click(self, item):
        """Handle pet list item click to select pet."""
        pet_id = item.data(Qt.ItemDataRole.UserRole)
        if pet_id is not None:
            self.selected_pet = pet_id
            img = self.session.image
            if img:
                self._draw_overlays(img)
                self._sync_pet_list(img)
                self._refresh_rgba()

    # -- file ---------------------------------------------------------------

    def close_image(self):
        img = self.session.image
        if img is None or self.session.busy:
            return
        if img.can_undo and QMessageBox.question(
                self, "关闭图片", "关闭后将丢失当前编辑记录，已导出的图片不受影响。继续关闭？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._batch_dir = None
        self.names.clear()
        self.session.image = None
        self._show_directory()
        self.setWindowTitle("PetCut")
        self.selected_pet = self._rgba_key = None
        self._rgba_pending = False
        self._rgba_cache.clear()
        self.pet_list.clear()
        self.preview.clear()
        self.candidate_panel.hide()
        self.canvas.clear_image()
        self.set_tool("select")
        self._displayed_image = None
        self._outlines.clear()
        self.output_size.clear()
        self._set_view_mode("original")
        self._update_buttons()
        self.statusBar().showMessage("图片已关闭，按 Ctrl+O 打开图片", 4000)

    def _pet_number(self, pet_id):
        # IDs remain stable across undo/redo. Only visible numbers are compact.
        return sorted(self.session.image.pets).index(pet_id) + 1

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "", "图片 (*.jpg *.jpeg *.png *.webp)")
        if not path:
            return
        self._open_source(path=path)

    def _open_source(self, *, path=None, image=None):
        if self.session.busy:
            self.statusBar().showMessage("请等当前处理完成后再打开图片", 3000)
            return False
        img = self.session.image
        if img and (img.can_undo or self.names):
            if QMessageBox.question(
                    self, "替换当前图片", "打开新图片会丢失当前编辑记录，继续吗？",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return False
        if path is not None:
            self.session.load_image(path)
        else:
            self.session.load_pixels(image)
        return True

    @staticmethod
    def _local_images(mime):
        return [Path(url.toLocalFile()) for url in mime.urls()
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower()
                in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}]

    def _import_mime(self, mime):
        paths = [] if mime.hasFormat(PETCUT_MIME) else self._local_images(mime)
        if len(paths) > 1:
            self.statusBar().showMessage("一次只能打开一张图片，请只选择一个文件", 5000)
            return False
        if paths and paths[0].is_file():
            return self._open_source(path=paths[0])
        image = QImage()
        if mime.hasFormat("image/png"):
            image = QImage.fromData(mime.data("image/png"))
        if image.isNull() and mime.hasImage():
            data = mime.imageData()
            if isinstance(data, QPixmap):
                image = data.toImage()
            elif isinstance(data, QImage):
                image = data
        if not image.isNull():
            return self._open_source(image=image)
        self.statusBar().showMessage("没有可打开的图片，请复制图片本身或本地图片文件", 5000)
        return False

    def paste_image(self):
        self._import_mime(QApplication.clipboard().mimeData())

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        if event.source() is not None or not (event.possibleActions() & Qt.CopyAction):
            event.ignore()
        elif self._local_images(mime) or mime.hasImage() or mime.hasFormat("image/png"):
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        if (event.source() is None and event.possibleActions() & Qt.CopyAction
                and self._import_mime(event.mimeData())):
            event.setDropAction(Qt.CopyAction)
            event.accept()
        else:
            event.ignore()

    # -- state sync ---------------------------------------------------------

    def on_state(self):
        img = self.session.image
        if img is None:
            return
        if self._rgba_key != (img.image_id, img.revision, self.refine):
            self._rgba_cache.clear()
            self._rgba_key = None
            self._rgba_pending = False
        self.canvas.stop_hint()
        self._batch_dir = None
        if self._displayed_image is not img:
            self.names.clear()
            self.selected_pet = None
        else:
            added = img.pets.keys() - self._known_ids
            if len(added) == 1:
                self.selected_pet = next(iter(added))
        if img.focus_pet in img.pets:
            self.selected_pet = img.focus_pet
        self._known_ids = set(img.pets)
        if self.selected_pet not in img.pets:
            self.selected_pet = next(iter(img.pets), None)
        self._sync_pet_list(img)
        if self._displayed_image is not img:
            self._show_directory()
            self.setWindowTitle(f"{img.source_name} — PetCut")
            self.canvas.set_image(img.preview_path, img.width, img.height)
            self._displayed_image = img
        self._outlines.clear()
        self._draw_overlays(img)
        self._refresh_rgba()
        self._update_buttons()
        self.statusBar().showMessage(
            f"{img.source_name}  ·  版本 {img.revision}  ·  "
            f"{len(img.pets)} 只对象", 5000)

    def _choose_candidate(self, index):
        img = self.session.image
        pet = img.pets.get(self.selected_pet) if img else None
        if not pet or not pet.candidates:
            return
        current = pet.candidates["current"]
        # Do not change the highlighted mask until the worker has committed.
        self.candidate_buttons[index].setChecked(index == current)
        if index != current:
            self.session.edit("choose_candidate", pet.pet_id, index)

    def _sync_candidates(self, pet):
        data = pet.candidates if pet else None
        if not data or data["count"] != 3:
            self.candidate_panel.hide()
            return
        sheet = QPixmap(data["sheet"])
        width = sheet.width() // 3
        for i, button in enumerate(self.candidate_buttons):
            thumb = sheet.copy(i * width, 0, width, sheet.height())
            button.setIcon(QIcon(thumb))
            label = f"{i + 1} 推荐" if i == data["recommended"] else str(i + 1)
            button.setText(label)
            button.setChecked(i == data["current"])
            button.setToolTip(f"候选 {i + 1} · 模型原始结果，切换时保留画笔修正")
        self.candidate_panel.show()

    def _sync_pet_list(self, img: ImageState):
        self._sync_candidates(img.pets.get(self.selected_pet))
        self.canvas.stop_hint()
        self.pet_list.blockSignals(True)
        self.pet_list.clear()
        for pet in img.pets.values():
            species_name = {"cat": "猫", "dog": "狗", "mock": "对象", "unknown": "宠物"}.get(
                pet.species, pet.species)
            species_name = self.names.get(pet.pet_id, species_name)
            row = QListWidgetItem(
                f"#{self._pet_number(pet.pet_id)} {species_name}" + ("（空）" if pet.empty else ""))
            row.setData(Qt.ItemDataRole.UserRole, pet.pet_id)
            color = PET_COLORS[pet.pet_id % len(PET_COLORS)]
            from PySide6.QtGui import QPixmap as QPix
            pm = QPix(16, 16)
            p = QPainter(pm)
            p.fillRect(pm.rect(), QColor(color))
            p.end()
            row.setIcon(QIcon(pm))
            self.pet_list.addItem(row)
            if pet.pet_id == self.selected_pet:
                self.pet_list.setCurrentItem(row)
                self.pet_list.scrollToItem(row)
        self.pet_list.blockSignals(False)

    def _draw_overlays(self, img: ImageState):
        contours, points = [], []
        for pet in img.pets.values():
            selected = pet.pet_id == self.selected_pet
            if not selected and self.view_mode == "transparent":
                continue
            if self.outline_box.isChecked() and not pet.empty:
                if pet.pet_id not in self._outlines:
                    self._outlines[pet.pet_id] = self._mask_outline(pet)
                path = self._outlines[pet.pet_id]
                color = SELECTED_COLOR if selected else QColor(
                    PET_COLORS[pet.pet_id % len(PET_COLORS)])
                contours.append((pet.pet_id, color, path))
            if selected and self.show_points:
                for p in pet.points:
                    points.append((p.x, p.y, p.label, p.point_id not in pet.unmet_point_ids, False))
        self.canvas.set_overlays(contours, points)

    def _refresh_outlines(self):
        if self.session.image:
            self._draw_overlays(self.session.image)

    def _set_view_mode(self, mode: str):
        self.view_mode = mode
        self.view_original.setChecked(mode == "original")
        self.view_transparent.setChecked(mode == "transparent")
        if self.session.image:
            self._refresh_outlines()
            if mode == "original":
                self.canvas.show_layer()
            else:
                self._refresh_rgba()

    def _mask_outline(self, pet: Pet):
        """Trace all exposed pixel edges, merging collinear runs, including holes."""
        path = QPainterPath()
        try:
            mask = load_gray(pet.mask_path) > 127
        except (OSError, ValueError):
            return path
        for vertical, plane in ((False, mask), (True, mask.T)):
            edges = np.diff(plane, axis=0, prepend=False, append=False)
            ends = np.diff(edges, axis=1, prepend=False, append=False)
            rows, cols = np.nonzero(ends)
            for line, start, end in zip(rows[::2], cols[::2], cols[1::2]):
                if vertical:
                    path.moveTo(float(line), float(start))
                    path.lineTo(float(line), float(end))
                else:
                    path.moveTo(float(start), float(line))
                    path.lineTo(float(end), float(line))
        return path

    # -- tools --------------------------------------------------------------

    def set_tool(self, name: str):
        # normalize point/brush variants
        if name.startswith("add_point"):
            label = int(name[-1])
        elif name.startswith("brush"):
            label = int(name[-1])
        else:
            label = None
        self.tool = name
        for n, b in self.tool_buttons.items():
            b.setChecked(n == name)
        canvas_mode = {"select": "select", "add_pet": "select",
                       "brush1": "brush", "brush0": "brush",
                       "move_point": "move_point"}.get(name, "select")
        self.canvas.set_mode(canvas_mode, brush_add=name == "brush1")
        img = self.session.image
        if canvas_mode == "brush" and img and self.selected_pet in img.pets:
            try:
                mask = load_gray(img.pets[self.selected_pet].mask_path)
                self.canvas.flash_hint(mask)
            except (OSError, ValueError):
                log.warning("无法加载画笔提示掩膜")
        self.statusBar().showMessage(
            {"select": "单击宠物切换选中；按住前景可拖出 PNG",
             "add_pet": "在宠物内部单击新增一只",
             "add_point1": "在缺失部位单击补回",
             "add_point0": "在多选部位单击排除",
             "move_point": "拖动已有点调整位置",
             "remove_point": "单击已有点删除",
             "brush1": "沿需要保留的区域涂抹",
             "brush0": "沿需要擦除的区域涂抹"}.get(name, ""), 8000)

    def _select_from_blank(self):
        if self.brush_size.hasFocus():
            self.brush_size.interpretText()
            self.brush_size.clearFocus()
            return
        self.canvas.setFocus()
        self.set_tool("select")

    def _brush_changed(self, value: int):
        self.brush_radius = max(1, value // 2)
        self.canvas.set_brush_radius(self.brush_radius)

    def _refine_toggled(self, on: bool):
        self._batch_dir = None
        self.refine = bool(on)
        self._rgba_cache.clear()
        self._rgba_key = None
        self._refresh_rgba()

    # -- canvas gestures ----------------------------------------------------

    def _on_canvas_click(self, x: int, y: int):
        img = self.session.image
        if img is None or self.session.busy:
            return
        if self.tool == "add_pet":
            self._edit("add_pet", x, y)
            return
        if self.tool in ("add_point1", "add_point0"):
            if self.selected_pet is None:
                return
            self._edit("add_point", self.selected_pet, x, y,
                       int(self.tool[-1]))
            return
        if self.tool == "remove_point":
            if self.selected_pet is None:
                return
            # Find closest point to click
            pet = img.pets.get(self.selected_pet)
            if pet:
                point_id = self._find_closest_point(pet, x, y, threshold=10)
                if point_id is not None:
                    self._edit("remove_point", self.selected_pet, point_id)
            return
        if self.tool == "select":
            hit = self._pet_at(img, x, y)
            if hit is not None:
                self.selected_pet = hit
                self._draw_overlays(img)
                self._sync_pet_list(img)
                self._refresh_rgba()

    def _find_closest_point(self, pet: Pet, x: int, y: int, threshold: int = 10) -> int | None:
        """Find point_id of closest point within threshold distance."""
        min_dist = threshold
        closest_id = None
        for p in pet.points:
            dist = ((p.x - x) ** 2 + (p.y - y) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist
                closest_id = p.point_id
        return closest_id

    def _on_point_move(self, start_x: int, start_y: int, end_x: int, end_y: int):
        """Handle point drag from start to end position."""
        img = self.session.image
        if img is None or self.selected_pet is None:
            return
        pet = img.pets.get(self.selected_pet)
        if not pet:
            return
        # Find point at start position
        point_id = self._find_closest_point(pet, start_x, start_y, threshold=10)
        if point_id is not None:
            self._edit("move_point", self.selected_pet, point_id, end_x, end_y)

    def _pet_at(self, img: ImageState, x: int, y: int) -> int | None:
        """Topmost pet whose mask covers (x, y); prefers current selection."""
        if self.selected_pet is not None and self.selected_pet in img.pets:
            pet = img.pets[self.selected_pet]
            try:
                if load_gray(pet.mask_path)[y, x] > 0:
                    return self.selected_pet
            except (OSError, ValueError):
                pass
        for pet in img.pets.values():
            try:
                if load_gray(pet.mask_path)[y, x] > 0:
                    return pet.pet_id
            except (OSError, ValueError):
                continue
        return None

    def _on_brush_stroke(self, x: int, y: int, path: list):
        """Handle brush stroke completion."""
        if self.selected_pet is None or not path:
            return
        label = 1 if self.tool == "brush1" else 0
        self._edit("brush", self.selected_pet, label, self.brush_radius, path)

    def _edit(self, op: str, *args):
        if None in args:
            return
        if self.session.edit(op, *args):
            # refresh triggers via stateChanged; selection may die (remove_pet)
            pass

    def _on_stale(self):
        QMessageBox.information(
            self, "状态过期", "后端版本已变化，正在刷新状态，请重试操作。")

    # -- rgba / preview -----------------------------------------------------

    def _refresh_rgba(self):
        self.output_size.clear()
        img = self.session.image
        if img is None or self.selected_pet is None:
            self.canvas.show_layer()
            self.preview.clear()
            return
        pet = img.pets.get(self.selected_pet)
        if pet is None or pet.empty:
            self.canvas.show_layer()
            self.preview.setText("当前对象为空")
            return
        key = (img.image_id, img.revision, self.refine)
        cached = self._rgba_cache.get(self.selected_pet)
        if cached and self._rgba_key == key:
            self._show_preview(cached, pet)
            return
        self.session.request_select(self.selected_pet, self.refine)

    def _on_select(self, image_id, pet_id, revision, refine, rgba_path):
        img = self.session.image
        if img is None or (img.image_id, img.revision, self.refine) != (image_id, revision, refine):
            return
        self._rgba_key = (image_id, revision, refine)
        self._rgba_cache[pet_id] = rgba_path
        self._finish_batch()
        pet = img.pets.get(pet_id)
        if pet and pet_id == self.selected_pet:
            self._show_preview(rgba_path, pet)

    def _on_select_failed(self, image_id, pet_id, revision, refine, msg):
        if self._batch_dir:
            self._batch_dir = None
            self.statusBar().showMessage("批量导出失败：" + msg, 8000)
        log.warning("select failed: %s", msg)

    def _show_preview(self, rgba_path: str, pet: Pet):
        rgba = load_rgba(rgba_path)
        if self.view_mode == "transparent":
            self.canvas.show_layer(QPixmap.fromImage(ImageQt(rgba_preview(rgba))))
        if self.crop_box.isChecked():
            from .imaging import crop_to_alpha
            rgba = crop_to_alpha(rgba)
        self.output_size.setText(f"导出尺寸  {rgba.width} × {rgba.height} px")
        qimg = ImageQt(rgba_preview(rgba))
        pm = QPixmap.fromImage(qimg)
        pm = pm.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(pm)

    # -- export -------------------------------------------------------------

    def _export_directory(self):
        if not self.export_dir or not Path(self.export_dir).is_dir():
            self.choose_directory()
        if self.export_dir and Path(self.export_dir).is_dir():
            return Path(self.export_dir)
        return None

    def _export_name(self, img, pet):
        if pet.pet_id in self.names:
            return self.names[pet.pet_id] + ".png"
        return default_name(pet, Path(img.source_name).stem, self._pet_number(pet.pet_id))

    def copy_current(self):
        img = self.session.image
        pet = img.pets.get(self.selected_pet) if img else None
        path = self._rgba_cache.get(self.selected_pet)
        if not pet or pet.empty or not path or self.session.busy:
            self.statusBar().showMessage("当前对象为空或尚未就绪，未复制", 3000)
            return
        try:
            rgba, (width, height) = crop_rgba(path, self.crop_box.isChecked())
            copy_rgba(rgba, self._export_name(img, pet))
        except (OSError, ValueError) as exc:
            self.statusBar().showMessage(f"复制失败：{exc}", 5000)
            return
        self.statusBar().showMessage(f"已复制透明抠图  {width} × {height} px", 3000)

    def _confirm_overwrite(self, paths, parent=None):
        conflicts = [path for path in paths if path.is_file()]
        if not conflicts:
            return set()
        dialog = QMessageBox(parent or self)
        dialog.setWindowTitle("导出文件重名")
        dialog.setIcon(QMessageBox.Question)
        dialog.setTextFormat(Qt.PlainText)
        multiple = len(conflicts) > 1
        dialog.setText(f"已有 {len(conflicts)} 个同名文件，是否全部覆盖？" if multiple
                       else f"“{conflicts[0].name}”已存在，是否覆盖？")
        info = str(conflicts[0].parent)
        if multiple:
            info += "\n" + "、".join(p.name for p in conflicts[:3])
            if len(conflicts) > 3:
                info += "…"
                dialog.setDetailedText("\n".join(p.name for p in conflicts))
        img = self.session.image
        if img and img.source_path in conflicts:
            info += "\n注意：其中包含当前打开的原图，覆盖后将替换原图。"
        dialog.setInformativeText(info + "\n选择“保留两份”会为新文件自动添加序号。")
        replace = dialog.addButton("全部覆盖" if multiple else "覆盖", QMessageBox.DestructiveRole)
        keep = dialog.addButton("保留两份", QMessageBox.AcceptRole)
        cancel = dialog.addButton("取消导出", QMessageBox.RejectRole)
        dialog.setDefaultButton(keep)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        if dialog.clickedButton() == replace:
            return set(conflicts)
        if dialog.clickedButton() == keep:
            return set()
        self.statusBar().showMessage("已取消导出", 3000)
        return None

    def export_current(self):
        img = self.session.image
        if img is None or self.selected_pet is None:
            return
        pet = img.pets.get(self.selected_pet)
        if pet is None or pet.empty or not self._rgba_cache.get(pet.pet_id):
            QMessageBox.information(self, "导出", "当前对象为空或结果未就绪")
            return
        stem = self._export_name(img, pet)
        directory = self._export_directory()
        if directory is None:
            return
        dest = directory / stem
        approved = self._confirm_overwrite([dest])
        if approved is None:
            return
        ok, msg = save_current(self._rgba_cache[pet.pet_id], dest,
                               self.crop_box.isChecked(), overwrite=dest in approved)
        if not ok:
            QMessageBox.warning(self, "导出失败", msg)
        else:
            self.statusBar().showMessage(f"已保存 {msg}", 5000)

    def export_merged(self):
        img = self.session.image
        if not img or self.session.busy or not any(not p.empty for p in img.pets.values()):
            return
        labels = {self.pet_list.item(i).data(Qt.UserRole): self.pet_list.item(i).text()
                  for i in range(self.pet_list.count())}
        try:
            dialog = MergeDialog(self, img, labels)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "合并导出", str(exc))
            return
        try:
            if dialog.exec():
                self.statusBar().showMessage(f"已保存 {dialog.saved_path}", 6000)
        finally:
            dialog.deleteLater()

    def export_all(self):
        img = self.session.image
        if img is None or not img.pets:
            return
        directory = self._export_directory()
        if not directory or self.session.busy:
            return
        self._batch_dir = directory
        for pet in img.pets.values():
            if not pet.empty and pet.pet_id not in self._rgba_cache:
                self.session.request_select(pet.pet_id, self.refine)
        self._finish_batch()

    def _finish_batch(self):
        if self._batch_dir is None:
            return
        from .exporting import export_all as batch
        img = self.session.image
        if any(not pet.empty and pet.pet_id not in self._rgba_cache for pet in img.pets.values()):
            self.statusBar().showMessage("正在准备导出图片…", 5000)
            return
        directory, self._batch_dir = self._batch_dir, None
        result = batch(
            lambda pet: self._rgba_cache.get(pet.pet_id),
            img.pets.values(), directory, self.crop_box.isChecked(),
            Path(img.source_name).stem, names=self.names, confirm=self._confirm_overwrite)
        if result is None:
            return
        written, empty, errors = result
        msg = f"已导出 {written} 张到 {directory}"
        if empty:
            msg += f"，跳过空对象 {empty} 只"
        if errors:
            msg += "；失败：" + "；".join(errors[:3])
        self.statusBar().showMessage(msg, 8000)

    # -- drag out (skeleton; hit test + QDrag wired here) --------------------

    def _on_drag_out(self, x: int, y: int):
        """Handle drag-out gesture at image coordinates."""
        img = self.session.image
        if img is None or self.selected_pet is None:
            return
        # Check if click is on selected pet
        pet = img.pets.get(self.selected_pet)
        if pet is None or pet.empty:
            return
        try:
            if load_gray(pet.mask_path)[y, x] == 0:
                return  # Not on selected pet
        except (OSError, ValueError, IndexError):
            return
        # Check if rgba is ready
        rgba_path = self._rgba_cache.get(self.selected_pet)
        if not rgba_path:
            return
        self._start_drag(pet, rgba_path)

    def _start_drag(self, pet: Pet, rgba_path: str):
        stem = Path(self._export_name(self.session.image, pet)).stem
        file = self.stager.stage(rgba_path, stem, self.crop_box.isChecked())
        if file is None:
            return
        try:
            drag_file(self, file)
        finally:
            self.stager.cleanup()

    # -- backend death ------------------------------------------------------

    def _on_backend_died(self, msg: str):
        QMessageBox.critical(self, "后端退出",
                             msg + "\n请通过 文件 → 重新启动后端 重试。")

    # -- buttons ------------------------------------------------------------

    def _update_buttons(self):
        img = self.session.image
        busy = self.session.busy
        self.candidate_panel.setEnabled(not busy)
        self.close_image_action.setEnabled(img is not None and not busy)
        self.fit_btn.setEnabled(img is not None)
        self.rename_btn.setEnabled(self.selected_pet is not None and not busy)
        self.add_pet_btn.setEnabled(img is not None and not busy)
        self.remove_pet_btn.setEnabled(self.selected_pet is not None and not busy)
        self.undo_btn.setEnabled(bool(img and img.can_undo) and not busy)
        self.redo_btn.setEnabled(bool(img and img.can_redo) and not busy)
        self.reset_btn.setEnabled(
            self.selected_pet is not None and not busy)
        has_current = bool(
            img and self.selected_pet in img.pets
            and not img.pets[self.selected_pet].empty)
        self.export_btn.setEnabled(has_current and not busy)
        self.merge_btn.setEnabled(bool(img and any(not p.empty for p in img.pets.values())) and not busy)
        self.export_all_btn.setEnabled(bool(img and img.pets) and not busy)
        self.status.setText("处理中…" if busy else "就绪")
