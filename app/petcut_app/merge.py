"""Modal, read-only view of one edit revision with its own temporary brush layer."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw
from PIL.ImageQt import ImageQt
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from .canvas import Canvas
from .exporting import save_png
from .transfer import copy_rgba, drag_file


class MergeCanvas(Canvas):
    """Paint the original pixels or checkerboard under the cursor before release."""

    def __init__(self):
        super().__init__()
        tile = QPixmap(24, 24)
        tile.fill(QColor("#f6f6f6"))
        painter = QPainter(tile)
        for x, y in ((0, 0), (12, 12)):
            painter.fillRect(x, y, 12, 12, QColor("#d4d4d4"))
        painter.end()
        self.grid = QBrush(tile)
        self.guide = False

    def drawBackground(self, painter, rect):
        if self._pixmap_item:
            painter.save()
            painter.setClipRect(self._pixmap_item.boundingRect())
            painter.fillRect(rect, self.grid)
            if self.guide:
                painter.setOpacity(.28)
                painter.drawPixmap(0, 0, self._original)
            painter.restore()

    def _stroke_pen(self, color, diameter):
        texture = QBrush(self._original) if self._brush_add else self.grid
        return QPen(texture, diameter, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


def paint(alpha, stroke):
    path, radius, add = stroke
    draw = ImageDraw.Draw(alpha)
    fill = 255 if add else 0
    draw.line(path, fill=fill, width=2*radius+1, joint="curve")
    for x, y in (path[0], path[-1]):
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill)


class MergeDialog(QDialog):
    def __init__(self, window, image, labels):
        super().__init__(window)
        self.setWindowTitle(f"合并导出 · {image.source_name}")
        self.resize(940, 620)
        self.image = image
        self.session = window.session
        self.directory = window.export_dir
        self.saved_path = None
        self.strokes = []
        self.redo_stack = []
        self.refined = {}
        self.pending = set()
        self.base = self.alpha = None
        self.closed = False
        with Image.open(image.preview_path) as original:
            self.rgb = original.convert("RGB")

        root = QHBoxLayout(self)
        left = QVBoxLayout()
        root.addLayout(left, 1)
        self.canvas = MergeCanvas()
        self.canvas.setMinimumSize(340, 310)
        self.canvas.set_image(image.preview_path, image.width, image.height)
        self.canvas.dragReleased.connect(self._stroke)
        self.canvas.dragOutRequested.connect(self._drag_result)
        self.canvas.blankClicked.connect(lambda: self._tool(None))
        left.addWidget(self.canvas, 1)
        bar = QHBoxLayout()
        self.guide = QCheckBox("淡显原图辅助补回")
        self.guide.toggled.connect(self._guide)
        bar.addWidget(self.guide)
        bar.addStretch()
        fit = QPushButton("重置视图 (0)")
        fit.clicked.connect(self.canvas.fit_window)
        bar.addWidget(fit)
        left.addLayout(bar)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.feedback = QTimer(self)
        self.feedback.setSingleShot(True)
        self.feedback.timeout.connect(self._restore_hint)
        self._restore_hint()
        left.addWidget(self.hint)

        side = QWidget()
        side.setFixedWidth(244)
        root.addWidget(side)
        controls = QVBoxLayout(side)
        controls.setContentsMargins(4, 0, 0, 0)
        header = QHBoxLayout()
        self.count = QLabel()
        header.addWidget(self.count, 1)
        for text, checked in (("全选", True), ("清空", False)):
            button = QPushButton(text)
            button.setMaximumWidth(52)
            button.clicked.connect(lambda _, state=checked: self._check_all(state))
            header.addWidget(button)
        controls.addLayout(header)
        self.objects = QListWidget()
        self.objects.setToolTip("勾选要合并的对象。更改勾选时保留本次临时笔迹。")
        self.objects.setMinimumHeight(72)
        for pid, pet in image.pets.items():
            item = QListWidgetItem(labels[pid])
            item.setData(Qt.UserRole, pid)
            item.setCheckState(Qt.Unchecked if pet.empty else Qt.Checked)
            if pet.empty:
                item.setFlags(Qt.NoItemFlags)
            self.objects.addItem(item)
        controls.addWidget(self.objects, 1)
        self.objects.itemChanged.connect(self._rebuild)
        self.refine = QCheckBox("边缘精细化")
        self.refine.setChecked(window.refine_box.isChecked())
        self.refine.toggled.connect(self._rebuild)
        controls.addWidget(self.refine)

        controls.addSpacing(5)
        self.select_btn = QPushButton("选择 / 左键拖出 (V)")
        self.select_btn.setCheckable(True)
        self.select_btn.clicked.connect(lambda: self._tool(None))
        controls.addWidget(self.select_btn)
        tools = QHBoxLayout()
        self.add_btn = QPushButton("补回 (B)")
        self.erase_btn = QPushButton("擦除 (E)")
        for btn, add in ((self.add_btn, True), (self.erase_btn, False)):
            btn.setCheckable(True)
            btn.clicked.connect(lambda _, value=add: self._tool(value))
            tools.addWidget(btn)
        controls.addLayout(tools)
        self.size_input = QSpinBox()
        self.size_input.setRange(2, 180)
        self.size_input.setPrefix("直径  ")
        self.size_input.setSuffix(" px")
        self.size_input.valueChanged.connect(lambda v: self.canvas.set_brush_radius(v // 2))
        self.size_input.setValue(window.brush_size.value())
        self.canvas.set_brush_radius(self.size_input.value() // 2)
        controls.addWidget(self.size_input)
        history = QHBoxLayout()
        self.undo_btn = QPushButton("撤销")
        self.redo_btn = QPushButton("重做")
        self.reset_btn = QPushButton("清笔迹")
        self.reset_btn.setToolTip("清除所有临时笔迹及其撤销记录，保留对象勾选")
        for button, action in ((self.undo_btn, self.undo), (self.redo_btn, self.redo),
                               (self.reset_btn, self._reset)):
            history.addWidget(button)
            button.clicked.connect(action)
        controls.addLayout(history)
        controls.addSpacing(6)
        self.crop = QCheckBox("裁掉透明留白")
        self.crop.setChecked(window.crop_box.isChecked())
        self.crop.toggled.connect(self._output_info)
        controls.addWidget(self.crop)
        self.dimensions = QLabel()
        controls.addWidget(self.dimensions)
        self.filename = QLineEdit(Path(image.source_name).stem + "_合并")
        self.filename.setPlaceholderText("合并文件名")
        self.filename.setAccessibleName("合并文件名")
        self.filename.setToolTip("仅本次导出使用，自动添加 .png")
        self.filename.returnPressed.connect(self.filename.clearFocus)
        self.filename.textChanged.connect(self._output_info)
        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("文件名"))
        file_row.addWidget(self.filename, 1)
        file_row.addWidget(QLabel(".png"))
        controls.addLayout(file_row)
        self._initial = self._settings()
        self.export_btn = QPushButton("导出合并 PNG")
        self.export_btn.setMinimumHeight(34)
        self.export_btn.clicked.connect(self._export)
        controls.addWidget(self.export_btn)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        controls.addWidget(cancel)
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)
        for key, action in (("Ctrl+C", self._copy_result), ("V", lambda: self._tool(None)),
                            ("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                            ("Ctrl+Shift+Z", self.redo), ("0", self.canvas.fit_window),
                            ("B", lambda: self._tool(True)), ("E", lambda: self._tool(False))):
            QShortcut(key, self, action)
        self._tool(None)
        self.finished.connect(self._close)
        self._rebuild()
        QTimer.singleShot(0, self.canvas.fit_window)

    def _settings(self):
        return (self._selected(), self.crop.isChecked(), self.refine.isChecked(),
                self.size_input.value(), self.filename.text())

    def reject(self):
        if self.strokes or self.redo_stack or self._settings() != self._initial:
            answer = QMessageBox.question(
                self, "退出合并导出", "本次合并的临时修改和文件名将被丢弃，原对象不受影响。确定退出吗？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        super().reject()

    def _close(self):
        self.closed = True

    def _guide(self, checked):
        self.canvas.guide = checked
        self.canvas.viewport().update()

    def _tool(self, add):
        self.select_btn.setChecked(add is None)
        self.add_btn.setChecked(add is True)
        self.erase_btn.setChecked(add is False)
        self.canvas.set_mode("select" if add is None else "brush", brush_add=bool(add))

    def _restore_hint(self):
        self.hint.setText("Ctrl+C 复制合并结果 · V 选择后左键拖出 · 滚轮缩放 · 右键平移")

    def _notify(self, message):
        self.hint.setText(message)
        self.feedback.start(3000)

    def _check_all(self, checked):
        self.objects.blockSignals(True)
        for i in range(self.objects.count()):
            item = self.objects.item(i)
            if item.flags() & Qt.ItemIsEnabled:
                item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self.objects.blockSignals(False)
        self._rebuild()

    def _selected(self):
        return [self.objects.item(i).data(Qt.UserRole) for i in range(self.objects.count())
                if self.objects.item(i).checkState() == Qt.Checked]

    def _received(self, pid, payload):
        if self.closed:
            return
        self.pending.discard(pid)
        if payload and payload.get("ok"):
            self.refined[pid] = payload["rgba"]
        elif self.refine.isChecked() and pid in self._selected():
            self.refine.setChecked(False)
            QMessageBox.warning(self, "合并导出", "无法读取精细化结果，已切回原始掩膜。")
            return
        if self.refine.isChecked():
            self._rebuild()

    def _rebuild(self):
        selected = self._selected()
        self.count.setText(f"已选 {len(selected)} 个对象")
        self.base = self.alpha = None
        if self.refine.isChecked():
            missing = [pid for pid in selected if pid not in self.refined]
            for pid in missing:
                if pid not in self.pending:
                    self.pending.add(pid)
                    # Read only. Keep callbacks separate from the main window's preview.
                    self.session.backend.request(
                        "select", image_id=self.image.image_id, pet_id=pid, refine=True,
                        revision=self.image.revision,
                        on_done=lambda payload, p=pid: self._received(p, payload))
            if missing:
                self._preview()
                return
        try:
            for pid in selected:
                path = (self.refined[pid] if self.refine.isChecked()
                        else self.image.pets[pid].mask_path)
                with Image.open(path) as im:
                    alpha = im.getchannel("A") if self.refine.isChecked() else im.convert("L")
                if alpha.size != self.rgb.size:
                    raise ValueError("掩膜与原图尺寸不一致")
                self.base = alpha if self.base is None else ImageChops.lighter(self.base, alpha)
        except (OSError, ValueError) as exc:
            self.base = None
            self._preview()
            QMessageBox.warning(self, "无法读取对象", str(exc))
            return
        self._render()

    def _stroke(self, x, y, path):
        if self.alpha is None:
            return
        stroke = (tuple(path), self.size_input.value() // 2, self.add_btn.isChecked())
        self.strokes.append(stroke)
        self.redo_stack.clear()
        paint(self.alpha, stroke)
        self._preview()

    def undo(self):
        if self.strokes:
            self.redo_stack.append(self.strokes.pop())
            self._render()

    def redo(self):
        if self.redo_stack:
            self.strokes.append(self.redo_stack.pop())
            self._render()

    def _reset(self):
        self.strokes.clear()
        self.redo_stack.clear()
        self._render()

    def _render(self):
        if self.base is None:
            self.alpha = None
        else:
            self.alpha = self.base.copy()
            for stroke in self.strokes:
                paint(self.alpha, stroke)
        self._preview()

    def _preview(self):
        result = self.rgb.copy()
        result.putalpha(self.alpha if self.alpha is not None else 0)
        self.canvas.show_layer(QPixmap.fromImage(ImageQt(result)))
        self._output_info()

    def _output_info(self):
        active = self.alpha is not None
        self.canvas.setEnabled(active)
        self.undo_btn.setEnabled(bool(self.strokes))
        self.redo_btn.setEnabled(bool(self.redo_stack))
        self.reset_btn.setEnabled(bool(self.strokes or self.redo_stack))
        box = self.alpha.getbbox() if active else None
        self.export_btn.setEnabled(box is not None and bool(self.filename.text().strip()))
        if box:
            l, t, r, b = box
            w, h = (r-l, b-t) if self.crop.isChecked() else self.rgb.size
            self.dimensions.setText(f"导出尺寸  {w} × {h} px")
        elif not active and self._selected():
            self.dimensions.setText("正在准备对象…" if self.pending else "对象读取失败")
        else:
            self.dimensions.setText("结果为空" if active else "请勾选对象")

    def _result(self):
        box = self.alpha.getbbox() if self.alpha is not None else None
        if not box:
            self._notify("请先勾选对象并保留非透明区域")
            return None
        result = self.rgb.copy()
        result.putalpha(self.alpha)
        return result.crop(box) if self.crop.isChecked() else result

    def _copy_result(self):
        result = self._result()
        if result is None:
            return
        try:
            name = self._file_stem(warn=False) or "PetCut_合并"
            copy_rgba(result, name + ".png")
            self._notify(f"已复制合并结果  {result.width} × {result.height} px")
        except (OSError, ValueError) as exc:
            self._notify(f"复制失败：{exc}")

    def _drag_result(self, x, y):
        # Canvas coordinates are always measured before cropping.
        if self.alpha is None or not self.alpha.getpixel((x, y)):
            return
        name = self._file_stem()
        if not name:
            return
        result = self._result()
        if result is None:
            return
        try:
            with TemporaryDirectory(prefix="petcut_merge_") as folder:
                path = Path(folder) / (name + ".png")
                result.save(path, "PNG")
                drag_file(self, path)
        except (OSError, ValueError) as exc:
            self._notify(f"拖出失败：{exc}")

    def _file_stem(self, warn=True):
        name = self.filename.text().strip()
        if name.lower().endswith(".png"):
            name = name[:-4].rstrip()
        if (not name or name.endswith(".") or len((name + ".png").encode("utf-16-le")) > 510
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
                or name.split(".")[0].rstrip().upper() in {"CON", "PRN", "AUX", "NUL",
                    *(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10))}):
            if not warn:
                return None
            QMessageBox.warning(self, "文件名无效", "请输入有效文件名，不要包含路径或特殊字符。")
            self.filename.setFocus()
            return
        return name

    def _export(self):
        name = self._file_stem()
        if not name:
            return
        result = self._result()
        if result is None:
            return
        directory = self.directory
        if not directory or not Path(directory).is_dir():
            directory = QFileDialog.getExistingDirectory(self, "本次导出目录")
            if not directory:
                return
        dest = Path(directory) / (name + ".png")
        approved = self.parent()._confirm_overwrite([dest], parent=self)
        if approved is None:
            return
        ok, msg = save_png(result, dest, overwrite=dest in approved)
        if not ok:
            QMessageBox.warning(self, "导出失败", msg)
            return
        self.saved_path = msg
        self.accept()
