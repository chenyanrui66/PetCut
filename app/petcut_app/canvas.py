"""Interactive canvas: image view with pan/zoom, overlays, tool gestures."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QVariantAnimation

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QBrush, QColor, QTransform, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsView, QGraphicsScene


class Canvas(QGraphicsView):
    """Shows the preview image, pet contours, points, brush cursor.

    Coordinate contract: imageX = floor((viewX - left) * width / drawW),
    computed via mapToScene after fit/zoom; out-of-bounds gestures ignored.
    """

    blankClicked = Signal()
    clicked = Signal(int, int)          # image pixel coords (floor)
    dragReleased = Signal(int, int, list)  # label-implied later; x, y, path
    pointGrabbed = Signal(int, int, int, int)  # pet_id, point_id, x, y
    dragOutRequested = Signal(int, int)  # x, y to test for drag-out
    zoomChanged = Signal(float)

    MODES = ("select", "add_pet", "add_point", "brush", "move_point")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        # Keep the size editor focused until a blank click has been handled.
        self.setFocusPolicy(Qt.TabFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setRenderHints(QPainter.RenderHint.Antialiasing |
                            QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self._original = None
        self._pixmap_item = None
        self._img_w = self._img_h = 0
        self._overlay_items: list = []
        self.setMouseTracking(True)
        self._brush_pos = None
        self._brush_add = True
        self._hint = None
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(1000)
        self._fade.setStartValue(0.0)
        self._fade.setKeyValueAt(0.4, 0.42)
        self._fade.setEndValue(0.0)
        self._fade.valueChanged.connect(lambda _: self.viewport().update())
        self._fade.finished.connect(self.stop_hint)
        self._stroke = QPainterPath()
        self._mode = "select"
        self._brush_radius = 16       # image px
        self._panning = False
        self._pan_start = QPointF()
        self._active_path: list[tuple[int, int]] = []
        self._drag_start_pos: tuple[int, int] | None = None
        self._drag_threshold = 5  # pixels before drag starts
        self._dragging_point = False
        self._drag_point_start: tuple[int, int] | None = None

    # -- image --------------------------------------------------------------

    def clear_image(self):
        self._scene.clear()
        self._overlay_items.clear()
        self._original = None
        self._pixmap_item = None
        self._img_w = self._img_h = 0
        self._drag_start_pos = self._drag_point_start = None
        self._dragging_point = self._panning = False
        self.set_mode("select")
        self.resetTransform()
        self._scene.setSceneRect(QRectF())

    def set_image(self, preview_path: str, width: int, height: int):
        self._scene.clear()
        self._overlay_items.clear()
        with open(preview_path, "rb") as fh:
            img = QImage.fromData(fh.read())
        self._original = QPixmap.fromImage(img)
        self._pixmap_item = self._scene.addPixmap(self._original)
        self._pixmap_item.setZValue(-10)
        self._img_w, self._img_h = width, height
        # Allow dragging even when the whole photo fits in the viewport.
        # Keep scroll range even for tall photos and small zoom levels.
        margin = max(width, height, 20 * max(self.viewport().width(), self.viewport().height()))
        self._scene.setSceneRect(-margin, -margin, width + 2 * margin, height + 2 * margin)
        self.fit_window()

    def show_layer(self, pixmap=None):
        if self._pixmap_item:
            self._pixmap_item.setPixmap(self._original if pixmap is None else pixmap)

    def fit_window(self):
        if not self._pixmap_item:
            return
        self.fitInView(self._pixmap_item.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.zoomChanged.emit(self.zoom())

    def zoom(self) -> float:
        return self.transform().m11()

    def set_zoom(self, factor: float, anchor=None):
        if not self._pixmap_item:
            return
        if anchor is None:
            anchor = QPointF(self.viewport().rect().center())
        # Mouse moves can be consumed by tools, leaving Qt's cached anchor stale.
        scene_pos = self.viewportTransform().inverted()[0].map(anchor)
        factor = max(0.05, min(40.0, factor))
        self.setTransform(QTransform.fromScale(factor, factor))
        offset = self.viewportTransform().map(scene_pos) - anchor
        for bar, delta in ((self.horizontalScrollBar(), offset.x()),
                           (self.verticalScrollBar(), offset.y())):
            bar.setValue(bar.value() + round(delta))
        self.zoomChanged.emit(self.zoom())

    def wheelEvent(self, ev):
        if not self._pixmap_item:
            return
        delta = ev.angleDelta().y() or ev.pixelDelta().y()
        if delta:
            self.set_zoom(self.zoom() * 1.25 ** (delta / 120), ev.position())
            if self._mode == "brush" and not self._active_path:
                self._track_brush(self.image_pos(ev.position()))
        ev.accept()

    # -- tools --------------------------------------------------------------

    def stop_hint(self):
        if self._hint is not None:
            self._fade.stop()
            self._hint = None
            self.viewport().update()

    def flash_hint(self, mask):
        self.stop_hint()
        pixels = np.empty((*mask.shape, 4), dtype=np.uint8)
        pixels[:, :, :3] = (24, 190, 130) if self._brush_add else (240, 68, 84)
        pixels[:, :, 3] = 255 - mask if self._brush_add else mask
        h, w = mask.shape
        self._hint = QImage(pixels.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
        self._fade.start()

    def set_mode(self, mode: str, *, brush_add=True):
        self.stop_hint()
        assert mode in self.MODES
        self._brush_add = brush_add
        self._brush_pos = None
        self._active_path = []
        self._stroke = QPainterPath()
        self.viewport().update()
        self._mode = mode
        self._update_cursor()

    def set_brush_radius(self, r_img_px: int):
        self.viewport().update()
        self._brush_radius = max(1, int(r_img_px))
        self._update_cursor()

    def set_overlays(self, contours: list, points: list):
        """contours: [(pet_id, QColor, QPainterPath)]; points: [(x, y, label, met, selected)]"""
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items.clear()
        pen_scale = 1.0 / max(self.zoom(), 1e-6)
        for pet_id, color, poly in contours:
            pen = QPen(color, 1.4)
            pen.setCosmetic(True)
            item = self._scene.addPath(poly, pen)
            item.setZValue(5)
            self._overlay_items.append(item)
        for (x, y, label, met, selected) in points:
            r = 5.0 * pen_scale
            color = QColor("#22AA66") if label else QColor("#DD4444")
            item = self._scene.addEllipse(
                QRectF(x - r, y - r, 2 * r, 2 * r),
                QPen(QColor("#FFCF36"), 1.5 * pen_scale) if not met else QPen(Qt.PenStyle.NoPen),
                QBrush(color))
            item.setZValue(6)
            self._overlay_items.append(item)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._pixmap_item is None:
            painter = QPainter(self.viewport())
            painter.setPen(self.palette().text().color())
            painter.drawText(self.viewport().rect(), Qt.AlignCenter,
                             "拖入一张图片开始抠图\n\nCtrl+O 打开图片   ·   Ctrl+V 粘贴图片")
            painter.end()

    def drawForeground(self, painter, rect):
        if self._mode != "brush" or not self._pixmap_item:
            return
        painter.save()
        painter.setClipRect(self._pixmap_item.boundingRect())
        if self._hint is not None:
            painter.setOpacity(self._fade.currentValue())
            painter.drawImage(QPointF(), self._hint)
            painter.setOpacity(1.0)
        color = QColor("#18be82" if self._brush_add else "#f04454")
        r = self._brush_radius + 0.5
        if self._active_path:
            painter.setPen(self._stroke_pen(color, 2*r))
            if len(self._active_path) == 1:
                painter.drawPoint(self._stroke.currentPosition())
            else:
                painter.drawPath(self._stroke)
        if self._brush_pos is not None:
            x, y = self._brush_pos
            painter.setBrush(Qt.NoBrush)
            for c, width in ((Qt.black, 3), (color, 1.6)):
                pen = QPen(c, width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawEllipse(QPointF(x + .5, y + .5), r, r)
        painter.restore()

    def _stroke_pen(self, color, diameter):
        ink = QColor(color)
        ink.setAlpha(120)
        return QPen(ink, diameter, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)

    def _track_brush(self, pos):
        self._brush_pos = pos
        if pos is not None and self._active_path and self._active_path[-1] != pos:
            self._active_path.append(pos)
            self._stroke.lineTo(pos[0] + .5, pos[1] + .5)
        self.viewport().update()

    def leaveEvent(self, event):
        self._brush_pos = None
        self.viewport().update()
        super().leaveEvent(event)

    def image_pos(self, view_pos: QPointF) -> tuple[int, int] | None:
        """View coords -> integer image pixel, None outside the image."""
        if not self._pixmap_item or self._img_w == 0:
            return None
        sp = self.mapToScene(view_pos.toPoint())
        x = math.floor(sp.x())
        y = math.floor(sp.y())
        if not (0 <= x < self._img_w and 0 <= y < self._img_h):
            return None
        return x, y

    # -- events ---------------------------------------------------------

    def mousePressEvent(self, ev):
        self.stop_hint()
        if ev.button() == Qt.RightButton and self._pixmap_item:
            if not (ev.buttons() & Qt.LeftButton):
                self._panning = True
                self._brush_pos = None
                self._pan_start = ev.position()
                self.viewport().setCursor(Qt.ClosedHandCursor)
                self.viewport().update()
            ev.accept()
            return
        if self._panning or ev.button() != Qt.LeftButton:
            ev.accept()
            return
        pos = self.image_pos(ev.position())
        if pos is None:
            self.blankClicked.emit()
            ev.accept()
            return
        self.setFocus(Qt.MouseFocusReason)
        if self._mode == "brush":
            self._active_path = [pos]
            self._stroke = QPainterPath(QPointF(pos[0] + .5, pos[1] + .5))
            self._track_brush(pos)
            ev.accept()
            return
        if self._mode == "select":
            # Record position for potential drag-out
            self._drag_start_pos = (ev.position().x(), ev.position().y())
            super().mousePressEvent(ev)  # let item selection pick points
            return
        if self._mode == "move_point":
            # Start point drag
            self._dragging_point = True
            self._drag_point_start = pos
            ev.accept()
            return
        self.clicked.emit(*pos)
        ev.accept()

    def mouseMoveEvent(self, ev):
        if self._panning and not (ev.buttons() & Qt.RightButton):
            self._panning = False
            self._update_cursor()
        if self._panning:
            delta = ev.position() - self._pan_start
            self._pan_start = ev.position()
            self.translate_bars(delta)
            ev.accept()
            return
        if self._mode == "brush":
            self._track_brush(self.image_pos(ev.position()))
            ev.accept()
            return
        # Check for drag-out in select mode
        if self._mode == "select" and self._drag_start_pos and (ev.buttons() & Qt.MouseButton.LeftButton):
            dx = ev.position().x() - self._drag_start_pos[0]
            dy = ev.position().y() - self._drag_start_pos[1]
            if abs(dx) > self._drag_threshold or abs(dy) > self._drag_threshold:
                # Start drag-out
                pos = self.image_pos(QPointF(*self._drag_start_pos))
                if pos is not None:
                    self.dragOutRequested.emit(*pos)
                self._drag_start_pos = None
                ev.accept()
                return
        # Handle point dragging in move_point mode
        if self._mode == "move_point" and self._dragging_point and (ev.buttons() & Qt.MouseButton.LeftButton):
            pos = self.image_pos(ev.position())
            if pos is not None:
                # Visual feedback could be added here
                pass
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.RightButton and self._panning:
            self.translate_bars(ev.position() - self._pan_start)
            if self._mode == "brush":
                self._track_brush(self.image_pos(ev.position()))
            self._panning = False
            self._update_cursor()
            ev.accept()
            return
        if self._mode == "brush" and ev.button() == Qt.MouseButton.LeftButton:
            if self._active_path:
                self._track_brush(self.image_pos(ev.position()))
                path, self._active_path = self._active_path, []
                self._stroke = QPainterPath()
                self.dragReleased.emit(*path[-1], path)
            ev.accept()
            return
        if self._mode == "select" and ev.button() == Qt.MouseButton.LeftButton:
            if self._drag_start_pos:
                # Click without drag - emit click for selection
                pos = self.image_pos(QPointF(*self._drag_start_pos))
                if pos is not None:
                    self.clicked.emit(*pos)
                self._drag_start_pos = None
            ev.accept()
            return
        if self._mode == "move_point" and ev.button() == Qt.MouseButton.LeftButton:
            if self._dragging_point and self._drag_point_start:
                end_pos = self.image_pos(ev.position())
                if end_pos is not None:
                    self.pointGrabbed.emit(*self._drag_point_start, *end_pos)
            self._dragging_point = False
            self._drag_point_start = None
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def translate_bars(self, delta: QPointF):
        bar_h = self.horizontalScrollBar()
        bar_v = self.verticalScrollBar()
        bar_h.setValue(bar_h.value() - int(delta.x()))
        bar_v.setValue(bar_v.value() - int(delta.y()))

    def _update_cursor(self):
        if self._mode == "brush":
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
