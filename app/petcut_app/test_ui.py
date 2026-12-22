"""Run with python -m app.petcut_app.test_ui (PySide6, no model required)."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PySide6.QtCore import Qt, QSettings, QTimer, QPoint, QPointF
from PySide6.QtGui import QWheelEvent, QDragEnterEvent, QDropEvent, QImage
from PySide6.QtCore import QMimeData, QUrl, QStandardPaths
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QInputDialog, QFileDialog

from PIL import Image
from .exporting import save_current
from .backend import Backend
from .mainwindow import MainWindow
from .session import Session
from .smoke import make_photo


def main():
    app = QApplication([])
    backend = Backend()
    session = Session(backend)
    win = MainWindow(backend, session)
    win.show()
    canvas = win.canvas
    view = canvas.viewport()

    def wait():
        for _ in range(500):
            QTest.qWait(10)
            backend.poll()
            if not session.busy:
                return
        raise TimeoutError(session.pending_op)

    with TemporaryDirectory() as tmp:
        photo = Path(tmp) / "测试.jpg"
        make_photo(photo)
        try:
            assert backend.start(Path("examples/mock_backend.py"), out_dir=tmp)
            session.load_image(photo)
            wait()
            assert win.pet_list.count() == 2
            for _ in range(300):
                backend.poll()
                if win.output_size.text():
                    break
                QTest.qWait(10)
            assert win.output_size.text()
            assert win.windowTitle() == photo.name + " — PetCut"
            win.activateWindow()
            QTest.qWait(60)
            win.set_tool("brush1")
            size = win.brush_size
            size.setFocus()
            size.selectAll()
            QTest.keyClicks(size, "4")
            assert size.hasFocus() and canvas._brush_radius == 2
            QTest.keyClicks(size, "0")
            assert size.hasFocus() and canvas._brush_radius == 20
            QTest.keyClick(size, Qt.Key_Return)
            assert win.tool == "brush1" and win.brush_radius == 20 and not size.hasFocus()
            size.setFocus()
            size.selectAll()
            QTest.keyClicks(size, "32")
            QTest.mouseClick(size.parentWidget(), Qt.LeftButton, pos=QPoint(2, 2))
            assert win.tool == "brush1" and win.brush_radius == 16 and not size.hasFocus()
            QTest.mouseClick(size.parentWidget(), Qt.LeftButton, pos=QPoint(2, 2))
            assert win.tool == "select"
            print("PASS brush size, blank toolbar, original filename")
            mask = Image.new("L", (12, 12))
            mask.paste(255, (1, 1, 8, 8))
            mask.putpixel((4, 4), 0)
            mask.putpixel((10, 10), 255)
            mask.save(Path(tmp) / "edges.png")
            edges = win._mask_outline(SimpleNamespace(mask_path=Path(tmp) / "edges.png"))
            assert edges.elementCount() == 24  # outer rectangle, hole, isolated pixel
            for crop in (False, True):
                win.crop_box.setChecked(crop)
                staged = win.stager.stage(win._rgba_cache[win.selected_pet], "drag", crop)
                with patch.object(QApplication, "clipboard") as clipboard:
                    QTest.keyClick(win, Qt.Key_C, Qt.ControlModifier)
                    mime = clipboard.return_value.setMimeData.call_args.args[0]
                    assert mime.hasImage() and not mime.imageData().isNull()
                    clip_path = Path(mime.urls()[0].toLocalFile())
                    assert clip_path.read_bytes() == bytes(mime.data("image/png"))
                    assert clip_path.name == win._export_name(session.image, session.image.pets[win.selected_pet])
                    with Image.open(BytesIO(bytes(mime.data("image/png")))) as copied, Image.open(staged) as dragged:
                        assert copied.mode == dragged.mode == "RGBA"
                        assert copied.size == dragged.size and copied.tobytes() == dragged.tobytes()
                win.stager.cleanup()
                dest = Path(tmp) / f"export-{crop}.png"
                assert save_current(win._rgba_cache[win.selected_pet], dest, crop)[0]
                with Image.open(dest) as result:
                    assert f"{result.width} × {result.height}" in win.output_size.text()
                    assert (result.size == (640, 480)) == (not crop)
                    print("crop", crop, result.size)
            def wheel(pos, delta):
                anchor = QPointF(pos)
                scene_pt = canvas.mapToScene(pos)
                event = QWheelEvent(anchor, QPointF(view.mapToGlobal(pos)), QPoint(),
                                    QPoint(0, delta), Qt.NoButton, Qt.NoModifier,
                                    Qt.ScrollUpdate, False)
                previous = canvas.zoom()
                QApplication.sendEvent(view, event)
                assert (canvas.zoom() - previous) * delta > 0
                error = canvas.viewportTransform().map(scene_pt) - anchor
                assert max(abs(error.x()), abs(error.y())) <= .51, error

            for pos in (view.rect().center(), view.rect().center() + QPoint(95, -70)):
                for delta in (120, 120, -120, -120, -120):
                    wheel(pos, delta)
            for tool in ("brush0", "brush1"):
                win.set_tool(tool)
                for pos in (view.rect().center(), view.rect().center() + QPoint(85, -50)):
                    QTest.mouseMove(view, pos + QPoint(-10, 5))
                    QTest.mouseMove(view, pos)
                    for delta in (120, 120, -120, -120):
                        wheel(pos, delta)
                        assert canvas._brush_pos is not None
                        assert canvas._brush_pos == canvas.image_pos(QPointF(pos))
            print("PASS both brush cursors stay aligned during zoom")
            win.set_tool("brush0")
            assert canvas.image_pos(QPointF(3, 3)) is None
            size.setFocus()
            size.selectAll()
            QTest.keyClicks(size, "32")
            QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(3, 3))
            assert not size.hasFocus() and win.tool == "brush0"
            QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(3, 3))
            assert win.tool == canvas._mode == "select"
            win.fit_btn.click()
            print("PASS wheel anchor and blank click")

            def camera():
                return canvas.zoom(), canvas.mapToScene(view.rect().center())

            win.set_tool("brush1")
            canvas.set_zoom(canvas.zoom() * 1.4)
            canvas.centerOn(320, 240)
            prior = camera()
            center = view.rect().center()
            shifted = center + type(center)(35, 20)
            QTest.mousePress(view, Qt.RightButton, pos=center)
            QTest.mouseMove(view, shifted)
            QTest.mouseRelease(view, Qt.RightButton, pos=shifted)
            assert camera() != prior and not canvas._panning and canvas._mode == "brush"
            fixed = camera()
            for button in (win.view_original, win.view_transparent):
                button.click()
                win.outline_box.setChecked(False)
                count = len(canvas._overlay_items)
                win.outline_box.setChecked(True)
                assert len(canvas._overlay_items) > count
                assert camera() == fixed
            for tool in ("brush1", "brush0"):
                win.set_tool(tool)
                QTest.qWait(400)
                assert canvas._hint and canvas._fade.currentValue() > .25
                assert bool(canvas._hint.pixelColor(0, 0).alpha()) == (tool == "brush1")
                assert bool(canvas._hint.pixelColor(200, 240).alpha()) == (tool == "brush0")
                QTest.qWait(700)
                assert canvas._hint is None
                win.set_tool(tool)
                a, b, mid = (canvas.mapFromScene(x, 240) for x in (100, 300, 200))
                before = view.grab().toImage().pixelColor(mid)
                revision = session.image.revision
                QTest.mousePress(view, Qt.LeftButton, pos=a)
                QTest.mouseMove(view, b)
                app.processEvents()
                after = view.grab().toImage().pixelColor(mid)
                assert after != before and session.image.revision == revision
                assert (after.green() > after.red()) == (tool == "brush1")
                QTest.mouseRelease(view, Qt.LeftButton, pos=b)
                wait()
                assert session.image.revision == revision + 1
                assert camera() == fixed
                print(tool, before.name(), after.name())
            session.undo()
            wait()
            assert camera() == fixed
            session.redo()
            wait()
            win.view_original.click()
            assert camera() == fixed
            print("PASS pan, layer switch, brush, undo and redo preserve camera")
            win.set_tool("add_pet")
            for x in (240, 350):
                QTest.mouseClick(view, Qt.LeftButton, pos=canvas.mapFromScene(x, 100))
                wait()
                assert win.pet_list.count() == 3
                assert win.pet_list.item(2).text().startswith("#3 ")
                assert win.selected_pet == max(session.image.pets)
                assert win.pet_list.currentRow() == 2
                print(list(session.image.pets), win.pet_list.item(2).text())
                if x == 240:
                    session.undo()
                    wait()
                    assert win.pet_list.count() == 2
            win.fit_btn.click()
            assert camera() != fixed
            out = Path(tmp) / "导出"
            out.mkdir()
            win.settings = QSettings(str(out / "test.ini"), QSettings.IniFormat)
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(out)):
                win.dir_btn.click()
            assert QSettings(str(out / "test.ini"), QSettings.IniFormat).value("exportDir") == str(out)
            with patch.object(QInputDialog, "getText", return_value=("小橘", True)):
                win.rename_btn.click()
            assert "小橘" in win.pet_list.currentItem().text()
            with patch.object(QFileDialog, "getExistingDirectory", side_effect=AssertionError):
                win.export_all()
            for _ in range(300):
                backend.poll()
                if win._batch_dir is None:
                    break
                QTest.qWait(10)
            assert (out / "小橘.png").exists() and len(list(out.glob("*.png"))) == 3
            def answer(label):
                def click():
                    box = app.activeModalWidget()
                    if isinstance(box, QMessageBox):
                        for button in box.buttons():
                            if button.text() == label:
                                button.click()
                                return
                        box.reject()
                QTimer.singleShot(60, click)

            target = out / "小橘.png"
            original = target.read_bytes()
            target.write_bytes(b"existing")
            answer("取消导出")
            win.export_current()
            assert target.read_bytes() == b"existing" and len(list(out.glob("*.png"))) == 3
            answer("保留两份")
            with patch.object(QFileDialog, "getSaveFileName", side_effect=AssertionError), \
                    patch.object(QFileDialog, "getExistingDirectory", side_effect=AssertionError):
                win.export_current()
                assert (out / "小橘-2.png").exists()
            assert target.read_bytes() == b"existing"
            answer("覆盖")
            win.export_current()
            assert target.read_bytes() == original and len(list(out.glob("*.png"))) == 4
            target.write_bytes(b"existing")
            answer("取消导出")
            win.export_all()
            assert target.read_bytes() == b"existing" and len(list(out.glob("*.png"))) == 4
            answer("全部覆盖")
            win.export_all()
            assert target.read_bytes() == original and len(list(out.glob("*.png"))) == 4
            print("PASS confirm overwrite, keep both and cancel for single and batch export")
            win.reset_dir_btn.click()
            assert win.export_dir == str(photo.parent)
            assert not win.settings.contains("exportDir") and win.reset_dir_btn.isHidden()
            with patch.object(QFileDialog, "getExistingDirectory", side_effect=AssertionError):
                win.export_current()
                assert (photo.parent / "小橘.png").exists()
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(out)):
                win.dir_btn.click()
            print("PASS auto-select, rename, directory, batch, animation and fit")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
                win.close_image_action.trigger()
                assert session.image
            win.activateWindow()
            QTest.qWait(80)
            print(win.close_image_action.shortcut().toString(), win.isActiveWindow(), win.close_image_action.isEnabled())
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                QTest.keyClick(win, Qt.Key_W, Qt.ControlModifier)
            assert session.image is None and win.isVisible() and win.windowTitle() == "PetCut"
            assert not win.pet_list.count() and not canvas.scene().items()
            assert not win.export_btn.isEnabled() and not win.undo_btn.isEnabled()
            session.load_image(photo)
            wait()
            assert win.pet_list.count() == 2
            assert not win.names and win.export_dir == str(out)
            other = Path(tmp) / "另一组" / "新图片.jpg"
            other.parent.mkdir()
            make_photo(other)
            session.load_image(other)
            wait()
            assert win.export_dir == str(out) and "已固定" in win.dir_label.text()
            win.reset_dir_btn.click()
            assert win.export_dir == str(other.parent) and "跟随原图" in win.dir_label.text()
            session.load_image(photo)
            wait()
            assert win.export_dir == str(photo.parent)
            print("PASS directory follows source, pinned across folders, reset follows again")
            pixels = QMimeData()
            pixels.setImageData(QImage(str(photo)))
            with patch.object(QApplication, "clipboard") as clip:
                clip.return_value.mimeData.return_value = pixels
                QTest.keyClick(win, Qt.Key_V, Qt.ControlModifier)
                wait()
            assert session.image.source_path is None
            assert win.export_dir == QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
            assert "粘贴图片" in win.windowTitle()
            urls = QMimeData()
            urls.setUrls([QUrl.fromLocalFile(str(other))])
            center = view.rect().center()
            enter = QDragEnterEvent(center, Qt.CopyAction, urls, Qt.LeftButton, Qt.NoModifier)
            QApplication.sendEvent(view, enter)
            assert enter.isAccepted()
            drop = QDropEvent(QPointF(center), Qt.CopyAction, urls, Qt.LeftButton, Qt.NoModifier)
            QApplication.sendEvent(view, drop)
            assert drop.isAccepted()
            wait()
            assert session.image.source_path == other
            token = session.image
            urls.setUrls([QUrl.fromLocalFile(str(other)), QUrl.fromLocalFile(str(photo))])
            assert not win._import_mime(urls) and session.image is token
            urls.setUrls([QUrl.fromLocalFile(str(photo))])
            with patch.object(QApplication, "clipboard") as clip:
                clip.return_value.mimeData.return_value = urls
                QTest.keyClick(win, Qt.Key_V, Qt.ControlModifier)
                wait()
            assert session.image.source_path == photo
            print("PASS paste pixels, canvas drop, reject multi-file, paste file")
            portrait = Path(tmp) / "portrait.png"
            Image.new("RGB", (540, 980)).save(portrait)
            canvas.set_image(str(portrait), 540, 980)
            center = view.rect().center()
            assert (canvas.mapFromScene(270, 490) - center).manhattanLength() <= 3
            for delta in (120, -120, -120, 120):
                wheel(center, delta)
                wheel(center + QPoint(-65, 135), delta)
            print("PASS portrait zoom, close, cancel and reopen")
        finally:
            backend.stop()
            win.close()


if __name__ == "__main__":
    main()
