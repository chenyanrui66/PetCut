"""Run with python -m app.petcut_app.test_merge. No model weights required."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QDrag
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from .backend import Backend
from .mainwindow import MainWindow
from .merge import MergeDialog
from .session import Session
from .smoke import make_photo


def main():
    app = QApplication([])
    backend = Backend()
    session = Session(backend)
    win = MainWindow(backend, session)
    win.show()
    pump = QTimer()
    pump.timeout.connect(backend.poll)
    pump.start(15)

    def wait(done):
        for _ in range(500):
            QTest.qWait(10)
            if done():
                return
        raise TimeoutError("worker did not reply")

    with TemporaryDirectory() as tmp:
        photo = Path(tmp) / "合照.jpg"
        make_photo(photo)
        win._fixed_dir = tmp
        try:
            assert backend.start(Path("examples/mock_backend.py"), out_dir=tmp)
            session.load_image(photo)
            wait(lambda: not session.busy and win._rgba_cache)
            img = session.image
            labels = {0: "小橘", 1: "奶牛"}
            win.names.update(labels)
            win._sync_pet_list(img)
            win.set_tool("brush1")
            main_snapshot = (img.revision, win.selected_pet, win.tool, win.crop_box.isChecked(),
                             win.brush_size.value(), dict(win._rgba_cache), img.can_undo)
            current = Path(win._rgba_cache[win.selected_pet]).read_bytes()
            raw = [Path(p.mask_path).read_bytes() for p in img.pets.values()]
            masks = [Image.open(p.mask_path).convert("L") for p in img.pets.values()]
            union = ImageChops.lighter(*masks)
            dialog = MergeDialog(win, img, labels)
            dialog.show()
            QTest.qWait(100)
            assert dialog.alpha.tobytes() == union.tobytes()
            dialog.objects.item(1).setCheckState(Qt.Unchecked)
            assert dialog.alpha.tobytes() == masks[0].tobytes()
            dialog._check_all(False)
            assert not dialog.export_btn.isEnabled()
            dialog._check_all(True)
            dialog.refine.click()
            wait(lambda: not dialog.pending)
            assert dialog.alpha.tobytes() != union.tobytes()
            assert any(dialog.alpha.histogram()[1:255])
            dialog.refine.click()
            assert dialog.alpha.tobytes() == union.tobytes()
            dialog.crop.setChecked(False)
            assert "640 × 480" in dialog.dimensions.text()
            canvas = dialog.canvas
            view = canvas.viewport()
            assert dialog.select_btn.isChecked()
            dialog.erase_btn.click()
            dialog.size_input.setValue(20)
            a, b, mid = (canvas.mapFromScene(x, 240) for x in (137, 180, 159))
            before = view.grab().toImage().pixelColor(mid)
            QTest.mousePress(view, Qt.LeftButton, pos=a)
            QTest.mouseMove(view, b)
            assert view.grab().toImage().pixelColor(mid) != before
            QTest.mouseRelease(view, Qt.LeftButton, pos=b)
            assert dialog.alpha.getpixel((159, 240)) == 0
            QTest.keyClick(dialog, Qt.Key_Z, Qt.ControlModifier)
            assert dialog.alpha.tobytes() == union.tobytes()
            QTest.keyClick(dialog, Qt.Key_Y, Qt.ControlModifier)
            assert dialog.alpha.getpixel((159, 240)) == 0
            dialog.add_btn.click()
            QTest.mouseClick(view, Qt.LeftButton, pos=canvas.mapFromScene(20, 20))
            assert dialog.alpha.getpixel((20, 20)) == 255
            expected = dialog.alpha.copy()
            transfers = []

            class CaptureDrag(QDrag):
                def exec(self, action):
                    file = Path(self.mimeData().urls()[0].toLocalFile())
                    transfers.append((file, file.read_bytes()))
                    return Qt.CopyAction

            def drag(x, y):
                start = canvas.mapFromScene(x, y)
                end = canvas.mapFromScene(x + 22, y + 5)
                QTest.mousePress(view, Qt.LeftButton, pos=start)
                QTest.mouseMove(view, end)
                QTest.mouseRelease(view, Qt.LeftButton, pos=end)

            dialog.filename.setText("临时改名.png")
            dialog.guide.setChecked(True)
            QTest.keyClick(dialog, Qt.Key_V)
            assert dialog.select_btn.isChecked()
            with patch("app.petcut_app.transfer.QDrag", CaptureDrag), \
                    patch.object(QApplication, "clipboard") as clipboard:
                drag(159, 240)
                assert not transfers
                for crop in (True, False):
                    dialog.crop.setChecked(crop)
                    QTest.keyClick(dialog, Qt.Key_C, Qt.ControlModifier)
                    mime = clipboard.return_value.setMimeData.call_args.args[0]
                    clip_path = Path(mime.urls()[0].toLocalFile())
                    assert clip_path.name == "临时改名.png"
                    assert clip_path.read_bytes() == bytes(mime.data("image/png"))
                    drag(20, 20)
                    assert len(transfers) == 1
                    file, data = transfers.pop()
                    assert file.name == "临时改名.png" and not file.exists()
                    with Image.open(BytesIO(bytes(mime.data("image/png")))) as copied, \
                            Image.open(BytesIO(data)) as dragged:
                        expected_rgba = dialog.rgb.copy()
                        expected_rgba.putalpha(expected)
                        if crop:
                            expected_rgba = expected_rgba.crop(expected.getbbox())
                        assert copied.size == dragged.size == expected_rgba.size
                        assert copied.tobytes() == dragged.tobytes() == expected_rgba.tobytes()
                        print("PASS merged Ctrl+C and file drag", crop, copied.size)
                    assert dialog.isVisible() and dialog.alpha.tobytes() == expected.tobytes()
            dialog.filename.setText("合照_合并")
            dialog.export_btn.click()
            assert clip_path.exists()
            with Image.open(Path(tmp) / "合照_合并.png") as im:
                assert im.size == (640, 480) and im.getchannel("A").tobytes() == expected.tobytes()
            assert main_snapshot == (img.revision, win.selected_pet, win.tool, win.crop_box.isChecked(),
                                     win.brush_size.value(), dict(win._rgba_cache), img.can_undo)
            assert Path(win._rgba_cache[win.selected_pet]).read_bytes() == current
            assert [Path(p.mask_path).read_bytes() for p in img.pets.values()] == raw
            dialog = MergeDialog(win, img, labels)
            dialog.show()
            QTest.qWait(80)
            assert not dialog.strokes and dialog.alpha.tobytes() == union.tobytes()
            dialog._stroke(0, 0, [(160, 240)])
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask:
                dialog.close()
                assert ask.called and dialog.isVisible() and dialog.strokes
            with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
                QTest.keyClick(dialog, Qt.Key_Escape)
                assert not dialog.isVisible()
            dialog = MergeDialog(win, img, labels)
            dialog.show()
            dialog.filename.setText("../bad")
            with patch.object(QMessageBox, "warning") as warn:
                dialog.export_btn.click()
                assert warn.called and dialog.isVisible()
            dialog.filename.setText("一起玩.png")
            dialog.export_btn.click()
            assert (Path(tmp) / "一起玩.png").exists()
            assert win.names == labels
            def keep_both():
                box = app.activeModalWidget()
                if isinstance(box, QMessageBox):
                    for button in box.buttons():
                        if button.text() == "保留两份":
                            button.click()
                            return
                    box.reject()

            dialog = MergeDialog(win, img, labels)
            dialog.show()
            assert dialog.filename.text() == "合照_合并"
            QTimer.singleShot(70, lambda: app.activeModalWidget().reject())
            dialog.export_btn.click()
            assert dialog.isVisible() and dialog.saved_path is None
            dialog.reject()
            def confirm():
                modal = app.activeModalWidget()
                if isinstance(modal, MergeDialog):
                    QTimer.singleShot(70, keep_both)
                    modal.export_btn.click()
            QTimer.singleShot(100, confirm)
            win.merge_btn.click()
            assert clip_path.exists()
            with Image.open(Path(tmp) / "合照_合并.png") as im:
                assert im.getchannel("A").tobytes() == expected.tobytes()
            with Image.open(Path(tmp) / "合照_合并-2.png") as im:
                cropped = union.crop(union.getbbox())
                assert im.size == cropped.size
                assert im.getchannel("A").tobytes() == cropped.tobytes()
            assert session.image is img and not img.can_undo and not img.can_redo
            print("PASS merge selection, refinement, live paint, undo/redo, discard, crop and isolation")
        finally:
            pump.stop()
            backend.stop()
            win.close()


if __name__ == "__main__":
    main()
