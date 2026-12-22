"""Clipboard and file drag formats shared by single and merged exports."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL.ImageQt import ImageQt
from PySide6.QtCore import QMimeData, Qt, QUrl
from PySide6.QtGui import QDrag, QPixmap
from PySide6.QtWidgets import QApplication


# A clipboard file must survive the source dialog and the next event loop.
_clipboard_dir = None
PETCUT_MIME = "application/x-petcut-clipboard"


def copy_rgba(rgba, filename="PetCut.png"):
    global _clipboard_dir
    png = BytesIO()
    rgba.save(png, "PNG")
    data = png.getvalue()
    folder = TemporaryDirectory(prefix="petcut_clip_", ignore_cleanup_errors=True)
    path = Path(folder.name) / Path(filename).name
    try:
        path.write_bytes(data)
    except OSError:
        # A long source filename may exceed the Windows temporary path limit.
        path = Path(folder.name) / "PetCut.png"
        path.write_bytes(data)
    mime = QMimeData()
    # Qt maps local file URLs to CF_HDROP for Explorer and desktop attachments.
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    mime.setData(PETCUT_MIME, b"1")
    mime.setData("image/png", data)
    mime.setImageData(ImageQt(rgba).copy())
    QApplication.clipboard().setMimeData(mime)
    _clipboard_dir = folder


def drag_file(source, file):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(file))])
    drag = QDrag(source)
    drag.setMimeData(mime)
    drag.setPixmap(QPixmap(str(file)).scaled(
        160, 160, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    try:
        return drag.exec(Qt.CopyAction)
    finally:
        drag.deleteLater()
