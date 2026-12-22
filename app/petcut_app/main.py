"""Entry point: python -m app.petcut_app.main --backend <script> [backend args...]

From the delivery package root:
    python -m app.petcut_app.main --backend examples\\mock_backend.py
    python -m app.petcut_app.main --backend D:\\your\\backend.py --decoder weights.pt
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .backend import Backend
from .mainwindow import MainWindow
from .session import Session

ROOT = Path(__file__).resolve().parents[2]  # package root


def _resolve_backend(args: list[str]) -> tuple[Path | None, list[str]]:
    """Pop `--backend PATH`; `--mock` maps to the bundled mock backend."""
    backend: Path | None = None
    rest: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--backend" and i + 1 < len(args):
            backend = Path(args[i + 1])
            i += 2
        elif args[i] == "--mock":
            backend = ROOT / "examples" / "mock_backend.py"
            i += 1
        else:
            rest.append(args[i])
            i += 1
    if backend is None:
        default = ROOT / "examples" / "mock_backend.py"
        if default.exists():
            backend = default
    return backend, rest


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    app = QApplication(sys.argv)
    backend = Backend()
    script, worker_args = _resolve_backend(sys.argv[1:])
    if script is None:
        print("请用 --backend 指定后端脚本，例如：\n"
              "  python -m app.petcut_app.main --backend examples\\mock_backend.py",
              file=sys.stderr)
        return 2
    if not script.exists():
        print(f"找不到后端脚本：{script}", file=sys.stderr)
        return 2
    if not backend.start(script, *worker_args):
        return 1
    session = Session(backend)
    win = MainWindow(backend, session)
    win.show()
    timer = _PumpTimer(backend)
    timer.start(33)  # ~30 Hz stdout pump
    app.aboutToQuit.connect(backend.quit)
    return app.exec()


class _PumpTimer:
    def __init__(self, backend: Backend):
        from PySide6.QtCore import QTimer as _QT
        self.timer = _QT()
        self.timer.timeout.connect(backend.poll)

    def start(self, ms: int):
        self.timer.start(ms)


if __name__ == "__main__":
    raise SystemExit(main())
