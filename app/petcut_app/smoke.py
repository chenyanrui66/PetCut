"""Offline smoke test: Backend + Session against auto_worker --mock, no GUI.

Runs the real worker process, drives load/edit/select/stale/undo/redo/export
end to end, and exercises crop/naming logic. Usage: python -m app.petcut_app.smoke
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # package root
WORKER_DIR = ROOT / "examples"                  # bundled mock backend

from PySide6.QtCore import QCoreApplication, QTimer

from PIL import Image
import numpy as np

from app.petcut_app.backend import Backend
from app.petcut_app.exporting import crop_rgba, unique_path, export_all
from app.petcut_app.imaging import alpha_bbox
from app.petcut_app.session import Session


def make_photo(path: Path):
    Image.new("RGB", (640, 480), (120, 90, 60)).save(path)


class Smoke:
    def __init__(self):
        self.app = QCoreApplication.instance() or QCoreApplication(sys.argv)
        self.backend = Backend()
        self.session = Session(self.backend)
        self.failures: list[str] = []
        self.rgba: dict[int, str] = {}
        self.step = 0
        self.session.selectArrived.connect(self._on_select)
        self.session.stateChanged.connect(self._on_state)
        self.session.backendDied.connect(self._die)
        self.session.loadFailed.connect(lambda m: self._die("load failed: " + m))
        self.session.requestFailed.connect(lambda m: self.failures.append("req failed: " + m))

    def check(self, name: str, cond: bool, detail: str = ""):
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
        if not cond:
            self.failures.append(name)

    def _die(self, msg: str):
        self.failures.append(msg)
        self.check("no fatal error", False, msg)
        self.app.quit()

    # -- step engine --------------------------------------------------------

    def _on_state(self):
        fn = getattr(self, f"step{self.step}", None)
        if fn is not None:
            self.step += 1
            QTimer.singleShot(0, fn)

    def _on_select(self, image_id, pet_id, revision, refine, rgba_path):
        self.rgba[pet_id] = rgba_path
        if pet_id == 0:
            self._verify_select0(rgba_path)

    # -- steps ---------------------------------------------------------------

    def run(self):
        out_dir = Path(tempfile.mkdtemp(prefix="petcut-smoke-"))
        self.out_dir = out_dir
        ok = self.backend.start(WORKER_DIR / "mock_backend.py", out_dir=str(out_dir))
        self.check("backend ready", ok)
        if not ok:
            self.app.quit()
            return
        info = self.backend.info
        self.check("protocol 1", info.get("protocol") == 1)
        self.check("mock backend", info.get("backend") == "mock")
        photo = out_dir / "测试 图.jpg"
        make_photo(photo)
        self.session.load_image(photo)          # → step0 on stateChanged

    def step0(self):
        img = self.session.image
        self.check("load dims", (img.width, img.height) == (640, 480))
        self.check("auto 2 pets", len(img.pets) == 2, str(list(img.pets)))
        self.check("revision 0", img.revision == 0)
        self.check("no undo yet", not img.can_undo and not img.can_redo)
        self.session.edit("add_point", 0, 100, 200, 0)   # → step1

    def step1(self):
        img = self.session.image
        pet = img.pets[0]
        self.check("point added", len(pet.points) == 2)
        self.check("revision 1", img.revision == 1)
        self.check("can undo", img.can_undo and not img.can_redo)
        # simulate app-side revision drift → stale rejection path
        self.session.image.revision = 99
        self.session.edit("brush", 0, 0, 6, [[300, 200], [305, 205]])
        # backend rejects; staleRevision fires → auto state refresh → step2

    def step2(self):
        img = self.session.image
        # Backend correctly rejected the stale brush: revision unchanged,
        # nothing applied. Refresh done; now the user retries the stroke.
        self.check("stale rejected, rev kept", img.revision == 1, f"rev={img.revision}")
        self.check("stale brush not applied", img.pets[0].stroke_count == 0)
        self.check("pet1 clean", img.pets[1].stroke_count == 0)
        self.session.edit("brush", 0, 0, 6, [[300, 200], [305, 205]])  # retry → step3

    def step3(self):
        img = self.session.image
        self.check("retry brush ok", img.revision == 2 and img.pets[0].stroke_count == 1)
        self.check("points kept", len(img.pets[0].points) == 2)
        self.session.undo()

    def step4(self):
        img = self.session.image
        self.check("undo brush", img.pets[0].stroke_count == 0 and img.revision == 3)
        self.check("redo avail", img.can_redo)
        self.session.redo()

    def step5(self):
        img = self.session.image
        self.check("redo brush", img.pets[0].stroke_count == 1 and img.revision == 4)
        # out-of-pet isolation: pet1 still untouched
        self.check("pet1 still clean", img.pets[1].stroke_count == 0)
        self.session.request_select(0, refine=False)

    def _verify_select0(self, ref_path):
        img = self.session.image
        self.check("rgba exists", Path(ref_path).is_file())
        with Image.open(ref_path) as im:
            self.check("rgba fullsize", im.size == (img.width, img.height), str(im.size))
            self.check("rgba mode", im.mode == "RGBA")
        rgba, (w, h) = crop_rgba(ref_path, crop=True)
        arr = np.asarray(rgba.getchannel("A"))
        box = alpha_bbox(arr)
        self.check("crop tight",
                   (w, h) == (box[2] - box[0] + 1, box[3] - box[1] + 1),
                   str((w, h, box)))
        stem = unique_path(self.out_dir, "x")
        stem.write_text("")
        self.check("unique suffix", unique_path(self.out_dir, "x").name == "x-2.png")
        self.session.request_select(1, refine=False)

    def _on_state_after_select(self):
        pass

    def finish(self):
        img = self.session.image
        targets = [img.pets[0], img.pets[1]]
        written, empty, errors = export_all(
            lambda p: self.rgba.get(p.pet_id), targets, self.out_dir, True, "测试 图")
        self.check("batch written 2", written == 2, str((written, empty, errors)))
        out = sorted(p.name for p in self.out_dir.glob("测试 图_*.png"))
        self.check("two files", len(out) == 2, str(out))
        with Image.open(self.out_dir / out[0]) as im:
            self.check("png alpha", im.mode == "RGBA")
        self.session.quit()
        QTimer.singleShot(200, self.check_done)

    def check_done(self):
        self.check("backend exited", not self.backend.is_running())
        print("FAILURES:", self.failures or "none")
        self.app.exit(1 if self.failures else 0)

    # wire finish after second select
    def _on_select2(self, image_id, pet_id, revision, refine, rgba_path):
        pass


def main() -> int:
    s = Smoke()
    # after select for pet 1 arrives, run finish on next loop
    def on_select(image_id, pet_id, revision, refine, rgba_path):
        s.rgba[pet_id] = rgba_path
        if pet_id == 0:
            s._verify_select0(rgba_path)
        elif pet_id == 1:
            QTimer.singleShot(0, s.finish)
    # replace internal connection: disconnect original, reconnect ours
    s.session.selectArrived.disconnect(s._on_select)
    s.session.selectArrived.connect(on_select)
    pump = QTimer()
    pump.timeout.connect(s.backend.poll)
    pump.start(20)
    QTimer.singleShot(100, s.run)
    def watchdog():
        s.check("finished in time", False, "watchdog: flow hung")
        print("FAILURES:", s.failures or "none")
        s.app.exit(1)
    QTimer.singleShot(20000, watchdog)
    code = s.app.exec()
    pump.stop()
    s.backend.stop()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
