"""Session controller: app-side mirror of the worker's per-image edit state.

Owns the protocol conversation. Enforces one write in flight, tracks revision,
pets, undo/redo availability, and the (image_id, pet_id, revision, refine)
quadruple that guards stale `select` results. The GUI binds to Qt signals.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, Signal, QTemporaryDir

from .backend import Backend

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Point:
    point_id: int
    x: int
    y: int
    label: int
    source: str


@dataclass(frozen=True)
class Pet:
    pet_id: int
    species: str
    confidence: float | None
    mask_path: str
    empty: bool
    anchor: tuple[int, int]
    points: tuple[Point, ...]
    unmet_point_ids: tuple[int, ...]
    stroke_count: int
    candidates: dict | None = None


@dataclass
class ImageState:
    image_id: str
    width: int
    height: int
    preview_path: str
    source_path: Path | None
    revision: int = 0
    pets: dict[int, Pet] = field(default_factory=dict)
    can_undo: bool = False
    can_redo: bool = False
    focus_pet: int | None = None

    @property
    def source_name(self):
        return self.source_path.name if self.source_path else "粘贴图片.png"


class Session(QObject):
    """Protocol state machine. All worker writes go through here."""

    stateChanged = Signal()            # pets/revision/undo buttons changed
    loadFailed = Signal(str)
    requestFailed = Signal(str)        # op-level error, image stays usable
    staleRevision = Signal()           # needs a plain `state` refresh
    selectArrived = Signal(str, int, int, bool, object)
    #  image_id, pet_id, revision_at_request, refine, rgba_path or None
    selectFailed = Signal(str, int, int, bool, str)  # quadruple + message
    backendDied = Signal(str)
    busyChanged = Signal(bool)

    def __init__(self, backend: Backend, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.image: ImageState | None = None
        self.pending_op: str | None = None  # one write at a time

    # -- load ---------------------------------------------------------------

    def load_image(self, path: str | Path):
        """Open a photo. Old edits die with the old token (protocol)."""
        if self.busy:
            return
        self._begin("load")
        source = Path(path).absolute()
        self.backend.request("load", path=str(source),
                             on_done=lambda result: self._on_load(result, source))

    def load_pixels(self, image):
        """Keep a private PNG alive only until the worker has read it."""
        if self.busy:
            return
        temp = QTemporaryDir()
        if not temp.isValid():
            self.loadFailed.emit("无法创建临时目录")
            return
        path = temp.filePath("input.png")
        if not image.save(path, "PNG"):
            self.loadFailed.emit("无法保存临时图片")
            return

        def loaded(payload):
            temp.remove()
            self._on_load(payload, None)

        self._begin("load")
        self.backend.request("load", path=path, on_done=loaded)

    def _on_load(self, payload, source_path):
        self._end("load")
        if payload is None:
            self.backendDied.emit("后端在加载图片时退出")
            return
        if not payload.get("ok"):
            # Old image stays editable per handoff §1.5.
            self.loadFailed.emit(str(payload.get("error", "打开图片失败")))
            return
        self.image = ImageState(
            image_id=payload["image_id"],
            width=int(payload["width"]),
            height=int(payload["height"]),
            preview_path=payload["preview"],
            source_path=source_path,
            revision=0,
        )
        pets = payload.get("pets") or []
        self._apply_pets(pets, can_undo=False, can_redo=False)
        self.stateChanged.emit()

    # -- edits --------------------------------------------------------------

    EDIT_OPS = {
        "choose_candidate": lambda s, a: {"pet_id": a[0], "candidate": a[1]},
        "add_pet": lambda s, a: {"x": a[0], "y": a[1]},
        "add_point": lambda s, a: {
            "pet_id": a[0], "x": a[1], "y": a[2], "label": a[3]},
        "move_point": lambda s, a: {
            "pet_id": a[0], "point_id": a[1], "x": a[2], "y": a[3]},
        "remove_point": lambda s, a: {"pet_id": a[0], "point_id": a[1]},
        "remove_pet": lambda s, a: {"pet_id": a[0]},
        "reset_pet": lambda s, a: {"pet_id": a[0]},
        "brush": lambda s, a: {
            "pet_id": a[0], "label": a[1], "radius": a[2], "path": a[3]},
    }

    def edit(self, op: str, *args):
        """Generic write edit; args per Session.EDIT_OPS. Revision attached."""
        if self.busy or self.image is None:
            return False
        fields = self.EDIT_OPS[op](self, args)
        # revision: send current, let backend reject if someone else advanced
        fields.setdefault("revision", self.image.revision)
        self._begin(op)
        self.backend.request(
            op, image_id=self.image.image_id, **fields,
            on_done=self._make_edit_handler(op))
        return True

    def undo(self):
        return self._hist("undo")

    def redo(self):
        return self._hist("redo")

    def _hist(self, op):
        if self.busy or self.image is None:
            return False
        self._begin(op)
        self.backend.request(
            op, image_id=self.image.image_id,
            revision=self.image.revision, on_done=self._make_edit_handler(op))
        return True

    def refresh_state(self):
        """Plain `state` without revision; used after stale-revision errors."""
        if self.busy or self.image is None:
            return
        self._begin("state")
        self.backend.request(
            "state", image_id=self.image.image_id, on_done=self._make_edit_handler("state"))

    def _make_edit_handler(self, op: str):
        def handler(payload):
            self._end(op if op != "state" else "state")
            if payload is None:
                self.backendDied.emit("后端进程已退出，未保存的编辑丢失")
                return
            if not payload.get("ok"):
                err = str(payload.get("error", ""))
                if "Stale revision" in err:
                    self.staleRevision.emit()
                    self.refresh_state()
                    return
                self.requestFailed.emit(err or op + " 失败")
                return
            self._apply_edit_result(payload)
        return handler

    def _apply_edit_result(self, payload):
        img = self.image
        img.focus_pet = payload.get("focus_pet")
        img.revision = int(payload["revision"])
        img.can_undo = bool(payload["can_undo"])
        img.can_redo = bool(payload["can_redo"])
        self._apply_pets(payload["pets"], img.can_undo, img.can_redo)
        self.stateChanged.emit()

    def _apply_pets(self, pet_dicts, can_undo, can_redo):
        img = self.image
        pets: dict[int, Pet] = {}
        for d in pet_dicts:
            anchor = d.get("point") or [0, 0]
            pts = tuple(Point(
                point_id=p["point_id"], x=p["x"], y=p["y"],
                label=p["label"], source=p["source"]) for p in d.get("points", []))
            pets[int(d["pet_id"])] = Pet(
                pet_id=int(d["pet_id"]),
                species=str(d.get("species") or "unknown"),
                confidence=d.get("confidence"),
                mask_path=str(d["mask"]),
                empty=bool(d.get("empty")),
                anchor=(int(anchor[0]), int(anchor[1])),
                points=pts,
                unmet_point_ids=tuple(d.get("unmet_point_ids") or ()),
                stroke_count=int(d.get("stroke_count") or 0),
                candidates=d.get("candidates"),
            )
        img.pets = pets
        img.can_undo, img.can_redo = can_undo, can_redo

    # -- select (rgba fetch) ------------------------------------------------

    def request_select(self, pet_id: int, refine: bool):
        """Fetch rgba for the current (image_id, revision, pet_id, refine).

        The result is matched against the quadruple recorded NOW; a select
        fired before an in-flight edit lands is discarded by design.
        """
        if self.image is None or pet_id not in self.image.pets:
            return False
        if self.pending_op:  # writes first; GUI re-requests after stateChanged
            return False
        img = self.image
        quad = (img.image_id, int(pet_id), int(img.revision), bool(refine))
        self.backend.request(
            "select", image_id=img.image_id, pet_id=int(pet_id),
            refine=bool(refine), on_done=self._make_select_handler(quad))
        return True

    def _make_select_handler(self, quad):
        def handler(payload):
            image_id, pet_id, revision, refine = quad
            if payload is None:
                self.backendDied.emit("后端进程已退出")
                return
            if not payload.get("ok"):
                self.selectFailed.emit(
                    image_id, pet_id, revision, refine,
                    str(payload.get("error", "select 失败")))
                return
            img = self.image
            current = (img.image_id, pet_id, img.revision, refine) if img else None
            if current != quad:
                log.info("drop stale select %s (now %s)", quad, current)
                return
            self.selectArrived.emit(
                image_id, pet_id, revision, refine, payload["rgba"])
        return handler

    # -- busy tracking ------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.pending_op is not None

    def _begin(self, op: str):
        if self.pending_op:
            raise RuntimeError(f"write already pending: {self.pending_op}")
        self.pending_op = op
        self.busyChanged.emit(True)

    def _end(self, op: str):
        if self.pending_op == op:
            self.pending_op = None
            self.busyChanged.emit(False)

    # -- misc ---------------------------------------------------------------

    def quit(self):
        self.backend.quit()
