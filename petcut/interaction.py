"""Image-scoped editor. Only point edits and new pets call the supplied predictor."""
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import uuid

import numpy as np
from PIL import Image, ImageDraw

from petcut.edge import refine

EDIT_OPS = ("state", "add_pet", "remove_pet", "add_point", "move_point",
            "remove_point", "brush", "choose_candidate", "reset_pet", "undo", "redo", "select")
HISTORY_LIMIT = 30


@dataclass(frozen=True)
class Point:
    point_id: int
    x: int
    y: int
    label: int
    source: str


@dataclass
class Candidates:
    """One inference round, shared by brush and selection history snapshots."""
    bits: tuple
    priors: tuple
    recommended: int
    sheet: str | None = None

    @classmethod
    def from_model(cls, masks, low, recommended):
        # Copy only this pet out of the batch. No GPU tensors in edit history.
        cpu = low.to("cpu", copy=True)
        return cls(tuple(np.packbits(m) for m in masks),
                   tuple(cpu[:, i:i+1] for i in range(len(masks))), int(recommended))

    @classmethod
    def single(cls, mask, prior):
        return cls((np.packbits(mask),), (prior,), 0)


@dataclass(frozen=True)
class Pet:
    pet_id: int
    points: tuple
    options: Candidates
    candidate: int
    species: str = "unknown"
    confidence: float | None = None
    strokes: tuple = ()
    initial: "Pet | None" = None
    # File caches belong to this snapshot only.
    files: dict = field(default_factory=dict, compare=False)


def integer(value, name):
    if type(value) is not int:
        raise ValueError(f"Expected integer {name}")
    return value


class Editor:
    def __init__(self, token, rgb, output, predict):
        self.token, self.rgb, self.output = token, rgb, output
        self.predict = predict
        self.pets = {}
        self.past, self.future = [], []
        self.revision = self.next_pet = self.next_point = 0

    def _predict_options(self, points, previous):
        result = self.predict(points, previous)
        return result if isinstance(result, Candidates) else Candidates.single(*result)

    def register(self, detection, mask, logits, options=None):
        """Populate revision zero on automatic load, without recording an edit."""
        point = Point(0, *detection["point"], 1, "auto")
        options = options or Candidates.single(mask, logits)
        pet = Pet(self.next_pet, (point,), options, options.recommended,
                  detection["species"], detection["confidence"])
        info = self.describe(pet)
        self.pets[pet.pet_id] = pet
        self.next_pet += 1
        self.next_point = 1
        return info

    def _xy(self, x, y):
        h, w = self.rgb.shape[:2]
        if not (0 <= integer(x, "x") < w and 0 <= integer(y, "y") < h):
            raise ValueError("Coordinates outside preview")
        return x, y

    def _label(self, q):
        label = integer(q["label"], "label")
        if label not in (0, 1):
            raise ValueError("Expected label 0 or 1")
        return label

    def _pet(self, pet_id):
        if integer(pet_id, "pet_id") not in self.pets:
            raise ValueError("Invalid pet_id")
        return self.pets[pet_id]

    def _alpha(self, pet, enhance=False):
        h, w = self.rgb.shape[:2]
        alpha = np.unpackbits(pet.options.bits[pet.candidate], count=h*w).reshape(h, w) * 255
        if pet.strokes:
            # 128 = untouched. Later strokes win, even after refinement.
            layer = Image.new("L", (w, h), 128)
            draw = ImageDraw.Draw(layer)
            for path, r, label in pet.strokes:
                color = 255 * label
                draw.line(path, fill=color, width=2*r+1, joint="curve")
                for x, y in (path[0], path[-1]):
                    draw.ellipse((x-r, y-r, x+r, y+r), fill=color)
            layer = np.asarray(layer)
            touched = layer != 128
            alpha[touched] = layer[touched]
        if enhance:
            alpha = refine(self.rgb, alpha)
            if pet.strokes:
                alpha[touched] = layer[touched]
        return alpha

    def _file(self, pet, kind):
        return self.output / f"{self.token}_{pet.pet_id}_{uuid.uuid4().hex}_{kind}.png"

    def _candidate_sheet(self, pet):
        options = pet.options
        if len(options.bits) < 2:
            return None
        if not options.sheet or not Path(options.sheet).is_file():
            # One shared crop keeps scale and position comparable across proposals.
            h, w = self.rgb.shape[:2]
            union = np.bitwise_or.reduce(options.bits)
            box = Image.fromarray(np.unpackbits(union, count=h*w).reshape(h, w)).getbbox()
            box = box or (0, 0, w, h)
            image = Image.fromarray(self.rgb).crop(box)
            image.thumbnail((144, 112), Image.Resampling.LANCZOS)
            tw, th = image.size
            sheet = Image.new("RGBA", (tw * len(options.bits), th))
            for i, bits in enumerate(options.bits):
                alpha = np.unpackbits(bits, count=h*w).reshape(h, w) * 255
                channel = Image.fromarray(alpha).crop(box).resize(image.size, Image.Resampling.BOX)
                image.putalpha(channel)
                sheet.paste(image, (i * tw, 0))
            path = self._file(pet, "candidates")
            sheet.save(path)
            options.sheet = str(path)
        return dict(sheet=options.sheet, count=len(options.bits),
                    current=pet.candidate, recommended=options.recommended)

    def describe(self, pet):
        if "mask" not in pet.files or not Path(pet.files["mask"]).is_file():
            alpha = self._alpha(pet)
            path = self._file(pet, "mask")
            Image.fromarray(alpha).save(path)
            pet.files.update(mask=str(path), empty=not bool(alpha.any()),
                             unmet=[p.point_id for p in pet.points
                                    if int(alpha[p.y, p.x] > 0) != p.label])
        anchor = next(p for p in pet.points if p.label)
        return dict(pet_id=pet.pet_id, point=[anchor.x, anchor.y],
                    species=pet.species, confidence=pet.confidence,
                    mask=pet.files["mask"], empty=pet.files["empty"],
                    candidates=self._candidate_sheet(pet),
                    unmet_point_ids=pet.files["unmet"],
                    points=[asdict(p) for p in pet.points], stroke_count=len(pet.strokes))

    def select(self, image_id, pet_id, enhance=False):
        if image_id != self.token:
            raise ValueError("Invalid image_id")
        pet = self._pet(pet_id)
        if type(enhance) is not bool:
            raise ValueError("refine must be boolean")
        if enhance not in pet.files or not Path(pet.files[enhance]).is_file():
            rgba = Image.fromarray(self.rgb)
            rgba.putalpha(Image.fromarray(self._alpha(pet, enhance)))
            path = self._file(pet, "rgba")
            rgba.save(path)
            pet.files[enhance] = str(path)
        return dict(image_id=image_id, pet_id=pet_id, rgba=pet.files[enhance],
                    refined=enhance)

    def _edit_points(self, pet, q):
        op = q["op"]
        if op == "add_point":
            p = Point(self.next_point, *self._xy(q["x"], q["y"]), self._label(q), "user")
            points = pet.points + (p,)
        else:
            key = integer(q["point_id"], "point_id")
            if not any(p.point_id == key for p in pet.points):
                raise ValueError("Invalid point_id")
            if op == "move_point":
                x, y = self._xy(q["x"], q["y"])
                points = tuple(replace(p, x=x, y=y, source="moved")
                               if p.point_id == key else p for p in pet.points)
            else:
                points = tuple(p for p in pet.points if p.point_id != key)
        if not any(p.label for p in points):
            raise ValueError("Keep one foreground point or remove the pet")
        if len({(p.x, p.y) for p in points}) != len(points):
            raise ValueError("Duplicate point coordinates")
        return points

    def _change(self, q):
        op = q["op"]
        pets = self.pets.copy()
        used = False
        if op == "add_pet":
            point = Point(self.next_point, *self._xy(q["x"], q["y"]), 1, "user")
            options = self._predict_options((point,), None)
            pet = Pet(self.next_pet, (point,), options, options.recommended)
        else:
            old = self._pet(q["pet_id"])
            if op == "remove_pet":
                del pets[old.pet_id]
                return pets, used
            if op == "reset_pet":
                pet = old.initial or old
            elif op == "choose_candidate":
                pet = replace(old, candidate=q["candidate"], initial=old.initial or old, files={})
            elif op == "brush":
                radius = integer(q["radius"], "radius")
                if not 1 <= radius <= max(self.rgb.shape[:2]):
                    raise ValueError("Invalid brush radius")
                path = tuple(self._xy(x, y) for x, y in q["path"])
                if not path:
                    raise ValueError("Empty brush path")
                stroke = (path, radius, self._label(q))
                pet = replace(old, strokes=old.strokes + (stroke,),
                              initial=old.initial or old, files={})
            else:
                points = self._edit_points(old, q)
                history = q.get("use_history", True)
                if type(history) is not bool:
                    raise ValueError("use_history must be boolean")
                previous = old.options.priors[old.candidate] if history and op == "add_point" else None
                used = previous is not None
                options = self._predict_options(points, previous)
                pet = replace(old, points=points, options=options, candidate=options.recommended,
                              initial=old.initial or old, files={})
        pets[pet.pet_id] = pet
        return pets, used

    def dispatch(self, q):
        if q["image_id"] != self.token:
            raise ValueError("Invalid image_id")
        if integer(q.get("revision", self.revision), "revision") != self.revision:
            raise ValueError("Stale revision, refresh state")
        op = q["op"]
        used = False
        if op == "select":
            return self.select(self.token, q["pet_id"], q.get("refine", False))
        if op == "choose_candidate":
            old = self._pet(q["pet_id"])
            index = integer(q["candidate"], "candidate")
            if not 0 <= index < len(old.options.bits):
                raise ValueError("Invalid candidate")
            if index == old.candidate:
                op = "state"  # A no-op must preserve redo and revision.
        if op == "state":
            pets = self.pets
        elif op in ("undo", "redo"):
            src, dst = (self.past, self.future) if op == "undo" else (self.future, self.past)
            if not src:
                raise ValueError("No history for " + op)
            pets = src[-1]
        elif op in EDIT_OPS:
            pets, used = self._change(q)
        else:
            raise ValueError("Unknown op")

        # Materialize all files before committing. Failed requests never change history.
        items = [self.describe(p) for p in pets.values()]
        affected = next((pid for pid, pet in pets.items() if self.pets.get(pid) is not pet), None)
        if op != "state":
            if op in ("undo", "redo"):
                dst.append(self.pets)
                src.pop()
            else:
                self.past.append(self.pets)
                del self.past[:-HISTORY_LIMIT]
                self.future.clear()
                self.next_pet += int(op == "add_pet")
                self.next_point += int(op in ("add_pet", "add_point"))
            self.pets = pets
            self.revision += 1
        result = dict(image_id=self.token, revision=self.revision, pets=items,
                      can_undo=bool(self.past), can_redo=bool(self.future), used_history=used)
        if op in ("undo", "redo") and affected is not None:
            result["focus_pet"] = affected
        if op == "add_pet":
            result["pet_id"] = self.next_pet - 1
        if op in ("add_point", "add_pet"):
            result["point_id"] = self.next_point - 1
        return result
