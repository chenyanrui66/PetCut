"""PetCut v1. Local JSON Lines over stdin/stdout and file-based PNG exchange."""

import argparse
import contextlib
import json
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from petcut.edge import refine
from petcut.interaction import Candidates, Editor, EDIT_OPS
from petcut.paths import ROOT, worker_output
from petcut.selection import choose_interactive


class Session:
    def __init__(self, output, device="auto", decoder=None, mock=False):
        self.output = Path(output).resolve()
        self.output.mkdir(exist_ok=True, parents=True)
        self.token = None
        self.editor = None
        self.last_click = None
        self.model = None
        self.backend = "mock"
        if not mock:
            import torch

            from petcut.model import PetModel

            self.torch = torch
            self.model = PetModel(device, decoder)
            self.backend = "finetuned" if decoder else "pretrained"

    def load(self, path):
        with Image.open(path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        rgb = np.array(image)
        features = self.model.encode(rgb) if self.model else None
        token = uuid.uuid4().hex
        preview = self.output / (token + "_image.png")
        image.save(preview)
        self.last_click = None
        self.token, self.rgb, self.features = token, rgb, features
        self.editor = Editor(token, rgb, self.output, self.predict_options)
        return dict(
            image_id=token, width=image.width, height=image.height, preview=str(preview)
        )

    def click(self, image_id, x, y, refine_requested=False):
        if not self.token or image_id != self.token:
            raise ValueError("Load the image first or use its current image_id")
        h, w = self.rgb.shape[:2]
        if type(x) != int or type(y) != int or not (0 <= x < w and 0 <= y < h):
            raise ValueError("Expected integer pixel coordinates inside the preview")
        if type(refine_requested) != bool:
            raise ValueError("refine must be boolean")
        key = (image_id, x, y)
        if key == self.last_click:
            alpha = self.raw_alpha
        elif self.model:
            with self.torch.no_grad():
                logits = self.model.decode(self.features, [[x, y]])[0]
                alpha = (logits > 0).byte().cpu().numpy() * 255
        else:
            m = Image.new("L", (w, h))
            r = max(1, min(w, h) // 5)
            ImageDraw.Draw(m).ellipse((x - r, y - r, x + r, y + r), fill=255)
            alpha = np.array(m)
        self.last_click, self.raw_alpha = key, alpha
        if refine_requested:
            alpha = refine(self.rgb, alpha)
        assert alpha.dtype == np.uint8 and alpha.shape == (h, w)
        base = self.output / (image_id + "_" + uuid.uuid4().hex)
        mask = str(base) + "_mask.png"
        cutout = str(base) + "_rgba.png"
        channel = Image.fromarray(alpha)
        channel.save(mask)
        img = Image.fromarray(self.rgb)
        img.putalpha(channel)
        img.save(cutout)
        return dict(
            image_id=image_id,
            width=w,
            height=h,
            mask=mask,
            rgba=cutout,
            empty=not bool(alpha.any()),
            refined=refine_requested,
        )

    def predict_pet(self, points, previous):
        """Keep the single-result evaluation interface."""
        result = self.predict_options(points, previous)
        if not isinstance(result, Candidates):
            return result
        k = result.recommended
        h, w = self.rgb.shape[:2]
        return (np.unpackbits(result.bits[k], count=h*w).reshape(h, w).astype(bool),
                result.priors[k])

    def predict_options(self, points, previous):
        if self.model is None:
            h, w = self.rgb.shape[:2]
            image = Image.new("L", (w, h))
            draw = ImageDraw.Draw(image)
            for p in sorted(points, key=lambda p: -p.label):
                r = max(1, min(h, w) // (6 if p.label else 12))
                draw.ellipse((p.x-r, p.y-r, p.x+r, p.y+r), fill=p.label)
            return np.asarray(image) > 0, None
        xy = [(p.x, p.y) for p in points]
        labels = [p.label for p in points]
        z, scores, low = self.model.decode_interactive(self.features, xy, labels, previous)
        masks = (z > 0).cpu().numpy()
        k = choose_interactive(masks, scores.cpu().numpy(), points)
        return Candidates.from_model(masks, low, k)

    def select(self, image_id, pet_id, enhance=False):
        if self.editor is None:
            raise ValueError("Load the image first")
        return self.editor.select(image_id, pet_id, enhance)

    def dispatch(self, q):
        if q["op"] == "load":
            return self.load(q["path"])
        if q["op"] == "click":
            return self.click(q["image_id"], q["x"], q["y"], q.get("refine", False))
        if q["op"] == "quit":
            return {"bye": True}
        if q["op"] in EDIT_OPS:
            if self.editor is None:
                raise ValueError("Load the image first")
            return self.editor.dispatch(q)
        raise ValueError("Unknown op")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--decoder", type=Path)
    ap.add_argument("--out", type=Path, help="Writable output directory for this process")
    ap.add_argument(
        "--refine", action="store_true", help="Enable guided alpha in --image mode"
    )
    ap.add_argument("--mock", action="store_true")
    ap.add_argument(
        "--image", type=Path, help="Single-shot CLI mode; also provide --x --y"
    )
    ap.add_argument("--x", type=int)
    ap.add_argument("--y", type=int)
    args = ap.parse_args()
    wire = sys.stdout

    def send(d):
        print(json.dumps(d, ensure_ascii=True), file=wire, flush=True)

    sys.stdin.reconfigure(encoding="utf-8")
    with contextlib.redirect_stdout(sys.stderr):
        try:
            s = Session(worker_output(args.out, args.image is not None), args.device, args.decoder, args.mock)
            if args.image:
                info = s.load(args.image)
                send(
                    dict(
                        ok=True,
                        backend=s.backend,
                        **s.click(info["image_id"], args.x, args.y, args.refine),
                    )
                )
                return
        except Exception as exc:
            send(dict(ok=False, event="error", error=str(exc)))
            raise SystemExit(1)
        send(
            dict(
                ok=True,
                event="ready",
                protocol=1,
                backend=s.backend,
                device=str(s.model.device) if s.model else "cpu",
                can_refine=True,
                can_edit=True, edit_ops=EDIT_OPS, output_dir=str(s.output),
            )
        )
        for line in sys.stdin:
            req_id = None
            try:
                q = json.loads(line)
                req_id = q.get("id")
                result = s.dispatch(q)
                send(dict(ok=True, id=req_id, **result))
                if q["op"] == "quit":
                    break
            except Exception as exc:
                send(dict(ok=False, id=req_id, error=str(exc)))


if __name__ == "__main__":
    main()
