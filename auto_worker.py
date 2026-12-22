"""Optional PetCut auto mode. Same line-delimited JSON transport as worker.py."""

import argparse
import contextlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from worker import Session
from petcut.paths import ROOT, worker_output
from petcut.interaction import Candidates, EDIT_OPS
from petcut.selection import choose


class AutoSession(Session):
    def __init__(self, output, device="auto", decoder=None, mock=False):
        super().__init__(output, device, decoder, mock)
        if not mock:
            from petcut.locator import Locator

            self.torch.set_num_threads(min(4, self.torch.get_num_threads()))
            self.locator = Locator()

    def candidates(self, dets):
        """Compatibility iterator for callers inspecting all three proposals."""
        for j in range(0, len(dets), 4):
            pts = [d["point"] for d in dets[j:j + 4]]
            with self.torch.no_grad():
                z, scores = self.model.decode_candidates(self.features, pts)
                masks = (z > 0).cpu().numpy()
                del z
            yield from zip(masks, scores.cpu().numpy())

    def _predictions(self, dets, keep_logits):
        if self.model:
            for j in range(0, len(dets), 4):
                batch = dets[j:j + 4]
                pts = [d["point"] for d in batch]
                z, scores, low = self.model.initial_predictions(self.features, pts)
                masks = (z > 0).cpu().numpy()
                del z
                scores = scores.cpu().numpy()
                for i, d in enumerate(batch):
                    k = choose(masks[i], scores[i], d["coarse"]) if self.model.multimask else 0
                    options = Candidates.from_model(masks[i], low[i:i+1], k) if keep_logits else None
                    yield masks[i, k], options
        else:
            h, w = self.rgb.shape[:2]
            r = max(1, min(h, w) // 6)
            for d in dets:
                x, y = d["point"]
                a = Image.new("L", (w, h))
                ImageDraw.Draw(a).ellipse((x-r, y-r, x+r, y+r), fill=1)
                yield np.asarray(a) > 0, None

    def masks(self, dets):
        for mask, _ in self._predictions(dets, keep_logits=False):
            yield mask

    def load(self, path):
        # Keep the prior session usable if detection or mask generation fails.
        previous = vars(self).copy()
        try:
            info = super().load(path)
            return self._initialize(info)
        except Exception:
            vars(self).clear()
            vars(self).update(previous)
            raise

    def _initialize(self, info):
        h, w = self.rgb.shape[:2]
        if not self.model:
            ds = [
                dict(point=[x, h // 2], species="mock",
                     confidence=1.0, locator_area=1)
                for x in (w // 4, w * 3 // 4)
            ]
        else:
            ds = self.locator.locate(self.rgb, with_masks=self.model.multimask)
        pets, ranks = [], []
        for d, (mask, options) in zip(ds, self._predictions(ds, keep_logits=True)):
            x, y = d["point"]
            if not mask[y, x]:
                continue
            pets.append(self.editor.register(d, mask, None, options=options))
            ranks.append(d["locator_area"] * d["confidence"])
        default = max(range(len(pets)), key=ranks.__getitem__, default=None)
        return dict(**info, pets=pets, default_id=default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--decoder", type=Path)
    ap.add_argument("--out", type=Path, help="Writable output directory for this process")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--refine", action="store_true")
    args = ap.parse_args()
    stream = sys.stdout
    sys.stdin.reconfigure(encoding="utf-8")

    def reply(**data):
        print(json.dumps(data), file=stream, flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        try:
            s = AutoSession(worker_output(args.out, args.image is not None), args.device, args.decoder, args.mock)
            if args.image:
                r = s.load(args.image)
                for obj in r["pets"]:
                    obj.update(
                        s.select(r["image_id"], obj["pet_id"], args.refine))
                reply(ok=True, **r)
                return
        except Exception as e:
            reply(ok=False, event="error", error=str(e))
            raise SystemExit(1)
        reply(
            ok=True,
            event="ready",
            protocol=1,
            backend=s.backend,
            device=str(s.model.device) if s.model else "cpu",
            can_refine=True,
            can_auto=True,
            can_edit=True, edit_ops=EDIT_OPS, output_dir=str(s.output),
        )
        for line in sys.stdin:
            key = None
            try:
                q = json.loads(line)
                key = q.get("id")
                reply(ok=True, id=key, **s.dispatch(q))
                if q["op"] == "quit":
                    break
            except Exception as e:
                reply(ok=False, id=key, error=str(e))


if __name__ == "__main__":
    main()
