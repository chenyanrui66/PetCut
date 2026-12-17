"""Sweep SAM/YOLO reranking on the same proposals for both validation sets."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from auto_worker import AutoSession
from petcut.data_paths import load_roots
from petcut.paths import ROOT, decoder_path, project_input
from petcut.evaluation.eval_multi import mask, match
from petcut.evaluation.metrics import save_csv
from petcut.selection import SAM_WEIGHT, choose


def evaluate(session, root, data, row, weights):
    ox = row["source"] == "ox"
    with Image.open(root / row["image"]) as im:
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    if ox:
        with Image.open(data / row["masks"][0]) as im:
            label = np.array(im)
        gt = (label == 1)[None]
    else:
        gt = np.stack([mask(data / p) for p in row["masks"]])
    ds = session.locator.locate(rgb, with_masks=True)
    session.features = session.model.encode(rgb) if ds else None
    proposals = []
    for d, (masks, scores) in zip(ds, session.candidates(ds)):
        coarse = d["coarse"]
        overlap = (masks & coarse).sum((1, 2)) / np.maximum((masks | coarse).sum((1, 2)), 1)
        choices = {w: int((w * scores + (1 - w) * overlap).argmax()) for w in weights}
        assert choices[SAM_WEIGHT] == choose(masks, scores, coarse)
        x, y = d["point"]
        valid = masks[:, y, x]
        if ox:
            masks = masks & (label != 255)
        ious = np.stack([(gt & m).sum((1, 2)) / (gt | m).sum((1, 2)) for m in masks])
        proposals.append((choices, valid, d["locator_area"] * d["confidence"], ious))

    for w in weights:
        indices = [choices[w] for choices, *_ in proposals]
        kept = [(rank, ious[k]) for k, (_, valid, rank, ious) in zip(indices, proposals)
                if valid[k]]
        result = dict(source=row["source"], image=row["image"], sam=w,
                      choices=json.dumps(indices), pred=len(kept), iou="", dice="",
                      gt="", tp50="", tp75="")
        if ox:
            iou = max(kept, key=lambda p: p[0])[1][0] if kept else 0.
            result.update(iou=iou, dice=2 * iou / (1 + iou))
        else:
            matrix = np.array([v for _, v in kept]).reshape(-1, len(gt))
            result.update(gt=len(gt), tp50=match(matrix, .5), tp75=match(matrix, .75))
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decoder", type=decoder_path, default=ROOT / "runs/multi/best.pt")
    parser.add_argument("--data", type=project_input, default=ROOT / "prepared")
    args = parser.parse_args()
    roots = load_roots(args.data)
    rows = json.loads((args.data / "val.json").read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=False)
    session = AutoSession(args.out, decoder=args.decoder)
    if not session.model.multimask:
        raise ValueError("Expected a multi-mask checkpoint")
    weights = sorted({i / 100 for i in range(0, 101, 5)} | {SAM_WEIGHT})
    results = []
    for i, row in enumerate(rows, 1):
        results.extend(evaluate(session, Path(roots[row["source"]]), args.data, row, weights))
        if i % 50 == 0:
            print(i, "/", len(rows), flush=True)
    save_csv(args.out / "results.csv", results)
    summary = []
    for w in weights:
        ox, coco = [[r for r in results if r["sam"] == w and r["source"] == s]
                    for s in ("ox", "coco")]
        gt = sum(r["gt"] for r in coco)
        summary.append(dict(sam=w, yolo=round(1-w, 8), oxford=len(ox),
                            miou=np.mean([r["iou"] for r in ox]),
                            dice=np.mean([r["dice"] for r in ox]),
                            high=sum(r["iou"] >= .9 for r in ox), coco=len(coco), gt=gt,
                            recall50=sum(r["tp50"] for r in coco)/gt,
                            recall75=sum(r["tp75"] for r in coco)/gt,
                            all50=np.mean([r["tp50"] == r["gt"] for r in coco])))
    save_csv(args.out / "summary.csv", summary)
    print("Best Oxford mIoU:", max(summary, key=lambda r: r["miou"]))


if __name__ == "__main__":
    main()
