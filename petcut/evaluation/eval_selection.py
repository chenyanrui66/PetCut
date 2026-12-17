"""Validate automatic single-pet cutouts on the prepared Oxford validation set."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from auto_worker import AutoSession
from petcut.data_paths import load_roots, stored_path
from petcut.paths import ROOT, decoder_path, project_input
from petcut.selection import SAM_WEIGHT


def main(args):
    data, out = args.data, args.out
    root = Path(load_roots(data)["ox"])
    rows = [r for r in json.loads((data / "val.json").read_text(encoding="utf8"))
            if r["source"] == "ox"]
    if not rows or not args.decoder.is_file():
        raise ValueError("Check Oxford validation index and decoder path")
    out.mkdir(parents=True, exist_ok=False)
    session = AutoSession(out, decoder=args.decoder)
    if not session.model.multimask:
        raise ValueError("Expected a multi-mask checkpoint")
    scores = []
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "returned", "iou", "dice"])
        for i, row in enumerate(rows, 1):
            with Image.open(data / row["masks"][0]) as im:
                y = np.array(im)
            gt = y == 1
            result = session.load(root / row["image"])
            pred = np.zeros_like(gt)
            if result["default_id"] is not None:
                pet = result["pets"][result["default_id"]]
                with Image.open(pet["mask"]) as im:
                    pred = (np.asarray(im) > 0) & (y != 255)
            inter = int((gt & pred).sum())
            iou = inter / int((gt | pred).sum())
            dice = 2 * inter / int(gt.sum() + pred.sum())
            scores.append((iou, dice))
            writer.writerow([row["image"], int(bool(result["pets"])), iou, dice])
            if i % 50 == 0:
                print(i, "/", len(rows), flush=True)
    summary = dict(split="val", dataset="Oxford", count=len(rows), policy="yolo",
                   sam_weight=SAM_WEIGHT, decoder=stored_path(args.decoder, out),
                   miou=np.mean(scores, axis=0)[0], dice=np.mean(scores, axis=0)[1],
                   high=sum(iou >= .9 for iou, _ in scores))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", type=decoder_path, required=True)
    parser.add_argument("--data", type=project_input, default=ROOT / "prepared")
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
