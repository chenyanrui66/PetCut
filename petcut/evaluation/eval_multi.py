"""Evaluate one decoder on COCO MultiPet validation with one-to-one matching."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from auto_worker import AutoSession
from petcut.data_paths import load_roots, stored_path
from petcut.paths import ROOT, decoder_path, project_input

def match(scores,threshold):
    assigned={}
    def add(i,seen):
        for j in np.argsort(-scores[i]):
            if j in seen or scores[i,j]<threshold:
                continue
            seen.add(j)
            if j not in assigned or add(assigned[j],seen):
                assigned[j]=i
                return True
        return False
    return sum(add(i,set()) for i in range(len(scores)))

def mask(p):
    with Image.open(p) as im:
        return np.array(im)>0

def evaluate_image(session, root, data, row):
    gt = np.stack([mask(data / p) for p in row["masks"]])
    pets = session.load(root / row["image"])["pets"]
    scores = np.zeros((len(pets), len(gt)))
    merge = 0
    for i, pet in enumerate(pets):
        pred = mask(pet["mask"])
        inter = (gt & pred).sum((1, 2))
        scores[i] = inter / (gt | pred).sum((1, 2))
        merge += int((inter / gt.sum((1, 2)) >= .75).sum() >= 2)
    n = len(gt)
    a, b = [match(scores, t) for t in (.5, .75)]
    return dict(
        image=row["image"], gt=n, pred=len(pets), empty=int(not pets),
        short=int(len(pets) < n), tp50=a, tp75=b, all50=int(a == n),
        all75=int(b == n), two50=int(a >= 2), merge=merge,
        points=json.dumps([p["point"] for p in pets]),
        masks=json.dumps([Path(p["mask"]).name for p in pets]),
        iou=json.dumps(scores.tolist()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", type=decoder_path, help="Decoder checkpoint (default: pretrained MobileSAM)")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--data", type=project_input, default=ROOT / "prepared", help="Prepared index and masks")
    parser.add_argument("--coco", type=project_input, help="Override COCO image root from roots.json")
    parser.add_argument("--limit", type=int, help="Check only the first N MultiPet images")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.decoder and not args.decoder.is_file():
        parser.error(f"Decoder not found: {args.decoder}")
    data, out = args.data, args.out
    root = args.coco or Path(load_roots(data)["coco"])
    index = json.loads((data / "val.json").read_text(encoding="utf8"))
    rows = [r for r in index if r["source"] == "coco"]
    if not rows:
        parser.error(f"No COCO validation images in {data / 'val.json'}")
    total = len(rows)
    rows = rows[:args.limit]
    if not (root / rows[0]["image"]).is_file():
        parser.error(f"Check --coco image root: {root}")
    out.mkdir(parents=True, exist_ok=False)
    session = AutoSession(out, decoder=args.decoder)
    print(session.model.device, len(rows), "images", args.decoder or "pretrained", flush=True)
    stats = []
    with (out / "results.csv").open("w", newline="", encoding="utf8") as f:
        for i, row in enumerate(rows, 1):
            result = evaluate_image(session, root, data, row)
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            stats.append(result)
            if i % 10 == 0 or i == len(rows):
                print(i, "/", len(rows), flush=True)
    counts = {k: sum(r[k] for r in stats) for k, v in stats[0].items() if isinstance(v, int)}
    summary = dict(
        split="val", policy="yolo" if session.model.multimask else "single", dataset="COCO MultiPet", partial=len(rows) < total,
        decoder=stored_path(args.decoder, out) if args.decoder else None,
        multimask=session.model.multimask, device=str(session.model.device),
        count=len(stats), **counts,
        recall50=counts["tp50"] / counts["gt"], recall75=counts["tp75"] / counts["gt"],
        all50_rate=counts["all50"] / len(stats), all75_rate=counts["all75"] / len(stats),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary)

if __name__=='__main__':
    main()
