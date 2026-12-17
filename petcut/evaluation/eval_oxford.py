"""Evaluate default automatic cutouts on Oxford test images."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
import numpy as np
from PIL import Image
from petcut.training.prepare import oxford
from petcut.data_paths import stored_path
from petcut.paths import BASE, ROOT, WEIGHTS, decoder_path, project_input
from auto_worker import AutoSession

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", type=decoder_path, help="Decoder checkpoint (default: pretrained MobileSAM)")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--ox", type=project_input, default=ROOT / "data/Oxford", help="Oxford image and annotation root")
    parser.add_argument("--limit", type=int, help="Check only the first N official test images")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.decoder and not args.decoder.is_file():
        parser.error(f"Decoder not found: {args.decoder}")
    out, ox = args.out, args.ox
    lines = (ox / "annotations/test.txt").read_text().splitlines()
    names = [line.split()[0] for line in lines if line.strip()]
    total = len(names)
    names = names[:args.limit]
    out.mkdir(parents=True, exist_ok=False)
    files = [BASE, WEIGHTS]
    if args.decoder:
        files.append(args.decoder)
    hashes = {}
    for p in files:
        shutil.copy2(p, out / p.name)
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "sha256.json").write_text(json.dumps(hashes, indent=2))
    session = AutoSession(out, decoder=args.decoder)
    print(session.model.device, len(names), "images", args.decoder or "pretrained", flush=True)
    scores, skipped = [], []
    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name","candidates","point","iou","dice","mask"])
        for name in names:
            path, targets = oxford(ox, "test", name)
            y = targets[0][1]
            gt = y == 1
            if not gt.any():
                skipped.append(name)
                continue
            r = session.load(path)
            pet = next((p for p in r["pets"] if p["pet_id"] == r["default_id"]), None)
            pred = np.zeros_like(gt)
            mask = ""
            if pet:
                mask = Path(pet["mask"]).name
                with Image.open(pet["mask"]) as im:
                    pred = (np.asarray(im)>0) & (y!=255)
            inter = int((gt & pred).sum())
            iou = inter / int((gt | pred).sum())
            dice = 2*inter / int(gt.sum()+pred.sum())
            scores.append((int(bool(pet)),iou,dice,int(iou>=0.9)))
            writer.writerow([name,len(r["pets"]),pet["point"] if pet else "",iou,dice,mask])
            if len(scores)%50 == 0:
                f.flush()
                print(len(scores), np.mean(scores,axis=0),flush=True)
    if not scores:
        raise ValueError("No labeled foreground in the selected test images")
    hits,iou,dice,high = np.sum(scores,axis=0).tolist()
    summary = dict(split="test", policy="yolo" if session.model.multimask else "single", partial=len(names) < total, multimask=session.model.multimask,
                   decoder=stored_path(args.decoder, out) if args.decoder else None,
                   device=str(session.model.device),count=len(scores),skipped=skipped,
                   returned=int(hits),mean_iou=iou/len(scores),mean_dice=dice/len(scores),iou_ge_90=int(high))
    (out / "summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__ == "__main__":
    main()
