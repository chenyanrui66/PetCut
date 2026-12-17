"""Resumable paired evaluation of PetCut checkpoints."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from auto_worker import AutoSession
from petcut.evaluation.eval_multi import mask, match
from petcut.data_paths import load_roots
from petcut.paths import BASE, ROOT, WEIGHTS, project_input


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(out, versions, rows, sizes):
    lines = ["|模型|Oxford mIoU|Dice|IoU ≥ 0.90|多宠物召回率@0.5|召回率@0.75|整图匹配@0.5|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    stats = {}
    for v in versions:
        ox = [r for r in rows.values() if r["version"] == v and r["source"] == "ox"]
        co = [r for r in rows.values() if r["version"] == v and r["source"] == "coco"]
        if (len(ox), len(co)) != sizes:
            continue
        n = sum(r["gt"] for r in co)
        s = dict(oxford_test=len(ox), returned=sum(r["pred"] > 0 for r in ox),
                 mean_iou=np.mean([r["iou"] for r in ox]), mean_dice=np.mean([r["dice"] for r in ox]),
                 iou_ge_90=sum(r["iou"] >= .9 for r in ox),
                 coco_val=len(co), gt=n, pred=sum(r["pred"] for r in co))
        for t in (50, 75):
            s[f"recall{t}"] = sum(r[f"tp{t}"] for r in co) / n
            s[f"all{t}_rate"] = sum(r[f"tp{t}"] == r["gt"] for r in co) / len(co)
        stats[v] = s
        lines.append(("|"+v+"|{mean_iou:.2%}|{mean_dice:.2%}|{iou_ge_90}|"
                      "{recall50:.2%}|{recall75:.2%}|{all50_rate:.2%}|").format(**s))
    if stats:
        (out/"summary.json").write_text(json.dumps(stats, indent=2))
        (out/"comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        print(*lines, sep="\n", flush=True)


@torch.inference_mode()
def main(args):
    out, data = args.out, args.data
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    roots = load_roots(data)
    co = [r for r in json.loads((data/"val.json").read_text()) if r["source"] == "coco"]
    ox = json.loads((data/"test.json").read_text())
    official = {r.split()[0] for r in (Path(roots["ox"])/"annotations/test.txt").read_text().splitlines() if r.strip()}
    names = {Path(r["image"]).stem for r in ox}
    assert names <= official and len(names) == len(ox)
    for name in official - names:
        with Image.open(Path(roots["ox"])/"annotations/trimaps"/(name+".png")) as im:
            assert not (np.asarray(im) == 1).any()
    if args.per_breed:
        import random
        groups = {}
        for line in (Path(roots["ox"])/"annotations/test.txt").read_text().splitlines():
            name, breed, *_ = line.split()
            if name in names:
                groups.setdefault(int(breed), []).append(name)
        rng = random.Random(42)
        selected = {name for k in sorted(groups) for name in rng.sample(groups[k], args.per_breed)}
        ox = [r for r in ox if Path(r["image"]).stem in selected]
    images = co + ox
    print("COCO val", len(co), "Oxford test", len(ox), "empty", sorted(official-names), flush=True)
    meta = out/"weights.json"
    hashes = json.loads(meta.read_text()) if meta.exists() else {}
    def record(key, path):
        digest = sha(path)
        if hashes.setdefault(key, digest) != digest:
            raise ValueError(f"Changed input: {key}")
        meta.write_text(json.dumps(hashes, indent=2))
    record("V0", BASE)
    record("locator", WEIGHTS)
    record("V1", args.v1)
    for p in ("val.json", "test.json"):
        record(p, data/p)
    record("runner", Path(__file__))
    config = dict(policy="yolo", device=args.device, per_breed=args.per_breed, seed=42, images=[r["image"] for r in images])
    manifest = out/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Use a new directory for a different sample or device")
    manifest.write_text(json.dumps(config,indent=2))
    session = AutoSession(out, device=args.device)
    models = {"V0": session.model, "V1": type(session.model)(args.device, args.v1)}
    rows = {}
    results = out/"results.csv"
    if results.exists():
        with results.open(newline="") as f:
            for row in csv.DictReader(f):
                for key in ("gt","pred","tp50","tp75"):
                    row[key] = int(row[key])
                for key in ("iou","dice"):
                    row[key] = float(row[key])
                rows[row["version"], row["image"]] = row
    with results.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames="version source image gt pred tp50 tp75 iou dice".split())
        if not stream.tell():
            writer.writeheader()
        while True:
            for i, item in enumerate(images, 1):
                if "V2" not in models and (i == 1 or i % 25 == 0):
                    log = (args.v2/"log.jsonl").read_text().splitlines()
                    if log and json.loads(log[-1])["epoch"] >= args.epochs:
                        ck = args.v2/"best.pt"
                        record("V2", ck)
                        models["V2"] = type(session.model)(args.device, ck)
                        assert models["V2"].multimask
                        print("Loaded final V2 best.pt", flush=True)
                source, name = item["source"], item["image"]
                pending = [v for v in models if (v,name) not in rows]
                if not pending:
                    continue
                with Image.open(Path(roots[source])/name) as im:
                    session.rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
                dets = session.locator.locate(session.rgb, with_masks=True)
                if dets:
                    session.features = models["V0"].encode(session.rgb)
                labels = np.stack([np.asarray(Image.open(data/p)) for p in item["masks"]])
                gt = labels == 1
                for v in pending:
                    session.model = models[v]
                    pets = [(d["locator_area"]*d["confidence"], m)
                            for d,m in zip(dets, session.masks(dets)) if m[d["point"][1], d["point"][0]]]
                    row = dict(version=v, source=source, image=name, gt=len(gt), pred=len(pets),
                               tp50=0, tp75=0, iou=0., dice=0.)
                    if source == "ox" and pets:
                        m = max(pets, key=lambda p:p[0])[1] & (labels[0]!=255)
                        inter = int((gt[0]&m).sum())
                        row.update(iou=inter/int((gt[0]|m).sum()), dice=2*inter/int(gt.sum()+m.sum()))
                    elif source == "coco":
                        scores = np.zeros((len(pets),len(gt)))
                        for j, (_,m) in enumerate(pets):
                            scores[j] = (gt&m).sum((1,2))/(gt|m).sum((1,2))
                        row.update(tp50=match(scores,.5), tp75=match(scores,.75))
                    writer.writerow(row)
                    rows[v,name] = row
                stream.flush()
                if i % 50 == 0 or i in (1,len(co),len(images)):
                    print(time.strftime("%H:%M:%S"), i, "/", len(images), "rows", len(rows), flush=True)
            report(out, models, rows, (len(ox),len(co)))
            if len(rows) == 3*len(images):
                return
            if "V2" not in models:
                print("Waiting for training", flush=True)
                while json.loads((args.v2/"log.jsonl").read_text().splitlines()[-1])["epoch"] < args.epochs:
                    time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=project_input,default=ROOT/"prepared")
    parser.add_argument("--v1",type=project_input,required=True)
    parser.add_argument("--v2",type=project_input,required=True)
    parser.add_argument("--epochs",type=int,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--per-breed",type=int)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
