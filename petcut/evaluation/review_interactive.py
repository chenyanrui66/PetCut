"""Re-score saved masks, check paired runs and make selected offline diagnostic panels."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

from petcut.data_paths import load_review_config
from petcut.paths import project_input
from petcut.evaluation.metrics import score, save_csv


def table(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def panel(path, row, cfg, label, predictions):
    with Image.open(Path(cfg["roots"][row["source"]]) / row["image"]) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
    width, height = 320, 285
    sheet = Image.new("RGB", (4*width+40, height+136), "#132334")
    d = ImageDraw.Draw(sheet)
    def font(size):
        for name in ("arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
        return ImageFont.load_default()
    title = f'{row["image"]}   /   target {row["target"]}   /   {row["error"]}   /   {row["action"]}'
    d.text((20, 15), title, font=font(21), fill="white")
    items = [("Input + click", rgb)]
    for key, text in [("base", "Automatic"), ("fresh", "No history"), ("history", "History")]:
        m = predictions[key]
        a = np.full((*label.shape, 3), (33, 52, 70), dtype=np.uint8)
        a[(label == 1) & m] = (230, 244, 248)
        a[(label == 1) & ~m] = (245, 169, 72)
        a[(label == 0) & m] = (239, 83, 110)
        a[label == 255] = (92, 106, 122)
        items.append((f"{text}    {float(row[key]):.3f}", Image.fromarray(a)))
    for i, (name, image) in enumerate(items):
        image.thumbnail((width-10, height))
        left = i*width + 20
        x0 = left + (width-image.width)//2
        y0 = 56 + (height-image.height)//2
        sheet.paste(image, (x0, y0))
        d.text((left+width//2, height+74), name, fill="white", font=font(19), anchor="mm")
        if i == 0 and row["x"]:
            x = x0 + (int(row["x"])+.5)*image.width/label.shape[1]
            y = y0 + (int(row["y"])+.5)*image.height/label.shape[0]
            d.ellipse((x-7, y-7, x+7, y+7), fill="#ff3760" if row["action"] == "negative"
                      else "#24d597", outline="white", width=2)
    for i, (text, color) in enumerate([("Correct foreground", "#e6f4f8"),
                                      ("Missed", "#f5a948"), ("Extra", "#ef536e"),
                                      ("Ignored", "#5c6a7a")]):
        x = 160 + i*280
        d.rectangle((x, height+103, x+13, height+116), fill=color)
        d.text((x+22, height+100), text, font=font(16), fill="white")
    path.parent.mkdir(exist_ok=True, parents=True)
    sheet.save(path)


def bootstrap(rows, a, b):
    # Cluster by image, keeping all its target instances in the same resample.
    groups = {}
    for r in rows:
        groups.setdefault(r["image"], []).append(float(r[b])-float(r[a]))
    sums = np.array([sum(v) for v in groups.values()])
    n = np.array([len(v) for v in groups.values()])
    draws = np.random.default_rng(42).integers(len(groups), size=(2000, len(groups)))
    delta = sums[draws].sum(1)/n[draws].sum(1)
    lo, hi = np.quantile(delta, [.025, .975])
    return dict(before=a, after=b, n=len(rows), images=len(n), delta=sums.sum()/n.sum(),
                low95=lo, high95=hi)


def review(out, data=None):
    cfg = load_review_config(out, data)
    rows = table(out / "details.csv")
    trials = table(out / "trials.csv")
    def uid(r):
        return (r["image"], r["target"])
    by_target = {}
    for t in trials:
        by_target.setdefault(uid(t), []).append(t)
    if len(set(map(uid, rows))) != len(rows) or len(set(r["image"] for r in rows)) != cfg["samples"]:
        raise ValueError("Missing or duplicate records")

    examples = {}
    for action in ("positive", "negative", "move", "new", "merge", "failure"):
        group = [r for r in rows if r["action"] == action or r["error"] == action]
        if action == "failure":
            group = [r for r in rows if float(r["history"]) < float(r["base"])]
        elif action != "move":
            group = [r for r in group if float(r["history"]) > float(r["base"])]
        group.sort(key=lambda r: float(r["history"])-float(r["base"]))
        if group:
            middle = (len(group)-1)//2 if action != "failure" else len(group)//2
            for rank, r in enumerate([group[0 if action == "failure" else -1], group[middle]]):
                examples.setdefault(uid(r), []).append((action, rank))

    cases = []
    for r in rows:
        with Image.open(Path(cfg["data"]) / r["mask"]) as im:
            label = np.array(im)
        with np.load(out / r["archive"]) as data:
            predictions = {k: np.unpackbits(data[k], count=label.size).reshape(label.shape) > 0
                           for k in ("base", "fresh", "history")}
        for key, mask in predictions.items():
            if score(mask, label) != float(r[key]):
                raise ValueError(f"Score mismatch {uid(r)} {key}")
        trials_for_target = by_target.get(uid(r), [])
        for mode in ("fresh", "history"):
            candidates = [t for t in trials_for_target if t["mode"] in (mode, "shared")]
            selected = [t for t in candidates if t["selected"] == "True"]
            if r["action"] != "keep":
                if len(selected) != 1 or any(selected[0][k] != r[k] for k in ("action", "x", "y")):
                    raise ValueError(f"Unpaired action {uid(r)}")
                if selected[0]["iou"] != r[mode]:
                    raise ValueError("Policy score mismatch")
            elif r[mode] != r["base"]:
                raise ValueError("Keep changed score")
            if cfg["oracle"]:
                best = max([float(r["base"])] + [float(t["iou"]) for t in candidates])
                if best != float(r["oracle_"+mode]):
                    raise ValueError("Oracle score mismatch")
        for action, rank in examples.get(uid(r), []):
            path = out / "examples" / action / f"{rank}.png"
            panel(path, r, cfg, label, predictions)
            cases.append(dict(file=path.relative_to(out).as_posix(), **r))
    save_csv(out / "examples.csv", cases)
    intervals = []
    for source in ("all", "ox", "coco"):
        subset = [r for r in rows if source == "all" or r["source"] == source]
        for group in ("all", "matched", "points", "positive", "negative"):
            pool = [r for r in subset if group == "all" or
                    (group == "matched" and r["action"] != "new") or
                    (group == "points" and r["action"] in ("positive", "negative")) or
                    group == r["action"]]
            for a, b in (("base", "fresh"), ("base", "history"), ("fresh", "history")):
                if pool:
                    intervals.append(dict(source=source, sample=group, **bootstrap(pool, a, b)))
    save_csv(out / "paired.csv", intervals)
    # Exploratory strata only. These boundaries never influence simulated actions.
    strata = []
    for action in ("points", "positive", "negative"):
        for lo, hi in [(0, .70), (.70, .85), (.85, .95), (.95, 1.0), (0, 1.0)]:
            pool = [r for r in rows if r["action"] in ("positive", "negative")
                    and (action == "points" or r["action"] == action)
                    and lo <= float(r["base"]) < hi]
            if pool:
                scores = np.array([[float(r[k]) for k in ("base", "fresh", "history")]
                                   for r in pool])
                delta = scores[:, 2] - scores[:, 0]
                strata.append(dict(action=action, lo=lo, hi=hi, n=len(pool),
                                   base=scores[:, 0].mean(), fresh=scores[:, 1].mean(),
                                   history=scores[:, 2].mean(), delta=delta.mean(),
                                   median=np.median(delta), improved=int(sum(delta > 0)),
                                   drop_gt10pp=int(sum(delta < -.10)),
                                   drop_gt25pp=int(sum(delta < -.25))))
    save_csv(out / "quality.csv", strata)
    print(f"Verified {len(rows)} records, {len(trials)} trials, {len(cases)} example panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=project_input)
    parser.add_argument("--data", type=project_input, help="Override historical paths with this prepared directory")
    args = parser.parse_args()
    review(args.out, args.data)
