"""Index original images and convert instance targets to single-channel PNGs."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from petcut.data_paths import stored_roots
from petcut.paths import ROOT


def split_breeds(lines):
    groups = defaultdict(list)
    for line in lines:
        name, breed, *_ = line.split()
        groups[int(breed)].append(name)
    rng = random.Random(42)
    n = sum(map(len, groups.values()))
    quotas = {k: len(v) // 10 for k, v in groups.items()}
    for k in sorted(groups, key=lambda k: (-(len(groups[k]) % 10), k))[
        : round(n * 0.1) - sum(quotas.values())
    ]:
        quotas[k] += 1
    for k, names in sorted(groups.items()):
        rng.shuffle(names)
        for i, name in enumerate(names):
            yield ("val" if i < quotas[k] else "train"), name


def oxford(root, split, name):
    img = root / "images" / (name + ".jpg")
    with Image.open(root / "annotations" / "trimaps" / (name + ".png")) as f:
        t = np.asarray(f)
    if t.ndim != 2 or not np.isin(t, [1, 2, 3]).all():
        raise ValueError(f"Invalid trimap: {name}")
    return img, [(name, np.where(t == 3, 255, t == 1).astype("uint8"))]


def prepare(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    rows = {s: [] for s in ["train", "val", "test"]}
    roots = {"ox": args.ox.resolve(), "coco": args.coco.resolve()}
    skipped = []

    def add(src, split, img, targets):
        if not img.is_file():
            if args.allow_partial:
                skipped.append(str(img))
                return
            raise FileNotFoundError(
                f"{img} missing. Check data folders / finish downloading."
            )
        with Image.open(img) as f:
            size = f.size
            f.load()
        masks = []
        for ident, mask in targets:
            if mask.shape != size[::-1]:
                raise ValueError(f"Size mismatch: {img}, {mask.shape} vs {size}")
            if not (mask == 1).any():
                skipped.append("Empty mask: " + str(ident))
                continue
            rel = f"masks/{src}/{ident}.png"
            (out / rel).parent.mkdir(exist_ok=True, parents=True)
            Image.fromarray(mask).save(out / rel, compress_level=2)
            masks.append(rel)
        if len(masks) >= (2 if src == "coco" else 1):
            rows[split].append(
                dict(
                    source=src,
                    image=img.relative_to(roots[src]).as_posix(),
                    masks=masks,
                )
            )
        else:
            skipped.append("No usable target set: " + str(img))

    ox = roots["ox"]
    lines = (ox / "annotations/trainval.txt").read_text().splitlines()
    pairs = list(split_breeds(lines)) + [
        ("test", x.split()[0])
        for x in (ox / "annotations/test.txt").read_text().splitlines()
    ]
    for split, name in pairs:
        add("ox", split, *oxford(ox, split, name))
    for split in ("train", "val"):
        coco = COCO(str(roots["coco"] / f"annotations/instances_{split}2017.json"))
        for i, im in coco.imgs.items():
            img = roots["coco"] / (split + "2017") / im["file_name"]
            anns = [
                a
                for a in coco.imgToAnns[i]
                if a["category_id"] in (17, 18)
                and not a["iscrowd"]
                and a.get("segmentation")
            ]
            if len(anns) >= 2:
                add(
                    "coco",
                    split,
                    img,
                    ((a["id"], coco.annToMask(a).astype("uint8")) for a in anns),
                )
    for split, entries in rows.items():
        for s in roots:
            subset = [r for r in entries if r["source"] == s]
            if subset:
                print(
                    split,
                    s,
                    len(subset),
                    "images",
                    sum(len(r["masks"]) for r in subset),
                    "instances",
                )
            elif split != "test":
                raise ValueError(f"Empty {split} / {s}")
        (out / f"{split}.json").write_text(json.dumps(entries), encoding="utf8")
    (out / "skipped.txt").write_text("\n".join(skipped), encoding="utf8")
    (out / "roots.json").write_text(
        json.dumps(stored_roots(roots, out), indent=2), encoding="utf8"
    )
    print("Skipped items:", len(skipped), "See", out / "skipped.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ox", type=Path, default=ROOT / "data/Oxford")
    ap.add_argument("--coco", type=Path, default=ROOT / "data/MultiPet")
    ap.add_argument("--out", type=Path, default=ROOT / "prepared")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Only for smoke tests with partial images",
    )
    prepare(ap.parse_args())
