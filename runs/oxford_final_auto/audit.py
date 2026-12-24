"""Recompute published Oxford metrics from counts, optionally checking masks."""
import argparse
import csv
import json
import statistics as st
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stats(rows):
    ious = [float(r["iou"]) for r in rows]
    returned = [float(r["iou"]) for r in rows if r["mask"]]
    low = [r for r in rows if r["mask"] and float(r["iou"]) < 0.5]
    return dict(
        n=len(rows), mean=st.mean(ious), median=st.median(ious),
        dice=st.mean(float(r["dice"]) for r in rows),
        high=sum(x >= 0.9 for x in ious), low=sum(x < 0.5 for x in ious),
        none=len(rows) - len(returned),
        fn_major=sum(int(r["fn"]) > int(r["fp"]) for r in low),
        fp_major=sum(int(r["fp"]) > int(r["fn"]) for r in low),
        returned_mean=st.mean(returned) if returned else None,
    )


def pixel_counts(row, directory, ox):
    import numpy as np
    from PIL import Image

    with Image.open(ox / "annotations/trimaps" / (row["name"] + ".png")) as im:
        t = np.asarray(im)
    pred = np.zeros_like(t, dtype=bool)
    if row["mask"]:
        with Image.open(directory / row["mask"]) as im:
            pred = np.asarray(im) > 0
    if pred.shape != t.shape or not np.isin(t, [1, 2, 3]).all():
        raise ValueError(row["name"])
    return (int((t == 1).sum()), int((pred & (t != 3)).sum()), int((pred & (t == 1)).sum()))


def calculate(directory, ox=None):
    rows = read_csv(directory / "results.csv")
    if len(rows) != 3669 or len({r["name"] for r in rows}) != 3669:
        raise ValueError("Expected 3669 distinct images")
    if ox:
        lines = (ox / "annotations/test.txt").read_text().splitlines()
        if [s.split()[:3] for s in lines if s.strip()] != [
            [r["name"], r["breed"], r["species"]] for r in rows
        ]:
            raise ValueError("Official test list mismatch")

    valid, excluded = [], []
    for r in rows:
        gt, pred, tp = (int(r[k]) for k in ("gt", "pred", "intersection"))
        count = int(r["returned"])
        if not (0 <= tp <= min(gt, pred) and count >= 0 and r["species"] in ("1", "2")):
            raise ValueError(r["name"])
        if bool(count) != bool(r["mask"]) or (not count and pred):
            raise ValueError(r["name"])
        if ox and pixel_counts(r, directory, ox) != (gt, pred, tp):
            raise ValueError("Pixel counts differ for " + r["name"])
        if not gt:
            if r["iou"] or r["dice"]:
                raise ValueError(r["name"])
            excluded.append(r["name"])
            continue
        if float(r["iou"]) != tp / (gt + pred - tp) or float(r["dice"]) != 2 * tp / (gt + pred):
            raise ValueError("Scores differ for " + r["name"])
        valid.append(dict(r, fp=str(pred - tp), fn=str(gt - tp)))

    summary = dict(total=len(rows), excluded=excluded, all=stats(valid),
                   cat=stats([r for r in valid if r["species"] == "1"]),
                   dog=stats([r for r in valid if r["species"] == "2"]))
    low = sorted((r for r in valid if float(r["iou"]) < 0.5), key=lambda r: float(r["iou"]))
    return summary, low


def write_reports(directory):
    summary, low = calculate(directory)
    with (directory / "summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2)
    with (directory / "low_iou.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(read_csv(directory / "results.csv")[0]) + ["fp", "fn"])
        writer.writeheader()
        writer.writerows(low)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ox", type=Path, help="Check saved masks against Oxford trimaps")
    args = parser.parse_args()
    summary, low = calculate(args.dir, args.ox)
    if summary != json.loads((args.dir / "summary.json").read_text()):
        raise SystemExit("summary.json mismatch")
    if low != read_csv(args.dir / "low_iou.csv"):
        raise SystemExit("low_iou.csv mismatch")
    print("OK", summary["all"])
