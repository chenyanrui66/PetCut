"""Compare the paired default predictions from two Oxford validation runs."""
import argparse
import csv
import json
from petcut.paths import ROOT, project_input

runs = ROOT / "runs"


def read(path):
    with (path / "results.csv").open() as f:
        return {row["name"]: row for row in csv.DictReader(f)}


def main(base, new):
    a, b = read(base), read(new)
    assert a.keys() == b.keys() and len(a) == 367
    hashes = json.loads((new / "sha256.json").read_text())
    assert json.loads((base / "sha256.json").read_text()).items() <= hashes.items()
    rows = []
    for name, old in a.items():
        now = b[name]
        x, y = float(old["iou"]), float(now["iou"])
        rows.append(dict(name=name, before=x, after=y, change=y-x,
                         before_point=old["point"], after_point=now["point"],
                         before_mask=old["mask"], after_mask=now["mask"]))
    rows.sort(key=lambda r: r["change"])
    with (new / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for group, subset in {
        "no candidate": [r for r in rows if not r["before_mask"]],
        "low": [r for r in rows if r["before_mask"] and r["before"] < .5],
        "other": [r for r in rows if r["before"] >= .5],
        "all": rows,
    }.items():
        print(group, len(subset), "after >=0.5",sum(r["after"] >= .5 for r in subset),
              "after >=0.9",sum(r["after"] >= .9 for r in subset),
              "changed point",sum(r["before_point"] != r["after_point"] for r in subset))
    for r in rows[:3]+rows[-3:]:
        print(r["name"],round(r["before"],4),round(r["after"],4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=project_input, default=runs / "oxford_base")
    parser.add_argument("--new", type=project_input, default=runs / "oxford_finetuned")
    args = parser.parse_args()
    main(args.base, args.new)
