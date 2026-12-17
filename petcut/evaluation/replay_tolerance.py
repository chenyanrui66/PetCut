"""Offline sensitivity analysis of when a simulated user requests a model edit."""
import argparse
from collections import Counter
import csv
from petcut.paths import project_input

from petcut.evaluation.metrics import save_csv, summary


def decide(action, error, initial_iou, threshold):
    """Only inspect initial information. Never use a corrected score for routing."""
    if threshold is None or error in ("miss", "merge") or action == "keep":
        return action
    if initial_iou >= .95:
        return "keep"
    if initial_iou >= threshold:
        return "optional_brush"
    return action


def replay(row, threshold):
    base = float(row["base"])
    decision = decide(row["action"], row["error"], base, threshold)
    history = decision in ("positive", "negative")
    shared = decision in ("new", "move")
    if shared and row["history"] != row["fresh"]:
        raise ValueError("Non-point operation has inconsistent shared scores")
    if history:
        result = float(row["history"])
    elif shared:
        result = float(row["fresh"])
    else:
        result = base  # No unmeasured credit for a possible manual touch-up.
    return dict(image=row["image"], target=row["target"], error=row["error"],
                original_action=row["action"], decision=decision, used_history=history,
                base=base, default=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=project_input)
    args = parser.parse_args()
    with (args.run / "details.csv").open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    rows = []
    for threshold in (None, .95, .90, .85, .80):
        data = [replay(r, threshold) for r in records]
        if threshold == .90:
            save_csv(args.run / "decisions_090.csv", data)
        for name, group in [
            ("all", data),
            ("matched", [r for r in data if r["decision"] != "new"]),
            ("points", [r for r in data if r["used_history"]]),
        ]:
            if not group:
                continue
            counts = Counter(r["decision"] for r in group)
            actions = ("new", "move", "positive", "negative", "keep", "optional_brush")
            rows.append(dict(threshold=threshold or "original", sample=name,
                             **{a: counts[a] for a in actions},
                             **summary(group, "default"),
                             worse=sum(r["default"] < r["base"] for r in group),
                             drop_gt10pp=sum(r["base"] - r["default"] > .1 for r in group)))
    save_csv(args.run / "tolerance.csv", rows)


if __name__ == "__main__":
    main()
