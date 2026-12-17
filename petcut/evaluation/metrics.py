"""Offline evaluation only. No point selection or model inference here."""
import csv
from pathlib import Path
import numpy as np


def score(pred, label):
    tp = np.count_nonzero(pred & (label == 1))
    union = np.count_nonzero(label == 1) + np.count_nonzero(pred & (label == 0))
    return tp / max(union, 1)


def matrix(masks, labels):
    return np.array([[score(m, gt) for gt in labels] for m in masks]).reshape(-1, len(labels))


def ratio(part, region):
    total = np.count_nonzero(region)
    return np.count_nonzero(part & region) / total if total else None


def mean(values):
    numbers = [x for x in values if x is not None]
    return float(np.mean(numbers)) if numbers else None


def save_csv(path, rows, columns=None):
    with Path(path).open("w", newline="", encoding="utf8") as f:
        if rows or columns:
            writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summary(rows, key):
    before = np.array([r["base"] for r in rows])
    after = np.array([r[key] for r in rows])
    return dict(n=len(rows), baseline=before.mean(), miou=after.mean(),
                dice=(2*after/(1+after)).mean(), delta=(after-before).mean(),
                sr85=(after >= .85).mean(), sr90=(after >= .90).mean(),
                improve=(after > before).mean(), degrade=(after < before).mean())


def summarize(out, rows, trials, counts, oracle):
    overall, errors, history = [], [], []
    methods = ["base", "fresh", "history"]
    if oracle:
        methods += ["oracle_fresh", "oracle_history"]
    for source in ("all", "ox", "coco"):
        group = [r for r in rows if source == "all" or r["source"] == source]
        if not group:
            continue
        for sample, subset in [
            ("all", group),
            ("matched", [r for r in group if r["action"] != "new"]),
            ("points", [r for r in group if r["action"] in ("positive", "negative")]),
        ]:
            if subset:
                for key in methods:
                    overall.append(dict(source=source, sample=sample, method=key,
                                        **summary(subset, key)))
        for kind in sorted({r["error"] for r in group}):
            subset = [r for r in group if r["error"] == kind]
            for key in ("fresh", "history"):
                errors.append(dict(source=source, error=kind, action=subset[0]["action"],
                                   method=key, **summary(subset, key)))
        for action in ("positive", "negative"):
            for mode in ("fresh", "history"):
                subset = [r for r in trials if r["selected"] and r["action"] == action
                          and r["mode"] == mode and (source == "all" or r["source"] == source)]
                if not subset:
                    continue
                times = [r["ms"] for r in subset]
                history.append(dict(source=source, action=action, mode=mode,
                                    **summary(subset, "iou"),
                                    corrected=mean(r["corrected"] for r in subset),
                                    lost=mean(r["lost"] for r in subset),
                                    satisfied=mean(r["satisfied"] for r in subset),
                                    p50_ms=np.median(times), p95_ms=np.percentile(times, 95)))
    save_csv(out / "summary.csv", overall)
    save_csv(out / "error_types.csv", errors)
    save_csv(out / "history.csv", history)
    missing = [r for r in rows if r["source"] == "coco" and r["action"] == "new"]
    if counts:
        n = sum(r["targets"] for r in counts)
        recovery = dict(images=len(counts), targets=n, missed=len(missing),
                        new_iou=mean(r["fresh"] for r in missing))
        for t in (50, 75):
            recovery[f"recovery{t}"] = mean(r["fresh"] >= t/100 for r in missing)
            for key in ("before", "after"):
                recovery[f"{key}{t}"] = sum(r[f"{key}{t}"] for r in counts)/n
        save_csv(out / "recovery.csv", [recovery])
    return overall
