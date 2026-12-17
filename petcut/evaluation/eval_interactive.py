"""Single-edit validation through the real PetCut session. No training or weight updates."""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from PIL import Image

from auto_worker import AutoSession
from petcut.data_paths import load_roots, stored_path, stored_roots
from petcut.paths import BASE, ROOT, WEIGHTS, decoder_path, project_input
from petcut.evaluation.eval_multi import match
from petcut.evaluation.metrics import score, matrix, ratio, save_csv, summarize
from petcut.evaluation.user_simulator import plan, pair_instances, deepest, POLICY


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with Image.open(path) as im:
        return np.array(im)


def call(s, op, **kwargs):
    return s.dispatch(dict(image_id=s.token, op=op, **kwargs))


def apply_once(s, request, history):
    initial = s.editor.pets
    query = request.copy()
    if query["op"] == "add_point":
        query["use_history"] = history
    start = time.perf_counter()
    result = call(s, **query)
    elapsed = (time.perf_counter() - start)*1000
    if result["used_history"] != history:
        raise RuntimeError("Unexpected history flag")
    pid = result["pet_id"] if query["op"] == "add_pet" else query["pet_id"]
    current = next(p for p in result["pets"] if p["pet_id"] == pid)
    mask = read(current["mask"]) > 0
    call(s, "undo")
    if s.editor.pets is not initial:
        raise RuntimeError("Snapshot restore failed")
    return mask, elapsed


def deletion_check(s, pet, label):
    pid = pet["pet_id"]
    gt = label == 1
    x, y = pet["point"]
    gt[y, x] = False
    pos = deepest(gt)
    if pos is None:
        return None
    # The automatic initializer also scores YOLO overlap. Use the same interactive
    # reranker for the uncorrupted reference and the result after point deletion.
    original = s.editor.pets
    reference, _ = s.predict_pet(original[pid].points, None)
    bad = call(s, "add_point", pet_id=pid, x=pos[0], y=pos[1], label=0)
    wrong = read(next(p["mask"] for p in bad["pets"] if p["pet_id"] == pid)) > 0
    restored, ms = apply_once(s, dict(op="remove_point", pet_id=pid,
                                      point_id=bad["point_id"]), False)
    call(s, "undo")
    if s.editor.pets is not original:
        raise RuntimeError("Delete test changed initial state")
    return dict(wrong_iou=score(wrong, label), restored_iou=score(restored, label),
                same=bool(np.array_equal(reference, restored)), ms=ms)


def evaluate(s, row, data, roots, args, results, index):
    source = row["source"]
    info = s.load(Path(roots[source]) / row["image"])
    pets = info["pets"]
    labels = np.stack([read(data / p) for p in row["masks"]])
    if labels.shape[1:] != s.rgb.shape[:2] or not np.isin(labels, [0, 1, 255]).all():
        raise ValueError(f"Check label size or values for {row['image']}")
    masks = [read(p["mask"]) > 0 for p in pets]
    scores = matrix(masks, labels)
    ids = [info["default_id"]] if source == "ox" else pair_instances(labels, pets, scores)
    added = []
    for j, i in enumerate(ids):
        label = labels[j]
        pet = None if i is None else pets[i]
        base = np.zeros_like(label, bool) if i is None else masks[i]
        kind, action, options = plan(labels, j, base, pet)
        req = options.get(action, {})
        uid = dict(source=source, image=row["image"], target=j)
        rec = dict(**uid, mask=row["masks"][j], pet_id=i, error=kind, action=action,
                   x=req.get("x"), y=req.get("y"), base=score(base, label))
        if not args.oracle:
            options = {action: req} if req else {}
        variants = {"fresh": {"keep": base}, "history": {"keep": base}}
        for name, request in options.items():
            modes = ["fresh", "history"] if request["op"] == "add_point" else ["shared"]
            if (index+j) % 2:
                modes.reverse()
            for mode in modes:
                m, ms = apply_once(s, request, mode == "history")
                for k in variants:
                    if mode in (k, "shared"):
                        variants[k][name] = m
                if name == "new":
                    added.append(m)
                correct = None
                if name == "positive":
                    correct = ratio(m, (label == 1) & ~base)
                elif name == "negative":
                    correct = ratio(~m, (label == 0) & base)
                px, py = request["x"], request["y"]
                results["trials"].append(dict(**uid, base=rec["base"], action=name,
                    mode=mode, selected=action == name, x=px, y=py, iou=score(m, label),
                    corrected=correct, lost=ratio(~m, (label == 1) & base),
                    satisfied=int(m[py, px] == request.get("label", 1)), ms=ms))
        archive = dict(base=base)
        for k, candidates in variants.items():
            picked = candidates[action]
            rec[k] = score(picked, label)
            archive[k] = picked
            if args.oracle:
                best = max(candidates, key=lambda a: score(candidates[a], label))
                rec["oracle_"+k] = score(candidates[best], label)
                rec["best_"+k] = best
        rec["archive"] = f"masks/{index:04}_{j}.npz"
        np.savez_compressed(args.out / rec["archive"],
                            **{k: np.packbits(a) for k, a in archive.items()})
        results["details"].append(rec)
        if source == "ox" and pet and len(results["deletion"]) < args.delete_tests:
            check = deletion_check(s, pet, label)
            if check:
                results["deletion"].append(dict(**uid, **check))
    if source == "coco":
        counts = dict(image=row["image"], targets=len(labels), predicted=len(pets), added=len(added))
        combined = matrix(masks + added, labels)
        for t in (50, 75):
            counts[f"before{t}"] = match(scores, t/100)
            counts[f"after{t}"] = match(combined, t/100)
        results["matches"].append(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=project_input, default=ROOT / "prepared")
    ap.add_argument("--decoder", type=decoder_path, default=ROOT / "runs/multi/best.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ox", type=int, help="first N Oxford validation images")
    ap.add_argument("--coco", type=int, help="first N MultiPet validation images")
    ap.add_argument("--delete-tests", type=int, default=20)
    ap.add_argument("--oracle", action="store_true")
    args = ap.parse_args()
    data, out = args.data, args.out
    roots = load_roots(data)
    manifest = data / "val.json"
    records = json.loads(manifest.read_text(encoding="utf8"))
    rows = []
    for src in ("ox", "coco"):
        limit = getattr(args, src)
        if limit is not None and limit < 0:
            ap.error("Negative sample size")
        rows.extend([r for r in records if r["source"] == src][:limit])
    if not rows:
        ap.error("Empty validation subset")
    out.mkdir(parents=True, exist_ok=False)
    (out / "masks").mkdir()
    s = AutoSession(out, args.device, args.decoder)
    config = dict(data=stored_path(data, out), roots=stored_roots(roots, out), split="val", samples=len(rows),
                  decoder=stored_path(args.decoder, out), oracle=args.oracle, policy=POLICY,
                  delete_tests=args.delete_tests, torch=s.torch.__version__,
                  numpy=np.__version__, scipy=scipy.__version__, device=str(s.model.device),
                  gpu=s.torch.cuda.get_device_name() if s.model.device.type == "cuda" else None,
                  hashes={p.name: sha(p) for p in (manifest, args.decoder,
                          BASE, WEIGHTS)})
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    results = {k: [] for k in ("details", "trials", "matches", "deletion")}
    print(config["device"], len(rows), "images", flush=True)
    t = time.perf_counter()
    for index, row in enumerate(rows, 1):
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            s.output = Path(scratch).resolve()
            evaluate(s, row, data, roots, args, results, index)
        if index % 25 == 0 or index == len(rows):
            print(index, len(results["details"]), "targets", round(time.perf_counter()-t, 1),
                  "seconds", flush=True)
    for key, entries in results.items():
        save_csv(out / (key+".csv"), entries)
    summary = summarize(out, results["details"], results["trials"], results["matches"], args.oracle)
    for r in summary:
        if r["source"] == "all" and r["sample"] == "all":
            print(r["method"], round(float(r["miou"]), 5))


if __name__ == "__main__":
    main()
