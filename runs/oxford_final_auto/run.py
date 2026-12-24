"""Run the frozen automatic policy on the official Oxford test list."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .audit import write_reports


def main(ox, out):
    import numpy as np
    from PIL import Image
    from auto_worker import AutoSession
    from petcut.paths import ROOT, BASE, WEIGHTS
    from petcut.selection import SAM_WEIGHT
    from petcut.training.prepare import oxford

    test = ox / "annotations/test.txt"
    rows = [s.split() for s in test.read_text().splitlines() if s.strip()]
    if len(rows) != 3669 or len({row[0] for row in rows}) != 3669:
        raise ValueError("Expected the full Oxford test split")
    decoder = ROOT / "runs/multi/best.pt"
    out.mkdir(parents=True, exist_ok=False)
    session = AutoSession(out, decoder=decoder)
    if not session.model.multimask or SAM_WEIGHT != 0.3:
        raise ValueError("Expected the V2 decoder and SAM weight 0.3")
    print(session.model.device, flush=True)
    files = [BASE, WEIGHTS, decoder, ROOT / "auto_worker.py", ROOT / "petcut/selection.py"]
    inputs = {p.relative_to(ROOT).as_posix(): p for p in files}
    inputs["data/Oxford/annotations/test.txt"] = test
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in inputs.items()}
    (out / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")

    with (out / "results.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("name species breed returned mask gt pred intersection iou dice".split())
        for i, (name, breed, species, _) in enumerate(rows, 1):
            path, targets = oxford(ox, "test", name)
            y = targets[0][1]
            result = session.load(path)
            pets = result["pets"]
            pet = next((p for p in pets if p["pet_id"] == result["default_id"]), None)
            pred = np.zeros_like(y, dtype=bool)
            mask = ""
            if pet:
                mask = Path(pet["mask"]).name
                with Image.open(pet["mask"]) as im:
                    pred = (np.asarray(im) > 0) & (y != 255)
            gt = int((y == 1).sum())
            area = int(pred.sum())
            tp = int(((y == 1) & pred).sum())
            writer.writerow([name, species, breed, len(pets), mask, gt, area, tp,
                             tp / (gt + area - tp) if gt else "",
                             2 * tp / (gt + area) if gt else ""])
            if i % 50 == 0:
                f.flush()
                print(i, "/", len(rows), flush=True)
    write_reports(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ox", type=Path, default=Path("data/Oxford"))
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    main(args.ox.resolve(), args.out.resolve())
