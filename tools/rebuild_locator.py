"""Optional reproducibility utility, not required for using auto_worker.py.
Run in a separate CPU environment with ultralytics 8.4.238 and torch 2.8.0.
"""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "yolo26n-seg.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "rebuilt-locator.ts")
    args = parser.parse_args()
    source = args.source.resolve()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f"
    ):
        raise ValueError("Use the official v8.4.0 checkpoint described in docs/AUTO.md")
    import torch
    from ultralytics import YOLO

    m = YOLO(str(source))
    path = m.export(
        format="torchscript", imgsz=512, device="cpu", optimize=False, batch=1
    )
    with Path(path).open("rb") as stream:
        model = torch.jit.load(stream, map_location="cpu").eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.jit.save(model.half(), stream)
