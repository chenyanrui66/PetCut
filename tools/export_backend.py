"""Copy a Windows inference backend into a new directory. No ML imports needed."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def export_backend(out, decoder):
    files = [
        Path("worker.py"), Path("auto_worker.py"), Path("requirements-runtime.txt"),
        Path("weights/mobile_sam.pt"), Path("weights/locator.ts"),
        *(Path("petcut") / f"{name}.py" for name in (
            "__init__", "paths", "edge", "interaction", "locator", "model", "selection"
        )),
        *(p.relative_to(ROOT) for p in (ROOT / "mobile_sam").rglob("*.py")),
        Path("licenses/MobileSAM-LICENSE"), Path("licenses/YOLO-LICENSE.txt"),
        Path("examples/client_example.py"), Path("docs/WINDOWS.md"),
    ]
    sources = {dest: ROOT / dest for dest in files}
    sources[Path("weights/decoder.pt")] = decoder
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)

    out.mkdir(parents=True, exist_ok=False)
    for dest, src in sources.items():
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    print(f"Backend: {out}")
    print(f'python -u "{out / "auto_worker.py"}" --decoder weights/decoder.pt')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New destination directory")
    parser.add_argument("--decoder", type=Path, default=ROOT / "runs/multi/best.pt",
                        help="Checkpoint to copy (relative to project root or absolute)")
    args = parser.parse_args()
    export_backend(args.out.resolve(), (ROOT / args.decoder).resolve())
