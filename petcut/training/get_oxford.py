"""Download only missing Oxford archives, verify the official checksums and unpack."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

from petcut.paths import ROOT

FILES = {
    "images": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
    "annotations": "95a8c909bbe2e81eed6a22bccdf3f68f",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ox", type=Path, default=ROOT / "data/Oxford"
    )
    root = ap.parse_args().ox.resolve()
    root.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        archive = root / (name + ".tar.gz")
        flag = (
            root / name / ("Abyssinian_1.jpg" if name == "images" else "trainval.txt")
        )
        if flag.exists():
            print(name, "already extracted. Skipping.")
            continue
        if not archive.exists():
            url = "https://thor.robots.ox.ac.uk/~vgg/data/pets/" + archive.name
            part = archive.with_suffix(".part")
            subprocess.run(
                ["curl", "-fL", "--retry", "3", "-C", "-", url, "-o", str(part)],
                check=True,
            )
            part.replace(archive)
        with archive.open("rb") as f:
            hasher = hashlib.md5()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                hasher.update(block)
        if hasher.hexdigest() != digest:
            raise ValueError(f"Invalid checksum. Check or replace {archive}")
        with tarfile.open(archive, "r:gz") as tar:
            for item in tar:
                if not item.isfile() or Path(item.name).name.startswith("._"):
                    continue
                dest = (root / item.name).resolve()
                if not dest.is_relative_to(root / name):
                    raise ValueError(item.name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(item) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        print(name, "ready")


if __name__ == "__main__":
    main()
