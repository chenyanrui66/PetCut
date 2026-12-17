"""Python 3.9+ and curl (included in recent Windows 10/11)."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which

ROOT = Path(__file__).resolve().parent
CURL = which("curl.exe" if os.name == "nt" else "curl")
import zlib

CHECKS = json.loads((ROOT / "checks.json").read_text("utf8"))


def valid(p):
    n, crc = CHECKS[p.parent.name + "/" + p.stem + ".jpg"]
    return p.is_file() and p.stat().st_size == n and zlib.crc32(p.read_bytes()) == crc


def fetch(p):
    if valid(p):
        return True
    if CURL is None:
        raise FileNotFoundError("curl is required. Install curl first.")
    tmp = p.with_suffix(".part")
    for host in [
        "s3.amazonaws.com/images.cocodataset.org",
        "images.cocodataset.org",
        "s3.amazonaws.com/images.cocodataset.org",
    ]:
        url = f"https://{host}/{p.parent.name}/{p.name}"
        result = subprocess.run(
            [
                CURL,
                "-fsL",
                "--connect-timeout",
                "10",
                "--max-time",
                "40",
                url,
                "-o",
                str(tmp),
            ]
        )
        if result.returncode == 0 and valid(tmp):
            tmp.replace(p)
            return True
        tmp.unlink(missing_ok=True)
    return False


def main():
    if not CURL:
        sys.exit("curl is required. Install curl first.")
    paths = []
    for s in sys.argv[1:] or ["val2017", "train2017"]:
        if s not in ("val2017", "train2017"):
            sys.exit("Use val2017 or train2017")
        data = json.loads(
            (ROOT / "annotations" / f"instances_{s}.json").read_text("utf8")
        )
        (ROOT / s).mkdir(exist_ok=True)
        paths.extend(ROOT / s / f"{i['id']:012d}.jpg" for i in data["images"])
    failed = []
    with ThreadPoolExecutor(8) as pool:
        for i, (p, ok) in enumerate(zip(paths, pool.map(fetch, paths)), 1):
            if not ok:
                failed.append(str(p))
            if i % 20 == 0 or i == len(paths):
                print(i, "/", len(paths), "failed:", len(failed), flush=True)
    (ROOT / "failed.txt").write_text("\n".join(failed), encoding="utf8")
    if failed:
        sys.exit("See failed.txt. Run again to retry.")
    print(
        "Complete. Image size (MB):",
        round(sum(p.stat().st_size for p in paths) / 1e6, 2),
    )


if __name__ == "__main__":
    main()
