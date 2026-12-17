"""Minimal desktop integration using only the Python standard library."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("x", type=int)
    ap.add_argument("y", type=int)
    ap.add_argument("--refine", action="store_true")
    args, flags = ap.parse_known_args()
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve().parents[1] / "worker.py"),
        *flags,
    ]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as p:

        def receive():
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("Worker exited")
            r = json.loads(line)
            if not r["ok"]:
                raise RuntimeError(r["error"])
            return r

        def request(**q):
            p.stdin.write(json.dumps(q) + "\n")
            p.stdin.flush()
            return receive()

        try:
            print(receive())
            info = request(id=1, op="load", path=str(args.image.resolve()))
            print("Preview:", info["preview"])
            result = request(
                id=2,
                op="click",
                image_id=info["image_id"],
                x=args.x,
                y=args.y,
                refine=args.refine,
            )
            print("PNG:", result["rgba"])
            request(id=3, op="quit")
        finally:
            p.stdin.close()


if __name__ == "__main__":
    main()
