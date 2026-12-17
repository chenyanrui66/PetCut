import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


class TestProtocol(unittest.TestCase):
    def test_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "测试 图片.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (90, 60), "red").save(path, exif=exif)
            with subprocess.Popen(
                [sys.executable, str(ROOT / "worker.py"), "--mock", "--out", tmp],
                cwd=tmp,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf8",
            ) as p:

                def call(**q):
                    p.stdin.write(json.dumps(q, ensure_ascii=False) + "\n")
                    p.stdin.flush()
                    return json.loads(p.stdout.readline())

                try:
                    self.assertEqual(json.loads(p.stdout.readline())["event"], "ready")
                    info = call(op="load", path=str(path))
                    self.assertEqual((info["width"], info["height"]), (60, 90))
                    req = dict(op="click", image_id=info["image_id"], x=1, y=2)
                    one = call(**req)
                    two = call(**dict(req, x=50, y=70, refine=True))
                    self.assertTrue(two["refined"])
                    self.assertFalse(one["refined"])
                    raw = call(**dict(req, x=50, y=70))
                    again = call(**dict(req, x=50, y=70, refine=True))
                    self.assertEqual(
                        Path(two["mask"]).read_bytes(), Path(again["mask"]).read_bytes()
                    )
                    self.assertNotEqual(
                        Path(raw["mask"]).read_bytes(), Path(two["mask"]).read_bytes()
                    )
                    self.assertNotEqual(one["rgba"], two["rgba"])
                    for res in [one, two]:
                        with (
                            Image.open(res["rgba"]) as rgba,
                            Image.open(res["mask"]) as mask,
                        ):
                            self.assertEqual(rgba.mode, "RGBA")
                            self.assertEqual(rgba.size, (60, 90))
                            self.assertEqual(
                                mask.tobytes(), rgba.getchannel("A").tobytes()
                            )
                    self.assertFalse(call(**dict(req, y=90))["ok"])
                    self.assertTrue(call(op="load", path=str(path))["ok"])
                    self.assertFalse(call(**req)["ok"])
                    self.assertTrue(call(op="quit")["bye"])
                finally:
                    p.stdin.close()


if __name__ == "__main__":
    unittest.main()
