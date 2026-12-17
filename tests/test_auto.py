import unittest, tempfile
import numpy as np
from PIL import Image
from pathlib import Path
from auto_worker import AutoSession
from petcut.locator import select


class AutoTests(unittest.TestCase):
    def test_unique(self):
        a = np.zeros((40, 60), bool)
        b = a.copy()
        a[:, 0:40] = 1
        b[:, 20:] = 1
        points = select([a, b])
        self.assertLess(points[0][0], 20)
        self.assertGreaterEqual(points[1][0], 40)
        self.assertEqual(select([a, a]), [None, None])

    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "界面.png"
            Image.new("RGB", (120, 80), "red").save(p)
            s = AutoSession(d, mock=True)
            r = s.load(p)
            self.assertEqual(len(r["pets"]), 2)
            i = r["image_id"]
            a = s.select(i, 0)
            b = s.select(i, 1, True)
            self.assertNotEqual(a["rgba"], b["rgba"])
            self.assertEqual(a, s.select(i, 0))
            s.load(p)
            with self.assertRaises(ValueError):
                s.select(i, 0)


if __name__ == "__main__":
    unittest.main()
