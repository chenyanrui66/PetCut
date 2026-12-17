import unittest
import numpy as np
from petcut.edge import refine, _guided


class GuidedTest(unittest.TestCase):
    def test_no_boundary(self):
        for val in (0, 255):
            a = np.full((2, 1), val, np.uint8)
            np.testing.assert_array_equal(refine(np.zeros((2, 1, 3), np.uint8), a), a)

    def test_tiling_and_input(self):
        a = np.zeros((550, 570), np.uint8)
        a[:513, 510:550] = 255
        saved = a.copy()
        rgb = np.random.default_rng(42).integers(
            0, 256, size=(550, 570, 3), dtype=np.uint8
        )
        out = refine(rgb, a)
        np.testing.assert_array_equal(a, saved)
        np.testing.assert_array_equal(out, _guided(rgb, a, 2))
        np.testing.assert_array_equal(a[:, :508], out[:, :508])
        np.testing.assert_array_equal(a[:510, 515:540], out[:510, 515:540])
        self.assertTrue(((out > 0) & (out < 255)).any())
