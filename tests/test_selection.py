import unittest
import numpy as np
from petcut.selection import choose


class SelectionTest(unittest.TestCase):
    def test_overlap_can_override_sam_even_at_low_confidence(self):
        masks = np.array([[[1, 0, 0]], [[1, 1, 0]], [[1, 1, 1]]], dtype=bool)
        scores = np.array([.79, .75, .55])
        self.assertEqual(choose(masks, scores, masks[1]), 1)
        self.assertEqual(choose(masks, scores, masks[0]), 0)

    def test_fusion_weight(self):
        # An IoU advantage of 1/7 offsets a SAM score deficit of 1/3 at 30:70.
        masks = np.array([[[1] * 6 + [0]], [[1] * 7], [[0] * 7]], dtype=bool)
        for score, expected in [(.67, 1), (.66, 0)]:
            self.assertEqual(choose(masks, np.array([1., score, 0.]), masks[1]), expected)

    def test_empty_candidates(self):
        masks = np.zeros((3, 4, 4), dtype=bool)
        self.assertEqual(choose(masks, np.array([0., .9, .7]), masks[0]), 1)
