import unittest

import numpy as np

from petcut.evaluation.metrics import matrix, score, summary
from petcut.evaluation.user_simulator import deepest, largest, plan, pair_instances


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.gt = np.zeros((40, 50), np.uint8)
        self.gt[5:25, 4:24] = 1
        self.labels = self.gt[None]
        self.pet = dict(point=[10, 10], pet_id=4, points=[dict(point_id=3)])

    def test_deepest_and_largest(self):
        self.assertIsNone(deepest(np.zeros((2, 2), bool)))
        self.assertEqual(deepest(np.ones((5, 5), bool)), (2, 2))
        a = np.eye(5, dtype=bool)
        self.assertEqual(largest(a), (5, (0, 0)))

    def test_under_over_and_keep(self):
        m = self.gt == 1
        m[18:25] = False
        m[2:5, 4:10] = True
        kind, action, req = plan(self.labels, 0, m, self.pet)
        self.assertEqual((kind, action), ("under", "positive"))
        p = req[action]
        self.assertEqual(p["label"], 1)
        self.assertFalse(m[p["y"], p["x"]])
        self.assertEqual(self.gt[p["y"], p["x"]], 1)
        m[18:25, 4:24] = True
        kind, action, req = plan(self.labels, 0, m, self.pet)
        self.assertEqual((kind, action), ("over", "negative"))
        self.assertEqual(req[action]["label"], 0)
        self.assertEqual(self.gt[req[action]["y"], req[action]["x"]], 0)
        self.gt[2:5, 4:10] = 255
        self.assertEqual(plan(self.labels, 0, m, self.pet)[:2], ("small", "keep"))
        self.assertEqual(score(m, self.gt), 1)

    def test_move_and_new(self):
        pet = dict(self.pet, point=[35, 6])
        kind, action, req = plan(self.labels, 0, self.gt == 1, pet)
        self.assertEqual((kind, action), ("misplaced", "move"))
        self.assertEqual(req["move"]["point_id"], 3)
        kind, action, req = plan(self.labels, 0, None, None)
        self.assertEqual((kind, action), ("miss", "new"))
        self.assertEqual(set(req[action]), {"op", "x", "y"})
        self.assertEqual(self.gt[req[action]["y"], req[action]["x"]], 1)

    def test_merge_and_unique_matching(self):
        other = np.zeros_like(self.gt)
        other[10:20, 26:35] = 1
        targets = np.stack([self.gt, other])
        merged = (self.gt + other) > 0
        kind, action, req = plan(targets, 0, merged, self.pet)
        self.assertEqual((kind, action), ("merge", "negative"))
        self.assertEqual(other[req[action]["y"], req[action]["x"]], 1)
        self.assertEqual(pair_instances(targets, [self.pet], matrix([merged], targets)), [0, None])
        self.assertEqual(pair_instances(targets, [], matrix([], targets)), [None, None])
        # A duplicate point in target zero must not be assigned to target one.
        ids = pair_instances(targets, [self.pet, self.pet], matrix([merged, self.gt > 0], targets))
        self.assertEqual(ids, [1, None])
        ids = pair_instances(targets, [dict(point=[0, 0])], matrix([other > 0], targets))
        self.assertEqual(ids, [None, 0])

    def test_paired_metrics(self):
        stats = summary([dict(base=0., after=.75), dict(base=1., after=.5)], "after")
        self.assertEqual(stats["delta"], .125)
        self.assertEqual(stats["improve"], .5)
        self.assertEqual(stats["degrade"], .5)
        self.assertEqual(stats["sr85"], 0)
