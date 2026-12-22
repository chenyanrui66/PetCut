import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from auto_worker import AutoSession
from petcut.interaction import Point, Candidates
from petcut.selection import choose_interactive
from worker import Session, ROOT


class EditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "pet.png"
        Image.new("RGB", (120, 80), "red").save(self.path)
        self.s = AutoSession(tmp.name, mock=True)
        self.info = self.s.load(self.path)
        self.predict = self.s.editor.predict = Mock(wraps=self.s.editor.predict)

    def call(self, op, **kw):
        result = self.s.dispatch(dict(op=op, image_id=self.info["image_id"], **kw))
        return json.loads(json.dumps(result))

    def test_candidate_history_and_point_feedback(self):
        masks = tuple(np.packbits(np.arange(120)[None, :] < np.full((80, 1), w))
                      for w in (30, 60, 90))
        first = Candidates(masks, ("A", "B", "C"), 1)
        second = Candidates(masks[::-1], ("D", "E", "F"), 2)
        self.predict.side_effect = [first, second]
        start = self.call("add_pet", x=12, y=24)
        pid = start["pet_id"]
        initial = start["pets"][-1]
        self.assertEqual(initial["candidates"]["recommended"], 1)
        self.assertTrue(Path(initial["candidates"]["sheet"]).is_file())
        def choose(k):
            return self.call("choose_candidate", pet_id=pid, candidate=k)
        switched = choose(2)
        brushed = self.call("brush", pet_id=pid, path=[[110, 40]], radius=3, label=1)
        alternate = choose(0)
        self.assertIs(self.s.editor.pets[pid].options, first)
        with Image.open(alternate["pets"][-1]["mask"]) as mask:
            self.assertEqual(mask.getpixel((110, 40)), 255)
            self.assertEqual(mask.getpixel((45, 40)), 0)
        point = self.call("add_point", pet_id=pid, x=43, y=10, label=1)
        self.assertEqual(self.predict.call_args.args[1], "A")
        self.assertNotEqual(initial["candidates"]["sheet"], point["pets"][-1]["candidates"]["sheet"])
        last = choose(1)
        for snapshot in (point, alternate, brushed, switched, start):
            undo = self.call("undo")
            self.assertEqual(undo["focus_pet"], pid)
            self.assertEqual(undo["pets"], snapshot["pets"])
        for invalid in (-1, 3, False):
            with self.assertRaises(ValueError):
                choose(invalid)
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.call("choose_candidate", pet_id=pid, candidate=0, revision=0)
        same = choose(1)
        self.assertEqual(same["revision"], undo["revision"])
        self.assertTrue(same["can_redo"])
        for snapshot in (switched, brushed, alternate, point, last):
            self.assertEqual(self.call("redo")["pets"], snapshot["pets"])
        self.assertEqual(self.call("reset_pet", pet_id=pid)["pets"][-1], initial)
        self.assertEqual(self.call("undo")["pets"], last["pets"])
        choose(0)
        self.assertFalse(self.call("state")["can_redo"])
        self.assertEqual(self.predict.call_count, 2)

    def test_history_and_isolation(self):
        original = self.call("state")
        initial = self.call("select", pet_id=0)
        mask = np.ones((80, 120), bool)
        self.predict.side_effect = [(mask, "first"), (mask, "second"), (mask, "third"),
                                    (mask, "fourth"), (mask, "fifth")]
        a = self.call("add_point", pet_id=0, label=1, x=50, y=40, revision=0)
        b = self.call("add_point", pet_id=0, label=0, x=70, y=40)
        self.assertTrue(b["used_history"])
        pts, previous = self.predict.call_args.args
        self.assertEqual([p.label for p in pts], [1, 1, 0])
        self.assertEqual(previous, "first")
        self.assertEqual(b["pets"][0]["unmet_point_ids"], [b["point_id"]])
        self.assertEqual(original["pets"][1], b["pets"][1])
        self.assertNotEqual(initial, self.call("select", pet_id=0))
        self.call("undo")
        self.assertEqual(self.call("redo")["pets"], b["pets"])
        self.call("undo")
        c = self.call("add_point", pet_id=0, label=0, x=70, y=40, use_history=False)
        self.assertIsNone(self.predict.call_args.args[1])
        self.assertFalse(c["can_redo"])
        self.assertNotEqual(b["point_id"], c["point_id"])
        moved = self.call("move_point", pet_id=0, point_id=0, x=20, y=20)
        self.assertIsNone(self.predict.call_args.args[1])
        self.assertEqual(moved["pets"][0]["point"], [20, 20])
        removed = self.call("remove_point", pet_id=0, point_id=0)
        self.assertIsNone(self.predict.call_args.args[1])
        self.assertEqual(removed["pets"][0]["point"], [50, 40])
        self.assertEqual(removed["pets"][0]["points"][0]["point_id"], a["point_id"])
        self.assertEqual(self.call("reset_pet", pet_id=0)["pets"], original["pets"])
        self.assertEqual(initial, self.call("select", pet_id=0))
        self.assertEqual(self.predict.call_count, 5)

    def test_brush_persists_and_no_model_for_app_actions(self):
        stroke = dict(pet_id=0, path=[[5, 5], [30, 5]], radius=2)
        self.call("brush", label=1, **stroke)
        b = self.call("brush", label=0, pet_id=0, path=[[10, 5]], radius=1)
        with Image.open(b["pets"][0]["mask"]) as alpha:
            self.assertEqual(alpha.getpixel((10, 5)), 0)
            self.assertEqual(alpha.getpixel((20, 5)), 255)
        self.call("remove_pet", pet_id=0)
        self.call("undo")
        self.call("select", pet_id=1)
        self.call("redo")
        self.call("undo")
        self.predict.assert_not_called()
        self.call("add_point", pet_id=0, x=10, y=5, label=1)
        for refine in (True, False):
            with Image.open(self.call("select", pet_id=0, refine=refine)["rgba"]) as im:
                self.assertEqual(im.getpixel((10, 5))[3], 0)
                self.assertEqual(im.getpixel((20, 5))[3], 255)
        self.assertEqual(self.predict.call_count, 1)

    def test_validation_and_failed_edits(self):
        initial = self.call("state")
        for q in [dict(op="remove_point", point_id=0),
                  dict(op="remove_point", point_id=99),
                  dict(op="add_point", x=30, y=40, label=0),
                  dict(op="add_point", x=1, y=40, label=True),
                  dict(op="add_point", x=120, y=40, label=1),
                  dict(op="move_point", point_id=0, x=-1, y=1),
                  dict(op="remove_pet", revision=1),
                  dict(op="brush", label=0, radius=0, path=[[1, 2]])]:
            with self.assertRaises(ValueError):
                self.call(pet_id=0, **q)
        self.predict.assert_not_called()
        self.predict.side_effect = RuntimeError("failed prediction")
        with self.assertRaises(RuntimeError):
            self.call("add_pet", x=1, y=1)
        self.assertEqual(initial, self.call("state"))
        self.s.load(self.path)
        with self.assertRaises(ValueError):
            self.call("state")

    def test_manual_and_legacy_independence(self):
        self.s = Session(self.path.parent, mock=True)
        self.info = self.s.load(self.path)
        self.call("click", x=1, y=1)
        self.assertEqual(self.call("state")["pets"], [])
        a = self.call("add_pet", x=1, y=1)
        self.call("move_point", pet_id=a["pet_id"], point_id=a["point_id"], x=3, y=3)
        self.assertEqual(self.call("reset_pet", pet_id=a["pet_id"])["pets"], a["pets"])
        self.call("remove_pet", pet_id=a["pet_id"])
        self.assertEqual(self.call("undo")["pets"], a["pets"])

    def test_ranking(self):
        points = [Point(0, 0, 0, 1, "auto"), Point(1, 1, 0, 0, "user")]
        masks = np.array([[[1, 1]], [[0, 0]], [[1, 0]]], bool)
        scores = np.array([.99, .9, .6])
        self.assertEqual(choose_interactive(masks, scores, points), 2)
        self.assertEqual(choose_interactive(masks[:2], scores[:2], points), 1)

    def test_worker_wire(self):
        with subprocess.Popen(
            [sys.executable, str(ROOT / "auto_worker.py"), "--mock", "--out", str(self.path.parent)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8"
        ) as p:
            def send(op, **kw):
                p.stdin.write(json.dumps(dict(op=op, id=7, **kw)) + "\n")
                p.stdin.flush()
                r = json.loads(p.stdout.readline())
                self.assertEqual(r["id"], 7)
                return r

            try:
                ready = json.loads(p.stdout.readline())
                self.assertEqual(ready["protocol"], 1)
                self.assertIn("add_pet", ready["edit_ops"])
                token = send("load", path=str(self.path))["image_id"]
                a = send("add_pet", image_id=token, x=60, y=30)
                self.assertEqual(len(a["pets"]), 3)
                self.assertFalse(send("undo", image_id=token, revision=0)["ok"])
                self.assertTrue(send("select", image_id=token, pet_id=a["pet_id"])["ok"])
                self.assertTrue(send("quit")["bye"])
            finally:
                p.stdin.close()
