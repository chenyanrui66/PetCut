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
from petcut.interaction import Point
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
