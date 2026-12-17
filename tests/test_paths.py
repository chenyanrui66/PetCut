import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from petcut import paths, data_paths


class PathTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="路径 测试 ")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "软件 目录"
        self.data = self.root / "prepared"
        self.data.mkdir(parents=True)
        self.roots = {k: self.root / "data" / v for k, v in data_paths.DATASETS.items()}
        for directory in self.roots.values():
            directory.mkdir(parents=True)
        self.index = self.data / "roots.json"

    def test_portable_index_and_report(self):
        run = self.root / "runs" / "验证"
        run.mkdir(parents=True)
        with patch.object(data_paths, "ROOT", self.root):
            values = data_paths.stored_roots(self.roots, self.data)
            self.assertEqual(values["ox"], "../data/Oxford")
            self.index.write_text(json.dumps(values), encoding="utf-8-sig")
            self.assertEqual(data_paths.load_roots(self.data), self.roots)
            cfg = dict(data=data_paths.stored_path(self.data, run),
                       roots=data_paths.stored_roots(self.roots, run))
            self.assertEqual(cfg["data"], "../../prepared")
            (run / "config.json").write_text(json.dumps(cfg))
            resolved = data_paths.load_review_config(run)
            self.assertEqual(resolved["data"], self.data)
            self.assertEqual(resolved["roots"], self.roots)

    def test_legacy_and_external_roots(self):
        old = self.base / "旧位置"
        external = self.base / "外部照片"
        external.mkdir()
        raw = dict(ox=str(old / "data/Oxford"), coco=str(external))
        self.index.write_text(json.dumps(raw))
        roots = data_paths.load_roots(self.data)
        self.assertEqual(roots["ox"], self.roots["ox"])
        self.assertEqual(roots["coco"], external)
        run = self.root / "runs" / "old"
        run.mkdir(parents=True)
        (old / "prepared").mkdir(parents=True)
        (old / "data/Oxford").mkdir(parents=True)
        cfg = dict(data=str(old / "prepared"), roots=raw)
        (run / "config.json").write_text(json.dumps(cfg))
        with patch.object(data_paths, "ROOT", self.root):
            resolved = data_paths.load_review_config(run)
            self.assertEqual(resolved["data"], self.data)
            self.assertEqual(resolved["roots"], roots)
            self.assertEqual(json.loads((run / "config.json").read_text()), cfg)

    def test_checkpoint_resolution(self):
        with patch.object(paths, "ROOT", self.root):
            for key in ("weights/decoder.pt", "runs/multi/best.pt"):
                self.assertEqual(paths.decoder_path(key), self.root / key)
            external = self.base / "model.pt"
            self.assertEqual(paths.decoder_path(external), external)

    def test_cli_output_and_read_only_fallback(self):
        with patch.object(paths, "ROOT", self.root), patch.dict(os.environ, {"LOCALAPPDATA": str(self.base)}):
            self.assertEqual(paths.worker_output(None, True), self.root / "outputs")
            blocked = self.base / "blocked"
            blocked.touch()
            with self.assertRaises(OSError):
                paths.worker_output(blocked, False)
            with patch.object(paths, "writable_directory", side_effect=[PermissionError(), self.base]):
                self.assertEqual(paths.worker_output(None, True).parent, self.base)

    def test_app_launch_outside_project(self):
        photo = self.base / "猫 照片.png"
        Image.new("RGB", (48, 48), "red").save(photo)
        seen = set()
        for script in ("worker.py", "auto_worker.py"):
            requests = [{"id": 1, "op": "load", "path": photo.name}, {"id": 2, "op": "quit"}]
            result = subprocess.run(
                [sys.executable, str(paths.ROOT / script), "--mock"], cwd=self.base,
                env={**os.environ, "LOCALAPPDATA": str(self.base)},
                input="".join(json.dumps(q, ensure_ascii=False) + "\n" for q in requests),
                text=True, encoding="utf-8", capture_output=True, check=True, timeout=30,
            )
            ready, loaded, bye = map(json.loads, result.stdout.splitlines())
            output = Path(ready["output_dir"])
            self.assertEqual(output.parent, self.base / "PetCut/Cache")
            self.assertNotIn(output, seen)
            seen.add(output)
            self.assertEqual(Path(loaded["preview"]).parent, output)
            self.assertTrue(Path(loaded["preview"]).is_file())
            self.assertTrue(bye["bye"])
