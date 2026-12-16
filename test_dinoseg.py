import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import dinoseg3 as d
from dinoseg3 import extract as extract_original


class Workflow(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.a, self.b = self.paths = [self.root / name for name in ("a.png", "b.png")]
        for n, p in enumerate(self.paths):
            self.assertTrue(
                cv2.imwrite(str(p), np.full((30 + n, 60 + n, 3), 120, np.uint8))
            )
        self.enterContext(patch.object(d, "checkpoint", return_value="fixture"))
        self.extract = self.enterContext(
            patch.object(d, "extract", side_effect=self.tokens)
        )

    def tokens(self, p):
        grid = torch.zeros(d.H, d.W, 384, dtype=torch.float16)
        grid[:, :20, 0] = 1
        grid[:, 20:, 1] = 1
        return grid if p == self.a else grid.flip(1)

    def test_batch(self):
        b = d.Batch(self.paths)
        with self.assertRaises(ValueError):
            b.export(self.root / "empty", "knn")
        b.edit(self.a, (0, 0), 0)
        b.edit(self.a, (0, 39), 1)
        self.assertEqual(d.read_labels(self.a), {(0, 0): 0, (0, 39): 1})
        for mode in ["knn", "linear"]:
            dest = self.root / mode
            args = ["--export", str(dest), "--predictor", mode, *map(str, self.paths)]
            d.main(args)
            mask = cv2.imread(str(dest / "b.png.mask.png"), 0)
            self.assertEqual(mask.shape, (31, 61))
            self.assertTrue((mask[:, :31] == 1).all() and (mask[:, 31:] == 0).all())
            with self.assertRaises(ValueError):
                b.export(dest, mode)
        b.sort()
        b.edit(self.a, (0, 0), 1)
        for mode in ["knn", "linear"]:
            self.assertTrue((b.mask(self.b, mode) == 1).all())
        b.edit(self.a, (0, 0), None)
        self.assertEqual(d.read_labels(self.a), {(0, 39): 1})
        d.features.cache_clear()
        d.features(self.b)
        self.assertEqual(self.extract.call_count, 2)
        self.b.write_bytes(self.a.read_bytes())
        d.features.cache_clear()
        d.features(self.b)
        self.assertEqual(self.extract.call_count, 3)

    def test_capacity(self):
        points = {divmod(i, 40): 0 for i in range(99)}
        d.write_labels(self.a, points)
        with self.assertRaises(ValueError):
            d.Batch(self.paths).edit(self.a, (30, 30), 1)
        self.assertEqual(d.read_labels(self.a), points)
        d.labels_path(self.a).write_bytes(b"x")
        with self.assertRaises(ValueError):
            d.Batch(self.paths)

    def test_gui(self):
        real = os.getenv("DINO_TEST_WINDOW") == "1"
        frames = []
        show = cv2.imshow
        wait = cv2.waitKey
        mouse = cv2.setMouseCallback

        def register(win, cb):
            self.click = cb
            if real:
                mouse(win, cb)

        def render(win, img):
            frames.append(img.copy())
            if real:
                show(win, img)

        events = iter(["d", (1, 1, 1), (2, 639, 1), "v", "f", "v", "v", 27])

        def step(_):
            if real:
                wait(30)
            event = next(events)
            if isinstance(event, tuple):
                self.click(*event)
                return -1
            return ord(event) if isinstance(event, str) else event

        if not real:
            for fn in (
                "namedWindow",
                "setWindowTitle",
                "getWindowProperty",
                "destroyAllWindows",
            ):
                self.enterContext(patch.object(cv2, fn, return_value=1))
        with (
            patch.object(cv2, "setMouseCallback", register),
            patch.object(cv2, "imshow", render),
            patch.object(cv2, "waitKey", step),
        ):
            d.main(list(map(str, self.paths)))
        self.assertEqual(frames[1].shape, (640, 1280, 3))
        self.assertFalse(np.array_equal(frames[1][:, 640:], frames[2][:, 640:]))
        self.assertEqual(d.read_labels(self.a), {(0, 0): 0, (0, 39): 1})

        # A fresh interpreter must recover both the GUI edits and the disk
        # features, even when no extractor is available.
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
from unittest.mock import patch
import dinoseg3 as app
with patch.object(app, "checkpoint", return_value="fixture"), patch.object(
    app, "extract", side_effect=AssertionError("unexpected cache miss")
):
    app.main()
""",
                "--export",
                str(self.root / "reopened"),
                "--predictor",
                "linear",
                *map(str, self.paths),
            ],
            cwd=Path(d.__file__).parent,
            check=True,
        )
        restored = cv2.imread(str(self.root / "reopened/b.png.mask.png"), 0)
        self.assertEqual(restored.shape, (31, 61))
        self.assertTrue((restored[:, :31] == 1).all())
        self.assertTrue((restored[:, 31:] == 0).all())

    def test_multiclass(self):
        with patch.object(d, "CLS", 7):
            b = d.Batch(self.paths)
            b.edit(self.a, (0, 0), 6)
            b.edit(self.a, (0, 39), 7)
            for mode in ("knn", "linear"):
                mask = b.mask(self.b, mode)
                self.assertEqual((mask[0, 0], mask[0, -1]), (7, 6))

    def test_rgb_input(self):
        img = np.zeros((9, 11, 3), np.uint8)
        img[:, :, 2] = 255
        cv2.imwrite(str(self.a), img)
        with patch.object(d, "backbone") as model:
            model.return_value.parameters.return_value = iter([torch.empty(0)])
            forward = model.return_value.forward_features
            forward.return_value = {"x_norm_patchtokens": torch.zeros(1, 1600, 384)}
            grid = extract_original(self.a)
            self.assertEqual(grid.shape, (40, 40, 384))
            self.assertEqual(grid.dtype, torch.float16)
            x = forward.call_args.args[0]
            self.assertAlmostEqual(x[0, 0, 0, 0].item(), 0.515 / 0.229, places=4)
            self.assertAlmostEqual(x[0, 2, 0, 0].item(), -0.406 / 0.225, places=4)

    def test_label_context(self):
        d.write_labels(self.a, {(1, 2): 1})
        for key in ("CLS", "H", "W"):
            with (
                patch.object(d, key, getattr(d, key) + 1),
                self.assertRaisesRegex(ValueError, "context changed"),
            ):
                d.Batch(self.paths)
        self.a.write_bytes(self.b.read_bytes())
        with self.assertRaisesRegex(ValueError, "context changed"):
            d.Batch(self.paths)
        self.assertEqual(d.labels_path(self.a).read_bytes()[:3], bytes([1, 2, 1]))

    def test_legacy(self):
        d.labels_path(self.a).write_bytes(bytes([1, 2, 1]) + bytes(294))
        b = d.Batch(self.paths)
        self.assertEqual(b.points[self.a], {(1, 2): 1})
        b.edit(self.a, (1, 2), 0)
        self.assertEqual(d.read_labels(self.a), {(1, 2): 0})
        b.edit(self.a, (1, 2), None)
        with patch.object(d, "CLS", 3):
            d.Batch(self.paths).edit(self.a, (1, 2), 3)
            self.assertEqual(d.read_labels(self.a), {(1, 2): 3})

    def test_cache_corruption(self):
        expected = d.features(self.a)
        cache = next(self.root.glob("*.rgb-*"))
        data = bytearray(cache.read_bytes())
        data[-1] ^= 1
        cache.write_bytes(data)
        d.features.cache_clear()
        self.assertTrue(torch.equal(expected, d.features(self.a)))
        self.assertEqual(self.extract.call_count, 2)
        d.features.cache_clear()
        cache.write_bytes(b"truncated")
        self.assertTrue(torch.equal(expected, d.features(self.a)))
        self.assertEqual(self.extract.call_count, 3)

    def test_external_edit(self):
        first = d.Batch(self.paths)
        second = d.Batch(self.paths)
        first.edit(self.a, (3, 4), 0)
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            second.edit(self.a, (1, 1), 1)
        self.assertEqual(d.read_labels(self.a), {(3, 4): 0})
        self.assertEqual(second.points[self.a], {})
