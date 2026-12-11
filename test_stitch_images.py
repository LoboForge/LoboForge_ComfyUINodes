"""Layout and empty-slot tests for LoboForge Stitch Images.

Uses synthetic float tensors only. Does not inspect image pixels with vision tools.
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if HERE.name == "LoboForge" and len(HERE.parents) > 1 else HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _install_folder_paths(output_dir):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: output_dir
    folder_paths.get_temp_directory = lambda: os.path.join(output_dir, "temp")
    sys.modules["folder_paths"] = folder_paths
    return folder_paths


class StitchImagesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="loboforge_stitch_")
        self.output_dir = self.tmp.name
        _install_folder_paths(self.output_dir)
        sys.modules.pop("stitch_images", None)
        sys.modules.pop("custom_nodes.LoboForge.stitch_images", None)

    def tearDown(self):
        self.tmp.cleanup()

    def _mod(self):
        import importlib

        if "stitch_images" in sys.modules:
            return importlib.reload(sys.modules["stitch_images"])
        try:
            from custom_nodes.LoboForge import stitch_images
        except ImportError:
            import stitch_images

        return stitch_images

    def _rgb(self, h, w, value=0.25):
        return np.full((1, h, w, 3), float(value), dtype=np.float32)

    def _fake_torch(self):
        class _Arr:
            def __init__(self, array):
                self.array = array
                self.shape = array.shape

            def unsqueeze(self, _dim):
                return np.expand_dims(self.array, 0)

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        return types.SimpleNamespace(from_numpy=lambda array: _Arr(array))

    def test_auto_grid_shape_is_near_square(self):
        mod = self._mod()
        self.assertEqual(mod.auto_grid_shape(1), (1, 1))
        self.assertEqual(mod.auto_grid_shape(2), (1, 2))
        self.assertEqual(mod.auto_grid_shape(3), (2, 2))
        self.assertEqual(mod.auto_grid_shape(4), (2, 2))
        self.assertEqual(mod.auto_grid_shape(5), (2, 3))
        self.assertEqual(mod.auto_grid_shape(6), (2, 3))
        self.assertEqual(mod.auto_grid_shape(7), (3, 3))
        self.assertEqual(mod.auto_grid_shape(8), (3, 3))
        self.assertEqual(mod.auto_grid_shape(9), (3, 3))

    def test_collect_accepts_contiguous_slots(self):
        mod = self._mod()
        a = self._rgb(4, 4, 0.1)
        b = self._rgb(4, 4, 0.2)
        c = self._rgb(4, 4, 0.3)
        slots = [a, b, c, None, None, None, None, None]
        out = mod.collect_slot_images(slots)
        self.assertEqual(len(out), 3)
        self.assertIs(out[0], a)
        self.assertIs(out[2], c)

    def test_collect_skips_empty_earlier_slots(self):
        mod = self._mod()
        first = self._rgb(2, 2, 0.1)
        fifth = self._rgb(2, 2, 0.5)
        # Slot 4 null, slot 5 present — empty slots are skipped, not errors.
        slots = [first, None, None, None, fifth, None, None, None]
        out = mod.collect_slot_images(slots)
        self.assertEqual(len(out), 2)
        self.assertIs(out[0], first)
        self.assertIs(out[1], fifth)

    def test_collect_skips_empty_first_slot(self):
        mod = self._mod()
        second = self._rgb(2, 2, 0.2)
        slots = [None, second, None, None, None, None, None, None]
        out = mod.collect_slot_images(slots)
        self.assertEqual(out, [second])

    def test_empty_slots_raise(self):
        mod = self._mod()
        with self.assertRaises(RuntimeError) as ctx:
            mod.collect_slot_images([None] * 8)
        self.assertIn("no images connected", str(ctx.exception))

    def test_stitch_frames_builds_expected_canvas_size(self):
        mod = self._mod()
        frames = [self._rgb(4, 6, 0.1 + 0.1 * i)[0] for i in range(3)]
        canvas, rows, cols = mod.stitch_frames(frames)
        self.assertEqual((rows, cols), (2, 2))
        self.assertEqual(canvas.shape, (8, 12, 3))
        self.assertTrue(np.allclose(canvas[0:4, 0:6], frames[0]))
        self.assertTrue(np.allclose(canvas[0:4, 6:12], frames[1]))
        self.assertTrue(np.allclose(canvas[4:8, 0:6], frames[2]))
        self.assertTrue(np.allclose(canvas[4:8, 6:12], 0.0))

    def test_node_stitch_returns_preview_and_layout(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is required for preview writes")

        mod = self._mod()
        with mock.patch.dict(sys.modules, {"torch": self._fake_torch()}):
            out = mod.LoboForgeStitchImages().stitch(
                image_1=self._rgb(4, 4, 0.2),
                image_2=self._rgb(4, 4, 0.4),
            )
        image, rows, cols, count = out["result"]
        self.assertEqual((rows, cols, count), (1, 2, 2))
        self.assertEqual(tuple(image.shape), (1, 4, 8, 3))
        preview = out["ui"]["images"][0]
        self.assertEqual(preview["type"], "temp")
        self.assertEqual(preview["filename"], "loboforge_stitch_images_preview.png")
        self.assertTrue((Path(self.output_dir) / "temp" / preview["filename"]).is_file())
        self.assertTrue(mod.LoboForgeStitchImages.OUTPUT_NODE)

    def test_node_skips_empty_slots_and_stitches_present_images(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is required for preview writes")

        mod = self._mod()
        with mock.patch.dict(sys.modules, {"torch": self._fake_torch()}):
            out = mod.LoboForgeStitchImages().stitch(
                image_1=self._rgb(4, 4, 0.2),
                image_5=self._rgb(4, 4, 0.8),
            )
        image, rows, cols, count = out["result"]
        self.assertEqual((rows, cols, count), (1, 2, 2))
        self.assertEqual(tuple(image.shape), (1, 4, 8, 3))
        self.assertTrue(np.allclose(image[0, 0:4, 0:4], 0.2))
        self.assertTrue(np.allclose(image[0, 0:4, 4:8], 0.8))

    def test_registration_and_slot_names(self):
        mod = self._mod()
        self.assertIn("LoboForgeStitchImages", mod.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            mod.NODE_DISPLAY_NAME_MAPPINGS["LoboForgeStitchImages"],
            "LoboForge Stitch Images",
        )
        self.assertEqual(mod.LoboForgeStitchImages.CATEGORY, "LoboForge")
        optional = mod.LoboForgeStitchImages.INPUT_TYPES()["optional"]
        self.assertEqual(tuple(optional.keys()), mod.SLOT_NAMES)
        self.assertEqual(len(optional), 8)
        for name in mod.SLOT_NAMES:
            self.assertEqual(optional[name][0], "IMAGE")


if __name__ == "__main__":
    unittest.main()
