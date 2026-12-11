"""Filename write/read tests for last-image pointer nodes.

Uses synthetic arrays only. Does not inspect image pixels with vision tools.
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
# Installed layout is ComfyUI/custom_nodes/LoboForge; this checkout is the pack root.
ROOT = HERE.parents[1] if HERE.name == "LoboForge" and len(HERE.parents) > 1 else HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _install_stubs(output_dir):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: output_dir

    def get_save_image_path(filename_prefix, output_dir, image_width=0, image_height=0):
        prefix = (filename_prefix or "ComfyUI").replace("\\", "/")
        subfolder = os.path.dirname(prefix)
        filename = os.path.basename(prefix) or "ComfyUI"
        full_output_folder = os.path.join(output_dir, subfolder) if subfolder else output_dir
        os.makedirs(full_output_folder, exist_ok=True)
        counter = 1
        existing = [
            name for name in os.listdir(full_output_folder)
            if name.startswith(filename + "_") and name.endswith(".png")
        ]
        if existing:
            nums = []
            for name in existing:
                stem = name[len(filename) + 1 : -4]
                if stem.endswith("_"):
                    stem = stem[:-1]
                if stem.isdigit():
                    nums.append(int(stem))
            if nums:
                counter = max(nums) + 1
        return full_output_folder, filename, counter, subfolder, filename_prefix

    folder_paths.get_save_image_path = get_save_image_path
    sys.modules["folder_paths"] = folder_paths
    return folder_paths


class LastImagePointerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="loboforge_last_")
        self.output_dir = self.tmp.name
        _install_stubs(self.output_dir)
        sys.modules.pop("last_image", None)
        sys.modules.pop("custom_nodes.LoboForge.last_image", None)

    def tearDown(self):
        self.tmp.cleanup()

    def _mod(self):
        import importlib

        if "last_image" in sys.modules:
            return importlib.reload(sys.modules["last_image"])
        try:
            from custom_nodes.LoboForge import last_image
        except ImportError:
            import last_image

        return last_image

    def test_pointer_name_is_fixed(self):
        mod = self._mod()
        self.assertEqual(mod.LAST_IMAGE_POINTER_NAME, "loboforge_last_image.txt")
        self.assertEqual(
            mod.pointer_path(self.output_dir),
            os.path.join(self.output_dir, "loboforge_last_image.txt"),
        )

    def test_write_and_read_pointer_roundtrip(self):
        mod = self._mod()
        image_dir = Path(self.output_dir) / "LoboForge"
        image_dir.mkdir()
        image_path = image_dir / "last_image_00001_.png"
        image_path.write_bytes(b"png")
        mod.write_last_image_pointer(
            self.output_dir,
            "last_image_00001_.png",
            "LoboForge/last_image_00001_.png",
            str(image_path),
        )
        pointer = Path(mod.pointer_path(self.output_dir))
        self.assertTrue(pointer.is_file())
        text = pointer.read_text(encoding="utf-8")
        self.assertIn("last_image_00001_.png", text)
        self.assertIn("LoboForge/last_image_00001_.png", text)
        resolved = mod.resolve_last_image_path(self.output_dir)
        self.assertEqual(os.path.abspath(resolved), os.path.abspath(image_path))

    def test_later_write_replaces_pointer_with_last_name(self):
        mod = self._mod()
        first = Path(self.output_dir) / "first_00001_.png"
        second = Path(self.output_dir) / "second_00002_.png"
        first.write_bytes(b"a")
        second.write_bytes(b"b")
        mod.write_last_image_pointer(self.output_dir, first.name, first.name, str(first))
        mod.write_last_image_pointer(self.output_dir, second.name, second.name, str(second))
        text = Path(mod.pointer_path(self.output_dir)).read_text(encoding="utf-8")
        self.assertIn("second_00002_.png", text.splitlines()[0])
        self.assertNotEqual(text.splitlines()[0], "first_00001_.png")
        resolved = mod.resolve_last_image_path(self.output_dir)
        self.assertEqual(os.path.basename(resolved), "second_00002_.png")

    def test_missing_pointer_raises(self):
        mod = self._mod()
        with self.assertRaises(RuntimeError) as ctx:
            mod.resolve_last_image_path(self.output_dir)
        self.assertIn("missing pointer", str(ctx.exception))

    def test_save_writes_png_and_pointer_names_last_batch_item(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is required to write PNG files")

        import numpy as np

        mod = self._mod()
        batch = np.zeros((2, 4, 6, 3), dtype=np.float32)
        batch[1] = 0.5
        node = mod.LoboForgeSaveLastImage()
        result = node.save(batch, filename_prefix="LoboForge/last_image")
        self.assertIn("ui", result)
        preview = result["ui"]["images"]
        self.assertEqual(len(preview), 2)
        self.assertEqual(preview[-1]["filename"], result["result"][1])
        self.assertEqual(preview[-1]["subfolder"], "LoboForge")
        self.assertEqual(preview[-1]["type"], "output")
        filename, path = result["result"][1], result["result"][2]
        self.assertTrue(filename.endswith(".png"))
        self.assertTrue(os.path.isfile(path))
        saved = sorted(Path(self.output_dir, "LoboForge").glob("*.png"))
        self.assertEqual(len(saved), 2)
        self.assertEqual(os.path.basename(path), saved[-1].name)
        pointer = Path(self.output_dir) / "loboforge_last_image.txt"
        lines = pointer.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], saved[-1].name)
        self.assertEqual(lines[1], f"LoboForge/{saved[-1].name}")
        self.assertEqual(mod.resolve_last_image_path(self.output_dir), os.path.abspath(path))

        # A second save advances the counter and the fixed file follows the newest file.
        node.save(batch[:1], filename_prefix="LoboForge/last_image")
        lines = pointer.read_text(encoding="utf-8").splitlines()
        newest = sorted(Path(self.output_dir, "LoboForge").glob("*.png"))[-1]
        self.assertEqual(lines[0], newest.name)
        self.assertEqual(pointer.name, "loboforge_last_image.txt")

    def test_load_reads_pointer_and_returns_filename(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is required to load PNG files")

        import numpy as np

        mod = self._mod()
        image_dir = Path(self.output_dir) / "LoboForge"
        image_dir.mkdir()
        image_path = image_dir / "last_image_00003_.png"
        Image.new("RGB", (6, 4), (10, 20, 30)).save(image_path)
        mod.write_last_image_pointer(
            self.output_dir,
            image_path.name,
            f"LoboForge/{image_path.name}",
            str(image_path),
        )

        class _Torch:
            @staticmethod
            def from_numpy(array):
                return array

        fake_torch = types.SimpleNamespace(from_numpy=_Torch.from_numpy)
        # unsqueeze is used on the from_numpy result; wrap arrays.
        class _Arr:
            def __init__(self, array):
                self.array = array

            def unsqueeze(self, _dim):
                return np.expand_dims(self.array, 0)

        fake_torch = types.SimpleNamespace(from_numpy=lambda array: _Arr(array))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            loaded = mod.LoboForgeLoadLastImage().load()
        tensor, filename, path = loaded["result"]
        self.assertEqual(filename, "last_image_00003_.png")
        self.assertEqual(os.path.abspath(path), os.path.abspath(image_path))
        self.assertEqual(tuple(tensor.shape), (1, 4, 6, 3))
        preview = loaded["ui"]["images"]
        self.assertEqual(len(preview), 1)
        self.assertEqual(preview[0]["filename"], "last_image_00003_.png")
        self.assertEqual(preview[0]["subfolder"], "LoboForge")
        self.assertEqual(preview[0]["type"], "output")
        self.assertTrue(mod.LoboForgeLoadLastImage.OUTPUT_NODE)
        self.assertTrue(mod.LoboForgeSaveLastImage.OUTPUT_NODE)

    def test_load_preview_copies_outside_file_into_temp(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is required to write PNG files")

        mod = self._mod()
        outside = tempfile.TemporaryDirectory(prefix="loboforge_outside_")
        try:
            image_path = Path(outside.name) / "elsewhere.png"
            Image.new("RGB", (4, 4), (1, 2, 3)).save(image_path)
            ui = mod.preview_ui_for_loaded_image(str(image_path), self.output_dir)
            entry = ui["images"][0]
            self.assertEqual(entry["type"], "temp")
            self.assertEqual(entry["filename"], "loboforge_last_image_preview.png")
            copied = Path(self.output_dir) / "temp" / entry["filename"]
            self.assertTrue(copied.is_file())
        finally:
            outside.cleanup()

    def _fake_torch(self):
        import numpy as np

        class _Arr:
            def __init__(self, array):
                self.array = array

            def unsqueeze(self, _dim):
                return np.expand_dims(self.array, 0)

        return types.SimpleNamespace(from_numpy=lambda array: _Arr(array))

    def test_load_uses_optional_image_when_nothing_saved(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is required to write PNG files")

        import numpy as np

        mod = self._mod()
        fallback = np.zeros((1, 4, 6, 3), dtype=np.float32)
        fallback[0, :, :, 0] = 0.25
        loaded = mod.LoboForgeLoadLastImage().load(image=fallback)
        tensor, filename, path = loaded["result"]
        self.assertIs(tensor, fallback)
        self.assertEqual(filename, "")
        self.assertEqual(path, "")
        preview = loaded["ui"]["images"]
        self.assertEqual(len(preview), 1)
        self.assertEqual(preview[0]["type"], "temp")
        self.assertEqual(preview[0]["filename"], "loboforge_last_image_preview.png")
        self.assertTrue((Path(self.output_dir) / "temp" / preview[0]["filename"]).is_file())
        optional = mod.LoboForgeLoadLastImage.INPUT_TYPES()["optional"]
        self.assertIn("image", optional)
        self.assertEqual(optional["image"][0], "IMAGE")

    def test_load_keeps_saved_image_when_optional_image_is_connected(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is required to load PNG files")

        import numpy as np

        mod = self._mod()
        image_dir = Path(self.output_dir) / "LoboForge"
        image_dir.mkdir()
        image_path = image_dir / "last_image_00004_.png"
        Image.new("RGB", (6, 4), (10, 20, 30)).save(image_path)
        mod.write_last_image_pointer(
            self.output_dir,
            image_path.name,
            f"LoboForge/{image_path.name}",
            str(image_path),
        )
        fallback = np.ones((1, 2, 2, 3), dtype=np.float32)
        with mock.patch.dict(sys.modules, {"torch": self._fake_torch()}):
            loaded = mod.LoboForgeLoadLastImage().load(image=fallback)
        tensor, filename, path = loaded["result"]
        self.assertEqual(filename, "last_image_00004_.png")
        self.assertEqual(os.path.abspath(path), os.path.abspath(image_path))
        self.assertIsNot(tensor, fallback)
        self.assertEqual(tuple(tensor.shape), (1, 4, 6, 3))
        preview = loaded["ui"]["images"][0]
        self.assertEqual(preview["filename"], "last_image_00004_.png")
        self.assertEqual(preview["type"], "output")

    def test_load_errors_when_nothing_saved_and_no_optional_image(self):
        mod = self._mod()
        with self.assertRaises(RuntimeError) as ctx:
            mod.LoboForgeLoadLastImage().load()
        self.assertIn("no saved image on disk and no optional image input", str(ctx.exception))

    def test_load_uses_optional_image_when_pointer_names_missing_file(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow is required to write PNG files")

        import numpy as np

        mod = self._mod()
        mod.write_last_image_pointer(
            self.output_dir,
            "missing_00001_.png",
            "LoboForge/missing_00001_.png",
            os.path.join(self.output_dir, "LoboForge", "missing_00001_.png"),
        )
        fallback = np.zeros((1, 3, 3, 3), dtype=np.float32)
        loaded = mod.LoboForgeLoadLastImage().load(image=fallback)
        tensor, filename, path = loaded["result"]
        self.assertIs(tensor, fallback)
        self.assertEqual(filename, "")
        self.assertEqual(loaded["ui"]["images"][0]["type"], "temp")

    def test_nodes_are_registered_with_pack_names(self):
        mod = self._mod()
        self.assertIn("LoboForgeSaveLastImage", mod.NODE_CLASS_MAPPINGS)
        self.assertIn("LoboForgeLoadLastImage", mod.NODE_CLASS_MAPPINGS)
        self.assertEqual(
            mod.NODE_DISPLAY_NAME_MAPPINGS["LoboForgeSaveLastImage"],
            "LoboForge Save Last Image",
        )
        self.assertEqual(
            mod.NODE_DISPLAY_NAME_MAPPINGS["LoboForgeLoadLastImage"],
            "LoboForge Load Last Image",
        )
        self.assertEqual(mod.LoboForgeSaveLastImage.CATEGORY, "LoboForge")
        self.assertEqual(mod.LoboForgeLoadLastImage.CATEGORY, "LoboForge")


if __name__ == "__main__":
    unittest.main()
