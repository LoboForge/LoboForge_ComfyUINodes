"""Save an image and remember it in a fixed-name pointer file; load that last save later.

The pointer name does not change with the image name, so a later run can reopen
the most recently saved reference without knowing its counter suffix.
"""

import hashlib
import os

import numpy as np
from PIL import Image

import folder_paths

LAST_IMAGE_POINTER_NAME = "loboforge_last_image.txt"
DEFAULT_FILENAME_PREFIX = "LoboForge/last_image"


def pointer_path(output_dir):
    """Fixed pointer lives at the ComfyUI output root, independent of the image name."""
    return os.path.join(output_dir, LAST_IMAGE_POINTER_NAME)


def format_pointer(filename, relative_path, absolute_path):
    """Pointer text: basename, path relative to the output directory, absolute path."""
    rel = (relative_path or "").replace("\\", "/")
    return f"{filename}\n{rel}\n{absolute_path}\n"


def parse_pointer(text):
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("LoboForge Load Last Image: pointer file is empty")
    filename = lines[0]
    relative_path = lines[1] if len(lines) > 1 else filename
    absolute_path = lines[2] if len(lines) > 2 else ""
    return filename, relative_path, absolute_path


def write_last_image_pointer(output_dir, filename, relative_path, absolute_path):
    path = pointer_path(output_dir)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = format_pointer(filename, relative_path, absolute_path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return path


def resolve_last_image_path(output_dir, text=None):
    """Return the image path named by the fixed pointer file."""
    path = pointer_path(output_dir)
    if text is None:
        if not os.path.isfile(path):
            raise RuntimeError(f"LoboForge Load Last Image: missing pointer {path}")
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    filename, relative_path, absolute_path = parse_pointer(text)

    candidates = []
    rel = (relative_path or "").replace("\\", "/").lstrip("/")
    if rel:
        candidates.append(os.path.normpath(os.path.join(output_dir, rel)))
    if absolute_path:
        candidates.append(absolute_path)
    if filename:
        candidates.append(os.path.join(output_dir, os.path.basename(filename)))
        pointer_dir = os.path.dirname(path)
        candidates.append(os.path.join(pointer_dir, os.path.basename(filename)))

    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isfile(candidate):
            return candidate
    raise RuntimeError(
        f"LoboForge Load Last Image: image named by {path} was not found "
        f"({filename!r})"
    )


def preview_entry_for_saved_file(filename, subfolder):
    """UI entry Save Image uses so the frontend shows the file on the node."""
    return {
        "filename": filename,
        "subfolder": subfolder or "",
        "type": "output",
    }


def preview_entry_for_loaded_path(image_path, output_dir):
    """Point the node preview at the loaded file when it lives under a ComfyUI media root."""
    abs_path = os.path.abspath(image_path)
    roots = [("output", output_dir)]
    for kind, getter_name in (("input", "get_input_directory"), ("temp", "get_temp_directory")):
        getter = getattr(folder_paths, getter_name, None)
        if callable(getter):
            try:
                roots.append((kind, getter()))
            except Exception:
                pass
    for kind, root in roots:
        if not root:
            continue
        root_abs = os.path.abspath(root)
        try:
            rel = os.path.relpath(abs_path, root_abs)
        except ValueError:
            continue
        if rel.startswith("..") or os.path.isabs(rel):
            continue
        subfolder = os.path.dirname(rel).replace("\\", "/")
        if subfolder == ".":
            subfolder = ""
        return {
            "filename": os.path.basename(abs_path),
            "subfolder": subfolder,
            "type": kind,
        }
    return None


def write_temp_preview(image_path):
    """Copy the loaded image into the temp directory, the way Preview Image serves a view."""
    getter = getattr(folder_paths, "get_temp_directory", None)
    temp_dir = getter() if callable(getter) else os.path.join(folder_paths.get_output_directory(), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    filename = "loboforge_last_image_preview.png"
    dest = os.path.join(temp_dir, filename)
    with Image.open(image_path) as image:
        image.convert("RGB").save(dest, compress_level=1)
    return {
        "filename": filename,
        "subfolder": "",
        "type": "temp",
    }


def preview_ui_for_loaded_image(image_path, output_dir):
    entry = preview_entry_for_loaded_path(image_path, output_dir)
    if entry is None:
        entry = write_temp_preview(image_path)
    return {"images": [entry]}


def last_saved_image_path(output_dir):
    """Return the saved image path when the pointer and that file are both on disk."""
    if not os.path.isfile(pointer_path(output_dir)):
        return None
    try:
        return resolve_last_image_path(output_dir)
    except RuntimeError:
        return None


def _has_optional_image(image):
    if image is None:
        return False
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 1 and int(shape[0]) == 0:
        return False
    return True


def write_temp_preview_from_image(image):
    """Write the returned tensor into temp so the node can preview a fallback image."""
    getter = getattr(folder_paths, "get_temp_directory", None)
    temp_dir = getter() if callable(getter) else os.path.join(folder_paths.get_output_directory(), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    frames = list(_iter_images(image))
    if not frames:
        raise RuntimeError("LoboForge Load Last Image: optional image is empty")
    results = []
    for index, frame in enumerate(frames):
        filename = (
            "loboforge_last_image_preview.png"
            if len(frames) == 1
            else f"loboforge_last_image_preview_{index:05}_.png"
        )
        dest = os.path.join(temp_dir, filename)
        _tensor_to_pil(frame).convert("RGB").save(dest, compress_level=1)
        results.append({
            "filename": filename,
            "subfolder": "",
            "type": "temp",
        })
    return {"images": results}


def _as_image_batch(image):
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) == 3:
        unsqueeze = getattr(image, "unsqueeze", None)
        if callable(unsqueeze):
            return unsqueeze(0)
        return np.expand_dims(np.asarray(image), 0)
    return image


def _tensor_to_pil(image):
    array = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    if array.ndim == 4:
        array = array[0]
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    if array.shape[-1] == 4:
        return Image.fromarray(array, mode="RGBA")
    return Image.fromarray(array[..., :3], mode="RGB")


def _iter_images(images):
    if images is None:
        return
    shape = getattr(images, "shape", None)
    if shape is not None and len(shape) == 3:
        yield images
        return
    for image in images:
        yield image


class LoboForgeSaveLastImage:
    """Save IMAGE files with ComfyUI counter names and update the fixed pointer."""

    def __init__(self):
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "Image to save. A batch writes one PNG per item; the pointer names the last one.",
                }),
                "filename_prefix": ("STRING", {
                    "default": DEFAULT_FILENAME_PREFIX,
                    "tooltip": "SaveImage-style prefix. May include a subfolder under the output directory.",
                }),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "filename", "path")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "LoboForge"
    DESCRIPTION = (
        "Save the image as PNG under the ComfyUI output directory "
        f"(prefix_#####_.png) and write {LAST_IMAGE_POINTER_NAME} with the last "
        "saved filename and path. LoboForge Load Last Image reads that file. "
        "The node shows the saved image with the same preview Save Image uses."
    )

    def save(self, images, filename_prefix=DEFAULT_FILENAME_PREFIX, prompt=None, extra_pnginfo=None):
        frames = list(_iter_images(images))
        if not frames:
            raise RuntimeError("LoboForge Save Last Image: no images")

        output_dir = folder_paths.get_output_directory()
        os.makedirs(output_dir, exist_ok=True)
        prefix = (filename_prefix or DEFAULT_FILENAME_PREFIX).strip() or DEFAULT_FILENAME_PREFIX
        sample = frames[0]
        height = int(sample.shape[0])
        width = int(sample.shape[1])
        full_output_folder, filename, counter, subfolder, _prefix = folder_paths.get_save_image_path(
            prefix,
            output_dir,
            width,
            height,
        )
        os.makedirs(full_output_folder, exist_ok=True)

        results = []
        last_file = None
        last_path = None
        for batch_number, image in enumerate(frames):
            pil = _tensor_to_pil(image)
            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch_num}_{counter:05}_.png"
            dest = os.path.join(full_output_folder, file)
            pil.save(dest, compress_level=self.compress_level)
            results.append(preview_entry_for_saved_file(file, subfolder))
            last_file = file
            last_path = dest
            counter += 1

        relative_path = os.path.relpath(last_path, output_dir).replace("\\", "/")
        write_last_image_pointer(
            output_dir,
            last_file,
            relative_path,
            os.path.abspath(last_path),
        )
        return {
            "ui": {"images": results},
            "result": (images, last_file, os.path.abspath(last_path)),
        }


class LoboForgeLoadLastImage:
    """Load the image named by the fixed last-image pointer file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "image": ("IMAGE", {
                    "tooltip": "Used only when no last saved image is on disk. Ignored once a saved image exists.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "filename", "path")
    FUNCTION = "load"
    OUTPUT_NODE = True
    CATEGORY = "LoboForge"
    DESCRIPTION = (
        f"Read {LAST_IMAGE_POINTER_NAME} from the ComfyUI output directory and "
        "load the image it names (the last image written by LoboForge Save Last Image). "
        "If no saved image is on disk, return the optional image input instead. "
        "The node shows the returned image with the same preview Preview Image uses."
    )

    def load(self, image=None):
        output_dir = folder_paths.get_output_directory()
        image_path = last_saved_image_path(output_dir)
        if image_path is not None:
            import torch

            loaded = Image.open(image_path)
            loaded = loaded.convert("RGB")
            array = np.array(loaded).astype(np.float32) / 255.0
            tensor = torch.from_numpy(array).unsqueeze(0)
            return {
                "ui": preview_ui_for_loaded_image(image_path, output_dir),
                "result": (tensor, os.path.basename(image_path), os.path.abspath(image_path)),
            }
        if _has_optional_image(image):
            tensor = _as_image_batch(image)
            return {
                "ui": write_temp_preview_from_image(tensor),
                "result": (tensor, "", ""),
            }
        raise RuntimeError(
            "LoboForge Load Last Image: no saved image on disk and no optional image input"
        )

    @classmethod
    def IS_CHANGED(cls, image=None):
        output_dir = folder_paths.get_output_directory()
        path = pointer_path(output_dir)
        if last_saved_image_path(output_dir) is None:
            return float("NaN")
        if not os.path.isfile(path):
            return float("NaN")
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            digest.update(handle.read())
        try:
            image_path = resolve_last_image_path(output_dir)
            stat = os.stat(image_path)
            digest.update(str(stat.st_mtime_ns).encode("utf-8"))
            digest.update(str(stat.st_size).encode("utf-8"))
        except (OSError, RuntimeError):
            return float("NaN")
        return digest.hexdigest()


NODE_CLASS_MAPPINGS = {
    "LoboForgeSaveLastImage": LoboForgeSaveLastImage,
    "LoboForgeLoadLastImage": LoboForgeLoadLastImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoboForgeSaveLastImage": "LoboForge Save Last Image",
    "LoboForgeLoadLastImage": "LoboForge Load Last Image",
}
