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
        "saved filename and path. LoboForge Load Last Image reads that file."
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
            results.append({
                "filename": file,
                "subfolder": subfolder,
                "type": "output",
            })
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
        return {"required": {}}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "filename", "path")
    FUNCTION = "load"
    CATEGORY = "LoboForge"
    DESCRIPTION = (
        f"Read {LAST_IMAGE_POINTER_NAME} from the ComfyUI output directory and "
        "load the image it names (the last image written by LoboForge Save Last Image)."
    )

    def load(self):
        import torch

        output_dir = folder_paths.get_output_directory()
        image_path = resolve_last_image_path(output_dir)
        image = Image.open(image_path)
        image = image.convert("RGB")
        array = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0)
        return (tensor, os.path.basename(image_path), os.path.abspath(image_path))

    @classmethod
    def IS_CHANGED(cls):
        output_dir = folder_paths.get_output_directory()
        path = pointer_path(output_dir)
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
