"""Stitch connected image inputs into an automatic grid."""

from __future__ import annotations

import math
import os

import numpy as np
from PIL import Image

import folder_paths

SLOT_COUNT = 8
SLOT_NAMES = tuple(f"image_{index}" for index in range(1, SLOT_COUNT + 1))


def auto_grid_shape(count):
    """Near-square rows×cols for count cells (left-to-right, top-to-bottom)."""
    count = int(count)
    if count < 1:
        raise RuntimeError("LoboForge Stitch Images: need at least one image")
    cols = int(math.ceil(math.sqrt(count)))
    rows = int(math.ceil(count / cols))
    return rows, cols


def _is_present(image):
    if image is None:
        return False
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 1 and int(shape[0]) == 0:
        return False
    return True


def collect_slot_images(slot_values):
    """Return present images in slot order, skipping empty slots."""
    if len(slot_values) != SLOT_COUNT:
        raise RuntimeError(
            f"LoboForge Stitch Images: expected {SLOT_COUNT} slots, got {len(slot_values)}"
        )

    images = [value for value in slot_values if _is_present(value)]
    if not images:
        raise RuntimeError("LoboForge Stitch Images: no images connected")
    return images


def _to_numpy_frame(image):
    array = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    if array.ndim == 4:
        array = array[0]
    if array.ndim != 3:
        raise RuntimeError(
            f"LoboForge Stitch Images: expected HWC or BHWC image, got shape {array.shape}"
        )
    return np.clip(array.astype(np.float32), 0.0, 1.0)


def _resize_frame(frame, height, width):
    if frame.shape[0] == height and frame.shape[1] == width:
        return frame
    channels = frame.shape[2]
    mode = "RGBA" if channels == 4 else "RGB"
    pil = Image.fromarray(np.clip(frame[..., :3] * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    if channels == 4:
        alpha = Image.fromarray(np.clip(frame[..., 3] * 255.0, 0, 255).astype(np.uint8), mode="L")
        pil = Image.merge("RGBA", (*pil.split(), alpha))
    resized = pil.resize((width, height), Image.Resampling.BILINEAR)
    out = np.array(resized).astype(np.float32) / 255.0
    if out.ndim == 2:
        out = out[..., None]
    if out.shape[2] == 3 and channels == 4:
        alpha = np.ones((height, width, 1), dtype=np.float32)
        out = np.concatenate([out, alpha], axis=2)
    return out


def stitch_frames(frames):
    """Stitch a list of HWC float images into one HWC grid image."""
    if not frames:
        raise RuntimeError("LoboForge Stitch Images: no images to stitch")
    frames = [_to_numpy_frame(frame) for frame in frames]
    rows, cols = auto_grid_shape(len(frames))
    cell_h = max(int(frame.shape[0]) for frame in frames)
    cell_w = max(int(frame.shape[1]) for frame in frames)
    channels = max(int(frame.shape[2]) for frame in frames)
    normalized = []
    for frame in frames:
        if frame.shape[2] < channels:
            pad = np.ones(
                (frame.shape[0], frame.shape[1], channels - frame.shape[2]),
                dtype=np.float32,
            )
            frame = np.concatenate([frame, pad], axis=2)
        elif frame.shape[2] > channels:
            frame = frame[..., :channels]
        normalized.append(_resize_frame(frame, cell_h, cell_w))

    canvas = np.zeros((rows * cell_h, cols * cell_w, channels), dtype=np.float32)
    for index, frame in enumerate(normalized):
        row = index // cols
        col = index % cols
        y0 = row * cell_h
        x0 = col * cell_w
        canvas[y0 : y0 + cell_h, x0 : x0 + cell_w] = frame
    return canvas, rows, cols


def write_temp_preview(image_batch):
    """Write the stitched IMAGE to temp for ComfyUI's built-in ui.images preview."""
    getter = getattr(folder_paths, "get_temp_directory", None)
    temp_dir = getter() if callable(getter) else os.path.join(folder_paths.get_output_directory(), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    frame = _to_numpy_frame(image_batch)
    filename = "loboforge_stitch_images_preview.png"
    dest = os.path.join(temp_dir, filename)
    Image.fromarray(np.clip(frame[..., :3] * 255.0, 0, 255).astype(np.uint8)).save(
        dest,
        compress_level=1,
    )
    return {
        "images": [{
            "filename": filename,
            "subfolder": "",
            "type": "temp",
        }]
    }


class LoboForgeStitchImages:
    """Build an automatic grid from whatever optional image inputs are connected."""

    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            name: ("IMAGE", {
                "tooltip": (
                    "Optional image slot. Empty slots are skipped; only connected "
                    "images are placed into the grid in slot order."
                ),
            })
            for name in SLOT_NAMES
        }
        return {"required": {}, "optional": optional}

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("image", "rows", "cols", "count")
    FUNCTION = "stitch"
    OUTPUT_NODE = True
    CATEGORY = "LoboForge"
    DESCRIPTION = (
        "Stitch connected image_1..image_8 into an automatic near-square grid. "
        "Empty slots are skipped. Shows the result with ComfyUI ui.images preview."
    )

    def stitch(
        self,
        image_1=None,
        image_2=None,
        image_3=None,
        image_4=None,
        image_5=None,
        image_6=None,
        image_7=None,
        image_8=None,
    ):
        slots = [
            image_1,
            image_2,
            image_3,
            image_4,
            image_5,
            image_6,
            image_7,
            image_8,
        ]
        images = collect_slot_images(slots)
        canvas, rows, cols = stitch_frames(images)
        import torch

        tensor = torch.from_numpy(canvas).unsqueeze(0)
        return {
            "ui": write_temp_preview(tensor),
            "result": (tensor, rows, cols, len(images)),
        }


NODE_CLASS_MAPPINGS = {
    "LoboForgeStitchImages": LoboForgeStitchImages,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoboForgeStitchImages": "LoboForge Stitch Images",
}
