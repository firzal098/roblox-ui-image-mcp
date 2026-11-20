import math
import os
from typing import Any
import numpy as np
from PIL import Image
from .alpha_bleed import bleed_alpha_array


def apply_symmetry(rgba: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return rgba

    out = rgba.copy()
    h, w, _ = out.shape

    if mode in ("horizontal", "quad"):
        mid_x = w // 2
        left_half = out[:, :mid_x, :]
        out[:, w - mid_x:, :] = left_half[:, ::-1, :]

    if mode in ("vertical", "quad"):
        mid_y = h // 2
        top_half = out[:mid_y, :, :]
        out[h - mid_y:, :, :] = top_half[::-1, :, :]

    if mode not in ("horizontal", "vertical", "quad", "none"):
        raise ValueError(f"Unknown symmetry mode: {mode}")

    return out


def round_up_to_grid(val: int, mult: int) -> int:
    if mult <= 1:
        return val
    return int(math.ceil(val / float(mult)) * mult)


def crop_and_normalize(
    input_path: str,
    output_path: str | None = None,
    alpha_threshold: int = 8,
    enforce_symmetry: str = "none",
    padding_px: int = 4,
    grid_multiple: int = 8,
    target_size: list[int] | None = None,
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not output_path:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_norm.png"

    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)
    orig_h, orig_w, _ = rgba.shape

    mask = rgba[:, :, 3] > alpha_threshold
    if np.any(mask):
        ys, xs = np.where(mask)
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        cropped = rgba[y0:y1, x0:x1, :]
    else:
        y0, x0, y1, x1 = 0, 0, orig_h, orig_w
        cropped = rgba

    cropped = apply_symmetry(cropped, enforce_symmetry)
    cropped, _ = bleed_alpha_array(cropped)
    crop_h, crop_w, _ = cropped.shape

    if target_size and len(target_size) == 2:
        final_w, final_h = int(target_size[0]), int(target_size[1])
        avail_w = max(1, final_w - 2 * padding_px)
        avail_h = max(1, final_h - 2 * padding_px)
        scale = min(avail_w / float(crop_w), avail_h / float(crop_h))
        scaled_w = max(1, int(round(crop_w * scale)))
        scaled_h = max(1, int(round(crop_h * scale)))

        resized_pil = Image.fromarray(cropped, mode="RGBA").resize(
            (scaled_w, scaled_h), Image.Resampling.LANCZOS
        )
        resized = np.array(resized_pil, dtype=np.uint8)
        resized = apply_symmetry(resized, enforce_symmetry)

        canvas = np.zeros((final_h, final_w, 4), dtype=np.uint8)
        off_x = (final_w - scaled_w) // 2
        off_y = (final_h - scaled_h) // 2
        canvas[off_y:off_y + scaled_h, off_x:off_x + scaled_w, :] = resized
    else:
        padded_w = crop_w + 2 * padding_px
        padded_h = crop_h + 2 * padding_px
        final_w = round_up_to_grid(padded_w, grid_multiple)
        final_h = round_up_to_grid(padded_h, grid_multiple)

        canvas = np.zeros((final_h, final_w, 4), dtype=np.uint8)
        off_x = (final_w - crop_w) // 2
        off_y = (final_h - crop_h) // 2
        canvas[off_y:off_y + crop_h, off_x:off_x + crop_w, :] = cropped
        canvas = apply_symmetry(canvas, enforce_symmetry)

    canvas, _ = bleed_alpha_array(canvas)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(canvas, mode="RGBA").save(output_path, format="PNG")

    return {
        "input_path": input_path,
        "output_path": output_path,
        "original_size": [orig_w, orig_h],
        "trimmed_bbox": [x0, y0, x1 - x0, y1 - y0],
        "final_size": [final_w, final_h],
        "symmetry_applied": enforce_symmetry,
        "padding_px": padding_px,
    }
