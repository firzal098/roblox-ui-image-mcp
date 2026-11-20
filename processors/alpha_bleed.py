import os
from typing import Any
import numpy as np
from PIL import Image
from scipy import ndimage


def bleed_alpha_array(
    rgba: np.ndarray,
    source_alpha_threshold: int = 24,
) -> tuple[np.ndarray, int]:
    out = rgba.copy()
    alpha = out[:, :, 3]
    source_mask = alpha >= source_alpha_threshold

    if not np.any(source_mask):
        source_mask = alpha > 0
    if not np.any(source_mask):
        return out, 0

    target_mask = ~source_mask
    if not np.any(target_mask):
        return out, 0

    _, indices = ndimage.distance_transform_edt(target_mask, return_indices=True)
    nearest_y = indices[0][target_mask]
    nearest_x = indices[1][target_mask]
    out[target_mask, 0] = out[nearest_y, nearest_x, 0]
    out[target_mask, 1] = out[nearest_y, nearest_x, 1]
    out[target_mask, 2] = out[nearest_y, nearest_x, 2]
    return out, int(np.sum(target_mask))


def bleed_alpha(
    input_path: str,
    output_path: str | None = None,
    source_alpha_threshold: int = 24,
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not output_path:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_bled.png"

    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)
    bled_rgba, pixels_bled = bleed_alpha_array(rgba, source_alpha_threshold=source_alpha_threshold)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(bled_rgba, mode="RGBA").save(output_path, format="PNG")

    return {
        "input_path": input_path,
        "output_path": output_path,
        "source_alpha_threshold": source_alpha_threshold,
        "pixels_bled": pixels_bled,
        "dimensions": [int(bled_rgba.shape[1]), int(bled_rgba.shape[0])],
    }
