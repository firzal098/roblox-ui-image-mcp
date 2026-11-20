import os
from typing import Any
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from .alpha_bleed import bleed_alpha_array
from .color_utils import hex_to_rgb, rgb_to_hex, rgb_uint8_to_lab


def detect_corner_matte(rgb: np.ndarray, patch_size: int = 5) -> tuple[tuple[int, int, int], float]:
    h, w, _ = rgb.shape
    p = min(patch_size, max(1, h // 4), max(1, w // 4))
    corners = np.concatenate([
        rgb[:p, :p].reshape(-1, 3),
        rgb[:p, w - p:].reshape(-1, 3),
        rgb[h - p:, :p].reshape(-1, 3),
        rgb[h - p:, w - p:].reshape(-1, 3),
    ], axis=0)
    median_rgb = np.median(corners, axis=0)
    std_val = float(np.mean(np.std(corners.astype(np.float32), axis=0)))
    return (int(median_rgb[0]), int(median_rgb[1]), int(median_rgb[2])), std_val


def border_connected_mask(candidate_mask: np.ndarray) -> np.ndarray:
    labeled, num_features = ndimage.label(candidate_mask)
    if num_features == 0:
        return np.zeros_like(candidate_mask, dtype=bool)

    border_labels = set()
    border_labels.update(np.unique(labeled[0, :]).tolist())
    border_labels.update(np.unique(labeled[-1, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0]).tolist())
    border_labels.update(np.unique(labeled[:, -1]).tolist())
    border_labels.discard(0)

    if not border_labels:
        return np.zeros_like(candidate_mask, dtype=bool)

    return np.isin(labeled, list(border_labels))


def compute_chroma_spill(rgb: np.ndarray, matte_rgb: tuple[int, int, int]) -> tuple[np.ndarray | None, float]:
    prim = [idx for idx in range(3) if matte_rgb[idx] >= 180]
    sec = [idx for idx in range(3) if matte_rgb[idx] <= 80]
    if not prim or not sec:
        return None, 0.0

    matte_arr = np.array(matte_rgb, dtype=np.float32)
    matte_ref = float(np.min(matte_arr[prim]) - np.max(matte_arr[sec]))
    if matte_ref <= 40.0:
        return None, 0.0

    rgb_f = rgb.astype(np.float32)
    spill = np.min(rgb_f[:, :, prim], axis=2) - np.max(rgb_f[:, :, sec], axis=2)
    return spill, matte_ref


def remove_chroma_matte(
    rgba: np.ndarray,
    matte_rgb: tuple[int, int, int],
    tolerance_delta_e: float = 18.0,
    ramp_delta_e: float = 8.0,
    defringe_px: int = 2,
) -> np.ndarray:
    out = rgba.copy()
    rgb = out[:, :, :3]
    alpha = out[:, :, 3].astype(np.float32)

    img_lab = rgb_uint8_to_lab(rgb)
    matte_arr = np.array([[matte_rgb]], dtype=np.uint8)
    matte_lab = rgb_uint8_to_lab(matte_arr)[0, 0]

    delta_e = np.linalg.norm(img_lab - matte_lab[None, None, :], axis=2)
    spill_map, matte_ref = compute_chroma_spill(rgb, matte_rgb)

    raw_bg = delta_e <= tolerance_delta_e
    bg_mask = border_connected_mask(raw_bg)

    alpha[bg_mask] = 0.0

    if ramp_delta_e > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated_bg = cv2.dilate(bg_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        transition_zone = dilated_bg & (~bg_mask) & (delta_e < (tolerance_delta_e + ramp_delta_e))
        ramp_alpha = np.clip((delta_e - tolerance_delta_e) / ramp_delta_e, 0.0, 1.0) * 255.0
        alpha[transition_zone] = np.minimum(alpha[transition_zone], ramp_alpha[transition_zone])

    if defringe_px > 0:
        k_size = defringe_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        near_bg = cv2.dilate(bg_mask.astype(np.uint8), kernel, iterations=1).astype(bool)

        if spill_map is not None:
            edge_spill = near_bg & (~bg_mask) & (spill_map > 8.0)
            if np.any(edge_spill):
                spill_alpha = np.clip(
                    1.0 - (spill_map - 8.0) / max(80.0, matte_ref * 0.55), 0.0, 1.0
                ) * 255.0
                alpha[edge_spill] = np.minimum(alpha[edge_spill], spill_alpha[edge_spill])

            fringe_zone = near_bg & (~bg_mask) & (
                (delta_e < (tolerance_delta_e + ramp_delta_e * 2.2)) | (spill_map > 8.0)
            )
            clean_interior = (~bg_mask) & (~fringe_zone) & (spill_map <= 8.0) & (alpha >= 220)
            if not np.any(clean_interior):
                clean_interior = (~bg_mask) & (~fringe_zone) & (alpha >= 220)
        else:
            fringe_zone = near_bg & (~bg_mask) & (delta_e < (tolerance_delta_e + ramp_delta_e * 2.2))
            clean_interior = (~bg_mask) & (~fringe_zone) & (alpha >= 220)

        if np.any(clean_interior) and np.any(fringe_zone):
            _, indices = ndimage.distance_transform_edt(~clean_interior, return_indices=True)
            nearest_y = indices[0][fringe_zone]
            nearest_x = indices[1][fringe_zone]
            rgb[fringe_zone] = rgb[nearest_y, nearest_x]

    out[:, :, :3] = rgb
    out[:, :, 3] = np.clip(np.round(alpha), 0, 255).astype(np.uint8)
    out, _ = bleed_alpha_array(out)
    return out


def remove_background(
    input_path: str,
    output_path: str | None = None,
    mode: str = "hybrid",
    matte_hex: str | None = None,
    tolerance_delta_e: float = 18.0,
    ramp_delta_e: float = 8.0,
    defringe_px: int = 2,
    preserve_interior_holes: bool = False,
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not output_path:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_nobg.png"

    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)

    detected_rgb, corner_std = detect_corner_matte(rgba[:, :, :3])
    explicit_rgb = hex_to_rgb(matte_hex) if matte_hex else None
    active_matte_rgb = explicit_rgb or detected_rgb

    used_method = mode
    if mode == "chroma_matte" or (mode == "hybrid" and (explicit_rgb is not None or corner_std < 14.0)):
        used_method = "chroma_matte"
        result_rgba = remove_chroma_matte(
            rgba,
            active_matte_rgb,
            tolerance_delta_e=tolerance_delta_e,
            ramp_delta_e=ramp_delta_e,
            defringe_px=defringe_px,
        )
    elif mode in ("neural_rembg", "hybrid"):
        import rembg

        rembg_out = rembg.remove(pil_img)
        result_rgba = np.array(rembg_out.convert("RGBA"), dtype=np.uint8)
        used_method = "neural_rembg"

        if mode == "hybrid" and not preserve_interior_holes:
            fg_binary = result_rgba[:, :, 3] >= 128
            filled_fg = ndimage.binary_fill_holes(fg_binary)
            restored_interior = filled_fg & (~fg_binary)
            if np.any(restored_interior):
                result_rgba[restored_interior, :3] = rgba[restored_interior, :3]
                result_rgba[restored_interior, 3] = 255
                used_method = "hybrid_rembg_hole_filled"

        if defringe_px > 0 and corner_std < 25.0:
            result_rgba = remove_chroma_matte(
                result_rgba,
                active_matte_rgb,
                tolerance_delta_e=tolerance_delta_e * 0.75,
                ramp_delta_e=ramp_delta_e,
                defringe_px=defringe_px,
            )
    else:
        raise ValueError(f"Unknown background removal mode: {mode}")

    if not preserve_interior_holes and used_method == "chroma_matte":
        fg_mask = result_rgba[:, :, 3] > 0
        filled = ndimage.binary_fill_holes(fg_mask)
        pinholes = filled & (~fg_mask)
        if np.any(pinholes):
            result_rgba[pinholes, :3] = rgba[pinholes, :3]
            result_rgba[pinholes, 3] = 255

    result_rgba, _ = bleed_alpha_array(result_rgba)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(result_rgba, mode="RGBA").save(output_path, format="PNG")

    total_px = result_rgba.shape[0] * result_rgba.shape[1]
    opaque_px = int(np.sum(result_rgba[:, :, 3] >= 250))
    transparent_px = int(np.sum(result_rgba[:, :, 3] == 0))

    return {
        "input_path": input_path,
        "output_path": output_path,
        "method_used": used_method,
        "matte_hex_used": rgb_to_hex(active_matte_rgb),
        "corner_std": round(corner_std, 2),
        "opaque_ratio": round(opaque_px / max(1, total_px), 4),
        "transparent_ratio": round(transparent_px / max(1, total_px), 4),
    }
