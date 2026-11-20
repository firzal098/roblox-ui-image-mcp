import math
import os
from typing import Any
import numpy as np
from PIL import Image, ImageDraw
from .alpha_bleed import bleed_alpha_array
from .color_utils import hex_to_rgb, rgb_to_hex, rgb_uint8_to_lab


def detect_slice_margins_and_border(
    rgba: np.ndarray,
    delta_e_threshold: float = 5.5,
    safety_inset: int = 6,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    h, w, _ = rgba.shape
    lab = rgb_uint8_to_lab(rgba[:, :, :3])
    alpha = rgba[:, :, 3].astype(np.float32)

    y_band0, y_band1 = int(h * 0.38), max(int(h * 0.38) + 1, int(h * 0.62))
    x_band0, x_band1 = int(w * 0.38), max(int(w * 0.38) + 1, int(w * 0.62))

    cx, cy = w // 2, h // 2
    center_patch_lab = lab[y_band0:y_band1, x_band0:x_band1, :].reshape(-1, 3)
    center_lab = np.median(center_patch_lab, axis=0)
    center_alpha = float(np.median(alpha[y_band0:y_band1, x_band0:x_band1]))

    def col_matches_center(x_idx: int) -> bool:
        strip_lab = lab[y_band0:y_band1, x_idx, :]
        strip_a = alpha[y_band0:y_band1, x_idx]
        de = float(np.percentile(np.linalg.norm(strip_lab - center_lab[None, :], axis=1), 90))
        da = float(np.max(np.abs(strip_a - center_alpha)))
        return de <= delta_e_threshold and da <= 15.0

    def row_matches_center(y_idx: int) -> bool:
        strip_lab = lab[y_idx, x_band0:x_band1, :]
        strip_a = alpha[y_idx, x_band0:x_band1]
        de = float(np.percentile(np.linalg.norm(strip_lab - center_lab[None, :], axis=1), 90))
        da = float(np.max(np.abs(strip_a - center_alpha)))
        return de <= delta_e_threshold and da <= 15.0

    left_edge = cx
    while left_edge > 4 and col_matches_center(left_edge - 1):
        left_edge -= 1

    right_edge = cx
    while right_edge < w - 5 and col_matches_center(right_edge + 1):
        right_edge += 1

    top_edge = cy
    while top_edge > 4 and row_matches_center(top_edge - 1):
        top_edge -= 1

    bottom_edge = cy
    while bottom_edge < h - 5 and row_matches_center(bottom_edge + 1):
        bottom_edge += 1

    right_border_w = w - 1 - right_edge
    bottom_border_h = h - 1 - bottom_edge

    de_full = np.linalg.norm(lab - center_lab[None, None, :], axis=2)
    da_full = np.abs(alpha - center_alpha)
    non_center = (de_full > (delta_e_threshold * 1.35)) | (da_full > 20.0)

    max_x_scan = int(w * 0.44)
    max_y_scan = int(h * 0.44)

    tl_ornament = non_center[top_edge:max_y_scan, left_edge:max_x_scan]
    corner_extra_x = 0
    corner_extra_y = 0
    if np.any(tl_ornament):
        oys, oxs = np.where(tl_ornament)
        corner_extra_x = int(np.max(oxs)) + 1
        corner_extra_y = int(np.max(oys)) + 1

    top_band_h = min(h, top_edge + 6)
    ref_top_profile = np.median(lab[0:top_band_h, x_band0:x_band1, :], axis=1)
    border_invariant_left = cx
    while border_invariant_left > left_edge:
        col_prof = lab[0:top_band_h, border_invariant_left - 1, :]
        if float(np.percentile(np.linalg.norm(col_prof - ref_top_profile, axis=1), 90)) > (delta_e_threshold * 1.4):
            break
        border_invariant_left -= 1

    left_band_w = min(w, left_edge + 6)
    ref_left_profile = np.median(lab[y_band0:y_band1, 0:left_band_w, :], axis=0)
    border_invariant_top = cy
    while border_invariant_top > top_edge:
        row_prof = lab[border_invariant_top - 1, 0:left_band_w, :]
        if float(np.percentile(np.linalg.norm(row_prof - ref_left_profile, axis=1), 90)) > (delta_e_threshold * 1.4):
            break
        border_invariant_top -= 1

    min_inset = max(8, min(w, h) // 16)
    max_x_inset = max(min_inset + 2, int(w * 0.45))
    max_y_inset = max(min_inset + 2, int(h * 0.45))

    raw_left = max(left_edge + corner_extra_x, border_invariant_left) + safety_inset
    raw_right = max(right_border_w + corner_extra_x, border_invariant_left) + safety_inset
    raw_top = max(top_edge + corner_extra_y, border_invariant_top) + safety_inset
    raw_bottom = max(bottom_border_h + corner_extra_y, border_invariant_top) + safety_inset

    left = int(np.clip(raw_left, min_inset, max_x_inset))
    right = int(np.clip(raw_right, min_inset, max_x_inset))
    top = int(np.clip(raw_top, min_inset, max_y_inset))
    bottom = int(np.clip(raw_bottom, min_inset, max_y_inset))

    sym_x = max(left, right)
    sym_y = max(top, bottom)
    sym_inner_x = max(left_edge, right_border_w)
    sym_inner_y = max(top_edge, bottom_border_h)

    return (sym_x, sym_y, sym_x, sym_y), (sym_inner_x, sym_inner_y, sym_inner_x, sym_inner_y)


def detect_slice_margins(rgba: np.ndarray, delta_e_threshold: float = 5.5, safety_inset: int = 6) -> tuple[int, int, int, int]:
    corner_margins, _ = detect_slice_margins_and_border(rgba, delta_e_threshold, safety_inset)
    return corner_margins


def prepare_nine_slice(
    input_path: str,
    output_path: str | None = None,
    slice_margins: list[int] | None = None,
    flatten_center: bool = True,
    center_hex: str | None = None,
    center_alpha: int | None = None,
    compact_center_size: int | None = None,
    max_corner_inset_px: int | None = 56,
    save_debug_overlay: bool = True,
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not output_path:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_9slice.png"

    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)
    h, w, _ = rgba.shape

    if slice_margins and len(slice_margins) == 4:
        left, top, right, bottom = [int(v) for v in slice_margins]
        inner_left, inner_top, inner_right, inner_bottom = left, top, right, bottom
    else:
        (left, top, right, bottom), (inner_left, inner_top, inner_right, inner_bottom) = detect_slice_margins_and_border(rgba)

    downscale_factor = 1.0
    if max_corner_inset_px and max_corner_inset_px > 0:
        max_detected = max(left, top, right, bottom)
        if max_detected > max_corner_inset_px:
            downscale_factor = float(max_corner_inset_px) / float(max_detected)
            new_w = max(32, int(round((w * downscale_factor) / 8.0) * 8))
            new_h = max(32, int(round((h * downscale_factor) / 8.0) * 8))
            scale_x = new_w / float(w)
            scale_y = new_h / float(h)

            pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            rgba = np.array(pil_img, dtype=np.uint8)
            h, w = new_h, new_w

            left = max(8, int(math.ceil(left * scale_x)))
            right = max(8, int(math.ceil(right * scale_x)))
            top = max(8, int(math.ceil(top * scale_y)))
            bottom = max(8, int(math.ceil(bottom * scale_y)))

            inner_left = max(4, int(math.ceil(inner_left * scale_x)))
            inner_right = max(4, int(math.ceil(inner_right * scale_x)))
            inner_top = max(4, int(math.ceil(inner_top * scale_y)))
            inner_bottom = max(4, int(math.ceil(inner_bottom * scale_y)))

    x1 = max(left + 2, w - right)
    y1 = max(top + 2, h - bottom)

    interior_patch = rgba[top:y1, left:x1, :]
    if center_hex:
        fill_rgb = hex_to_rgb(center_hex)
    else:
        med_rgb = np.median(interior_patch[:, :, :3].reshape(-1, 3), axis=0)
        fill_rgb = (int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]))

    if center_alpha is not None:
        fill_a = int(np.clip(center_alpha, 0, 255))
    else:
        fill_a = int(np.median(interior_patch[:, :, 3]))

    if flatten_center:
        rgba[top:y1, left:x1, 0] = fill_rgb[0]
        rgba[top:y1, left:x1, 1] = fill_rgb[1]
        rgba[top:y1, left:x1, 2] = fill_rgb[2]
        rgba[top:y1, left:x1, 3] = fill_a
        if fill_a == 0:
            rgba[top:y1, left:x1, :3] = 0

    if compact_center_size and compact_center_size > 0:
        target_total_w = int(math.ceil((left + right + compact_center_size) / 8.0) * 8)
        target_total_h = int(math.ceil((top + bottom + compact_center_size) / 8.0) * 8)
        cur_cw = x1 - left
        cur_ch = y1 - top
        new_cw = min(cur_cw, max(8, target_total_w - left - right))
        new_ch = min(cur_ch, max(8, target_total_h - top - bottom))

        cols = list(range(0, left)) + list(range(left, left + new_cw)) + list(range(x1, w))
        rows = list(range(0, top)) + list(range(top, top + new_ch)) + list(range(y1, h))
        rgba = rgba[np.ix_(rows, cols)]
        h, w, _ = rgba.shape
        x1 = w - right
        y1 = h - bottom

    rgba, _ = bleed_alpha_array(rgba)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_pil = Image.fromarray(rgba, mode="RGBA")
    out_pil.save(output_path, format="PNG")

    debug_path = None
    if save_debug_overlay:
        stem, _ = os.path.splitext(output_path)
        debug_path = f"{stem}_debug.png"
        dbg = out_pil.copy()
        draw = ImageDraw.Draw(dbg)
        guide_color = (244, 63, 94, 235)
        draw.line([(left, 0), (left, h)], fill=guide_color, width=1)
        draw.line([(x1, 0), (x1, h)], fill=guide_color, width=1)
        draw.line([(0, top), (w, top)], fill=guide_color, width=1)
        draw.line([(0, y1), (w, y1)], fill=guide_color, width=1)
        dbg.save(debug_path, format="PNG")

    slice_rect_luau = f"Rect.new({left}, {top}, {x1}, {y1})"
    body_pad_x = int(math.ceil((inner_left + 6) / 4.0) * 4)
    body_pad_y = int(math.ceil((inner_top + 6) / 4.0) * 4)
    corner_pad_x = int(math.ceil((left + 4) / 4.0) * 4)
    corner_pad_y = int(math.ceil((top + 4) / 4.0) * 4)

    return {
        "input_path": input_path,
        "output_path": output_path,
        "debug_overlay_path": debug_path,
        "canvas_size": [w, h],
        "downscale_factor": round(downscale_factor, 4),
        "slice_margins": {
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
        },
        "inner_border_margins": {
            "left": inner_left,
            "top": inner_top,
            "right": inner_right,
            "bottom": inner_bottom,
        },
        "recommended_uipadding": {
            "body_safe_padding_px": {
                "PaddingLeft": body_pad_x,
                "PaddingRight": body_pad_x,
                "PaddingTop": body_pad_y,
                "PaddingBottom": body_pad_y,
            },
            "corner_safe_padding_px": {
                "PaddingLeft": corner_pad_x,
                "PaddingRight": corner_pad_x,
                "PaddingTop": corner_pad_y,
                "PaddingBottom": corner_pad_y,
            },
        },
        "min_recommended_container_size": [left + right + 64, top + bottom + 48],
        "slice_center_coords": [left, top, x1, y1],
        "center_fill_hex": rgb_to_hex(fill_rgb),
        "center_fill_alpha": fill_a,
        "roblox_luau": {
            "ScaleType": "Enum.ScaleType.Slice",
            "SliceCenter": slice_rect_luau,
            "SliceScale": 1,
        },
    }
