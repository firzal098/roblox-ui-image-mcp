import os
from typing import Any
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from .color_utils import hex_to_rgb, rgb_uint8_to_lab


def detect_canvas_edge_clipping(rgba: np.ndarray, alpha_threshold: int = 32, max_edge_ratio: float = 0.03) -> dict[str, Any]:
    h, w, _ = rgba.shape
    if h < 8 or w < 8:
        return {"edge_clipped": False, "clipped_sides": [], "side_ratios": {}}

    alpha = rgba[:, :, 3]
    top_ratio = float(np.mean(alpha[0, :] > alpha_threshold))
    bottom_ratio = float(np.mean(alpha[h - 1, :] > alpha_threshold))
    left_ratio = float(np.mean(alpha[:, 0] > alpha_threshold))
    right_ratio = float(np.mean(alpha[:, w - 1] > alpha_threshold))

    side_ratios = {
        "top": round(top_ratio, 4),
        "bottom": round(bottom_ratio, 4),
        "left": round(left_ratio, 4),
        "right": round(right_ratio, 4),
    }
    clipped_sides = [side for side, ratio in side_ratios.items() if ratio > max_edge_ratio]

    return {
        "edge_clipped": len(clipped_sides) > 0,
        "clipped_sides": clipped_sides,
        "side_ratios": side_ratios,
    }


def detect_interior_text_clutter(rgba: np.ndarray) -> dict[str, Any]:
    h, w, _ = rgba.shape
    if h < 32 or w < 32:
        return {"suspected_text": False, "glyph_component_count": 0, "colinear_cluster_size": 0}

    y0, y1 = int(h * 0.24), int(h * 0.76)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    roi = rgba[y0:y1, x0:x1, :]
    roi_alpha = roi[:, :, 3]

    if np.mean(roi_alpha >= 180) < 0.25:
        return {"suspected_text": False, "glyph_component_count": 0, "colinear_cluster_size": 0}

    gray = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_RGB2GRAY)
    med_val = float(np.median(gray))
    diff = np.abs(gray.astype(np.float32) - med_val).astype(np.uint8)
    _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    roi_h, roi_w = gray.shape
    min_h = max(5, int(roi_h * 0.04))
    max_h = max(min_h + 4, int(roi_h * 0.45))

    glyph_centers: list[tuple[float, float, int]] = []
    for idx in range(1, num_labels):
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if min_h <= bh <= max_h and 2 <= bw <= max_h and 8 <= area <= (max_h * max_h * 0.75):
            aspect = bw / float(max(1, bh))
            if 0.15 <= aspect <= 2.4:
                glyph_centers.append((float(centroids[idx][0]), float(centroids[idx][1]), bh))

    max_colinear = 0
    for _, cy, gh in glyph_centers:
        band_tol = max(4.0, gh * 0.45)
        aligned = [g for g in glyph_centers if abs(g[1] - cy) <= band_tol and abs(g[2] - gh) <= gh * 0.5]
        if len(aligned) > max_colinear:
            max_colinear = len(aligned)

    return {
        "suspected_text": max_colinear >= 4,
        "glyph_component_count": len(glyph_centers),
        "colinear_cluster_size": max_colinear,
    }


def detect_unbled_transparent_edges(rgba: np.ndarray) -> dict[str, Any]:
    alpha = rgba[:, :, 3]
    rgb_max = rgba[:, :, :3].max(axis=2)
    opaque = alpha >= 200
    if not np.any(opaque):
        return {"alpha_bleed_ok": True, "unbled_edge_ratio": 0.0, "unbled_pixel_count": 0}

    struct = np.ones((3, 3), dtype=bool)
    bright_opaque = opaque & (rgb_max >= 48)
    bright_edge_halo = ndimage.binary_dilation(bright_opaque, structure=struct) & (alpha < 24)
    total_checked = int(np.sum(bright_edge_halo))
    if total_checked < 12:
        return {"alpha_bleed_ok": True, "unbled_edge_ratio": 0.0, "unbled_pixel_count": 0}

    unbled_pixels = int(np.sum(bright_edge_halo & (rgb_max <= 8)))
    ratio = unbled_pixels / float(total_checked)
    return {
        "alpha_bleed_ok": ratio <= 0.15,
        "unbled_edge_ratio": round(ratio, 4),
        "unbled_pixel_count": unbled_pixels,
    }


def audit_asset(
    input_path: str,
    tokens: dict[str, str],
    max_delta_e: float = 6.0,
    forbid_text: bool = True,
    grid_multiple: int = 8,
    min_compliance_pct: float = 97.0,
    check_edge_clipping: bool = True,
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)
    h, w, _ = rgba.shape
    alpha = rgba[:, :, 3]

    token_rgbs = np.array([hex_to_rgb(hx) for hx in tokens.values()], dtype=np.uint8)
    token_labs = rgb_uint8_to_lab(token_rgbs.reshape(1, -1, 3)).reshape(-1, 3)

    opaque_mask = alpha >= 200
    if np.any(opaque_mask):
        img_labs = rgb_uint8_to_lab(rgba[:, :, :3])[opaque_mask]
        tree = cKDTree(token_labs)
        dists, _ = tree.query(img_labs, k=1)
        compliance_pct = float(np.mean(dists <= max_delta_e) * 100.0)
        mean_de = float(np.mean(dists))
        p99_de = float(np.percentile(dists, 99))
    else:
        compliance_pct = 0.0
        mean_de = 999.0
        p99_de = 999.0

    total_px = h * w
    halo_px = int(np.sum((alpha >= 1) & (alpha <= 20)))
    halo_pct = (halo_px * 100.0) / float(max(1, total_px))

    grid_aligned = (w % grid_multiple == 0) and (h % grid_multiple == 0)
    text_check = detect_interior_text_clutter(rgba) if forbid_text else {
        "suspected_text": False,
        "glyph_component_count": 0,
        "colinear_cluster_size": 0,
    }
    edge_check = detect_canvas_edge_clipping(rgba) if check_edge_clipping else {
        "edge_clipped": False,
        "clipped_sides": [],
        "side_ratios": {},
    }
    bleed_check = detect_unbled_transparent_edges(rgba)

    violations = []
    score = 100

    if compliance_pct < min_compliance_pct:
        deficit = min_compliance_pct - compliance_pct
        score -= min(40, int(round(deficit * 1.5)) + 10)
        violations.append(
            f"Palette compliance {compliance_pct:.1f}% is below threshold {min_compliance_pct:.1f}% (mean Delta-E={mean_de:.2f})."
        )

    if halo_pct > 2.5:
        score -= 20
        violations.append(f"Excessive low-alpha halo noise ({halo_pct:.2f}% of canvas).")

    if not grid_aligned:
        score -= 15
        violations.append(f"Canvas dimensions {w}x{h} are not multiples of {grid_multiple}.")

    if forbid_text and text_check["suspected_text"]:
        score -= 35
        violations.append(
            f"Suspected baked-in text/glyph clutter detected in interior ({text_check['colinear_cluster_size']} colinear glyph components)."
        )

    if check_edge_clipping and edge_check["edge_clipped"]:
        score -= 25
        sides_str = ", ".join(edge_check["clipped_sides"])
        violations.append(
            f"Asset silhouette touches or is clipped against the outer 0px canvas border on sides: [{sides_str}]."
        )

    if not bleed_check["alpha_bleed_ok"]:
        score -= 15
        violations.append(
            f"Transparent edge pixels contain unbled RGB=(0,0,0) ({bleed_check['unbled_edge_ratio'] * 100:.1f}% of bright borders); run ui_alpha_bleed to prevent Roblox black outline halos."
        )

    score = max(0, score)
    passed = (len(violations) == 0) and (score >= 85)

    return {
        "input_path": input_path,
        "passed": passed,
        "score": score,
        "dimensions": [w, h],
        "grid_aligned": grid_aligned,
        "palette_compliance_pct": round(compliance_pct, 2),
        "mean_delta_e": round(mean_de, 3),
        "p99_delta_e": round(p99_de, 3),
        "halo_noise_pct": round(halo_pct, 3),
        "alpha_bleed_audit": bleed_check,
        "text_audit": text_check,
        "edge_clipping_audit": edge_check,
        "violations": violations,
    }
