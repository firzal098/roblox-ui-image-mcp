import os
from typing import Any
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from .alpha_bleed import bleed_alpha_array
from .color_utils import hex_to_rgb, lab_to_rgb_uint8, rgb_uint8_to_lab


def compute_palette_metrics(
    visible_labs: np.ndarray,
    token_labs: np.ndarray,
    token_names: list[str],
    token_hexes: list[str],
    max_delta_e: float,
) -> dict[str, Any]:
    if len(visible_labs) == 0:
        return {
            "mean_delta_e": 0.0,
            "max_delta_e": 0.0,
            "compliance_pct": 100.0,
            "token_distribution": {},
        }

    tree = cKDTree(token_labs)
    dists, idxs = tree.query(visible_labs, k=1)

    mean_de = float(np.mean(dists))
    p99_de = float(np.percentile(dists, 99))
    compliant = float(np.mean(dists <= max_delta_e) * 100.0)

    unique_idxs, counts = np.unique(idxs, return_counts=True)
    total = len(visible_labs)
    dist_map = {}
    for idx, cnt in sorted(zip(unique_idxs, counts), key=lambda x: -x[1]):
        dist_map[f"{token_names[int(idx)]} ({token_hexes[int(idx)]})"] = round(float(cnt) * 100.0 / total, 2)

    return {
        "mean_delta_e": round(mean_de, 3),
        "p99_delta_e": round(p99_de, 3),
        "compliance_pct": round(compliant, 2),
        "token_distribution": dist_map,
    }


def enforce_palette(
    input_path: str,
    tokens: dict[str, str],
    output_path: str | None = None,
    mode: str = "soft_ramp_lock",
    max_delta_e: float = 6.0,
    bilateral_smooth: bool = True,
    ramp_lightness_span: float = 12.0,
    lightness_weight: float = 0.45,
    remap_rules: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not output_path:
        stem, _ = os.path.splitext(input_path)
        output_path = f"{stem}_palette.png"

    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]

    visible_mask = alpha > 16
    token_names = list(tokens.keys())
    token_hexes = [tokens[k] for k in token_names]
    token_rgbs = np.array([hex_to_rgb(h) for h in token_hexes], dtype=np.uint8)
    token_labs = rgb_uint8_to_lab(token_rgbs.reshape(1, -1, 3)).reshape(-1, 3)

    if not np.any(visible_mask):
        Image.fromarray(rgba, mode="RGBA").save(output_path, format="PNG")
        return {
            "input_path": input_path,
            "output_path": output_path,
            "mode": mode,
            "before": {},
            "after": {},
        }

    if bilateral_smooth:
        rgb = cv2.bilateralFilter(rgb, d=5, sigmaColor=22, sigmaSpace=22)

    full_lab = rgb_uint8_to_lab(rgb)
    vis_labs_before = full_lab[visible_mask]
    before_stats = compute_palette_metrics(
        vis_labs_before, token_labs, token_names, token_hexes, max_delta_e
    )

    vis_labs = vis_labs_before.copy()
    unmatched = np.ones(len(vis_labs), dtype=bool)
    out_vis_rgb = np.zeros((len(vis_labs), 3), dtype=np.uint8)

    if remap_rules:
        for rule in remap_rules:
            from_rgb = np.array([[hex_to_rgb(rule["from_hex"])]], dtype=np.uint8)
            to_rgb = np.array(hex_to_rgb(rule["to_hex"]), dtype=np.uint8)
            from_lab = rgb_uint8_to_lab(from_rgb)[0, 0]
            tol = float(rule.get("tolerance_delta_e", 18.0))
            dists = np.linalg.norm(vis_labs - from_lab[None, :], axis=1)
            hit = unmatched & (dists <= tol)
            if np.any(hit):
                out_vis_rgb[hit] = to_rgb
                unmatched[hit] = False

    if np.any(unmatched):
        rem_labs = vis_labs[unmatched]
        if mode == "strict_quantize" or mode == "cluster_remap":
            tree = cKDTree(token_labs)
            _, nearest_idx = tree.query(rem_labs, k=1)
            out_vis_rgb[unmatched] = token_rgbs[nearest_idx]
        elif mode == "soft_ramp_lock":
            weights = np.array([lightness_weight, 1.0, 1.0], dtype=np.float32)
            weighted_tokens = token_labs * weights[None, :]
            weighted_pixels = rem_labs * weights[None, :]
            tree = cKDTree(weighted_tokens)
            _, nearest_idx = tree.query(weighted_pixels, k=1)

            matched_token_labs = token_labs[nearest_idx]
            locked_labs = matched_token_labs.copy()

            l_min = np.maximum(0.0, matched_token_labs[:, 0] - ramp_lightness_span)
            l_max = np.minimum(100.0, matched_token_labs[:, 0] + ramp_lightness_span)
            locked_labs[:, 0] = np.clip(rem_labs[:, 0], l_min, l_max)

            out_vis_rgb[unmatched] = lab_to_rgb_uint8(locked_labs.reshape(1, -1, 3)).reshape(-1, 3)
        else:
            raise ValueError(f"Unknown palette enforcement mode: {mode}")

    result_rgb = np.zeros_like(rgb)
    result_rgb[visible_mask] = out_vis_rgb
    result_rgba = np.dstack([result_rgb, alpha])
    result_rgba, _ = bleed_alpha_array(result_rgba, source_alpha_threshold=17)

    after_labs = rgb_uint8_to_lab(result_rgb)[visible_mask]
    effective_max_de = max(max_delta_e, ramp_lightness_span + 1.5) if mode == "soft_ramp_lock" else max_delta_e
    after_stats = compute_palette_metrics(
        after_labs, token_labs, token_names, token_hexes, effective_max_de
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    Image.fromarray(result_rgba, mode="RGBA").save(output_path, format="PNG")

    return {
        "input_path": input_path,
        "output_path": output_path,
        "mode": mode,
        "token_count": len(tokens),
        "before": before_stats,
        "after": after_stats,
    }
