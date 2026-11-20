import os
from typing import Any
import cv2
import numpy as np
from PIL import Image
from .alpha_bleed import bleed_alpha_array


def sort_boxes_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    median_h = float(np.median([b[3] for b in boxes]))
    row_tol = max(8.0, median_h * 0.5)

    sorted_by_y = sorted(boxes, key=lambda b: b[1] + b[3] * 0.5)
    rows: list[list[tuple[int, int, int, int]]] = []
    row_centers: list[float] = []

    for box in sorted_by_y:
        cy = box[1] + box[3] * 0.5
        placed = False
        for idx, r_cy in enumerate(row_centers):
            if abs(cy - r_cy) <= row_tol:
                rows[idx].append(box)
                row_centers[idx] = float(np.mean([b[1] + b[3] * 0.5 for b in rows[idx]]))
                placed = True
                break
        if not placed:
            rows.append([box])
            row_centers.append(cy)

    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b[0]))
    return ordered


def extract_sprites(
    input_path: str,
    output_dir: str | None = None,
    min_area_px: int = 144,
    merge_gap_px: int = 6,
    alpha_threshold: int = 12,
    target_cell_size: list[int] | None = None,
    padding_px: int = 6,
    name_prefix: str = "sprite",
) -> dict[str, Any]:
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not output_dir:
        stem, _ = os.path.splitext(input_path)
        output_dir = f"{stem}_sprites"

    os.makedirs(output_dir, exist_ok=True)
    pil_img = Image.open(input_path).convert("RGBA")
    rgba = np.array(pil_img, dtype=np.uint8)
    h, w, _ = rgba.shape

    fg_mask = (rgba[:, :, 3] > alpha_threshold).astype(np.uint8) * 255
    if merge_gap_px > 0:
        k = merge_gap_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        grouped_mask = cv2.dilate(fg_mask, kernel, iterations=1)
    else:
        grouped_mask = fg_mask

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped_mask, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int]] = []

    for label_idx in range(1, num_labels):
        bx = int(stats[label_idx, cv2.CC_STAT_LEFT])
        by = int(stats[label_idx, cv2.CC_STAT_TOP])
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])

        patch_mask = rgba[by:by + bh, bx:bx + bw, 3] > alpha_threshold
        if not np.any(patch_mask):
            continue
        ys, xs = np.where(patch_mask)
        tx0, tx1 = bx + int(np.min(xs)), bx + int(np.max(xs)) + 1
        ty0, ty1 = by + int(np.min(ys)), by + int(np.max(ys)) + 1
        tw, th = tx1 - tx0, ty1 - ty0
        if tw * th >= min_area_px:
            raw_boxes.append((tx0, ty0, tw, th))

    ordered_boxes = sort_boxes_reading_order(raw_boxes)
    extracted = []

    for idx, (bx, by, bw, bh) in enumerate(ordered_boxes, start=1):
        crop = rgba[by:by + bh, bx:bx + bw, :].copy()
        if target_cell_size and len(target_cell_size) == 2:
            cw, ch = int(target_cell_size[0]), int(target_cell_size[1])
            avail_w = max(1, cw - 2 * padding_px)
            avail_h = max(1, ch - 2 * padding_px)
            scale = min(avail_w / float(bw), avail_h / float(bh))
            sw = max(1, int(round(bw * scale)))
            sh = max(1, int(round(bh * scale)))
            resized = np.array(
                Image.fromarray(crop, mode="RGBA").resize((sw, sh), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
            canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
            ox, oy = (cw - sw) // 2, (ch - sh) // 2
            canvas[oy:oy + sh, ox:ox + sw, :] = resized
        else:
            cw = bw + 2 * padding_px
            ch = bh + 2 * padding_px
            canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
            canvas[padding_px:padding_px + bh, padding_px:padding_px + bw, :] = crop

        canvas, _ = bleed_alpha_array(canvas)
        out_file = os.path.join(output_dir, f"{name_prefix}_{idx:02d}.png")
        Image.fromarray(canvas, mode="RGBA").save(out_file, format="PNG")
        extracted.append({
            "index": idx,
            "path": out_file,
            "source_bbox": [bx, by, bw, bh],
            "output_size": [canvas.shape[1], canvas.shape[0]],
        })

    return {
        "input_path": input_path,
        "output_dir": output_dir,
        "sprite_count": len(extracted),
        "sprites": extracted,
    }
