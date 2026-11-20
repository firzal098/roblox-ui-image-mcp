import os
import shutil
import sys
import tempfile
import cv2
import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from processors import (
    audit_asset,
    bleed_alpha,
    crop_and_normalize,
    enforce_palette,
    extract_sprites,
    load_design_system,
    pick_optimal_matte,
    prepare_nine_slice,
    remove_background,
)
import server


def make_synthetic_frame_on_matte(path: str, with_text: bool = False, clip_edge: bool = False) -> None:
    canvas = np.zeros((260, 340, 4), dtype=np.uint8)
    canvas[:, :] = [255, 0, 255, 255]

    y0 = 0 if clip_edge else 30
    x0 = 0 if clip_edge else 40
    canvas[y0:230, x0:300] = [68, 128, 240, 255]
    canvas[y0 + 4:226, x0 + 4:296] = [245, 200, 20, 255]
    canvas[48:212, 58:282] = [24, 27, 36, 255]
    canvas[48:212, 270:282] = [40, 46, 62, 255]

    if with_text:
        cv2.putText(
            canvas,
            "PLAY NOW 123",
            (85, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (242, 246, 255, 255),
            2,
        )

    Image.fromarray(canvas, mode="RGBA").save(path, format="PNG")


def make_synthetic_sprite_sheet(path: str) -> None:
    canvas = np.zeros((256, 256, 4), dtype=np.uint8)
    coords = [(30, 30, 80, 80), (146, 30, 200, 84), (32, 150, 84, 205), (150, 148, 208, 208)]
    colors = [(75, 140, 255, 255), (255, 215, 0, 255), (16, 185, 129, 255), (239, 68, 68, 255)]
    for (x0, y0, x1, y1), col in zip(coords, colors):
        canvas[y0:y1, x0:x1] = col
    Image.fromarray(canvas, mode="RGBA").save(path, format="PNG")


def run_all_tests() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="roblox_ui_mcp_test_")
    try:
        palettes_dir = os.path.join(ROOT_DIR, "palettes")
        preset = load_design_system(palettes_dir, "ascension_dark")
        tokens = preset["tokens"]
        matte_check = pick_optimal_matte(tokens)
        assert matte_check["recommended_matte_hex"] in ("#FF00FF", "#00FF00", "#00FFFF")

        raw_frame = os.path.join(tmp_dir, "raw_frame.png")
        make_synthetic_frame_on_matte(raw_frame, with_text=False)

        nobg_path = os.path.join(tmp_dir, "frame_nobg.png")
        remove_background(raw_frame, nobg_path, mode="chroma_matte", matte_hex="#FF00FF")
        nobg_arr = np.array(Image.open(nobg_path).convert("RGBA"))
        assert nobg_arr[0, 0, 3] == 0, "Exterior corner must be transparent"
        assert nobg_arr[130, 170, 3] == 255, "Enclosed interior center must remain 100% opaque"

        strict_path = os.path.join(tmp_dir, "frame_strict.png")
        pal_strict = enforce_palette(nobg_path, tokens, strict_path, mode="strict_quantize")
        assert pal_strict["after"]["compliance_pct"] == 100.0
        assert pal_strict["after"]["mean_delta_e"] == 0.0

        ramp_path = os.path.join(tmp_dir, "frame_ramp.png")
        pal_ramp = enforce_palette(nobg_path, tokens, ramp_path, mode="soft_ramp_lock", ramp_lightness_span=10.0)
        assert pal_ramp["after"]["compliance_pct"] >= 99.0

        norm_path = os.path.join(tmp_dir, "frame_norm.png")
        crop_and_normalize(
            strict_path, norm_path, enforce_symmetry="quad", padding_px=4, grid_multiple=8
        )
        norm_arr = np.array(Image.open(norm_path).convert("RGBA"))
        nh, nw, _ = norm_arr.shape
        assert nw % 8 == 0 and nh % 8 == 0
        assert np.array_equal(norm_arr[:, :nw // 2], norm_arr[:, nw - nw // 2:][:, ::-1])
        assert np.array_equal(norm_arr[:nh // 2, :], norm_arr[nh - nh // 2:, :][::-1, :])

        slice_path = os.path.join(tmp_dir, "frame_9slice.png")
        slice_res = prepare_nine_slice(
            norm_path,
            slice_path,
            flatten_center=True,
            center_hex=tokens["bg_surface"],
            compact_center_size=48,
            max_corner_inset_px=40,
            save_debug_overlay=True,
        )
        assert "Rect.new(" in slice_res["roblox_luau"]["SliceCenter"]
        assert slice_res["slice_margins"]["left"] <= 40
        assert "body_safe_padding_px" in slice_res["recommended_uipadding"]
        assert os.path.isfile(slice_res["debug_overlay_path"])

        audit_clean = audit_asset(slice_path, tokens, forbid_text=True, grid_multiple=8)
        assert audit_clean["passed"] is True, f"Expected clean frame to pass audit: {audit_clean}"

        text_frame = os.path.join(tmp_dir, "raw_text_frame.png")
        make_synthetic_frame_on_matte(text_frame, with_text=True)
        audit_text = audit_asset(text_frame, tokens, forbid_text=True, grid_multiple=4)
        assert audit_text["text_audit"]["suspected_text"] is True
        assert audit_text["passed"] is False

        clipped_raw = os.path.join(tmp_dir, "clipped_raw.png")
        make_synthetic_frame_on_matte(clipped_raw, with_text=False, clip_edge=True)
        clipped_nobg = os.path.join(tmp_dir, "clipped_nobg.png")
        remove_background(clipped_raw, clipped_nobg, mode="chroma_matte", matte_hex="#FF00FF")
        audit_clipped = audit_asset(clipped_nobg, tokens, forbid_text=False, grid_multiple=4, check_edge_clipping=True)
        assert audit_clipped["edge_clipping_audit"]["edge_clipped"] is True
        assert "top" in audit_clipped["edge_clipping_audit"]["clipped_sides"]
        assert "left" in audit_clipped["edge_clipping_audit"]["clipped_sides"]

        sheet_path = os.path.join(tmp_dir, "sheet.png")
        make_synthetic_sprite_sheet(sheet_path)
        sprites_dir = os.path.join(tmp_dir, "sprites_out")
        sp_res = extract_sprites(sheet_path, sprites_dir, target_cell_size=[64, 64], name_prefix="test_icon")
        assert sp_res["sprite_count"] == 4
        for sp in sp_res["sprites"]:
            assert os.path.isfile(sp["path"])
            assert sp["output_size"] == [64, 64]

        pipe_out = os.path.join(tmp_dir, "pipeline_final.png")
        pipe_res = server.ui_pipeline_process(
            input_path=raw_frame,
            output_path=pipe_out,
            design_system="ascension_dark",
            asset_kind="nine_slice_panel",
            palette_mode="strict_quantize",
            enforce_symmetry="quad",
            max_corner_inset_px=48,
        )
        assert os.path.isfile(pipe_out)
        assert pipe_res["audit"]["passed"] is True

        ext_preset_path = r"c:\Roblox Projects\Ascension-Roblox\.agents\design-system\heavenly_temple.json"
        if os.path.isfile(ext_preset_path):
            ht_preset = load_design_system(palettes_dir, ext_preset_path)
            assert ht_preset["name"] == "heavenly_temple"
            assert ht_preset["tokens"]["gold_primary"] == "#C5A059"
            assert ht_preset["tokens"]["charcoal_deep"] == "#2B2B2B"

        unbled_path = os.path.join(tmp_dir, "unbled_box.png")
        unbled_canvas = np.zeros((48, 48, 4), dtype=np.uint8)
        unbled_canvas[12:36, 12:36] = [242, 246, 255, 255]
        Image.fromarray(unbled_canvas, mode="RGBA").save(unbled_path, format="PNG")
        audit_unbled = audit_asset(unbled_path, tokens, forbid_text=False, grid_multiple=8)
        assert audit_unbled["alpha_bleed_audit"]["alpha_bleed_ok"] is False
        assert audit_unbled["passed"] is False

        bled_path = os.path.join(tmp_dir, "bled_box.png")
        bleed_alpha(unbled_path, bled_path)
        bled_arr = np.array(Image.open(bled_path).convert("RGBA"))
        assert bled_arr[0, 0, 3] == 0
        assert tuple(bled_arr[0, 0, :3].tolist()) == (242, 246, 255), "Alpha=0 void must hold nearest edge color"
        audit_bled = audit_asset(bled_path, tokens, forbid_text=False, grid_multiple=8)
        assert audit_bled["alpha_bleed_audit"]["alpha_bleed_ok"] is True
        assert audit_bled["passed"] is True

        print("ALL DETERMINISTIC UI IMAGE MCP TESTS PASSED.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_all_tests()
