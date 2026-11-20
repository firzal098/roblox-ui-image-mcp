import os
from typing import Any, Optional
from fastmcp import FastMCP
from processors import (
    audit_asset,
    bleed_alpha,
    crop_and_normalize,
    enforce_palette,
    extract_sprites,
    list_design_systems,
    load_design_system,
    pick_optimal_matte,
    prepare_nine_slice,
    remove_background,
    save_design_system,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PALETTES_DIR = os.path.join(BASE_DIR, "palettes")

mcp = FastMCP(
    "roblox-ui-image",
    instructions=(
        "Deterministic image editing and design-system enforcement MCP server for Roblox UI assets. "
        "Use ui_manage_design_system to inspect or register color palettes and optimal chroma matte colors. "
        "Use ui_remove_background for border-connected CIELAB chroma-matte keying with edge defringing or hybrid rembg segmentation. "
        "Use ui_enforce_palette for hard color constraints (soft_ramp_lock preserves bevel/gradient shading locked to token hues; strict_quantize snaps every pixel to exact token hex codes). "
        "Use ui_crop_and_normalize to trim alpha bounds, enforce bilateral symmetry, add UV bleed padding, and snap dimensions to an 8-pt grid. "
        "Use ui_prepare_nine_slice to detect 9-slice border margins, normalize oversized 1K borders down to max_corner_inset_px, flatten/compact stretchable centers, and compute Roblox SliceCenter Rect.new(...) + recommended_uipadding safe insets. "
        "Use ui_extract_sprites to slice a grid sprite sheet into ordered individual icon PNGs. "
        "Use ui_alpha_bleed to perform PixelFix edge color bleeding into transparent pixels to prevent black outlines in Roblox. "
        "Use ui_audit_asset to verify palette compliance, alpha halo purity, alpha-bleed health, grid alignment, canvas edge-clipping, and no-text rules. "
        "Use ui_pipeline_process to run the full deterministic pipeline in a single call."
    ),
)


@mcp.tool(
    description=(
        "Manage Design System color presets stored in palettes/. "
        "action='list' lists all presets; 'get' returns the full token map for design_system; "
        "'save' writes a new preset JSON; 'pick_matte' computes the optimal high-contrast chroma matte hex for a palette."
    )
)
def ui_manage_design_system(
    action: str = "get",
    design_system: str = "ascension_dark",
    spec: Optional[dict[str, Any]] = None,
    custom_palette: Optional[dict[str, str] | list[str]] = None,
) -> dict[str, Any]:
    if action == "list":
        return {"presets": list_design_systems(PALETTES_DIR)}
    if action == "get":
        preset = load_design_system(PALETTES_DIR, design_system, custom_palette)
        matte_info = pick_optimal_matte(preset["tokens"])
        return {"design_system": preset, "matte_analysis": matte_info}
    if action == "save":
        if not spec:
            raise ValueError("spec dictionary is required when action='save'.")
        saved_path = save_design_system(PALETTES_DIR, design_system, spec)
        return {"saved_path": saved_path, "design_system": load_design_system(PALETTES_DIR, design_system)}
    if action == "pick_matte":
        preset = load_design_system(PALETTES_DIR, design_system, custom_palette)
        return pick_optimal_matte(preset["tokens"])
    raise ValueError(f"Unknown action: {action}. Expected 'list', 'get', 'save', or 'pick_matte'.")


@mcp.tool(
    description=(
        "Deterministically remove background from a raw UI asset and defringe edge halos. "
        "mode='hybrid' (default) uses border-connected CIELAB chroma flood-fill when corners are uniform or matte_hex is provided, "
        "and falls back to rembg neural segmentation with interior hole filling. "
        "mode='chroma_matte' forces CIELAB flood-fill keying; mode='neural_rembg' forces rembg."
    )
)
def ui_remove_background(
    input_path: str,
    output_path: Optional[str] = None,
    mode: str = "hybrid",
    matte_hex: Optional[str] = None,
    tolerance_delta_e: float = 18.0,
    ramp_delta_e: float = 8.0,
    defringe_px: int = 2,
    preserve_interior_holes: bool = False,
) -> dict[str, Any]:
    return remove_background(
        input_path=input_path,
        output_path=output_path,
        mode=mode,
        matte_hex=matte_hex,
        tolerance_delta_e=tolerance_delta_e,
        ramp_delta_e=ramp_delta_e,
        defringe_px=defringe_px,
        preserve_interior_holes=preserve_interior_holes,
    )


@mcp.tool(
    description=(
        "Enforce hard Design System color constraints in perceptual CIELAB space. "
        "mode='soft_ramp_lock' locks pixel hue/chromaticity to the nearest design token while preserving smooth bevel/gradient shading ramps. "
        "mode='strict_quantize' snaps every visible pixel to the exact RGB hex code of its nearest design token. "
        "mode='cluster_remap' applies explicit remap_rules [{'from_hex': '#...', 'to_hex': '#...', 'tolerance_delta_e': 18}] before quantizing."
    )
)
def ui_enforce_palette(
    input_path: str,
    output_path: Optional[str] = None,
    design_system: str = "ascension_dark",
    custom_palette: Optional[dict[str, str] | list[str]] = None,
    mode: str = "soft_ramp_lock",
    max_delta_e: float = 6.0,
    bilateral_smooth: bool = True,
    ramp_lightness_span: float = 12.0,
    lightness_weight: float = 0.45,
    remap_rules: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    preset = load_design_system(PALETTES_DIR, design_system, custom_palette)
    return enforce_palette(
        input_path=input_path,
        tokens=preset["tokens"],
        output_path=output_path,
        mode=mode,
        max_delta_e=max_delta_e,
        bilateral_smooth=bilateral_smooth,
        ramp_lightness_span=ramp_lightness_span,
        lightness_weight=lightness_weight,
        remap_rules=remap_rules,
    )


@mcp.tool(
    description=(
        "Trim transparent bounding box, optionally enforce bilateral symmetry ('none', 'horizontal', 'vertical', 'quad'), "
        "add transparent UV bleed padding, and normalize canvas dimensions to a grid multiple (default 8) or exact target_size [W, H]."
    )
)
def ui_crop_and_normalize(
    input_path: str,
    output_path: Optional[str] = None,
    alpha_threshold: int = 8,
    enforce_symmetry: str = "none",
    padding_px: int = 4,
    grid_multiple: int = 8,
    target_size: Optional[list[int]] = None,
) -> dict[str, Any]:
    return crop_and_normalize(
        input_path=input_path,
        output_path=output_path,
        alpha_threshold=alpha_threshold,
        enforce_symmetry=enforce_symmetry,
        padding_px=padding_px,
        grid_multiple=grid_multiple,
        target_size=target_size,
    )


@mcp.tool(
    description=(
        "Analyze or apply 9-slice margins for Roblox ImageLabel/ImageButton (ScaleType.Slice). "
        "Automatically detects corner/border insets if slice_margins [left, top, right, bottom] is omitted, "
        "downscales oversized 1K borders so corner insets are <= max_corner_inset_px (default 56px, preventing corner crush on small containers), "
        "optionally flattens the stretchable interior to center_hex/center_alpha, compacts oversized center areas to compact_center_size, "
        "writes a visual red-line guide image (<stem>_debug.png), and returns exact Roblox Rect.new(L, T, R, B) + recommended_uipadding safe insets."
    )
)
def ui_prepare_nine_slice(
    input_path: str,
    output_path: Optional[str] = None,
    slice_margins: Optional[list[int]] = None,
    flatten_center: bool = True,
    center_hex: Optional[str] = None,
    center_alpha: Optional[int] = None,
    compact_center_size: Optional[int] = None,
    max_corner_inset_px: Optional[int] = 56,
    save_debug_overlay: bool = True,
) -> dict[str, Any]:
    return prepare_nine_slice(
        input_path=input_path,
        output_path=output_path,
        slice_margins=slice_margins,
        flatten_center=flatten_center,
        center_hex=center_hex,
        center_alpha=center_alpha,
        compact_center_size=compact_center_size,
        max_corner_inset_px=max_corner_inset_px,
        save_debug_overlay=save_debug_overlay,
    )


@mcp.tool(
    description=(
        "Deterministically slice a background-removed sprite sheet or icon grid into individual trimmed, "
        "centered PNG files sorted in top-to-bottom, left-to-right reading order using connected-component analysis."
    )
)
def ui_extract_sprites(
    input_path: str,
    output_dir: Optional[str] = None,
    min_area_px: int = 144,
    merge_gap_px: int = 6,
    alpha_threshold: int = 12,
    target_cell_size: Optional[list[int]] = None,
    padding_px: int = 6,
    name_prefix: str = "icon",
) -> dict[str, Any]:
    return extract_sprites(
        input_path=input_path,
        output_dir=output_dir,
        min_area_px=min_area_px,
        merge_gap_px=merge_gap_px,
        alpha_threshold=alpha_threshold,
        target_cell_size=target_cell_size,
        padding_px=padding_px,
        name_prefix=name_prefix,
    )


@mcp.tool(
    description=(
        "Perform PixelFix-style alpha bleeding: propagate nearest clean foreground RGB into transparent and low-alpha fringe pixels "
        "(without altering Alpha) to eliminate dark/black bilinear-filtering outlines when uploaded to Roblox."
    )
)
def ui_alpha_bleed(
    input_path: str,
    output_path: Optional[str] = None,
    source_alpha_threshold: int = 24,
) -> dict[str, Any]:
    return bleed_alpha(
        input_path=input_path,
        output_path=output_path,
        source_alpha_threshold=source_alpha_threshold,
    )


@mcp.tool(
    description=(
        "Audit a processed UI asset against hard Design System constraints: CIELAB palette Delta-E compliance %, "
        "low-alpha halo noise, alpha-bleed edge purity, 8-pt grid alignment, outer 0px canvas edge-touch clipping, and interior high-frequency stroke clustering (flags hallucinated baked-in text when forbid_text=True)."
    )
)
def ui_audit_asset(
    input_path: str,
    design_system: str = "ascension_dark",
    custom_palette: Optional[dict[str, str] | list[str]] = None,
    max_delta_e: float = 6.0,
    forbid_text: bool = True,
    grid_multiple: int = 8,
    min_compliance_pct: float = 97.0,
    check_edge_clipping: bool = True,
) -> dict[str, Any]:
    preset = load_design_system(PALETTES_DIR, design_system, custom_palette)
    return audit_asset(
        input_path=input_path,
        tokens=preset["tokens"],
        max_delta_e=max_delta_e,
        forbid_text=forbid_text,
        grid_multiple=grid_multiple,
        min_compliance_pct=min_compliance_pct,
        check_edge_clipping=check_edge_clipping,
    )


@mcp.tool(
    description=(
        "Execute the complete deterministic UI post-processing pipeline in one call: "
        "1. ui_remove_background -> 2. raw canvas edge-clipping check -> 3. ui_enforce_palette -> 4. ui_crop_and_normalize -> "
        "5. optional ui_prepare_nine_slice (when asset_kind='nine_slice_panel' or 'button') -> 6. ui_audit_asset."
    )
)
def ui_pipeline_process(
    input_path: str,
    output_path: Optional[str] = None,
    design_system: str = "ascension_dark",
    custom_palette: Optional[dict[str, str] | list[str]] = None,
    asset_kind: str = "nine_slice_panel",
    bg_mode: str = "hybrid",
    matte_hex: Optional[str] = None,
    palette_mode: str = "soft_ramp_lock",
    ramp_lightness_span: float = 12.0,
    enforce_symmetry: str = "quad",
    padding_px: int = 4,
    grid_multiple: int = 8,
    target_size: Optional[list[int]] = None,
    flatten_center: bool = True,
    center_hex: Optional[str] = None,
    center_alpha: Optional[int] = None,
    compact_center_size: Optional[int] = 64,
    max_corner_inset_px: Optional[int] = 56,
    forbid_text: bool = True,
) -> dict[str, Any]:
    preset = load_design_system(PALETTES_DIR, design_system, custom_palette)
    stem, _ = os.path.splitext(input_path)
    final_out = output_path or f"{stem}_final.png"

    step1_out = f"{stem}_step1_nobg.png"
    bg_res = remove_background(
        input_path=input_path,
        output_path=step1_out,
        mode=bg_mode,
        matte_hex=matte_hex,
        preserve_interior_holes=False,
    )

    raw_edge_audit = audit_asset(
        input_path=step1_out,
        tokens=preset["tokens"],
        max_delta_e=999.0,
        forbid_text=False,
        grid_multiple=1,
        min_compliance_pct=0.0,
        check_edge_clipping=True,
    )["edge_clipping_audit"]

    step2_out = f"{stem}_step2_pal.png"
    pal_res = enforce_palette(
        input_path=step1_out,
        tokens=preset["tokens"],
        output_path=step2_out,
        mode=palette_mode,
        max_delta_e=float(preset.get("max_delta_e", 6.0)),
        ramp_lightness_span=ramp_lightness_span,
    )

    is_slice_kind = asset_kind in ("nine_slice_panel", "button")
    step3_out = f"{stem}_step3_norm.png" if is_slice_kind else final_out
    geo_res = crop_and_normalize(
        input_path=step2_out,
        output_path=step3_out,
        enforce_symmetry=enforce_symmetry,
        padding_px=padding_px,
        grid_multiple=grid_multiple,
        target_size=target_size,
    )

    slice_res = None
    if is_slice_kind:
        resolved_center_hex = center_hex or preset["tokens"].get("bg_surface")
        slice_res = prepare_nine_slice(
            input_path=step3_out,
            output_path=final_out,
            flatten_center=flatten_center,
            center_hex=resolved_center_hex,
            center_alpha=center_alpha,
            compact_center_size=compact_center_size,
            max_corner_inset_px=max_corner_inset_px,
            save_debug_overlay=True,
        )
        if slice_res.get("downscale_factor", 1.0) < 1.0:
            pal_res = enforce_palette(
                input_path=final_out,
                tokens=preset["tokens"],
                output_path=final_out,
                mode=palette_mode,
                max_delta_e=float(preset.get("max_delta_e", 6.0)),
                bilateral_smooth=False,
                ramp_lightness_span=ramp_lightness_span,
            )

    for temp_file in (step1_out, step2_out, step3_out if is_slice_kind else ""):
        if temp_file and temp_file != final_out and os.path.isfile(temp_file):
            try:
                os.remove(temp_file)
            except OSError:
                pass

    effective_max_de = (
        max(float(preset.get("max_delta_e", 6.0)), ramp_lightness_span + 1.5)
        if palette_mode == "soft_ramp_lock"
        else float(preset.get("max_delta_e", 6.0))
    )
    audit_res = audit_asset(
        input_path=final_out,
        tokens=preset["tokens"],
        max_delta_e=effective_max_de,
        forbid_text=forbid_text,
        grid_multiple=grid_multiple,
        check_edge_clipping=True,
    )
    if raw_edge_audit["edge_clipped"]:
        audit_res["raw_source_edge_clipping"] = raw_edge_audit
        sides_str = ", ".join(raw_edge_audit["clipped_sides"])
        audit_res["violations"].append(
            f"Raw generated source image was clipped at the outer canvas border on sides: [{sides_str}]."
        )
        audit_res["score"] = max(0, audit_res["score"] - 25)
        audit_res["passed"] = False

    return {
        "input_path": input_path,
        "output_path": final_out,
        "design_system": preset["name"],
        "asset_kind": asset_kind,
        "background": bg_res,
        "palette": pal_res,
        "geometry": geo_res,
        "nine_slice": slice_res,
        "audit": audit_res,
    }


if __name__ == "__main__":
    mcp.run()
