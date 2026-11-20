# Roblox UI Image MCP (`roblox-ui-image`)

Deterministic image-processing and Design System constraint MCP server for converting raw AI-generated UI art into production Roblox UI assets (`ImageLabel` / `ImageButton` 9-Slice frames, badges, and icons).

## Tools

| Tool | Purpose |
| :--- | :--- |
| `ui_manage_design_system` | List, inspect, save Design System color presets (`palettes/*.json`), and compute optimal chroma-contrast matte hex colors. |
| `ui_remove_background` | Border-connected CIELAB chroma flood-fill keying with edge color decontamination/defringing, neural `rembg`, and hybrid interior hole protection. |
| `ui_enforce_palette` | Perceptual CIELAB color locking (`soft_ramp_lock` for bevels/gradients locked to token hues; `strict_quantize` for exact hex snap; `cluster_remap`). |
| `ui_crop_and_normalize` | Alpha bounding-box trim, bilateral symmetry (`horizontal`, `vertical`, `quad`), UV bleed padding, and 8-pt grid sizing. |
| `ui_prepare_nine_slice` | Automatic border thickness detection, interior flattening/compaction, visual red-line debug overlay, and Roblox `Rect.new(L, T, R, B)` calculation. |
| `ui_extract_sprites` | Connected-component grid sprite-sheet slicer with reading-order sorting and uniform cell centering. |
| `ui_audit_asset` | Deterministic quality gate verifying CIELAB palette compliance %, low-alpha halo noise, grid alignment, and `NO_TEXT` interior stroke detection. |
| `ui_pipeline_process` | End-to-end single-call pipeline chaining background removal, palette enforcement, geometry normalization, 9-slicing, and quality audit. |
