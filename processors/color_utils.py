import json
import os
from typing import Any
import numpy as np
from skimage import color as skcolor

CANDIDATE_MATTES = [
    "#FF00FF",
    "#00FF00",
    "#00FFFF",
    "#FF0055",
    "#FFFF00",
    "#0000FF",
    "#FF6600",
]


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    clean = hex_str.strip().lstrip("#")
    if len(clean) == 3:
        clean = "".join(c * 2 for c in clean)
    if len(clean) != 6:
        raise ValueError(f"Invalid hex color: {hex_str}")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def rgb_to_hex(rgb: tuple[int, int, int] | list[int] | np.ndarray) -> str:
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    return f"#{r:02X}{g:02X}{b:02X}"


def rgb_uint8_to_lab(rgb_arr: np.ndarray) -> np.ndarray:
    norm = np.clip(rgb_arr.astype(np.float32) / 255.0, 0.0, 1.0)
    return skcolor.rgb2lab(norm)


def lab_to_rgb_uint8(lab_arr: np.ndarray) -> np.ndarray:
    rgb_float = skcolor.lab2rgb(lab_arr)
    return np.clip(np.round(rgb_float * 255.0), 0, 255).astype(np.uint8)


def normalize_token_map(raw_palette: dict[str, str] | list[str]) -> dict[str, str]:
    if isinstance(raw_palette, list):
        return {f"color_{idx:02d}": rgb_to_hex(hex_to_rgb(h)) for idx, h in enumerate(raw_palette)}
    if isinstance(raw_palette, dict):
        return {str(k): rgb_to_hex(hex_to_rgb(v)) for k, v in raw_palette.items()}
    raise ValueError("Palette must be a dictionary of token->hex or list of hex strings.")


def list_design_systems(palettes_dir: str) -> list[dict[str, Any]]:
    if not os.path.isdir(palettes_dir):
        return []
    entries = []
    for fname in sorted(os.listdir(palettes_dir)):
        if fname.endswith(".json"):
            fpath = os.path.join(palettes_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries.append({
                "name": data.get("name", os.path.splitext(fname)[0]),
                "description": data.get("description", ""),
                "matte_hex": data.get("matte_hex", "#FF00FF"),
                "token_count": len(data.get("tokens", {})),
                "path": fpath,
            })
    return entries


def load_design_system(
    palettes_dir: str,
    design_system: str = "ascension_dark",
    custom_palette: dict[str, str] | list[str] | None = None,
) -> dict[str, Any]:
    expanded = os.path.expanduser(design_system)
    if os.path.isfile(expanded):
        preset_path = os.path.abspath(expanded)
    else:
        preset_path = os.path.join(palettes_dir, f"{design_system}.json")

    if os.path.isfile(preset_path):
        with open(preset_path, "r", encoding="utf-8") as f:
            preset = json.load(f)
    else:
        preset = {
            "name": design_system,
            "description": "Custom inline design system",
            "matte_hex": "#FF00FF",
            "grid_multiple": 8,
            "default_padding_px": 4,
            "forbid_text": True,
            "max_delta_e": 6.0,
            "tokens": {},
        }

    tokens = normalize_token_map(preset.get("tokens", {}))
    if custom_palette:
        override_tokens = normalize_token_map(custom_palette)
        if isinstance(custom_palette, list):
            tokens = override_tokens
        else:
            tokens.update(override_tokens)

    if not tokens:
        raise ValueError(f"Design system '{design_system}' has no color tokens defined.")

    preset["tokens"] = tokens
    return preset


def save_design_system(palettes_dir: str, name: str, spec: dict[str, Any]) -> str:
    os.makedirs(palettes_dir, exist_ok=True)
    clean_name = "".join(c for c in name if c.isalnum() or c in ("_", "-")).strip()
    if not clean_name:
        raise ValueError("Invalid design system name.")

    tokens = normalize_token_map(spec.get("tokens", {}))
    if not tokens:
        raise ValueError("Design system spec must include non-empty 'tokens'.")

    matte = spec.get("matte_hex") or pick_optimal_matte(tokens)["recommended_matte_hex"]
    payload = {
        "name": clean_name,
        "description": spec.get("description", ""),
        "matte_hex": rgb_to_hex(hex_to_rgb(matte)),
        "grid_multiple": int(spec.get("grid_multiple", 8)),
        "default_padding_px": int(spec.get("default_padding_px", 4)),
        "forbid_text": bool(spec.get("forbid_text", True)),
        "max_delta_e": float(spec.get("max_delta_e", 6.0)),
        "tokens": tokens,
    }

    target_path = os.path.join(palettes_dir, f"{clean_name}.json")
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return target_path


def pick_optimal_matte(tokens: dict[str, str] | list[str]) -> dict[str, Any]:
    token_map = normalize_token_map(tokens)
    token_rgbs = np.array([hex_to_rgb(h) for h in token_map.values()], dtype=np.uint8).reshape(1, -1, 3)
    token_labs = rgb_uint8_to_lab(token_rgbs).reshape(-1, 3)

    cand_rgbs = np.array([hex_to_rgb(h) for h in CANDIDATE_MATTES], dtype=np.uint8).reshape(1, -1, 3)
    cand_labs = rgb_uint8_to_lab(cand_rgbs).reshape(-1, 3)

    best_hex = CANDIDATE_MATTES[0]
    best_min_de = -1.0
    scores = {}

    for hex_code, c_lab in zip(CANDIDATE_MATTES, cand_labs):
        dists = np.linalg.norm(token_labs - c_lab[None, :], axis=1)
        min_de = float(np.min(dists))
        scores[hex_code] = round(min_de, 2)
        if min_de > best_min_de:
            best_min_de = min_de
            best_hex = hex_code

    return {
        "recommended_matte_hex": best_hex,
        "min_delta_e_to_palette": round(best_min_de, 2),
        "candidate_scores": scores,
    }
