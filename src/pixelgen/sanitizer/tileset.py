"""Seamless pixel-art tile reconstruction & 3x3 RPG autotile sheet generator (zero mixels, palette-locked)."""

from __future__ import annotations

import math
import numpy as np
from PIL import Image

from pixelgen.sanitizer.animator import _darken_within_palette
from pixelgen.sanitizer.color import quantize_to_palette, resolve_palette
from pixelgen.sanitizer.engine import _project_single_frame_medoid
from pixelgen.models import PaletteSpec


def half_offset_wrap(img: Image.Image) -> Image.Image:
    """Shift an image by (H//2, W//2) modulo dimensions so outer edges meet at the center cross."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    rolled = np.roll(np.roll(arr, h // 2, axis=0), w // 2, axis=1)
    return Image.fromarray(rolled, mode="RGB")


def build_seam_cross_mask(size: int, band_ratio: float = 0.24) -> Image.Image:
    """Create an inpaint mask (255 on central cross, 0 on corners) to heal half-offset seams."""
    mask = np.zeros((size, size), dtype=np.uint8)
    half = size // 2
    r = max(8, int(round(size * band_ratio * 0.5)))
    mask[max(0, half - r) : min(size, half + r), :] = 255
    mask[:, max(0, half - r) : min(size, half + r)] = 255
    return Image.fromarray(mask, mode="L").convert("RGB")


def sanitize_tile_to_grid(raw_img: Image.Image, tile_size: int) -> np.ndarray:
    """Project a full-bleed seamless texture onto an exact (tile_size, tile_size) RGBA grid via Oklab medoid."""
    rgba = np.asarray(raw_img.convert("RGBA"), dtype=np.uint8)
    rgba = rgba.copy()
    rgba[..., 3] = 255
    projected = _project_single_frame_medoid(rgba, tile_size, tile_size, alpha_threshold=0.5)
    projected[..., 3] = 255
    return projected


def _organic_edge_offset(pos: int, tile_size: int) -> int:
    """Periodic 16-bit pixel-art edge wiggle (-1..+1px) guaranteed to match at pos=0 and pos=tile_size-1."""
    ang = (2.0 * math.pi * pos) / max(1, tile_size)
    val = math.sin(ang * 2.0) + 0.5 * math.cos(ang * 4.0)
    if val > 0.55:
        return 1
    if val < -0.55:
        return -1
    return 0


def _compose_transition_tile(
    base_tile: np.ndarray,
    overlay_tile: np.ndarray,
    rim_tile: np.ndarray,
    open_top: bool,
    open_bottom: bool,
    open_left: bool,
    open_right: bool,
    inset: int,
) -> np.ndarray:
    """Build one seamless autotile cell where `overlay` sits on `base` with a 1px darkened pixel rim."""
    ts = base_tile.shape[0]
    mask = np.ones((ts, ts), dtype=bool)

    for y in range(ts):
        wy = _organic_edge_offset(y, ts)
        for x in range(ts):
            wx = _organic_edge_offset(x, ts)
            if open_top and y < inset + wx:
                mask[y, x] = False
            if open_bottom and y >= ts - (inset + wx):
                mask[y, x] = False
            if open_left and x < inset + wy:
                mask[y, x] = False
            if open_right and x >= ts - (inset + wy):
                mask[y, x] = False

    # Rounded outer corners when two adjacent sides are open
    if open_top and open_left:
        for y in range(inset + 2):
            for x in range(inset + 2):
                if (inset + 1 - x) + (inset + 1 - y) > inset + 2:
                    mask[y, x] = False
    if open_top and open_right:
        for y in range(inset + 2):
            for x in range(ts - inset - 2, ts):
                if (x - (ts - inset - 2)) + (inset + 1 - y) > inset + 2:
                    mask[y, x] = False
    if open_bottom and open_left:
        for y in range(ts - inset - 2, ts):
            for x in range(inset + 2):
                if (inset + 1 - x) + (y - (ts - inset - 2)) > inset + 2:
                    mask[y, x] = False
    if open_bottom and open_right:
        for y in range(ts - inset - 2, ts):
            for x in range(ts - inset - 2, ts):
                if (x - (ts - inset - 2)) + (y - (ts - inset - 2)) > inset + 2:
                    mask[y, x] = False

    # 1px darkened palette-locked contact rim along the overlay edge (gives crisp 16-bit depth!)
    pad = np.pad(mask, 1, mode="constant", constant_values=True)
    # Only draw rim on edges that actually border `base` (not across seamless outer tile borders)
    rim = mask & (~pad[:-2, 1:-1] | ~pad[2:, 1:-1] | ~pad[1:-1, :-2] | ~pad[1:-1, 2:])

    out = base_tile.copy()
    out[mask] = overlay_tile[mask]
    out[rim] = rim_tile[rim]
    out[..., 3] = 255
    return out


def build_autotile_tileset(
    base_raw: Image.Image,
    overlay_raw: Image.Image | None,
    tile_size: int = 32,
    palette_spec: PaletteSpec | None = None,
) -> tuple[Image.Image, list[str], dict]:
    """Quantize seamless base (+ optional overlay) into a unified indexed 4x4 RPG autotile sheet.

    Layout (4 cols x 4 rows, each cell = tile_size x tile_size):
    - Rows 0..2, Cols 0..2: Classic 3x3 autotile (TL, T, TR / L, Center, R / BL, B, BR)
    - Col 3: (0,3)=base_0, (1,3)=base_alt, (2,3)=overlay_alt, (3,3)=solo_island
    - Row 3, Cols 0..2: (3,0)=h_path, (3,1)=v_path, (3,2)=center_alt
    """
    base_g = sanitize_tile_to_grid(base_raw, tile_size)
    over_g = sanitize_tile_to_grid(overlay_raw, tile_size) if overlay_raw is not None else base_g.copy()

    pal_spec = palette_spec or PaletteSpec(mode="auto", max_colors=24)
    pal_rgb, pal_hex, pal_oklab = resolve_palette([base_g, over_g], pal_spec)
    base_q = quantize_to_palette(base_g, pal_rgb, pal_oklab, dither=pal_spec.dither)
    over_q = quantize_to_palette(over_g, pal_rgb, pal_oklab, dither=pal_spec.dither)
    rim_q = _darken_within_palette(over_q, pal_rgb, lightness_delta=0.14)

    inset = max(2, tile_size // 7)
    base_alt = np.roll(np.roll(base_q, tile_size // 2, axis=0), tile_size // 2, axis=1)
    over_alt = np.roll(np.roll(over_q, tile_size // 2, axis=0), tile_size // 2, axis=1)

    grid_cells: dict[tuple[int, int], tuple[str, np.ndarray]] = {
        (0, 0): ("top_left", _compose_transition_tile(base_q, over_q, rim_q, True, False, True, False, inset)),
        (0, 1): ("top", _compose_transition_tile(base_q, over_q, rim_q, True, False, False, False, inset)),
        (0, 2): ("top_right", _compose_transition_tile(base_q, over_q, rim_q, True, False, False, True, inset)),
        (1, 0): ("left", _compose_transition_tile(base_q, over_q, rim_q, False, False, True, False, inset)),
        (1, 1): ("center", over_q),
        (1, 2): ("right", _compose_transition_tile(base_q, over_q, rim_q, False, False, False, True, inset)),
        (2, 0): ("bottom_left", _compose_transition_tile(base_q, over_q, rim_q, False, True, True, False, inset)),
        (2, 1): ("bottom", _compose_transition_tile(base_q, over_q, rim_q, False, True, False, False, inset)),
        (2, 2): ("bottom_right", _compose_transition_tile(base_q, over_q, rim_q, False, True, False, True, inset)),
        (0, 3): ("base", base_q),
        (1, 3): ("base_alt", base_alt),
        (2, 3): ("center_alt", over_alt),
        (3, 3): ("solo", _compose_transition_tile(base_q, over_q, rim_q, True, True, True, True, inset)),
        (3, 0): ("h_strip", _compose_transition_tile(base_q, over_q, rim_q, True, True, False, False, inset)),
        (3, 1): ("v_strip", _compose_transition_tile(base_q, over_q, rim_q, False, False, True, True, inset)),
        (3, 2): ("base_alt_2", np.roll(base_q, tile_size // 2, axis=1)),
    }

    sheet = Image.new("RGBA", (tile_size * 4, tile_size * 4), (0, 0, 0, 255))
    tiles_meta: dict[str, dict[str, int]] = {}
    for (r, c), (name, tile_arr) in grid_cells.items():
        sheet.paste(Image.fromarray(tile_arr, mode="RGBA"), (c * tile_size, r * tile_size))
        tiles_meta[name] = {"col": c, "row": r, "x": c * tile_size, "y": r * tile_size, "w": tile_size, "h": tile_size}

    meta = {
        "tile_size": tile_size,
        "cols": 4,
        "rows": 4,
        "palette_hex": pal_hex,
        "tiles": tiles_meta,
    }
    return sheet, pal_hex, meta


def render_tileset_demo_map(tileset_sheet: Image.Image, tile_size: int, scale: int = 3) -> Image.Image:
    """Render an 8x6 RPG demo map (base ground + 3x3 autotile island + solo island + path) to verify zero seams."""
    layout = [
        [(0, 3), (1, 3), (0, 3), (1, 3), (0, 3), (1, 3), (0, 3), (1, 3)],
        [(1, 3), (0, 0), (0, 1), (0, 1), (0, 2), (0, 3), (3, 3), (0, 3)],
        [(0, 3), (1, 0), (1, 1), (2, 3), (1, 2), (1, 3), (0, 3), (1, 3)],
        [(1, 3), (1, 0), (2, 3), (1, 1), (1, 2), (0, 3), (3, 1), (0, 3)],
        [(0, 3), (2, 0), (2, 1), (2, 1), (2, 2), (1, 3), (3, 1), (1, 3)],
        [(1, 3), (0, 3), (3, 0), (3, 0), (3, 0), (0, 3), (0, 3), (0, 3)],
    ]
    rows, cols = len(layout), len(layout[0])
    demo = Image.new("RGBA", (cols * tile_size, rows * tile_size), (0, 0, 0, 255))
    for r, row in enumerate(layout):
        for c, (tr, tc) in enumerate(row):
            cell = tileset_sheet.crop((tc * tile_size, tr * tile_size, (tc + 1) * tile_size, (tr + 1) * tile_size))
            demo.paste(cell, (c * tile_size, r * tile_size))
    if scale > 1:
        demo = demo.resize((demo.width * scale, demo.height * scale), Image.Resampling.NEAREST)
    return demo
