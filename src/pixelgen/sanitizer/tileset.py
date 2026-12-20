"""Seamless pixel-art 2x2 macro-tile reconstruction & soft-edge 3x3 RPG autotile sheet generator."""

from __future__ import annotations

import math
import numpy as np
from PIL import Image

from pixelgen.models import PaletteSpec
from pixelgen.sanitizer.animator import _darken_within_palette
from pixelgen.sanitizer.color import quantize_to_palette, resolve_palette
from pixelgen.sanitizer.engine import _project_single_frame_medoid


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
    """Periodic 16-bit pixel-art organic edge wiggle (-2..+2px), matching cleanly at tile boundaries."""
    ang = (2.0 * math.pi * pos) / max(1, tile_size)
    val = 1.2 * math.sin(ang * 2.0 + 0.4) + 0.8 * math.cos(ang * 3.0) + 0.4 * math.sin(ang * 5.0)
    return int(round(max(-2.0, min(2.0, val))))


def _compose_transition_tile(
    base_tile: np.ndarray,
    overlay_tile: np.ndarray,
    soft_rim_tile: np.ndarray,
    open_top: bool,
    open_bottom: bool,
    open_left: bool,
    open_right: bool,
    inset: int,
) -> np.ndarray:
    """Build a seamless soft-edge autotile cell (organic feathered grass/path edge, NO harsh black border)."""
    ts = base_tile.shape[0]
    mask = np.ones((ts, ts), dtype=bool)
    tuft = np.zeros((ts, ts), dtype=bool)

    for y in range(ts):
        wy = _organic_edge_offset(y, ts)
        for x in range(ts):
            wx = _organic_edge_offset(x, ts)
            # Signed distance inside the overlay region (negative = base, 0..1 = feathered tuft zone)
            d_min = 999
            if open_top:
                d_min = min(d_min, y - (inset + wx))
            if open_bottom:
                d_min = min(d_min, (ts - 1 - y) - (inset + wx))
            if open_left:
                d_min = min(d_min, x - (inset + wy))
            if open_right:
                d_min = min(d_min, (ts - 1 - x) - (inset + wy))

            if d_min < 0:
                mask[y, x] = False
                # Scattered deterministic 1px grass/soil tufts 1px outside the edge for soft organic blending
                if d_min == -1 and ((x * 7 + y * 13) % 5 == 0):
                    tuft[y, x] = True

    # Soft rounded outer corners when two adjacent sides are open
    rad = inset + 2
    if open_top and open_left:
        for y in range(rad + 1):
            for x in range(rad + 1):
                if math.hypot(rad - x, rad - y) > rad - 0.5:
                    mask[y, x] = False
                    tuft[y, x] = False
    if open_top and open_right:
        for y in range(rad + 1):
            for x in range(ts - rad - 1, ts):
                if math.hypot(x - (ts - 1 - rad), rad - y) > rad - 0.5:
                    mask[y, x] = False
                    tuft[y, x] = False
    if open_bottom and open_left:
        for y in range(ts - rad - 1, ts):
            for x in range(rad + 1):
                if math.hypot(rad - x, y - (ts - 1 - rad)) > rad - 0.5:
                    mask[y, x] = False
                    tuft[y, x] = False
    if open_bottom and open_right:
        for y in range(ts - rad - 1, ts):
            for x in range(ts - rad - 1, ts):
                if math.hypot(x - (ts - 1 - rad), y - (ts - 1 - rad)) > rad - 0.5:
                    mask[y, x] = False
                    tuft[y, x] = False

    final_mask = mask | tuft
    # Subtle 1px shaded edge ONLY on the bottom/right lip (gentle top-left sunlight, NOT a black outline!)
    pad = np.pad(final_mask, 1, mode="constant", constant_values=True)
    subtle_lip = final_mask & (~pad[2:, 1:-1])

    out = base_tile.copy()
    out[final_mask] = overlay_tile[final_mask]
    out[subtle_lip] = soft_rim_tile[subtle_lip]
    out[..., 3] = 255
    return out


def build_autotile_tileset(
    base_raw: Image.Image,
    overlay_raw: Image.Image | None,
    tile_size: int = 32,
    palette_spec: PaletteSpec | None = None,
) -> tuple[Image.Image, list[str], dict]:
    """Quantize seamless 2x2 macro-tiles into a unified indexed 4x4 RPG autotile sheet.

    Slicing each seamless source into a 2x2 macro-grid (4 distinct tile_size x tile_size variants!)
    cuts visual repetition by 4x at ZERO extra GPU cost while keeping 100% mathematical seamlessness.
    """
    macro_sz = tile_size * 2
    base_m = sanitize_tile_to_grid(base_raw, macro_sz)
    over_m = sanitize_tile_to_grid(overlay_raw, macro_sz) if overlay_raw is not None else base_m.copy()

    pal_spec = palette_spec or PaletteSpec(mode="auto", max_colors=24)
    pal_rgb, pal_hex, pal_oklab = resolve_palette([base_m, over_m], pal_spec)
    base_q = quantize_to_palette(base_m, pal_rgb, pal_oklab, dither=pal_spec.dither)
    over_q = quantize_to_palette(over_m, pal_rgb, pal_oklab, dither=pal_spec.dither)
    # Very gentle shading (-0.05 L) for subtle bottom grass/path lip — never a harsh black border
    soft_rim_m = _darken_within_palette(over_q, pal_rgb, lightness_delta=0.05)

    # Slice 2x2 macro-tiles into 4 genuinely distinct seamless quadrants
    ts = tile_size
    b00 = base_q[:ts, :ts]
    b01 = base_q[:ts, ts:]
    b10 = base_q[ts:, :ts]
    b11 = base_q[ts:, ts:]

    o00 = over_q[:ts, :ts]
    o01 = over_q[:ts, ts:]
    o10 = over_q[ts:, :ts]
    o11 = over_q[ts:, ts:]
    r00 = soft_rim_m[:ts, :ts]
    r01 = soft_rim_m[:ts, ts:]
    r10 = soft_rim_m[ts:, :ts]
    r11 = soft_rim_m[ts:, ts:]

    inset = max(3, ts // 6)

    grid_cells: dict[tuple[int, int], tuple[str, np.ndarray]] = {
        (0, 0): ("top_left", _compose_transition_tile(b00, o00, r00, True, False, True, False, inset)),
        (0, 1): ("top", _compose_transition_tile(b01, o01, r01, True, False, False, False, inset)),
        (0, 2): ("top_right", _compose_transition_tile(b00, o00, r00, True, False, False, True, inset)),
        (1, 0): ("left", _compose_transition_tile(b10, o10, r10, False, False, True, False, inset)),
        (1, 1): ("center_00", o00),
        (1, 2): ("right", _compose_transition_tile(b11, o11, r11, False, False, False, True, inset)),
        (2, 0): ("bottom_left", _compose_transition_tile(b00, o00, r00, False, True, True, False, inset)),
        (2, 1): ("bottom", _compose_transition_tile(b01, o01, r01, False, True, False, False, inset)),
        (2, 2): ("bottom_right", _compose_transition_tile(b00, o00, r00, False, True, False, True, inset)),
        # Column 3 & Row 3 store all 4 distinct 2x2 macro-tile quadrants for non-repetitive ground!
        (0, 3): ("base_00", b00),
        (1, 3): ("base_01", b01),
        (2, 3): ("center_01", o01),
        (3, 3): ("solo", _compose_transition_tile(b11, o11, r11, True, True, True, True, inset)),
        (3, 0): ("base_10", b10),
        (3, 1): ("base_11", b11),
        (3, 2): ("center_10", o10),
    }

    sheet = Image.new("RGBA", (ts * 4, ts * 4), (0, 0, 0, 255))
    tiles_meta: dict[str, dict[str, int]] = {}
    for (r, c), (name, tile_arr) in grid_cells.items():
        sheet.paste(Image.fromarray(tile_arr, mode="RGBA"), (c * ts, r * ts))
        tiles_meta[name] = {"col": c, "row": r, "x": c * ts, "y": r * ts, "w": ts, "h": ts}

    meta = {
        "tile_size": ts,
        "cols": 4,
        "rows": 4,
        "palette_hex": pal_hex,
        "tiles": tiles_meta,
    }
    return sheet, pal_hex, meta


def render_tileset_demo_map(tileset_sheet: Image.Image, tile_size: int, scale: int = 3) -> Image.Image:
    """Render an 8x6 RPG demo map using all 2x2 macro-tile quadrants for natural, low-repetition ground."""
    def _base(r: int, c: int) -> tuple[int, int]:
        return ((0, 3), (1, 3), (3, 0), (3, 1))[(r % 2) * 2 + (c % 2)]

    def _over(r: int, c: int) -> tuple[int, int]:
        return ((1, 1), (2, 3), (3, 2), (1, 1))[(r % 2) * 2 + (c % 2)]

    layout = [
        [_base(0, c) for c in range(8)],
        [_base(1, 0), (0, 0), (0, 1), (0, 1), (0, 2), _base(1, 5), (3, 3), _base(1, 7)],
        [_base(2, 0), (1, 0), _over(2, 2), _over(2, 3), (1, 2), _base(2, 5), _base(2, 6), _base(2, 7)],
        [_base(3, 0), (1, 0), _over(3, 2), _over(3, 3), (1, 2), _base(3, 5), (0, 0), (0, 2)],
        [_base(4, 0), (2, 0), (2, 1), (2, 1), (2, 2), _base(4, 5), (2, 0), (2, 2)],
        [_base(5, c) for c in range(8)],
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
