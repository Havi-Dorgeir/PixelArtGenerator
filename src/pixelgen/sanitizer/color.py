"""Perceptual Oklab color math and 3-mode Data-Driven Palette Engine (strict / expandable / auto)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from pixelgen.config import PALETTES_DIR
from pixelgen.models import PaletteMode, PaletteSpec

# 2x2 ordered Bayer matrix centered around 0 for crisp pixel-art dithering in 2-4 color palettes
_BAYER_2X2 = np.array([[-0.25, 0.25], [0.50, 0.0]], dtype=np.float32)


def parse_hex_list(hex_list: list[str]) -> tuple[np.ndarray, list[str]]:
    rgb_rows: list[tuple[int, int, int]] = []
    clean_hex: list[str] = []
    for raw in hex_list:
        line = raw.strip().lstrip("#")
        if not line or line.startswith((";", "//")):
            continue
        if len(line) != 6:
            raise ValueError(f"Invalid hex color '{raw}'")
        r, g, b = int(line[0:2], 16), int(line[2:4], 16), int(line[4:6], 16)
        rgb_rows.append((r, g, b))
        clean_hex.append(f"#{line.lower()}")
    if not rgb_rows:
        raise ValueError("Palette color list is empty")
    return np.asarray(rgb_rows, dtype=np.uint8), clean_hex


def load_palette(name_or_path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Load a .hex palette file and return (rgb_uint8[N,3], hex_strings)."""
    p = Path(name_or_path)
    if not p.is_file():
        candidate = PALETTES_DIR / f"{name_or_path}.hex"
        if candidate.is_file():
            p = candidate
        else:
            raise FileNotFoundError(
                f"Palette '{name_or_path}' not found as path or in {PALETTES_DIR}"
            )
    return parse_hex_list(p.read_text(encoding="utf-8").splitlines())


def srgb_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) to float32 Oklab (..., 3)."""
    c = rgb_u8.astype(np.float32) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_c = np.cbrt(np.maximum(l_, 0.0))
    m_c = np.cbrt(np.maximum(m_, 0.0))
    s_c = np.cbrt(np.maximum(s_, 0.0))

    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_out = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([L, a, b_out], axis=-1).astype(np.float32)


def _median_cut_rgb(pixels_rgb: np.ndarray, n_colors: int) -> tuple[np.ndarray, list[str]]:
    """Extract up to `n_colors` representative RGB colors via PIL Median-Cut."""
    if len(pixels_rgb) == 0:
        return np.array([[20, 16, 19]], dtype=np.uint8), ["#141013"]

    strip = Image.fromarray(pixels_rgb.reshape(1, len(pixels_rgb), 3), mode="RGB")
    quant = strip.quantize(
        colors=max(1, n_colors), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    raw_pal = quant.getpalette() or []
    used = sorted(set(np.asarray(quant).ravel().tolist()))

    rgb_rows: list[tuple[int, int, int]] = []
    hex_colors: list[str] = []
    for idx in used:
        r, g, b = raw_pal[idx * 3 : idx * 3 + 3]
        rgb_rows.append((int(r), int(g), int(b)))
        hex_colors.append(f"#{r:02x}{g:02x}{b:02x}")

    rgb_arr = np.asarray(rgb_rows, dtype=np.uint8)
    order = np.argsort(srgb_to_oklab(rgb_arr)[:, 0])
    rgb_arr = rgb_arr[order]
    hex_colors = [hex_colors[int(i)] for i in order]
    return rgb_arr, hex_colors


def extract_adaptive_palette(
    frames_rgba: list[np.ndarray], n_colors: int = 24
) -> tuple[np.ndarray, list[str]]:
    """Extract a cohesive, strict indexed palette of `n_colors` from all animation frames combined."""
    opaque_pixels = [f[f[..., 3] >= 128, :3] for f in frames_rgba]
    opaque_pixels = [p for p in opaque_pixels if len(p) > 0]
    if not opaque_pixels:
        return np.array([[20, 16, 19]], dtype=np.uint8), ["#141013"]
    return _median_cut_rgb(np.concatenate(opaque_pixels, axis=0), n_colors)


def resolve_palette(
    frames_rgba: list[np.ndarray], spec: PaletteSpec
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Resolve the active (rgb, hex, oklab) palette according to strict / expandable / auto policy."""
    if spec.mode == PaletteMode.AUTO:
        rgb, hex_list = extract_adaptive_palette(frames_rgba, n_colors=spec.max_colors)
        return rgb, hex_list, srgb_to_oklab(rgb)

    # Load base palette (inline colors take precedence over named .hex file)
    if spec.colors:
        base_rgb, base_hex = parse_hex_list(spec.colors)
    elif spec.base:
        base_rgb, base_hex = load_palette(spec.base)
    else:
        raise ValueError(f"PaletteMode '{spec.mode}' requires either `base` or inline `colors`.")

    base_ok = srgb_to_oklab(base_rgb)
    if spec.mode == PaletteMode.STRICT:
        return base_rgb, base_hex, base_ok

    # EXPANDABLE mode: preserve base palette intact, add missing shades ONLY for high-error pixels
    budget = spec.max_colors - len(base_rgb)
    if budget <= 0:
        return base_rgb, base_hex, base_ok

    opaque_chunks = [f[f[..., 3] >= 128, :3] for f in frames_rgba]
    opaque_chunks = [c for c in opaque_chunks if len(c) > 0]
    if not opaque_chunks:
        return base_rgb, base_hex, base_ok

    all_rgb = np.concatenate(opaque_chunks, axis=0)
    all_ok = srgb_to_oklab(all_rgb)
    diff = all_ok[:, None, :] - base_ok[None, :, :]
    min_dist = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=-1))

    missing_rgb = all_rgb[min_dist > spec.expand_threshold]
    if len(missing_rgb) == 0:
        return base_rgb, base_hex, base_ok

    extra_rgb, extra_hex = _median_cut_rgb(missing_rgb, n_colors=budget)
    # Deduplicate against base palette
    existing = set(base_hex)
    merged_rgb = list(base_rgb)
    merged_hex = list(base_hex)
    for row, hx in zip(extra_rgb, extra_hex):
        if hx not in existing:
            existing.add(hx)
            merged_rgb.append(row)
            merged_hex.append(hx)

    final_rgb = np.asarray(merged_rgb, dtype=np.uint8)
    return final_rgb, merged_hex, srgb_to_oklab(final_rgb)


def quantize_to_palette(
    rgba: np.ndarray,
    palette_rgb: np.ndarray,
    palette_oklab: np.ndarray | None = None,
    dither: bool = False,
) -> np.ndarray:
    """Snap all opaque pixels in RGBA[H,W,4] to the nearest palette color in Oklab (optional 2x2 Bayer dither)."""
    out = np.zeros_like(rgba, dtype=np.uint8)
    opaque_mask = rgba[..., 3] >= 128
    if not np.any(opaque_mask):
        return out

    if palette_oklab is None:
        palette_oklab = srgb_to_oklab(palette_rgb)

    src_oklab = srgb_to_oklab(rgba[..., :3])  # (H, W, 3)
    if dither:
        h, w = rgba.shape[:2]
        bayer = np.tile(_BAYER_2X2, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
        # Scale lightness dither amplitude inversely with palette size (stronger for 2-4 colors)
        amp = min(0.18, 0.35 / max(2, len(palette_rgb)))
        src_oklab = src_oklab.copy()
        src_oklab[..., 0] = np.clip(src_oklab[..., 0] + bayer * amp, 0.0, 1.0)

    flat_ok = src_oklab[opaque_mask]  # (K, 3)
    diff = flat_ok[:, None, :] - palette_oklab[None, :, :]
    nearest_idx = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)

    out[opaque_mask, :3] = palette_rgb[nearest_idx]
    out[opaque_mask, 3] = 255
    return out


def select_asset_subpalette(
    frames_rgba: list[np.ndarray],
    palette_rgb: np.ndarray,
    palette_oklab: np.ndarray,
    max_colors: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional frequency-based cap within a master palette (0 = keep all)."""
    if max_colors <= 0 or max_colors >= len(palette_rgb):
        return palette_rgb, palette_oklab

    counts = np.zeros(len(palette_rgb), dtype=np.int64)
    for frame in frames_rgba:
        opaque_mask = frame[..., 3] >= 128
        if not np.any(opaque_mask):
            continue
        src_oklab = srgb_to_oklab(frame[opaque_mask, :3])
        diff = src_oklab[:, None, :] - palette_oklab[None, :, :]
        nearest_idx = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
        counts += np.bincount(nearest_idx, minlength=len(palette_rgb))

    used_indices = np.nonzero(counts > 0)[0]
    if len(used_indices) <= max_colors:
        return palette_rgb, palette_oklab

    top_indices = used_indices[np.argsort(counts[used_indices])[::-1][:max_colors]]
    darkest_idx = int(np.argmin(palette_oklab[:, 0]))
    if darkest_idx not in top_indices and counts[darkest_idx] > 0:
        top_indices[-1] = darkest_idx

    top_indices = np.sort(top_indices)
    return palette_rgb[top_indices], palette_oklab[top_indices]


def recolor_image_to_palette(
    rgba: np.ndarray,
    palette_rgb: np.ndarray,
    *,
    mode: str = "nearest",
    dither: bool = False,
) -> np.ndarray:
    """Instant 0-GPU palette swap for any sanitized RGBA spritesheet or tileset.

    Modes:
      - 'nearest': Direct Oklab nearest-color snapping (preserves matching hues).
      - 'ramp':    Oklab lightness-ramp remapping (maps sprite dark->light onto target palette
                   dark->light; ideal for faction swaps, Game Boy / Downwell / Frost recolors).
    """
    if mode.lower().strip() != "ramp":
        return quantize_to_palette(rgba, palette_rgb, dither=dither)

    out = np.zeros_like(rgba, dtype=np.uint8)
    opaque_mask = rgba[..., 3] >= 128
    if not np.any(opaque_mask):
        return out

    pal_ok = srgb_to_oklab(palette_rgb)
    order = np.argsort(pal_ok[:, 0])
    sorted_pal = palette_rgb[order]
    n_pal = len(sorted_pal)

    src_ok = srgb_to_oklab(rgba[..., :3])
    lum = src_ok[..., 0].copy()
    if dither:
        h, w = rgba.shape[:2]
        bayer = np.tile(_BAYER_2X2, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
        amp = min(0.18, 0.35 / max(2, n_pal))
        lum = np.clip(lum + bayer * amp, 0.0, 1.0)

    op_lum = lum[opaque_mask]
    lo = float(np.percentile(op_lum, 2))
    hi = float(np.percentile(op_lum, 98))
    span = max(1e-4, hi - lo)
    norm = np.clip((op_lum - lo) / span, 0.0, 1.0)
    idx = np.clip(np.round(norm * (n_pal - 1)).astype(np.int32), 0, n_pal - 1)

    out[opaque_mask, :3] = sorted_pal[idx]
    out[opaque_mask, 3] = 255
    return out
