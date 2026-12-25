"""Procedural horizontally-seamless pixel-art parallax background generator."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from .color import load_palette, srgb_to_oklab

# 2x2 ordered Bayer matrix in [0, 1) for crisp pixel-art sky band dithering
_BAYER_2X2 = np.array([[0.0, 0.5], [0.75, 0.25]], dtype=np.float32)

_STYLE_PROFILES: dict[str, dict[str, float]] = {
    "nordic": {
        "mtn_base": 0.56,
        "mtn_amp": 0.22,
        "mtn_jagged": 0.65,
        "hill_base": 0.68,
        "hill_amp": 0.08,
        "tree_density": 0.34,
        "star_density": 0.008,
        "moon_radius": 0.085,
        "fg_height": 0.18,
    },
    "gothic": {
        "mtn_base": 0.52,
        "mtn_amp": 0.26,
        "mtn_jagged": 0.85,
        "hill_base": 0.69,
        "hill_amp": 0.07,
        "tree_density": 0.28,
        "star_density": 0.011,
        "moon_radius": 0.11,
        "fg_height": 0.18,
    },
    "frost": {
        "mtn_base": 0.54,
        "mtn_amp": 0.24,
        "mtn_jagged": 0.78,
        "hill_base": 0.70,
        "hill_amp": 0.06,
        "tree_density": 0.22,
        "star_density": 0.010,
        "moon_radius": 0.08,
        "fg_height": 0.17,
    },
    "forest": {
        "mtn_base": 0.60,
        "mtn_amp": 0.17,
        "mtn_jagged": 0.50,
        "hill_base": 0.65,
        "hill_amp": 0.09,
        "tree_density": 0.45,
        "star_density": 0.007,
        "moon_radius": 0.075,
        "fg_height": 0.19,
    },
}


def _pick_color(rgb_sorted: np.ndarray, t: float) -> np.ndarray:
    """Select a color from lightness-sorted palette at normalized position t in [0, 1]."""
    idx = int(round(float(np.clip(t, 0.0, 1.0)) * (len(rgb_sorted) - 1)))
    return rgb_sorted[idx]


def _periodic_ridge(
    width: int,
    rng: np.random.Generator,
    harmonics: list[tuple[int, float]],
    ridged: float = 0.0,
) -> np.ndarray:
    """Return a zero-mean, ~unit-amplitude periodic waveform over x in [0, width)."""
    theta = (2.0 * math.pi / width) * np.arange(width, dtype=np.float32)
    wave = np.zeros(width, dtype=np.float32)
    total_w = 0.0
    for k, amp in harmonics:
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        s = np.sin(k * theta + phase)
        if ridged > 0.0:
            # Blend smooth sine with sharp alpine ridge (1 - |sin|)
            r = 1.0 - 2.0 * np.abs(s)
            s = (1.0 - ridged) * s + ridged * r
        wave += amp * s
        total_w += amp
    if total_w > 0.0:
        wave /= total_w
    return wave


def _build_sky_layer(
    width: int,
    height: int,
    rgb_sorted: np.ndarray,
    rng: np.random.Generator,
    profile: dict[str, float],
) -> np.ndarray:
    """Generate 100% opaque banded pixel sky with 2x2 Bayer dithering, stars, and moon/sun."""
    n = len(rgb_sorted)
    # Use 3 to 5 distinct sky band stops from dark zenith to lighter horizon
    num_bands = min(max(n, 2), 5)
    band_stops = np.linspace(0.08, 0.62, num_bands)
    sky_colors = np.stack([_pick_color(rgb_sorted, float(t)) for t in band_stops], axis=0)

    # Subtle periodic horizon wave for organic pixel-art atmosphere
    horizon_wave = _periodic_ridge(width, rng, [(1, 0.6), (2, 0.4)]) * (height * 0.025)
    yy = np.arange(height, dtype=np.float32)[:, None]
    # Map y in [0, height) to band position in [0, num_bands - 1]
    grad = np.clip((yy + horizon_wave[None, :]) / max(height - 1, 1), 0.0, 1.0)
    scaled = grad * (num_bands - 1)
    base_idx = np.floor(scaled).astype(np.int32)
    frac = scaled - base_idx

    # Apply subtle 2x2 Bayer dithering only in narrow transition zones around band boundaries
    bayer = np.tile(_BAYER_2X2, (height // 2 + 1, width // 2 + 1))[:height, :width]
    dither_mask = (frac > 0.25) & (frac < 0.75) & (((frac - 0.25) * 2.0) > bayer)
    band_idx = np.clip(base_idx + dither_mask.astype(np.int32), 0, num_bands - 1)

    canvas = np.empty((height, width, 4), dtype=np.uint8)
    canvas[..., :3] = sky_colors[band_idx]
    canvas[..., 3] = 255

    # Crisp pixel stars in upper 55% of sky
    star_bright = _pick_color(rgb_sorted, 1.0)
    star_dim = _pick_color(rgb_sorted, 0.78)
    star_h = max(8, int(height * 0.55))
    num_stars = max(12, int(width * star_h * profile["star_density"]))
    for i in range(num_stars):
        sx = int(rng.integers(0, width))
        sy = int(rng.integers(2, star_h))
        color = star_bright if (i % 3 == 0) else star_dim
        canvas[sy, sx, :3] = color
        # Occasional crisp 3x3 cross twinkle star (wrapped horizontally)
        if i % 11 == 0 and 1 <= sy < height - 1:
            canvas[sy, (sx - 1) % width, :3] = star_dim
            canvas[sy, (sx + 1) % width, :3] = star_dim
            canvas[sy - 1, sx, :3] = star_dim
            canvas[sy + 1, sx, :3] = star_dim

    # Crisp pixel moon/sun disc with highlight rim
    radius = max(4, int(round(height * profile["moon_radius"])))
    mx = int(rng.integers(width // 5, (4 * width) // 5))
    my = max(radius + 3, int(height * 0.23))
    moon_core = _pick_color(rgb_sorted, 1.0)
    moon_shade = _pick_color(rgb_sorted, 0.82)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        py = my + dy
        if py < 0 or py >= height:
            continue
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= r2:
                px = (mx + dx) % width
                # Upper-left lit crescent / crater shading
                is_lit = (dx + dy) <= (radius // 3)
                canvas[py, px, :3] = moon_core if is_lit else moon_shade

    return canvas


def _build_mountains_layer(
    width: int,
    height: int,
    rgb_sorted: np.ndarray,
    rng: np.random.Generator,
    profile: dict[str, float],
) -> np.ndarray:
    """Generate transparent-top distant jagged mountain ridge with shaded snow/highlight rim."""
    canvas = np.zeros((height, width, 4), dtype=np.uint8)

    wave = _periodic_ridge(
        width,
        rng,
        harmonics=[(1, 1.0), (2, 0.65), (3, 0.45), (5, 0.28), (7, 0.16), (11, 0.08)],
        ridged=profile["mtn_jagged"],
    )
    ridge_y = np.round(
        height * profile["mtn_base"] - wave * (height * profile["mtn_amp"])
    ).astype(np.int32)
    ridge_y = np.clip(ridge_y, int(height * 0.22), int(height * 0.78))

    # Periodic snow-cap thickness & slope lighting
    snow_wave = _periodic_ridge(width, rng, [(2, 0.5), (5, 0.5)])
    snow_depth = np.clip(np.round(5.0 + 3.0 * snow_wave), 2, 10).astype(np.int32)

    col_snow = _pick_color(rgb_sorted, 0.88)
    col_rim = _pick_color(rgb_sorted, 0.68)
    col_mid = _pick_color(rgb_sorted, 0.36)
    col_shadow = _pick_color(rgb_sorted, 0.22)

    # Periodic central difference for slope facing (negative dy = rising to right -> lit left face)
    left_y = np.roll(ridge_y, 1)
    right_y = np.roll(ridge_y, -1)
    slope = right_y - left_y  # < 0 means ascending left-to-right (lit slope)

    for x in range(width):
        top = int(ridge_y[x])
        sd = int(snow_depth[x])
        lit_face = slope[x] <= 0
        for y in range(top, height):
            depth = y - top
            if depth == 0:
                color = col_snow if lit_face else col_rim
            elif depth < sd and lit_face:
                # Jagged pixel snow streaks on lit upper slopes
                color = col_snow if (depth < sd - 1 or (x + y) % 2 == 0) else col_rim
            elif depth < max(2, sd // 2):
                color = col_rim if lit_face else col_mid
            else:
                color = col_mid if lit_face else col_shadow
            canvas[y, x, :3] = color
            canvas[y, x, 3] = 255

    return canvas


def _draw_pine_tree(
    canvas: np.ndarray,
    cx: int,
    base_y: int,
    tree_h: int,
    col_body: np.ndarray,
    col_lit: np.ndarray,
    col_trunk: np.ndarray,
) -> None:
    """Stamp a crisp pixel-art pine/fir silhouette with horizontal periodic wrap."""
    height, width, _ = canvas.shape
    trunk_h = max(2, tree_h // 5)
    crown_h = max(4, tree_h - trunk_h)

    # Draw trunk
    for ty in range(base_y - trunk_h + 1, base_y + 1):
        if 0 <= ty < height:
            px = cx % width
            canvas[ty, px, :3] = col_trunk
            canvas[ty, px, 3] = 255

    # Draw tiered conifer crown (stepped boughs narrowing to 1px tip)
    crown_bottom = base_y - trunk_h
    crown_top = crown_bottom - crown_h + 1
    for i in range(crown_h):
        py = crown_top + i
        if py < 0 or py >= height:
            continue
        progress = i / max(crown_h - 1, 1)
        # Sawtooth bough stepping for authentic pixel-art pine tiers
        tier_mod = (i % 3) * 0.45
        half_w = int(round(progress * (tree_h * 0.34) + tier_mod))
        if i == 0:
            half_w = 0
        for dx in range(-half_w, half_w + 1):
            px = (cx + dx) % width
            color = col_lit if (dx == -half_w and half_w > 0) or (i == 0) else col_body
            canvas[py, px, :3] = color
            canvas[py, px, 3] = 255


def _build_forest_layer(
    width: int,
    height: int,
    rgb_sorted: np.ndarray,
    rng: np.random.Generator,
    profile: dict[str, float],
) -> np.ndarray:
    """Generate transparent-top mid-ground rolling hills studded with periodic pixel pine trees."""
    canvas = np.zeros((height, width, 4), dtype=np.uint8)

    wave = _periodic_ridge(
        width,
        rng,
        harmonics=[(1, 1.0), (2, 0.55), (3, 0.35), (4, 0.2)],
        ridged=0.1,
    )
    hill_y = np.round(
        height * profile["hill_base"] - wave * (height * profile["hill_amp"])
    ).astype(np.int32)
    hill_y = np.clip(hill_y, int(height * 0.48), int(height * 0.86))

    col_hill_rim = _pick_color(rgb_sorted, 0.30)
    col_hill_body = _pick_color(rgb_sorted, 0.18)
    col_tree_lit = _pick_color(rgb_sorted, 0.28)
    col_tree_body = _pick_color(rgb_sorted, 0.14)
    col_trunk = _pick_color(rgb_sorted, 0.08)

    # Fill rolling hill base
    for x in range(width):
        top = int(hill_y[x])
        for y in range(top, height):
            canvas[y, x, :3] = col_hill_rim if (y - top) < 2 else col_hill_body
            canvas[y, x, 3] = 255

    # Place periodic pine trees along the hill crest
    num_trees = max(8, int(width * profile["tree_density"] / 3.0))
    xs = np.linspace(0, width, num_trees, endpoint=False)
    for raw_x in xs:
        jitter = int(rng.integers(-3, 4))
        tx = int(round(raw_x + jitter)) % width
        tree_h = int(rng.integers(max(9, height // 10), max(15, height // 5)))
        base_y = int(hill_y[tx]) + int(rng.integers(1, 4))
        _draw_pine_tree(canvas, tx, base_y, tree_h, col_tree_body, col_tree_lit, col_trunk)

    return canvas


def _build_foreground_layer(
    width: int,
    height: int,
    rgb_sorted: np.ndarray,
    rng: np.random.Generator,
    profile: dict[str, float],
) -> np.ndarray:
    """Generate transparent-top dark foreground ridge with pixel grass tufts and rocks (~bottom 18%)."""
    canvas = np.zeros((height, width, 4), dtype=np.uint8)

    fg_top_base = height * (1.0 - profile["fg_height"] * 0.78)
    wave = _periodic_ridge(width, rng, harmonics=[(1, 0.6), (2, 0.5), (5, 0.3), (9, 0.15)])
    fg_y = np.round(fg_top_base - wave * (height * 0.032)).astype(np.int32)
    fg_y = np.clip(fg_y, int(height * 0.82), height - 4)

    col_dark = _pick_color(rgb_sorted, 0.0)
    col_mid = _pick_color(rgb_sorted, 0.08)
    col_accent = _pick_color(rgb_sorted, 0.18)

    # Fill dark foreground ground
    for x in range(width):
        top = int(fg_y[x])
        for y in range(top, height):
            canvas[y, x, :3] = col_mid if (y - top) == 0 else col_dark
            canvas[y, x, 3] = 255

    # Scatter pixel grass tufts (periodic wrap)
    num_tufts = max(14, width // 6)
    for _ in range(num_tufts):
        gx = int(rng.integers(0, width))
        gy = int(fg_y[gx])
        blade_h = int(rng.integers(2, 5))
        lean = int(rng.choice([-1, 0, 1]))
        for dy in range(1, blade_h + 1):
            py = gy - dy
            px = (gx + (lean if dy >= blade_h - 1 else 0)) % width
            if 0 <= py < height:
                canvas[py, px, :3] = col_accent if dy == blade_h else col_mid
                canvas[py, px, 3] = 255

    # Scatter small pixel rocks along foreground crest (periodic wrap)
    num_rocks = max(5, width // 28)
    for _ in range(num_rocks):
        rx = int(rng.integers(0, width))
        ry = int(fg_y[rx])
        rw = int(rng.integers(2, 5))
        rh = int(rng.integers(2, 4))
        for dy in range(-rh + 1, 2):
            py = ry + dy
            if py < 0 or py >= height:
                continue
            span = rw - 1 if dy == -rh + 1 else rw
            for dx in range(-span, span + 1):
                px = (rx + dx) % width
                is_rim = dy == -rh + 1 and dx <= 0
                canvas[py, px, :3] = col_accent if is_rim else col_dark
                canvas[py, px, 3] = 255

    return canvas


def generate_parallax_layers(
    palette_name: str = "gothic_night_16",
    width: int = 256,
    height: int = 128,
    seed: int = 42,
    style: str = "nordic",
) -> tuple[dict[str, Image.Image], list[str]]:
    """Generate 4 horizontally-seamless pixel-art parallax layers + 1 alpha-composited preview.

    Every opaque pixel strictly belongs to the target palette, and transparent layers
    have binary alpha {0, 255}.
    """
    if width < 16 or height < 16:
        raise ValueError(f"Parallax dimensions must be >= 16x16, got {width}x{height}")

    rgb, hex_list = load_palette(palette_name)
    oklab = srgb_to_oklab(rgb)
    order = np.argsort(oklab[:, 0], kind="stable")
    rgb_sorted = rgb[order]
    hex_sorted = [hex_list[int(i)] for i in order]

    profile = _STYLE_PROFILES.get(style.lower(), _STYLE_PROFILES["nordic"])
    rng = np.random.default_rng(seed)

    sky_arr = _build_sky_layer(width, height, rgb_sorted, rng, profile)
    mtn_arr = _build_mountains_layer(width, height, rgb_sorted, rng, profile)
    forest_arr = _build_forest_layer(width, height, rgb_sorted, rng, profile)
    fg_arr = _build_foreground_layer(width, height, rgb_sorted, rng, profile)

    layer_0_sky = Image.fromarray(sky_arr, mode="RGBA")
    layer_1_mountains = Image.fromarray(mtn_arr, mode="RGBA")
    layer_2_forest = Image.fromarray(forest_arr, mode="RGBA")
    layer_3_foreground = Image.fromarray(fg_arr, mode="RGBA")

    preview = Image.alpha_composite(layer_0_sky, layer_1_mountains)
    preview = Image.alpha_composite(preview, layer_2_forest)
    preview = Image.alpha_composite(preview, layer_3_foreground)

    layers: dict[str, Image.Image] = {
        "layer_0_sky": layer_0_sky,
        "layer_1_mountains": layer_1_mountains,
        "layer_2_forest": layer_2_forest,
        "layer_3_foreground": layer_3_foreground,
        "preview": preview,
    }
    return layers, hex_sorted
