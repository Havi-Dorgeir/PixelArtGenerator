"""Pixel VFX Forge: deterministic 0-GPU procedural pixel-art VFX generator.

Generates crisp, game-ready RGBA pixel-art VFX frame sequences with strict
binary alpha (0 or 255) and 100% palette compliance across any loaded palette.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from PIL import Image

from .color import load_palette, srgb_to_oklab

VFX_PRESETS: tuple[str, ...] = (
    "explosion",
    "hit_spark",
    "slash_arc",
    "magic_nova",
    "portal",
    "heal_aura",
    "lightning",
)

_DEFAULT_DURATIONS_MS: dict[str, int] = {
    "explosion": 80,
    "hit_spark": 65,
    "slash_arc": 65,
    "magic_nova": 85,
    "portal": 110,
    "heal_aura": 100,
    "lightning": 70,
}


@dataclass(frozen=True)
class _ToneRamp:
    """5-step Oklab-lightness-sorted palette tones (all exact uint8 RGB rows)."""

    outline: np.ndarray  # darkest
    dark: np.ndarray     # deep shadow / smoke
    mid: np.ndarray      # mid-tone energy / body
    bright: np.ndarray   # bright highlight
    hot: np.ndarray      # hottest core (lightest)


def _build_tone_ramp(sorted_rgb: np.ndarray) -> _ToneRamp:
    """Pick 5 lightness-ordered tones from a palette sorted by Oklab L."""
    n = len(sorted_rgb)
    if n == 1:
        c = sorted_rgb[0]
        return _ToneRamp(c, c, c, c, c)

    def _at(frac: float) -> np.ndarray:
        idx = int(round(max(0.0, min(1.0, frac)) * (n - 1)))
        return sorted_rgb[idx]

    if n == 2:
        return _ToneRamp(
            outline=sorted_rgb[0],
            dark=sorted_rgb[0],
            mid=sorted_rgb[0],
            bright=sorted_rgb[1],
            hot=sorted_rgb[1],
        )
    if n == 3:
        return _ToneRamp(
            outline=sorted_rgb[0],
            dark=sorted_rgb[0],
            mid=sorted_rgb[1],
            bright=sorted_rgb[2],
            hot=sorted_rgb[2],
        )
    if n == 4:
        return _ToneRamp(
            outline=sorted_rgb[0],
            dark=sorted_rgb[1],
            mid=sorted_rgb[2],
            bright=sorted_rgb[2],
            hot=sorted_rgb[3],
        )
    return _ToneRamp(
        outline=_at(0.0),
        dark=_at(0.24),
        mid=_at(0.54),
        bright=_at(0.80),
        hot=_at(1.0),
    )


# ---------------------------------------------------------------------------
# Strict integer pixel-art rasterization primitives (binary alpha only)
# ---------------------------------------------------------------------------


def _put_px(buf: np.ndarray, x: int, y: int, rgb: np.ndarray) -> None:
    h, w = buf.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        buf[y, x, 0] = rgb[0]
        buf[y, x, 1] = rgb[1]
        buf[y, x, 2] = rgb[2]
        buf[y, x, 3] = 255


def _erase_px(buf: np.ndarray, x: int, y: int) -> None:
    h, w = buf.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        buf[y, x] = 0


def _fill_circle(
    buf: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    rgb: np.ndarray,
) -> None:
    if radius < 0.45:
        return
    h, w = buf.shape[:2]
    r_ceil = int(math.ceil(radius)) + 1
    x0 = max(0, int(math.floor(cx)) - r_ceil)
    x1 = min(w, int(math.ceil(cx)) + r_ceil + 1)
    y0 = max(0, int(math.floor(cy)) - r_ceil)
    y1 = min(h, int(math.ceil(cy)) + r_ceil + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    if np.any(mask):
        region = buf[y0:y1, x0:x1]
        region[mask, :3] = rgb
        region[mask, 3] = 255


def _erase_circle(buf: np.ndarray, cx: float, cy: float, radius: float) -> None:
    if radius < 0.45:
        return
    h, w = buf.shape[:2]
    r_ceil = int(math.ceil(radius)) + 1
    x0 = max(0, int(math.floor(cx)) - r_ceil)
    x1 = min(w, int(math.ceil(cx)) + r_ceil + 1)
    y0 = max(0, int(math.floor(cy)) - r_ceil)
    y1 = min(h, int(math.ceil(cy)) + r_ceil + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    if np.any(mask):
        buf[y0:y1, x0:x1][mask] = 0


def _fill_noisy_circle(
    buf: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    rgb: np.ndarray,
    phase: float,
    amp: float = 0.16,
    lobes: int = 5,
) -> None:
    """Integer pixel circle with seeded angular noise for billowing puffs."""
    if radius < 0.5:
        return
    h, w = buf.shape[:2]
    r_max = radius * (1.0 + amp)
    r_ceil = int(math.ceil(r_max)) + 1
    x0 = max(0, int(math.floor(cx)) - r_ceil)
    x1 = min(w, int(math.ceil(cx)) + r_ceil + 1)
    y0 = max(0, int(math.floor(cy)) - r_ceil)
    y1 = min(h, int(math.ceil(cy)) + r_ceil + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    local_r = radius * (1.0 + amp * np.sin(lobes * ang + phase))
    mask = dist <= local_r
    if np.any(mask):
        region = buf[y0:y1, x0:x1]
        region[mask, :3] = rgb
        region[mask, 3] = 255


def _draw_diamond(
    buf: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    rgb: np.ndarray,
) -> None:
    if radius < 0:
        return
    h, w = buf.shape[:2]
    for dy in range(-radius, radius + 1):
        rem = radius - abs(dy)
        y = cy + dy
        if 0 <= y < h:
            x0 = max(0, cx - rem)
            x1 = min(w - 1, cx + rem)
            if x0 <= x1:
                buf[y, x0 : x1 + 1, :3] = rgb
                buf[y, x0 : x1 + 1, 3] = 255


def _draw_plus(
    buf: np.ndarray,
    cx: int,
    cy: int,
    arm: int,
    rgb: np.ndarray,
    center_rgb: np.ndarray | None = None,
) -> None:
    for d in range(-arm, arm + 1):
        _put_px(buf, cx + d, cy, rgb)
        _put_px(buf, cx, cy + d, rgb)
    if center_rgb is not None:
        _put_px(buf, cx, cy, center_rgb)


def _draw_line(
    buf: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgb: np.ndarray,
    thickness: int = 1,
) -> None:
    """Crisp Bresenham integer line with integer pixel brush."""
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0

    while True:
        if thickness <= 1:
            _put_px(buf, x, y, rgb)
        elif thickness == 2:
            _put_px(buf, x, y, rgb)
            _put_px(buf, x + 1, y, rgb)
            _put_px(buf, x, y + 1, rgb)
        else:
            _draw_diamond(buf, x, y, thickness // 2, rgb)
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy


def _dilate_aura(buf: np.ndarray, aura_rgb: np.ndarray) -> None:
    """Add a crisp 1px 4-connected aura around existing opaque pixels."""
    opaque = buf[..., 3] == 255
    if not np.any(opaque):
        return
    up = np.zeros_like(opaque)
    down = np.zeros_like(opaque)
    left = np.zeros_like(opaque)
    right = np.zeros_like(opaque)
    up[:-1, :] = opaque[1:, :]
    down[1:, :] = opaque[:-1, :]
    left[:, :-1] = opaque[:, 1:]
    right[:, 1:] = opaque[:, :-1]
    border = (up | down | left | right) & ~opaque
    buf[border, :3] = aura_rgb
    buf[border, 3] = 255


def _progress(i: int, n_frames: int) -> float:
    return 0.5 if n_frames <= 1 else i / (n_frames - 1)


# ---------------------------------------------------------------------------
# 1. Explosion
# ---------------------------------------------------------------------------


def _gen_explosion(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.52

    # Pre-generate billowing puff clusters
    n_puffs = 8
    puff_angles = np.linspace(0.0, 2.0 * math.pi, n_puffs, endpoint=False) + rng.uniform(-0.28, 0.28, n_puffs)
    puff_speeds = rng.uniform(0.22, 0.36, n_puffs) * size
    puff_radii = rng.uniform(0.11, 0.19, n_puffs) * size
    puff_phases = rng.uniform(0.0, 2.0 * math.pi, n_puffs)
    puff_lobes = rng.integers(4, 7, size=n_puffs)

    # Pre-generate ballistic sparks
    n_sparks = 12
    spark_angles = rng.uniform(0.0, 2.0 * math.pi, n_sparks)
    spark_speeds = rng.uniform(0.32, 0.54, n_sparks) * size
    spark_sizes = rng.integers(1, 3, size=n_sparks)
    spark_life = rng.uniform(0.70, 1.02, n_sparks)

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        t = _progress(i, n_frames)
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        # Ease-out expansion curve
        ease = 1.0 - (1.0 - t) ** 2.2
        buoyancy = -0.08 * size * (t ** 1.4)

        # Layer 1: Outer billowing smoke puffs (dark / outline)
        if t >= 0.08:
            smoke_scale = math.sin(min(1.0, (t - 0.05) / 0.95) * math.pi * 0.85)
            for k in range(n_puffs):
                dist = puff_speeds[k] * ease
                px = cx + math.cos(puff_angles[k]) * dist
                py = cy + math.sin(puff_angles[k]) * dist + buoyancy
                rad = puff_radii[k] * (0.45 + 0.78 * smoke_scale)
                if t > 0.72:
                    rad *= max(0.25, 1.0 - (t - 0.72) * 2.2)
                _fill_noisy_circle(
                    buf, px, py, rad + max(1.0, size * 0.025),
                    tones.dark if t < 0.75 else tones.outline,
                    phase=float(puff_phases[k] + t * 1.4),
                    amp=0.18,
                    lobes=int(puff_lobes[k]),
                )

        # Layer 2: Mid fire clouds
        if t < 0.78:
            fire_env = math.sin(min(1.0, t / 0.78) * math.pi)
            for k in range(n_puffs):
                dist = puff_speeds[k] * ease * 0.84
                px = cx + math.cos(puff_angles[k]) * dist
                py = cy + math.sin(puff_angles[k]) * dist + buoyancy * 0.7
                rad = puff_radii[k] * (0.35 + 0.72 * fire_env)
                _fill_noisy_circle(
                    buf, px, py, rad, tones.mid,
                    phase=float(puff_phases[k] + 0.6),
                    amp=0.15,
                    lobes=int(puff_lobes[k]),
                )

        # Layer 3: Bright inner fire
        if t < 0.58:
            bright_env = math.sin(min(1.0, (t + 0.08) / 0.66) * math.pi)
            core_r = size * (0.12 + 0.18 * bright_env)
            _fill_noisy_circle(buf, cx, cy + buoyancy * 0.3, core_r, tones.bright, phase=float(t * 3.0), amp=0.14, lobes=6)
            for k in range(0, n_puffs, 2):
                dist = puff_speeds[k] * ease * 0.55
                px = cx + math.cos(puff_angles[k]) * dist
                py = cy + math.sin(puff_angles[k]) * dist + buoyancy * 0.4
                _fill_circle(buf, px, py, puff_radii[k] * 0.58 * bright_env, tones.bright)

        # Layer 4: Hot flash core (strongest on frames 0-2)
        if t < 0.40:
            hot_env = 1.0 - (t / 0.40) ** 1.3
            hot_r = size * (0.18 * hot_env + 0.04)
            _fill_circle(buf, cx, cy, hot_r, tones.hot)
            if t < 0.22:
                # Punchy initial star flare
                flare_len = int(round(size * (0.28 - 0.4 * t)))
                for ang in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
                    x1 = int(round(cx + math.cos(ang) * flare_len))
                    y1 = int(round(cy + math.sin(ang) * flare_len))
                    _draw_line(buf, int(round(cx)), int(round(cy)), x1, y1, tones.hot, thickness=1)

        # Layer 5: Dissipating hollow smoke rings in late frames
        if t >= 0.52:
            carve_t = (t - 0.52) / 0.48
            # Carve out center cavity first so smoke forms a dissipating ring
            _erase_circle(buf, cx, cy + buoyancy * 0.5, size * (0.06 + 0.20 * carve_t))
            for k in range(n_puffs):
                dist = puff_speeds[k] * ease * 0.92
                px = cx + math.cos(puff_angles[k]) * dist
                py = cy + math.sin(puff_angles[k]) * dist + buoyancy
                carve_r = puff_radii[k] * 0.56 * carve_t
                _erase_circle(buf, px, py, carve_r)

        # Layer 6: Flying 1-2px ballistic sparks
        for s in range(n_sparks):
            if t <= spark_life[s] and t >= 0.06:
                st = t / spark_life[s]
                dist = spark_speeds[s] * (1.0 - (1.0 - st) ** 1.7)
                sx = int(round(cx + math.cos(spark_angles[s]) * dist))
                sy = int(round(cy + math.sin(spark_angles[s]) * dist + 0.14 * size * st * st))
                color = tones.hot if st < 0.35 else (tones.bright if st < 0.72 else tones.mid)
                _put_px(buf, sx, sy, color)
                if spark_sizes[s] >= 2 and st < 0.65:
                    _put_px(buf, sx + 1, sy, color)

        frames.append(buf)
    return frames


# ---------------------------------------------------------------------------
# 2. Hit Spark
# ---------------------------------------------------------------------------


def _gen_hit_spark(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    icx, icy = int(round(cx)), int(round(cy))

    n_streaks = int(rng.integers(6, 9))
    base_angles = np.linspace(0.0, 2.0 * math.pi, n_streaks, endpoint=False)
    streak_angles = base_angles + rng.uniform(-0.18, 0.18, n_streaks)
    streak_lengths = rng.uniform(0.32, 0.46, n_streaks) * size

    # 4 corner micro-sparks
    corner_angles = np.array([0.25, 0.75, 1.25, 1.75]) * math.pi + rng.uniform(-0.14, 0.14, 4)
    corner_speeds = rng.uniform(0.34, 0.46, 4) * size

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        t = _progress(i, n_frames)
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        # Expanding thin shock ring in early-mid frames
        if 0.12 <= t <= 0.58:
            rt = (t - 0.12) / 0.46
            ring_r = size * (0.12 + 0.24 * (1.0 - (1.0 - rt) ** 2))
            yy, xx = np.mgrid[0:size, 0:size]
            dist = np.hypot(xx - cx, yy - cy)
            ring_mask = np.abs(dist - ring_r) <= 0.65
            buf[ring_mask, :3] = tones.mid if rt > 0.5 else tones.bright
            buf[ring_mask, 3] = 255

        # Sharp radial pixel streaks
        ease = 1.0 - (1.0 - t) ** 2.4
        inner_frac = max(0.0, (t - 0.22) * 1.18)
        outer_frac = min(1.0, 0.25 + 0.85 * ease)

        if inner_frac < outer_frac:
            for k in range(n_streaks):
                ang = float(streak_angles[k])
                length = float(streak_lengths[k])
                r0 = length * inner_frac
                r1 = length * outer_frac
                x0 = int(round(cx + math.cos(ang) * r0))
                y0 = int(round(cy + math.sin(ang) * r0))
                x1 = int(round(cx + math.cos(ang) * r1))
                y1 = int(round(cy + math.sin(ang) * r1))

                # Mid-tone trail
                _draw_line(buf, x0, y0, x1, y1, tones.mid if t > 0.6 else tones.bright, thickness=1)
                # Thicker bright inner half during impact punch
                if t < 0.55:
                    xm = int(round(cx + math.cos(ang) * (r0 + (r1 - r0) * 0.58)))
                    ym = int(round(cy + math.sin(ang) * (r0 + (r1 - r0) * 0.58)))
                    _draw_line(buf, x0, y0, xm, ym, tones.bright, thickness=2)
                # Hot tip or core segment
                if t < 0.72:
                    xh = int(round(cx + math.cos(ang) * (r0 + (r1 - r0) * 0.35)))
                    yh = int(round(cy + math.sin(ang) * (r0 + (r1 - r0) * 0.35)))
                    _draw_line(buf, x0, y0, xh, yh, tones.hot, thickness=1)

        # Tight bright cross/diamond core on early frames
        if t < 0.45:
            core_env = 1.0 - (t / 0.45) ** 1.5
            d_rad = max(1, int(round(size * 0.14 * core_env)))
            _draw_diamond(buf, icx, icy, d_rad + 1, tones.bright)
            _draw_diamond(buf, icx, icy, d_rad, tones.hot)
            cross_arm = max(2, int(round(size * 0.24 * core_env)))
            _draw_plus(buf, icx, icy, cross_arm, tones.bright, center_rgb=tones.hot)

        # Corner sparks snapping outward
        if t >= 0.15:
            ct = (t - 0.15) / 0.85
            for c_idx in range(4):
                dist = corner_speeds[c_idx] * (0.28 + 0.75 * (1.0 - (1.0 - ct) ** 1.8))
                sx = int(round(cx + math.cos(corner_angles[c_idx]) * dist))
                sy = int(round(cy + math.sin(corner_angles[c_idx]) * dist))
                col = tones.hot if ct < 0.35 else (tones.bright if ct < 0.75 else tones.mid)
                if ct < 0.65:
                    _draw_plus(buf, sx, sy, 1, col, center_rgb=tones.hot if ct < 0.35 else col)
                else:
                    _put_px(buf, sx, sy, col)

        frames.append(buf)
    return frames


# ---------------------------------------------------------------------------
# 3. Slash Arc
# ---------------------------------------------------------------------------


def _gen_slash_arc(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.56
    outer_r = size * 0.43
    max_thick = max(3.0, size * 0.17)

    # Sweep ~160 degrees across upper/front arc with slight seeded tilt
    tilt = float(rng.uniform(-0.18, 0.18))
    start_ang = -math.radians(170.0) + tilt
    sweep = math.radians(160.0)

    # Pre-generate trailing embers along the arc
    n_embers = 14
    ember_u = rng.uniform(0.05, 0.95, n_embers)
    ember_r_off = rng.uniform(-0.08, 0.06, n_embers) * size
    ember_drift = rng.uniform(0.05, 0.14, n_embers) * size
    ember_life = rng.uniform(0.28, 0.48, n_embers)

    yy, xx = np.mgrid[0:size, 0:size]
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Unwrap angle relative to start_ang into [0, 2*pi)
    rel_ang = (ang - start_ang) % (2.0 * math.pi)
    arc_u = rel_ang / sweep  # 0.0 at start, 1.0 at end of 160-deg sweep

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        t = _progress(i, n_frames)
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        # Leading edge whips forward; tail catches up and tapers out
        head_u = min(1.0, 0.20 + 0.80 * (1.0 - (1.0 - min(1.0, t * 1.32)) ** 2.1))
        tail_u = max(0.0, (t - 0.16) / 0.84) ** 1.35 * 0.92

        if head_u > tail_u + 0.02:
            span = head_u - tail_u
            in_arc = (arc_u >= tail_u) & (arc_u <= head_u) & (rel_ang <= sweep)
            local_u = np.clip((arc_u - tail_u) / max(1e-5, span), 0.0, 1.0)

            # Tapered crescent profile: sharp tip at local_u=1, sleek tail at local_u=0
            width_fade = 1.0 - 0.55 * max(0.0, (t - 0.65) / 0.35)
            profile = np.sin(local_u * math.pi) ** 0.72 * (0.45 + 0.55 * local_u)
            thick = max_thick * width_fade * profile
            inner_r = outer_r - thick

            crescent = in_arc & (dist <= outer_r) & (dist >= inner_r) & (thick >= 0.8)
            if np.any(crescent):
                # Radial normalized depth: 0 at inner edge, 1 at outer razor edge
                rad_norm = np.clip((dist - inner_r) / np.maximum(1e-4, thick), 0.0, 1.0)

                # Base dark trailing shadow
                buf[crescent, :3] = tones.dark
                buf[crescent, 3] = 255

                # Mid trail body
                mid_mask = crescent & ((rad_norm >= 0.22) | (local_u >= 0.25))
                buf[mid_mask, :3] = tones.mid

                # Bright front slash body
                bright_mask = crescent & ((rad_norm >= 0.52) & (local_u >= 0.28))
                buf[bright_mask, :3] = tones.bright

                # Hot razor leading edge (1-2px along outer rim near head)
                hot_mask = crescent & (dist >= outer_r - max(1.3, size * 0.035)) & (local_u >= 0.45)
                buf[hot_mask, :3] = tones.hot

        # Trailing 1px pixel embers spawned as the blade passes ember_u
        for e in range(n_embers):
            spawn_t = (ember_u[e] ** 0.65) * 0.65
            age = t - spawn_t
            if 0.0 <= age <= ember_life[e]:
                et = age / ember_life[e]
                e_ang = start_ang + ember_u[e] * sweep - 0.08 * et
                e_r = outer_r + ember_r_off[e] + ember_drift[e] * et
                ex = int(round(cx + math.cos(e_ang) * e_r))
                ey = int(round(cy + math.sin(e_ang) * e_r))
                col = tones.hot if et < 0.28 else (tones.bright if et < 0.68 else tones.mid)
                _put_px(buf, ex, ey, col)

        frames.append(buf)
    return frames


# ---------------------------------------------------------------------------
# 4. Magic Nova
# ---------------------------------------------------------------------------


def _gen_magic_nova(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    icx, icy = int(round(cx)), int(round(cy))

    yy, xx = np.mgrid[0:size, 0:size]
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Orbiting motes
    n_motes = 10
    mote_angles = np.linspace(0.0, 2.0 * math.pi, n_motes, endpoint=False) + rng.uniform(-0.2, 0.2, n_motes)
    mote_r_scale = rng.uniform(0.75, 1.12, n_motes)
    mote_orbit_speed = rng.uniform(1.5, 2.4, n_motes)
    mote_fade = rng.uniform(0.72, 1.0, n_motes)

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        t = _progress(i, n_frames)
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        ease = 1.0 - (1.0 - t) ** 1.9
        ring_r = size * (0.09 + 0.35 * ease)

        # Crisp 2px expanding pixel ring (breaks into clean dashes near t=1.0)
        in_outer = (dist <= ring_r + 1.0) & (dist >= ring_r - 1.0)
        in_inner = (dist <= ring_r + 0.15) & (dist >= ring_r - 0.95)
        if t > 0.76:
            # Progressive deterministic dash breakup for clean binary-alpha fadeout
            dash_thresh = (t - 0.76) / 0.24
            dash_keep = np.sin(ang * 12.0 + t * 4.0) > (dash_thresh * 1.05 - 0.30)
            in_outer = in_outer & dash_keep
            in_inner = in_inner & dash_keep

        buf[in_outer, :3] = tones.mid if t < 0.72 else tones.dark
        buf[in_outer, 3] = 255
        buf[in_inner, :3] = tones.bright if t < 0.78 else tones.mid
        buf[in_inner, 3] = 255

        # Early central nova pulse
        if t < 0.42:
            pulse = 1.0 - t / 0.42
            p_rad = max(1, int(round(size * 0.11 * pulse)))
            _draw_diamond(buf, icx, icy, p_rad + 1, tones.bright)
            _draw_diamond(buf, icx, icy, p_rad, tones.hot)

        # 4 cardinal rune diamonds riding the expanding ring
        rune_env = math.sin(t * math.pi)
        rune_rad = int(round(max(1.0, size * 0.085) * rune_env))
        if rune_rad >= 1:
            for c_ang in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
                rx = int(round(cx + math.cos(c_ang) * ring_r))
                ry = int(round(cy + math.sin(c_ang) * ring_r))
                _draw_diamond(buf, rx, ry, rune_rad + 1, tones.dark)
                _draw_diamond(buf, rx, ry, rune_rad, tones.bright)
                if rune_rad >= 2:
                    _draw_diamond(buf, rx, ry, max(0, rune_rad - 2), tones.hot)
                else:
                    _put_px(buf, rx, ry, tones.hot)

        # Orbiting bright pixel motes
        for m in range(n_motes):
            if t <= mote_fade[m]:
                mt = t / mote_fade[m]
                m_ang = float(mote_angles[m] + t * mote_orbit_speed[m])
                m_r = ring_r * float(mote_r_scale[m])
                mx = int(round(cx + math.cos(m_ang) * m_r))
                my = int(round(cy + math.sin(m_ang) * m_r))
                col = tones.hot if mt < 0.45 else (tones.bright if mt < 0.8 else tones.mid)
                if mt < 0.55 and (m % 3 == 0):
                    _draw_plus(buf, mx, my, 1, tones.bright, center_rgb=tones.hot)
                else:
                    _put_px(buf, mx, my, col)

        frames.append(buf)
    return frames


# ---------------------------------------------------------------------------
# 5. Portal (Seamless Looping Vortex)
# ---------------------------------------------------------------------------


def _gen_portal(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    max_r = size * 0.44
    core_r_base = size * 0.14

    yy, xx = np.mgrid[0:size, 0:size]
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    r_norm = dist / max(1e-4, max_r)

    n_arms = 3
    twist = 6.2  # spiral tightness

    # Seeded periodic inward-drifting motes
    n_motes = 12
    mote_base_u = rng.uniform(0.0, 1.0, n_motes)
    mote_base_ang = rng.uniform(0.0, 2.0 * math.pi, n_motes)

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Strictly periodic phase in [0, 2*pi) for seamless loop
        loop_frac = i / max(1, n_frames)
        phase = 2.0 * math.pi * loop_frac
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        core_r = core_r_base * (1.0 + 0.08 * math.sin(phase))
        outer_wobble = max_r * (1.0 + 0.035 * np.sin(n_arms * ang + phase))

        in_vortex = (dist <= outer_wobble) & (dist >= core_r)
        spiral_val = np.sin(n_arms * ang - twist * r_norm + phase)

        # Outer dark rim + swirling arms
        rim_mask = in_vortex & (dist >= outer_wobble - max(1.5, size * 0.045))
        arm_dark = in_vortex & (spiral_val > -0.25)
        arm_mid = in_vortex & (spiral_val > 0.15)
        arm_bright = in_vortex & (spiral_val > 0.55)
        arm_hot = in_vortex & (spiral_val > 0.78) & (r_norm < 0.78)

        buf[rim_mask, :3] = tones.dark
        buf[rim_mask, 3] = 255
        buf[arm_dark, :3] = tones.dark
        buf[arm_dark, 3] = 255
        buf[arm_mid, :3] = tones.mid
        buf[arm_mid, 3] = 255
        buf[arm_bright, :3] = tones.bright
        buf[arm_bright, 3] = 255
        buf[arm_hot, :3] = tones.hot
        buf[arm_hot, 3] = 255

        # Crisp dark center core with rotating event-horizon glint
        core_mask = dist < core_r
        buf[core_mask, :3] = tones.outline
        buf[core_mask, 3] = 255

        glint_ring = (dist >= core_r - 0.6) & (dist <= core_r + 0.9) & (np.cos(ang - phase) > 0.35)
        buf[glint_ring, :3] = tones.bright
        buf[glint_ring, 3] = 255

        # Inward-drifting periodic pixel motes
        for m in range(n_motes):
            u = (float(mote_base_u[m]) + loop_frac) % 1.0
            m_r = max_r * (1.05 - 0.72 * u)
            m_ang = float(mote_base_ang[m]) + u * 2.4
            mx = int(round(cx + math.cos(m_ang) * m_r))
            my = int(round(cy + math.sin(m_ang) * m_r))
            col = tones.hot if u > 0.65 else (tones.bright if u > 0.25 else tones.mid)
            _put_px(buf, mx, my, col)

        frames.append(buf)
    return frames


# ---------------------------------------------------------------------------
# 6. Heal Aura
# ---------------------------------------------------------------------------


def _gen_heal_aura(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    cx = (size - 1) * 0.5
    ring_cy = size * 0.80
    ring_rx = size * 0.34
    ring_ry = max(2.0, size * 0.10)

    yy, xx = np.mgrid[0:size, 0:size]

    # Seeded rising 3x3 '+' crosses
    n_crosses = 6
    cross_x = cx + rng.uniform(-0.30, 0.30, n_crosses) * size
    cross_phase = np.linspace(0.0, 1.0, n_crosses, endpoint=False) + rng.uniform(-0.06, 0.06, n_crosses)
    cross_amp = rng.uniform(1.2, max(2.2, size * 0.06), n_crosses)
    cross_freq = rng.uniform(1.0, 1.8, n_crosses)

    # Seeded rising 1-2px sparkles
    n_sparkles = 12
    sp_x = cx + rng.uniform(-0.36, 0.36, n_sparkles) * size
    sp_phase = rng.uniform(0.0, 1.0, n_sparkles)
    sp_amp = rng.uniform(0.8, max(1.8, size * 0.05), n_sparkles)
    sp_size = rng.integers(1, 3, size=n_sparkles)

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        loop_frac = i / max(1, n_frames)
        phase = 2.0 * math.pi * loop_frac
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        # Soft bottom glow ring (flattened pixel ellipse with shimmering highlights)
        ex = (xx - cx) / max(1e-4, ring_rx)
        ey = (yy - ring_cy) / max(1e-4, ring_ry)
        ed = np.hypot(ex, ey)
        e_ang = np.arctan2(ey, ex)

        ring_outer = (ed >= 0.78) & (ed <= 1.15)
        ring_inner = (ed >= 0.86) & (ed <= 1.04)
        shimmer = np.sin(e_ang * 2.0 + phase) > 0.45

        buf[ring_outer, :3] = tones.dark
        buf[ring_outer, 3] = 255
        buf[ring_inner, :3] = tones.mid
        buf[ring_inner, 3] = 255
        buf[ring_inner & shimmer, :3] = tones.bright
        buf[ring_inner & (np.sin(e_ang * 2.0 + phase) > 0.85), :3] = tones.hot

        # Rising 1-2px sparkles
        y_bot = size * 0.78
        y_top = size * 0.10
        for s in range(n_sparkles):
            u = (float(sp_phase[s]) + loop_frac) % 1.0
            sy = int(round(y_bot - u * (y_bot - y_top)))
            sx = int(round(sp_x[s] + sp_amp[s] * math.sin(2.0 * math.pi * u + float(sp_phase[s]) * 6.0)))
            twinkle = (i + s) % 3
            if u > 0.88 or u < 0.06:
                col = tones.mid
            elif twinkle == 0:
                col = tones.hot
            else:
                col = tones.bright
            _put_px(buf, sx, sy, col)
            if sp_size[s] >= 2 and 0.15 < u < 0.75 and twinkle == 0:
                _put_px(buf, sx, sy - 1, tones.bright)

        # Rising 3x3 pixel '+' crosses
        for k in range(n_crosses):
            u = (float(cross_phase[k]) + loop_frac) % 1.0
            cy_k = int(round(y_bot - u * (y_bot - y_top)))
            cx_k = int(round(cross_x[k] + cross_amp[k] * math.sin(2.0 * math.pi * (u * cross_freq[k] + cross_phase[k]))))
            if u < 0.12 or u > 0.88:
                # Subtle materialization/fade as a 1px/3px core
                _draw_plus(buf, cx_k, cy_k, 1, tones.mid, center_rgb=tones.bright)
            else:
                _draw_plus(buf, cx_k, cy_k, 1, tones.bright, center_rgb=tones.hot)

        frames.append(buf)
    return frames


# ---------------------------------------------------------------------------
# 7. Lightning
# ---------------------------------------------------------------------------


def _midpoint_polyline(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rng: np.random.Generator,
    displacement: float,
    depth: int = 3,
) -> list[tuple[int, int]]:
    """Seeded midpoint displacement polyline for jagged pixel lightning."""
    pts: list[tuple[float, float]] = [(x0, y0), (x1, y1)]
    disp = displacement
    for _ in range(depth):
        next_pts: list[tuple[float, float]] = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            mx = 0.5 * (a[0] + b[0]) + float(rng.uniform(-disp, disp))
            my = 0.5 * (a[1] + b[1])
            next_pts.append((mx, my))
            next_pts.append(b)
        pts = next_pts
        disp *= 0.56
    return [(int(round(px)), int(round(py))) for px, py in pts]


def _gen_lightning(size: int, n_frames: int, tones: _ToneRamp, rng: np.random.Generator) -> list[np.ndarray]:
    start_x = (size - 1) * 0.5 + float(rng.uniform(-0.10, 0.10)) * size
    end_x = (size - 1) * 0.5 + float(rng.uniform(-0.10, 0.10)) * size
    ground_y = int(round(size * 0.86))

    # Base bolt skeleton
    base_bolt = _midpoint_polyline(start_x, 0.0, end_x, float(ground_y), rng, displacement=size * 0.16, depth=3)

    # Pre-generate 3 secondary branches
    branches: list[tuple[int, list[tuple[int, int]]]] = []
    for b_idx in range(3):
        anchor_idx = int(rng.integers(2, max(3, len(base_bolt) - 2)))
        ax, ay = base_bolt[anchor_idx]
        side = -1 if (b_idx % 2 == 0) else 1
        bx = ax + side * float(rng.uniform(0.14, 0.28)) * size
        by = min(float(ground_y - 1), ay + float(rng.uniform(0.18, 0.32)) * size)
        b_pts = _midpoint_polyline(float(ax), float(ay), bx, by, rng, displacement=size * 0.07, depth=2)
        branches.append((anchor_idx, b_pts))

    # Ground impact sparks
    n_gsparks = 8
    g_angles = rng.uniform(-math.pi * 0.92, -math.pi * 0.08, n_gsparks)
    g_speeds = rng.uniform(0.14, 0.30, n_gsparks) * size

    frames: list[np.ndarray] = []
    for i in range(n_frames):
        t = _progress(i, n_frames)
        buf = np.zeros((size, size, 4), dtype=np.uint8)

        # Jitter bolt slightly each frame so it crackles alive
        jitter_amp = max(1, int(round(size * 0.03)))
        bolt = [
            (
                int(np.clip(x + (0 if idx == 0 or idx == len(base_bolt) - 1 else rng.integers(-jitter_amp, jitter_amp + 1)), 1, size - 2)),
                y,
            )
            for idx, (x, y) in enumerate(base_bolt)
        ]

        if t < 0.14:
            # Frame 0: downward leader striking 65% down
            cutoff = max(2, int(round(len(bolt) * 0.65)))
            seg_pts = bolt[:cutoff]
            for a, b in zip(seg_pts[:-1], seg_pts[1:]):
                _draw_line(buf, a[0], a[1], b[0], b[1], tones.bright, thickness=2)
            _dilate_aura(buf, tones.mid)
            for a, b in zip(seg_pts[:-1], seg_pts[1:]):
                _draw_line(buf, a[0], a[1], b[0], b[1], tones.hot, thickness=1)
        elif t <= 0.66:
            # Peak strike: full 2-3px core + 1px mid-tone aura + branches + ground impact
            core_thick = 3 if t < 0.38 else 2
            for a, b in zip(bolt[:-1], bolt[1:]):
                _draw_line(buf, a[0], a[1], b[0], b[1], tones.bright, thickness=core_thick)
            for _, b_pts in branches:
                for a, b in zip(b_pts[:-1], b_pts[1:]):
                    _draw_line(buf, a[0], a[1], b[0], b[1], tones.bright, thickness=1)

            # 1px mid-tone aura around entire bolt & branches
            _dilate_aura(buf, tones.mid)

            # Re-stamp hot inner core
            for a, b in zip(bolt[:-1], bolt[1:]):
                _draw_line(buf, a[0], a[1], b[0], b[1], tones.hot, thickness=2 if t < 0.34 else 1)

            # Ground impact flash + upward sparks
            gx, gy = bolt[-1]
            flash_r = max(2, int(round(size * (0.11 if t < 0.38 else 0.07))))
            _draw_diamond(buf, gx, gy, flash_r + 1, tones.mid)
            _draw_diamond(buf, gx, gy, flash_r, tones.bright)
            _draw_diamond(buf, gx, gy, max(1, flash_r - 1), tones.hot)
            _draw_line(buf, gx - flash_r - 2, gy, gx + flash_r + 2, gy, tones.bright, thickness=1)

            gt = (t - 0.14) / 0.52
            for s in range(n_gsparks):
                dist = g_speeds[s] * (0.25 + 0.85 * gt)
                sx = int(round(gx + math.cos(g_angles[s]) * dist))
                sy = int(round(gy + math.sin(g_angles[s]) * dist + 0.06 * size * gt * gt))
                _put_px(buf, sx, sy, tones.hot if gt < 0.5 else tones.bright)
        else:
            # Flickering afterglow & dissipating ground sparks
            ft = (t - 0.66) / 0.34
            for seg_idx, (a, b) in enumerate(zip(bolt[:-1], bolt[1:])):
                if (seg_idx + i) % 2 == 0 or ft < 0.45:
                    col = tones.bright if ft < 0.45 else tones.mid
                    _draw_line(buf, a[0], a[1], b[0], b[1], col, thickness=1)
            if ft < 0.5:
                _dilate_aura(buf, tones.dark)

            gx, gy = bolt[-1]
            for s in range(n_gsparks):
                if ft < 0.85 or s % 2 == 0:
                    dist = g_speeds[s] * (1.05 + 0.35 * ft)
                    sx = int(round(gx + math.cos(g_angles[s]) * dist))
                    sy = int(round(gy + math.sin(g_angles[s]) * dist + 0.10 * size * ft))
                    _put_px(buf, sx, sy, tones.bright if ft < 0.4 else tones.mid)

        frames.append(buf)
    return frames


_GENERATORS: dict[str, Callable[[int, int, _ToneRamp, np.random.Generator], list[np.ndarray]]] = {
    "explosion": _gen_explosion,
    "hit_spark": _gen_hit_spark,
    "slash_arc": _gen_slash_arc,
    "magic_nova": _gen_magic_nova,
    "portal": _gen_portal,
    "heal_aura": _gen_heal_aura,
    "lightning": _gen_lightning,
}


def generate_vfx_frames(
    effect: str,
    size: int = 48,
    n_frames: int = 8,
    palette_name: str = "vampire_32",
    seed: int = 42,
) -> tuple[list[Image.Image], list[str], int]:
    """Generate a deterministic, strict-palette, binary-alpha pixel-art VFX sequence.

    Returns:
        (frames, palette_hex, default_duration_ms)
    """
    key = effect.strip().lower()
    if key not in _GENERATORS:
        raise ValueError(
            f"Unknown VFX effect '{effect}'. Valid presets: {', '.join(VFX_PRESETS)}"
        )
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")

    palette_rgb, palette_hex = load_palette(palette_name)
    order = np.argsort(srgb_to_oklab(palette_rgb)[:, 0], kind="stable")
    sorted_rgb = palette_rgb[order]
    sorted_hex = [palette_hex[int(idx)] for idx in order]

    tones = _build_tone_ramp(sorted_rgb)
    rng = np.random.default_rng(seed)

    arrays = _GENERATORS[key](size, n_frames, tones, rng)
    frames = [Image.fromarray(arr, mode="RGBA") for arr in arrays]
    return frames, sorted_hex, _DEFAULT_DURATIONS_MS[key]
