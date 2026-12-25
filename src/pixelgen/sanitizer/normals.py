"""Pure-NumPy pixel-art tangent-space normal map generator (zero scipy dependency).

Combines an alpha-silhouette bevel cushion heightfield (vectorized multi-pass
chamfer distance transform) with Oklab perceptual lightness micro-relief Sobel
gradients to produce crisp dynamic-lighting normal maps for 2D/HD-2D engines
(Godot 4 CanvasTexture, Unity URP 2D, Unreal Engine 5 Paper2D/PaperZD).
"""

from __future__ import annotations

import math
import numpy as np
from PIL import Image

from pixelgen.sanitizer.color import srgb_to_oklab


def _chamfer_distance_to_edge(opaque: np.ndarray, max_radius: float) -> np.ndarray:
    """Compute approximate Euclidean distance (in pixels) from each opaque pixel to transparency.

    Uses a vectorized multi-pass 8-connected chamfer min-filter (pure NumPy, no scipy).
    Pads with edge values so 100%-opaque seamless tiles do not receive artificial border bevels.
    """
    h, w = opaque.shape
    if max_radius <= 0.0:
        return np.where(opaque, np.float32(1.0), np.float32(0.0))

    cap = np.float32(max_radius + 1.0)
    dist = np.where(opaque, cap, np.float32(0.0))
    n_iters = max(1, int(math.ceil(max_radius)))
    diag = np.float32(math.sqrt(2.0))
    one = np.float32(1.0)

    for _ in range(n_iters):
        p = np.pad(dist, 1, mode="edge")
        cand = np.minimum(dist, p[:-2, 1:-1] + one)
        cand = np.minimum(cand, p[2:, 1:-1] + one)
        cand = np.minimum(cand, p[1:-1, :-2] + one)
        cand = np.minimum(cand, p[1:-1, 2:] + one)
        cand = np.minimum(cand, p[:-2, :-2] + diag)
        cand = np.minimum(cand, p[:-2, 2:] + diag)
        cand = np.minimum(cand, p[2:, :-2] + diag)
        cand = np.minimum(cand, p[2:, 2:] + diag)
        dist = np.where(opaque, cand, np.float32(0.0))

    return dist


def _sobel_xy(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute finite-difference Sobel (gx, gy) gradients of a 2D float32 heightfield."""
    p = np.pad(field.astype(np.float32), 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * np.float32(0.125)
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * np.float32(0.125)
    return gx, gy


def _fill_border_lightness(lightness: np.ndarray, opaque: np.ndarray) -> np.ndarray:
    """Fill 1px transparent border around opaque pixels with neighbor-averaged lightness.

    Prevents artificial lightness cliffs at the alpha silhouette while preserving
    crisp micro-relief gradients inside the sprite.
    """
    l_masked = np.where(opaque, lightness, np.float32(0.0))
    m_f = opaque.astype(np.float32)

    lp = np.pad(l_masked, 1, mode="edge")
    mp = np.pad(m_f, 1, mode="edge")

    sum_l = (
        lp[:-2, :-2] + lp[:-2, 1:-1] + lp[:-2, 2:]
        + lp[1:-1, :-2] + lp[1:-1, 2:]
        + lp[2:, :-2] + lp[2:, 1:-1] + lp[2:, 2:]
    )
    cnt = (
        mp[:-2, :-2] + mp[:-2, 1:-1] + mp[:-2, 2:]
        + mp[1:-1, :-2] + mp[1:-1, 2:]
        + mp[2:, :-2] + mp[2:, 1:-1] + mp[2:, 2:]
    )
    filled = np.where(cnt > 0.0, sum_l / np.maximum(cnt, np.float32(1.0)), np.float32(0.0))
    return np.where(opaque, lightness, filled)


def generate_pixel_normal_map(
    rgba: np.ndarray,
    strength: float = 1.6,
    bevel_radius: float = 4.0,
) -> np.ndarray:
    """Generate a tangent-space RGBA normal map from a pixel-art RGBA array.

    - Pure NumPy implementation (no scipy required).
    - Combines a silhouette bevel cushion heightfield with Oklab lightness micro-relief.
    - Encodes flat neutral surfaces to RGB (128, 128, 255).
    - Preserves exact binary alpha: 255 where rgba[..., 3] >= 128, 0 where transparent.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected RGBA array of shape (H, W, 4), got {rgba.shape}")

    h, w = rgba.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 0] = 128
    out[..., 1] = 128
    out[..., 2] = 255

    opaque = rgba[..., 3] >= 128
    if not np.any(opaque):
        return out

    # 1. Bevel cushion heightfield from alpha silhouette distance
    if bevel_radius > 0.0:
        dist = _chamfer_distance_to_edge(opaque, max_radius=float(bevel_radius))
        t = np.clip(dist / np.float32(bevel_radius), np.float32(0.0), np.float32(1.0))
        bevel_h = np.where(opaque, np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - (np.float32(1.0) - t) ** 2)), np.float32(0.0))
        gx_b, gy_b = _sobel_xy(bevel_h)
    else:
        gx_b = np.zeros((h, w), dtype=np.float32)
        gy_b = np.zeros((h, w), dtype=np.float32)

    # 2. Micro-relief heightfield from Oklab perceptual lightness L
    lightness = srgb_to_oklab(rgba[..., :3])[..., 0]
    lightness_filled = _fill_border_lightness(lightness, opaque)
    gx_l, gy_l = _sobel_xy(lightness_filled)

    # 3. Combine bevel + micro-relief into unit tangent-space normals (OpenGL +Y up)
    s = np.float32(strength)
    nx = -(gx_b * np.float32(1.4) + gx_l) * s
    ny = (gy_b * np.float32(1.4) + gy_l) * s
    nz = np.ones((h, w), dtype=np.float32)

    inv_len = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    r = np.clip(np.round((nx * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)), 0, 255).astype(np.uint8)
    g = np.clip(np.round((ny * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)), 0, 255).astype(np.uint8)
    b = np.clip(np.round((nz * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)), 0, 255).astype(np.uint8)

    out[opaque, 0] = r[opaque]
    out[opaque, 1] = g[opaque]
    out[opaque, 2] = b[opaque]
    out[opaque, 3] = 255
    return out


def generate_normal_map_for_image(
    img: Image.Image,
    strength: float = 1.6,
    bevel_radius: float = 4.0,
) -> Image.Image:
    """Generate a tangent-space RGBA normal map PIL Image from a pixel-art sprite or sheet."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    normal_rgba = generate_pixel_normal_map(rgba, strength=strength, bevel_radius=bevel_radius)
    return Image.fromarray(normal_rgba, mode="RGBA")
