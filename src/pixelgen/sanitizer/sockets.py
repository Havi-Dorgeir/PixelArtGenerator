"""Modular weapon/equipment socket detector & zero-mixel 2D compositor.

Solves the fundamental AI multi-view weapon problem:
- Characters are generated UNARMED (clean 3D mesh, unobstructed side-walk legs).
- Weapons are generated as crisp standalone props (`weapon_prop`, 16-32px).
- This module detects per-frame hand sockets (`down`, `up`, `right`, `left`),
  detects the weapon's handle/grip pivot automatically, and composites the weapon
  onto the character with integer-only transforms (0 deg / 90 deg / mirror — ZERO mixels!)
  and proper front/back Z-ordering, exporting socket coordinates for game engines.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal
import numpy as np
from PIL import Image, ImageOps

from pixelgen.models import AnimationTag
from pixelgen.sanitizer.color import quantize_to_palette


@dataclass(frozen=True)
class HandSocket:
    """Per-frame hand attachment anchor in sprite-local integer pixel coordinates."""

    frame: int
    x: int
    y: int
    z_order: Literal["front", "back"] = "front"
    flip_x: bool = False
    rotate_90_cw: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _bbox(rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(rgba[..., 3] >= 128)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def _is_upside_down(rgba: np.ndarray) -> bool:
    """Detect whether a vertical weapon is upside-down (heavy axe/hammer/orb head at bottom, thin handle at top).

    Uses median row width and area in the top 30% vs bottom 30% so a narrow crossguard on an
    upright sword (which sits around 65-75% height) NEVER triggers a false 180-degree flip.
    """
    box = _bbox(rgba)
    if box is None:
        return False
    y0, y1, _, _ = box
    wh = max(1, y1 - y0 + 1)
    if wh < 8:
        return False
    mask = rgba[..., 3] >= 128
    band_h = max(2, int(round(wh * 0.30)))
    top_band = mask[y0 : y0 + band_h, :]
    bot_band = mask[y1 - band_h + 1 : y1 + 1, :]
    top_widths = np.sum(top_band, axis=1)
    bot_widths = np.sum(bot_band, axis=1)
    top_area = int(np.sum(top_widths))
    bot_area = int(np.sum(bot_widths))
    top_med_w = float(np.median(top_widths[top_widths > 0])) if np.any(top_widths > 0) else 0.0
    bot_med_w = float(np.median(bot_widths[bot_widths > 0])) if np.any(bot_widths > 0) else 0.0
    return bot_area > top_area * 1.45 and bot_med_w > top_med_w * 1.45


def straighten_weapon_raw(rgba: np.ndarray) -> np.ndarray:
    """High-res pre-downsample PCA auto-straightener for standalone weapon sprites.

    Runs on the full-resolution (e.g. 1024x1024) isolated foreground BEFORE downsampling
    to the target pixel grid, so diagonal/tilted AI weapons become dead-straight vertical
    with ZERO mixels and ZERO jagged rotation artifacts.
    """
    mask = rgba[..., 3] >= 128
    ys, xs = np.nonzero(mask)
    if len(ys) < 64:
        return rgba

    xc = xs.astype(np.float64) - float(xs.mean())
    yc = ys.astype(np.float64) - float(ys.mean())
    cov = np.cov(np.stack([xc, yc], axis=0))
    vals, vecs = np.linalg.eigh(cov)
    elongation = float(vals[1]) / max(1e-6, float(vals[0]))

    out = rgba
    if elongation >= 2.2:
        vx, vy = float(vecs[0, 1]), float(vecs[1, 1])
        if vy < 0:
            vx, vy = -vx, -vy
        tilt_deg = math.degrees(math.atan2(vx, vy))
        if 3.0 <= abs(tilt_deg) <= 87.0:
            # Rotate counter-clockwise by -tilt_deg to align principal axis to dead-vertical
            box = _bbox(rgba)
            if box is not None:
                y0, y1, x0, x1 = box
                crop = Image.fromarray(rgba[y0 : y1 + 1, x0 : x1 + 1], mode="RGBA")
                rotated = crop.rotate(-tilt_deg, resample=Image.Resampling.BICUBIC, expand=True)
                rot_arr = np.asarray(rotated, dtype=np.uint8).copy()
                rot_arr[rot_arr[..., 3] < 128] = 0
                rot_arr[rot_arr[..., 3] >= 128, 3] = 255
                # Center-pad onto a clean square canvas matching original size
                rh, rw = rot_arr.shape[:2]
                side = max(rgba.shape[0], rgba.shape[1], int(round(max(rw, rh) * 1.12)))
                canvas = np.zeros((side, side, 4), dtype=np.uint8)
                oy = (side - rh) // 2
                ox = (side - rw) // 2
                canvas[oy : oy + rh, ox : ox + rw] = rot_arr
                out = canvas

    if _is_upside_down(out):
        out = np.ascontiguousarray(out[::-1, ::-1, :])
    return out


def normalize_weapon_orientation(weapon_rgba: np.ndarray) -> np.ndarray:
    """Zero-mixel integer orientation normalizer for already-pixelized weapons.

    - Horizontal weapons (`w > h * 1.25`) are rotated 90 deg CW via exact integer `np.rot90`.
    - Upside-down weapons (heavy head at bottom, thin handle at top) are flipped 180 deg.
    """
    out = weapon_rgba.copy()
    box = _bbox(out)
    if box is None:
        return out
    y0, y1, x0, x1 = box
    wh = max(1, y1 - y0 + 1)
    ww = max(1, x1 - x0 + 1)
    if ww > wh * 1.25:
        out = np.ascontiguousarray(np.rot90(out, k=-1))
    if _is_upside_down(out):
        out = np.ascontiguousarray(out[::-1, ::-1, :])
    return out


def detect_weapon_grip(weapon_rgba: np.ndarray) -> tuple[int, int]:
    """Automatically locate the weapon's handle/grip pivot `(gx, gy)` in the lower handle zone.

    Scans rows across 62%..90% of the weapon's vertical span to find the narrowest contiguous
    handle neck (below crossguards, above pommels) with a gentle preference toward ~78% down,
    then snaps `gx` to the median opaque pixel on that exact handle row.
    """
    box = _bbox(weapon_rgba)
    if box is None:
        h, w = weapon_rgba.shape[:2]
        return w // 2, h // 2

    y0, y1, x0, x1 = box
    wh = max(1, y1 - y0 + 1)
    mask = weapon_rgba[..., 3] >= 128

    r_start = max(y0, y0 + int(round(wh * 0.62)))
    r_end = min(y1, y0 + int(round(wh * 0.90)))
    r_pref = y0 + wh * 0.78

    best_r = int(round(r_pref))
    best_score = float("inf")
    for r in range(r_start, r_end + 1):
        row_w = int(np.sum(mask[r]))
        if row_w <= 0:
            continue
        score = float(row_w) + 0.18 * abs(float(r) - r_pref)
        if score < best_score:
            best_score = score
            best_r = r

    gy = max(y0, min(y1, best_r))
    band_y0 = max(y0, gy - 1)
    band_y1 = min(y1 + 1, gy + 2)
    band = mask[band_y0:band_y1, :]
    _, bxs = np.nonzero(band)
    if len(bxs) > 0:
        gx = int(round(float(np.median(bxs))))
    else:
        gx = (x0 + x1) // 2
    return gx, gy


def prepare_weapon_sprite(
    weapon_img: Image.Image,
    *,
    char_height: int | None = None,
    palette_rgb: np.ndarray | None = None,
    weapon_scale: float = 1.0,
    auto_scale: bool = True,
) -> tuple[Image.Image, np.ndarray, tuple[int, int]]:
    """Normalize orientation, binarize alpha, optionally auto-scale to character height, and detect grip.

    Returns `(prepared_pil_image, prepared_rgba_array, (gx, gy))`.
    """
    w_arr = np.asarray(weapon_img.convert("RGBA"), dtype=np.uint8).copy()
    w_arr[w_arr[..., 3] < 128] = 0
    w_arr[w_arr[..., 3] >= 128, 3] = 255
    w_arr = normalize_weapon_orientation(w_arr)

    effective_scale = weapon_scale
    if auto_scale and abs(weapon_scale - 1.0) <= 1e-3 and char_height is not None and char_height >= 16:
        box = _bbox(w_arr)
        if box is not None:
            wh = max(1, box[1] - box[0] + 1)
            if wh < char_height * 0.42 or wh > char_height * 0.88:
                effective_scale = (char_height * 0.65) / float(wh)

    base_weapon = Image.fromarray(w_arr, mode="RGBA")
    if abs(effective_scale - 1.0) > 1e-3:
        nw = max(4, int(round(base_weapon.width * effective_scale)))
        nh = max(4, int(round(base_weapon.height * effective_scale)))
        base_weapon = base_weapon.resize((nw, nh), Image.Resampling.NEAREST)
        w_arr = np.asarray(base_weapon, dtype=np.uint8).copy()
        w_arr[w_arr[..., 3] < 128] = 0
        w_arr[w_arr[..., 3] >= 128, 3] = 255

    if palette_rgb is not None and len(palette_rgb) > 0:
        w_arr = quantize_to_palette(w_arr, palette_rgb)
    base_weapon = Image.fromarray(w_arr, mode="RGBA")
    gx, gy = detect_weapon_grip(w_arr)
    return base_weapon, w_arr, (gx, gy)


def _direction_for_frame(frame_idx: int, tags: list[AnimationTag]) -> str:
    """Resolve logical direction ('down', 'up', 'right', 'left', or diagonals) from animation tag names."""
    for tag in tags:
        if tag.from_frame <= frame_idx <= tag.to_frame:
            name = tag.name.lower()
            for diag in ("down_right", "down_left", "up_right", "up_left"):
                if diag in name:
                    return diag
            if "up" in name or "back" in name:
                return "up"
            if "left" in name:
                return "left"
            if "right" in name or "side" in name:
                return "right"
            return "down"
    return "down"


def detect_hand_sockets(
    frames: list[Image.Image],
    tags: list[AnimationTag],
) -> list[HandSocket]:
    """Deterministically compute per-frame hand socket coordinates from each sprite's anatomy."""
    sockets: list[HandSocket] = []
    for idx, frame in enumerate(frames):
        arr = np.asarray(frame.convert("RGBA"), dtype=np.uint8)
        h, w = arr.shape[:2]
        box = _bbox(arr)
        if box is None:
            sockets.append(HandSocket(frame=idx, x=w // 2, y=h // 2))
            continue

        y0, y1, x0, x1 = box
        sh = max(1, y1 - y0 + 1)
        direction = _direction_for_frame(idx, tags)

        # Measure torso horizontal span at lower-waist/hand level (~64% down from crown)
        # so the weapon head stays clear of chibi faces and helmets!
        hand_y = y0 + int(round(sh * 0.64))
        band = arr[max(y0, hand_y - 2) : min(y1 + 1, hand_y + 3), :, 3] >= 128
        _, bxs = np.nonzero(band)
        if len(bxs) > 0:
            bx0, bx1 = int(bxs.min()), int(bxs.max())
        else:
            bx0, bx1 = x0, x1

        if direction == "down":
            # Front view: character's right hand = viewer's left side (just outside torso so face stays clear)
            hx = max(0, bx0 - 1)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="front", flip_x=False))
        elif direction == "up":
            # Back view: character's right hand = viewer's right side (behind cloak/shoulder)
            hx = min(w - 1, bx1 + 1)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="back", flip_x=True))
        elif direction == "right":
            # Side Right: held clearly forward in front of torso & helmet visor
            side_pad = max(2, int(round(sh * 0.06)))
            hx = min(w - 1, bx1 + side_pad)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="front", flip_x=False))
        elif direction == "left":
            # Side Left: exact mirror of Side Right
            side_pad = max(2, int(round(sh * 0.06)))
            hx = max(0, bx0 - side_pad)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="front", flip_x=True))
        elif direction == "down_right":
            # 3/4 Front-Right: held slightly forward on the right side
            hx = min(w - 1, bx1 + 1)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="front", flip_x=False))
        elif direction == "down_left":
            # 3/4 Front-Left: exact mirror of Front-Right
            hx = max(0, bx0 - 1)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="front", flip_x=True))
        elif direction == "up_right":
            # 3/4 Back-Right: held behind shoulder on the right side
            hx = min(w - 1, bx1 + 1)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="back", flip_x=False))
        else:
            # 3/4 Back-Left: exact mirror of Back-Right
            hx = max(0, bx0 - 1)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="back", flip_x=True))

    return sockets


def composite_weapon_on_frames(
    char_frames: list[Image.Image],
    weapon_img: Image.Image,
    sockets: list[HandSocket],
    palette_rgb: np.ndarray | None = None,
    weapon_scale: float = 1.0,
    auto_scale: bool = True,
) -> tuple[list[Image.Image], list[Image.Image]]:
    """Composite a crisp pixel-art weapon onto every character frame at its hand socket.

    Uses strictly integer nearest-neighbor placement (0 deg / 90 deg / mirror — ZERO mixels).
    Automatically normalizes horizontal/upside-down weapons, proportionally scales mismatched
    weapon sizes when `weapon_scale == 1.0`, and optionally quantizes into `palette_rgb`.
    Returns `(composited_frames, weapon_only_layer_frames)`.
    """
    char_heights: list[int] = []
    for f in char_frames:
        b = _bbox(np.asarray(f.convert("RGBA"), dtype=np.uint8))
        if b is not None:
            char_heights.append(b[1] - b[0] + 1)
    med_char_h = int(round(float(np.median(char_heights)))) if char_heights else None

    base_weapon, _w_arr, (gx, gy) = prepare_weapon_sprite(
        weapon_img,
        char_height=med_char_h,
        palette_rgb=palette_rgb,
        weapon_scale=weapon_scale,
        auto_scale=auto_scale,
    )

    composited: list[Image.Image] = []
    weapon_layers: list[Image.Image] = []

    for frame, sock in zip(char_frames, sockets, strict=True):
        f_rgba = frame.convert("RGBA")
        cw, ch = f_rgba.size

        w_cur = base_weapon
        cur_gx, cur_gy = gx, gy
        if sock.flip_x:
            w_cur = ImageOps.mirror(w_cur)
            cur_gx = (w_cur.width - 1) - cur_gx

        paste_x = sock.x - cur_gx
        paste_y = sock.y - cur_gy

        w_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        w_layer.alpha_composite(w_cur, (paste_x, paste_y))
        weapon_layers.append(w_layer)

        out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        if sock.z_order == "back":
            out.alpha_composite(w_layer)
            out.alpha_composite(f_rgba)
        else:
            out.alpha_composite(f_rgba)
            out.alpha_composite(w_layer)
        composited.append(out)

    return composited, weapon_layers
