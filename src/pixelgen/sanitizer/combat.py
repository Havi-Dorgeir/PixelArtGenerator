"""Zero-mixel procedural 4-directional combat animations (`slash` & `cast`) driven by hand sockets.

Hard pixel-art invariants:
- Strictly integer 90-degree weapon transforms (ROTATE_90 / ROTATE_270 / mirror) — ZERO mixels.
- Binary alpha (0 or 255) on every frame and VFX smear/sparkle pixel.
- Palette-locked VFX: smear arcs and magic bursts sample strictly from the weapon's brightest
  actual pixels (no invented off-palette gradients).
"""

from __future__ import annotations

import math
from typing import Literal
import numpy as np
from PIL import Image, ImageOps

from pixelgen.models import AnimationTag
from pixelgen.sanitizer.color import quantize_to_palette, srgb_to_oklab
from pixelgen.sanitizer.sockets import HandSocket, detect_hand_sockets, detect_weapon_grip


def _shift_canvas(img: Image.Image, dx: int, dy: int) -> Image.Image:
    if dx == 0 and dy == 0:
        return img.copy()
    w, h = img.size
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.alpha_composite(img, (dx, dy))
    return out


def _pick_vfx_colors(weapon_arr: np.ndarray) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Extract (brightest_core_rgba, vibrant_accent_rgba) strictly from the weapon's own pixels."""
    opaque = weapon_arr[weapon_arr[..., 3] >= 128, :3]
    if len(opaque) == 0:
        return (255, 255, 255, 255), (200, 210, 225, 255)
    ok = srgb_to_oklab(opaque)
    bright_idx = int(np.argmax(ok[:, 0]))
    chroma = np.hypot(ok[:, 1], ok[:, 2])
    # Prefer a vibrant accent color if the weapon has one (ruby orb, venom blade, gold guard);
    # otherwise fall back to second-brightest steel tone.
    if float(chroma.max()) > 0.06:
        accent_idx = int(np.argmax(chroma + 0.35 * ok[:, 0]))
    else:
        order = np.argsort(ok[:, 0])
        accent_idx = int(order[max(0, int(len(order) * 0.72))])
    b = opaque[bright_idx]
    a = opaque[accent_idx]
    return (int(b[0]), int(b[1]), int(b[2]), 255), (int(a[0]), int(a[1]), int(a[2]), 255)


def _draw_pixel_arc(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    deg_start: float,
    deg_end: float,
    core_rgba: tuple[int, int, int, int],
    accent_rgba: tuple[int, int, int, int],
    thickness: int = 3,
) -> None:
    """Rasterize a crisp 16-bit integer-pixel tapered crescent smear arc with zero anti-aliasing."""
    h, w = canvas.shape[:2]
    steps = max(32, int(abs(deg_end - deg_start) * 2.0))
    for i in range(steps + 1):
        t = i / steps
        ang = math.radians(deg_start + (deg_end - deg_start) * t)
        # Taper smoothly from 1px at trailing tail (t=0) to full thickness at leading blade edge (t=1)
        if thickness >= 3:
            cur_thick = 3 if t >= 0.55 else (2 if t >= 0.22 else 1)
        elif thickness == 2:
            cur_thick = 2 if t >= 0.30 else 1
        else:
            cur_thick = 1
        for dr in range(cur_thick):
            r = radius - dr
            px = int(round(cx + math.cos(ang) * r))
            py = int(round(cy + math.sin(ang) * r))
            if 0 <= px < w and 0 <= py < h:
                # Outer leading edge = bright core, inner/trailing rim = vibrant accent (reads on light & dark BGs)
                is_core = (dr == 0 and t >= 0.40) or (dr == 1 and cur_thick >= 3 and t >= 0.72)
                canvas[py, px] = core_rgba if is_core else accent_rgba


def _draw_magic_burst(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    core_rgba: tuple[int, int, int, int],
    accent_rgba: tuple[int, int, int, int],
    expand_only: bool = False,
) -> None:
    """Rasterize a crisp pixel-art 4-point magic star + orbiting pixel embers around a staff tip."""
    h, w = canvas.shape[:2]

    def _put(x: int, y: int, col: tuple[int, int, int, int]) -> None:
        if 0 <= x < w and 0 <= y < h:
            canvas[y, x] = col

    if not expand_only:
        # Crisp 4-point pixel star with 3x3 glowing core
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                _put(cx + dx, cy + dy, core_rgba if abs(dx) + abs(dy) <= 1 else accent_rgba)
        for d in range(2, radius + 1):
            col = core_rgba if d <= max(2, radius // 2) else accent_rgba
            _put(cx + d, cy, col)
            _put(cx - d, cy, col)
            _put(cx, cy + d, col)
            _put(cx, cy - d, col)
        # Short diagonal rays
        diag_len = max(2, radius // 2)
        for d in range(1, diag_len + 1):
            col = core_rgba if d == 1 else accent_rgba
            _put(cx + d, cy + d, col)
            _put(cx - d, cy + d, col)
            _put(cx + d, cy - d, col)
            _put(cx - d, cy - d, col)
    else:
        # Expanding sparkle ring with 3x3 plus-shaped cardinal embers + diagonal motes
        for ang_deg in (0, 45, 90, 135, 180, 225, 270, 315):
            ang = math.radians(ang_deg)
            px = int(round(cx + math.cos(ang) * radius))
            py = int(round(cy + math.sin(ang) * radius))
            if ang_deg % 90 == 0:
                _put(px, py, core_rgba)
                _put(px + 1, py, accent_rgba)
                _put(px - 1, py, accent_rgba)
                _put(px, py + 1, accent_rgba)
                _put(px, py - 1, accent_rgba)
            else:
                _put(px, py, accent_rgba)


def _rotate_weapon_90(
    weapon_img: Image.Image,
    gx: int,
    gy: int,
    turns_cw: int,
) -> tuple[Image.Image, int, int]:
    """Rotate a weapon sprite by exact 90-degree clockwise multiples and transform its grip pivot."""
    turns = turns_cw % 4
    w, h = weapon_img.size
    if turns == 0:
        return weapon_img, gx, gy
    if turns == 1:  # 90 deg CW: (x, y) -> (h - 1 - y, x)
        return weapon_img.transpose(Image.Transpose.ROTATE_270), (h - 1) - gy, gx
    if turns == 2:  # 180 deg: (x, y) -> (w - 1 - x, h - 1 - y)
        return weapon_img.transpose(Image.Transpose.ROTATE_180), (w - 1) - gx, (h - 1) - gy
    # 270 deg CW (90 deg CCW): (x, y) -> (y, w - 1 - x)
    return weapon_img.transpose(Image.Transpose.ROTATE_90), gy, (w - 1) - gx


def animate_combat_4dir(
    base_views: dict[str, Image.Image],
    weapon_img: Image.Image,
    combat_style: Literal["slash", "cast"] = "slash",
    palette_rgb: np.ndarray | None = None,
    weapon_scale: float = 1.0,
    duration_ms: int = 90,
    start_frame: int = 0,
) -> tuple[list[Image.Image], list[AnimationTag]]:
    """Build 4-directional 4-frame combat animations (`attack_*` or `cast_*`, 16 frames total).

    `base_views` maps direction names ('down', 'up', 'right', 'left') to neutral unarmed sprites.
    """
    base_w = weapon_img.convert("RGBA")
    if abs(weapon_scale - 1.0) > 1e-3:
        nw = max(4, int(round(base_w.width * weapon_scale)))
        nh = max(4, int(round(base_w.height * weapon_scale)))
        base_w = base_w.resize((nw, nh), Image.Resampling.NEAREST)

    w_arr = np.asarray(base_w, dtype=np.uint8).copy()
    w_arr[w_arr[..., 3] < 128] = 0
    w_arr[w_arr[..., 3] >= 128, 3] = 255
    if palette_rgb is not None and len(palette_rgb) > 0:
        w_arr = quantize_to_palette(w_arr, palette_rgb)
    base_w = Image.fromarray(w_arr, mode="RGBA")
    gx, gy = detect_weapon_grip(w_arr)
    core_rgba, accent_rgba = _pick_vfx_colors(w_arr)

    # Distance from grip to weapon tip (for smear arc radius & magic burst center)
    w_ys = np.nonzero(w_arr[..., 3] >= 128)[0]
    blade_len = max(6, gy - int(w_ys.min())) if len(w_ys) > 0 else max(6, base_w.height // 2)

    dir_order = ("down", "up", "right", "left", "down_right", "down_left", "up_right", "up_left")
    present_dirs = [d for d in dir_order if d in base_views]
    tag_prefix = "cast" if combat_style == "cast" else "attack"

    all_frames: list[Image.Image] = []
    tags: list[AnimationTag] = []

    for d_name in present_dirs:
        char_img = base_views[d_name].convert("RGBA")
        cw, ch = char_img.size
        sock_tag = [AnimationTag(name=f"walk_{d_name}", from_frame=0, to_frame=0, duration_ms=150)]
        base_sock: HandSocket = detect_hand_sockets([char_img], sock_tag)[0]

        from_f = start_frame + len(all_frames)
        for f_idx in range(4):
            # 0 = windup, 1 = active strike/cast, 2 = follow-through, 3 = recovery
            body_dx, body_dy = 0, 0
            w_dx, w_dy = 0, 0
            turns_cw = 0
            flip_w = base_sock.flip_x
            z_order = base_sock.z_order

            if combat_style == "slash":
                if d_name in ("right", "down_right", "up_right"):
                    y_bias = 1 if d_name == "down_right" else (-1 if d_name == "up_right" else 0)
                    if f_idx == 0:
                        body_dx, body_dy, w_dx, w_dy = -1, -y_bias, -2, -3
                    elif f_idx == 1:
                        body_dx, body_dy, w_dx, w_dy, turns_cw = 2, y_bias, 4, 1 + y_bias, 1
                    elif f_idx == 2:
                        body_dx, body_dy, w_dx, w_dy, turns_cw = 1, y_bias, 3, 3 + y_bias, 1
                elif d_name in ("left", "down_left", "up_left"):
                    y_bias = 1 if d_name == "down_left" else (-1 if d_name == "up_left" else 0)
                    if f_idx == 0:
                        body_dx, body_dy, w_dx, w_dy = 1, -y_bias, 2, -3
                    elif f_idx == 1:
                        body_dx, body_dy, w_dx, w_dy, turns_cw = -2, y_bias, -4, 1 + y_bias, 3
                    elif f_idx == 2:
                        body_dx, body_dy, w_dx, w_dy, turns_cw = -1, y_bias, -3, 3 + y_bias, 3
                elif d_name == "down":
                    if f_idx == 0:
                        body_dy, w_dx, w_dy = -1, -2, -3
                    elif f_idx == 1:
                        body_dy, w_dx, w_dy, turns_cw = 2, 4, 4, 2  # downward sweep across front!
                    elif f_idx == 2:
                        body_dy, w_dx, w_dy, turns_cw = 1, 6, 3, 1
                else:  # up
                    if f_idx == 0:
                        body_dy, w_dx, w_dy = 1, 2, -2
                    elif f_idx == 1:
                        body_dy, w_dx, w_dy, turns_cw = -2, -2, -5, 0  # overhead thrust up!
                    elif f_idx == 2:
                        body_dy, w_dx, w_dy, turns_cw = -1, 1, -3, 1
            else:  # cast (staff / scepter)
                lift_peak = max(5, ch // 14)
                lift_mid = max(3, lift_peak // 2)
                if f_idx == 0:
                    body_dy, w_dy = 1, -2
                elif f_idx == 1:
                    body_dy, w_dy = -1, -lift_peak
                    if "right" in d_name:
                        w_dx = 2
                    elif "left" in d_name:
                        w_dx = -2
                elif f_idx == 2:
                    w_dy = -lift_mid
                    if "right" in d_name:
                        w_dx = 1
                    elif "left" in d_name:
                        w_dx = -1

            w_cur = ImageOps.mirror(base_w) if flip_w else base_w
            cur_gx = (base_w.width - 1 - gx) if flip_w else gx
            cur_gy = gy
            w_rot, rot_gx, rot_gy = _rotate_weapon_90(w_cur, cur_gx, cur_gy, turns_cw)

            sx = base_sock.x + body_dx + w_dx
            sy = base_sock.y + body_dy + w_dy

            char_shifted = _shift_canvas(char_img, body_dx, body_dy)
            w_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            w_layer.alpha_composite(w_rot, (sx - rot_gx, sy - rot_gy))

            # VFX layer (strictly on integer grid, using weapon's own palette colors!)
            vfx_arr = np.zeros((ch, cw, 4), dtype=np.uint8)
            arc_r = max(6, min(blade_len, int(cw * 0.27)))
            if combat_style == "slash" and f_idx in (1, 2):
                thick = 3 if f_idx == 1 else 2
                if d_name == "right":
                    _draw_pixel_arc(vfx_arr, sx, sy, arc_r, -85.0, 15.0, core_rgba, accent_rgba, thickness=thick)
                elif d_name == "left":
                    _draw_pixel_arc(vfx_arr, sx, sy, arc_r, 165.0, 265.0, core_rgba, accent_rgba, thickness=thick)
                elif d_name == "down_right":
                    cy_dr = min(sy, ch - 3 - arc_r)
                    _draw_pixel_arc(vfx_arr, sx, cy_dr, arc_r, -35.0, 75.0, core_rgba, accent_rgba, thickness=thick)
                elif d_name == "down_left":
                    cy_dl = min(sy, ch - 3 - arc_r)
                    _draw_pixel_arc(vfx_arr, sx, cy_dl, arc_r, 105.0, 215.0, core_rgba, accent_rgba, thickness=thick)
                elif d_name == "up_right":
                    cy_ur = max(arc_r + 2, sy - 2)
                    _draw_pixel_arc(vfx_arr, sx, cy_ur, arc_r, -115.0, -5.0, core_rgba, accent_rgba, thickness=thick)
                elif d_name == "up_left":
                    cy_ul = max(arc_r + 2, sy - 2)
                    _draw_pixel_arc(vfx_arr, sx, cy_ul, arc_r, 185.0, 295.0, core_rgba, accent_rgba, thickness=thick)
                elif d_name == "down":
                    cy_down = min(sy - 2, ch - 3 - arc_r)
                    _draw_pixel_arc(vfx_arr, cw // 2, cy_down, arc_r, 20.0, 160.0, core_rgba, accent_rgba, thickness=thick)
                else:
                    cy_up = max(arc_r + 2, sy - 2)
                    _draw_pixel_arc(vfx_arr, cw // 2, cy_up, arc_r, 200.0, 340.0, core_rgba, accent_rgba, thickness=thick)
            elif combat_style == "cast" and f_idx in (1, 2):
                tip_x = sx
                tip_y = max(3, sy - blade_len + 1)
                if f_idx == 1:
                    _draw_magic_burst(vfx_arr, tip_x, tip_y, max(5, ch // 11), core_rgba, accent_rgba, expand_only=False)
                else:
                    _draw_magic_burst(vfx_arr, tip_x, tip_y, max(7, ch // 8), core_rgba, accent_rgba, expand_only=True)

            vfx_img = Image.fromarray(vfx_arr, mode="RGBA")
            frame_out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            if z_order == "back" and not (combat_style == "slash" and f_idx == 1):
                frame_out.alpha_composite(w_layer)
                frame_out.alpha_composite(char_shifted)
                frame_out.alpha_composite(vfx_img)
            else:
                frame_out.alpha_composite(char_shifted)
                frame_out.alpha_composite(w_layer)
                frame_out.alpha_composite(vfx_img)
            all_frames.append(frame_out)

        tags.append(
            AnimationTag(
                name=f"{tag_prefix}_{d_name}",
                from_frame=from_f,
                to_frame=start_frame + len(all_frames) - 1,
                duration_ms=duration_ms,
            )
        )

    return all_frames, tags
