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


def detect_weapon_grip(weapon_rgba: np.ndarray) -> tuple[int, int]:
    """Automatically locate the weapon's handle/grip pivot `(gx, gy)` in the lower quarter of the prop.

    Measures the horizontal center of the opaque handle pixels at ~78% down the weapon's height
    so axes, swords, hammers, and staves snap naturally into a character's hand.
    """
    box = _bbox(weapon_rgba)
    if box is None:
        h, w = weapon_rgba.shape[:2]
        return w // 2, h // 2

    y0, y1, x0, x1 = box
    wh = max(1, y1 - y0 + 1)
    gy = y0 + int(round(wh * 0.78))
    band_y0 = max(y0, gy - 2)
    band_y1 = min(y1 + 1, gy + 3)
    band = weapon_rgba[band_y0:band_y1, :, 3] >= 128
    _, bxs = np.nonzero(band)
    if len(bxs) > 0:
        gx = int(round(float(np.median(bxs))))
    else:
        gx = (x0 + x1) // 2
    return gx, gy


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
            # Side Right: held clearly forward in front of torso & face
            hx = min(w - 1, bx1 + 2)
            sockets.append(HandSocket(frame=idx, x=hx, y=hand_y, z_order="front", flip_x=False))
        elif direction == "left":
            # Side Left: exact mirror of Side Right
            hx = max(0, bx0 - 2)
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
) -> tuple[list[Image.Image], list[Image.Image]]:
    """Composite a crisp pixel-art weapon onto every character frame at its hand socket.

    Uses strictly integer nearest-neighbor placement (0 deg / mirror — ZERO mixels).
    Optionally quantizes the weapon into `palette_rgb` so the combined sheet stays strictly indexed.
    Returns `(composited_frames, weapon_only_layer_frames)`.
    """
    base_weapon = weapon_img.convert("RGBA")
    if abs(weapon_scale - 1.0) > 1e-3:
        nw = max(4, int(round(base_weapon.width * weapon_scale)))
        nh = max(4, int(round(base_weapon.height * weapon_scale)))
        base_weapon = base_weapon.resize((nw, nh), Image.Resampling.NEAREST)

    w_arr = np.asarray(base_weapon, dtype=np.uint8)
    # Enforce binary alpha on weapon
    w_arr = w_arr.copy()
    w_arr[w_arr[..., 3] < 128] = 0
    w_arr[w_arr[..., 3] >= 128, 3] = 255
    if palette_rgb is not None and len(palette_rgb) > 0:
        w_arr = quantize_to_palette(w_arr, palette_rgb)
    base_weapon = Image.fromarray(w_arr, mode="RGBA")
    gx, gy = detect_weapon_grip(w_arr)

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
