"""Deterministic 2D side-view / platformer pixel-art kinematic animator (0-GPU).

Operates on pristine, grid-snapped RGBA sprites facing RIGHT and produces crisp integer-pixel
platformer animation cycles (idle, run, jump, fall, crouch, attack, hit, death) that strictly
preserve canvas dimensions, binary alpha {0, 255}, and 100% palette membership (zero off-palette
or interpolated pixels).
"""

from __future__ import annotations

from collections import deque
import numpy as np
from PIL import Image

from pixelgen.models import AnimationTag
from pixelgen.sanitizer.animator import (
    _darken_within_palette,
    _shift_region,
    animate_death,
    animate_hit,
)
from pixelgen.sanitizer.color import srgb_to_oklab

SIDESCROLLER_ANIMS: tuple[str, ...] = (
    "idle",
    "run",
    "jump",
    "fall",
    "crouch",
    "attack",
    "hit",
    "death",
)

_DEFAULT_DURATIONS_MS: dict[str, int] = {
    "idle": 180,
    "run": 95,
    "jump": 90,
    "fall": 110,
    "crouch": 160,
    "attack": 75,
    "hit": 85,
    "death": 120,
}


def _binarize_rgba(base_sprite: Image.Image) -> np.ndarray:
    """Convert to RGBA uint8 with strictly binary alpha {0, 255} and zeroed transparent RGB."""
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    fg = arr[..., 3] >= 128
    clean = np.zeros_like(arr)
    clean[fg, :3] = arr[fg, :3]
    clean[fg, 3] = 255
    return clean


def _tight_bounds(clean: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return inclusive (y0, y1, x0, x1) of opaque pixels, or None if empty."""
    fg = clean[..., 3] >= 128
    if not np.any(fg):
        return None
    ys, xs = np.nonzero(fg)
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def _empty_frames(clean: np.ndarray, n_frames: int) -> list[Image.Image]:
    """Return n_frames copies of a clean empty/static canvas."""
    return [Image.fromarray(clean.copy(), mode="RGBA") for _ in range(max(1, n_frames))]


def _segment_side_legs(
    clean: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    leg_ratio: float = 0.26,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Segment lower leg corridor + connected boot toes and hip-overlapped upper body.

    Returns (leg_mask, upper_mask, leg_split_y, head_w).
    """
    h, w = clean.shape[:2]
    spr_h = y1 - y0 + 1
    leg_split_y = y1 - max(2, int(round(spr_h * leg_ratio))) + 1
    leg_split_y = max(y0 + 1, min(y1, leg_split_y))

    fg = clean[..., 3] >= 128
    yy, xx = np.indices((h, w))

    # Anchor leg corridor under the head/helmet vertical axis (top 35%) so hanging weapons
    # or trailing capes at ankle height never detach and animate as legs.
    head_y1 = y0 + max(2, int(round(spr_h * 0.35)))
    head_mask = fg & (yy >= y0) & (yy <= head_y1)
    if np.any(head_mask):
        hxs = xx[head_mask]
        hx0, hx1 = int(hxs.min()), int(hxs.max())
        head_w = max(4, hx1 - hx0 + 1)
        leg_corridor = (xx >= hx0 - 1) & (xx <= hx1 + 1)
    else:
        head_w = max(4, x1 - x0 + 1)
        leg_corridor = np.ones((h, w), dtype=bool)

    raw_lower = fg & (yy >= leg_split_y)
    leg_mask = raw_lower & leg_corridor
    if not np.any(leg_mask):
        leg_mask = raw_lower

    # Flood-fill connected boot toes in bottom 45% of leg span so wide-stance boots stay intact.
    boot_zone_y = leg_split_y + int(round((y1 - leg_split_y) * 0.55))
    foot_cand = raw_lower & (yy >= boot_zone_y)
    q: deque[tuple[int, int]] = deque(zip(*np.nonzero(leg_mask & foot_cand)))
    while q:
        cy, cx = q.popleft()
        for ny in range(max(boot_zone_y, cy - 1), min(h, cy + 2)):
            for nx in range(max(0, cx - 1), min(w, cx + 2)):
                if foot_cand[ny, nx] and not leg_mask[ny, nx]:
                    leg_mask[ny, nx] = True
                    q.append((ny, nx))

    hip_overlap = min(2, max(1, (y1 - leg_split_y + 1) // 4))
    upper_mask = (fg & ~leg_mask) | (fg & (yy >= leg_split_y) & (yy < leg_split_y + hip_overlap))
    return leg_mask, upper_mask, leg_split_y, head_w


def animate_side_idle(base_sprite: Image.Image, n_frames: int = 4) -> list[Image.Image]:
    """4-frame breathing loop: bottom 25% grounded & frozen; upper 75% bobs [0, 0, +1, 0] px."""
    clean = _binarize_rgba(base_sprite)
    bounds = _tight_bounds(clean)
    if bounds is None:
        return _empty_frames(clean, n_frames)

    y0, y1, _x0, _x1 = bounds
    spr_h = y1 - y0 + 1
    h, w = clean.shape[:2]
    fg = clean[..., 3] >= 128
    yy, _xx = np.indices((h, w))

    # Bottom 25% (feet/legs) stays 100% grounded and pixel-identical across every frame.
    split_y = y1 - max(2, int(round(spr_h * 0.25))) + 1
    split_y = max(y0 + 1, min(y1, split_y))
    lower_mask = fg & (yy >= split_y)
    upper_mask = fg & (yy < split_y)

    pattern = (0, 0, 1, 0)
    frames: list[Image.Image] = []
    for i in range(max(1, n_frames)):
        dy = pattern[i % len(pattern)]
        if dy == 0:
            frames.append(Image.fromarray(clean.copy(), mode="RGBA"))
            continue

        canvas = np.zeros_like(clean)
        canvas[lower_mask] = clean[lower_mask]
        u_rgba, u_m = _shift_region(clean, upper_mask, dy=dy, dx=0)
        canvas[u_m] = u_rgba[u_m]
        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_side_run(
    base_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Snappy 6-frame platformer run cycle facing RIGHT with forward lean, stride, and bob."""
    clean = _binarize_rgba(base_sprite)
    bounds = _tight_bounds(clean)
    if bounds is None:
        return _empty_frames(clean, n_frames)

    y0, y1, x0, x1 = bounds
    spr_h = y1 - y0 + 1
    h, w = clean.shape[:2]
    fg = clean[..., 3] >= 128
    yy, xx = np.indices((h, w))

    leg_mask, upper_mask, leg_split_y, head_w = _segment_side_legs(clean, y0, y1, x0, x1, leg_ratio=0.26)
    if not np.any(leg_mask):
        return _empty_frames(clean, n_frames)

    pal = (
        palette_rgb
        if (palette_rgb is not None and len(palette_rgb) > 0)
        else np.unique(clean[fg, :3], axis=0)
    )
    far_leg_src = _darken_within_palette(clean, pal, lightness_delta=0.10)

    leg_xs = xx[leg_mask]
    leg_x0, leg_x1 = int(leg_xs.min()), int(leg_xs.max())
    leg_w = leg_x1 - leg_x0 + 1
    eff_stride = 1 if leg_w <= 10 else max(2, min(4, int(round(spr_h * 0.055))))
    step_lift = max(1, min(3, int(round(spr_h * 0.035))))

    if leg_w >= max(8, int(round(head_w * 0.60))):
        split_x = (leg_x0 + leg_x1) // 2
        left_leg_mask = leg_mask & (xx <= split_x + 1)
        right_leg_mask = leg_mask & (xx >= split_x)
    else:
        left_leg_mask = leg_mask
        right_leg_mask = leg_mask

    # Forward torso lean (+1px X shear on upper half of sprite, hip stays anchored at dx=0).
    lean_y = y0 + max(1, int(round(spr_h * 0.50)))
    upper_lean_mask = upper_mask & (yy < lean_y)
    upper_hip_mask = upper_mask & (yy >= lean_y)

    # 6-frame run cadence: Contact -> Push -> Flight -> Contact -> Push -> Flight.
    bob_pattern = (0, -1, -2, 0, -1, -2)
    stride_pattern = (1.0, 0.5, -0.5, -1.0, -0.5, 0.5)
    leg_span_y = max(1, y1 - leg_split_y)

    frames: list[Image.Image] = []
    for i in range(max(1, n_frames)):
        bob = bob_pattern[i % len(bob_pattern)]
        s = stride_pattern[i % len(stride_pattern)]

        r_dy = bob - int(round(max(0.0, s) * step_lift))
        l_dy = bob - int(round(max(0.0, -s) * step_lift))

        canvas = np.zeros_like(clean)
        l_src = far_leg_src if s > 0 else clean
        r_src = clean if s > 0 else far_leg_src

        def _render_run_leg(
            src: np.ndarray, mask: np.ndarray, sign: float, dy_foot: int, is_leading: bool
        ) -> None:
            for y in range(leg_split_y, y1 + 1):
                if y >= h:
                    break
                row_xs = np.nonzero(mask[y])[0]
                if len(row_xs) == 0:
                    continue
                t = (y - leg_split_y) / leg_span_y
                if eff_stride == 1:
                    thresh = 0.50 if is_leading else 0.78
                    dx = int(round(sign * (1.0 if s > 0 else -1.0))) if t >= thresh else 0
                else:
                    dx = int(round(sign * s * eff_stride * t))
                if t >= 0.45:
                    lift_t = (t - 0.45) / 0.55
                    dy = int(round(bob + (dy_foot - bob) * lift_t))
                else:
                    dy = bob
                ny = y + dy
                if not (0 <= ny < h):
                    continue
                for x in row_xs:
                    nx = int(x) + dx
                    if 0 <= nx < w:
                        canvas[ny, nx] = src[y, x]

        if s > 0:
            _render_run_leg(l_src, left_leg_mask, sign=-1.0, dy_foot=l_dy, is_leading=False)
            _render_run_leg(r_src, right_leg_mask, sign=1.0, dy_foot=r_dy, is_leading=True)
        else:
            _render_run_leg(r_src, right_leg_mask, sign=1.0, dy_foot=r_dy, is_leading=False)
            _render_run_leg(l_src, left_leg_mask, sign=-1.0, dy_foot=l_dy, is_leading=True)

        # Draw anchored hip/waist first, then forward-leaning upper torso (+1px X) on top.
        uh_rgba, uh_m = _shift_region(clean, upper_hip_mask, dy=bob, dx=0)
        canvas[uh_m] = uh_rgba[uh_m]
        ul_rgba, ul_m = _shift_region(clean, upper_lean_mask, dy=bob, dx=1)
        canvas[ul_m] = ul_rgba[ul_m]

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_side_jump(base_sprite: Image.Image, n_frames: int = 3) -> list[Image.Image]:
    """3-frame jump takeoff: anticipation crouch (+1px), upward launch (-2px), tucked apex (-3px)."""
    clean = _binarize_rgba(base_sprite)
    bounds = _tight_bounds(clean)
    if bounds is None:
        return _empty_frames(clean, n_frames)

    y0, y1, _x0, _x1 = bounds
    spr_h = y1 - y0 + 1
    h, w = clean.shape[:2]
    fg = clean[..., 3] >= 128
    yy, _xx = np.indices((h, w))

    leg_split_y = y1 - max(2, int(round(spr_h * 0.25))) + 1
    leg_split_y = max(y0 + 1, min(y1, leg_split_y))
    lower_mask = fg & (yy >= leg_split_y)
    upper_mask = fg & (yy < leg_split_y)
    hip_row_mask = fg & (yy == leg_split_y)

    frames: list[Image.Image] = []
    count = max(1, n_frames)
    for i in range(count):
        k = i if count == 3 else (int(round(i * 3 / count)) % 3)
        canvas = np.zeros_like(clean)

        if k == 0:
            # Frame 0: anticipation crouch/squash (+1px down on upper body, feet grounded).
            canvas[lower_mask] = clean[lower_mask]
            u_rgba, u_m = _shift_region(clean, upper_mask, dy=1, dx=0)
            canvas[u_m] = u_rgba[u_m]
        elif k == 1:
            # Frame 1: upward launch stretch (-2px up on upper body, -1px on lower legs, bridged seam).
            l_rgba, l_m = _shift_region(clean, lower_mask, dy=-1, dx=0)
            canvas[l_m] = l_rgba[l_m]
            # Fill 1px stretch bridge at hip row so torso and legs stay 100% connected.
            b_rgba, b_m = _shift_region(clean, hip_row_mask, dy=-2, dx=0)
            canvas[b_m] = b_rgba[b_m]
            u_rgba, u_m = _shift_region(clean, upper_mask, dy=-2, dx=0)
            canvas[u_m] = u_rgba[u_m]
        else:
            # Frame 2: tucked airborne apex (-3px up, lower legs tucked +1px closer to torso = -4px).
            l_rgba, l_m = _shift_region(clean, lower_mask, dy=-4, dx=0)
            canvas[l_m] = l_rgba[l_m]
            u_rgba, u_m = _shift_region(clean, upper_mask, dy=-3, dx=0)
            canvas[u_m] = u_rgba[u_m]

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_side_fall(base_sprite: Image.Image, n_frames: int = 2) -> list[Image.Image]:
    """2-frame falling descent: alternating upward cloak/upper-edge billow while legs extend down."""
    clean = _binarize_rgba(base_sprite)
    bounds = _tight_bounds(clean)
    if bounds is None:
        return _empty_frames(clean, n_frames)

    y0, y1, x0, x1 = bounds
    spr_h = y1 - y0 + 1
    h, w = clean.shape[:2]
    fg = clean[..., 3] >= 128
    yy, xx = np.indices((h, w))

    leg_split_y = y1 - max(2, int(round(spr_h * 0.25))) + 1
    leg_split_y = max(y0 + 1, min(y1, leg_split_y))
    billow_y = y0 + max(2, int(round(spr_h * 0.35)))
    billow_y = min(leg_split_y - 1, billow_y) if leg_split_y > y0 + 1 else y0

    cx = (x0 + x1) // 2
    lower_mask = fg & (yy >= leg_split_y)
    # Upper edge + trailing rear cloak/hair behind center x billow upward in the falling air.
    billow_mask = fg & (yy < leg_split_y) & ((yy <= billow_y) | (xx < cx))
    mid_mask = fg & (yy < leg_split_y) & ~billow_mask
    hip_row_mask = fg & (yy == leg_split_y)

    leg_drop = 1 if y1 + 1 < h else 0

    frames: list[Image.Image] = []
    for i in range(max(1, n_frames)):
        billow_dy = -1 if (i % 2 == 0) else 0
        canvas = np.zeros_like(clean)

        # Extended legs downward cleanly (+1px if footroom permits, bridged at hip seam).
        l_rgba, l_m = _shift_region(clean, lower_mask, dy=leg_drop, dx=0)
        canvas[l_m] = l_rgba[l_m]
        if leg_drop > 0:
            canvas[hip_row_mask] = clean[hip_row_mask]

        # Mid-body stays anchored at dy=0.
        canvas[mid_mask] = clean[mid_mask]

        # Billowing upper/trailing edge lifts dy=-1 on alternating frames, bridging seam below.
        if billow_dy != 0:
            canvas[billow_mask] = clean[billow_mask]
            b_rgba, b_m = _shift_region(clean, billow_mask, dy=billow_dy, dx=0)
            canvas[b_m] = b_rgba[b_m]
        else:
            canvas[billow_mask] = clean[billow_mask]

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_side_crouch(base_sprite: Image.Image, n_frames: int = 2) -> list[Image.Image]:
    """2-frame crouch anchored strictly to bottom baseline y1 (~78% height, +1px width, breath)."""
    clean = _binarize_rgba(base_sprite)
    bounds = _tight_bounds(clean)
    if bounds is None:
        return _empty_frames(clean, n_frames)

    y0, y1, x0, x1 = bounds
    y1_excl = y1 + 1
    x1_excl = x1 + 1
    spr_h = y1_excl - y0
    spr_w = x1_excl - x0
    h, w = clean.shape[:2]

    crop_img = Image.fromarray(clean[y0:y1_excl, x0:x1_excl], mode="RGBA")
    base_h = max(2, int(round(spr_h * 0.78)))
    base_w = max(1, min(w, spr_w + 1))

    frames: list[Image.Image] = []
    for i in range(max(1, n_frames)):
        # Subtle breathing on frame 1 (1px deeper squash while remaining strictly bottom-anchored).
        target_h = max(2, base_h - 1) if (i % 2 == 1 and base_h > 3) else base_h
        resized = np.asarray(
            crop_img.resize((base_w, target_h), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

        # Anchor bottom baseline strictly to y1_excl (inclusive row y1).
        dst_y1 = min(h, y1_excl)
        dst_y0 = max(0, dst_y1 - target_h)
        actual_h = dst_y1 - dst_y0
        dst_x0 = max(0, min(w - base_w, (x0 + x1_excl - base_w) // 2))
        dst_x1 = dst_x0 + base_w

        canvas = np.zeros_like(clean)
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = resized[target_h - actual_h :, :base_w]
        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_side_attack(
    base_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    n_frames: int = 4,
) -> list[Image.Image]:
    """4-frame side melee lunge facing RIGHT: windup (-2px), lunge (+3px) + slash, follow (+2px), recover."""
    del palette_rgb  # Slash colors are sampled strictly from pixels already in base_sprite.
    clean = _binarize_rgba(base_sprite)
    bounds = _tight_bounds(clean)
    if bounds is None:
        return _empty_frames(clean, n_frames)

    y0, y1, x0, x1 = bounds
    spr_h = y1 - y0 + 1
    spr_w = x1 - x0 + 1
    h, w = clean.shape[:2]
    fg = clean[..., 3] >= 128

    # Sample brightest and midtone opaque pixels strictly from base_sprite.
    sprite_rgb = np.unique(clean[fg, :3], axis=0)
    ok_l = srgb_to_oklab(sprite_rgb)[:, 0]
    order = np.argsort(ok_l)
    bright_rgb = sprite_rgb[int(order[-1])]
    mid_rgb = sprite_rgb[int(order[max(0, int(len(order) * 0.60))])]
    bright_rgba = np.array([int(bright_rgb[0]), int(bright_rgb[1]), int(bright_rgb[2]), 255], dtype=np.uint8)
    mid_rgba = np.array([int(mid_rgb[0]), int(mid_rgb[1]), int(mid_rgb[2]), 255], dtype=np.uint8)

    arc_cy = y0 + int(round(spr_h * 0.48))
    arc_half_h = max(2, min(6, int(round(spr_h * 0.16))))
    arc_len = max(4, min(10, int(round(spr_w * 0.40))))
    # Place slash arc right in front of the lunging character (clamped inside canvas width).
    arc_x0 = min(max(0, w - arc_len - 1), x1 + 2)

    dx_pattern = (-2, 3, 2, 0)
    frames: list[Image.Image] = []
    count = max(1, n_frames)
    for i in range(count):
        k = i if count == 4 else (int(round(i * 4 / count)) % 4)
        dx = dx_pattern[k]

        canvas, _ = _shift_region(clean, fg, dy=0, dx=dx)

        if k == 1:
            # Frame 1: crisp horizontal crescent pixel slash arc in front of character.
            for dy_off in range(-arc_half_h, arc_half_h + 1):
                py = arc_cy + dy_off
                if not (0 <= py < h):
                    continue
                u = dy_off / max(1, arc_half_h)
                curve_x = int(round(arc_len * (1.0 - 0.65 * u * u)))
                lead_x = arc_x0 + curve_x

                # Midtone trailing smear behind the leading edge.
                for trail in (2, 1):
                    tx = lead_x - trail
                    if 0 <= tx < w:
                        canvas[py, tx] = mid_rgba
                # Bright leading blade edge (2px thick near horizontal apex).
                if 0 <= lead_x < w:
                    canvas[py, lead_x] = bright_rgba
                if abs(u) <= 0.6 and 0 <= lead_x - 1 < w:
                    canvas[py, lead_x - 1] = bright_rgba
        elif k == 2:
            # Frame 2: follow-through with fading slash tip.
            for dy_off in range(-arc_half_h, (arc_half_h // 2) + 1):
                py = arc_cy + dy_off
                if not (0 <= py < h):
                    continue
                u = dy_off / max(1, arc_half_h)
                curve_x = int(round(arc_len * (1.0 - 0.65 * u * u))) + 1
                tip_x = arc_x0 + curve_x
                if 0 <= tip_x < w:
                    canvas[py, tip_x] = bright_rgba if abs(u) <= 0.35 else mid_rgba
                if abs(u) <= 0.35 and 0 <= tip_x - 1 < w:
                    canvas[py, tip_x - 1] = mid_rgba

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def build_sidescroller_suite(
    base_sprite: Image.Image,
    animations: list[str] | None = None,
    palette_rgb: np.ndarray | None = None,
    duration_ms: int = 110,
) -> tuple[list[Image.Image], list[AnimationTag]]:
    """Compose any requested subset of SIDESCROLLER_ANIMS with tuned platformer durations."""
    requested = list(SIDESCROLLER_ANIMS) if animations is None else list(animations)
    # Binarize once so delegated hit/death animations also strictly preserve {0, 255} alpha.
    clean_sprite = Image.fromarray(_binarize_rgba(base_sprite), mode="RGBA")
    scale = duration_ms / 110.0

    all_frames: list[Image.Image] = []
    tags: list[AnimationTag] = []

    for anim_name in requested:
        key = anim_name.lower().strip()
        start = len(all_frames)
        if key == "idle":
            seq = animate_side_idle(clean_sprite, n_frames=4)
        elif key == "run":
            seq = animate_side_run(clean_sprite, palette_rgb=palette_rgb, n_frames=6)
        elif key == "jump":
            seq = animate_side_jump(clean_sprite, n_frames=3)
        elif key == "fall":
            seq = animate_side_fall(clean_sprite, n_frames=2)
        elif key == "crouch":
            seq = animate_side_crouch(clean_sprite, n_frames=2)
        elif key == "attack":
            seq = animate_side_attack(clean_sprite, palette_rgb=palette_rgb, n_frames=4)
        elif key == "hit":
            seq = animate_hit(clean_sprite, palette_rgb=palette_rgb)
        elif key == "death":
            seq = animate_death(clean_sprite, palette_rgb=palette_rgb)
        else:
            valid = ", ".join(SIDESCROLLER_ANIMS)
            raise ValueError(f"Unknown sidescroller animation '{anim_name}'. Valid: {valid}")

        base_dur = _DEFAULT_DURATIONS_MS[key]
        dur = base_dur if duration_ms == 110 else max(40, int(round(base_dur * scale)))
        all_frames.extend(seq)
        tags.append(
            AnimationTag(name=key, from_frame=start, to_frame=len(all_frames) - 1, duration_ms=dur)
        )

    return all_frames, tags
