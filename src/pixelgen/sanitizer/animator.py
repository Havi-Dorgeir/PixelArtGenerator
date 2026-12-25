"""Deterministic 2D pixel-art kinematic animators (0% diffusion morphing/boiling).

Operates on pristine, grid-snapped RGBA sprites and produces integer-pixel animation
frames (front/back walk, side pendulum walk, and full 4-directional 16/24-frame sheets)
that preserve 100% of facial features, armor details, and strict palette membership.
"""

from __future__ import annotations

import math
import numpy as np
from PIL import Image, ImageOps

from pixelgen.models import AnimationTag
from pixelgen.sanitizer.color import srgb_to_oklab
from pixelgen.sanitizer.engine import _bbox


def _shift_region(
    src: np.ndarray,
    mask: np.ndarray,
    dy: int = 0,
    dx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift pixels selected by boolean `mask` by integer (dy, dx) without resampling."""
    h, w = src.shape[:2]
    out_rgba = np.zeros_like(src)
    out_mask = np.zeros((h, w), dtype=bool)

    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return out_rgba, out_mask

    ny = ys + dy
    nx = xs + dx
    valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
    out_rgba[ny[valid], nx[valid]] = src[ys[valid], xs[valid]]
    out_mask[ny[valid], nx[valid]] = True
    return out_rgba, out_mask


def _darken_within_palette(
    rgba: np.ndarray, palette_rgb: np.ndarray, lightness_delta: float = 0.12
) -> np.ndarray:
    """Shift opaque pixels one shade darker strictly within `palette_rgb` (0 off-palette colors)."""
    out = rgba.copy()
    opaque = out[..., 3] >= 128
    if not np.any(opaque) or len(palette_rgb) == 0:
        return out

    pal_ok = srgb_to_oklab(palette_rgb)
    src_ok = srgb_to_oklab(out[opaque, :3])
    target_ok = src_ok.copy()
    target_ok[:, 0] = np.maximum(0.0, target_ok[:, 0] - lightness_delta)

    diff = target_ok[:, None, :] - pal_ok[None, :, :]
    nearest = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
    out[opaque, :3] = palette_rgb[nearest]
    return out


def animate_walk_cycle_4f(
    base_sprite: Image.Image,
    leg_ratio: float = 0.24,
    step_lift_px: int = 2,
    body_bob_px: int = 1,
    arm_swing_px: int = 1,
    n_frames: int = 4,
) -> list[Image.Image]:
    """Build a crisp procedural front/back top-down RPG walk cycle from 1 sprite.

    Uses sinusoidal leg lift + weapon-immune head center + subtle opposite arm swing + body bob.
    Guarantees 0% face/eyes/armor morphing and 0 new colors.
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    box = _bbox(arr)
    if box is None:
        return [base_sprite.copy() for _ in range(n_frames)]

    y0, y1, x0, x1 = box
    sprite_h = y1 - y0
    # Compute horizontal center from the head/upper-torso (top 35%) so wide weapons/axes don't skew cx
    head_y1 = y0 + max(4, int(round(sprite_h * 0.35)))
    head_xs = np.nonzero(arr[y0:head_y1, :, 3] >= 128)[1]
    cx = int(round(float(np.mean(head_xs)))) if len(head_xs) > 0 else (x0 + x1) // 2
    head_w = (int(head_xs.max()) - int(head_xs.min()) + 1) if len(head_xs) > 0 else (x1 - x0) // 2

    leg_split_y = y1 - max(3, int(round(sprite_h * leg_ratio)))
    arm_top_y = y0 + int(round(sprite_h * 0.42))
    arm_half_w = max(3, int(round(head_w * 0.55)))

    h, w = arr.shape[:2]
    opaque = arr[..., 3] >= 128
    yy, xx = np.indices((h, w))

    left_leg_mask = opaque & (yy >= leg_split_y) & (xx < cx)
    right_leg_mask = opaque & (yy >= leg_split_y) & (xx >= cx)

    # Outer arm/weapon bands below shoulders for subtle opposite swing
    left_arm_mask = opaque & (yy >= arm_top_y) & (yy < leg_split_y) & (xx < cx - arm_half_w)
    right_arm_mask = opaque & (yy >= arm_top_y) & (yy < leg_split_y) & (xx > cx + arm_half_w)
    core_upper_mask = opaque & (yy < leg_split_y) & ~left_arm_mask & ~right_arm_mask

    frames: list[Image.Image] = []
    # Phase offset so frame 1 (idx=1) lands on exact neutral (sin=0) for 4-frame [Left, Neutral, Right, Neutral]
    for i in range(n_frames):
        phase = (2.0 * math.pi * i / n_frames) + (math.pi / 2.0)
        s = math.sin(phase)
        if abs(s) < 1e-6:
            frames.append(Image.fromarray(arr.copy(), mode="RGBA"))
            continue

        l_dy = -int(round(max(0.0, s) * step_lift_px))
        r_dy = -int(round(max(0.0, -s) * step_lift_px))
        bob = int(round(abs(s) * body_bob_px))
        la_dy = bob + int(round(-s * arm_swing_px))
        ra_dy = bob + int(round(s * arm_swing_px))

        canvas = np.zeros_like(arr)
        l_rgba, l_m = _shift_region(arr, left_leg_mask, dy=l_dy)
        r_rgba, r_m = _shift_region(arr, right_leg_mask, dy=r_dy)
        la_rgba, la_m = _shift_region(arr, left_arm_mask, dy=la_dy)
        ra_rgba, ra_m = _shift_region(arr, right_arm_mask, dy=ra_dy)
        u_rgba, u_m = _shift_region(arr, core_upper_mask, dy=bob)

        # Draw planted leg -> lifted leg -> swinging arms -> core torso/head on top
        if s > 0:
            canvas[r_m] = r_rgba[r_m]
            canvas[l_m] = l_rgba[l_m]
        else:
            canvas[l_m] = l_rgba[l_m]
            canvas[r_m] = r_rgba[r_m]

        canvas[la_m] = la_rgba[la_m]
        canvas[ra_m] = ra_rgba[ra_m]
        canvas[u_m] = u_rgba[u_m]
        frames.append(Image.fromarray(canvas, mode="RGBA"))

    return frames


def animate_walk_side(
    base_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    leg_ratio: float = 0.25,
    stride_px: int = 2,
    step_lift_px: int = 1,
    body_bob_px: int = 1,
    n_frames: int = 4,
) -> list[Image.Image]:
    """Build a crisp procedural side-profile walk cycle without duplicating already-separated boots."""
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    box = _bbox(arr)
    if box is None:
        return [base_sprite.copy() for _ in range(n_frames)]

    y0, y1, _x0, _x1 = box
    sprite_h = y1 - y0
    leg_split_y = y1 - max(3, int(round(sprite_h * leg_ratio)))

    h, w = arr.shape[:2]
    opaque = arr[..., 3] >= 128
    yy, xx = np.indices((h, w))

    # Anchor leg corridor strictly under the head/helmet vertical axis (top 35% of sprite)
    # so hanging weapons or trailing cloaks at ankle height NEVER get detached and animated as legs!
    head_y1 = y0 + max(3, int(round(sprite_h * 0.35)))
    head_mask = opaque & (yy >= y0) & (yy <= head_y1)
    if np.any(head_mask):
        hxs = xx[head_mask]
        hx0, hx1 = int(hxs.min()), int(hxs.max())
        head_w = max(4, hx1 - hx0 + 1)
        leg_corridor = (xx >= hx0 - 1) & (xx <= hx1 + 1)
    else:
        head_w = max(4, int(_x1 - _x0 + 1))
        leg_corridor = np.ones((h, w), dtype=bool)

    raw_lower = opaque & (yy >= leg_split_y)
    leg_mask = raw_lower & leg_corridor
    if not np.any(leg_mask):
        leg_mask = raw_lower
    if not np.any(leg_mask):
        return [base_sprite.copy() for _ in range(n_frames)]

    # Expand leg_mask into connected boot toes in the lower ankle/foot zone (bottom 45% of leg_span)
    # so wide-stance boot toes extending outside the helmet width NEVER detach and stay glued to the ground,
    # while disconnected hanging weapons stay safely isolated in upper_mask!
    from collections import deque as _deque

    boot_zone_y = leg_split_y + int(round((y1 - leg_split_y) * 0.55))
    foot_cand = raw_lower & (yy >= boot_zone_y)
    q = _deque(zip(*np.nonzero(leg_mask & foot_cand)))
    while q:
        cy, cx = q.popleft()
        for ny in range(max(boot_zone_y, cy - 1), min(h, cy + 2)):
            for nx in range(max(0, cx - 1), min(w, cx + 2)):
                if foot_cand[ny, nx] and not leg_mask[ny, nx]:
                    leg_mask[ny, nx] = True
                    q.append((ny, nx))

    # Keep a 2px vertical hip/cloak overlap in upper_mask so legs emerge naturally from
    # underneath the tunic/cloak instead of tearing open a horizontal gap on stepping frames!
    hip_overlap = min(2, max(1, (y1 - leg_split_y) // 4))
    upper_mask = (opaque & ~leg_mask) | (opaque & (yy >= leg_split_y) & (yy < leg_split_y + hip_overlap))

    # Extract palette from sprite if not provided, so far-leg darkening stays 100% on-palette
    if palette_rgb is None:
        pal = np.unique(arr[opaque, :3], axis=0)
    else:
        pal = palette_rgb
    far_leg_src = _darken_within_palette(arr, pal, lightness_delta=0.10)

    # Detect whether the anatomical leg corridor ALREADY shows two distinct boots side-by-side.
    # Duplicating an already-2-boot block produces a 3-4 legged centipede blob!
    leg_xs = xx[leg_mask]
    leg_x0, leg_x1 = int(leg_xs.min()), int(leg_xs.max())
    leg_w = leg_x1 - leg_x0 + 1

    # Narrow side profiles (<= 11px leg width) tear apart at ±2px stride; clamp to ±1px so
    # legs stay anchored under the hip while still showing a clear pendulum step.
    eff_stride = min(stride_px, 1) if leg_w <= 11 else stride_px

    # If boots span >= 60% of head width (or >= 8px), split into left/right leg cleanly.
    # Only duplicate when the profile genuinely overlaps both legs into a single narrow column.
    if leg_w >= max(8, int(round(head_w * 0.60))):
        split_x = (leg_x0 + leg_x1) // 2
        # 1px seam overlap prevents opening a 1px vertical slit when one leg steps ±1px
        left_leg_mask = leg_mask & (xx <= split_x + 1)
        right_leg_mask = leg_mask & (xx >= split_x)
    else:
        left_leg_mask = leg_mask
        right_leg_mask = leg_mask

    frames: list[Image.Image] = []
    leg_span_y = max(1, y1 - leg_split_y)
    for i in range(n_frames):
        phase = (2.0 * math.pi * i / n_frames) + (math.pi / 2.0)
        s = math.sin(phase)
        if abs(s) < 1e-6:
            frames.append(Image.fromarray(arr.copy(), mode="RGBA"))
            continue

        # Hip-anchored angular shear: dx(y) = 0 at the hip joint (t=0) and grows smoothly
        # toward the boots (t=1), making horizontal detachment at the waist/cloak hem impossible!
        r_dy = -int(round(max(0.0, s) * step_lift_px))
        l_dy = -int(round(max(0.0, -s) * step_lift_px))
        bob = int(round(abs(s) * body_bob_px))

        canvas = np.zeros_like(arr)
        l_src = far_leg_src if s > 0 else arr
        r_src = arr if s > 0 else far_leg_src

        def _render_sheared_leg(
            src: np.ndarray, mask: np.ndarray, sign: float, dy_foot: int, is_leading: bool
        ) -> None:
            for y in range(leg_split_y, y1 + 1):
                if y >= h:
                    break
                row_xs = np.nonzero(mask[y])[0]
                if len(row_xs) == 0:
                    continue
                t = (y - leg_split_y) / leg_span_y  # 0.0 at hip -> 1.0 at sole
                # Staggered stride thresholds: leading shin steps out from t>=0.55 while receding
                # leg stays anchored until t>=0.82 (boots only!), preventing a vertical slit up the cloak!
                if eff_stride == 1:
                    thresh = 0.55 if is_leading else 0.82
                    dx = int(round(sign * s)) if t >= thresh else 0
                else:
                    dx = int(round(sign * s * eff_stride * t))
                # Smooth knee-to-boot vertical lift (t=0.50..1.0) so tall shins never snap-tear at the ankle
                if t >= 0.50:
                    lift_t = (t - 0.50) / 0.50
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

        # Painter's order: receding leg first -> leading leg -> upper body on top
        if s > 0:
            _render_sheared_leg(l_src, left_leg_mask, sign=-1.0, dy_foot=l_dy, is_leading=False)
            _render_sheared_leg(r_src, right_leg_mask, sign=1.0, dy_foot=r_dy, is_leading=True)
        else:
            _render_sheared_leg(r_src, right_leg_mask, sign=1.0, dy_foot=r_dy, is_leading=False)
            _render_sheared_leg(l_src, left_leg_mask, sign=-1.0, dy_foot=l_dy, is_leading=True)

        u_rgba, u_m = _shift_region(arr, upper_mask, dy=bob, dx=0)
        canvas[u_m] = u_rgba[u_m]
        frames.append(Image.fromarray(canvas, mode="RGBA"))

    return frames


def _auto_walk_kinematics(sprite: Image.Image) -> tuple[int, int]:
    """Scale (step_lift_px, stride_px) proportionally to sprite height so 96-160px heroes take full strides."""
    arr = np.asarray(sprite.convert("RGBA"), dtype=np.uint8)
    box = _bbox(arr)
    sh = (box[1] - box[0]) if box is not None else sprite.height
    if sh <= 68:
        return 2, 3
    step_lift = max(2, min(6, int(round(sh * 0.033))))
    stride = max(3, min(10, int(round(sh * 0.056))))
    return step_lift, stride


def animate_walk_4dir(
    front_sprite: Image.Image,
    back_sprite: Image.Image,
    right_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    n_frames: int = 4,
    duration_ms: int = 150,
    step_lift_px: int | None = None,
    stride_px: int | None = None,
    body_bob_px: int = 1,
) -> tuple[list[Image.Image], list[AnimationTag]]:
    """Assemble a unified 4-directional walk spritesheet (walk_down, walk_up, walk_right, walk_left)."""
    auto_lift, auto_stride = _auto_walk_kinematics(front_sprite)
    lift = auto_lift if step_lift_px is None else step_lift_px
    stride = auto_stride if stride_px is None else stride_px

    walk_down = animate_walk_cycle_4f(
        front_sprite, step_lift_px=lift, body_bob_px=body_bob_px, n_frames=n_frames
    )
    walk_up = animate_walk_cycle_4f(
        back_sprite, step_lift_px=lift, body_bob_px=body_bob_px, n_frames=n_frames
    )
    walk_right = animate_walk_side(
        right_sprite,
        palette_rgb=palette_rgb,
        stride_px=stride,
        step_lift_px=max(1, lift - 1),
        body_bob_px=body_bob_px,
        n_frames=n_frames,
    )
    walk_left = [ImageOps.mirror(f) for f in walk_right]

    all_frames = walk_down + walk_up + walk_right + walk_left
    tags = [
        AnimationTag(name="walk_down", from_frame=0, to_frame=n_frames - 1, duration_ms=duration_ms),
        AnimationTag(name="walk_up", from_frame=n_frames, to_frame=2 * n_frames - 1, duration_ms=duration_ms),
        AnimationTag(name="walk_right", from_frame=2 * n_frames, to_frame=3 * n_frames - 1, duration_ms=duration_ms),
        AnimationTag(name="walk_left", from_frame=3 * n_frames, to_frame=4 * n_frames - 1, duration_ms=duration_ms),
    ]
    return all_frames, tags


def animate_walk_8dir(
    front_sprite: Image.Image,
    back_sprite: Image.Image,
    right_sprite: Image.Image,
    down_right_sprite: Image.Image,
    up_right_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    step_lift_px: int | None = None,
    stride_px: int | None = None,
    body_bob_px: int = 1,
    n_frames: int = 4,
    duration_ms: int = 150,
) -> tuple[list[Image.Image], list[AnimationTag]]:
    """Assemble a unified 8-directional walk spritesheet (4 cardinal + 4 diagonal 3/4 views)."""
    auto_lift, auto_stride = _auto_walk_kinematics(front_sprite)
    lift = auto_lift if step_lift_px is None else step_lift_px
    stride = auto_stride if stride_px is None else stride_px

    cardinal_frames, cardinal_tags = animate_walk_4dir(
        front_sprite=front_sprite,
        back_sprite=back_sprite,
        right_sprite=right_sprite,
        palette_rgb=palette_rgb,
        step_lift_px=lift,
        stride_px=stride,
        body_bob_px=body_bob_px,
        n_frames=n_frames,
        duration_ms=duration_ms,
    )
    diag_stride = max(2, stride - 1)
    walk_dr = animate_walk_side(
        down_right_sprite,
        palette_rgb=palette_rgb,
        stride_px=diag_stride,
        step_lift_px=max(1, lift - 1),
        body_bob_px=body_bob_px,
        n_frames=n_frames,
    )
    walk_dl = [ImageOps.mirror(f) for f in walk_dr]
    walk_ur = animate_walk_side(
        up_right_sprite,
        palette_rgb=palette_rgb,
        stride_px=diag_stride,
        step_lift_px=max(1, lift - 1),
        body_bob_px=body_bob_px,
        n_frames=n_frames,
    )
    walk_ul = [ImageOps.mirror(f) for f in walk_ur]

    all_frames = cardinal_frames + walk_dr + walk_dl + walk_ur + walk_ul
    tags = list(cardinal_tags) + [
        AnimationTag(name="walk_down_right", from_frame=4 * n_frames, to_frame=5 * n_frames - 1, duration_ms=duration_ms),
        AnimationTag(name="walk_down_left", from_frame=5 * n_frames, to_frame=6 * n_frames - 1, duration_ms=duration_ms),
        AnimationTag(name="walk_up_right", from_frame=6 * n_frames, to_frame=7 * n_frames - 1, duration_ms=duration_ms),
        AnimationTag(name="walk_up_left", from_frame=7 * n_frames, to_frame=8 * n_frames - 1, duration_ms=duration_ms),
    ]
    return all_frames, tags


def animate_idle(base_sprite: Image.Image, n_frames: int = 2) -> list[Image.Image]:
    """Subtle 1px breathing idle animation (feet rock-solid on ground, upper torso/head breathes)."""
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    box = _bbox(arr)
    if box is None:
        return [base_sprite.copy() for _ in range(n_frames)]

    y0, y1, _x0, _x1 = box
    split_y = y1 - max(4, int(round((y1 - y0) * 0.28)))
    h, w = arr.shape[:2]
    opaque = arr[..., 3] >= 128
    yy, _xx = np.indices((h, w))
    upper_mask = opaque & (yy < split_y)
    lower_mask = opaque & (yy >= split_y)

    frames: list[Image.Image] = []
    for i in range(n_frames):
        dy = 1 if (i % 2 == 1) else 0
        if dy == 0:
            frames.append(Image.fromarray(arr.copy(), mode="RGBA"))
            continue
        canvas = np.zeros_like(arr)
        canvas[lower_mask] = arr[lower_mask]
        u_rgba, u_m = _shift_region(arr, upper_mask, dy=dy)
        canvas[u_m] = u_rgba[u_m]
        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_hit(
    base_sprite: Image.Image, palette_rgb: np.ndarray | None = None
) -> list[Image.Image]:
    """2-frame damage feedback: [brightest-palette flash + recoil, staggered recoil]."""
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    opaque = arr[..., 3] >= 128
    if not np.any(opaque):
        return [base_sprite.copy(), base_sprite.copy()]

    pal = palette_rgb if (palette_rgb is not None and len(palette_rgb) > 0) else np.unique(arr[opaque, :3], axis=0)
    brightest_rgb = pal[int(np.argmax(srgb_to_oklab(pal)[:, 0]))]

    flash_src = arr.copy()
    flash_src[opaque, :3] = brightest_rgb
    f0_arr, _ = _shift_region(flash_src, opaque, dy=-1, dx=-2)
    f1_arr, _ = _shift_region(arr, opaque, dy=0, dx=-1)
    return [Image.fromarray(f0_arr, mode="RGBA"), Image.fromarray(f1_arr, mode="RGBA")]


def animate_death(
    base_sprite: Image.Image, palette_rgb: np.ndarray | None = None
) -> list[Image.Image]:
    """4-frame retro pixel-dissolve death animation (0 off-palette colors, crisp Bayer dissolve)."""
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    opaque = arr[..., 3] >= 128
    if not np.any(opaque):
        return [base_sprite.copy() for _ in range(4)]

    pal = palette_rgb if (palette_rgb is not None and len(palette_rgb) > 0) else np.unique(arr[opaque, :3], axis=0)
    brightest_rgb = pal[int(np.argmax(srgb_to_oklab(pal)[:, 0]))]

    h, w = arr.shape[:2]
    # 4x4 deterministic Bayer threshold map (0..15) for crisp retro pixel dissolve
    bayer4 = np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.uint8,
    )
    tile = np.tile(bayer4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]

    # Frame 0: bright hit flash
    f0 = arr.copy()
    f0[opaque, :3] = brightest_rgb

    frames = [Image.fromarray(f0, mode="RGBA")]
    for drop_y, threshold in ((2, 5), (4, 10), (6, 14)):
        keep = opaque & (tile >= threshold)
        shifted, _ = _shift_region(arr, keep, dy=drop_y)
        frames.append(Image.fromarray(shifted, mode="RGBA"))
    return frames


def animate_flame(
    base_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Build a seamless looping pixel-art flame animation (torch, brazier, campfire, candle).

    Hard invariants:
    - Handle / sconce / bowl stays 100% pixel-frozen (0% morphing).
    - Flame pixels (auto-detected warm bright region in upper portion) wave smoothly in a
      periodic sinusoidal loop with height breathing + rising palette-locked 1px embers.
    - Binary alpha (0 or 255) and 0% off-palette pixels.
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    box = _bbox(arr)
    if box is None:
        return [base_sprite.copy() for _ in range(n_frames)]

    y0, y1, _x0, _x1 = box
    h, w = arr.shape[:2]
    opaque = arr[..., 3] >= 128
    yy, xx = np.indices((h, w))

    # Detect warm bright flame pixels (orange/yellow/red/white-hot) in upper 62% of sprite
    ok = srgb_to_oklab(arr[..., :3])
    L, a_ch, b_ch = ok[..., 0], ok[..., 1], ok[..., 2]
    flame_cut_y = y0 + max(4, int(round((y1 - y0) * 0.62)))
    warm_bright = opaque & (yy <= flame_cut_y) & (
        ((L >= 0.45) & (b_ch >= 0.04))  # yellow / orange / gold flame
        | ((L >= 0.35) & (a_ch >= 0.06) & (b_ch >= 0.02))  # deep red-orange flame edge
        | (L >= 0.88)  # white-hot flame core
    )

    if int(np.sum(warm_bright)) < 4:
        # Fallback: animate top 45% of opaque sprite if colors are non-standard (e.g. blue magic fire)
        warm_bright = opaque & (yy <= y0 + max(4, int(round((y1 - y0) * 0.45))))

    f_ys, f_xs = np.nonzero(warm_bright)
    fy0, fy1 = int(f_ys.min()), int(f_ys.max())
    fx_center = int(round(float(np.median(f_xs))))
    flame_h = max(2, fy1 - fy0 + 1)

    # Pick 2 brightest warm ember colors strictly from the flame's actual warm pixels (before attaching dark outline)
    flame_rgb = arr[warm_bright, :3]
    flame_ok = srgb_to_oklab(flame_rgb)
    order = np.argsort(flame_ok[:, 0])
    core_col = flame_rgb[int(order[-1])]
    mid_col = flame_rgb[int(order[max(0, int(len(order) * 0.65))])]
    ember_core = (int(core_col[0]), int(core_col[1]), int(core_col[2]), 255)
    ember_mid = (int(mid_col[0]), int(mid_col[1]), int(mid_col[2]), 255)

    # Attach any 1px dark outline pixels clinging to the flame above its bowl/base (yy < fy1)
    # so black outlines wave WITH the fire instead of staying frozen as an empty dark shell!
    wb_pad = np.pad(warm_bright, 1, mode="constant", constant_values=False)
    adj_warm = (
        wb_pad[:-2, :-2] | wb_pad[:-2, 1:-1] | wb_pad[:-2, 2:]
        | wb_pad[1:-1, :-2] | wb_pad[1:-1, 2:]
        | wb_pad[2:, :-2] | wb_pad[2:, 1:-1] | wb_pad[2:, 2:]
    )
    flame_outline = opaque & (~warm_bright) & (yy < fy1) & (L < 0.25) & adj_warm
    flame_mask = warm_bright | flame_outline
    fm_ys = np.nonzero(flame_mask)[0]
    fy0 = int(fm_ys.min())
    flame_h = max(2, fy1 - fy0 + 1)

    # Freeze handle/base pixels (everything outside flame_mask, plus bottom 1px of flame base so it stays anchored)
    static_mask = opaque & (~flame_mask | (yy >= fy1))

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        phase = (2.0 * math.pi * f_idx) / n_frames
        canvas = np.zeros_like(arr)
        canvas[static_mask] = arr[static_mask]

        # Subtle periodic vertical breathing at the flame tip (-1..+1px)
        tip_stretch = int(round(math.sin(phase) * 1.1))

        for y in range(fy0, fy1 + 1):
            row_xs = np.nonzero(flame_mask[y])[0]
            if len(row_xs) == 0:
                continue
            # t = 0.0 at anchored base (fy1) -> 1.0 at dancing tip (fy0)
            t = (fy1 - y) / max(1, flame_h)
            sway_dx = int(round(math.sin(phase + t * 3.2) * (t ** 1.2) * 1.8))
            lift_dy = int(round(-tip_stretch * (t ** 1.3)))
            ny = y + lift_dy
            if not (0 <= ny < h):
                continue
            for x in row_xs:
                nx = int(x) + sway_dx
                if 0 <= nx < w:
                    canvas[ny, nx] = arr[y, x]
                    # Fill 1px vertical stretch seam when flame elongates upward (lift_dy < 0)
                    if lift_dy < 0 and (ny + 1) < h and canvas[ny + 1, nx, 3] == 0:
                        canvas[ny + 1, nx] = arr[y, x]

        # 2 seamless looping rising 1px pixel embers (modulo n_frames for exact loop!)
        for e_id, (x_off, phase_off) in enumerate(((-2, 0), (2, n_frames // 2))):
            prog = ((f_idx + phase_off) % n_frames) / max(1, n_frames)
            if prog < 0.85:
                ey = int(round(fy0 - 1 - prog * max(3, min(7, flame_h // 2 + 2))))
                ex = int(round(fx_center + x_off + math.sin(phase + e_id * 2.1 + prog * 4.0) * 1.5))
                if 0 <= ey < h and 0 <= ex < w and canvas[ey, ex, 3] == 0:
                    canvas[ey, ex] = ember_core if prog < 0.45 else ember_mid

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_fireflies(
    base_sprite: Image.Image,
    palette_rgb: np.ndarray | None = None,
    n_frames: int = 8,
) -> list[Image.Image]:
    """Build a seamless looping firefly-jar animation (frozen glass jar + orbiting glowing fireflies).

    Hard invariants:
    - Glass jar, cork lid, specular streaks, and dark outline stay 100% frozen (0% morphing).
    - Static baked firefly dots inside the glass chamber are cleaned to local glass tone, then
      4 fireflies orbit along closed Lissajous paths strictly inside the interior glass mask
      with out-of-phase pulsing glow strictly sampled from the sprite's own palette.
    - Binary alpha (0 or 255) and 0% off-palette pixels.
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    box = _bbox(arr)
    if box is None:
        return [base_sprite.copy() for _ in range(n_frames)]

    y0, y1, x0, x1 = box
    h, w = arr.shape[:2]
    sh = max(1, y1 - y0)
    opaque = arr[..., 3] >= 128
    yy, xx = np.indices((h, w))

    # Build strict interior glass chamber mask: eroded 3px inward from silhouette, below cork lid (~28%..88% height)
    from PIL import ImageFilter

    mask_u8 = np.where(opaque, 255, 0).astype(np.uint8)
    eroded = np.asarray(Image.fromarray(mask_u8, mode="L").filter(ImageFilter.MinFilter(5)), dtype=np.uint8) > 128
    chamber_y0 = y0 + max(3, int(round(sh * 0.28)))
    chamber_y1 = y0 + max(chamber_y0 + 3, int(round(sh * 0.88)))
    chamber_mask = eroded & (yy >= chamber_y0) & (yy <= chamber_y1)
    if int(np.sum(chamber_mask)) < 9:
        chamber_mask = opaque & (yy >= chamber_y0) & (yy <= chamber_y1)
    if int(np.sum(chamber_mask)) < 4:
        return [base_sprite.copy() for _ in range(n_frames)]

    # Extract brightest warm firefly core & mid-glow colors strictly from sprite/palette
    pal = palette_rgb if (palette_rgb is not None and len(palette_rgb) > 0) else np.unique(arr[opaque, :3], axis=0)
    pal_ok = srgb_to_oklab(pal)
    # Score warm glowing colors (high L + positive b = yellow/gold/lime glow)
    glow_score = pal_ok[:, 0] + 1.4 * np.maximum(0.0, pal_ok[:, 2])
    glow_order = np.argsort(glow_score)
    core_rgb = pal[int(glow_order[-1])]
    mid_rgb = pal[int(glow_order[max(0, len(glow_order) - 2)])]
    core_rgba = (int(core_rgb[0]), int(core_rgb[1]), int(core_rgb[2]), 255)
    mid_rgba = (int(mid_rgb[0]), int(mid_rgb[1]), int(mid_rgb[2]), 255)

    # Clean static baked firefly dots inside the chamber to the median interior glass color
    # so old static dots don't stay frozen while animated fireflies fly around!
    clean_jar = arr.copy()
    ok = srgb_to_oklab(arr[..., :3])
    static_dots = chamber_mask & (ok[..., 0] >= 0.72) & (ok[..., 2] >= 0.05)
    glass_only = chamber_mask & ~static_dots
    if np.any(static_dots) and np.any(glass_only):
        glass_rgb = arr[glass_only, :3]
        glass_ok = srgb_to_oklab(glass_rgb)
        med_ok = np.median(glass_ok, axis=0)
        glass_fill = glass_rgb[int(np.argmin(np.sum((glass_ok - med_ok[None, :]) ** 2, axis=-1)))]
        clean_jar[static_dots, :3] = glass_fill

    c_ys, c_xs = np.nonzero(chamber_mask)
    cy_min, cy_max = int(c_ys.min()), int(c_ys.max())
    cx_min, cx_max = int(c_xs.min()), int(c_xs.max())
    cy_mid = 0.5 * (cy_min + cy_max)
    cx_mid = 0.5 * (cx_min + cx_max)
    rx = max(1.5, (cx_max - cx_min) * 0.38)
    ry = max(1.5, (cy_max - cy_min) * 0.36)

    # 4 closed-orbit Lissajous fireflies: (freq_x, freq_y, phase_x, phase_y, pulse_phase, scale_r)
    orbits = (
        (1, 2, 0.0, 0.4, 0.0, 0.95),
        (2, 1, 1.8, 2.2, 1.6, 0.85),
        (1, 1, 3.5, 0.9, 3.1, 0.70),
        (2, 2, 4.9, 3.7, 4.7, 0.55),
    )

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        theta = (2.0 * math.pi * f_idx) / n_frames
        canvas = clean_jar.copy()

        for fx_f, fy_f, ph_x, ph_y, ph_p, r_sc in orbits:
            px = int(round(cx_mid + math.sin(theta * fx_f + ph_x) * rx * r_sc))
            py = int(round(cy_mid + math.cos(theta * fy_f + ph_y) * ry * r_sc))
            # Clamp strictly inside chamber_mask so a firefly NEVER escapes the glass walls
            px = max(cx_min, min(cx_max, px))
            py = max(cy_min, min(cy_max, py))
            if not chamber_mask[py, px]:
                # Snap to nearest valid interior glass pixel
                dists = (c_xs - px) ** 2 + (c_ys - py) ** 2
                ni = int(np.argmin(dists))
                px, py = int(c_xs[ni]), int(c_ys[ni])

            pulse = 0.5 + 0.5 * math.sin(theta + ph_p)
            if pulse >= 0.58:
                # Peak brightness: 1px bright core + 4-connected warm glow halo (strictly inside glass!)
                for ny, nx in ((py - 1, px), (py + 1, px), (py, px - 1), (py, px + 1)):
                    if 0 <= ny < h and 0 <= nx < w and chamber_mask[ny, nx]:
                        canvas[ny, nx] = mid_rgba
                canvas[py, px] = core_rgba
            elif pulse >= 0.22:
                canvas[py, px] = core_rgba
            else:
                canvas[py, px] = mid_rgba

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_sway(
    base_sprite: Image.Image,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Generate a seamless wind-sway loop for trees, banners, tall grass, and foliage.

    Anchors the bottom 25% (trunk/roots/base) 100% frozen while applying a smooth,
    height-weighted integer horizontal shear to the upper canopy. Preserves binary
    alpha and uses strictly existing sprite pixels (zero off-palette colors).
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    fg = arr[..., 3] >= 128
    if not np.any(fg):
        return [base_sprite.copy() for _ in range(n_frames)]

    ys, _ = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    spr_h = max(1, y1 - y0)
    y_anchor = y1 - max(2, int(round(spr_h * 0.25)))
    span = max(1.0, float(y_anchor - y0))
    amp = max(1.0, min(2.5, spr_h / 18.0))

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        theta = 2.0 * math.pi * f_idx / max(1, n_frames)
        wave = math.sin(theta)
        canvas = np.zeros_like(arr)
        # Keep anchored trunk/base 100% pixel-identical
        canvas[y_anchor:, :, :] = arr[y_anchor:, :, :]
        for y in range(y0, y_anchor):
            t_h = (y_anchor - y) / span
            dx = int(round(amp * (t_h ** 1.45) * wave))
            if dx == 0:
                canvas[y] = arr[y]
            elif dx > 0:
                if dx < w:
                    canvas[y, dx:] = arr[y, : w - dx]
            else:
                shift = -dx
                if shift < w:
                    canvas[y, : w - shift] = arr[y, shift:]
        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_float(
    base_sprite: Image.Image,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Generate a seamless levitation bob loop for floating runes, crystals, potions, and loot.

    Uses strictly integer vertical pixel shifts with automatic headroom clamping (never clips
    the top edge) plus a subtle 1-pixel peak sparkle sampled from the sprite's brightest pixel.
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    fg = arr[..., 3] >= 128
    if not np.any(fg):
        return [base_sprite.copy() for _ in range(n_frames)]

    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    headroom = y0
    footroom = h - y1
    if headroom >= 2:
        amp = 2.0
        sign = -1.0
    elif headroom == 1:
        amp = 1.0
        sign = -1.0
    elif footroom >= 1:
        amp = float(min(2, footroom))
        sign = 1.0
    else:
        amp = 0.0
        sign = 0.0

    # Sample brightest existing pixel in the sprite for subtle peak shimmer
    opaque_rgb = arr[fg, :3]
    lab = srgb_to_oklab(opaque_rgb)
    bright_idx = int(np.argmax(lab[:, 0]))
    bright_rgba = np.array([*opaque_rgb[bright_idx].tolist(), 255], dtype=np.uint8)

    # Pick 2 deterministic interior anchor points in upper-middle body for peak glint
    cy_mid = (y0 + y1) // 2
    cx_mid = int(np.median(xs))
    glint_pts = [
        (max(y0 + 1, cy_mid - max(1, (y1 - y0) // 5)), max(0, min(w - 1, cx_mid - 1))),
        (max(y0 + 1, cy_mid), max(0, min(w - 1, cx_mid + 1))),
    ]

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        theta = 2.0 * math.pi * f_idx / max(1, n_frames)
        t_bob = 0.5 - 0.5 * math.cos(theta)  # 0 -> 1 -> 0 smooth closed loop
        dy = int(round(sign * amp * t_bob))
        canvas = np.zeros_like(arr)
        if dy == 0:
            canvas[:] = arr
        elif dy < 0:
            sh = -dy
            canvas[: h - sh] = arr[sh:]
        else:
            canvas[dy:] = arr[: h - dy]

        # Subtle sparkle at levitation apex (strictly inside opaque silhouette)
        if t_bob >= 0.72:
            for gy, gx in glint_pts:
                ny = gy + dy
                if 0 <= ny < h and 0 <= gx < w and canvas[ny, gx, 3] >= 128:
                    canvas[ny, gx] = bright_rgba

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_water(
    base_sprite: Image.Image,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Generate a seamless toroidal pixel-art water ripple loop (100% tileable).

    Applies periodic horizontal scanline wave displacement via np.roll (preserving exact
    left/right and top/bottom seamless tiling) plus gliding surface shimmer highlights
    sampled strictly from the tile's own brightest pixels.
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    fg = arr[..., 3] >= 128
    if not np.any(fg):
        return [base_sprite.copy() for _ in range(n_frames)]

    opaque_rgb = arr[fg, :3]
    lab = srgb_to_oklab(opaque_rgb)
    # Sample brightest highlight color already present in the water tile
    top_idx = int(np.argmax(lab[:, 0]))
    glint_rgba = np.array([*opaque_rgb[top_idx].tolist(), 255], dtype=np.uint8)

    # 2 full sine periods vertically guarantees exact top-bottom seamless wrap
    period_y = max(4.0, h / 2.0)
    wave_amp = max(1.0, min(2.0, w / 24.0))

    # Deterministic 2px wave-crest highlight seeds distributed across the tile
    crests = [
        (int(h * 0.18), int(w * 0.20)),
        (int(h * 0.45), int(w * 0.65)),
        (int(h * 0.72), int(w * 0.35)),
        (int(h * 0.88), int(w * 0.80)),
    ]

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        phase = 2.0 * math.pi * f_idx / max(1, n_frames)
        canvas = np.empty_like(arr)
        for y in range(h):
            dx = int(round(wave_amp * math.sin(2.0 * math.pi * y / period_y + phase)))
            canvas[y] = np.roll(arr[y], dx, axis=0) if dx != 0 else arr[y]

        # Glide small 2px specular wave crests horizontally (wrapping modulo w)
        drift_x = int(round(w * f_idx / max(1, n_frames)))
        for idx, (cy, cx) in enumerate(crests):
            if (f_idx + idx) % 2 == 0:
                ny = cy % h
                nx0 = (cx + drift_x) % w
                nx1 = (nx0 + 1) % w
                if canvas[ny, nx0, 3] >= 128:
                    canvas[ny, nx0] = glint_rgba
                if canvas[ny, nx1, 3] >= 128:
                    canvas[ny, nx1] = glint_rgba

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_bounce(
    base_sprite: Image.Image,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Generate a pure-integer squash-and-stretch bounce loop anchored to the bottom baseline.

    Uses nearest-neighbor integer scaling strictly from `base_sprite` pixels (zero off-palette
    colors, strict binary alpha) for slimes, blobs, pets, and elastic props.
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    fg = arr[..., 3] >= 128
    if not np.any(fg):
        return [base_sprite.copy() for _ in range(n_frames)]

    clean = np.zeros_like(arr)
    clean[fg, :3] = arr[fg, :3]
    clean[fg, 3] = 255

    ys, xs = np.nonzero(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    spr_h = max(1, y1 - y0)
    spr_w = max(1, x1 - x0)

    crop_img = Image.fromarray(clean[y0:y1, x0:x1], mode="RGBA")
    sx = max(1, min(4, int(round(spr_w * 0.06))))
    sy = max(1, min(4, int(round(spr_h * 0.06))))
    jump = min(y0, max(2, int(round(spr_h * 0.08)))) if y0 > 0 else 0
    half_jump = max(1, jump // 2) if jump > 0 else 0
    half_sx = max(1, sx // 2)
    half_sy = max(1, sy // 2)

    # 6-keyframe cycle: Neutral -> Squash -> Launch Stretch -> Apex Jump -> Fall Stretch -> Land Squash
    keyframes = (
        (0, 0, 0),
        (sx, -sy, 0),
        (-sx, sy, -half_jump),
        (0, 0, -jump),
        (-half_sx, half_sy, -half_jump),
        (sx, -sy, 0),
    )

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        k_idx = f_idx if n_frames == 6 else (int(round(f_idx * len(keyframes) / max(1, n_frames))) % len(keyframes))
        dw, dh, dy = keyframes[k_idx]

        new_w = max(1, min(w, spr_w + dw))
        new_h = max(1, min(h, spr_h + dh))
        resized = np.asarray(
            crop_img.resize((new_w, new_h), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )

        # Anchor bottom baseline to y1 + dy (clamped safely inside canvas)
        dst_y1 = max(new_h, min(h, y1 + dy))
        dst_y0 = dst_y1 - new_h
        dst_x0 = max(0, min(w - new_w, (x0 + x1 - new_w) // 2))
        dst_x1 = dst_x0 + new_w

        canvas = np.zeros_like(arr)
        canvas[dst_y0:dst_y1, dst_x0:dst_x1] = resized
        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def animate_pulse(
    base_sprite: Image.Image,
    n_frames: int = 6,
) -> list[Image.Image]:
    """Generate a smooth luminance glow pulse loop for magic runes, crystals, altars, and portals.

    Samples the brightest existing color in `base_sprite` and shifts upper-luminance interior
    pixels smoothly toward it on peak frames, strictly preserving silhouette alpha and existing
    palette colors (zero off-palette colors).
    """
    arr = np.asarray(base_sprite.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    fg = arr[..., 3] >= 128
    if not np.any(fg):
        return [base_sprite.copy() for _ in range(n_frames)]

    clean = np.zeros_like(arr)
    clean[fg, :3] = arr[fg, :3]
    clean[fg, 3] = 255

    # Erode silhouette by 1px so outer outline stays frozen
    fg_pad = np.pad(fg, 1, mode="constant", constant_values=False)
    interior = fg & fg_pad[:-2, 1:-1] & fg_pad[2:, 1:-1] & fg_pad[1:-1, :-2] & fg_pad[1:-1, 2:]
    if not np.any(interior):
        interior = fg

    # Build strict on-sprite palette in Oklab
    pal = np.unique(clean[fg, :3], axis=0)
    pal_ok = srgb_to_oklab(pal)
    bright_idx = int(np.argmax(pal_ok[:, 0]))
    bright_ok = pal_ok[bright_idx]
    bright_rgb = pal[bright_idx]

    src_ok = srgb_to_oklab(clean[..., :3])
    int_lum = src_ok[interior, 0]
    peak_cut = float(np.percentile(int_lum, 85))

    frames: list[Image.Image] = []
    for f_idx in range(n_frames):
        theta = 2.0 * math.pi * f_idx / max(1, n_frames)
        pulse_t = 0.5 - 0.5 * math.cos(theta)  # 0.0 -> 1.0 -> 0.0 closed loop
        if pulse_t < 1e-4:
            frames.append(Image.fromarray(clean.copy(), mode="RGBA"))
            continue

        canvas = clean.copy()
        # Expand upper-luminance band smoothly as pulse_t rises
        pct = max(35.0, 75.0 - 38.0 * pulse_t)
        lum_thresh = float(np.percentile(int_lum, pct))
        glow_mask = interior & (src_ok[..., 0] >= lum_thresh)
        if np.any(glow_mask):
            g_ok = src_ok[glow_mask]
            blend = np.float32(0.75 * pulse_t)
            target_ok = g_ok * (np.float32(1.0) - blend) + bright_ok[None, :] * blend
            diff = target_ok[:, None, :] - pal_ok[None, :, :]
            nearest = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
            canvas[glow_mask, :3] = pal[nearest]

        # On peak frames, push top-tier interior highlights directly to bright_rgb
        if pulse_t >= 0.75:
            core_mask = interior & (src_ok[..., 0] >= peak_cut)
            canvas[core_mask, :3] = bright_rgb

        frames.append(Image.fromarray(canvas, mode="RGBA"))
    return frames


def build_animation_suite(
    base_sprite: Image.Image,
    animations: list[str],
    palette_rgb: np.ndarray | None = None,
    walk_frames: int = 4,
    duration_ms: int = 150,
    side_view: bool = False,
) -> tuple[list[Image.Image], list[AnimationTag]]:
    """Compose any combination of ['idle', 'walk', 'hit', 'death', 'flame', 'fireflies', 'sway', 'float', 'water', 'bounce', 'pulse']."""
    all_frames: list[Image.Image] = []
    tags: list[AnimationTag] = []

    for anim_name in animations:
        key = anim_name.lower().strip()
        start = len(all_frames)
        if key == "idle":
            seq = animate_idle(base_sprite, n_frames=2)
            dur = max(200, duration_ms * 2)
        elif key == "walk":
            seq = (
                animate_walk_side(base_sprite, palette_rgb=palette_rgb, n_frames=walk_frames)
                if side_view
                else animate_walk_cycle_4f(base_sprite, n_frames=walk_frames)
            )
            dur = duration_ms
        elif key == "hit":
            seq = animate_hit(base_sprite, palette_rgb=palette_rgb)
            dur = 90
        elif key == "attack":
            from .sidescroller import animate_side_attack

            seq = animate_side_attack(base_sprite, palette_rgb=palette_rgb, n_frames=4)
            dur = 80
        elif key == "death":
            seq = animate_death(base_sprite, palette_rgb=palette_rgb)
            dur = 120
        elif key == "flame":
            seq = animate_flame(base_sprite, palette_rgb=palette_rgb, n_frames=6)
            dur = 110
        elif key == "fireflies":
            seq = animate_fireflies(base_sprite, palette_rgb=palette_rgb, n_frames=8)
            dur = 130
        elif key == "sway":
            seq = animate_sway(base_sprite, n_frames=6)
            dur = 170
        elif key == "float":
            seq = animate_float(base_sprite, n_frames=6)
            dur = 150
        elif key == "water":
            seq = animate_water(base_sprite, n_frames=6)
            dur = 180
        elif key == "bounce":
            seq = animate_bounce(base_sprite, n_frames=6)
            dur = 120
        elif key == "pulse":
            seq = animate_pulse(base_sprite, n_frames=6)
            dur = 140
        else:
            raise ValueError(
                f"Unknown procedural animation '{anim_name}'. "
                "Valid: idle, walk, hit, death, flame, fireflies, sway, float, water, bounce, pulse"
            )

        all_frames.extend(seq)
        tags.append(
            AnimationTag(name=key, from_frame=start, to_frame=len(all_frames) - 1, duration_ms=dur)
        )

    return all_frames, tags
