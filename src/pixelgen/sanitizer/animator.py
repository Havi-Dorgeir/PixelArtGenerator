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


def build_animation_suite(
    base_sprite: Image.Image,
    animations: list[str],
    palette_rgb: np.ndarray | None = None,
    walk_frames: int = 4,
    duration_ms: int = 150,
    side_view: bool = False,
) -> tuple[list[Image.Image], list[AnimationTag]]:
    """Compose any combination of ['idle', 'walk', 'hit', 'death'] into one spritesheet + tags."""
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
        elif key == "death":
            seq = animate_death(base_sprite, palette_rgb=palette_rgb)
            dur = 120
        else:
            raise ValueError(f"Unknown procedural animation '{anim_name}'. Valid: idle, walk, hit, death")

        all_frames.extend(seq)
        tags.append(
            AnimationTag(name=key, from_frame=start, to_frame=len(all_frames) - 1, duration_ms=dur)
        )

    return all_frames, tags
