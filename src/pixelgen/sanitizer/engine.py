"""Deterministic conversion of raw AI/raster spritesheets into true game-ready pixel art.

Hard invariants guaranteed on output frames:
1. Exact integer target dimensions (W x H), zero mixels.
2. Binary alpha channel (every pixel is strictly 0 or 255).
3. Strict indexed palette membership (every opaque pixel belongs to the target palette).
4. Unified scale & pivot alignment across all frames of an animation (zero scale jitter).
5. Clean 4-connected 1px pixel-art outline (optional: black or selective outline).
"""

from __future__ import annotations

from collections import deque
import numpy as np
from PIL import Image

from pixelgen.models import (
    BgRemoveMode,
    OutlineMode,
    PaletteMode,
    PaletteSpec,
    PivotMode,
    SanitizerConfig,
    SpriteSpec,
)
from pixelgen.sanitizer.color import (
    quantize_to_palette,
    resolve_palette,
    select_asset_subpalette,
    srgb_to_oklab,
)

_REMBG_SESSION = None


def _restore_enclosed_non_bg_holes(orig_rgba: np.ndarray, mask: np.ndarray, bg_dist_thresh: float = 28.0) -> np.ndarray:
    """Restore enclosed interior holes falsely punched by rembg (e.g. steel helmet on gray bg).

    Any transparent pixel NOT reachable from the image borders (4-connected flood-fill) AND
    whose RGB differs from the image's border background color by >= `bg_dist_thresh` is
    restored to foreground; genuine enclosed background gaps stay transparent.
    """
    h, w = mask.shape
    exterior = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        if not mask[0, x] and not exterior[0, x]:
            exterior[0, x] = True
            q.append((0, x))
        if not mask[h - 1, x] and not exterior[h - 1, x]:
            exterior[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if not mask[y, 0] and not exterior[y, 0]:
            exterior[y, 0] = True
            q.append((y, 0))
        if not mask[y, w - 1] and not exterior[y, w - 1]:
            exterior[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and not exterior[ny, nx]:
                exterior[ny, nx] = True
                q.append((ny, nx))

    interior_holes = (~mask) & (~exterior)
    if not np.any(interior_holes):
        return mask

    corners = np.stack(
        [orig_rgba[0, 0, :3], orig_rgba[0, w - 1, :3], orig_rgba[h - 1, 0, :3], orig_rgba[h - 1, w - 1, :3]],
        axis=0,
    ).astype(np.float32)
    bg_rgb = np.median(corners, axis=0)
    rgb_dist = np.linalg.norm(orig_rgba[..., :3].astype(np.float32) - bg_rgb[None, None, :], axis=-1)
    restore = interior_holes & (rgb_dist >= bg_dist_thresh)

    # On pure-white backgrounds (bg_rgb >= 235), bright metallic specular highlights on visors,
    # chestplates, and white eyeballs have rgb_dist < 28 from white and get punched by rembg!
    # Restore small enclosed holes (< 3.5% of opaque area) ONLY when surrounded by bright/mid armor
    # (median border Oklab L >= 0.36), leaving dark-outlined background gaps (e.g. between arm & torso) transparent!
    if float(np.min(bg_rgb)) >= 235.0:
        max_spec_area = max(16, int(round(float(np.sum(mask)) * 0.035)))
        ring_pad = max(1, min(6, min(h, w) // 160))
        rem_holes = interior_holes & ~restore
        visited_h = np.zeros((h, w), dtype=bool)
        hy_xs = np.argwhere(rem_holes)
        for sy, sx in hy_xs:
            sy_i, sx_i = int(sy), int(sx)
            if visited_h[sy_i, sx_i]:
                continue
            comp: list[tuple[int, int]] = []
            hq: deque[tuple[int, int]] = deque([(sy_i, sx_i)])
            visited_h[sy_i, sx_i] = True
            min_y = max_y = sy_i
            min_x = max_x = sx_i
            while hq:
                cy, cx = hq.popleft()
                comp.append((cy, cx))
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and rem_holes[ny, nx] and not visited_h[ny, nx]:
                        visited_h[ny, nx] = True
                        hq.append((ny, nx))
            if len(comp) <= max_spec_area:
                y0 = max(0, min_y - ring_pad)
                y1 = min(h, max_y + ring_pad + 1)
                x0 = max(0, min_x - ring_pad)
                x1 = min(w, max_x + ring_pad + 1)
                sub_fg = mask[y0:y1, x0:x1]
                if np.any(sub_fg):
                    sub_lab = srgb_to_oklab(orig_rgba[y0:y1, x0:x1, :3][sub_fg])
                    # Ignore pure-white anti-aliased fringe (L >= 0.90) from rembg mask edge
                    non_white = sub_lab[sub_lab[:, 0] < 0.90]
                    if len(non_white) > 0:
                        med_border_L = float(np.median(non_white[:, 0]))
                        frac_dark = float(np.mean(non_white[:, 0] < 0.35))
                        if med_border_L >= 0.36 and frac_dark < 0.45:
                            for cy, cx in comp:
                                restore[cy, cx] = True

    return mask | restore


def remove_background_semantic(rgba: np.ndarray, model_name: str = "isnet-general-use") -> np.ndarray:
    """Remove background & floor shadows semantically via rembg (ISNet ONNX), then binarize alpha."""
    global _REMBG_SESSION
    from rembg import new_session, remove

    if _REMBG_SESSION is None:
        _REMBG_SESSION = new_session(model_name)

    pil_in = Image.fromarray(rgba, mode="RGBA")
    pil_out = remove(pil_in, session=_REMBG_SESSION)
    out = np.asarray(pil_out.convert("RGBA"), dtype=np.uint8).copy()
    # Stricter alpha threshold (180) eliminates 1px gray semi-transparent rembg fringe
    mask = out[..., 3] >= 180
    # Safety fallback: if rembg mistakenly wipes >99.5% of the canvas (empty mask),
    # fall back to border Oklab flood-fill so we never silently export a completely blank sprite!
    if int(np.sum(mask)) < max(16, int(mask.size * 0.003)):
        return remove_background_border_flood(rgba, tolerance_oklab=0.06)

    mask = _restore_enclosed_non_bg_holes(rgba, mask)
    result = rgba.copy()
    result[~mask] = 0
    result[mask, 3] = 255
    return result


def slice_spritesheet(
    sheet: Image.Image, cols: int, rows: int, frame_count: int
) -> list[np.ndarray]:
    """Slice a raw spritesheet into frame_count RGBA numpy arrays in row-major order."""
    rgba_sheet = np.asarray(sheet.convert("RGBA"), dtype=np.uint8)
    sheet_h, sheet_w = rgba_sheet.shape[:2]
    cell_w = sheet_w // cols
    cell_h = sheet_h // rows
    if cell_w < 1 or cell_h < 1:
        raise ValueError(
            f"Sheet size {sheet_w}x{sheet_h} too small for {cols}x{rows} grid"
        )

    frames: list[np.ndarray] = []
    for idx in range(frame_count):
        r = idx // cols
        c = idx % cols
        y0, y1 = r * cell_h, (r + 1) * cell_h
        x0, x1 = c * cell_w, (c + 1) * cell_w
        frames.append(rgba_sheet[y0:y1, x0:x1].copy())
    return frames


def remove_background_border_flood(
    rgba: np.ndarray,
    tolerance_oklab: float,
    strip_floor_shadow: bool = True,
) -> np.ndarray:
    """Strip flat/near-flat background via 4-connected border flood-fill in Oklab.

    If the frame already has meaningful transparency (>5% transparent pixels),
    preserve existing transparency and only binarize alpha.
    """
    out = rgba.copy()
    h, w = out.shape[:2]
    transparent_ratio = float(np.mean(out[..., 3] < 128))
    if transparent_ratio > 0.05:
        out[..., 3] = np.where(out[..., 3] >= 128, 255, 0).astype(np.uint8)
        out[out[..., 3] == 0, :3] = 0
        return out

    oklab = srgb_to_oklab(out[..., :3])
    corners = np.stack(
        [oklab[0, 0], oklab[0, w - 1], oklab[h - 1, 0], oklab[h - 1, w - 1]], axis=0
    )
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(oklab - bg_color[None, None, :], axis=-1)
    bg_candidate = dist <= tolerance_oklab

    if strip_floor_shadow:
        # Subtle low-chroma drop-shadow ellipse strictly darker than bg, only in bottom 22% of frame
        chroma = np.hypot(oklab[..., 1], oklab[..., 2])
        bg_l = float(bg_color[0])
        shadow_band = np.zeros((h, w), dtype=bool)
        shadow_band[int(h * 0.78) :, :] = True
        is_floor_shadow = (
            shadow_band
            & (chroma < 0.020)
            & (oklab[..., 0] >= bg_l - 0.08)
            & (oklab[..., 0] <= bg_l - 0.01)
        )
        bg_candidate = bg_candidate | is_floor_shadow

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    # Seed all 4 borders
    for x in range(w):
        if bg_candidate[0, x] and not visited[0, x]:
            visited[0, x] = True
            queue.append((0, x))
        if bg_candidate[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            queue.append((h - 1, x))
    for y in range(1, h - 1):
        if bg_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            queue.append((y, 0))
        if bg_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            queue.append((y, w - 1))

    while queue:
        cy, cx = queue.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_candidate[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    out[visited] = 0
    out[~visited, 3] = 255
    return out


def _bbox(rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (y0, y1, x0, x1) exclusive end of opaque pixels, or None if empty."""
    ys, xs = np.nonzero(rgba[..., 3] >= 128)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _project_single_frame_medoid(
    crop: np.ndarray,
    scaled_w: int,
    scaled_h: int,
    alpha_threshold: float,
) -> np.ndarray:
    """Project an RGBA crop onto a (scaled_h, scaled_w) pixel grid using Oklab medoid sampling.

    Unlike bilinear/bicubic resize, medoid sampling selects an ACTUAL source pixel color
    closest to the cell's median perceptual color, preventing muddy anti-aliased edges.
    """
    src_h, src_w = crop.shape[:2]
    out = np.zeros((scaled_h, scaled_w, 4), dtype=np.uint8)
    oklab_crop = srgb_to_oklab(crop[..., :3])
    opaque_crop = crop[..., 3] >= 128

    y_edges = np.linspace(0, src_h, scaled_h + 1)
    x_edges = np.linspace(0, src_w, scaled_w + 1)

    for gy in range(scaled_h):
        sy0 = int(np.floor(y_edges[gy]))
        sy1 = max(sy0 + 1, int(np.ceil(y_edges[gy + 1])))
        sy1 = min(sy1, src_h)
        for gx in range(scaled_w):
            sx0 = int(np.floor(x_edges[gx]))
            sx1 = max(sx0 + 1, int(np.ceil(x_edges[gx + 1])))
            sx1 = min(sx1, src_w)

            cell_opaque = opaque_crop[sy0:sy1, sx0:sx1]
            if float(np.mean(cell_opaque)) < alpha_threshold:
                continue

            cell_rgb = crop[sy0:sy1, sx0:sx1, :3][cell_opaque]
            cell_oklab = oklab_crop[sy0:sy1, sx0:sx1][cell_opaque]

            med = np.median(cell_oklab, axis=0)
            dists = np.sum((cell_oklab - med[None, :]) ** 2, axis=-1)
            best_idx = int(np.argmin(dists))

            out[gy, gx, :3] = cell_rgb[best_idx]
            out[gy, gx, 3] = 255

    return out


def project_frames_to_grid(
    frames: list[np.ndarray], cfg: SanitizerConfig, native_pixel_grid: bool = False
) -> list[np.ndarray]:
    """Scale and align all frames onto target_w x target_h with a unified scale & pivot.

    When `native_pixel_grid=True` (already snapped to native 1px art cells), never
    fractionally upscale (`scale <= 1.0`) — place 1:1 pixel-exact whenever it fits!
    """
    bboxes = [_bbox(f) for f in frames]
    valid_boxes = [b for b in bboxes if b is not None]
    if not valid_boxes:
        return [
            np.zeros((cfg.target_height, cfg.target_width, 4), dtype=np.uint8)
            for _ in frames
        ]

    # Reserve extra outline margin only for full forced outlines; SMART uses existing padding
    outline_margin = 1 if cfg.outline in (OutlineMode.BLACK, OutlineMode.SEL_OUT) else 0
    margin = cfg.padding + outline_margin
    avail_w = max(1, cfg.target_width - 2 * margin)
    avail_h = max(1, cfg.target_height - 2 * margin)

    # Unified scale factor across all frames so character never grows/shrinks mid-animation
    max_src_w = max(b[3] - b[2] for b in valid_boxes)
    max_src_h = max(b[1] - b[0] for b in valid_boxes)
    scale = min(avail_w / max_src_w, avail_h / max_src_h)
    if native_pixel_grid and scale > 1.0:
        # Never fractionally upscale native pixel art (prevents mixels & broken eyes/outlines)
        scale = 1.0

    result: list[np.ndarray] = []
    for frame, box in zip(frames, bboxes):
        canvas = np.zeros((cfg.target_height, cfg.target_width, 4), dtype=np.uint8)
        if box is None:
            result.append(canvas)
            continue

        y0, y1, x0, x1 = box
        crop = frame[y0:y1, x0:x1]
        if scale == 1.0 and crop.shape[1] <= avail_w and crop.shape[0] <= avail_h:
            projected = crop.copy()
            scaled_h, scaled_w = projected.shape[:2]
        else:
            scaled_w = max(1, min(avail_w, int(round((x1 - x0) * scale))))
            scaled_h = max(1, min(avail_h, int(round((y1 - y0) * scale))))
            projected = _project_single_frame_medoid(
                crop, scaled_w, scaled_h, cfg.alpha_threshold
            )

        # Horizontal center
        dst_x = (cfg.target_width - scaled_w) // 2
        if cfg.pivot == PivotMode.BOTTOM_CENTER:
            dst_y = cfg.target_height - margin - scaled_h
        else:
            dst_y = (cfg.target_height - scaled_h) // 2

        canvas[dst_y : dst_y + scaled_h, dst_x : dst_x + scaled_w] = projected
        result.append(canvas)

    return result


def cleanup_orphans(rgba: np.ndarray) -> np.ndarray:
    """Remove isolated 1px interior salt-and-pepper noise pixels.

    Replaces an opaque pixel only if:
    - None of its 8 neighbors share its exact RGB color, AND
    - At least 3 of its 4 cardinal neighbors are opaque and share the same dominant color.
    This cleans diffusion speckles while preserving 1px eyes/highlights next to edges.
    """
    out = rgba.copy()
    h, w = out.shape[:2]
    box = _bbox(rgba)
    head_y1 = (box[0] + max(4, int((box[1] - box[0]) * 0.35))) if box is not None else int(h * 0.35)
    oklab_l = srgb_to_oklab(rgba[..., :3])[..., 0]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if out[y, x, 3] == 0:
                continue
            cur = out[y, x, :3]
            # Check 8-neighbors for any same-color pixel
            patch = rgba[y - 1 : y + 2, x - 1 : x + 2]
            same = (
                (patch[..., 3] >= 128)
                & (patch[..., 0] == cur[0])
                & (patch[..., 1] == cur[1])
                & (patch[..., 2] == cur[2])
            )
            if int(np.sum(same)) > 1:  # >1 because center pixel itself matches
                continue

            # Inspect 4 cardinal neighbors
            cardinals = [
                rgba[y - 1, x],
                rgba[y + 1, x],
                rgba[y, x - 1],
                rgba[y, x + 1],
            ]
            opaque_colors = [tuple(int(v) for v in c[:3]) for c in cardinals if c[3] >= 128]
            if len(opaque_colors) < 3:
                continue
            counts: dict[tuple[int, int, int], int] = {}
            for col in opaque_colors:
                counts[col] = counts.get(col, 0) + 1
            dom_color, dom_count = max(counts.items(), key=lambda kv: kv[1])
            if dom_count >= 3:
                # Preserve 1px dark eyes/pupils on light faces in the head zone!
                if y <= head_y1:
                    dom_l = float(srgb_to_oklab(np.array([[dom_color]], dtype=np.uint8))[0, 0, 0])
                    if dom_l - float(oklab_l[y, x]) >= 0.28:
                        continue
                out[y, x, :3] = dom_color
    return out


def apply_outline(
    rgba: np.ndarray,
    mode: OutlineMode,
    palette_rgb: np.ndarray,
    palette_oklab: np.ndarray,
) -> np.ndarray:
    """Apply a crisp 4-connected 1px pixel-art outline using only palette colors."""
    if mode == OutlineMode.NONE:
        return rgba

    out = rgba.copy()
    h, w = out.shape[:2]
    opaque = rgba[..., 3] >= 128

    # Darkest color in palette (lowest Oklab L)
    darkest_idx = int(np.argmin(palette_oklab[:, 0]))
    darkest_rgb = palette_rgb[darkest_idx]

    for y in range(h):
        for x in range(w):
            if opaque[y, x]:
                continue
            adj_colors: list[np.ndarray] = []
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and opaque[ny, nx]:
                    adj_colors.append(rgba[ny, nx, :3])
            if not adj_colors:
                continue

            if mode == OutlineMode.BLACK:
                out[y, x, :3] = darkest_rgb
                out[y, x, 3] = 255
            elif mode == OutlineMode.SMART:
                # Only add 1px outline next to bright/midtone edges (never double-outline dark edges)
                adj_arr = np.asarray(adj_colors, dtype=np.uint8)
                adj_ok = srgb_to_oklab(adj_arr)
                if float(np.max(adj_ok[:, 0])) >= 0.30:
                    out[y, x, :3] = darkest_rgb
                    out[y, x, 3] = 255
            elif mode == OutlineMode.SEL_OUT:
                # Pick a darker palette color close in hue to the darkest adjacent pixel
                adj_arr = np.asarray(adj_colors, dtype=np.uint8)
                adj_ok = srgb_to_oklab(adj_arr)
                ref = adj_ok[int(np.argmin(adj_ok[:, 0]))]
                target = np.array([max(0.0, ref[0] * 0.45), ref[1] * 0.7, ref[2] * 0.7], dtype=np.float32)
                # Restrict to palette colors strictly darker than ref (or darkest if none)
                darker_mask = palette_oklab[:, 0] < ref[0] - 0.05
                if np.any(darker_mask):
                    candidates = np.nonzero(darker_mask)[0]
                    dists = np.sum((palette_oklab[candidates] - target[None, :]) ** 2, axis=-1)
                    pick = candidates[int(np.argmin(dists))]
                    out[y, x, :3] = palette_rgb[pick]
                else:
                    out[y, x, :3] = darkest_rgb
                out[y, x, 3] = 255

    return out


def detect_virtual_grid(
    rgba: np.ndarray, min_step: int = 4, max_step: int = 16, min_contrast: float = 1.6
) -> tuple[int, int, int] | None:
    """Detect native virtual pixel stride (step) and phase (ox, oy) via 1D edge-energy periodicity.

    Returns (step, ox, oy) if a strong periodic pixel grid is present (e.g. Pixel Art XL 8x cells),
    or None if the image is smooth/non-gridded.
    """
    h, w = rgba.shape[:2]
    if h < max_step * 4 or w < max_step * 4:
        return None

    rgb = rgba[..., :3].astype(np.float32)
    gx = np.mean(np.abs(np.diff(rgb, axis=1)), axis=(0, 2))  # length W-1
    gy = np.mean(np.abs(np.diff(rgb, axis=0)), axis=(1, 2))  # length H-1

    mean_gx = float(np.mean(gx)) + 1e-6
    mean_gy = float(np.mean(gy)) + 1e-6

    best_score = 0.0
    best_params: tuple[int, int, int] | None = None

    for step in range(min_step, max_step + 1):
        ox_scores = [float(np.mean(gx[o::step])) for o in range(step)]
        oy_scores = [float(np.mean(gy[o::step])) for o in range(step)]
        ox = int(np.argmax(ox_scores))
        oy = int(np.argmax(oy_scores))

        rx = ox_scores[ox] / mean_gx
        ry = oy_scores[oy] / mean_gy
        score = 0.5 * (rx + ry)
        # Strict multiple (e.g. 16 = 2*8) needs >=1.45x higher contrast to override a valid period:
        # lets true period 8 beat sub-period 4 (~2x jump), while blocking harmonic 16 (~1.0-1.2x).
        if (
            best_params is not None
            and best_score >= min_contrast
            and step % best_params[0] == 0
        ):
            if score > best_score * 1.45:
                best_score = score
                best_params = (step, ox, oy)
            continue
        if score > best_score * 1.12:
            best_score = score
            best_params = (step, ox, oy)

    if best_score >= min_contrast and best_params is not None:
        return best_params
    return None


def snap_to_virtual_grid(
    rgba: np.ndarray, step: int, ox: int, oy: int, alpha_threshold: float = 0.45
) -> np.ndarray:
    """Collapse a high-res image with virtual pixel stride `step` into its crisp native 1px grid.

    Trims 1px from each virtual cell's perimeter when step >= 5 to discard sub-pixel anti-aliasing.
    """
    h, w = rgba.shape[:2]
    x_start = (ox + 1) % step
    y_start = (oy + 1) % step
    gw = (w - x_start) // step
    gh = (h - y_start) // step
    if gw < 4 or gh < 4:
        return rgba

    trim = 1 if step >= 5 else 0
    out = np.zeros((gh, gw, 4), dtype=np.uint8)
    oklab_full = srgb_to_oklab(rgba[..., :3])
    opaque_full = rgba[..., 3] >= 128

    for gy in range(gh):
        sy0 = y_start + gy * step + trim
        sy1 = y_start + (gy + 1) * step - trim
        for gx in range(gw):
            sx0 = x_start + gx * step + trim
            sx1 = x_start + (gx + 1) * step - trim
            cell_opaque = opaque_full[sy0:sy1, sx0:sx1]
            if float(np.mean(cell_opaque)) < alpha_threshold:
                continue
            cell_rgb = rgba[sy0:sy1, sx0:sx1, :3][cell_opaque]
            cell_oklab = oklab_full[sy0:sy1, sx0:sx1][cell_opaque]
            med = np.median(cell_oklab, axis=0)
            best_idx = int(np.argmin(np.sum((cell_oklab - med[None, :]) ** 2, axis=-1)))
            out[gy, gx, :3] = cell_rgb[best_idx]
            out[gy, gx, 3] = 255

    return out


def remove_post_rembg_floor_shadow(rgba: np.ndarray) -> np.ndarray:
    """Strip light-gray/lavender ground-shadow plates left under boots by semantic rembg.

    Flood-fills only from outer transparent-adjacent pixels inside the bottom 24% of the
    sprite bbox where color is light/mid desaturated gray-lavender (L >= 0.46, chroma < 0.075),
    preserving dark boots, brown leather, and saturated cloaks.
    """
    out = rgba.copy()
    box = _bbox(out)
    if box is None:
        return out
    y0, y1, _x0, _x1 = box
    h, w = out.shape[:2]
    band_top = y0 + int((y1 - y0) * 0.76)
    boot_top = y0 + int((y1 - y0) * 0.84)
    sole_top = y0 + int((y1 - y0) * 0.90)

    oklab = srgb_to_oklab(out[..., :3])
    chroma = np.hypot(oklab[..., 1], oklab[..., 2])
    opaque = out[..., 3] >= 128

    shadow_candidate = np.zeros((h, w), dtype=bool)
    # Neutral light-gray floor shadow on white backgrounds (L >= 0.72 so mid-gray steel armor/boots are NEVER eaten!)
    shadow_candidate[band_top:y1, :] = (
        opaque[band_top:y1, :]
        & (oklab[band_top:y1, :, 0] >= 0.72)
        & (chroma[band_top:y1, :] < 0.045)
    )
    # Also catch pixel-art-xl lavender/violet ground drop-shadows strictly at ankle/sole height (bottom 16%)
    shadow_candidate[boot_top:y1, :] |= (
        opaque[boot_top:y1, :]
        & (oklab[boot_top:y1, :, 0] >= 0.46)
        & (oklab[boot_top:y1, :, 1] >= 0.015)
        & (oklab[boot_top:y1, :, 2] <= -0.035)
        & (chroma[boot_top:y1, :] < 0.15)
    )
    # Darker violet-gray ground ovals strictly under soles (bottom 10%, L >= 0.36) — preserves black & steel boots
    shadow_candidate[sole_top:y1, :] |= (
        opaque[sole_top:y1, :]
        & (oklab[sole_top:y1, :, 0] >= 0.36)
        & (oklab[sole_top:y1, :, 1] >= 0.012)
        & (oklab[sole_top:y1, :, 2] <= -0.030)
        & (chroma[sole_top:y1, :] < 0.12)
    )
    if not np.any(shadow_candidate):
        return out

    # Seed only shadow candidates touching transparency or image boundary
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    ys, xs = np.nonzero(shadow_candidate)
    for y, x in zip(ys.tolist(), xs.tolist()):
        touches_empty = (
            y == 0
            or y == h - 1
            or x == 0
            or x == w - 1
            or not opaque[y - 1, x]
            or not opaque[y + 1, x]
            or not opaque[y, x - 1]
            or not opaque[y, x + 1]
        )
        if touches_empty:
            visited[y, x] = True
            q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and shadow_candidate[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    out[visited] = 0
    return out


def isolate_primary_object(rgba: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected foreground component (drops accidental duplicate props/sheets)."""
    out = rgba.copy()
    h, w = out.shape[:2]
    opaque = out[..., 3] >= 128
    if not np.any(opaque):
        return out

    visited = np.zeros((h, w), dtype=bool)
    best_comp: list[tuple[int, int]] = []
    for y in range(h):
        for x in range(w):
            if not opaque[y, x] or visited[y, x]:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if opaque[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if len(comp) > len(best_comp):
                best_comp = comp

    keep = np.zeros((h, w), dtype=bool)
    for cy, cx in best_comp:
        keep[cy, cx] = True
    out[~keep] = 0
    return out


def remove_tiny_islands(rgba: np.ndarray, min_pixels: int = 3) -> np.ndarray:
    """Remove tiny detached 1-2px opaque specks floating outside the main sprite body."""
    out = rgba.copy()
    h, w = out.shape[:2]
    opaque = out[..., 3] >= 128
    visited = np.zeros((h, w), dtype=bool)

    for y in range(h):
        for x in range(w):
            if not opaque[y, x] or visited[y, x]:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx in range(max(0, cx - 1), min(w, cx + 2)):
                        if opaque[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if len(comp) < min_pixels:
                for cy, cx in comp:
                    out[cy, cx] = 0
    return out


def _trim_white_border_fringe(rgba: np.ndarray) -> np.ndarray:
    """Remove 1px near-white background halo pixels clinging to the outer edge of darker/colored sprites.

    Only trims an outer boundary pixel (4-adjacent to transparency) when:
    1. The pixel itself is near-white (Oklab L > 0.88 and chroma < 0.05), AND
    2. Its adjacent opaque neighbors are noticeably darker/colored (median neighbor L < 0.78),
       preserving genuine white clothing/snowmen while eliminating rembg white-bg fringe!
    """
    out = rgba.copy()
    h, w = out.shape[:2]
    opaque = out[..., 3] >= 128
    if not np.any(opaque):
        return out

    # Pixels 4-adjacent to transparency (or canvas border)
    pad = np.pad(opaque, 1, mode="constant", constant_values=False)
    is_border = opaque & (~pad[:-2, 1:-1] | ~pad[2:, 1:-1] | ~pad[1:-1, :-2] | ~pad[1:-1, 2:])
    if not np.any(is_border):
        return out

    ok = srgb_to_oklab(out[..., :3])
    L = ok[..., 0]
    chroma = np.hypot(ok[..., 1], ok[..., 2])
    cand_ys, cand_xs = np.nonzero(is_border & (L > 0.88) & (chroma < 0.05))
    for y, x in zip(cand_ys.tolist(), cand_xs.tolist()):
        neigh_L: list[float] = []
        for ny in range(max(0, y - 1), min(h, y + 2)):
            for nx in range(max(0, x - 1), min(w, x + 2)):
                if (ny == y and nx == x) or not opaque[ny, nx]:
                    continue
                if not (L[ny, nx] > 0.88 and chroma[ny, nx] < 0.05):
                    neigh_L.append(float(L[ny, nx]))
        if neigh_L and float(np.median(neigh_L)) < 0.78:
            out[y, x] = 0
    return out


def sanitize_frames(
    raw_frames: list[np.ndarray], cfg: SanitizerConfig
) -> tuple[list[Image.Image], list[str]]:
    """Run the full deterministic Pixel-Sanitizer pipeline on a sequence of RGBA frames."""
    working = raw_frames
    snapped_native = False

    # Semantic rembg runs BEST on the full-resolution raw image BEFORE collapsing to 32-64px!
    if cfg.bg_remove and cfg.bg_mode == BgRemoveMode.REMBG:
        working = [remove_background_semantic(f) for f in working]

    # 1. Native-grid-first snapping eliminates sub-pixel halo BEFORE flood-fill / projection
    if cfg.auto_detect_grid and working:
        grid = detect_virtual_grid(working[0])
        if grid is not None:
            step, ox, oy = grid
            working = [
                snap_to_virtual_grid(f, step, ox, oy, cfg.alpha_threshold)
                for f in working
            ]
            snapped_native = True

    # Detect whether original raw input had a bright background (gates light-shadow & white-fringe cleanup)
    has_bright_raw_bg = False
    if raw_frames:
        r0 = raw_frames[0]
        corners = np.stack([r0[0, 0, :3], r0[0, -1, :3], r0[-1, 0, :3], r0[-1, -1, :3]], axis=0)
        has_bright_raw_bg = float(np.median(srgb_to_oklab(corners)[:, 0])) >= 0.70

    # 2. Border flood-fill (FLOOD) OR post-rembg floor-shadow plate cleanup (REMBG on bright bg only)
    if cfg.bg_remove and cfg.bg_mode == BgRemoveMode.FLOOD:
        cleaned_bg = [
            remove_background_border_flood(f, cfg.bg_tolerance, cfg.strip_floor_shadow)
            for f in working
        ]
    elif cfg.bg_remove and cfg.bg_mode == BgRemoveMode.REMBG and cfg.strip_floor_shadow and has_bright_raw_bg:
        cleaned_bg = [remove_post_rembg_floor_shadow(f) for f in working]
    else:
        cleaned_bg = working
    cleaned_bg = [remove_tiny_islands(f, min_pixels=3) for f in cleaned_bg]
    if cfg.isolate_primary_object:
        cleaned_bg = [isolate_primary_object(f) for f in cleaned_bg]

    # 3. Unified scale & foot-pivot grid projection (1:1 pixel-exact when native fits!)
    projected = project_frames_to_grid(cleaned_bg, cfg, native_pixel_grid=snapped_native)

    # 4. Resolve palette via 3-mode Palette Engine (strict / expandable / auto)
    if cfg.palette is not None:
        pal_spec = cfg.palette
    elif cfg.palette_name.lower() == "auto":
        pal_spec = PaletteSpec(
            mode=PaletteMode.AUTO,
            max_colors=cfg.max_colors if cfg.max_colors > 0 else 24,
        )
    else:
        pal_spec = PaletteSpec(mode=PaletteMode.STRICT, base=cfg.palette_name)

    palette_rgb, palette_hex, palette_oklab = resolve_palette(projected, pal_spec)
    if cfg.palette is None and pal_spec.mode == PaletteMode.STRICT and cfg.max_colors > 0:
        active_rgb, active_oklab = select_asset_subpalette(
            projected, palette_rgb, palette_oklab, cfg.max_colors
        )
    else:
        active_rgb, active_oklab = palette_rgb, palette_oklab

    final_images: list[Image.Image] = []
    for frame in projected:
        quantized = quantize_to_palette(frame, active_rgb, active_oklab, dither=pal_spec.dither)
        if cfg.orphan_cleanup and not pal_spec.dither:
            quantized = cleanup_orphans(quantized)
        # Only trim 1px rembg white-bg halo on multi-color sprites (>6 colors) from bright backgrounds
        if cfg.bg_remove and cfg.bg_mode == BgRemoveMode.REMBG and has_bright_raw_bg and len(active_rgb) > 6:
            quantized = _trim_white_border_fringe(quantized)
        outlined = apply_outline(quantized, cfg.outline, palette_rgb, palette_oklab)
        final_images.append(Image.fromarray(outlined, mode="RGBA"))

    return final_images, palette_hex


def sanitize_spritesheet(
    sheet: Image.Image, spec: SpriteSpec
) -> tuple[list[Image.Image], list[str]]:
    """Slice a raw spritesheet according to SpriteSpec and sanitize all frames."""
    raw_frames = slice_spritesheet(
        sheet, cols=spec.grid_cols, rows=spec.grid_rows, frame_count=spec.frame_count
    )
    return sanitize_frames(raw_frames, spec.sanitizer)
