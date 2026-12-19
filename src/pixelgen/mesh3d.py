"""Pure-Python orthographic 3D mesh renderer for 3D-accurate ControlNet silhouettes & depth edges.

Requires only `trimesh` + `numpy` + `Pillow` (zero Blender / OpenGL / EGL dependencies).
Renders a `.glb` / `.obj` mesh at any azimuth (0, 90, 180, 270 deg) and top-down elevation,
extracting crisp white-on-black outer silhouette + internal 3D depth-crease contours
so 2D diffusion respects true 3D foreshortening (e.g. rotated Viking helmet horns!).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import trimesh


def _rotation_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rotation_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rasterize_orthographic_zbuffer(
    verts: np.ndarray,
    faces: np.ndarray,
    res: int = 256,
    margin: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized orthographic Z-buffer rasterizer returning (mask_bool[H,W], depth_norm[H,W]).

    Assumes `verts` are already rotated so camera looks along -Z (higher Z = closer to camera),
    X is right, Y is up.
    """
    # Normalize using full mesh extent so scale stays consistent across all rotations
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extent = float(np.max(vmax - vmin))
    if extent < 1e-6:
        return np.zeros((res, res), dtype=bool), np.zeros((res, res), dtype=np.float32)

    usable = res * (1.0 - 2.0 * margin)
    scale = usable / extent

    px = (verts[:, 0] - center[0]) * scale + res * 0.5
    py = (center[1] - verts[:, 1]) * scale + res * 0.5  # flip Y so +Y is up
    pz = (verts[:, 2] - center[2]) / extent  # [-0.5, 0.5]

    depth = np.full((res, res), -1e9, dtype=np.float32)

    # Rasterize triangles via bounding-box vectorized barycentric test (fast for 10k-60k faces at 256x256)
    v0x, v0y, v0z = px[faces[:, 0]], py[faces[:, 0]], pz[faces[:, 0]]
    v1x, v1y, v1z = px[faces[:, 1]], py[faces[:, 1]], pz[faces[:, 1]]
    v2x, v2y, v2z = px[faces[:, 2]], py[faces[:, 2]], pz[faces[:, 2]]

    # Back-face / degenerate area check (keep both sides for non-watertight meshes)
    area = (v1x - v0x) * (v2y - v0y) - (v2x - v0x) * (v1y - v0y)
    valid_tris = np.nonzero(np.abs(area) > 1e-4)[0]

    min_xs = np.clip(np.floor(np.minimum(np.minimum(v0x, v1x), v2x)).astype(np.int32), 0, res - 1)
    max_xs = np.clip(np.ceil(np.maximum(np.maximum(v0x, v1x), v2x)).astype(np.int32), 0, res - 1)
    min_ys = np.clip(np.floor(np.minimum(np.minimum(v0y, v1y), v2y)).astype(np.int32), 0, res - 1)
    max_ys = np.clip(np.ceil(np.maximum(np.maximum(v0y, v1y), v2y)).astype(np.int32), 0, res - 1)

    for idx in valid_tris:
        x0, x1 = int(min_xs[idx]), int(max_xs[idx])
        y0, y1 = int(min_ys[idx]), int(max_ys[idx])
        if x1 < x0 or y1 < y0:
            continue

        ax, ay, az = float(v0x[idx]), float(v0y[idx]), float(v0z[idx])
        bx, by, bz = float(v1x[idx]), float(v1y[idx]), float(v1z[idx])
        cx, cy, cz = float(v2x[idx]), float(v2y[idx]), float(v2z[idx])
        inv_a = 1.0 / float(area[idx])

        gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
        gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5

        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) * inv_a
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_vals = w0 * az + w1 * bz + w2 * cz
        sub_depth = depth[y0 : y1 + 1, x0 : x1 + 1]
        closer = inside & (z_vals > sub_depth)
        sub_depth[closer] = z_vals[closer]

    mask = depth > -1e8
    depth_norm = np.zeros((res, res), dtype=np.float32)
    if np.any(mask):
        dmin = float(depth[mask].min())
        dmax = float(depth[mask].max())
        depth_norm[mask] = (depth[mask] - dmin) / max(1e-5, dmax - dmin)
    return mask, depth_norm


def render_mesh_view_contour(
    mesh_path: Path,
    azimuth_deg: float,
    save_path: Path,
    elevation_deg: float = 10.0,
    target_size: int = 1024,
    raster_res: int = 256,
    target_y_range: tuple[int, int] | None = None,
) -> Path:
    """Render an orthographic 3D silhouette + internal depth-crease contour PNG (white on black).

    `azimuth_deg`: 0=Front, 90=Side Right, 180=Back, 270=Side Left.
    If `target_y_range=(y0, y1)` is given, scales and positions the rendered contour
    to match the exact vertical span of the Front Hero on `target_size x target_size`.
    """
    mesh = trimesh.load(mesh_path, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    # Apply azimuth (around Y) then slight top-down 3/4 tilt (around X)
    rot = _rotation_x(elevation_deg) @ _rotation_y(azimuth_deg)
    rot_verts = verts @ rot.T

    mask, depth_norm = _rasterize_orthographic_zbuffer(rot_verts, faces, res=raster_res)

    # 1. Crisp outer silhouette boundary
    mask_u8 = np.where(mask, 255, 0).astype(np.uint8)
    mask_img = Image.fromarray(mask_u8, mode="L")
    outer = np.clip(
        np.asarray(mask_img.filter(ImageFilter.MaxFilter(3)), dtype=np.int16)
        - np.asarray(mask_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)

    # 2. Internal 3D depth-discontinuity creases (captures foreshortened horns, helmet rim, arms, cape!)
    gx = np.abs(np.diff(depth_norm, axis=1, prepend=depth_norm[:, :1]))
    gy = np.abs(np.diff(depth_norm, axis=0, prepend=depth_norm[:1, :]))
    grad = np.hypot(gx, gy)
    creases = np.where(mask & (grad > 0.065), 255, 0).astype(np.uint8)

    combined = np.maximum(outer, creases)
    contour_img = Image.fromarray(combined, mode="L")

    # Align vertically to Front Hero's exact y0..y1 if provided
    if target_y_range is not None:
        ys, xs = np.nonzero(combined > 0)
        if len(ys) > 0:
            sy0, sy1, sx0, sx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            crop = contour_img.crop((sx0, sy0, sx1, sy1))
            ty0, ty1 = target_y_range
            desired_h = max(64, ty1 - ty0)
            scale = desired_h / max(1, sy1 - sy0)
            desired_w = max(32, min(target_size - 32, int(round((sx1 - sx0) * scale))))
            resized = crop.resize((desired_w, desired_h), Image.Resampling.NEAREST)
            canvas = Image.new("L", (target_size, target_size), 0)
            canvas.paste(resized, ((target_size - desired_w) // 2, ty0))
            contour_img = canvas.filter(ImageFilter.MaxFilter(5))
        else:
            contour_img = contour_img.resize((target_size, target_size), Image.Resampling.NEAREST)
    else:
        contour_img = contour_img.resize((target_size, target_size), Image.Resampling.NEAREST).filter(
            ImageFilter.MaxFilter(5)
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    contour_img.convert("RGB").save(save_path, format="PNG")
    return save_path


def render_mesh_depth_turnaround(
    mesh_path: Path,
    front_hero_rgba: np.ndarray,
    depth_save_path: Path,
    init_save_path: Path,
    mask_save_path: Path,
    elevation_deg: float = 10.0,
    tile_size: int = 512,
    raster_res: int = 256,
) -> tuple[Path, Path, Path]:
    """Render a 3-view (Front 0° | Side Right 90° | Back 180°) 3D Depth Map + Inpaint Init/Mask sheet.

    Output dimensions: `(tile_size * 3, tile_size)` = `1536 x 512` (exact 64x64 virtual pixels per view at step=8).
    - `depth_save_path`: Continuous 3D depth map (0=bg, 75..255=far..near) with ONE shared scale & ground line across all 3 views.
    - `init_save_path`: Exact Front Hero pasted into Slot 0 (aligned to the exact same vertical span), white in Slots 1 & 2.
    - `mask_save_path`: Black (0) on Slot 0 (freeze Front Hero latent), White (255) on Slots 1 & 2 (generate Side & Back).
    """
    mesh = trimesh.load(mesh_path, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    # Render all 3 views with consistent normalization
    azimuths = (0.0, 90.0, 180.0)
    rendered: list[tuple[np.ndarray, np.ndarray]] = []
    for az in azimuths:
        rot = _rotation_x(elevation_deg) @ _rotation_y(az)
        mask, depth_norm = _rasterize_orthographic_zbuffer(verts @ rot.T, faces, res=raster_res)
        rendered.append((mask, depth_norm))

    # Measure vertical span of Front Hero (non-transparent pixels) to establish unified ground line & height
    f_ys, f_xs = np.nonzero(front_hero_rgba[..., 3] >= 128)
    if len(f_ys) > 0:
        fy0, fy1 = int(f_ys.min()), int(f_ys.max()) + 1
        fx0, fx1 = int(f_xs.min()), int(f_xs.max()) + 1
        fh, fw = fy1 - fy0, fx1 - fx0
    else:
        fy0, fy1, fx0, fx1 = 0, front_hero_rgba.shape[0], 0, front_hero_rgba.shape[1]
        fh, fw = front_hero_rgba.shape[0], front_hero_rgba.shape[1]

    # Target character height inside a 512x512 tile (leave clean top/bottom margins: ~78% of tile_size)
    target_h = int(round(tile_size * 0.78))
    ground_y = int(round(tile_size * 0.90))
    top_y = ground_y - target_h

    # 1. Build Init Sheet (1536x512 RGB, white background) with Front Hero placed cleanly in Slot 0
    sheet_w = tile_size * 3
    init_sheet = Image.new("RGB", (sheet_w, tile_size), (255, 255, 255))
    front_crop = Image.fromarray(front_hero_rgba[fy0:fy1, fx0:fx1], mode="RGBA")
    f_scale = min(target_h / max(1, fh), (tile_size * 0.84) / max(1, fw))
    new_fw = max(16, int(round(fw * f_scale)))
    new_fh = max(16, int(round(fh * f_scale)))
    front_resized = front_crop.resize((new_fw, new_fh), Image.Resampling.NEAREST)
    fx_paste = (tile_size - new_fw) // 2
    fy_paste = ground_y - new_fh
    init_sheet.paste(front_resized, (fx_paste, fy_paste), mask=front_resized)

    # 2. Compute ONE shared 3D scale from Front (0°) mesh height so Side & Back keep exact 3D proportions!
    m0, _ = rendered[0]
    m0_ys = np.nonzero(m0)[0]
    if len(m0_ys) > 0:
        mesh_y0, mesh_y1 = int(m0_ys.min()), int(m0_ys.max()) + 1
        mesh_h = max(1, mesh_y1 - mesh_y0)
    else:
        mesh_y0, mesh_y1, mesh_h = 0, raster_res, raster_res
    shared_scale = new_fh / mesh_h

    # 3. Build 3-View Depth Sheet (1536x512 RGB grayscale: 0=background, 75..255=far..near)
    depth_sheet = Image.new("L", (sheet_w, tile_size), 0)
    for slot_idx, (m, d_norm) in enumerate(rendered):
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        sy0, sy1 = int(ys.min()), int(ys.max()) + 1
        sx0, sx1 = int(xs.min()), int(xs.max()) + 1

        # Map foreground depth [0..1] -> [75..255] so silhouette clearly separates from 0 background
        # while preserving smooth 3D protrusion gradients (horns, helmet dome, nose, pauldrons).
        d_u8 = np.where(m, np.clip(75.0 + d_norm * 180.0, 75, 255), 0).astype(np.uint8)
        d_crop = Image.fromarray(d_u8[sy0:sy1, sx0:sx1], mode="L")
        dw = max(16, min(tile_size - 16, int(round((sx1 - sx0) * shared_scale))))
        dh = max(16, min(tile_size - 16, int(round((sy1 - sy0) * shared_scale))))
        d_resized = d_crop.resize((dw, dh), Image.Resampling.BILINEAR)

        paste_x = slot_idx * tile_size + (tile_size - dw) // 2
        paste_y = ground_y - dh
        depth_sheet.paste(d_resized, (paste_x, paste_y))

    # 4. Build Inpaint Mask (Slot 0 = 0 [KEEP Front], Slots 1 & 2 = 255 [GENERATE Side & Back])
    mask_sheet = Image.new("L", (sheet_w, tile_size), 255)
    mask_arr = np.asarray(mask_sheet, dtype=np.uint8).copy()
    mask_arr[:, :tile_size] = 0
    mask_sheet = Image.fromarray(mask_arr, mode="L")

    for p in (depth_save_path, init_save_path, mask_save_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    depth_sheet.convert("RGB").save(depth_save_path, format="PNG")
    init_sheet.save(init_save_path, format="PNG")
    mask_sheet.convert("RGB").save(mask_save_path, format="PNG")
    return depth_save_path, init_save_path, mask_save_path


def render_mesh_depth_pair(
    mesh_path: Path,
    front_hero_rgba: np.ndarray,
    azimuth_deg: float,
    depth_save_path: Path,
    init_save_path: Path,
    mask_save_path: Path,
    elevation_deg: float = 10.0,
    tile_size: int = 640,
    raster_res: int = 256,
) -> tuple[Path, Path, Path]:
    """Render a 2-slot (Front 0° | Target azimuth°) 3D Depth + Cross-View Inpaint pair (`1280x640`).

    Gives each view a full `640x640` canvas and keeps depth within `[70..235]` (never pure white 255)
    so SDXL Depth ControlNet never blows out foreground regions into white holes.
    """
    mesh = trimesh.load(mesh_path, force="mesh")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    rendered: list[tuple[np.ndarray, np.ndarray]] = []
    for az in (0.0, azimuth_deg):
        rot = _rotation_x(elevation_deg) @ _rotation_y(az)
        mask, depth_norm = _rasterize_orthographic_zbuffer(verts @ rot.T, faces, res=raster_res)
        rendered.append((mask, depth_norm))

    f_ys, f_xs = np.nonzero(front_hero_rgba[..., 3] >= 128)
    if len(f_ys) > 0:
        fy0, fy1 = int(f_ys.min()), int(f_ys.max()) + 1
        fx0, fx1 = int(f_xs.min()), int(f_xs.max()) + 1
        fh, fw = fy1 - fy0, fx1 - fx0
    else:
        fy0, fy1, fx0, fx1 = 0, front_hero_rgba.shape[0], 0, front_hero_rgba.shape[1]
        fh, fw = front_hero_rgba.shape[0], front_hero_rgba.shape[1]

    target_h = int(round(tile_size * 0.78))
    ground_y = int(round(tile_size * 0.90))
    sheet_w = tile_size * 2

    # 1. Init sheet: Slot 0 = exact Front Hero on white, Slot 1 = warm neutral mid-tone (156, 146, 134)
    #    Avoids both pure-white latent washout AND cool-gray steel confusion in rembg!
    init_sheet = Image.new("RGB", (sheet_w, tile_size), (156, 146, 134))
    init_sheet.paste(Image.new("RGB", (tile_size, tile_size), (255, 255, 255)), (0, 0))
    front_crop = Image.fromarray(front_hero_rgba[fy0:fy1, fx0:fx1], mode="RGBA")
    f_scale = min(target_h / max(1, fh), (tile_size * 0.84) / max(1, fw))
    new_fw = max(16, int(round(fw * f_scale)))
    new_fh = max(16, int(round(fh * f_scale)))
    front_resized = front_crop.resize((new_fw, new_fh), Image.Resampling.NEAREST)
    init_sheet.paste(front_resized, ((tile_size - new_fw) // 2, ground_y - new_fh), mask=front_resized)

    # 2. Shared 3D scale from Front (0°) mesh height so target view keeps exact 3D height & ground line
    m0, _ = rendered[0]
    m0_ys = np.nonzero(m0)[0]
    mesh_h = max(1, int(m0_ys.max()) - int(m0_ys.min()) + 1) if len(m0_ys) > 0 else raster_res
    shared_scale = new_fh / mesh_h

    # 3. Depth sheet ([70..235] foreground, 0 background)
    depth_sheet = Image.new("L", (sheet_w, tile_size), 0)
    for slot_idx, (m, d_norm) in enumerate(rendered):
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        sy0, sy1 = int(ys.min()), int(ys.max()) + 1
        sx0, sx1 = int(xs.min()), int(xs.max()) + 1
        d_u8 = np.where(m, np.clip(70.0 + d_norm * 165.0, 70, 235), 0).astype(np.uint8)
        d_crop = Image.fromarray(d_u8[sy0:sy1, sx0:sx1], mode="L")
        dw = max(16, min(tile_size - 16, int(round((sx1 - sx0) * shared_scale))))
        dh = max(16, min(tile_size - 16, int(round((sy1 - sy0) * shared_scale))))
        d_resized = d_crop.resize((dw, dh), Image.Resampling.BILINEAR)
        depth_sheet.paste(d_resized, (slot_idx * tile_size + (tile_size - dw) // 2, ground_y - dh))

    # 4. Inpaint Mask (Slot 0 = 0 [KEEP], Slot 1 = 255 [GENERATE])
    mask_arr = np.full((tile_size, sheet_w), 255, dtype=np.uint8)
    mask_arr[:, :tile_size] = 0
    mask_sheet = Image.fromarray(mask_arr, mode="L")

    for p in (depth_save_path, init_save_path, mask_save_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    depth_sheet.convert("RGB").save(depth_save_path, format="PNG")
    init_sheet.save(init_save_path, format="PNG")
    mask_sheet.convert("RGB").save(mask_save_path, format="PNG")
    return depth_save_path, init_save_path, mask_save_path
