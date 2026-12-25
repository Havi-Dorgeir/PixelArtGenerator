"""Master texture atlas shelf-packer and crisp zero-ghosting animated GIF exporter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _next_pow2(value: int) -> int:
    """Return the smallest power of two >= max(1, value)."""
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _parse_hex_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color '{hex_color}'")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _find_sheet_and_json(asset_dir: Path) -> tuple[Path, Path | None]:
    """Locate the primary *_sheet.png or *_tileset.png and its companion JSON in `asset_dir`."""
    sheets = sorted(asset_dir.glob("*_sheet.png"))
    tilesets = sorted(asset_dir.glob("*_tileset.png"))
    candidates = sheets if sheets else tilesets
    if not candidates:
        raise FileNotFoundError(
            f"No '*_sheet.png' or '*_tileset.png' found in '{asset_dir}'"
        )
    image_path = candidates[0]
    stem = image_path.stem

    json_candidates: list[Path] = []
    if stem.endswith("_sheet"):
        json_candidates.append(asset_dir / f"{stem[:-6]}.json")
    json_candidates.append(asset_dir / f"{stem}.json")
    if stem.endswith("_tileset"):
        json_candidates.append(asset_dir / f"{stem[:-8]}.json")

    for jc in json_candidates:
        if jc.is_file():
            return image_path, jc

    # Fallback: any non-manifest JSON in the directory
    for jc in sorted(asset_dir.glob("*.json")):
        if jc.name != "manifest.json":
            return image_path, jc
    return image_path, None


def _extract_frame_rects(
    image: Image.Image, meta_json: dict[str, Any] | None
) -> list[tuple[tuple[int, int, int, int], int]]:
    """Extract list of ((x, y, w, h), duration_ms) from companion JSON or fall back to full image."""
    if meta_json:
        frames_obj = meta_json.get("frames")
        if isinstance(frames_obj, list) and frames_obj:
            rects: list[tuple[tuple[int, int, int, int], int]] = []
            for entry in frames_obj:
                fr = entry.get("frame", entry)
                rect = (int(fr["x"]), int(fr["y"]), int(fr["w"]), int(fr["h"]))
                dur = int(entry.get("duration", 120))
                rects.append((rect, dur))
            return rects
        if isinstance(frames_obj, dict) and frames_obj:
            rects = []
            for entry in frames_obj.values():
                fr = entry.get("frame", entry)
                rect = (int(fr["x"]), int(fr["y"]), int(fr["w"]), int(fr["h"]))
                dur = int(entry.get("duration", 120))
                rects.append((rect, dur))
            return rects

        tiles_obj = meta_json.get("tiles")
        if isinstance(tiles_obj, dict) and tiles_obj:
            rects = []
            for entry in tiles_obj.values():
                rect = (
                    int(entry["x"]),
                    int(entry["y"]),
                    int(entry["w"]),
                    int(entry["h"]),
                )
                rects.append((rect, 120))
            return rects

    w, h = image.size
    return [((0, 0, w, h), 120)]


def _shelf_layout(
    items: list[tuple[str, Image.Image]],
    atlas_w: int,
    padding: int,
) -> tuple[dict[str, tuple[int, int, int, int]], int] | None:
    """Pack height-sorted frames into shelves of width `atlas_w` with `padding` gaps."""
    placements: dict[str, tuple[int, int, int, int]] = {}
    cursor_x = padding
    cursor_y = padding
    shelf_h = 0

    for key, img in items:
        fw, fh = img.size
        if fw + 2 * padding > atlas_w:
            return None
        if cursor_x + fw + padding > atlas_w:
            cursor_y += shelf_h + padding
            cursor_x = padding
            shelf_h = 0
        placements[key] = (cursor_x, cursor_y, fw, fh)
        cursor_x += fw + padding
        if fh > shelf_h:
            shelf_h = fh

    used_h = cursor_y + shelf_h + padding
    return placements, used_h


def pack_master_atlas(
    asset_dirs: list[Path],
    out_dir: Path,
    name: str = "master_atlas",
    padding: int = 1,
) -> dict[str, Path]:
    """Shelf-pack frames from multiple asset directories into a compact POT RGBA atlas PNG + JSON.

    `padding` transparent pixels separate every frame to prevent texture bleeding in
    UE5, Godot, and Unity.
    """
    if padding < 0:
        raise ValueError(f"padding must be >= 0, got {padding}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    frames: list[tuple[str, Image.Image]] = []
    for raw_dir in asset_dirs:
        asset_dir = Path(raw_dir)
        image_path, json_path = _find_sheet_and_json(asset_dir)
        with Image.open(image_path) as raw_sheet:
            sheet = raw_sheet.convert("RGBA")
        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path else None
        rects = _extract_frame_rects(sheet, meta)
        asset_prefix = asset_dir.name
        for idx, ((x, y, w, h), _dur) in enumerate(rects):
            crop = sheet.crop((x, y, x + w, y + h))
            frames.append((f"{asset_prefix}_f{idx}", crop))

    if not frames:
        raise ValueError("No frames collected from asset_dirs")

    # Sort tallest-first for tight shelf utilization
    sorted_frames = sorted(
        frames, key=lambda kv: (-kv[1].size[1], -kv[1].size[0], kv[0])
    )
    max_fw = max(img.size[0] for _, img in sorted_frames)
    total_area = sum(
        (img.size[0] + padding) * (img.size[1] + padding) for _, img in sorted_frames
    )

    min_w = _next_pow2(max_fw + 2 * padding)
    ideal_w = _next_pow2(max(min_w, int(math.ceil(math.sqrt(total_area)))))

    # Evaluate candidate power-of-two widths to pick the smallest POT canvas area
    candidate_widths = sorted({min_w, ideal_w, ideal_w * 2, max(min_w, ideal_w // 2)})
    best_solution: tuple[int, int, dict[str, tuple[int, int, int, int]]] | None = None
    for cand_w in candidate_widths:
        if cand_w < min_w:
            continue
        layout = _shelf_layout(sorted_frames, cand_w, padding)
        if layout is None:
            continue
        placements, used_h = layout
        pot_h = _next_pow2(used_h)
        area = cand_w * pot_h
        if best_solution is None or area < (best_solution[0] * best_solution[1]):
            best_solution = (cand_w, pot_h, placements)

    assert best_solution is not None
    atlas_w, atlas_h, placements = best_solution

    atlas_img = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    frame_lookup = dict(frames)
    frames_meta: dict[str, dict[str, int]] = {}

    # Preserve original asset/frame ordering in output JSON
    for key, _ in frames:
        px, py, fw, fh = placements[key]
        atlas_img.paste(frame_lookup[key], (px, py))
        frames_meta[key] = {"x": px, "y": py, "w": fw, "h": fh}

    png_path = out_path / f"{name}.png"
    json_path = out_path / f"{name}.json"

    atlas_img.save(png_path, format="PNG")
    payload = {
        "meta": {
            "image": png_path.name,
            "size": {"w": atlas_w, "h": atlas_h},
            "count": len(frames_meta),
        },
        "frames": frames_meta,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"atlas_png": png_path, "atlas_json": json_path}


def _quantize_frame_transparent(frame_rgba: Image.Image) -> Image.Image:
    """Quantize an RGBA frame to P-mode with index 0 reserved for transparency (zero dithering)."""
    arr = np.asarray(frame_rgba, dtype=np.uint8)
    alpha = arr[..., 3]
    opaque_mask = alpha >= 128

    if not np.any(opaque_mask):
        empty = Image.new("P", frame_rgba.size, 0)
        empty.putpalette([0, 0, 0] * 256)
        return empty

    rgb_img = frame_rgba.convert("RGB")
    q = rgb_img.quantize(
        colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    q_arr = np.asarray(q, dtype=np.uint8)
    raw_pal = q.getpalette() or [0] * 768

    # Shift opaque palette indices by +1 so index 0 is strictly transparent
    out_indices = np.where(opaque_mask, q_arr + np.uint8(1), np.uint8(0))
    shifted_pal = [0, 0, 0] + raw_pal[: 255 * 3]
    if len(shifted_pal) < 768:
        shifted_pal.extend([0] * (768 - len(shifted_pal)))

    out_p = Image.fromarray(out_indices, mode="P")
    out_p.putpalette(shifted_pal)
    return out_p


def export_animated_gif(
    asset_dir: Path,
    out_path: Path | None = None,
    tag_name: str | None = None,
    scale: int = 6,
    bg_hex: str | None = "#181620",
) -> Path:
    """Export a crisp nearest-neighbor scaled, zero-ghosting animated GIF from an asset directory."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")

    src_dir = Path(asset_dir)
    sheet_path, json_path = _find_sheet_and_json(src_dir)
    with Image.open(sheet_path) as raw_sheet:
        sheet = raw_sheet.convert("RGBA")
    meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path else None
    all_rects = _extract_frame_rects(sheet, meta)

    frame_tags: list[dict[str, Any]] = []
    if meta and isinstance(meta.get("meta"), dict):
        raw_tags = meta["meta"].get("frameTags")
        if isinstance(raw_tags, list):
            frame_tags = raw_tags

    selected_tag: str | None = None
    indices: list[int]
    if tag_name is not None:
        matched = next((t for t in frame_tags if t.get("name") == tag_name), None)
        if matched is None:
            available = [str(t.get("name")) for t in frame_tags]
            raise ValueError(
                f"Tag '{tag_name}' not found in {src_dir}. Available tags: {available}"
            )
        selected_tag = str(matched["name"])
        start, end = int(matched["from"]), int(matched["to"])
        indices = list(range(start, end + 1))
        direction = str(matched.get("direction", "forward")).lower()
        if direction == "reverse":
            indices.reverse()
        elif direction == "pingpong" and len(indices) > 2:
            indices = indices + indices[-2:0:-1]
    elif frame_tags:
        first_tag = frame_tags[0]
        selected_tag = str(first_tag.get("name", "")) or None
        start, end = int(first_tag["from"]), int(first_tag["to"])
        indices = list(range(start, end + 1))
    else:
        indices = list(range(len(all_rects)))

    if not indices:
        raise ValueError(f"No frames selected for GIF export from '{src_dir}'")

    if out_path is None:
        tag_suffix = f"_{selected_tag}" if selected_tag else ""
        dest = src_dir / f"{src_dir.name}{tag_suffix}.gif"
    else:
        dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    bg_rgb = _parse_hex_rgb(bg_hex) if bg_hex is not None else None
    p_frames: list[Image.Image] = []
    durations: list[int] = []

    for idx in indices:
        (x, y, w, h), dur_ms = all_rects[idx]
        frame = sheet.crop((x, y, x + w, y + h))
        if scale > 1:
            frame = frame.resize(
                (w * scale, h * scale), resample=Image.Resampling.NEAREST
            )

        if bg_rgb is not None:
            backdrop = Image.new("RGBA", frame.size, (*bg_rgb, 255))
            composited = Image.alpha_composite(backdrop, frame).convert("RGB")
            p_frame = composited.convert(
                "P", palette=Image.Palette.ADAPTIVE, colors=256, dither=Image.Dither.NONE
            )
        else:
            p_frame = _quantize_frame_transparent(frame)

        p_frames.append(p_frame)
        durations.append(max(20, int(dur_ms)))

    save_kwargs: dict[str, Any] = {
        "format": "GIF",
        "save_all": True,
        "append_images": p_frames[1:],
        "loop": 0,
        "duration": durations,
        "disposal": 2,
        "optimize": False,
    }
    if bg_rgb is None:
        save_kwargs["transparency"] = 0

    p_frames[0].save(dest, **save_kwargs)
    return dest
