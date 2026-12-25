"""Deterministic game-engine exporters (Godot 4 .tres SpriteFrames/TileSet & Unity .png.meta)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image


_NON_LOOPING_PREFIXES = ("attack", "cast", "hit", "death", "die", "hurt")

# Godot 4 Terrain peering bits for our 3x3 autotile grid (rows 0..2, cols 0..2)
# 0 = matches terrain 0 (overlay)
_GODOT_3X3_PEERING: dict[tuple[int, int], tuple[str, ...]] = {
    (0, 0): ("right_side", "bottom_right_corner", "bottom_side"),
    (1, 0): ("left_side", "right_side", "bottom_left_corner", "bottom_side", "bottom_right_corner"),
    (2, 0): ("left_side", "bottom_left_corner", "bottom_side"),
    (0, 1): ("top_side", "top_right_corner", "right_side", "bottom_right_corner", "bottom_side"),
    (1, 1): (
        "top_left_corner", "top_side", "top_right_corner",
        "left_side", "right_side",
        "bottom_left_corner", "bottom_side", "bottom_right_corner",
    ),
    (2, 1): ("top_left_corner", "top_side", "left_side", "bottom_left_corner", "bottom_side"),
    (0, 2): ("top_side", "top_right_corner", "right_side"),
    (1, 2): ("top_left_corner", "top_side", "top_right_corner", "left_side", "right_side"),
    (2, 2): ("top_left_corner", "top_side", "left_side"),
}


def _should_loop(tag_name: str) -> bool:
    low = tag_name.lower().strip()
    return not any(low.startswith(p) for p in _NON_LOOPING_PREFIXES)


def _deterministic_guid(seed_text: str) -> str:
    return hashlib.md5(seed_text.encode("utf-8")).hexdigest()


def _parse_sprite_asset(asset_dir: Path) -> tuple[str, Path, list[dict], list[dict], list[dict] | None]:
    """Return (asset_name, sheet_png_path, frame_rects, tags, sockets)."""
    asset_dir = asset_dir.resolve()
    if asset_dir.is_file():
        sheet_path = asset_dir
        parent = sheet_path.parent
    else:
        sheets = sorted(asset_dir.glob("*_sheet.png"))
        if not sheets:
            raise FileNotFoundError(f"No *_sheet.png found in {asset_dir}")
        sheet_path = sheets[0]
        parent = asset_dir

    stem = sheet_path.stem
    asset_name = stem[:-6] if stem.endswith("_sheet") else stem
    cand_json = parent / f"{asset_name}.json"
    atlas_path: Path | None = cand_json if cand_json.is_file() else None
    if atlas_path is None:
        jsons = [p for p in sorted(parent.glob("*.json")) if p.name != "manifest.json" and not p.name.endswith("_sockets.json")]
        atlas_path = jsons[0] if jsons else None

    sheet_im = Image.open(sheet_path)
    sw, sh = sheet_im.size
    frames: list[dict] = []
    tags: list[dict] = []
    sockets: list[dict] | None = None

    if atlas_path is not None and atlas_path.is_file():
        data = json.loads(atlas_path.read_text(encoding="utf-8"))
        raw_frames = data.get("frames", [])
        entries = list(raw_frames.values()) if isinstance(raw_frames, dict) else list(raw_frames)
        for entry in entries:
            rect = entry["frame"]
            frames.append(
                {
                    "x": int(rect["x"]),
                    "y": int(rect["y"]),
                    "w": int(rect["w"]),
                    "h": int(rect["h"]),
                    "duration": int(entry.get("duration", 150)),
                }
            )
        for ft in data.get("meta", {}).get("frameTags", []):
            tags.append(
                {
                    "name": str(ft["name"]),
                    "from": int(ft["from"]),
                    "to": int(ft["to"]),
                }
            )
        if isinstance(data.get("sockets"), list):
            sockets = data["sockets"]

    if not frames:
        fw = fh = sh
        n = max(1, sw // max(1, fw))
        for i in range(n):
            frames.append({"x": i * fw, "y": 0, "w": fw, "h": fh, "duration": 150})
    if not tags:
        tags = [{"name": "default", "from": 0, "to": len(frames) - 1}]

    return asset_name, sheet_path, frames, tags, sockets


def export_godot_spriteframes(
    asset_dir: Path,
    out_dir: Path | None = None,
    res_prefix: str = "res://",
) -> dict[str, Path]:
    """Export any PixelArtGenerator character/prop into a ready-to-use Godot 4 SpriteFrames (.tres)."""
    asset_name, sheet_path, frames, tags, sockets = _parse_sprite_asset(asset_dir)
    dest_dir = (out_dir or (sheet_path.parent / "godot")).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    dst_png = dest_dir / sheet_path.name
    if sheet_path.resolve() != dst_png.resolve():
        shutil.copy2(sheet_path, dst_png)

    prefix = res_prefix if res_prefix.endswith("://") else (res_prefix.rstrip("/") + "/")
    tex_res_path = f"{prefix}{dst_png.name}"
    load_steps = len(frames) + 2

    lines: list[str] = [
        f'[gd_resource type="SpriteFrames" load_steps={load_steps} format=3]',
        "",
        f'[ext_resource type="Texture2D" path="{tex_res_path}" id="1_sheet"]',
        "",
    ]

    for idx, f in enumerate(frames):
        lines.append(f'[sub_resource type="AtlasTexture" id="AtlasTexture_{idx}"]')
        lines.append('atlas = ExtResource("1_sheet")')
        lines.append(f'region = Rect2({f["x"]}, {f["y"]}, {f["w"]}, {f["h"]})')
        lines.append("")

    lines.append("[resource]")
    anim_blocks: list[str] = []
    for tag in tags:
        f_from = max(0, int(tag["from"]))
        f_to = min(len(frames) - 1, int(tag["to"]))
        durs = [max(20, int(frames[i]["duration"])) for i in range(f_from, f_to + 1)]
        avg_ms = sum(durs) / max(1, len(durs))
        fps = round(1000.0 / avg_ms, 2)
        loop_str = "true" if _should_loop(tag["name"]) else "false"

        frame_items: list[str] = []
        for i in range(f_from, f_to + 1):
            rel_dur = round(max(20, int(frames[i]["duration"])) / avg_ms, 3)
            frame_items.append(
                '{\n'
                f'"duration": {rel_dur},\n'
                f'"texture": SubResource("AtlasTexture_{i}")\n'
                '}'
            )
        frames_joined = ", ".join(frame_items)
        anim_blocks.append(
            "{\n"
            f'"frames": [{frames_joined}],\n'
            f'"loop": {loop_str},\n'
            f'"name": &"{tag["name"]}",\n'
            f'"speed": {fps}\n'
            "}"
        )

    lines.append("animations = [" + ", ".join(anim_blocks) + "]")
    lines.append("")

    tres_path = dest_dir / f"{asset_name}_spriteframes.tres"
    tres_path.write_text("\n".join(lines), encoding="utf-8")

    result: dict[str, Path] = {"tres": tres_path, "texture": dst_png}
    if sockets is not None:
        sock_path = dest_dir / f"{asset_name}_sockets.json"
        sock_path.write_text(json.dumps({"asset": asset_name, "sockets": sockets}, indent=2), encoding="utf-8")
        result["sockets"] = sock_path
    return result


def export_godot_tileset(
    tileset_dir: Path,
    out_dir: Path | None = None,
    res_prefix: str = "res://",
) -> dict[str, Path]:
    """Export a seamless 4x4 (3x3 autotile) tileset into a Godot 4 TileSet (.tres) with Terrain peering bits."""
    tileset_dir = tileset_dir.resolve()
    pngs = sorted(tileset_dir.glob("*_tileset.png"))
    if not pngs:
        raise FileNotFoundError(f"No *_tileset.png found in {tileset_dir}")
    png_path = pngs[0]
    asset_name = png_path.stem[:-8] if png_path.stem.endswith("_tileset") else png_path.stem
    json_path = tileset_dir / f"{asset_name}_tileset.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing tileset metadata JSON: {json_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    tile_size = int(meta.get("tile_size", 32))
    cols = int(meta.get("cols", 4))
    rows = int(meta.get("rows", 4))

    dest_dir = (out_dir or (tileset_dir / "godot")).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst_png = dest_dir / png_path.name
    if png_path.resolve() != dst_png.resolve():
        shutil.copy2(png_path, dst_png)

    prefix = res_prefix if res_prefix.endswith("://") else (res_prefix.rstrip("/") + "/")
    tex_res_path = f"{prefix}{dst_png.name}"

    lines: list[str] = [
        '[gd_resource type="TileSet" load_steps=3 format=3]',
        "",
        f'[ext_resource type="Texture2D" path="{tex_res_path}" id="1_tiles"]',
        "",
        '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_0"]',
        'texture = ExtResource("1_tiles")',
        f"texture_region_size = Vector2i({tile_size}, {tile_size})",
    ]

    for r in range(rows):
        for c in range(cols):
            lines.append(f"{c}:{r}/0 = 0")
            if (c, r) in _GODOT_3X3_PEERING:
                lines.append(f"{c}:{r}/0/terrain_set = 0")
                lines.append(f"{c}:{r}/0/terrain = 0")
                for bit in _GODOT_3X3_PEERING[(c, r)]:
                    lines.append(f"{c}:{r}/0/terrains_peering_bit/{bit} = 0")

    lines.extend(
        [
            "",
            "[resource]",
            f"tile_size = Vector2i({tile_size}, {tile_size})",
            "terrain_set_0/mode = 0",
            'terrain_set_0/terrain_0/name = "Overlay"',
            "terrain_set_0/terrain_0/color = Color(0.35, 0.72, 0.35, 1)",
            'sources/0 = SubResource("TileSetAtlasSource_0")',
            "",
        ]
    )

    tres_path = dest_dir / f"{asset_name}_tileset.tres"
    tres_path.write_text("\n".join(lines), encoding="utf-8")
    return {"tres": tres_path, "texture": dst_png}


def export_unity_sprite_meta(
    asset_dir: Path,
    out_dir: Path | None = None,
    ppu: int = 32,
    pivot: tuple[float, float] | None = None,
) -> dict[str, Path]:
    """Export any spritesheet or tileset with a Unity TextureImporter .png.meta (Point filter, Multiple slices)."""
    asset_dir = asset_dir.resolve()
    tileset_pngs = sorted(asset_dir.glob("*_tileset.png")) if asset_dir.is_dir() else []
    is_tileset = bool(tileset_pngs) or (asset_dir.is_file() and asset_dir.name.endswith("_tileset.png"))

    slices: list[dict] = []
    sockets: list[dict] | None = None

    if is_tileset:
        png_path = asset_dir if asset_dir.is_file() else tileset_pngs[0]
        asset_name = png_path.stem[:-8] if png_path.stem.endswith("_tileset") else png_path.stem
        json_path = png_path.parent / f"{asset_name}_tileset.json"
        img_w, img_h = Image.open(png_path).size
        px_pivot = pivot if pivot is not None else (0.5, 0.5)
        if json_path.is_file():
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            for tname, tinfo in meta.get("tiles", {}).items():
                x, y, w, h = int(tinfo["x"]), int(tinfo["y"]), int(tinfo["w"]), int(tinfo["h"])
                slices.append(
                    {
                        "name": f"{asset_name}_{tname}",
                        "x": x,
                        "y": img_h - (y + h),  # Unity Texture2D Y=0 is bottom!
                        "w": w,
                        "h": h,
                    }
                )
        else:
            ts = 32
            for r in range(img_h // ts):
                for c in range(img_w // ts):
                    slices.append(
                        {
                            "name": f"{asset_name}_{c}_{r}",
                            "x": c * ts,
                            "y": img_h - ((r + 1) * ts),
                            "w": ts,
                            "h": ts,
                        }
                    )
    else:
        asset_name, png_path, frames, tags, sockets = _parse_sprite_asset(asset_dir)
        img_w, img_h = Image.open(png_path).size
        px_pivot = pivot if pivot is not None else (0.5, 0.0)  # Bottom-center for characters

        frame_names: dict[int, str] = {}
        for tag in tags:
            f_from = max(0, int(tag["from"]))
            f_to = min(len(frames) - 1, int(tag["to"]))
            for local_i, global_i in enumerate(range(f_from, f_to + 1)):
                frame_names[global_i] = f"{asset_name}_{tag['name']}_{local_i}"

        for i, f in enumerate(frames):
            x, y, w, h = int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"])
            slices.append(
                {
                    "name": frame_names.get(i, f"{asset_name}_{i}"),
                    "x": x,
                    "y": img_h - (y + h),  # Unity bottom-up Y!
                    "w": w,
                    "h": h,
                }
            )

    dest_dir = (out_dir or (png_path.parent / "unity")).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst_png = dest_dir / png_path.name
    if png_path.resolve() != dst_png.resolve():
        shutil.copy2(png_path, dst_png)

    guid = _deterministic_guid(f"pixelgen:{asset_name}:{dst_png.name}")
    piv_x, piv_y = px_pivot

    # Build valid Unity TextureImporter YAML (.png.meta)
    name_id_lines: list[str] = []
    sprite_lines: list[str] = []
    for idx, sl in enumerate(slices):
        internal_id = 1000000 + idx * 101
        sprite_id = _deterministic_guid(f"{guid}:{sl['name']}:{idx}")
        name_id_lines.append(f"      - first:")
        name_id_lines.append(f"          213: {internal_id}")
        name_id_lines.append(f"        second: {sl['name']}")

        sprite_lines.extend(
            [
                "      - serializedVersion: 2",
                f"        name: {sl['name']}",
                "        rect:",
                "          serializedVersion: 2",
                f"          x: {sl['x']}",
                f"          y: {sl['y']}",
                f"          width: {sl['w']}",
                f"          height: {sl['h']}",
                "        alignment: 9",
                f"        pivot: {{x: {piv_x}, y: {piv_y}}}",
                "        border: {x: 0, y: 0, z: 0, w: 0}",
                "        outline: []",
                "        physicsShape: []",
                "        tessellationDetail: 0",
                "        bones: []",
                f"        spriteID: {sprite_id}",
                f"        internalID: {internal_id}",
                "        vertices: []",
                "        indices: ",
                "        edges: []",
                "        weights: []",
            ]
        )

    meta_lines = [
        "fileFormatVersion: 2",
        f"guid: {guid}",
        "TextureImporter:",
        "  internalIDToNameTable:",
        *name_id_lines,
        "  externalObjects: {}",
        "  serializedVersion: 12",
        "  mipmaps:",
        "    mipMapMode: 0",
        "    enableMipMap: 0",
        "    sRGBTexture: 1",
        "    linearTexture: 0",
        "    fadeOut: 0",
        "    borderMipMap: 0",
        "    mipMapsPreserveCoverage: 0",
        "    alphaTestReferenceValue: 0.5",
        "    mipMapFadeDistanceStart: 1",
        "    mipMapFadeDistanceEnd: 3",
        "  textureFormat: 1",
        "  maxTextureSize: 2048",
        "  textureSettings:",
        "    serializedVersion: 2",
        "    filterMode: 0",
        "    aniso: 1",
        "    mipBias: 0",
        "    wrapU: 1",
        "    wrapV: 1",
        "    wrapW: 1",
        "  nPOTScale: 0",
        "  alphaIsTransparency: 1",
        "  textureType: 8",
        "  textureShape: 1",
        "  spriteMode: 2",
        f"  spritePixelsToUnits: {int(ppu)}",
        "  spriteBorder: {x: 0, y: 0, z: 0, w: 0}",
        f"  spritePivot: {{x: {piv_x}, y: {piv_y}}}",
        "  spriteGenerateFallbackPhysicsShape: 0",
        "  textureCompression: 0",
        "  spriteSheet:",
        "    serializedVersion: 2",
        "    sprites:",
        *sprite_lines,
        "    outline: []",
        "    physicsShape: []",
        "    bones: []",
        f"    spriteID: {guid}",
        "    internalID: 0",
        "    vertices: []",
        "    indices: ",
        "    edges: []",
        "    weights: []",
        "  userData: ",
        "  assetBundleName: ",
        "  assetBundleVariant: ",
        "",
    ]

    meta_path = dest_dir / f"{dst_png.name}.meta"
    meta_path.write_text("\n".join(meta_lines), encoding="utf-8")

    result: dict[str, Path] = {"meta": meta_path, "texture": dst_png}
    if sockets is not None:
        sock_path = dest_dir / f"{asset_name}_sockets.json"
        sock_path.write_text(json.dumps({"asset": asset_name, "sockets": sockets}, indent=2), encoding="utf-8")
        result["sockets"] = sock_path
    return result


def export_for_engine(
    asset_dir: Path,
    engine: str,
    *,
    out_dir: Path | None = None,
    ppu: int = 32,
    res_prefix: str = "res://",
) -> dict[str, Path]:
    """Unified dispatcher for Godot 4 and Unity exports (auto-detects spritesheet vs tileset)."""
    eng = engine.lower().strip()
    asset_dir = asset_dir.resolve()
    is_tileset = (asset_dir.is_dir() and bool(list(asset_dir.glob("*_tileset.png")))) or (
        asset_dir.is_file() and asset_dir.name.endswith("_tileset.png")
    )

    if eng in ("godot", "godot4"):
        if is_tileset:
            return export_godot_tileset(asset_dir, out_dir=out_dir, res_prefix=res_prefix)
        return export_godot_spriteframes(asset_dir, out_dir=out_dir, res_prefix=res_prefix)
    if eng == "unity":
        return export_unity_sprite_meta(asset_dir, out_dir=out_dir, ppu=ppu)

    raise ValueError(f"Unsupported engine '{engine}'. Supported: godot, unity")
