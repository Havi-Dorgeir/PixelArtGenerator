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


def _copy_companion_normal(src_dir: Path, dest_dir: Path, asset_name: str) -> Path | None:
    """Copy a companion *_normal.png from src_dir to dest_dir if present."""
    candidates = [
        src_dir / f"{asset_name}_normal.png",
        src_dir / f"{asset_name}_sheet_normal.png",
        src_dir / f"{asset_name}_tileset_normal.png",
    ]
    normal_src: Path | None = next((p for p in candidates if p.is_file()), None)
    if normal_src is None and src_dir.is_dir():
        found = sorted(src_dir.glob("*_normal.png"))
        normal_src = found[0] if found else None
    if normal_src is None:
        return None
    dst_normal = dest_dir / normal_src.name
    if normal_src.resolve() != dst_normal.resolve():
        shutil.copy2(normal_src, dst_normal)
    return dst_normal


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
    dst_normal = _copy_companion_normal(sheet_path.parent, dest_dir, asset_name)
    if dst_normal is not None:
        result["normal_map"] = dst_normal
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
    result: dict[str, Path] = {"tres": tres_path, "texture": dst_png}
    dst_normal = _copy_companion_normal(tileset_dir, dest_dir, asset_name)
    if dst_normal is not None:
        result["normal_map"] = dst_normal
    return result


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
    dst_normal = _copy_companion_normal(png_path.parent, dest_dir, asset_name)
    if dst_normal is not None:
        result["normal_map"] = dst_normal
    if sockets is not None:
        sock_path = dest_dir / f"{asset_name}_sockets.json"
        sock_path.write_text(json.dumps({"asset": asset_name, "sockets": sockets}, indent=2), encoding="utf-8")
        result["sockets"] = sock_path
    return result


def export_unreal_paper2d(
    asset_dir: Path,
    out_dir: Path | None = None,
    ppu: float = 1.0,
    ue_dest_path: str = "/Game/PixelGen",
) -> dict[str, Path]:
    """Export any spritesheet or tileset for Unreal Engine 5 Paper2D.

    Generates:
      1. Native `.paper2dsprites` JSON Sprite Sheet (drag-and-drop directly into UE5 Content Browser).
      2. Ready-to-run `import_to_ue5.py` Editor Python script that imports the texture with crisp
         Paper2D settings (TF_NEAREST, TMGS_NO_MIPMAPS, TEXTUREGROUP_PIXELS2D) and auto-builds
         all `UPaperSprite` + `UPaperFlipbook` (or `UPaperTileSet`) assets in one click!
      3. Companion `*_sockets.json` if weapon sockets exist.
    """
    asset_dir = asset_dir.resolve()
    tileset_pngs = sorted(asset_dir.glob("*_tileset.png")) if asset_dir.is_dir() else []
    is_tileset = bool(tileset_pngs) or (asset_dir.is_file() and asset_dir.name.endswith("_tileset.png"))

    sockets: list[dict] | None = None
    ue_folder = ue_dest_path.rstrip("/")

    if is_tileset:
        png_path = asset_dir if asset_dir.is_file() else tileset_pngs[0]
        asset_name = png_path.stem[:-8] if png_path.stem.endswith("_tileset") else png_path.stem
        json_path = png_path.parent / f"{asset_name}_tileset.json"
        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
        tile_size = int(meta.get("tile_size", 32))

        dest_dir = (out_dir or (png_path.parent / "unreal")).resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dst_png = dest_dir / png_path.name
        if png_path.resolve() != dst_png.resolve():
            shutil.copy2(png_path, dst_png)
        dst_normal = _copy_companion_normal(png_path.parent, dest_dir, asset_name)
        normal_block = ""
        if dst_normal is not None:
            normal_block = f'''
    norm_task = unreal.AssetImportTask()
    norm_task.filename = r"{dst_normal.as_posix()}"
    norm_task.destination_path = DEST_PATH
    norm_task.destination_name = "T_{asset_name}_Normal"
    norm_task.automated = True
    norm_task.replace_existing = True
    norm_task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([norm_task])

    norm_tex = unreal.EditorAssetLibrary.load_asset(f"{{DEST_PATH}}/T_{asset_name}_Normal")
    if norm_tex:
        norm_tex.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
        norm_tex.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
        norm_tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
        norm_tex.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_PIXELS2D)
        norm_tex.set_editor_property("never_stream", True)
        unreal.EditorAssetLibrary.save_loaded_asset(norm_tex)
        unreal.log(f"[PixelGen] Imported Paper2D Normal Map: {{DEST_PATH}}/T_{asset_name}_Normal")
'''

        py_script = f'''"""Auto-generated UE5 Paper2D TileSet importer for '{asset_name}'.
Run inside Unreal Editor Output Log:
    py "{dst_png.parent.as_posix()}/import_to_ue5.py"
"""
import unreal

PNG_PATH = r"{dst_png.as_posix()}"
DEST_PATH = "{ue_folder}/{asset_name}"
TILE_SIZE = {tile_size}

def run():
    task = unreal.AssetImportTask()
    task.filename = PNG_PATH
    task.destination_path = DEST_PATH
    task.destination_name = "T_{asset_name}"
    task.automated = True
    task.replace_existing = True
    task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

    tex = unreal.EditorAssetLibrary.load_asset(f"{{DEST_PATH}}/T_{asset_name}")
    if tex:
        tex.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
        tex.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_USER_INTERFACE2D)
        tex.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_PIXELS2D)
        tex.set_editor_property("never_stream", True)
        unreal.EditorAssetLibrary.save_loaded_asset(tex)

        factory = unreal.PaperTileSetFactory()
        tileset = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            "TS_{asset_name}", DEST_PATH, unreal.PaperTileSet, factory
        )
        if tileset:
            tileset.set_editor_property("tile_sheet", tex)
            tileset.set_editor_property("tile_size", unreal.IntPoint(TILE_SIZE, TILE_SIZE))
            unreal.EditorAssetLibrary.save_loaded_asset(tileset)
            unreal.log(f"[PixelGen] Imported Paper2D TileSet: {{DEST_PATH}}/TS_{asset_name}")
{normal_block}
if __name__ == "__main__":
    run()
'''
        py_path = dest_dir / "import_to_ue5.py"
        py_path.write_text(py_script, encoding="utf-8")
        result_ts: dict[str, Path] = {"ue5_script": py_path, "texture": dst_png}
        if dst_normal is not None:
            result_ts["normal_map"] = dst_normal
        return result_ts

    # Character / Animated Prop spritesheet
    asset_name, png_path, frames, tags, sockets = _parse_sprite_asset(asset_dir)
    img_w, img_h = Image.open(png_path).size

    dest_dir = (out_dir or (png_path.parent / "unreal")).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst_png = dest_dir / png_path.name
    if png_path.resolve() != dst_png.resolve():
        shutil.copy2(png_path, dst_png)
    dst_normal = _copy_companion_normal(png_path.parent, dest_dir, asset_name)

    # 1. Native UE5 Paper2D `.paper2dsprites` JSON (TexturePacker JSON Hash format supported by UE5 PaperSpriteSheetImporter)
    frame_names: dict[int, str] = {}
    tag_specs: list[dict] = []
    for tag in tags:
        f_from = max(0, int(tag["from"]))
        f_to = min(len(frames) - 1, int(tag["to"]))
        durs = [max(20, int(frames[i]["duration"])) for i in range(f_from, f_to + 1)]
        fps = round(1000.0 / (sum(durs) / max(1, len(durs))), 2)
        names_in_tag: list[str] = []
        for local_i, global_i in enumerate(range(f_from, f_to + 1)):
            sp_name = f"S_{asset_name}_{tag['name']}_{local_i:02d}"
            frame_names[global_i] = sp_name
            names_in_tag.append(sp_name)
        tag_specs.append({"name": tag["name"], "fps": fps, "sprites": names_in_tag})

    p2d_frames: dict[str, dict] = {}
    for i, f in enumerate(frames):
        sp_name = frame_names.get(i, f"S_{asset_name}_{i:02d}")
        p2d_frames[f"{sp_name}.png"] = {
            "frame": {"x": f["x"], "y": f["y"], "w": f["w"], "h": f["h"]},
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {"x": 0, "y": 0, "w": f["w"], "h": f["h"]},
            "sourceSize": {"w": f["w"], "h": f["h"]},
            "pivot": {"x": 0.5, "y": 1.0},  # Bottom-center pivot in Paper2D JSON
        }

    p2d_doc = {
        "frames": p2d_frames,
        "meta": {
            "app": "PixelArtGenerator",
            "version": "1.0",
            "image": dst_png.name,
            "format": "RGBA8888",
            "size": {"w": img_w, "h": img_h},
            "scale": str(ppu),
        },
    }
    p2d_path = dest_dir / f"{asset_name}.paper2dsprites"
    p2d_path.write_text(json.dumps(p2d_doc, indent=2), encoding="utf-8")

    # 2. Ready-to-run UE5 Editor Python script (imports .paper2dsprites, sets Pixel2D texture flags, builds all UPaperFlipbooks)
    tags_json = json.dumps(tag_specs, indent=2)
    normal_block = ""
    if dst_normal is not None:
        normal_block = f'''
    # Import companion pixel-art normal map with TC_NORMALMAP + Nearest + No Mipmaps
    norm_task = unreal.AssetImportTask()
    norm_task.filename = r"{dst_normal.as_posix()}"
    norm_task.destination_path = DEST_PATH
    norm_task.destination_name = "T_{asset_name}_Normal"
    norm_task.automated = True
    norm_task.replace_existing = True
    norm_task.save = True
    tools.import_asset_tasks([norm_task])

    norm_tex = unreal.EditorAssetLibrary.load_asset(f"{{DEST_PATH}}/T_{asset_name}_Normal")
    if norm_tex:
        norm_tex.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
        norm_tex.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
        norm_tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
        norm_tex.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_PIXELS2D)
        norm_tex.set_editor_property("never_stream", True)
        unreal.EditorAssetLibrary.save_loaded_asset(norm_tex)
        unreal.log(f"[PixelGen] Imported Paper2D Normal Map: {{DEST_PATH}}/T_{asset_name}_Normal")
'''
    py_script = f'''"""Auto-generated UE5 Paper2D SpriteSheet + Flipbook importer for '{asset_name}'.
Run inside Unreal Editor Output Log:
    py "{dest_dir.as_posix()}/import_to_ue5.py"
"""
import unreal

SPRITESHEET_JSON = r"{p2d_path.as_posix()}"
DEST_PATH = "{ue_folder}/{asset_name}"
FLIPBOOK_TAGS = {tags_json}

def run():
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    task = unreal.AssetImportTask()
    task.filename = SPRITESHEET_JSON
    task.destination_path = DEST_PATH
    task.automated = True
    task.replace_existing = True
    task.save = True
    tools.import_asset_tasks([task])

    # Apply crisp Paper2D pixel-art texture settings (Nearest filter, No Mipmaps)
    for asset_path in unreal.EditorAssetLibrary.list_assets(DEST_PATH, recursive=True):
        obj = unreal.EditorAssetLibrary.load_asset(asset_path)
        if isinstance(obj, unreal.Texture2D):
            obj.set_editor_property("filter", unreal.TextureFilter.TF_NEAREST)
            obj.set_editor_property("mip_gen_settings", unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS)
            obj.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_USER_INTERFACE2D)
            obj.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_PIXELS2D)
            obj.set_editor_property("never_stream", True)
            unreal.EditorAssetLibrary.save_loaded_asset(obj)
{normal_block}
    # Index imported UPaperSprite assets by short name
    sprites_by_name = {{}}
    for asset_path in unreal.EditorAssetLibrary.list_assets(DEST_PATH, recursive=True):
        obj = unreal.EditorAssetLibrary.load_asset(asset_path)
        if isinstance(obj, unreal.PaperSprite):
            sprites_by_name[obj.get_name()] = obj

    # Auto-build UPaperFlipbook for every animation tag
    fb_factory = unreal.PaperFlipbookFactory()
    for tag in FLIPBOOK_TAGS:
        fb_name = f"FB_{asset_name}_{{tag['name']}}"
        fb_full = f"{{DEST_PATH}}/{{fb_name}}"
        if unreal.EditorAssetLibrary.does_asset_exist(fb_full):
            unreal.EditorAssetLibrary.delete_asset(fb_full)
        fb = tools.create_asset(fb_name, DEST_PATH, unreal.PaperFlipbook, fb_factory)
        if not fb:
            continue
        fb.set_editor_property("frames_per_second", float(tag["fps"]))
        key_frames = []
        for sp_name in tag["sprites"]:
            sp = sprites_by_name.get(sp_name)
            if sp:
                kf = unreal.PaperFlipbookKeyFrame()
                kf.set_editor_property("sprite", sp)
                kf.set_editor_property("frame_run", 1)
                key_frames.append(kf)
        if key_frames:
            fb.set_editor_property("key_frames", key_frames)
            unreal.EditorAssetLibrary.save_loaded_asset(fb)
            unreal.log(f"[PixelGen] Built PaperFlipbook: {{fb_full}} ({{len(key_frames)}}f @ {{tag['fps']}} fps)")

if __name__ == "__main__":
    run()
'''
    py_path = dest_dir / "import_to_ue5.py"
    py_path.write_text(py_script, encoding="utf-8")

    result: dict[str, Path] = {
        "paper2dsprites": p2d_path,
        "ue5_script": py_path,
        "texture": dst_png,
    }
    if dst_normal is not None:
        result["normal_map"] = dst_normal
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
    """Unified dispatcher for Godot 4, Unity, and Unreal Engine 5 Paper2D exports."""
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
    if eng in ("unreal", "ue", "ue5", "paper2d"):
        return export_unreal_paper2d(asset_dir, out_dir=out_dir)

    raise ValueError(f"Unsupported engine '{engine}'. Supported: godot, unity, unreal")
