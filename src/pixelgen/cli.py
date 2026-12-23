"""Clean Data-Driven CLI for pixelgen (delegates execution to PipelineRunner)."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

from pixelgen.aseprite import export_to_aseprite
from pixelgen.batch import run_batch
from pixelgen.comfy import ARCHETYPES, build_sdxl_hero_workflow, ensure_comfy_running
from pixelgen.config import PipelineConfig
from pixelgen.models import (
    AnimationTag,
    BgRemoveMode,
    OutlineMode,
    PaletteMode,
    PaletteSpec,
    PivotMode,
    SanitizerConfig,
    SpriteSpec,
)
from pixelgen.presets import list_style_presets, load_style_preset
from pixelgen.runner import AssetRecipe, PipelineRunner, RecipeMode
from pixelgen.sanitizer import sanitize_spritesheet


def _parse_palette_args(args: argparse.Namespace) -> PaletteSpec | None:
    if getattr(args, "palette_mode", None) is None and getattr(args, "palette", None) is None:
        return None
    pal_arg = getattr(args, "palette", None)
    mode_arg = getattr(args, "palette_mode", None)
    max_colors = getattr(args, "max_colors", 24)
    dither = getattr(args, "dither", False)
    expand_thr = getattr(args, "expand_threshold", 0.075)

    if mode_arg:
        mode = PaletteMode(mode_arg)
    elif pal_arg and pal_arg.lower() == "auto":
        mode = PaletteMode.AUTO
    elif pal_arg:
        mode = PaletteMode.STRICT
    else:
        mode = PaletteMode.AUTO

    inline_colors: list[str] | None = None
    base_name: str | None = None
    if pal_arg and pal_arg.lower() != "auto":
        if "," in pal_arg:
            inline_colors = [c.strip() for c in pal_arg.split(",") if c.strip()]
        else:
            base_name = pal_arg

    return PaletteSpec(
        mode=mode,
        base=base_name,
        colors=inline_colors,
        max_colors=max_colors,
        expand_threshold=expand_thr,
        dither=dither,
    )


def _add_palette_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--palette",
        default=None,
        help="Palette name (e.g. downwell_3, vampire_32), .hex path, comma-separated hex list, or 'auto'",
    )
    parser.add_argument(
        "--palette-mode",
        choices=[m.value for m in PaletteMode],
        default=None,
        help="Palette policy: strict (exact colors only), expandable (base + missing hues), auto",
    )
    parser.add_argument("--max-colors", type=int, default=24, help="Color cap for auto/expandable")
    parser.add_argument("--expand-threshold", type=float, default=0.075, help="Oklab threshold for expandable mode")
    parser.add_argument("--dither", action="store_true", help="Enable 2x2 Bayer dithering (great for 2-4 colors)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pixelgen",
        description="Data-driven game-ready pixel art pipeline (ComfyUI -> PixelSanitizer -> Aseprite)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-styles", help="List available YAML style presets in presets/styles/")
    sub.add_parser("list-archetypes", help="List available 2x2/1x1 archetypes")

    # --- batch ---
    bat = sub.add_parser("batch", help="Generate a full bestiary/prop pack from a YAML manifest")
    bat.add_argument("manifest", type=Path)
    bat.add_argument("--overwrite", action="store_true")
    bat.add_argument("--stop-comfy", action="store_true")

    # --- hero (1x1 Hero + composable procedural animations OR --variants N picker) ---
    hero = sub.add_parser("hero", help="Generate a 1x1 Hero sprite (+ optional variants or procedural animations)")
    hero.add_argument("prompt")
    hero.add_argument("--name", required=True)
    hero.add_argument("--style", default="snes_topdown", help="Style preset name or YAML path")
    hero.add_argument("--size", type=int, default=64)
    hero.add_argument("--animations", default="idle,walk,hit,death", help="Comma-separated: idle,walk,hit,death")
    hero.add_argument("--side-view", action="store_true", help="Use side-profile pendulum walk")
    hero.add_argument("--variants", type=int, default=1, help="Generate N seed variants contact sheet")
    hero.add_argument("--outline", choices=[m.value for m in OutlineMode], default=None)
    hero.add_argument("--seed", type=int, default=42)
    hero.add_argument("--steps", type=int, default=None)
    hero.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(hero)

    # --- walk-rig (0 GPU procedural animation suite from an existing PNG) ---
    rig = sub.add_parser("walk-rig", help="Build procedural animations (idle/walk/hit/death) from an existing PNG")
    rig.add_argument("input", type=Path)
    rig.add_argument("--name", required=True)
    rig.add_argument("--style", default="snes_topdown")
    rig.add_argument("--size", type=int, default=64)
    rig.add_argument("--animations", default="walk", help="Comma-separated: idle,walk,hit,death")
    rig.add_argument("--side-view", action="store_true")
    rig.add_argument("--bg-mode", choices=[m.value for m in BgRemoveMode], default=BgRemoveMode.REMBG.value)
    rig.add_argument("--outline", choices=[m.value for m in OutlineMode], default=None)
    rig.add_argument("--duration", type=int, default=150)
    rig.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(rig)

    # --- walk-4dir ---
    w4 = sub.add_parser("walk-4dir", help="Generate 4-directional walk (down/up/right/left) in one 16-frame .aseprite")
    w4.add_argument("front", type=Path, help="Approved Front (down) raw PNG")
    w4.add_argument("prompt")
    w4.add_argument("--name", required=True)
    w4.add_argument("--style", default="snes_topdown")
    w4.add_argument("--size", type=int, default=64)
    w4.add_argument("--frames", type=int, default=4)
    w4.add_argument("--candidates", type=int, default=3, help="Candidates per view to auto-score & pick best (default: 3)")
    w4.add_argument("--use-3d", action="store_true", help="Enable 3D-guided side profiles")
    w4.add_argument(
        "--dirs",
        type=int,
        choices=(4, 8),
        default=4,
        help="4 (cardinal) or 8 (cardinal + 45/135 deg 3D-guided diagonals)",
    )
    w4.add_argument(
        "--3d-mode",
        dest="three_d_mode",
        choices=("depth", "zero123"),
        default="depth",
        help="3D backend when --use-3d is set: 'depth' (Hunyuan3D+Depth) or 'zero123' (Zero123++ v1.2 Reference-Attention)",
    )
    w4.add_argument("--outline", choices=[m.value for m in OutlineMode], default=None)
    w4.add_argument("--seed", type=int, default=304)
    w4.add_argument("--steps", type=int, default=None)
    w4.add_argument("--duration", type=int, default=150)
    w4.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(w4)

    # --- generate (fast 2x2 archetype or 1x1 static_prop) ---
    gen = sub.add_parser("generate", help="Generate a 2x2 mob or 1x1 static prop")
    gen.add_argument("prompt")
    gen.add_argument("--name", required=True)
    gen.add_argument("--style", default="snes_topdown")
    gen.add_argument("--archetype", choices=sorted(ARCHETYPES.keys()), default="static_prop")
    gen.add_argument("--size", type=int, default=32)
    gen.add_argument("--outline", choices=[m.value for m in OutlineMode], default=None)
    gen.add_argument("--bg-mode", choices=[m.value for m in BgRemoveMode], default=BgRemoveMode.REMBG.value)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--steps", type=int, default=None)
    gen.add_argument("--duration", type=int, default=140)
    gen.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(gen)

    # --- img2img (pixelize concept art / reskin sprite / sketch-to-sprite) ---
    i2i = sub.add_parser("img2img", help="Convert any image, sketch, or sprite into game-ready pixel art via SDXL Img2Img")
    i2i.add_argument("input", type=Path, help="Input PNG/JPG image, sketch, or existing sprite")
    i2i.add_argument("prompt", help="Target pixel-art description (e.g. 'cursed dark death knight with purple runes')")
    i2i.add_argument("--name", required=True)
    i2i.add_argument("--style", default="snes_topdown")
    i2i.add_argument("--size", type=int, default=64)
    i2i.add_argument("--denoise", type=float, default=0.55, help="Denoise strength 0.15-0.95 (default: 0.55)")
    i2i.add_argument("--lock-shape", action="store_true", help="Lock input silhouette via Scribble ControlNet")
    i2i.add_argument("--animations", default="none", help="Optional procedural animations: none, or comma-separated idle,walk,hit,death")
    i2i.add_argument("--side-view", action="store_true")
    i2i.add_argument("--outline", choices=[m.value for m in OutlineMode], default=None)
    i2i.add_argument("--seed", type=int, default=42)
    i2i.add_argument("--steps", type=int, default=None)
    i2i.add_argument("--duration", type=int, default=150)
    i2i.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(i2i)

    # --- equip (offline 0-GPU modular weapon socket compositor + optional combat animations) ---
    eq = sub.add_parser("equip", help="Attach a standalone weapon sprite to any character spritesheet via hand sockets (0 GPU)")
    eq.add_argument("character", type=Path, help="Character export directory (containing _sheet.png & .json) or _sheet.png path")
    eq.add_argument("weapon", type=Path, help="Standalone sanitized weapon PNG (e.g. from --archetype weapon_prop)")
    eq.add_argument("--name", required=True)
    eq.add_argument("--scale", type=float, default=1.0, help="Nearest-neighbor weapon scale multiplier (default: 1.0)")
    eq.add_argument(
        "--combat",
        choices=("none", "slash", "cast"),
        default="none",
        help="Also generate 4-dir combat animations: 'slash' (melee arc smear) or 'cast' (magic staff burst)",
    )
    eq.add_argument("--match-palette", action="store_true", help="Quantize weapon pixels into the character's exact palette")
    eq.add_argument("--out-dir", type=Path, default=None)

    # --- tileset (seamless pixel-art 3x3 autotile sheet generator) ---
    ts = sub.add_parser("tileset", help="Generate a seamless pixel-art 4x4 (3x3 autotile) RPG tileset")
    ts.add_argument("base_prompt", help="Base ground texture prompt (e.g. 'dark dungeon stone floor')")
    ts.add_argument("--overlay", default=None, help="Optional second surface for 3x3 transitions (e.g. 'mossy green grass')")
    ts.add_argument("--name", required=True)
    ts.add_argument("--style", default="snes_topdown")
    ts.add_argument("--tile-size", type=int, default=32, help="Single tile size in pixels (16 or 32, default: 32)")
    ts.add_argument("--seed", type=int, default=42)
    ts.add_argument("--steps", type=int, default=None)
    ts.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(ts)

    # --- play (generate self-contained HTML5 WASD + Combat sandbox) ---
    pl = sub.add_parser("play", help="Generate a self-contained HTML5 WASD + Space combat sandbox for any exported asset")
    pl.add_argument("asset_dir", type=Path, help="Exported character directory containing *_sheet.png and *.json")
    pl.add_argument("--tileset", type=Path, default=None, help="Optional exported tileset directory to render as the live RPG floor")
    pl.add_argument("--props", type=Path, default=None, help="Optional directory containing exported prop *_sheet.png files (Y-sorted)")
    pl.add_argument("--out", type=Path, default=None, help="Optional output .html path")
    pl.add_argument("--open", dest="open_browser", action="store_true", help="Open sandbox.html in default browser")

    # --- sanitize (offline deterministic re-sanitization) ---
    san = sub.add_parser("sanitize", help="Re-sanitize an existing raw PNG sheet offline")
    san.add_argument("input", type=Path)
    san.add_argument("--name", required=True)
    san.add_argument("--size", type=int, default=32)
    san.add_argument("--cols", type=int, default=4)
    san.add_argument("--rows", type=int, default=1)
    san.add_argument("--frames", type=int, default=4)
    san.add_argument("--outline", choices=[m.value for m in OutlineMode], default=OutlineMode.BLACK.value)
    san.add_argument("--bg-mode", choices=[m.value for m in BgRemoveMode], default=BgRemoveMode.FLOOD.value)
    san.add_argument("--bg-tolerance", type=float, default=0.045)
    san.add_argument("--pivot", choices=[m.value for m in PivotMode], default=PivotMode.BOTTOM_CENTER.value)
    san.add_argument("--tag", default="walk")
    san.add_argument("--duration", type=int, default=140)
    san.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(san)

    args = parser.parse_args(argv)
    cfg = PipelineConfig()
    runner = PipelineRunner(cfg)

    if args.command == "list-styles":
        presets = list_style_presets()
        print(f"{'STYLE':<22} {'PALETTE MODE':<14} {'BASE':<14} DESCRIPTION")
        print("-" * 92)
        for p in presets.values():
            base = p.default_palette.base or f"auto({p.default_palette.max_colors})"
            print(f"{p.name:<22} {p.default_palette.mode.value:<14} {base:<14} {p.description}")
        return 0

    if args.command == "list-archetypes":
        print(f"{'ARCHETYPE':<16} {'GRID':<5} {'SIZE':<6} {'PIVOT':<14} DESCRIPTION")
        print("-" * 92)
        for arch in ARCHETYPES.values():
            print(
                f"{arch.name:<16} {arch.grid_cols}x{arch.grid_rows:<3} {arch.default_size:<6} "
                f"{arch.default_pivot.value:<14} {arch.description}"
            )
        return 0

    if args.command == "batch":
        results = run_batch(
            args.manifest,
            config=cfg,
            skip_existing=not args.overwrite,
            auto_start_comfy=True,
            keep_comfy_alive=not args.stop_comfy,
        )
        print(f"Batch complete: {len(results)} new asset(s) exported.")
        return 0

    if args.command == "hero":
        if args.variants > 1:
            style = load_style_preset(args.style)
            pal = _parse_palette_args(args) or style.default_palette
            outline = OutlineMode(args.outline) if args.outline else style.default_outline
            target_dir = (args.out_dir or (cfg.output_dir / args.name)).resolve()
            target_dir.mkdir(parents=True, exist_ok=True)
            variant_frames: list[Image.Image] = []
            with ensure_comfy_running(cfg) as client:
                for v in range(args.variants):
                    v_seed = args.seed + v
                    v_name = f"{args.name}_v{v}"
                    print(f"Rendering hero variant {v + 1}/{args.variants} (seed={v_seed})...")
                    wf = build_sdxl_hero_workflow(
                        args.prompt, style_preset=style, seed=v_seed, steps=args.steps,
                        filename_prefix=f"pixelgen_hero_{v_name}",
                    )
                    raw_hero = client.run_workflow(wf)[0]
                    raw_hero.save(target_dir / f"{v_name}_raw.png", format="PNG")
                    spec = SpriteSpec(
                        name=v_name, frame_count=1, grid_cols=1, grid_rows=1,
                        animations=[AnimationTag(name="idle", from_frame=0, to_frame=0)],
                        sanitizer=SanitizerConfig(
                            target_width=args.size, target_height=args.size,
                            palette=pal, bg_mode=BgRemoveMode.REMBG, outline=outline,
                        ),
                    )
                    frames, _ = sanitize_spritesheet(raw_hero, spec)
                    variant_frames.append(frames[0])
            w, h = variant_frames[0].size
            strip = Image.new("RGBA", (w * len(variant_frames), h), (0, 0, 0, 0))
            for i, im in enumerate(variant_frames):
                strip.paste(im, (i * w, 0))
            contact = target_dir / f"{args.name}_variants_8x.png"
            strip.resize((strip.width * 8, strip.height * 8), Image.Resampling.NEAREST).save(contact)
            print(f"Variants contact sheet (8x): {contact}")
            return 0

        recipe = AssetRecipe(
            name=args.name,
            prompt=args.prompt,
            mode=RecipeMode.HERO,
            style=args.style,
            size=args.size,
            animations=[a.strip() for a in args.animations.split(",") if a.strip()],
            side_view=args.side_view,
            palette=_parse_palette_args(args),
            outline=OutlineMode(args.outline) if args.outline else None,
            seed=args.seed,
            steps=args.steps,
        )
        _print_result(runner.run(recipe, out_dir=args.out_dir))
        return 0

    if args.command == "walk-rig":
        recipe = AssetRecipe(
            name=args.name,
            mode=RecipeMode.LOCAL_RIG,
            style=args.style,
            input_path=args.input,
            size=args.size,
            animations=[a.strip() for a in args.animations.split(",") if a.strip()],
            side_view=args.side_view,
            bg_mode=BgRemoveMode(args.bg_mode),
            palette=_parse_palette_args(args),
            outline=OutlineMode(args.outline) if args.outline else None,
            duration_ms=args.duration,
        )
        _print_result(runner.run(recipe, out_dir=args.out_dir))
        return 0

    if args.command == "walk-4dir":
        recipe = AssetRecipe(
            name=args.name,
            prompt=args.prompt,
            mode=RecipeMode.HERO_4DIR,
            style=args.style,
            input_path=args.front,
            size=args.size,
            frames_per_anim=args.frames,
            view_candidates=args.candidates,
            use_3d=args.use_3d or (args.dirs == 8),
            three_d_mode=args.three_d_mode,
            num_dirs=args.dirs,
            palette=_parse_palette_args(args),
            outline=OutlineMode(args.outline) if args.outline else None,
            seed=args.seed,
            steps=args.steps,
            duration_ms=args.duration,
        )
        _print_result(runner.run(recipe, out_dir=args.out_dir))
        return 0

    if args.command == "generate":
        mode = RecipeMode.STATIC if args.archetype in ("static_prop", "weapon_prop") else RecipeMode.ARCHETYPE
        recipe = AssetRecipe(
            name=args.name,
            prompt=args.prompt,
            mode=mode,
            style=args.style,
            archetype=args.archetype,
            size=args.size,
            palette=_parse_palette_args(args),
            outline=OutlineMode(args.outline) if args.outline else None,
            bg_mode=BgRemoveMode(args.bg_mode),
            seed=args.seed,
            steps=args.steps,
            duration_ms=args.duration,
        )
        _print_result(runner.run(recipe, out_dir=args.out_dir))
        return 0

    if args.command == "img2img":
        anims = [a.strip() for a in args.animations.split(",") if a.strip()]
        recipe = AssetRecipe(
            name=args.name,
            prompt=args.prompt,
            mode=RecipeMode.IMG2IMG,
            style=args.style,
            input_path=args.input,
            animations=anims,
            size=args.size,
            denoise=args.denoise,
            lock_shape=args.lock_shape,
            palette=_parse_palette_args(args),
            outline=OutlineMode(args.outline) if args.outline else None,
            seed=args.seed,
            steps=args.steps,
            duration_ms=args.duration,
            side_view=args.side_view,
        )
        _print_result(runner.run(recipe, out_dir=args.out_dir))
        return 0

    if args.command == "equip":
        import json as _json
        import numpy as _np
        from pixelgen.sanitizer import animate_combat_4dir, composite_weapon_on_frames, detect_hand_sockets

        char_in: Path = args.character.resolve()
        if char_in.is_dir():
            sheets = sorted(char_in.glob("*_sheet.png"))
            if not sheets:
                raise FileNotFoundError(f"No *_sheet.png found in {char_in}")
            sheet_path = sheets[0]
            cand_json = sheet_path.with_name(sheet_path.stem.replace("_sheet", "") + ".json")
            if cand_json.is_file():
                atlas_path = cand_json
            else:
                jsons = [p for p in sorted(char_in.glob("*.json")) if p.name != "manifest.json"]
                atlas_path = jsons[0] if jsons else None
        else:
            sheet_path = char_in
            cand_json = sheet_path.with_name(sheet_path.stem.replace("_sheet", "") + ".json")
            atlas_path = cand_json if cand_json.is_file() else None

        sheet_img = Image.open(sheet_path).convert("RGBA")
        tags: list[AnimationTag] = []
        if atlas_path and atlas_path.is_file():
            atlas_data = _json.loads(atlas_path.read_text(encoding="utf-8"))
            frame_entries = atlas_data.get("frames", {})
            first_f = next(iter(frame_entries.values()))["frame"] if isinstance(frame_entries, dict) and frame_entries else None
            fw = int(first_f["w"]) if first_f else sheet_img.height
            fh = int(first_f["h"]) if first_f else sheet_img.height
            n_frames = len(frame_entries) if frame_entries else max(1, sheet_img.width // fw)
            for ft in atlas_data.get("meta", {}).get("frameTags", []):
                tags.append(
                    AnimationTag(
                        name=str(ft["name"]),
                        from_frame=int(ft["from"]),
                        to_frame=int(ft["to"]),
                        duration_ms=150,
                    )
                )
        else:
            fw = fh = sheet_img.height
            n_frames = max(1, sheet_img.width // fw)
            tags = [AnimationTag(name="walk_down", from_frame=0, to_frame=n_frames - 1, duration_ms=150)]

        char_frames = [
            sheet_img.crop((i * fw, 0, (i + 1) * fw, fh)) for i in range(n_frames)
        ]
        weapon_img = Image.open(args.weapon).convert("RGBA")

        # Extract character palette (and optionally union weapon colors)
        char_arr = _np.asarray(sheet_img, dtype=_np.uint8)
        char_pal_rgb = _np.unique(char_arr[char_arr[..., 3] >= 128, :3], axis=0)
        sockets = detect_hand_sockets(char_frames, tags)
        composited, _weapon_layers = composite_weapon_on_frames(
            char_frames,
            weapon_img,
            sockets,
            palette_rgb=char_pal_rgb if args.match_palette else None,
            weapon_scale=args.scale,
        )

        # Optionally append 4-directional combat animations (attack_* or cast_*) using neutral stance frames
        all_frames = list(composited)
        all_tags = list(tags)
        if args.combat != "none":
            base_views: dict[str, Image.Image] = {}
            for t in tags:
                lname = t.name.lower()
                # Use frame 1 (neutral stance) when tag has >=2 frames, else from_frame
                mid_idx = min(t.to_frame, t.from_frame + (1 if (t.to_frame - t.from_frame) >= 1 else 0))
                matched_diag = None
                for diag in ("down_right", "down_left", "up_right", "up_left"):
                    if diag in lname:
                        matched_diag = diag
                        break
                if matched_diag:
                    base_views[matched_diag] = char_frames[mid_idx]
                elif "up" in lname or "back" in lname:
                    base_views["up"] = char_frames[mid_idx]
                elif "left" in lname:
                    base_views["left"] = char_frames[mid_idx]
                elif "right" in lname or "side" in lname:
                    base_views["right"] = char_frames[mid_idx]
                else:
                    base_views["down"] = char_frames[mid_idx]
            if not base_views:
                base_views["down"] = char_frames[0]

            combat_frames, combat_tags = animate_combat_4dir(
                base_views,
                weapon_img,
                combat_style=args.combat,
                palette_rgb=char_pal_rgb if args.match_palette else None,
                weapon_scale=args.scale,
                start_frame=len(all_frames),
            )
            all_frames.extend(combat_frames)
            all_tags.extend(combat_tags)

        # Build unified indexed palette hex list from all exported frames
        all_rgb = _np.concatenate(
            [_np.asarray(f, dtype=_np.uint8)[_np.asarray(f)[..., 3] >= 128, :3] for f in all_frames],
            axis=0,
        )
        uniq_rgb = _np.unique(all_rgb, axis=0)
        pal_hex = [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in uniq_rgb]

        total_n = len(all_frames)
        preview_cols = 4 if total_n >= 8 and total_n % 4 == 0 else None
        spec = SpriteSpec(
            name=args.name,
            frame_count=total_n,
            grid_cols=preview_cols or total_n,
            grid_rows=(total_n // preview_cols) if preview_cols else 1,
            animations=all_tags,
            sanitizer=SanitizerConfig(target_width=fw, target_height=fh),
        )
        res = export_to_aseprite(
            all_frames,
            pal_hex,
            spec,
            cfg,
            out_dir=args.out_dir,
            preview_scale=6,
            preview_cols=preview_cols,
        )
        # Inject hand socket coordinates directly into exported JSON game atlas
        if res.atlas_json_path.is_file():
            atlas_out = _json.loads(res.atlas_json_path.read_text(encoding="utf-8"))
            atlas_out["sockets"] = [s.to_dict() for s in sockets]
            res.atlas_json_path.write_text(_json.dumps(atlas_out, indent=2), encoding="utf-8")
        _print_result(res)
        print(f"Sockets exported:  {len(sockets)} frames written into {res.atlas_json_path.name}")
        return 0

    if args.command == "tileset":
        import json as _json
        from pixelgen.comfy import build_sdxl_seam_inpaint_workflow, build_sdxl_seamless_tile_workflow
        from pixelgen.sanitizer import (
            build_autotile_tileset,
            build_seam_cross_mask,
            half_offset_wrap,
            render_tileset_demo_map,
        )

        style = load_style_preset(args.style)
        pal_spec = _parse_palette_args(args) or PaletteSpec(mode=PaletteMode.AUTO, max_colors=24)
        target_dir = (args.out_dir or (cfg.output_dir / args.name)).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        def _gen_seamless(client, prompt_txt: str, label: str, seed_val: int) -> Image.Image:
            raw_p = target_dir / f"{label}_seamless_raw.png"
            if raw_p.is_file():
                print(f"Reusing cached seamless tile '{label}': {raw_p}")
                return Image.open(raw_p).convert("RGB")
            print(f"Generating '{label}' base texture (seed={seed_val})...")
            wf1 = build_sdxl_seamless_tile_workflow(
                prompt=prompt_txt,
                style_preset=style,
                seed=seed_val,
                steps=args.steps,
                filename_prefix=f"pixelgen_tile_{args.name}_{label}",
            )
            init_im = client.run_workflow(wf1)[0].convert("RGB")
            # Crop outer 16% margin to eliminate any white border or platformer frame generated by pixel-art-xl LoRA
            iw, ih = init_im.size
            mx, my = int(iw * 0.16), int(ih * 0.16)
            init_im = init_im.crop((mx, my, iw - mx, ih - my)).resize((iw, ih), Image.Resampling.NEAREST)
            wrapped = half_offset_wrap(init_im)
            wrap_p = target_dir / f"{label}_wrapped.png"
            mask_p = target_dir / f"{label}_cross_mask.png"
            wrapped.save(wrap_p, format="PNG")
            build_seam_cross_mask(wrapped.width, band_ratio=0.24).save(mask_p, format="PNG")
            print(f"Healing seamless cross-seam for '{label}'...")
            wf2 = build_sdxl_seam_inpaint_workflow(
                prompt=prompt_txt,
                wrapped_image_name=client.upload_image(wrap_p),
                cross_mask_name=client.upload_image(mask_p),
                style_preset=style,
                seed=seed_val + 13,
                steps=args.steps,
                filename_prefix=f"pixelgen_tile_{args.name}_{label}_healed",
            )
            healed = client.run_workflow(wf2)[0].convert("RGB")
            seamless = half_offset_wrap(healed)
            seamless.save(raw_p, format="PNG")
            return seamless

        with ensure_comfy_running(cfg) as client:
            base_im = _gen_seamless(client, args.base_prompt, "base", args.seed)
            over_im = (
                _gen_seamless(client, args.overlay, "overlay", args.seed + 100)
                if args.overlay
                else None
            )

        sheet, _pal_hex, meta = build_autotile_tileset(
            base_im, over_im, tile_size=args.tile_size, palette_spec=pal_spec
        )
        sheet_p = target_dir / f"{args.name}_tileset.png"
        json_p = target_dir / f"{args.name}_tileset.json"
        prev_p = target_dir / f"{args.name}_tileset_preview_4x.png"
        demo_p = target_dir / f"{args.name}_demo_map_3x.png"

        sheet.save(sheet_p, format="PNG")
        sheet.resize((sheet.width * 4, sheet.height * 4), Image.Resampling.NEAREST).save(prev_p, format="PNG")
        render_tileset_demo_map(sheet, args.tile_size, scale=3).save(demo_p, format="PNG")
        json_p.write_text(_json.dumps(meta, indent=2), encoding="utf-8")

        print(f"Exported Tileset:  {sheet_p}")
        print(f"Exported Atlas:    {json_p}")
        print(f"Tileset Preview:   {prev_p}")
        print(f"Demo Map (8x6):    {demo_p}")
        return 0

    if args.command == "play":
        import webbrowser
        from pixelgen.sandbox import build_playable_sandbox_html

        html_path = build_playable_sandbox_html(
            args.asset_dir, out_html=args.out, tileset_dir=args.tileset, props_dir=args.props
        )
        print(f"Playable Sandbox:  {html_path}")
        if args.open_browser:
            webbrowser.open(html_path.as_uri())
        return 0

    if args.command == "sanitize":
        pal = _parse_palette_args(args) or PaletteSpec(mode=PaletteMode.STRICT, base="vampire_32")
        spec = SpriteSpec(
            name=args.name,
            frame_count=args.frames,
            grid_cols=args.cols,
            grid_rows=args.rows,
            animations=[AnimationTag(name=args.tag, from_frame=0, to_frame=args.frames - 1, duration_ms=args.duration)],
            sanitizer=SanitizerConfig(
                target_width=args.size,
                target_height=args.size,
                palette=pal,
                bg_mode=BgRemoveMode(args.bg_mode),
                bg_tolerance=args.bg_tolerance,
                outline=OutlineMode(args.outline),
                pivot=PivotMode(args.pivot),
            ),
        )
        frames, palette_hex = sanitize_spritesheet(Image.open(args.input), spec)
        _print_result(export_to_aseprite(frames, palette_hex, spec, cfg, out_dir=args.out_dir))
        return 0

    return 1


def _print_result(result) -> None:
    print(f"Exported Aseprite: {result.aseprite_path}")
    print(f"Exported Sheet:    {result.sheet_png_path}")
    print(f"Exported Atlas:    {result.atlas_json_path}")
    if result.preview_png_path:
        print(f"Preview:           {result.preview_png_path}")


if __name__ == "__main__":
    raise SystemExit(main())
