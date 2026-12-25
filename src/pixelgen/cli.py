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
from pixelgen.sanitizer import (
    VFX_PRESETS,
    export_animated_gif,
    pack_master_atlas,
    sanitize_spritesheet,
)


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

    # --- sidescroller (2D side-view platformer hero + procedural platformer animation suite) ---
    sc = sub.add_parser(
        "sidescroller",
        help="Generate or rig a 2D side-view platformer hero (idle, run, jump, fall, crouch, attack, hit, death)",
    )
    sc.add_argument("prompt", nargs="?", default="", help="Character prompt (optional when --input is provided)")
    sc.add_argument("--name", required=True)
    sc.add_argument("--input", type=Path, default=None, help="Existing local side-view PNG for 0-GPU offline rigging")
    sc.add_argument("--style", default="sidescroller_gothic", help="Style preset name or YAML path")
    sc.add_argument("--size", type=int, default=64)
    sc.add_argument(
        "--animations",
        default="idle,run,jump,fall,crouch,attack,hit,death",
        help="Comma-separated: idle,run,jump,fall,crouch,attack,hit,death",
    )
    sc.add_argument("--outline", choices=[m.value for m in OutlineMode], default=None)
    sc.add_argument("--bg-mode", choices=[m.value for m in BgRemoveMode], default=BgRemoveMode.REMBG.value)
    sc.add_argument("--seed", type=int, default=42)
    sc.add_argument("--steps", type=int, default=None)
    sc.add_argument("--duration", type=int, default=110)
    sc.add_argument("--out-dir", type=Path, default=None)
    _add_palette_flags(sc)

    # --- walk-rig (0 GPU procedural animation suite from an existing PNG) ---
    rig = sub.add_parser("walk-rig", help="Build procedural animations (idle/walk/hit/death) from an existing PNG")
    rig.add_argument("input", type=Path)
    rig.add_argument("--name", required=True)
    rig.add_argument("--style", default="snes_topdown")
    rig.add_argument("--size", type=int, default=64)
    rig.add_argument("--animations", default="walk", help="Comma-separated: idle,walk,hit,death")
    rig.add_argument("--side-view", action="store_true")
    rig.add_argument("--isolate-primary", action="store_true", help="Keep only the largest connected foreground object")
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
    gen.add_argument("--isolate-primary", action="store_true", default=None, help="Keep only the largest connected foreground object (auto-enabled for static_prop)")
    gen.add_argument("--no-isolate-primary", dest="isolate_primary", action="store_false", help="Disable automatic primary-object isolation")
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
    pl.add_argument(
        "--mode",
        choices=("topdown", "platformer"),
        default="topdown",
        help="Sandbox physics mode: 'topdown' (RPG WASD) or 'platformer' (2D side-scroller physics)",
    )
    pl.add_argument("--tileset", type=Path, default=None, help="Optional exported tileset directory to render as the live RPG floor")
    pl.add_argument("--props", type=Path, default=None, help="Optional directory containing exported prop *_sheet.png files (Y-sorted)")
    pl.add_argument("--parallax", type=Path, default=None, help="Optional exported parallax directory for platformer mode")
    pl.add_argument("--out", type=Path, default=None, help="Optional output .html path")
    pl.add_argument("--open", dest="open_browser", action="store_true", help="Open sandbox.html in default browser")

    # --- export (native Godot 4 .tres / Unity .png.meta / Unreal Engine 5 Paper2D exporter) ---
    exp = sub.add_parser("export", help="Export any spritesheet or tileset directly into Godot 4, Unity, or Unreal Engine 5 (Paper2D)")
    exp.add_argument("asset_dir", type=Path, help="Exported character, prop, or tileset directory")
    exp.add_argument("--engine", choices=("godot", "unity", "unreal"), required=True, help="Target game engine")
    exp.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: <asset_dir>/<engine>)")
    exp.add_argument("--ppu", type=int, default=32, help="Unity Pixels Per Unit (default: 32)")
    exp.add_argument("--res-prefix", default="res://", help="Godot resource path prefix (default: res://)")

    # --- ui (local Aseprite-style retro Web UI) ---
    ui = sub.add_parser("ui", help="Launch PixelGen Forge local retro pixel-art Web UI")
    ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ui.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")

    # --- vfx (0-GPU procedural pixel-art VFX spritesheet) ---
    vfx = sub.add_parser("vfx", help="Generate a deterministic 0-GPU pixel-art VFX spritesheet")
    vfx.add_argument("effect", choices=VFX_PRESETS, help="VFX preset effect name")
    vfx.add_argument("--name", required=True)
    vfx.add_argument("--size", type=int, default=48, help="Square frame size in pixels (default: 48)")
    vfx.add_argument("--frames", type=int, default=8, help="Number of animation frames (default: 8)")
    vfx.add_argument("--palette", default="vampire_32", help="Palette name or .hex path (default: vampire_32)")
    vfx.add_argument("--seed", type=int, default=42)
    vfx.add_argument("--out-dir", type=Path, default=None)

    # --- parallax (0-GPU seamless 4-layer pixel-art parallax background) ---
    prx = sub.add_parser("parallax", help="Generate 4 horizontally-seamless pixel-art parallax layers")
    prx.add_argument("--name", required=True)
    prx.add_argument("--palette", default="gothic_night_16", help="Palette name or .hex path (default: gothic_night_16)")
    prx.add_argument("--width", type=int, default=256, help="Layer width in pixels (default: 256)")
    prx.add_argument("--height", type=int, default=128, help="Layer height in pixels (default: 128)")
    prx.add_argument("--seed", type=int, default=42)
    prx.add_argument("--out-dir", type=Path, default=None)

    # --- gif (crisp nearest-neighbor animated GIF exporter) ---
    gif = sub.add_parser("gif", help="Export a crisp nearest-neighbor animated GIF from an exported asset directory")
    gif.add_argument("asset_dir", type=Path, help="Exported asset directory containing *_sheet.png and *.json")
    gif.add_argument("--tag", default=None, help="Animation tag name to export (defaults to first tag or all frames)")
    gif.add_argument("--scale", type=int, default=6, help="Integer nearest-neighbor scale factor (default: 6)")
    gif.add_argument("--bg", default="#181620", help="Background hex color or 'transparent' (default: #181620)")
    gif.add_argument("--out", type=Path, default=None, help="Optional output .gif path")

    # --- pack (master texture atlas shelf-packer) ---
    pk = sub.add_parser("pack", help="Shelf-pack multiple exported asset directories into a single POT master atlas")
    pk.add_argument("dirs", type=Path, nargs="+", help="One or more exported asset directories to pack")
    pk.add_argument("--name", required=True, help="Output master atlas base name")
    pk.add_argument("--padding", type=int, default=1, help="Transparent pixel padding between frames (default: 1)")
    pk.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: output/<name>)")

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

    if args.command == "sidescroller":
        if args.input is None and not args.prompt.strip():
            parser.error("sidescroller requires either a prompt or --input <local.png>")
        recipe = AssetRecipe(
            name=args.name,
            prompt=args.prompt,
            mode=RecipeMode.SIDESCROLLER,
            style=args.style,
            input_path=args.input,
            size=args.size,
            animations=[a.strip() for a in args.animations.split(",") if a.strip()],
            palette=_parse_palette_args(args),
            outline=OutlineMode(args.outline) if args.outline else None,
            bg_mode=BgRemoveMode(args.bg_mode),
            seed=args.seed,
            steps=args.steps,
            duration_ms=args.duration,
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
            isolate_primary=True if args.isolate_primary else None,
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
            isolate_primary=args.isolate_primary,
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
        recipe = AssetRecipe(
            name=args.name,
            mode=RecipeMode.EQUIP,
            input_path=args.character,
            weapon_path=args.weapon,
            weapon_scale=args.scale,
            combat=args.combat,
            match_palette=args.match_palette,
        )
        res = runner.run(recipe, out_dir=args.out_dir)
        _print_result(res)
        print(f"Sockets exported:  written into {res.atlas_json_path.name}")
        return 0

    if args.command == "tileset":
        recipe = AssetRecipe(
            name=args.name,
            prompt=args.base_prompt,
            overlay_prompt=args.overlay,
            mode=RecipeMode.TILESET,
            style=args.style,
            tile_size=args.tile_size,
            palette=_parse_palette_args(args),
            seed=args.seed,
            steps=args.steps,
        )
        res = runner.run(recipe, out_dir=args.out_dir)
        print(f"Exported Tileset:  {res.sheet_png_path}")
        print(f"Exported Atlas:    {res.atlas_json_path}")
        if res.preview_png_path:
            print(f"Tileset Preview:   {res.preview_png_path}")
        if res.frame_paths:
            print(f"Demo Map (8x6):    {res.frame_paths[0]}")
        return 0

    if args.command == "play":
        import webbrowser

        if args.mode == "platformer":
            from pixelgen.sidescroller_sandbox import build_platformer_sandbox_html

            html_path = build_platformer_sandbox_html(
                args.asset_dir, out_html=args.out, parallax_dir=args.parallax
            )
        else:
            from pixelgen.sandbox import build_playable_sandbox_html

            html_path = build_playable_sandbox_html(
                args.asset_dir, out_html=args.out, tileset_dir=args.tileset, props_dir=args.props
            )
        print(f"Playable Sandbox:  {html_path}")
        if args.open_browser:
            webbrowser.open(html_path.as_uri())
        return 0

    if args.command == "export":
        outputs = runner.export_for_engine(
            args.asset_dir,
            args.engine,
            out_dir=args.out_dir,
            ppu=args.ppu,
            res_prefix=args.res_prefix,
        )
        for kind, path in outputs.items():
            print(f"Exported {kind:<8}: {path}")
        return 0

    if args.command == "ui":
        import threading
        import time
        import webbrowser
        import uvicorn
        from pixelgen.web import create_app

        url = f"http://{args.host}:{args.port}"
        print(f"Starting PixelGen Forge UI at {url} ...")
        if not args.no_open:
            def _open() -> None:
                time.sleep(0.9)
                webbrowser.open(url)
            threading.Thread(target=_open, daemon=True).start()

        app = create_app(cfg)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return 0

    if args.command == "vfx":
        res = runner.generate_vfx(
            args.effect,
            args.name,
            size=args.size,
            n_frames=args.frames,
            palette_name=args.palette,
            seed=args.seed,
            out_dir=args.out_dir,
        )
        _print_result(res)
        return 0

    if args.command == "parallax":
        outputs = runner.generate_parallax(
            args.name,
            palette_name=args.palette,
            width=args.width,
            height=args.height,
            seed=args.seed,
            out_dir=args.out_dir,
        )
        for kind, path in outputs.items():
            print(f"Exported {kind:<20}: {path}")
        return 0

    if args.command == "gif":
        bg_hex = None if (args.bg and args.bg.lower() in ("none", "transparent")) else args.bg
        gif_path = export_animated_gif(
            args.asset_dir,
            out_path=args.out,
            tag_name=args.tag,
            scale=args.scale,
            bg_hex=bg_hex,
        )
        print(f"Exported GIF:      {gif_path}")
        return 0

    if args.command == "pack":
        target_dir = (args.out_dir or (cfg.output_dir / args.name)).resolve()
        outputs = pack_master_atlas(
            args.dirs,
            out_dir=target_dir,
            name=args.name,
            padding=args.padding,
        )
        for kind, path in outputs.items():
            print(f"Exported {kind:<12}: {path}")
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
