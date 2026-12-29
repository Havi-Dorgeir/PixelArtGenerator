"""End-to-end invariant tests for PixelSanitizer and AsepriteExporter."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pixelgen.aseprite import export_to_aseprite
from pixelgen.config import PipelineConfig
from pixelgen.models import AnimationTag, OutlineMode, PivotMode, SanitizerConfig, SpriteSpec
from pixelgen.sanitizer import load_palette, sanitize_spritesheet
from pixelgen.sanitizer.engine import detect_virtual_grid


def test_virtual_grid_detection_avoids_harmonics() -> None:
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    upscaled = np.repeat(np.repeat(base, 8, axis=0), 8, axis=1)
    rgba = np.concatenate([upscaled, np.full((256, 256, 1), 255, dtype=np.uint8)], axis=-1)
    detected = detect_virtual_grid(rgba)
    assert detected is not None
    step, _ox, _oy = detected
    assert step == 8, f"Expected native step=8 (not harmonic 16), got {step}"


def _make_dirty_vampire_sheet() -> Image.Image:
    """Synthesize a noisy, anti-aliased 1024x256 4-frame top-down vampire sheet (simulating ComfyUI)."""
    cell = 256
    sheet = Image.new("RGBA", (cell * 4, cell), (185, 190, 198, 255))
    draw = ImageDraw.Draw(sheet)

    leg_offsets = [(-14, 14), (0, 0), (14, -14), (0, 0)]
    bob_offsets = [0, -6, 0, -6]

    for i in range(4):
        ox = i * cell + cell // 2
        oy = cell // 2 + bob_offsets[i]
        left_dy, right_dy = leg_offsets[i]

        # Dark purple vampire cape
        draw.polygon(
            [(ox - 54, oy - 18), (ox + 54, oy - 18), (ox + 68, oy + 78), (ox - 68, oy + 78)],
            fill=(62, 38, 78, 255),
        )
        # Crimson inner tunic
        draw.rounded_rectangle([ox - 34, oy - 12, ox + 34, oy + 58], radius=14, fill=(168, 36, 48, 255))
        # Boots
        draw.ellipse([ox - 30, oy + 62 + left_dy, ox - 6, oy + 92 + left_dy], fill=(38, 28, 42, 255))
        draw.ellipse([ox + 6, oy + 62 + right_dy, ox + 30, oy + 92 + right_dy], fill=(38, 28, 42, 255))
        # Pale head (top-down 3/4 large chibi proportions)
        draw.ellipse([ox - 42, oy - 82, ox + 42, oy - 4], fill=(238, 224, 232, 255))
        # Hair widow's peak
        draw.pieslice([ox - 44, oy - 86, ox + 44, oy - 12], start=180, end=360, fill=(32, 24, 38, 255))
        # Glowing crimson eyes
        draw.ellipse([ox - 20, oy - 44, ox - 8, oy - 32], fill=(235, 55, 65, 255))
        draw.ellipse([ox + 8, oy - 44, ox + 20, oy - 32], fill=(235, 55, 65, 255))

    # Simulate diffusion softness + slight pixel noise
    blurred = sheet.filter(ImageFilter.GaussianBlur(radius=1.8))
    arr = np.asarray(blurred, dtype=np.int16)
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=(arr.shape[0], arr.shape[1], 3), dtype=np.int16)
    arr[..., :3] = np.clip(arr[..., :3] + noise, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def test_sanitizer_hard_invariants() -> None:
    raw = _make_dirty_vampire_sheet()
    spec = SpriteSpec(
        name="vampire_test",
        frame_count=4,
        grid_cols=4,
        grid_rows=1,
        animations=[AnimationTag(name="walk", from_frame=0, to_frame=3, duration_ms=140)],
        sanitizer=SanitizerConfig(
            target_width=32,
            target_height=32,
            palette_name="vampire_32",
            outline=OutlineMode.BLACK,
            pivot=PivotMode.BOTTOM_CENTER,
            padding=1,
        ),
    )

    frames, palette_hex = sanitize_spritesheet(raw, spec)
    palette_rgb, _ = load_palette("vampire_32")
    allowed_colors = {tuple(int(c) for c in row) for row in palette_rgb}

    assert len(frames) == 4
    assert len(palette_hex) == 32

    bottom_rows: list[int] = []
    for frame in frames:
        assert frame.size == (32, 32)
        arr = np.asarray(frame, dtype=np.uint8)

        # Invariant 1: strictly binary alpha (0 or 255)
        unique_alphas = set(np.unique(arr[..., 3]).tolist())
        assert unique_alphas <= {0, 255}, f"Found semi-transparent pixels: {unique_alphas}"

        # Invariant 2: non-empty sprite
        opaque_ys, opaque_xs = np.nonzero(arr[..., 3] == 255)
        assert len(opaque_ys) > 50, "Sprite frame unexpectedly empty"

        # Invariant 3: 100% strict palette membership
        opaque_rgb = arr[opaque_ys, opaque_xs, :3]
        for rgb in np.unique(opaque_rgb, axis=0):
            assert tuple(int(c) for c in rgb) in allowed_colors, f"Off-palette color: {rgb}"

        bottom_rows.append(int(opaque_ys.max()))

    # Invariant 4: unified foot pivot (all frames anchored to the exact same bottom row)
    assert len(set(bottom_rows)) == 1, f"Foot pivot drifted across frames: {bottom_rows}"


def test_aseprite_headless_export(tmp_path: Path) -> None:
    raw = _make_dirty_vampire_sheet()
    spec = SpriteSpec(
        name="vampire_walk_demo",
        frame_count=4,
        grid_cols=4,
        grid_rows=1,
        animations=[AnimationTag(name="walk", from_frame=0, to_frame=3, duration_ms=140)],
        sanitizer=SanitizerConfig(
            target_width=32,
            target_height=32,
            palette_name="vampire_32",
            outline=OutlineMode.BLACK,
            pivot=PivotMode.BOTTOM_CENTER,
        ),
    )

    frames, palette_hex = sanitize_spritesheet(raw, spec)
    result = export_to_aseprite(
        frames=frames,
        palette_hex=palette_hex,
        spec=spec,
        config=PipelineConfig(),
        out_dir=tmp_path,
    )

    assert result.aseprite_path.is_file()
    assert result.sheet_png_path.is_file()
    assert result.atlas_json_path.is_file()
    assert result.preview_png_path is not None and result.preview_png_path.is_file()

    # Check exported sheet dimensions (4 frames * 32px = 128x32)
    sheet_img = Image.open(result.sheet_png_path)
    assert sheet_img.size == (128, 32)

    # Check exported JSON atlas structure & animation tags
    atlas = json.loads(result.atlas_json_path.read_text(encoding="utf-8"))
    assert len(atlas["frames"]) == 4
    tags = atlas["meta"]["frameTags"]
    assert len(tags) == 1
    assert tags[0]["name"] == "walk"
    assert tags[0]["from"] == 0
    assert tags[0]["to"] == 3
    assert all(f["duration"] == 140 for f in atlas["frames"])


def test_archetypes_templates_and_static_prop_workflow(tmp_path: Path) -> None:
    from pixelgen.comfy import (
        GenerationParams,
        build_sdxl_pixel_sheet_workflow,
        ensure_default_templates,
    )

    templates = ensure_default_templates()
    expected = {
        "humanoid_walk_2x2",
        "bat_flap_2x2",
        "slime_bounce_2x2",
        "quadruped_walk_2x2",
        "boss_idle_2x2",
        "weapon_sword_1x1",
        "weapon_axe_1x1",
        "weapon_staff_1x1",
        "weapon_hammer_1x1",
        "weapon_spear_1x1",
        "weapon_bow_1x1",
    }
    assert set(templates.keys()) == expected
    for path in templates.values():
        assert path.is_file()
        assert Image.open(path).size == (1024, 1024)

    # Static prop workflow must NOT include ControlNet nodes or leak 'walking' text
    wf = build_sdxl_pixel_sheet_workflow(
        GenerationParams(prompt="glowing ruby blood potion", archetype="static_prop", controlnet_strength=0.0),
        control_image_name=None,
    )
    assert "6" not in wf and "7" not in wf and "8" not in wf
    pos_text = wf["3"]["inputs"]["text"].lower()
    assert "walking" not in pos_text
    assert "2x2" not in pos_text

    # 1x1 16x16 static prop sanitize + Aseprite export
    prop_img = Image.new("RGBA", (256, 256), (240, 240, 240, 255))
    draw = ImageDraw.Draw(prop_img)
    draw.ellipse([70, 90, 186, 210], fill=(195, 35, 50, 255))
    draw.rectangle([108, 46, 148, 96], fill=(160, 120, 80, 255))

    spec = SpriteSpec(
        name="blood_potion_16",
        frame_count=1,
        grid_cols=1,
        grid_rows=1,
        animations=[AnimationTag(name="static", from_frame=0, to_frame=0, duration_ms=100)],
        sanitizer=SanitizerConfig(
            target_width=16,
            target_height=16,
            palette_name="vampire_32",
            outline=OutlineMode.BLACK,
            pivot=PivotMode.CENTER,
        ),
    )
    frames, palette_hex = sanitize_spritesheet(prop_img, spec)
    result = export_to_aseprite(frames, palette_hex, spec, PipelineConfig(), out_dir=tmp_path)
    assert Image.open(result.sheet_png_path).size == (16, 16)
    assert result.aseprite_path.is_file()


def test_deterministic_walk_rig_preserves_palette_and_dimensions() -> None:
    from pixelgen.sanitizer import animate_walk_cycle_4f

    base = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)
    draw.rectangle([10, 4, 21, 20], fill=(168, 38, 51, 255))
    draw.rectangle([11, 21, 14, 29], fill=(43, 28, 23, 255))
    draw.rectangle([17, 21, 20, 29], fill=(43, 28, 23, 255))

    base_colors = set(tuple(int(c) for c in row) for row in np.unique(np.asarray(base).reshape(-1, 4), axis=0))
    walk_frames = animate_walk_cycle_4f(base, step_lift_px=2, body_bob_px=1)

    assert len(walk_frames) == 4
    # Neutral frames (1 and 3) must be pixel-for-pixel identical to base
    assert np.array_equal(np.asarray(walk_frames[1]), np.asarray(base))
    assert np.array_equal(np.asarray(walk_frames[3]), np.asarray(base))
    # Stepping frames must differ from neutral and invent ZERO new colors
    assert not np.array_equal(np.asarray(walk_frames[0]), np.asarray(base))
    assert not np.array_equal(np.asarray(walk_frames[2]), np.asarray(base))
    for frame in walk_frames:
        assert frame.size == (32, 32)
        colors = set(tuple(int(c) for c in row) for row in np.unique(np.asarray(frame).reshape(-1, 4), axis=0))
        assert colors <= base_colors, f"Animator invented off-palette colors: {colors - base_colors}"


def test_batch_manifest_parsing() -> None:
    from pixelgen.batch import load_batch_manifest
    from pixelgen.runner import RecipeMode

    manifest = load_batch_manifest(Path(__file__).resolve().parents[1] / "bestiary.example.yaml")
    assert len(manifest.assets) == 3
    assert [a.mode for a in manifest.assets] == [
        RecipeMode.HERO,
        RecipeMode.ARCHETYPE,
        RecipeMode.STATIC,
    ]


def test_style_presets_and_three_mode_palette_engine() -> None:
    from pixelgen.models import PaletteMode, PaletteSpec
    from pixelgen.presets import list_style_presets
    from pixelgen.sanitizer.color import resolve_palette

    styles = list_style_presets()
    assert {"snes_topdown", "downwell_3color", "sidescroller_gothic"} <= set(styles.keys())

    # Synthetic image with black, white, red, AND bright cyan (missing from downwell_3)
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    img[:, :, 3] = 255
    img[0:4, :, :3] = (20, 16, 19)
    img[4:8, :, :3] = (255, 255, 255)
    img[8:12, :, :3] = (224, 40, 56)
    img[12:16, :, :3] = (0, 230, 240)  # high-error cyan

    # 1. STRICT 3-color mode must NEVER exceed 3 colors
    rgb_strict, hex_strict, _ = resolve_palette(
        [img], PaletteSpec(mode=PaletteMode.STRICT, base="downwell_3")
    )
    assert len(rgb_strict) == 3
    assert len(hex_strict) == 3

    # 2. EXPANDABLE mode keeps all 3 base colors and adds missing cyan up to max_colors=5
    rgb_exp, hex_exp, _ = resolve_palette(
        [img],
        PaletteSpec(mode=PaletteMode.EXPANDABLE, base="downwell_3", max_colors=5, expand_threshold=0.08),
    )
    assert len(rgb_exp) > 3 and len(rgb_exp) <= 5
    assert set(hex_strict) <= set(hex_exp)

    # 3. EXPANDABLE mode adds ZERO colors when image already fits base palette
    img_exact = img.copy()
    img_exact[12:16, :, :3] = (224, 40, 56)
    rgb_noexp, _, _ = resolve_palette(
        [img_exact],
        PaletteSpec(mode=PaletteMode.EXPANDABLE, base="downwell_3", max_colors=8, expand_threshold=0.08),
    )
    assert len(rgb_noexp) == 3


def test_composable_animation_suite_invariants() -> None:
    from pixelgen.sanitizer import build_animation_suite

    base = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)
    draw.rectangle([10, 4, 21, 20], fill=(224, 40, 56, 255))
    draw.rectangle([11, 21, 14, 29], fill=(20, 16, 19, 255))
    draw.rectangle([17, 21, 20, 29], fill=(20, 16, 19, 255))

    pal_rgb = np.asarray([[20, 16, 19], [224, 40, 56], [255, 255, 255]], dtype=np.uint8)
    allowed = {tuple(int(c) for c in row) for row in pal_rgb}

    frames, tags = build_animation_suite(
        base, animations=["idle", "walk", "hit", "death"], palette_rgb=pal_rgb
    )
    assert [t.name for t in tags] == ["idle", "walk", "hit", "death"]
    assert len(frames) == 2 + 4 + 2 + 4
    for f in frames:
        arr = np.asarray(f)
        opaque = arr[arr[..., 3] == 255, :3]
        for rgb in np.unique(opaque, axis=0):
            assert tuple(int(c) for c in rgb) in allowed


def test_4dir_procedural_walk_animator_invariants() -> None:
    from pixelgen.sanitizer import animate_walk_4dir

    base = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)
    draw.rectangle([10, 4, 21, 20], fill=(168, 38, 51, 255))
    draw.rectangle([11, 21, 14, 29], fill=(84, 54, 40, 255))
    draw.rectangle([17, 21, 20, 29], fill=(84, 54, 40, 255))

    pal_rgb = np.asarray([[20, 16, 19], [43, 28, 23], [84, 54, 40], [168, 38, 51]], dtype=np.uint8)
    allowed = {tuple(int(c) for c in row) for row in pal_rgb}

    frames, tags = animate_walk_4dir(base, base, base, palette_rgb=pal_rgb, n_frames=4)
    assert len(frames) == 16
    assert [t.name for t in tags] == ["walk_down", "walk_up", "walk_right", "walk_left"]
    for f in frames:
        arr = np.asarray(f)
        opaque = arr[arr[..., 3] == 255, :3]
        for rgb in np.unique(opaque, axis=0):
            assert tuple(int(c) for c in rgb) in allowed


def test_front_contour_and_view_consistency_scorer(tmp_path: Path) -> None:
    from pixelgen.comfy import extract_front_outer_contour, generate_matched_side_silhouette
    from pixelgen.runner import score_view_candidate

    front = np.zeros((128, 128, 4), dtype=np.uint8)
    front[20:110, 40:88, :3] = (140, 140, 150)
    front[20:110, 40:88, 3] = 255

    contour_p = extract_front_outer_contour(front, tmp_path / "contour.png")
    side_p = generate_matched_side_silhouette(front, tmp_path / "side.png")
    assert contour_p.is_file() and Image.open(contour_p).size == (128, 128)
    assert side_p.is_file() and Image.open(side_p).size == (128, 128)

    # Identical silhouette & color must score near 1.0, wrong color/size much lower
    wrong = np.zeros((128, 128, 4), dtype=np.uint8)
    wrong[60:90, 50:70, :3] = (20, 220, 40)
    wrong[60:90, 50:70, 3] = 255
    assert score_view_candidate(front, front, is_back=True) > 0.95
    assert score_view_candidate(front, wrong, is_back=True) < 0.45


def test_mesh3d_orthographic_contour_renderer(tmp_path: Path) -> None:
    import trimesh
    from pixelgen.mesh3d import render_mesh_view_contour

    # Asymmetric box (wider in X than Z) so 0° and 90° contours must differ
    box = trimesh.creation.box(extents=[2.0, 3.0, 0.8])
    glb_path = tmp_path / "test_char.glb"
    box.export(glb_path)

    front_p = render_mesh_view_contour(glb_path, azimuth_deg=0.0, save_path=tmp_path / "c0.png", target_size=256)
    side_p = render_mesh_view_contour(glb_path, azimuth_deg=90.0, save_path=tmp_path / "c90.png", target_size=256)

    arr0 = np.asarray(Image.open(front_p).convert("L"))
    arr90 = np.asarray(Image.open(side_p).convert("L"))
    assert arr0.shape == (256, 256)
    assert arr90.shape == (256, 256)
    assert (arr0 > 128).sum() > 200, "Front 3D contour is unexpectedly empty"
    assert (arr90 > 128).sum() > 200, "Side 3D contour is unexpectedly empty"
    assert not np.array_equal(arr0, arr90), "0° and 90° orthographic contours must differ for an asymmetric mesh"

    from pixelgen.mesh3d import render_mesh_depth_turnaround

    hero = np.zeros((128, 128, 4), dtype=np.uint8)
    hero[16:112, 40:88, :3] = (180, 90, 60)
    hero[16:112, 40:88, 3] = 255
    d_p, i_p, m_p = render_mesh_depth_turnaround(
        glb_path,
        hero,
        depth_save_path=tmp_path / "depth.png",
        init_save_path=tmp_path / "init.png",
        mask_save_path=tmp_path / "mask.png",
        tile_size=128,
        raster_res=64,
    )
    depth_arr = np.asarray(Image.open(d_p).convert("L"))
    mask_arr = np.asarray(Image.open(m_p).convert("L"))
    assert depth_arr.shape == (128, 384)
    assert mask_arr[:, :128].max() == 0, "Slot 0 (Front) must be frozen (mask == 0)"
    assert mask_arr[:, 128:].min() == 255, "Slots 1 & 2 (Side & Back) must be denoised (mask == 255)"
    assert depth_arr[:, 128:256].max() > 150, "Middle (Side) 3D depth slot must have bright foreground depth"


def test_side_walk_isolates_hanging_weapon_from_legs() -> None:
    from pixelgen.sanitizer import animate_walk_side

    # Side-profile sprite: head & legs at x=28..35, PLUS a hanging axe/cloak tip far left at x=16..18 down to ankles!
    sprite = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sprite)
    draw.rectangle([28, 8, 35, 22], fill=(180, 180, 190, 255))   # head/helmet
    draw.rectangle([28, 23, 35, 44], fill=(140, 80, 50, 255))    # torso
    draw.rectangle([29, 45, 34, 58], fill=(90, 50, 35, 255))     # boots under torso
    draw.rectangle([16, 36, 18, 56], fill=(160, 160, 170, 255))  # hanging weapon at ankle height

    frames = animate_walk_side(sprite, stride_px=2, step_lift_px=1, body_bob_px=1, n_frames=4)
    # Weapon tip at x=16..18 must stay attached to upper_mask (dx=0, only bobbing vertically), NEVER swinging horizontally!
    step_arr = np.asarray(frames[0])
    assert step_arr[50, 17, 3] == 255, "Hanging weapon at ankle height should stay at x=17 (not swung as a leg)"
    assert step_arr[50, 14, 3] == 0, "Hanging weapon must not swing left like a detached leg"


def test_rembg_restores_enclosed_non_bg_holes_only() -> None:
    from pixelgen.sanitizer.engine import _restore_enclosed_non_bg_holes

    # 32x32 mid-gray background with a dark-outlined steel helmet containing:
    # (a) a bright silver cheekplate hole (should be RESTORED)
    # (b) a true mid-gray background gap enclosed inside an arm loop (should STAY transparent)
    img = np.full((32, 32, 4), (128, 128, 128, 255), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    # Outer ring 1 (helmet) at [4:14, 4:14] with bright silver interior [7:11, 7:11]
    img[4:14, 4:14, :3] = (30, 30, 35)
    img[7:11, 7:11, :3] = (215, 215, 225)
    mask[4:14, 4:14] = True
    mask[7:11, 7:11] = False  # falsely punched by rembg!

    # Outer ring 2 (arm loop) at [18:28, 18:28] enclosing TRUE background gray [21:25, 21:25]
    img[18:28, 18:28, :3] = (90, 50, 40)
    img[21:25, 21:25, :3] = (128, 128, 128)
    mask[18:28, 18:28] = True
    mask[21:25, 21:25] = False  # genuine bg gap!

    fixed = _restore_enclosed_non_bg_holes(img, mask)
    assert fixed[8, 8], "Falsely punched silver helmet interior must be restored"
    assert not fixed[22, 22], "Genuine enclosed background gap must remain transparent"

    # Also verify small pure-white armor specular highlight on a pure-white background IS restored!
    white_img = np.full((64, 64, 4), (255, 255, 255, 255), dtype=np.uint8)
    w_mask = np.zeros((64, 64), dtype=bool)
    white_img[10:54, 16:48, :3] = (80, 140, 220)   # blue plate armor
    white_img[26:30, 28:34, :3] = (252, 253, 255)  # bright white specular highlight on chest
    w_mask[10:54, 16:48] = True
    w_mask[26:30, 28:34] = False  # falsely punched by rembg on white bg!
    w_fixed = _restore_enclosed_non_bg_holes(white_img, w_mask)
    assert w_fixed[28, 30], "White armor specular highlight enclosed on white bg must be restored"


def test_tight_crop_on_white_always_square_pads_tall_sprites(tmp_path: Path) -> None:
    from pixelgen.runner import _tight_crop_on_white

    # Tall skinny character (30x110) on white background — must be square-padded so CLIPVisionEncode(crop='center')
    # never decapitates the head or clips the boots!
    tall = Image.new("RGBA", (128, 128), (255, 255, 255, 255))
    draw = ImageDraw.Draw(tall)
    draw.rectangle([49, 8, 78, 118], fill=(150, 30, 40, 255))

    out_p = _tight_crop_on_white(tall, tmp_path / "ref_sq.png")
    out_im = Image.open(out_p)
    assert out_im.width == out_im.height, f"Expected square padded ref, got {out_im.size}"
    assert out_im.width >= 110, "Square pad must fit full character height without clipping"


def test_modular_weapon_sockets_and_zero_mixel_compositor() -> None:
    from pixelgen.sanitizer import composite_weapon_on_frames, detect_hand_sockets, detect_weapon_grip

    # Simple 4-dir 64x64 unarmed character
    char_frame = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(char_frame)
    draw.rectangle([22, 10, 41, 56], fill=(140, 80, 60, 255))

    # Crisp upright 24x24 battleaxe prop (wooden handle at x=12, steel blade at top)
    axe = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ad = ImageDraw.Draw(axe)
    ad.rectangle([11, 4, 13, 21], fill=(120, 70, 30, 255))  # handle
    ad.rectangle([5, 3, 19, 10], fill=(200, 205, 215, 255))  # steel blade

    gx, gy = detect_weapon_grip(np.asarray(axe))
    assert 10 <= gx <= 14 and 15 <= gy <= 20, f"Unexpected weapon grip: {(gx, gy)}"

    tags = [
        AnimationTag(name="walk_down", from_frame=0, to_frame=0, duration_ms=150),
        AnimationTag(name="walk_up", from_frame=1, to_frame=1, duration_ms=150),
        AnimationTag(name="walk_right", from_frame=2, to_frame=2, duration_ms=150),
        AnimationTag(name="walk_left", from_frame=3, to_frame=3, duration_ms=150),
    ]
    frames = [char_frame.copy() for _ in range(4)]
    sockets = detect_hand_sockets(frames, tags)
    assert len(sockets) == 4
    assert sockets[0].x < sockets[1].x, "Front right-hand (viewer left) must mirror to viewer right on Back view"
    assert sockets[2].flip_x is False and sockets[3].flip_x is True

    composited, w_layers = composite_weapon_on_frames(frames, axe, sockets)
    assert len(composited) == 4 and len(w_layers) == 4
    for cf in composited:
        arr = np.asarray(cf)
        # Binary alpha invariant preserved (0 or 255 only)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
        # Steel blade pixels must be present in composited frame
        assert np.any((arr[..., 0] == 200) & (arr[..., 3] == 255))


def test_per_band_color_scorer_penalizes_helmet_color_drift_and_zero123_slicer() -> None:
    from pixelgen.runner import score_view_candidate
    from pixelgen.zero123 import slice_zero123_grid

    # Paladin-like front sprite: BLUE helmet (top 35%), BLUE torso, GOLD boots (bottom 30%)
    front = np.zeros((100, 100, 4), dtype=np.uint8)
    front[10:40, 35:65] = (60, 130, 230, 255)   # blue helmet
    front[40:72, 35:65] = (70, 140, 225, 255)   # blue torso
    front[72:95, 35:65] = (230, 185, 50, 255)   # gold boots

    # Good side sprite: keeps BLUE helmet & GOLD boots
    good_side = front.copy()
    # Bad side sprite: swaps GOLD onto helmet & BLUE onto boots (same global colors, wrong bands!)
    swapped_side = np.zeros((100, 100, 4), dtype=np.uint8)
    swapped_side[10:40, 35:65] = (230, 185, 50, 255)  # WRONG gold helmet!
    swapped_side[40:72, 35:65] = (70, 140, 225, 255)
    swapped_side[72:95, 35:65] = (60, 130, 230, 255)

    sc_good = score_view_candidate(front, good_side, is_back=False)
    sc_bad = score_view_candidate(front, swapped_side, is_back=False)
    assert sc_good - sc_bad > 0.15, f"Per-band color scorer must penalize helmet color swap ({sc_good:.3f} vs {sc_bad:.3f})"

    # Verify Zero123++ 2x3 grid slicer produces all 7 named tiles of exact 320x320 dimensions
    grid = Image.new("RGB", (640, 960), (255, 255, 255))
    tiles = slice_zero123_grid(grid)
    assert len(tiles) == 7
    assert tiles["side_right_topdown"].size == (320, 320)


def test_4dir_combat_slash_cast_and_playable_sandbox(tmp_path: Path) -> None:
    from pixelgen.sandbox import build_playable_sandbox_html
    from pixelgen.sanitizer import animate_combat_4dir

    char = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(char).rectangle([22, 12, 41, 56], fill=(80, 130, 220, 255))

    sword = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sword)
    sd.rectangle([11, 2, 13, 16], fill=(235, 240, 250, 255))
    sd.rectangle([8, 16, 16, 18], fill=(220, 175, 50, 255))
    sd.rectangle([11, 18, 13, 22], fill=(120, 70, 30, 255))

    allowed_rgb = {(80, 130, 220), (235, 240, 250), (220, 175, 50), (120, 70, 30)}
    views = {d: char.copy() for d in ("down", "up", "right", "left")}

    for mode, prefix in (("slash", "attack"), ("cast", "cast")):
        frames, tags = animate_combat_4dir(views, sword, combat_style=mode, start_frame=0)
        assert len(frames) == 16
        assert [t.name for t in tags] == [f"{prefix}_down", f"{prefix}_up", f"{prefix}_right", f"{prefix}_left"]
        for f in frames:
            arr = np.asarray(f)
            assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}, "Combat frame must preserve binary alpha"
            opaque = arr[arr[..., 3] == 255, :3]
            for rgb in np.unique(opaque, axis=0):
                assert tuple(int(v) for v in rgb) in allowed_rgb, f"Combat VFX invented off-palette color: {rgb}"

    # Verify playable HTML5 sandbox generator builds a self-contained HTML file
    sheet = Image.new("RGBA", (64 * 4, 64), (0, 0, 0, 0))
    for i in range(4):
        sheet.paste(char, (i * 64, 0))
    sheet.save(tmp_path / "hero_sheet.png")
    html_p = build_playable_sandbox_html(tmp_path)
    assert html_p.is_file()
    content = html_p.read_text(encoding="utf-8")
    assert "data:image/png;base64," in content and "triggerAttack" in content
    assert "feetOffset" in content and "has8Dir" in content


def test_8dir_walk_sockets_combat_and_sandbox_feet_offset(tmp_path: Path) -> None:
    from pixelgen.sanitizer import animate_combat_4dir, animate_walk_8dir, detect_hand_sockets

    char = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(char).rectangle([22, 12, 41, 60], fill=(80, 130, 220, 255))

    frames, tags = animate_walk_8dir(char, char, char, char, char, n_frames=4)
    assert len(frames) == 32
    expected_tags = [
        "walk_down", "walk_up", "walk_right", "walk_left",
        "walk_down_right", "walk_down_left", "walk_up_right", "walk_up_left",
    ]
    assert [t.name for t in tags] == expected_tags

    sockets = detect_hand_sockets(frames, tags)
    assert len(sockets) == 32
    # Diagonal back views must place weapon behind torso, front diagonals in front
    assert sockets[16].z_order == "front"  # walk_down_right
    assert sockets[20].z_order == "front"  # walk_down_left
    assert sockets[24].z_order == "back"   # walk_up_right
    assert sockets[28].z_order == "back"   # walk_up_left

    sword = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ImageDraw.Draw(sword).rectangle([11, 2, 13, 22], fill=(235, 240, 250, 255))
    views8 = {d: char.copy() for d in ("down", "up", "right", "left", "down_right", "down_left", "up_right", "up_left")}
    c_frames, c_tags = animate_combat_4dir(views8, sword, combat_style="slash", start_frame=32)
    assert len(c_frames) == 32
    assert len(c_tags) == 8
    assert c_tags[-1].name == "attack_up_left"


def test_3d_color_projection_and_white_fringe_and_lavender_shadow(tmp_path: Path) -> None:
    import trimesh
    from pixelgen.mesh3d import render_mesh_depth_pair
    from pixelgen.sanitizer.engine import _trim_white_border_fringe, remove_post_rembg_floor_shadow

    # 1. Verify 3D Front+Back color projection paints blue on front and red on back at 138 deg
    mesh_path = tmp_path / "box.glb"
    trimesh.creation.box(extents=(1.0, 2.0, 1.0)).export(mesh_path)
    front_rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    front_rgba[8:56, 16:48] = (40, 110, 230, 255)  # blue front
    back_rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    back_rgba[8:56, 16:48] = (220, 45, 55, 255)    # red back

    _, init_p, _ = render_mesh_depth_pair(
        mesh_path,
        front_rgba,
        azimuth_deg=138.0,
        depth_save_path=tmp_path / "d.png",
        init_save_path=tmp_path / "i.png",
        mask_save_path=tmp_path / "m.png",
        tile_size=128,
        raster_res=64,
        back_hero_rgba=back_rgba,
    )
    init_arr = np.asarray(Image.open(init_p).convert("RGB"))
    slot1 = init_arr[:, 128:]
    # Slot 1 at 138 deg (back-3/4 view) must contain significant red pixels projected from back_rgba!
    red_px = np.sum((slot1[..., 0] > 180) & (slot1[..., 1] < 80) & (slot1[..., 2] < 80))
    assert int(red_px) > 50, f"Expected back red color projected onto 3D mesh at 138 deg, got {red_px}px"

    # 2. Verify _trim_white_border_fringe removes 1px white halo around dark sprite but preserves interior white highlight
    spr = np.zeros((20, 20, 4), dtype=np.uint8)
    spr[5:15, 5:15] = (40, 80, 180, 255)   # blue body
    spr[9:11, 9:11] = (255, 255, 255, 255) # genuine interior white highlight
    spr[5:15, 4] = (255, 255, 255, 255)    # 1px outer white rembg halo
    trimmed = _trim_white_border_fringe(spr)
    assert int(np.sum(trimmed[5:15, 4, 3] > 0)) == 0, "Outer 1px white halo should be trimmed"
    assert int(np.sum(trimmed[9:11, 9:11, 3] == 255)) == 4, "Interior white highlight must remain intact"

    # 3. Verify remove_post_rembg_floor_shadow strips lavender drop-shadow at boot level without eating gold boot
    leg = np.zeros((40, 40, 4), dtype=np.uint8)
    leg[4:38, 14:26] = (180, 130, 50, 255)  # gold body/boots
    leg[33:38, 10:14] = (140, 112, 179, 255)  # lavender floor shadow touching left boot
    cleaned = remove_post_rembg_floor_shadow(leg)
    assert int(np.sum(cleaned[33:38, 10:14, 3] > 0)) == 0, "Lavender floor shadow at boot level must be stripped"
    assert int(np.sum(cleaned[33:38, 14:26, 3] == 255)) == 60, "Gold boots must remain untouched"


def test_img2img_workflow_builder_and_lock_shape() -> None:
    from pixelgen.comfy import build_sdxl_img2img_workflow

    wf_plain = build_sdxl_img2img_workflow(
        prompt="cursed death knight", init_image_name="init.png", denoise=0.55
    )
    assert wf_plain["9"]["inputs"]["denoise"] == 0.55
    assert wf_plain["9"]["inputs"]["latent_image"] == ["21", 0]
    assert "8" not in wf_plain

    wf_locked = build_sdxl_img2img_workflow(
        prompt="cursed death knight",
        init_image_name="init.png",
        denoise=0.68,
        control_image_name="contour.png",
        cn_strength=0.55,
    )
    assert wf_locked["9"]["inputs"]["denoise"] == 0.68
    assert wf_locked["8"]["class_type"] == "ControlNetApplyAdvanced"
    assert wf_locked["9"]["inputs"]["positive"] == ["8", 0]


def test_seamless_tileset_autotile_and_sandbox_floor(tmp_path: Path) -> None:
    from pixelgen.sandbox import build_playable_sandbox_html
    from pixelgen.sanitizer import (
        build_autotile_tileset,
        build_seam_cross_mask,
        half_offset_wrap,
        render_tileset_demo_map,
    )

    # 1. half_offset_wrap must be its own exact inverse on even dimensions
    src = Image.new("RGB", (64, 64), (40, 50, 70))
    ImageDraw.Draw(src).rectangle([0, 0, 15, 15], fill=(120, 180, 90))
    wrapped = half_offset_wrap(src)
    restored = half_offset_wrap(wrapped)
    assert np.array_equal(np.asarray(src), np.asarray(restored))

    # 2. Cross mask must cover center (255) and keep corners frozen (0)
    mask = np.asarray(build_seam_cross_mask(64, band_ratio=0.25).convert("L"))
    assert mask[32, 32] == 255 and mask[0, 0] == 0 and mask[63, 63] == 0

    # 3. 4x4 autotile sheet must enforce exact size, opaque alpha, and strict indexed palette
    base = Image.new("RGB", (128, 128), (65, 58, 72))
    over = Image.new("RGB", (128, 128), (58, 130, 62))
    sheet, pal_hex, meta = build_autotile_tileset(base, over, tile_size=32)
    assert sheet.size == (128, 128)
    assert meta["tile_size"] == 32 and len(meta["tiles"]) == 16
    s_arr = np.asarray(sheet)
    assert int(s_arr[..., 3].min()) == 255, "Tileset must have zero transparent pixels"
    assert len(np.unique(s_arr[..., :3].reshape(-1, 3), axis=0)) <= len(pal_hex)

    demo = render_tileset_demo_map(sheet, tile_size=32, scale=2)
    assert demo.size == (8 * 32 * 2, 6 * 32 * 2)

    # 4. Sandbox HTML must embed tileset AND Y-sorted props when provided
    tdir = tmp_path / "ts"
    tdir.mkdir()
    sheet.save(tdir / "demo_tileset.png")
    pdir = tmp_path / "props"
    pdir.mkdir()
    Image.new("RGBA", (32, 32), (120, 80, 40, 255)).save(pdir / "crate_sheet.png")
    cdir = tmp_path / "hero"
    cdir.mkdir()
    Image.new("RGBA", (64 * 4, 64), (80, 120, 200, 255)).save(cdir / "hero_sheet.png")
    html_p = build_playable_sandbox_html(cdir, tileset_dir=tdir, props_dir=pdir)
    txt = html_p.read_text(encoding="utf-8")
    assert "const hasTileset = true;" in txt and "MAP_LAYOUT" in txt
    assert "const PROPS =" in txt and "drawables.sort" in txt and '"crate"' in txt


def test_animated_flame_loop_invariants_and_glow_prop(tmp_path: Path) -> None:
    from pixelgen.sandbox import build_playable_sandbox_html
    from pixelgen.sanitizer import animate_flame, build_animation_suite

    # Synthetic 32x32 standing torch: brown wooden handle (y=16..30), orange-yellow flame (y=5..15)
    torch = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(torch)
    d.rectangle([14, 16, 17, 30], fill=(90, 55, 30, 255))     # handle
    d.rectangle([12, 11, 19, 15], fill=(220, 95, 25, 255))    # outer flame
    d.rectangle([14, 6, 17, 13], fill=(255, 220, 90, 255))    # bright flame core

    allowed = {(90, 55, 30), (220, 95, 25), (255, 220, 90)}
    frames, tags = build_animation_suite(torch, ["flame"])
    assert len(frames) == 6 and tags[0].name == "flame"

    base_arr = np.asarray(torch)
    diffs = 0
    for f in frames:
        arr = np.asarray(f)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}, "Flame must preserve binary alpha"
        # Handle bottom (y=20..30) must stay 100% frozen across all 6 frames!
        assert np.array_equal(arr[20:31, :, :], base_arr[20:31, :, :]), "Torch handle must not morph!"
        opaque = arr[arr[..., 3] == 255, :3]
        for rgb in np.unique(opaque, axis=0):
            assert tuple(int(v) for v in rgb) in allowed, f"Flame invented off-palette color: {rgb}"
        if not np.array_equal(arr, base_arr):
            diffs += 1
    assert diffs >= 4, "Flame frames must visibly animate across the 6-frame loop"

    # Multi-frame torch prop in sandbox must be auto-detected with frames=6 and glow=True
    pdir = tmp_path / "props"
    pdir.mkdir()
    strip = Image.new("RGBA", (32 * 6, 32), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        strip.paste(f, (i * 32, 0))
    strip.save(pdir / "standing_torch_sheet.png")
    cdir = tmp_path / "hero"
    cdir.mkdir()
    Image.new("RGBA", (64, 64), (80, 120, 200, 255)).save(cdir / "hero_sheet.png")
    html_p = build_playable_sandbox_html(cdir, props_dir=pdir)
    txt = html_p.read_text(encoding="utf-8")
    assert '"frames": 6' in txt and '"glow": true' in txt


def test_animated_fireflies_jar_invariants() -> None:
    from pixelgen.sanitizer import build_animation_suite

    # Synthetic 36x36 glass jar: brown cork lid (y=4..10), dark glass body (y=11..32), yellow firefly dot
    jar = Image.new("RGBA", (36, 36), (0, 0, 0, 0))
    d = ImageDraw.Draw(jar)
    d.rectangle([13, 4, 22, 10], fill=(130, 85, 45, 255))    # cork lid
    d.rectangle([8, 11, 27, 32], fill=(35, 58, 72, 255))     # glass interior
    d.rectangle([16, 18, 17, 19], fill=(255, 230, 110, 255)) # warm bright firefly
    d.rectangle([19, 22, 20, 23], fill=(230, 170, 60, 255))  # warm mid glow

    allowed = {(130, 85, 45), (35, 58, 72), (255, 230, 110), (230, 170, 60)}
    frames, tags = build_animation_suite(jar, ["fireflies"])
    assert len(frames) == 8 and tags[0].name == "fireflies"

    base_arr = np.asarray(jar)
    unique_frames = set()
    for f in frames:
        arr = np.asarray(f)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
        # Cork lid (y=4..10) and outer silhouette must remain 100% pixel-identical!
        assert np.array_equal(arr[4:11, :, :], base_arr[4:11, :, :]), "Cork lid must stay frozen"
        assert np.array_equal(arr[..., 3], base_arr[..., 3]), "Fireflies must NEVER escape glass silhouette"
        opaque = arr[arr[..., 3] == 255, :3]
        for rgb in np.unique(opaque, axis=0):
            assert tuple(int(v) for v in rgb) in allowed, f"Fireflies invented off-palette color: {rgb}"
        unique_frames.add(arr.tobytes())
    assert len(unique_frames) >= 6, "Fireflies must orbit cleanly across the 8-frame loop"


def test_isolate_primary_object_drops_duplicate_props() -> None:
    from pixelgen.sanitizer.engine import isolate_primary_object

    # Canvas with 1 main jar (20x24 = 480px) and 2 smaller duplicate jars (8x10 = 80px each)
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[20:44, 22:42] = (120, 180, 90, 255)   # main object (480 px)
    rgba[10:20, 4:12] = (120, 180, 90, 255)    # duplicate 1 (80 px)
    rgba[45:55, 50:58] = (120, 180, 90, 255)   # duplicate 2 (80 px)

    isolated = isolate_primary_object(rgba)
    assert int(np.sum(isolated[20:44, 22:42, 3] == 255)) == 480
    assert int(np.sum(isolated[10:20, 4:12, 3] > 0)) == 0
    assert int(np.sum(isolated[45:55, 50:58, 3] > 0)) == 0


def test_enclosed_hole_discriminates_white_specular_vs_dark_outlined_bg_gap() -> None:
    from pixelgen.sanitizer.engine import _restore_enclosed_non_bg_holes

    # White background with a sprite containing BOTH:
    # 1) A bright white specular highlight surrounded by bright blue armor (L >= 0.36) -> MUST be restored
    # 2) A white background gap between arm and torso surrounded by dark outline (L < 0.36) -> MUST stay transparent
    img = np.full((64, 64, 4), (255, 255, 255, 255), dtype=np.uint8)
    fg = np.zeros((64, 64), dtype=bool)
    img[8:56, 12:52, :3] = (90, 150, 230)  # bright blue armor body
    fg[8:56, 12:52] = True

    # 1) White specular on bright blue chest (border L ~ 0.65)
    img[18:22, 22:26, :3] = (254, 254, 255)
    fg[18:22, 22:26] = False

    # 2) Dark-outlined arm-torso gap (border is dark outline (18, 16, 20), L ~ 0.14)
    img[30:38, 34:42, :3] = (18, 16, 20)
    img[32:36, 36:40, :3] = (255, 255, 255)
    fg[32:36, 36:40] = False

    fixed = _restore_enclosed_non_bg_holes(img, fg)
    assert fixed[20, 24], "White specular surrounded by bright armor must be restored"
    assert not fixed[34, 38], "White background gap surrounded by dark outline must stay transparent"


def test_comfy_client_retries_on_transient_disconnect_and_free_vram() -> None:
    import httpx
    from pixelgen.comfy.client import ComfyClient

    reconnected = {"count": 0}
    attempts = {"post": 0}

    def _on_disc() -> None:
        reconnected["count"] += 1

    client = ComfyClient("http://127.0.0.1:8188", max_retries=2, retry_delay=0.0, on_disconnect=_on_disc)

    class _FakeResp:
        def __init__(self, code: int, payload: dict) -> None:
            self.status_code = code
            self._payload = payload
            self.text = ""

        def json(self) -> dict:
            return self._payload

    class _FakeHttp:
        def post(self, url: str, **kwargs):
            if url == "/free":
                return _FakeResp(200, {})
            attempts["post"] += 1
            if attempts["post"] == 1:
                raise httpx.ReadError("WinError 10054 simulated disconnect")
            return _FakeResp(200, {"prompt_id": "abc-123"})

        def close(self) -> None:
            pass

    client._http = _FakeHttp()
    client._reset_http = lambda: setattr(client, "_http", _FakeHttp())

    assert client.free_vram(unload_models=False) is True
    pid = client.queue_prompt({"1": {}})
    assert pid == "abc-123"
    assert attempts["post"] == 2 and reconnected["count"] == 1


def test_pipeline_runner_equip_mode_offline(tmp_path: Path) -> None:
    import json
    from pixelgen.config import PipelineConfig
    from pixelgen.runner import AssetRecipe, PipelineRunner, RecipeMode

    cdir = tmp_path / "char"
    cdir.mkdir()
    sheet = Image.new("RGBA", (64 * 4, 64), (0, 0, 0, 0))
    for i in range(4):
        ImageDraw.Draw(sheet).rectangle([i * 64 + 22, 12, i * 64 + 41, 56], fill=(80, 130, 220, 255))
    sheet.save(cdir / "hero_sheet.png")

    sword_p = tmp_path / "sword.png"
    sword = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ImageDraw.Draw(sword).rectangle([11, 2, 13, 21], fill=(230, 235, 245, 255))
    sword.save(sword_p)

    runner = PipelineRunner(PipelineConfig(output_dir=tmp_path / "out"))
    recipe = AssetRecipe(
        name="equipped_hero",
        mode=RecipeMode.EQUIP,
        input_path=cdir,
        weapon_path=sword_p,
        combat="slash",
    )
    res = runner.run(recipe, out_dir=tmp_path / "out" / "equipped_hero")
    assert res.sheet_png_path.is_file()
    assert res.atlas_json_path.is_file()
    atlas = json.loads(res.atlas_json_path.read_text(encoding="utf-8"))
    assert "sockets" in atlas and len(atlas["sockets"]) == 4


def test_godot_and_unity_exporters_for_sprites_and_tilesets(tmp_path: Path) -> None:
    import json
    from pixelgen.exporters import export_for_engine

    # 1. Character spritesheet with tags + sockets
    cdir = tmp_path / "knight"
    cdir.mkdir()
    sheet = Image.new("RGBA", (64 * 4, 64), (0, 0, 0, 0))
    for i in range(4):
        ImageDraw.Draw(sheet).rectangle([i * 64 + 16, 8, i * 64 + 48, 60], fill=(90, 140, 210, 255))
    sheet.save(cdir / "knight_sheet.png")
    atlas = {
        "frames": [
            {"filename": f"knight {i}.aseprite", "frame": {"x": i * 64, "y": 0, "w": 64, "h": 64}, "duration": 125}
            for i in range(4)
        ],
        "meta": {
            "frameTags": [
                {"name": "walk_down", "from": 0, "to": 1},
                {"name": "attack_down", "from": 2, "to": 3},
            ]
        },
        "sockets": [{"frame": i, "x": 20, "y": 40, "z_order": "front"} for i in range(4)],
    }
    (cdir / "knight.json").write_text(json.dumps(atlas), encoding="utf-8")

    # Godot 4 SpriteFrames export
    g_out = export_for_engine(cdir, "godot", res_prefix="res://assets/knight/")
    assert g_out["tres"].is_file() and g_out["texture"].is_file() and g_out["sockets"].is_file()
    tres_txt = g_out["tres"].read_text(encoding="utf-8")
    assert '[gd_resource type="SpriteFrames"' in tres_txt and "format=3]" in tres_txt
    assert 'path="res://assets/knight/knight_sheet.png"' in tres_txt
    assert 'region = Rect2(192, 0, 64, 64)' in tres_txt
    assert '"name": &"walk_down"' in tres_txt and '"loop": true' in tres_txt
    assert '"name": &"attack_down"' in tres_txt and '"loop": false' in tres_txt

    # Unity .png.meta export (Point filter, Multiple spriteMode, bottom-up Y=0)
    u_out = export_for_engine(cdir, "unity", ppu=64)
    assert u_out["meta"].is_file() and u_out["texture"].is_file() and u_out["sockets"].is_file()
    meta_txt = u_out["meta"].read_text(encoding="utf-8")
    assert "spriteMode: 2" in meta_txt and "filterMode: 0" in meta_txt and "textureCompression: 0" in meta_txt
    assert "spritePixelsToUnits: 64" in meta_txt
    assert "name: knight_walk_down_0" in meta_txt and "name: knight_attack_down_1" in meta_txt
    assert "pivot: {x: 0.5, y: 0.0}" in meta_txt

    # Unreal Engine 5 Paper2D export (.paper2dsprites + import_to_ue5.py + sockets)
    ue_out = export_for_engine(cdir, "unreal")
    assert ue_out["paper2dsprites"].is_file() and ue_out["ue5_script"].is_file() and ue_out["sockets"].is_file()
    p2d = json.loads(ue_out["paper2dsprites"].read_text(encoding="utf-8"))
    assert p2d["meta"]["image"] == "knight_sheet.png"
    assert "S_knight_walk_down_00.png" in p2d["frames"] and "S_knight_attack_down_01.png" in p2d["frames"]
    ue_py = ue_out["ue5_script"].read_text(encoding="utf-8")
    compile(ue_py, str(ue_out["ue5_script"]), "exec")
    assert "TF_NEAREST" in ue_py and "TMGS_NO_MIPMAPS" in ue_py and "PaperFlipbookFactory" in ue_py

    # 2. Tileset export for Godot 4 (Terrain peering bits), Unity (bottom-up Y flip), & UE5 (PaperTileSet)
    tdir = tmp_path / "valhalla_ts"
    tdir.mkdir()
    ts_png = Image.new("RGBA", (128, 128), (60, 100, 60, 255))
    ts_png.save(tdir / "valhalla_ts_tileset.png")
    ts_meta = {
        "tile_size": 32,
        "cols": 4,
        "rows": 4,
        "tiles": {
            "top_left": {"col": 0, "row": 0, "x": 0, "y": 0, "w": 32, "h": 32},
            "bottom_right": {"col": 2, "row": 2, "x": 64, "y": 64, "w": 32, "h": 32},
        },
    }
    (tdir / "valhalla_ts_tileset.json").write_text(json.dumps(ts_meta), encoding="utf-8")

    gt_out = export_for_engine(tdir, "godot")
    gt_txt = gt_out["tres"].read_text(encoding="utf-8")
    assert '[gd_resource type="TileSet"' in gt_txt
    assert 'path="res://valhalla_ts_tileset.png"' in gt_txt
    assert "texture_region_size = Vector2i(32, 32)" in gt_txt
    assert "1:1/0/terrains_peering_bit/top_left_corner = 0" in gt_txt

    ut_out = export_for_engine(tdir, "unity", ppu=32)
    ut_txt = ut_out["meta"].read_text(encoding="utf-8")
    assert "name: valhalla_ts_top_left" in ut_txt
    # Row 0 (y=0, h=32) in 128px image must map to Unity bottom-up y = 128 - 32 = 96
    assert "y: 96" in ut_txt

    uet_out = export_for_engine(tdir, "unreal")
    uet_py = uet_out["ue5_script"].read_text(encoding="utf-8")
    compile(uet_py, str(uet_out["ue5_script"]), "exec")
    assert "PaperTileSetFactory" in uet_py and "TILE_SIZE = 32" in uet_py


def test_environment_procedural_animations_sway_float_water_invariants() -> None:
    from pixelgen.sanitizer import build_animation_suite

    # 1. Sway on a 48x48 pine tree: trunk bottom 25% must stay 100% frozen, canopy must sway
    tree = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    td = ImageDraw.Draw(tree)
    td.rectangle([21, 32, 26, 44], fill=(95, 60, 35, 255))   # trunk
    td.polygon([(24, 6), (10, 33), (38, 33)], fill=(45, 115, 65, 255))  # canopy
    allowed_tree = {(95, 60, 35), (45, 115, 65)}

    sway_frames, sway_tags = build_animation_suite(tree, ["sway"])
    assert len(sway_frames) == 6 and sway_tags[0].name == "sway"
    tree_arr = np.asarray(tree)
    sway_unique = set()
    for f in sway_frames:
        arr = np.asarray(f)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
        assert np.array_equal(arr[36:45, :, :], tree_arr[36:45, :, :]), "Tree trunk base must stay frozen"
        for rgb in np.unique(arr[arr[..., 3] == 255, :3], axis=0):
            assert tuple(int(v) for v in rgb) in allowed_tree
        sway_unique.add(arr.tobytes())
    assert len(sway_unique) >= 3, "Tree canopy must visibly sway"

    # 2. Float on a 32x32 crystal: smooth vertical bob without clipping or off-palette colors
    crystal = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    cd = ImageDraw.Draw(crystal)
    cd.rectangle([12, 8, 19, 24], fill=(60, 170, 235, 255))
    cd.rectangle([14, 11, 16, 15], fill=(210, 245, 255, 255))
    allowed_crys = {(60, 170, 235), (210, 245, 255)}

    float_frames, float_tags = build_animation_suite(crystal, ["float"])
    assert len(float_frames) == 6 and float_tags[0].name == "float"
    top_ys = set()
    for f in float_frames:
        arr = np.asarray(f)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
        for rgb in np.unique(arr[arr[..., 3] == 255, :3], axis=0):
            assert tuple(int(v) for v in rgb) in allowed_crys
        top_ys.add(int(np.nonzero(arr[..., 3] >= 128)[0].min()))
    assert len(top_ys) >= 2, "Floating crystal must bob vertically"

    # 3. Water on a 32x32 opaque tile: preserves 100% opaque alpha & strictly existing palette
    water = Image.new("RGBA", (32, 32), (35, 90, 155, 255))
    wd = ImageDraw.Draw(water)
    wd.rectangle([4, 6, 14, 8], fill=(70, 145, 205, 255))
    wd.rectangle([18, 20, 26, 22], fill=(165, 220, 245, 255))
    allowed_water = {(35, 90, 155), (70, 145, 205), (165, 220, 245)}

    water_frames, water_tags = build_animation_suite(water, ["water"])
    assert len(water_frames) == 6 and water_tags[0].name == "water"
    water_unique = set()
    for f in water_frames:
        arr = np.asarray(f)
        assert int(arr[..., 3].min()) == 255, "Water tile must stay 100% opaque"
        for rgb in np.unique(arr[..., :3].reshape(-1, 3), axis=0):
            assert tuple(int(v) for v in rgb) in allowed_water
        water_unique.add(arr.tobytes())
    assert len(water_unique) >= 5, "Water tile must visibly ripple across frames"


def test_web_ui_fastapi_endpoints_and_path_traversal_guard(tmp_path: Path) -> None:
    import json
    from fastapi.testclient import TestClient
    from pixelgen.config import PipelineConfig
    from pixelgen.web import create_app

    out_dir = tmp_path / "output"
    cdir = out_dir / "hero_demo"
    cdir.mkdir(parents=True)
    sheet = Image.new("RGBA", (64 * 2, 64), (0, 0, 0, 0))
    ImageDraw.Draw(sheet).rectangle([16, 12, 48, 56], fill=(80, 140, 220, 255))
    ImageDraw.Draw(sheet).rectangle([80, 12, 112, 56], fill=(80, 140, 220, 255))
    sheet.save(cdir / "hero_demo_sheet.png")
    (cdir / "hero_demo.json").write_text(
        json.dumps(
            {
                "frames": [
                    {"filename": "0", "frame": {"x": 0, "y": 0, "w": 64, "h": 64}, "duration": 150},
                    {"filename": "1", "frame": {"x": 64, "y": 0, "w": 64, "h": 64}, "duration": 150},
                ],
                "meta": {"frameTags": [{"name": "idle", "from": 0, "to": 1}]},
            }
        ),
        encoding="utf-8",
    )

    app = create_app(PipelineConfig(output_dir=out_dir))
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200 and "PIXELGEN FORGE" in r_home.text

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert "sway" in meta["animations"] and "water" in meta["animations"]

    r_assets = client.get("/api/assets")
    assert r_assets.status_code == 200
    assets = r_assets.json()["assets"]
    assert len(assets) == 1 and assets[0]["name"] == "hero_demo"

    # Export to Godot via Web API
    r_exp = client.post("/api/export", data={"rel_dir": "hero_demo", "engine": "godot"})
    assert r_exp.status_code == 200 and r_exp.json()["ok"] is True

    # Sandbox HTML endpoint
    r_sb = client.get("/api/sandbox", params={"character": "hero_demo"})
    assert r_sb.status_code == 200 and "data:image/png;base64," in r_sb.text

    # Path traversal must be rejected (403 or 404)
    r_bad = client.get("/api/files/../../Windows/win.ini")
    assert r_bad.status_code in (400, 403, 404)

    # Custom themes list + upload validation
    r_themes = client.get("/api/themes")
    assert r_themes.status_code == 200
    assert any(t["id"] == "cyber_dos" for t in r_themes.json()["themes"])

    r_invalid_theme = client.post(
        "/api/themes",
        files={"file": ("bad.json", json.dumps({"id": "bad", "vars": {"--bg-desktop": "javascript:alert(1)"}}).encode(), "application/json")},
    )
    assert r_invalid_theme.status_code == 400

    # 0-GPU Palette Swap via Web API (ramp mode onto gameboy_4)
    r_rec = client.post(
        "/api/recolor",
        data={"rel_dir": "hero_demo", "palette": "gameboy_4", "mode": "ramp"},
    )
    assert r_rec.status_code == 200 and r_rec.json()["ok"] is True
    rec_sheet = out_dir / "hero_demo_gameboy_4" / "hero_demo_gameboy_4_sheet.png"
    assert rec_sheet.is_file()
    rec_arr = np.asarray(Image.open(rec_sheet).convert("RGBA"))
    assert set(np.unique(rec_arr[..., 3]).tolist()) <= {0, 255}
    assert len(np.unique(rec_arr[rec_arr[..., 3] == 255, :3], axis=0)) <= 4


def test_2d_normal_map_bounce_pulse_and_companion_normal_export(tmp_path: Path) -> None:
    import json
    from pixelgen.exporters import export_for_engine
    from pixelgen.sanitizer import (
        build_animation_suite,
        generate_normal_map_for_image,
        generate_pixel_normal_map,
    )

    # 1. Normal map invariants: binary alpha preserved, flat interior == (128,128,255), bevel edges vary
    spr = np.zeros((32, 32, 4), dtype=np.uint8)
    spr[6:26, 6:26] = (90, 140, 210, 255)
    norm = generate_pixel_normal_map(spr, strength=1.6, bevel_radius=4.0)
    assert norm.shape == (32, 32, 4)
    assert np.array_equal(norm[..., 3], spr[..., 3])
    assert tuple(int(v) for v in norm[16, 16, :3]) == (128, 128, 255)
    assert int(norm[16, 7, 0]) < 120 and int(norm[16, 24, 0]) > 135

    # 2. bounce & pulse preserve binary alpha and strict on-sprite palette
    pil_spr = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(pil_spr)
    d.rectangle([10, 10, 22, 26], fill=(60, 150, 220, 255))
    d.rectangle([12, 12, 20, 22], fill=(125, 198, 242, 255))
    d.rectangle([14, 14, 18, 18], fill=(210, 245, 255, 255))
    allowed = {(60, 150, 220), (125, 198, 242), (210, 245, 255)}

    for anim_name in ("bounce", "pulse"):
        frames, tags = build_animation_suite(pil_spr, [anim_name])
        assert len(frames) == 6 and tags[0].name == anim_name
        uniq = set()
        for f in frames:
            arr = np.asarray(f)
            assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
            for rgb in np.unique(arr[arr[..., 3] == 255, :3], axis=0):
                assert tuple(int(v) for v in rgb) in allowed
            uniq.add(arr.tobytes())
        assert len(uniq) >= 3

    # 3. Companion *_normal.png is auto-copied by UE5, Godot 4, and Unity exporters
    cdir = tmp_path / "slime"
    cdir.mkdir()
    pil_spr.save(cdir / "slime_sheet.png")
    generate_normal_map_for_image(pil_spr).save(cdir / "slime_normal.png")
    for eng in ("unreal", "godot", "unity"):
        out = export_for_engine(cdir, eng)
        assert "normal_map" in out and out["normal_map"].is_file()
        if eng == "unreal":
            assert "TC_NORMALMAP" in out["ue5_script"].read_text(encoding="utf-8")


def test_sandbox_level_painter_and_tiled_tmj_export(tmp_path: Path) -> None:
    from pixelgen.sandbox import build_playable_sandbox_html

    cdir = tmp_path / "hero"
    cdir.mkdir()
    Image.new("RGBA", (64 * 4, 64), (80, 120, 200, 255)).save(cdir / "hero_sheet.png")
    tdir = tmp_path / "ts"
    tdir.mkdir()
    Image.new("RGBA", (128, 128), (60, 100, 60, 255)).save(tdir / "ts_tileset.png")

    html_p = build_playable_sandbox_html(cdir, tileset_dir=tdir)
    txt = html_p.read_text(encoding="utf-8")
    assert "Edit Map (E)" in txt
    assert "computeAutotileCell" in txt
    assert "exportTiledMap" in txt and "pixelgen_level.tmj" in txt


def test_web_ui_v1_gallery_pro_batch_normals_and_pixel_fix(tmp_path: Path) -> None:
    import io
    import json
    import zipfile
    from fastapi.testclient import TestClient
    from pixelgen.config import PipelineConfig
    from pixelgen.web import create_app

    out_dir = tmp_path / "output"
    cdir = out_dir / "knight_v1"
    cdir.mkdir(parents=True)
    sheet = Image.new("RGBA", (32 * 2, 32), (0, 0, 0, 0))
    ImageDraw.Draw(sheet).rectangle([6, 6, 25, 25], fill=(90, 140, 220, 255))
    ImageDraw.Draw(sheet).rectangle([38, 6, 57, 25], fill=(90, 140, 220, 255))
    sheet.save(cdir / "knight_v1_sheet.png")
    (cdir / "knight_v1.json").write_text(
        json.dumps(
            {
                "frames": [
                    {"filename": "0", "frame": {"x": 0, "y": 0, "w": 32, "h": 32}, "duration": 150},
                    {"filename": "1", "frame": {"x": 32, "y": 0, "w": 32, "h": 32}, "duration": 150},
                ],
                "meta": {"frameTags": [{"name": "idle", "from": 0, "to": 1}]},
            }
        ),
        encoding="utf-8",
    )

    client = TestClient(create_app(PipelineConfig(output_dir=out_dir)))

    # 1. Normal map generation
    r_norm = client.post("/api/normal-map", data={"rel_dir": "knight_v1"})
    assert r_norm.status_code == 200 and r_norm.json()["ok"] is True
    assert (cdir / "knight_v1_normal.png").is_file()

    # 2. Quick Pixel Fix save-frame (verify pixel paint AND transparent erasure persist!)
    edited = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    edited.putpixel((10, 10), (255, 200, 40, 255))  # painted gold pixel
    buf = io.BytesIO()
    edited.save(buf, format="PNG")
    r_save = client.post(
        "/api/assets/save-frame",
        data={"rel_dir": "knight_v1", "frame_index": "0"},
        files={"file": ("frame0.png", buf.getvalue(), "image/png")},
    )
    assert r_save.status_code == 200 and r_save.json()["ok"] is True
    updated = Image.open(cdir / "knight_v1_sheet.png").convert("RGBA")
    assert updated.getpixel((10, 10)) == (255, 200, 40, 255)
    assert updated.getpixel((15, 15))[3] == 0, "Erased transparent pixel must stay transparent"

    # 3. ZIP download
    r_zip = client.get("/api/assets/knight_v1/download-zip")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        names = set(zf.namelist())
        assert "knight_v1_sheet.png" in names and "knight_v1_normal.png" in names

    # 4. Manifests list
    r_man = client.get("/api/manifests")
    assert r_man.status_code == 200 and isinstance(r_man.json()["manifests"], list)

    # 5. Rename + Delete
    r_ren = client.post("/api/assets/rename", data={"rel_dir": "knight_v1", "new_name": "knight_renamed"})
    assert r_ren.status_code == 200 and (out_dir / "knight_renamed" / "knight_renamed_sheet.png").is_file()
    r_del = client.delete("/api/assets", params={"rel_dir": "knight_renamed"})
    assert r_del.status_code == 200 and not (out_dir / "knight_renamed").exists()


def test_vfx_forge_all_7_presets_invariants() -> None:
    from pixelgen.sanitizer import VFX_PRESETS, generate_vfx_frames
    from pixelgen.sanitizer.color import load_palette

    pal_rgb, _ = load_palette("gothic_night_16")
    allowed = {tuple(int(c) for c in row) for row in pal_rgb}

    assert len(VFX_PRESETS) == 7
    for eff in VFX_PRESETS:
        frames, pal_hex, dur = generate_vfx_frames(eff, size=48, n_frames=6, palette_name="gothic_night_16", seed=42)
        assert len(frames) == 6 and len(pal_hex) == 16 and dur >= 40
        uniq = set()
        for f in frames:
            arr = np.asarray(f)
            assert arr.shape == (48, 48, 4)
            assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
            opaque = arr[arr[..., 3] == 255, :3]
            for rgb in np.unique(opaque, axis=0):
                assert tuple(int(v) for v in rgb) in allowed
            uniq.add(arr.tobytes())
        assert len(uniq) >= 4, f"VFX '{eff}' must visibly animate across frames"


def test_parallax_layers_master_atlas_and_animated_gif(tmp_path: Path) -> None:
    import json
    from pixelgen.sanitizer import export_animated_gif, generate_parallax_layers, pack_master_atlas
    from pixelgen.sanitizer.color import load_palette

    # 1. 4-layer seamless parallax
    layers, pal_hex = generate_parallax_layers(palette_name="gameboy_4", width=128, height=64, seed=11)
    assert set(layers.keys()) == {"layer_0_sky", "layer_1_mountains", "layer_2_forest", "layer_3_foreground", "preview"}
    pal_rgb, _ = load_palette("gameboy_4")
    allowed = {tuple(int(c) for c in row) for row in pal_rgb}
    for lname, im in layers.items():
        arr = np.asarray(im.convert("RGBA"))
        assert arr.shape == (64, 128, 4)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
        for rgb in np.unique(arr[arr[..., 3] == 255, :3], axis=0):
            assert tuple(int(v) for v in rgb) in allowed

    # 2. Master Texture Atlas Packer + Crisp Animated GIF
    a1 = tmp_path / "hero1"
    a1.mkdir()
    s1 = Image.new("RGBA", (32 * 2, 32), (0, 0, 0, 0))
    ImageDraw.Draw(s1).rectangle([4, 4, 27, 27], fill=(90, 140, 220, 255))
    ImageDraw.Draw(s1).rectangle([36, 6, 59, 27], fill=(220, 180, 60, 255))
    s1.save(a1 / "hero1_sheet.png")
    (a1 / "hero1.json").write_text(
        json.dumps(
            {
                "frames": [
                    {"filename": "0", "frame": {"x": 0, "y": 0, "w": 32, "h": 32}, "duration": 120},
                    {"filename": "1", "frame": {"x": 32, "y": 0, "w": 32, "h": 32}, "duration": 120},
                ],
                "meta": {"frameTags": [{"name": "idle", "from": 0, "to": 1}]},
            }
        ),
        encoding="utf-8",
    )

    packed = pack_master_atlas([a1], tmp_path / "atlas_out", name="game_atlas", padding=1)
    assert packed["atlas_png"].is_file() and packed["atlas_json"].is_file()
    adata = json.loads(packed["atlas_json"].read_text(encoding="utf-8"))
    assert adata["meta"]["count"] == 2 and "hero1_f0" in adata["frames"]

    gif_p = export_animated_gif(a1, out_path=tmp_path / "hero1.gif", tag_name="idle", scale=4)
    assert gif_p.is_file()
    with Image.open(gif_p) as gim:
        assert gim.size == (128, 128) and getattr(gim, "n_frames", 1) == 2


def test_web_ui_v2_vfx_parallax_gif_and_pack_atlas(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from pixelgen.config import PipelineConfig
    from pixelgen.web import create_app

    out_dir = tmp_path / "output"
    client = TestClient(create_app(PipelineConfig(output_dir=out_dir)))

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200 and "lightning" in r_meta.json()["vfx_presets"]

    r_vfx = client.post(
        "/api/vfx",
        data={"name": "fx_boom", "effect": "explosion", "size": "32", "frames": "6", "palette": "vampire_32", "seed": "7"},
    )
    assert r_vfx.status_code == 200 and r_vfx.json()["ok"] is True
    assert (out_dir / "fx_boom" / "fx_boom_sheet.png").is_file()

    r_par = client.post(
        "/api/parallax",
        data={"name": "bg_nordic", "palette": "gothic_night_16", "width": "128", "height": "64", "seed": "42"},
    )
    assert r_par.status_code == 200 and r_par.json()["ok"] is True
    assert (out_dir / "bg_nordic" / "layer_0_sky.png").is_file()

    r_gif = client.get("/api/assets/fx_boom/gif", params={"scale": 4})
    assert r_gif.status_code == 200 and r_gif.headers["content-type"].startswith("image/gif")

    r_pack = client.post("/api/pack-atlas", data={"rel_dirs": "fx_boom", "name": "vfx_master"})
    assert r_pack.status_code == 200 and (out_dir / "vfx_master" / "vfx_master.png").is_file()


def test_sidescroller_2d_kinematics_runner_and_platformer_sandbox(tmp_path: Path) -> None:
    from pixelgen.comfy import build_sdxl_sideview_hero_workflow
    from pixelgen.config import PipelineConfig
    from pixelgen.models import BgRemoveMode
    from pixelgen.runner import AssetRecipe, PipelineRunner, RecipeMode
    from pixelgen.sanitizer import SIDESCROLLER_ANIMS, build_sidescroller_suite
    from pixelgen.sidescroller_sandbox import build_platformer_sandbox_html

    # 1. Dedicated side-profile SDXL workflow prompt
    wf = build_sdxl_sideview_hero_workflow("gothic vampire hunter")
    assert "SIDE PROFILE facing RIGHT" in wf["3"]["inputs"]["text"]

    # 2. All 8 platformer animations (27 frames) preserve binary alpha & strict palette
    hero = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    d = ImageDraw.Draw(hero)
    d.rectangle([18, 8, 30, 34], fill=(120, 40, 50, 255))
    d.rectangle([20, 34, 24, 45], fill=(60, 55, 65, 255))
    d.rectangle([25, 34, 29, 45], fill=(60, 55, 65, 255))
    d.rectangle([22, 12, 28, 18], fill=(235, 210, 190, 255))
    allowed = {(120, 40, 50), (60, 55, 65), (235, 210, 190)}

    frames, tags = build_sidescroller_suite(hero, list(SIDESCROLLER_ANIMS))
    assert len(frames) == 27
    assert [t.name for t in tags] == list(SIDESCROLLER_ANIMS)
    for f in frames:
        arr = np.asarray(f)
        assert set(np.unique(arr[..., 3]).tolist()) <= {0, 255}
        for rgb in np.unique(arr[arr[..., 3] == 255, :3], axis=0):
            assert tuple(int(v) for v in rgb) in allowed

    # 3. PipelineRunner offline SIDESCROLLER mode (0 GPU) + Platformer Sandbox HTML
    src_p = tmp_path / "hunter.png"
    hero.save(src_p)
    runner = PipelineRunner(PipelineConfig(output_dir=tmp_path / "out"))
    res = runner.run(
        AssetRecipe(
            name="hunter_2d",
            mode=RecipeMode.SIDESCROLLER,
            input_path=src_p,
            size=48,
            animations=list(SIDESCROLLER_ANIMS),
            bg_mode=BgRemoveMode.NONE,
        )
    )
    assert res.sheet_png_path.is_file() and res.atlas_json_path.is_file()

    sb_html = build_platformer_sandbox_html(res.sheet_png_path.parent)
    assert sb_html.is_file()
    txt = sb_html.read_text(encoding="utf-8")
    assert "data:image/png;base64," in txt and "scale(-1, 1)" in txt and "crouch" in txt


def test_web_ui_sidescroller_and_platformer_sandbox_endpoints(tmp_path: Path) -> None:
    import io
    import time
    from fastapi.testclient import TestClient
    from pixelgen.config import PipelineConfig
    from pixelgen.web import create_app

    out_dir = tmp_path / "output"
    client = TestClient(create_app(PipelineConfig(output_dir=out_dir)))

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200 and "jump" in r_meta.json()["sidescroller_animations"]

    hero = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    ImageDraw.Draw(hero).rectangle([16, 8, 32, 44], fill=(110, 60, 160, 255))
    buf = io.BytesIO()
    hero.save(buf, format="PNG")

    r_side = client.post(
        "/api/sidescroller",
        data={"name": "side_test", "size": "48", "animations": "idle,run,jump,attack"},
        files={"upload": ("hero.png", buf.getvalue(), "image/png")},
    )
    assert r_side.status_code == 200
    jid = r_side.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/jobs/{jid}").json()
        if st["status"] != "running":
            break
        time.sleep(0.1)
    assert st["status"] == "done", f"Sidescroller job failed: {st}"

    r_sb = client.get("/api/platformer-sandbox", params={"character": "side_test"})
    assert r_sb.status_code == 200 and "data:image/png;base64," in r_sb.text


def test_aseprite_free_pillow_fallback_and_setup_doctor_api(tmp_path: Path) -> None:
    import json
    from fastapi.testclient import TestClient
    from pixelgen.aseprite import export_to_aseprite
    from pixelgen.config import PipelineConfig
    from pixelgen.web import create_app

    # 1. Pure-Pillow fallback must export valid sheet + Aseprite-format JSON + preview without Aseprite.exe
    frames = [Image.new("RGBA", (16, 16), (40 + i * 20, 90, 180, 255)) for i in range(4)]
    spec = SpriteSpec(
        name="no_aseprite_hero",
        frame_count=4,
        grid_cols=4,
        grid_rows=1,
        animations=[AnimationTag(name="walk", from_frame=0, to_frame=3, duration_ms=130)],
        sanitizer=SanitizerConfig(target_width=16, target_height=16),
    )
    cfg = PipelineConfig(aseprite_exe=tmp_path / "missing_aseprite.exe", output_dir=tmp_path / "out")
    res = export_to_aseprite(frames, ["#285ab4"], spec, cfg)
    assert res.sheet_png_path.is_file() and res.atlas_json_path.is_file()
    assert res.preview_png_path is not None and res.preview_png_path.is_file()
    atlas = json.loads(res.atlas_json_path.read_text(encoding="utf-8"))
    assert len(atlas["frames"]) == 4 and atlas["meta"]["frameTags"][0]["name"] == "walk"

    # 2. Setup Doctor GET /api/setup returns environment + models diagnostics
    client = TestClient(create_app(cfg))
    r_setup = client.get("/api/setup")
    assert r_setup.status_code == 200
    data = r_setup.json()
    assert data["aseprite_installed"] is False
    assert isinstance(data["models"], list) and len(data["models"]) >= 4


def test_weapon_templates_straightening_grip_and_autoscale() -> None:
    from pixelgen.comfy import (
        GenerationParams,
        build_sdxl_pixel_sheet_workflow,
        classify_weapon_type,
        ensure_default_templates,
        select_weapon_template,
    )
    from pixelgen.sanitizer.sockets import (
        _bbox,
        detect_weapon_grip,
        normalize_weapon_orientation,
        prepare_weapon_sprite,
        straighten_weapon_raw,
    )

    # 1. Weapon shape classifier + 6 dedicated upright templates + biome-stripped prompt
    ensure_default_templates()
    assert classify_weapon_type("elven silver greatsword") == "sword"
    assert classify_weapon_type("nordic viking battleaxe") == "axe"
    assert classify_weapon_type("vampire ruby magic staff") == "staff"
    assert classify_weapon_type("dwarven iron warhammer") == "hammer"
    assert classify_weapon_type("royal golden halberd spear") == "spear"
    assert classify_weapon_type("hunter wooden longbow") == "bow"

    for prompt, expected_stem in (
        ("holy silver broadsword", "weapon_sword_1x1"),
        ("vampire ruby staff", "weapon_staff_1x1"),
        ("dwarven warhammer", "weapon_hammer_1x1"),
        ("viking spear", "weapon_spear_1x1"),
        ("elven longbow", "weapon_bow_1x1"),
    ):
        tpl_path, hint = select_weapon_template(prompt)
        assert tpl_path.is_file() and tpl_path.stem == expected_stem
        assert "vertical" in hint.lower()

    wf = build_sdxl_pixel_sheet_workflow(
        GenerationParams(prompt="vampire ruby staff", archetype="weapon_prop", style="snes_topdown")
    )
    pos_txt = wf["3"]["inputs"]["text"].lower()
    neg_txt = wf["4"]["inputs"]["text"].lower()
    assert "orb" in pos_txt or "crystal" in pos_txt
    assert "steel blade" not in pos_txt
    assert "diagonal" in neg_txt and "tilted" in neg_txt

    # 2. High-res PCA auto-straightener: 45-degree diagonal sword -> dead-vertical upright
    raw = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(raw)
    # Draw vertical sword with wide blade at top, narrow grip at bottom, then tilt 42 deg
    d.rectangle([120, 20, 136, 170], fill=(220, 225, 235, 255))  # blade (top)
    d.rectangle([104, 170, 152, 180], fill=(200, 160, 60, 255))  # crossguard
    d.rectangle([124, 180, 132, 232], fill=(120, 75, 40, 255))   # grip (bottom)
    tilted = raw.rotate(-42, resample=Image.Resampling.BICUBIC, expand=False)
    straight = straighten_weapon_raw(np.asarray(tilted, dtype=np.uint8))
    sbox = _bbox(straight)
    assert sbox is not None
    sh = sbox[1] - sbox[0] + 1
    sw = sbox[3] - sbox[2] + 1
    assert sh > sw * 2.5, f"Expected straightened vertical weapon, got {sw}x{sh}"

    # 3. Zero-mixel normalize_weapon_orientation: horizontal & upside-down battleaxe
    horiz_axe = np.zeros((32, 32, 4), dtype=np.uint8)
    horiz_axe[14:18, 4:28] = (140, 90, 50, 255)   # horizontal shaft
    horiz_axe[8:24, 20:27] = (200, 210, 220, 255) # heavy axe head on right
    norm_axe = normalize_weapon_orientation(horiz_axe)
    nbox = _bbox(norm_axe)
    assert nbox is not None
    assert (nbox[1] - nbox[0]) > (nbox[3] - nbox[2]), "Horizontal weapon must rotate to vertical"
    # Heavy head must end up in the TOP half!
    mid_y = (nbox[0] + nbox[1]) // 2
    top_px = int(np.sum(norm_axe[nbox[0] : mid_y, :, 3] >= 128))
    bot_px = int(np.sum(norm_axe[mid_y : nbox[1] + 1, :, 3] >= 128))
    assert top_px > bot_px, "Heavy axe head must be oriented at top, handle at bottom"

    # 4. Smart grip detection on T-shaped sword: lands on narrow handle neck (y=22..25), NOT crossguard (y=19..21)
    #    AND normalize_weapon_orientation must NEVER falsely flip an upright sword with wide crossguard!
    sword = np.zeros((32, 32, 4), dtype=np.uint8)
    sword[2:19, 14:18] = (220, 225, 235, 255)    # 4px wide blade
    sword[19:22, 10:22] = (210, 175, 65, 255)    # 12px wide crossguard
    sword[22:27, 15:17] = (120, 70, 35, 255)     # 2px narrow grip neck
    sword[27:30, 13:19] = (210, 175, 65, 255)    # 6px wide pommel
    sword_norm = normalize_weapon_orientation(sword)
    assert np.array_equal(sword_norm, sword), "Upright sword with wide crossguard must NOT be flipped upside down!"
    gx, gy = detect_weapon_grip(sword)
    assert 22 <= gy <= 26, f"Grip gy={gy} missed narrow handle neck (22..26)"
    assert 15 <= gx <= 16, f"Grip gx={gx} missed handle center (15..16)"

    # 5. Proportional auto-scaling when weapon is way too small/large for character
    tiny_sword = Image.fromarray(sword[2:30, 10:22], mode="RGBA").resize((8, 16), Image.Resampling.NEAREST)
    scaled_img, scaled_arr, _ = prepare_weapon_sprite(tiny_sword, char_height=96, weapon_scale=1.0, auto_scale=True)
    sc_box = _bbox(scaled_arr)
    assert sc_box is not None and (sc_box[1] - sc_box[0] + 1) >= 48, "Tiny weapon must auto-scale up for 96px hero"
    # Explicit weapon_scale != 1.0 bypasses auto-scale
    explicit_img, _, _ = prepare_weapon_sprite(tiny_sword, char_height=96, weapon_scale=0.5, auto_scale=True)
    assert explicit_img.height == 8


def test_comfy_portable_resolution_and_setup_downloader_api(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from pixelgen.config import PipelineConfig, inspect_environment, resolve_comfy_paths
    from pixelgen.web import create_app

    # 1. ComfyUI Windows Portable layout: outer root AND inner ComfyUI/ subfolder both resolve python_embeded!
    portable_root = tmp_path / "ComfyUI_windows_portable"
    (portable_root / "python_embeded").mkdir(parents=True)
    (portable_root / "python_embeded" / "python.exe").write_bytes(b"")
    (portable_root / "ComfyUI" / "models" / "loras").mkdir(parents=True)
    (portable_root / "ComfyUI" / "main.py").write_text("# comfy", encoding="utf-8")
    (portable_root / "ComfyUI" / "models" / "loras" / "pixel-art-xl.safetensors").write_bytes(b"0")

    for given in (portable_root, portable_root / "ComfyUI"):
        py_exe, main_py, eff = resolve_comfy_paths(given)
        assert py_exe is not None and py_exe.name == "python.exe"
        assert main_py is not None and main_py.name == "main.py"
        assert eff == portable_root / "ComfyUI"

    cfg = PipelineConfig(comfy_dir=portable_root, output_dir=tmp_path / "out")
    env = inspect_environment(cfg)
    assert env["comfy_launchable"] is True
    lora = next(m for m in env["models"] if m["name"] == "pixel-art-xl.safetensors")
    assert lora["found"] is True and lora["subdir"] == "loras" and lora["url"].startswith("https://huggingface.co/")

    # 2. Setup downloader status & autodetect endpoints respond cleanly
    client = TestClient(create_app(cfg))
    r_dl = client.get("/api/setup/download-status")
    assert r_dl.status_code == 200 and r_dl.json()["status"] == "idle"
    r_auto = client.post("/api/setup/autodetect")
    assert r_auto.status_code == 200 and "found" in r_auto.json()


