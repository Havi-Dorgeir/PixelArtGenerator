"""Unified Data-Driven PipelineRunner (single execution engine shared by CLI and batch.yaml)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from pixelgen.aseprite import export_to_aseprite
from pixelgen.comfy import (
    ComfyClient,
    GenerationParams,
    build_hunyuan3d_mesh_workflow,
    build_sdxl_depth_turnaround_workflow,
    build_sdxl_hero_workflow,
    build_sdxl_img2img_workflow,
    build_sdxl_ipadapter_view_workflow,
    build_sdxl_pixel_refine_workflow,
    build_sdxl_pixel_sheet_workflow,
    ensure_comfy_running,
    ensure_default_templates,
    extract_front_outer_contour,
    generate_matched_side_silhouette,
    get_archetype,
)
from pixelgen.config import PipelineConfig, TEMPLATES_DIR
from pixelgen.models import (
    AnimationTag,
    BgRemoveMode,
    ExportResult,
    OutlineMode,
    PaletteSpec,
    PivotMode,
    SanitizerConfig,
    SpriteSpec,
)
from pixelgen.presets import load_style_preset
from pixelgen.sanitizer import (
    animate_walk_4dir,
    animate_walk_8dir,
    build_animation_suite,
    sanitize_frames,
    sanitize_spritesheet,
)
from pixelgen.sanitizer.engine import _bbox, remove_background_semantic


class RecipeMode(StrEnum):
    HERO = "hero"              # 1x1 Hero -> composable procedural animations (idle/walk/hit/death)
    HERO_4DIR = "hero_4dir"    # 1x1 Front -> IP-Adapter Back & Side -> 4/8-dir procedural walk
    IMG2IMG = "img2img"        # Existing image/sketch/sprite -> SDXL pixel-art-xl img2img -> sanitize (+ optional anims)
    ARCHETYPE = "archetype"    # 2x2 One-Pass mob (bat_flap, slime_bounce, boss_idle, etc.)
    STATIC = "static"          # 1x1 static prop / weapon / icon
    LOCAL_RIG = "local_rig"    # Procedural animations from an existing local PNG (0 GPU)


class AssetRecipe(BaseModel):
    """Complete declarative specification for generating or rigging one game asset."""

    name: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_\-]+$")
    prompt: str = Field(default="")
    mode: RecipeMode = Field(default=RecipeMode.HERO)
    style: str = Field(default="snes_topdown", description="StylePreset name or YAML path")
    archetype: str = Field(default="bat_flap")
    animations: list[str] = Field(
        default_factory=lambda: ["walk"],
        description="Procedural animations to compose for 'hero' or 'local_rig': idle, walk, hit, death",
    )
    input_path: Path | None = Field(
        default=None, description="Existing PNG for 'local_rig' or pre-approved Front PNG for 'hero_4dir'"
    )
    size: int = Field(default=64, ge=8, le=256)
    frames_per_anim: int = Field(default=4, ge=2, le=16)
    view_candidates: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of seed candidates per view (Back/Side) to auto-score & pick best in hero_4dir",
    )
    use_3d: bool = Field(
        default=False,
        description="Enable 3D-guided side profiles (depth via Hunyuan3D-2.0 or textured multi-view via Zero123++ v1.2)",
    )
    three_d_mode: str = Field(
        default="depth",
        description="3D side-view backend when use_3d=True: 'depth' (Hunyuan3D+Depth) or 'zero123' (Zero123++ v1.2 Reference-Attention)",
    )
    num_dirs: int = Field(
        default=4,
        description="Number of walk directions in hero_4dir: 4 (cardinal) or 8 (cardinal + 45/135 deg diagonals)",
    )
    palette: PaletteSpec | None = Field(
        default=None, description="Overrides style.default_palette when provided"
    )
    outline: OutlineMode | None = Field(default=None)
    bg_mode: BgRemoveMode = Field(default=BgRemoveMode.REMBG)
    seed: int = Field(default=42)
    steps: int | None = Field(default=None, ge=4, le=60)
    denoise: float = Field(default=0.55, ge=0.10, le=1.0, description="Denoise strength for 'img2img' mode")
    lock_shape: bool = Field(default=False, description="Lock input silhouette via Scribble ControlNet in 'img2img' mode")
    duration_ms: int = Field(default=150, ge=20, le=5000)
    side_view: bool = Field(default=False, description="Use side-profile pendulum walk for 'hero'/'local_rig'")


def _tight_crop_on_white(img: Image.Image, save_path: Path) -> Path:
    """Crop character and center-pad onto a SQUARE white canvas (+18% margin).

    Square padding is mandatory for CLIPVisionEncode(crop='center') in Hunyuan3D-2.0
    and IP-Adapter — without it, tall slender sprites (e.g. cloaked vampires) get
    decapitated & leg-clipped into a torso-only box!
    """
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    nobg = remove_background_semantic(arr)
    box = _bbox(nobg)
    if box is not None:
        y0, y1, x0, x1 = box
        crop = Image.fromarray(nobg[y0:y1, x0:x1], mode="RGBA")
        cw, ch = crop.size
        side = max(64, int(round(max(cw, ch) * 1.18)))
        white = Image.new("RGBA", (side, side), (255, 255, 255, 255))
        white.alpha_composite(crop, ((side - cw) // 2, (side - ch) // 2))
        white.convert("RGB").save(save_path, format="PNG")
    else:
        img.convert("RGB").save(save_path, format="PNG")
    return save_path


def _hex_to_rgb_array(palette_hex: list[str]) -> np.ndarray:
    return np.asarray(
        [(int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)) for h in palette_hex],
        dtype=np.uint8,
    )


def score_view_candidate(
    front_nobg: np.ndarray, cand_nobg: np.ndarray, is_back: bool
) -> float:
    """Objective consistency score [0..1] combining color histogram overlap, height match, and Back IoU."""
    from pixelgen.sanitizer.color import srgb_to_oklab

    fbox = _bbox(front_nobg)
    cbox = _bbox(cand_nobg)
    if fbox is None or cbox is None:
        return 0.0

    fh = max(1, fbox[1] - fbox[0])
    ch = max(1, cbox[1] - cbox[0])
    height_score = max(0.0, 1.0 - abs(ch - fh) / fh)

    # 3D Oklab color histogram intersection: global + 3 vertical anatomical bands (Head / Torso / Legs).
    # Per-band scoring immediately catches helmet/armor color drift (e.g. blue helmet turning gold)!
    ranges = [(0.0, 1.0), (-0.4, 0.4), (-0.4, 0.4)]

    def _hist_overlap(a_rgba: np.ndarray, b_rgba: np.ndarray) -> float:
        a_px = a_rgba[a_rgba[..., 3] >= 128, :3]
        b_px = b_rgba[b_rgba[..., 3] >= 128, :3]
        if len(a_px) == 0 or len(b_px) == 0:
            return 0.0
        ah, _ = np.histogramdd(srgb_to_oklab(a_px), bins=6, range=ranges)
        bh, _ = np.histogramdd(srgb_to_oklab(b_px), bins=6, range=ranges)
        ah = ah / max(1.0, float(ah.sum()))
        bh = bh / max(1.0, float(bh.sum()))
        return float(np.sum(np.minimum(ah, bh)))

    global_color = _hist_overlap(front_nobg, cand_nobg)
    band_weights = ((0.0, 0.35, 0.45), (0.35, 0.70, 0.35), (0.70, 1.0, 0.20))
    band_color = 0.0
    for r0, r1, bw in band_weights:
        fy0, fy1 = fbox[0] + int(fh * r0), fbox[0] + max(1, int(fh * r1))
        cy0, cy1 = cbox[0] + int(ch * r0), cbox[0] + max(1, int(ch * r1))
        band_color += bw * _hist_overlap(front_nobg[fy0:fy1], cand_nobg[cy0:cy1])
    color_score = 0.40 * global_color + 0.60 * band_color

    if not is_back:
        # Head-only tight-bbox asymmetry check: ignores asymmetrical weapons/capes on the body,
        # penalizes front-facing impostors (symmetric eyes/beard/helmet) and rewards true side profiles!
        y0, y1, _, _ = cbox
        head_y1 = y0 + max(4, int((y1 - y0) * 0.35))
        head_band = cand_nobg[y0:head_y1]
        _, hxs = np.nonzero(head_band[..., 3] >= 128)
        if len(hxs) > 0:
            crop = head_band[:, int(hxs.min()) : int(hxs.max()) + 1]
            rgb_crop = crop[..., :3].astype(np.float32) / 255.0
            alpha_crop = (crop[..., 3:4] >= 128).astype(np.float32)
            w = crop.shape[1]
            half = w // 2
            if half >= 2:
                left = rgb_crop[:, :half] * alpha_crop[:, :half]
                right_flip = rgb_crop[:, w - half :][:, ::-1] * alpha_crop[:, w - half :][:, ::-1]
                union_a = np.maximum(alpha_crop[:, :half], alpha_crop[:, w - half :][:, ::-1])
                asym = float(np.sum(np.abs(left - right_flip)) / max(1.0, float(union_a.sum()) * 3.0))
                asym_score = min(1.0, asym / 0.30)
            else:
                asym_score = 0.5
        else:
            asym_score = 0.5
        return 0.45 * color_score + 0.30 * height_score + 0.25 * asym_score

    # Back silhouette IoU against horizontally mirrored Front (rewards exact horned helmet + axe-hand swap)
    f_mask = front_nobg[:, ::-1, 3] >= 128
    c_mask = cand_nobg[..., 3] >= 128
    inter = float(np.sum(f_mask & c_mask))
    union = float(np.sum(f_mask | c_mask))
    iou = inter / max(1.0, union)
    return 0.45 * iou + 0.35 * color_score + 0.20 * height_score


class PipelineRunner:
    """Single source of truth for running any AssetRecipe end-to-end."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def run(
        self,
        recipe: AssetRecipe,
        out_dir: Path | None = None,
        client: ComfyClient | None = None,
        auto_start_comfy: bool = True,
    ) -> ExportResult:
        style = load_style_preset(recipe.style)
        target_dir = (out_dir or (self.config.output_dir / recipe.name)).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        pal_spec = recipe.palette or style.default_palette
        outline = recipe.outline if recipe.outline is not None else style.default_outline
        san_cfg = SanitizerConfig(
            target_width=recipe.size,
            target_height=recipe.size,
            palette=pal_spec,
            bg_mode=recipe.bg_mode,
            outline=outline,
            pivot=PivotMode.CENTER if recipe.mode == RecipeMode.STATIC else PivotMode.BOTTOM_CENTER,
        )

        # Offline local_rig needs zero ComfyUI connection
        if recipe.mode == RecipeMode.LOCAL_RIG:
            if recipe.input_path is None or not recipe.input_path.is_file():
                raise FileNotFoundError(f"local_rig requires an existing input_path, got: {recipe.input_path}")
            src = Image.open(recipe.input_path).convert("RGBA")
            return self._export_procedural_hero(src, recipe, san_cfg, target_dir)

        if client is not None:
            return self._run_with_comfy(recipe, style, san_cfg, target_dir, client)

        with ensure_comfy_running(self.config, auto_start=auto_start_comfy) as managed_client:
            return self._run_with_comfy(recipe, style, san_cfg, target_dir, managed_client)

    def _export_procedural_hero(
        self,
        raw_img: Image.Image,
        recipe: AssetRecipe,
        san_cfg: SanitizerConfig,
        target_dir: Path,
    ) -> ExportResult:
        base_frames, pal_hex = sanitize_frames([np.asarray(raw_img, dtype=np.uint8)], san_cfg)
        pal_rgb = _hex_to_rgb_array(pal_hex)
        all_frames, tags = build_animation_suite(
            base_frames[0],
            animations=recipe.animations,
            palette_rgb=pal_rgb,
            walk_frames=recipe.frames_per_anim,
            duration_ms=recipe.duration_ms,
            side_view=recipe.side_view,
        )
        spec = SpriteSpec(
            name=recipe.name,
            frame_count=len(all_frames),
            grid_cols=len(all_frames),
            grid_rows=1,
            animations=tags,
            sanitizer=san_cfg,
        )
        return export_to_aseprite(all_frames, pal_hex, spec, self.config, out_dir=target_dir)

    def _run_with_comfy(
        self,
        recipe: AssetRecipe,
        style,
        san_cfg: SanitizerConfig,
        target_dir: Path,
        client: ComfyClient,
    ) -> ExportResult:
        ensure_default_templates()

        if recipe.mode == RecipeMode.HERO:
            wf = build_sdxl_hero_workflow(
                prompt=recipe.prompt,
                style_preset=style,
                seed=recipe.seed,
                steps=recipe.steps,
                filename_prefix=f"pixelgen_{recipe.name}",
            )
            raw_img = client.run_workflow(wf)[0].convert("RGBA")
            raw_img.save(target_dir / f"{recipe.name}_raw.png", format="PNG")
            return self._export_procedural_hero(raw_img, recipe, san_cfg, target_dir)

        if recipe.mode == RecipeMode.IMG2IMG:
            if not recipe.input_path or not recipe.input_path.is_file():
                raise FileNotFoundError(f"img2img mode requires an existing input_path (got {recipe.input_path})")
            src_img = Image.open(recipe.input_path).convert("RGBA")
            src_arr = np.asarray(src_img, dtype=np.uint8)
            # If input is an opaque photo/concept-art on a non-white background (e.g. dark studio / floor),
            # strip background first via rembg so SDXL pixelizes ONLY the subject on a clean pure-white canvas!
            corners = np.stack([src_arr[0, 0, :3], src_arr[0, -1, :3], src_arr[-1, 0, :3], src_arr[-1, -1, :3]], axis=0)
            has_alpha = float(np.mean(src_arr[..., 3] < 128)) > 0.05
            is_white_bg = float(np.min(np.median(corners, axis=0))) >= 235.0
            if not has_alpha and not is_white_bg:
                src_arr = remove_background_semantic(src_arr)
                src_img = Image.fromarray(src_arr, mode="RGBA")

            # Normalize any aspect ratio / transparent PNG onto a clean square white 1024x1024 canvas for SDXL
            canvas_sz = style.width
            box = _bbox(src_arr)
            if box is not None and (not is_white_bg or has_alpha):
                y0, y1, x0, x1 = box
                crop = src_img.crop((x0, y0, x1, y1))
                cw, ch = crop.size
                pad_side = int(round(max(cw, ch) * 1.16))
                sq = Image.new("RGBA", (pad_side, pad_side), (255, 255, 255, 255))
                sq.alpha_composite(crop, ((pad_side - cw) // 2, (pad_side - ch) // 2))
                resamp = Image.Resampling.NEAREST if max(cw, ch) <= 256 else Image.Resampling.LANCZOS
                prep_img = sq.convert("RGB").resize((canvas_sz, canvas_sz), resamp)
            else:
                bg_white = Image.new("RGBA", src_img.size, (255, 255, 255, 255))
                bg_white.alpha_composite(src_img)
                rgb_src = bg_white.convert("RGB")
                sw, sh = rgb_src.size
                max_side = max(sw, sh)
                if sw != sh or max_side != canvas_sz:
                    pad_side = int(round(max_side * 1.06)) if max_side <= 256 else max_side
                    sq = Image.new("RGB", (pad_side, pad_side), (255, 255, 255))
                    sq.paste(rgb_src, ((pad_side - sw) // 2, (pad_side - sh) // 2))
                    resamp = Image.Resampling.NEAREST if max_side <= 256 else Image.Resampling.LANCZOS
                    prep_img = sq.resize((canvas_sz, canvas_sz), resamp)
                else:
                    prep_img = rgb_src

            prep_path = target_dir / f"{recipe.name}_init.png"
            prep_img.save(prep_path, format="PNG")
            init_up = client.upload_image(prep_path)

            ctrl_up: str | None = None
            if recipe.lock_shape:
                nobg_in = remove_background_semantic(np.asarray(prep_img.convert("RGBA"), dtype=np.uint8))
                contour_path = extract_front_outer_contour(nobg_in, target_dir / f"{recipe.name}_contour.png")
                ctrl_up = client.upload_image(contour_path)

            wf = build_sdxl_img2img_workflow(
                prompt=recipe.prompt,
                init_image_name=init_up,
                style_preset=style,
                seed=recipe.seed,
                steps=recipe.steps,
                denoise=recipe.denoise,
                control_image_name=ctrl_up,
                cn_strength=0.55 if ctrl_up else 0.0,
                filename_prefix=f"pixelgen_i2i_{recipe.name}",
            )
            raw_img = client.run_workflow(wf)[0].convert("RGBA")
            raw_img.save(target_dir / f"{recipe.name}_raw.png", format="PNG")

            clean_anims = [a for a in recipe.animations if a.lower().strip() not in ("", "none", "static")]
            if clean_anims:
                anim_recipe = recipe.model_copy(update={"animations": clean_anims})
                return self._export_procedural_hero(raw_img, anim_recipe, san_cfg, target_dir)

            base_frames, pal_hex = sanitize_frames([np.asarray(raw_img, dtype=np.uint8)], san_cfg)
            spec = SpriteSpec(
                name=recipe.name,
                frame_count=1,
                grid_cols=1,
                grid_rows=1,
                animations=[AnimationTag(name="idle", from_frame=0, to_frame=0, duration_ms=recipe.duration_ms)],
                sanitizer=san_cfg,
            )
            return export_to_aseprite(base_frames, pal_hex, spec, self.config, out_dir=target_dir)

        if recipe.mode == RecipeMode.HERO_4DIR:
            views_dir = target_dir / "views_raw"
            views_dir.mkdir(parents=True, exist_ok=True)

            if recipe.input_path and recipe.input_path.is_file():
                front_raw = Image.open(recipe.input_path).convert("RGBA")
            else:
                hero_wf = build_sdxl_hero_workflow(
                    prompt=recipe.prompt,
                    style_preset=style,
                    seed=recipe.seed,
                    steps=recipe.steps,
                    filename_prefix=f"pixelgen_{recipe.name}_down",
                )
                front_raw = client.run_workflow(hero_wf)[0].convert("RGBA")
            front_raw.save(views_dir / "front_raw.png", format="PNG")
            front_nobg = remove_background_semantic(np.asarray(front_raw, dtype=np.uint8))

            # Derive 2D contours OR build true 3D mesh via Hunyuan3D-2.0 and render orthographic 3D contours
            ref_crop = _tight_crop_on_white(front_raw, views_dir / "ref_cropped.png")
            ref_up = client.upload_image(ref_crop)

            # 1. BACK VIEW ('up'): Mathematically, orthographic Back (180 deg) outer silhouette == mirrored Front!
            # Using the exact 2D mirrored contour preserves thin horn tips & exact shoulder width without 3D voxel blunting.
            front_mirrored = np.ascontiguousarray(front_nobg[:, ::-1, :])
            back_contour_path = extract_front_outer_contour(
                front_mirrored, views_dir / "contour_back.png", thickness=5
            )
            back_pose_up = client.upload_image(back_contour_path)

            def _pick_best_view(view_name: str, pose_up: str, cn_str: float, base_seed: int) -> Image.Image:
                n_cand = recipe.view_candidates
                best_img: Image.Image | None = None
                best_score = -1.0
                cand_imgs: list[Image.Image] = []
                for c_idx in range(n_cand):
                    c_seed = base_seed + c_idx * 17
                    print(
                        f"Rendering '{view_name}' candidate {c_idx + 1}/{n_cand} (seed={c_seed})..."
                    )
                    cand_img = client.run_workflow(
                        build_sdxl_ipadapter_view_workflow(
                            prompt=recipe.prompt,
                            ref_image_name=ref_up,
                            view=view_name,
                            pose_image_name=pose_up,
                            style_preset=style,
                            seed=c_seed,
                            steps=recipe.steps,
                            cn_strength=cn_str,
                            filename_prefix=f"pixelgen_{recipe.name}_{view_name}_c{c_idx}",
                        )
                    )[0].convert("RGBA")
                    cand_imgs.append(cand_img)
                    cand_nobg = remove_background_semantic(np.asarray(cand_img, dtype=np.uint8))
                    sc = score_view_candidate(front_nobg, cand_nobg, is_back=(view_name == "up"))
                    print(f"   candidate {c_idx + 1} consistency score = {sc:.3f}")
                    if sc > best_score:
                        best_score = sc
                        best_img = cand_img

                if len(cand_imgs) > 1:
                    thumb = 256
                    strip = Image.new("RGBA", (thumb * len(cand_imgs), thumb), (255, 255, 255, 255))
                    for i, im in enumerate(cand_imgs):
                        strip.paste(im.resize((thumb, thumb), Image.Resampling.NEAREST), (i * thumb, 0))
                    strip.save(views_dir / f"candidates_{view_name}.png", format="PNG")
                assert best_img is not None
                return best_img

            back_raw_path = views_dir / "back_raw.png"
            if back_raw_path.is_file():
                print(f"Reusing cached 'up' view: {back_raw_path}")
                back_raw = Image.open(back_raw_path).convert("RGBA")
            else:
                back_raw = _pick_best_view("up", back_pose_up, cn_str=0.65, base_seed=recipe.seed)
                back_raw.save(back_raw_path, format="PNG")

            # 2. SIDE VIEW ('right'):
            #    - use_3d + three_d_mode=='zero123': Zero123++ v1.2 Reference-Attention -> low-denoise pixel-art-xl refine
            #    - use_3d + three_d_mode=='depth':   Hunyuan3D-2.0 -> 78-deg 3D Depth + Cross-View Self-Attention
            #    - 2D fallback:                      matched open-crown silhouette guide
            down_right_raw: Image.Image | None = None
            up_right_raw: Image.Image | None = None
            if recipe.use_3d and recipe.three_d_mode == "zero123":
                import httpx as _httpx
                from pixelgen.zero123 import run_zero123_multiview

                # Ask ComfyUI to unload SDXL from VRAM before Zero123++ (~3.4 GB) runs on 8 GB GPUs
                try:
                    _httpx.post(
                        f"{client.base_url}/free",
                        json={"unload_models": True, "free_memory": True},
                        timeout=10.0,
                    )
                except Exception:
                    pass

                print("Running Zero123++ v1.2 Multi-View Diffusion (Reference-Attention)...")
                z_paths = run_zero123_multiview(
                    ref_crop, views_dir, seed=recipe.seed, comfy_dir=self.config.comfy_dir
                )
                z_side = Image.open(z_paths["side_right_topdown"]).convert("RGBA")
                # Place Zero123++ side render onto a clean white 1024x1024 canvas matching Front Hero height
                z_nobg = remove_background_semantic(np.asarray(z_side, dtype=np.uint8))
                zbox = _bbox(z_nobg)
                fbox = _bbox(front_nobg)
                canvas_z = Image.new("RGBA", front_raw.size, (255, 255, 255, 255))
                if zbox is not None and fbox is not None:
                    zcrop = Image.fromarray(z_nobg[zbox[0] : zbox[1], zbox[2] : zbox[3]], mode="RGBA")
                    fh_raw = max(1, fbox[1] - fbox[0])
                    sc = fh_raw / max(1, zcrop.height)
                    nw = max(32, min(front_raw.width - 32, int(round(zcrop.width * sc))))
                    nh = max(32, min(front_raw.height - 32, int(round(zcrop.height * sc))))
                    z_res = zcrop.resize((nw, nh), Image.Resampling.LANCZOS)
                    canvas_z.alpha_composite(z_res, ((front_raw.width - nw) // 2, fbox[1] - nh))
                else:
                    canvas_z = z_side.resize(front_raw.size, Image.Resampling.LANCZOS)

                z_init_path = views_dir / "zero123_side_aligned.png"
                canvas_z.convert("RGB").save(z_init_path, format="PNG")
                z_up = client.upload_image(z_init_path)

                n_cand = recipe.view_candidates
                best_right: Image.Image | None = None
                best_right_score = -1.0
                cand_rights: list[Image.Image] = []
                for c_idx in range(n_cand):
                    c_seed = recipe.seed + 100 + c_idx * 17
                    print(
                        f"Refining Zero123++ 'right' into pixel art candidate {c_idx + 1}/{n_cand} (seed={c_seed})..."
                    )
                    cand_img = client.run_workflow(
                        build_sdxl_pixel_refine_workflow(
                            prompt=recipe.prompt,
                            init_image_name=z_up,
                            style_preset=style,
                            seed=c_seed,
                            steps=recipe.steps or 20,
                            denoise=0.38,
                            filename_prefix=f"pixelgen_{recipe.name}_z123_right_c{c_idx}",
                        )
                    )[0].convert("RGBA")
                    cand_rights.append(cand_img)
                    r_sc = score_view_candidate(
                        front_nobg,
                        remove_background_semantic(np.asarray(cand_img, dtype=np.uint8)),
                        is_back=False,
                    )
                    print(f"   candidate {c_idx + 1}: right score = {r_sc:.3f}")
                    if r_sc > best_right_score:
                        best_right_score = r_sc
                        best_right = cand_img

                if len(cand_rights) > 1:
                    thumb = 256
                    strip = Image.new("RGBA", (thumb * len(cand_rights), thumb), (255, 255, 255, 255))
                    for i, im in enumerate(cand_rights):
                        strip.paste(im.resize((thumb, thumb), Image.Resampling.NEAREST), (i * thumb, 0))
                    strip.save(views_dir / "candidates_right.png", format="PNG")
                assert best_right is not None
                right_raw = best_right
                right_raw.save(views_dir / "right_raw.png", format="PNG")
            elif recipe.use_3d or recipe.num_dirs == 8:
                from pixelgen.mesh3d import render_mesh_depth_pair

                glb_path = views_dir / f"{recipe.name}.glb"
                if not glb_path.is_file():
                    print("Building 3D mesh via Hunyuan3D-2.0 (Image-to-3D)...")
                    mesh_wf = build_hunyuan3d_mesh_workflow(
                        ref_image_name=ref_up,
                        seed=recipe.seed,
                        filename_prefix=f"pixelgen_3d/{recipe.name}",
                    )
                    client.run_workflow_for_file(mesh_wf, glb_path, max_wait_sec=300.0)
                    print(f"Saved 3D mesh: {glb_path}")
                else:
                    print(f"Reusing existing 3D mesh: {glb_path}")

                from pixelgen.sanitizer.engine import remove_post_rembg_floor_shadow

                fbox = _bbox(front_nobg)
                front_clean_3d = remove_post_rembg_floor_shadow(front_nobg)
                back_nobg = remove_post_rembg_floor_shadow(
                    remove_background_semantic(np.asarray(back_raw, dtype=np.uint8))
                )

                def _render_3d_depth_view(
                    view_name: str,
                    azimuth_deg: float,
                    seed_offset: int,
                    is_back_view: bool = False,
                    view_hint: str = "strict SIDE PROFILE FACING RIGHT",
                ) -> Image.Image:
                    cached_path = views_dir / f"{view_name}_raw.png"
                    if cached_path.is_file():
                        print(f"Reusing cached 3D view '{view_name}': {cached_path}")
                        return Image.open(cached_path).convert("RGBA")

                    # Clear fragmented CUDA cache between views on 8 GB VRAM GPUs
                    try:
                        import httpx as _httpx
                        _httpx.post(
                            f"{client.base_url}/free",
                            json={"unload_models": False, "free_memory": True},
                            timeout=5.0,
                        )
                    except Exception:
                        pass

                    depth_path, init_path, mask_path = render_mesh_depth_pair(
                        glb_path,
                        front_clean_3d,
                        azimuth_deg=azimuth_deg,
                        depth_save_path=views_dir / f"pair_depth_{view_name}.png",
                        init_save_path=views_dir / f"pair_init_{view_name}.png",
                        mask_save_path=views_dir / f"pair_mask_{view_name}.png",
                        tile_size=640,
                        back_hero_rgba=back_nobg,
                    )
                    depth_up = client.upload_image(depth_path)
                    init_up = client.upload_image(init_path)
                    mask_up = client.upload_image(mask_path)

                    init_im = Image.open(init_path).convert("RGBA")
                    tile_sz = init_im.height
                    front_tile_nobg = remove_background_semantic(
                        np.asarray(init_im.crop((0, 0, tile_sz, tile_sz)), dtype=np.uint8)
                    )

                    n_cand = recipe.view_candidates
                    best_tile: Image.Image | None = None
                    best_score = -1.0
                    cands: list[Image.Image] = []

                    for c_idx in range(n_cand):
                        c_seed = recipe.seed + seed_offset + c_idx * 17
                        print(
                            f"Rendering 3D-Depth Cross-View '{view_name}' ({azimuth_deg:.0f} deg) "
                            f"candidate {c_idx + 1}/{n_cand} (seed={c_seed})..."
                        )
                        pair_img = client.run_workflow(
                            build_sdxl_depth_turnaround_workflow(
                                prompt=recipe.prompt,
                                init_sheet_name=init_up,
                                mask_sheet_name=mask_up,
                                depth_sheet_name=depth_up,
                                ref_image_name=ref_up,
                                style_preset=style,
                                seed=c_seed,
                                steps=recipe.steps,
                                denoise=0.62,
                                view_hint=view_hint,
                                filename_prefix=f"pixelgen_{recipe.name}_3d_{view_name}_c{c_idx}",
                            )
                        )[0].convert("RGBA")
                        pair_img.save(views_dir / f"pair_raw_{view_name}_c{c_idx}.png", format="PNG")

                        tile = pair_img.crop((tile_sz, 0, tile_sz * 2, tile_sz))
                        cands.append(tile)
                        sc = score_view_candidate(
                            front_tile_nobg,
                            remove_background_semantic(np.asarray(tile, dtype=np.uint8)),
                            is_back=is_back_view,
                        )
                        print(f"   candidate {c_idx + 1}: {view_name} score = {sc:.3f}")
                        if sc > best_score:
                            best_score = sc
                            best_tile = tile

                    if len(cands) > 1:
                        thumb = 256
                        strip = Image.new("RGBA", (thumb * len(cands), thumb), (255, 255, 255, 255))
                        for i, im in enumerate(cands):
                            strip.paste(im.resize((thumb, thumb), Image.Resampling.NEAREST), (i * thumb, 0))
                        strip.save(views_dir / f"candidates_{view_name}.png", format="PNG")

                    assert best_tile is not None
                    rbox = _bbox(remove_background_semantic(np.asarray(best_tile, dtype=np.uint8)))
                    if fbox is not None and rbox is not None:
                        fh_raw = max(1, fbox[1] - fbox[0])
                        rh_raw = max(1, rbox[1] - rbox[0])
                        ftbox = _bbox(front_tile_nobg)
                        ft_h = max(1, (ftbox[1] - ftbox[0])) if ftbox is not None else rh_raw
                        scale_to_front = fh_raw / ft_h
                        new_w = max(64, int(round(best_tile.width * scale_to_front)))
                        new_h = max(64, int(round(best_tile.height * scale_to_front)))
                        scaled = best_tile.resize((new_w, new_h), Image.Resampling.NEAREST)
                        canvas_v = Image.new("RGBA", front_raw.size, (255, 255, 255, 255))
                        ox = (front_raw.width - new_w) // 2
                        oy = (front_raw.height - new_h) // 2
                        canvas_v.paste(scaled, (ox, oy))
                        out_raw = canvas_v
                    else:
                        out_raw = best_tile.resize(front_raw.size, Image.Resampling.NEAREST)
                    out_raw.save(views_dir / f"{view_name}_raw.png", format="PNG")
                    return out_raw

                right_raw = _render_3d_depth_view(
                    "right", 78.0, 100, is_back_view=False, view_hint="strict SIDE PROFILE FACING RIGHT"
                )
                if recipe.num_dirs == 8:
                    down_right_raw = _render_3d_depth_view(
                        "down_right", 42.0, 200, is_back_view=False, view_hint="three-quarter front view facing right"
                    )
                    up_right_raw = _render_3d_depth_view(
                        "up_right", 138.0, 300, is_back_view=True, view_hint="three-quarter back view facing away and right"
                    )
            else:
                side_guide_path = generate_matched_side_silhouette(
                    front_nobg, views_dir / "guide_right.png"
                )
                right_pose_up = client.upload_image(side_guide_path)
                right_raw = _pick_best_view("right", right_pose_up, cn_str=0.45, base_seed=recipe.seed + 100)
                right_raw.save(views_dir / "right_raw.png", format="PNG")

            if recipe.num_dirs == 8 and down_right_raw is not None and up_right_raw is not None:
                clean_views, pal_hex = sanitize_frames(
                    [
                        np.asarray(front_raw),
                        np.asarray(back_raw),
                        np.asarray(right_raw),
                        np.asarray(down_right_raw),
                        np.asarray(up_right_raw),
                    ],
                    san_cfg,
                )
                pal_rgb = _hex_to_rgb_array(pal_hex)
                all_frames, tags = animate_walk_8dir(
                    clean_views[0],
                    clean_views[1],
                    clean_views[2],
                    clean_views[3],
                    clean_views[4],
                    palette_rgb=pal_rgb,
                    n_frames=recipe.frames_per_anim,
                    duration_ms=recipe.duration_ms,
                )
                n_rows = 8
            else:
                clean_views, pal_hex = sanitize_frames(
                    [np.asarray(front_raw), np.asarray(back_raw), np.asarray(right_raw)], san_cfg
                )
                pal_rgb = _hex_to_rgb_array(pal_hex)
                all_frames, tags = animate_walk_4dir(
                    clean_views[0],
                    clean_views[1],
                    clean_views[2],
                    palette_rgb=pal_rgb,
                    n_frames=recipe.frames_per_anim,
                    duration_ms=recipe.duration_ms,
                )
                n_rows = 4

            spec = SpriteSpec(
                name=recipe.name,
                frame_count=len(all_frames),
                grid_cols=recipe.frames_per_anim,
                grid_rows=n_rows,
                animations=tags,
                sanitizer=san_cfg,
            )
            return export_to_aseprite(
                all_frames,
                pal_hex,
                spec,
                self.config,
                out_dir=target_dir,
                preview_scale=6,
                preview_cols=recipe.frames_per_anim,
            )

        # ARCHETYPE or STATIC
        arch_name = (
            recipe.archetype
            if recipe.archetype in ("static_prop", "weapon_prop") or recipe.mode != RecipeMode.STATIC
            else "static_prop"
        )
        arch = get_archetype(arch_name)
        control_path = TEMPLATES_DIR / arch.template_filename if arch.template_filename else None
        uploaded = client.upload_image(control_path) if control_path else None

        gen_params = GenerationParams(
            prompt=recipe.prompt,
            archetype=arch.name,
            style=style.name,
            steps=recipe.steps,
            seed=recipe.seed,
            controlnet_strength=arch.default_cn_strength if control_path else 0.0,
        )
        wf = build_sdxl_pixel_sheet_workflow(
            gen_params,
            control_image_name=uploaded,
            filename_prefix=f"pixelgen_{recipe.name}",
            style_preset=style,
        )
        raw_sheet = client.run_workflow(wf)[0].convert("RGBA")
        raw_sheet.save(target_dir / f"{recipe.name}_raw.png", format="PNG")

        san_cfg.pivot = arch.default_pivot
        spec = SpriteSpec(
            name=recipe.name,
            frame_count=arch.frame_count,
            grid_cols=arch.grid_cols,
            grid_rows=arch.grid_rows,
            animations=[
                AnimationTag(
                    name=arch.default_tag,
                    from_frame=0,
                    to_frame=arch.frame_count - 1,
                    duration_ms=recipe.duration_ms,
                )
            ],
            sanitizer=san_cfg,
        )
        frames, pal_hex = sanitize_spritesheet(raw_sheet, spec)
        return export_to_aseprite(frames, pal_hex, spec, self.config, out_dir=target_dir)
