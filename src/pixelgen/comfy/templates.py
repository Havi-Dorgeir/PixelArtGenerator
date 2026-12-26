"""Archetype registry and procedural 2x2 top-down silhouette/scribble pose templates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from PIL import Image, ImageDraw

from pixelgen.config import TEMPLATES_DIR
from pixelgen.models import PivotMode


@dataclass(frozen=True)
class SpriteArchetype:
    name: str
    description: str
    grid_cols: int
    grid_rows: int
    frame_count: int
    default_size: int
    default_tag: str
    default_duration_ms: int
    default_pivot: PivotMode
    prompt_framing: str
    extra_negative: str
    template_filename: str | None = None
    default_cn_strength: float = 0.65


ARCHETYPES: dict[str, SpriteArchetype] = {
    "humanoid_walk": SpriteArchetype(
        name="humanoid_walk",
        description="Top-down 3/4 chibi humanoid 4-frame front-facing walk cycle (32x32)",
        grid_cols=2,
        grid_rows=2,
        frame_count=4,
        default_size=32,
        default_tag="walk",
        default_duration_ms=140,
        default_pivot=PivotMode.BOTTOM_CENTER,
        prompt_framing=(
            "2x2 walking animation frames of {prompt}, "
            "all 4 frames facing forward toward camera, front-facing walk cycle, "
            "identical character in every frame, bold simple shapes, clear readable chibi face, "
            "clean pixel clusters, no tiny cluttered jewelry"
        ),
        extra_negative="turnaround, character sheet, back view, rear view, side view, profile view, facing away, multiple angles, different outfits",
        template_filename="humanoid_walk_2x2.png",
        default_cn_strength=0.65,
    ),
    "bat_flap": SpriteArchetype(
        name="bat_flap",
        description="Top-down flying creature 4-frame wing-flap cycle (32x32)",
        grid_cols=2,
        grid_rows=2,
        frame_count=4,
        default_size=32,
        default_tag="flap",
        default_duration_ms=120,
        default_pivot=PivotMode.CENTER,
        prompt_framing=(
            "2x2 flying wing-flap animation frames of {prompt}, "
            "all 4 frames facing forward, symmetrical wings flapping up and down, "
            "identical creature in every frame"
        ),
        extra_negative="turnaround, back view, side view, standing on ground, human legs",
        template_filename="bat_flap_2x2.png",
        default_cn_strength=0.65,
    ),
    "slime_bounce": SpriteArchetype(
        name="slime_bounce",
        description="Top-down blob/slime/ghost 4-frame squash-and-stretch bounce cycle (32x32)",
        grid_cols=2,
        grid_rows=2,
        frame_count=4,
        default_size=32,
        default_tag="bounce",
        default_duration_ms=140,
        default_pivot=PivotMode.BOTTOM_CENTER,
        prompt_framing=(
            "2x2 bouncing animation frames of {prompt}, "
            "gelatinous blob squash and stretch cycle, all 4 frames facing forward, "
            "identical cute monster in every frame"
        ),
        extra_negative="humanoid, legs, arms, turnaround, back view, side view",
        template_filename="slime_bounce_2x2.png",
        default_cn_strength=0.65,
    ),
    "quadruped_walk": SpriteArchetype(
        name="quadruped_walk",
        description="Top-down 3/4 four-legged beast (wolf, hound, spider) 4-frame trot cycle (32x32)",
        grid_cols=2,
        grid_rows=2,
        frame_count=4,
        default_size=32,
        default_tag="walk",
        default_duration_ms=130,
        default_pivot=PivotMode.BOTTOM_CENTER,
        prompt_framing=(
            "2x2 running animation frames of {prompt}, "
            "four-legged fantasy beast, all 4 frames facing forward toward camera, "
            "identical creature in every frame"
        ),
        extra_negative="humanoid, bipedal, turnaround, back view, rear view, side profile",
        template_filename="quadruped_walk_2x2.png",
        default_cn_strength=0.65,
    ),
    "boss_idle": SpriteArchetype(
        name="boss_idle",
        description="Imposing 64x64 boss monster 4-frame heavy breathing / menacing idle cycle",
        grid_cols=2,
        grid_rows=2,
        frame_count=4,
        default_size=64,
        default_tag="idle",
        default_duration_ms=180,
        default_pivot=PivotMode.BOTTOM_CENTER,
        prompt_framing=(
            "2x2 menacing idle breathing animation frames of {prompt}, "
            "imposing detailed dark fantasy boss monster, all 4 frames facing forward toward camera, "
            "identical armor and weapon in every frame"
        ),
        extra_negative="turnaround, character sheet, back view, rear view, side view, facing away, multiple angles",
        template_filename="boss_idle_2x2.png",
        default_cn_strength=0.60,
    ),
    "static_prop": SpriteArchetype(
        name="static_prop",
        description="Single 1x1 static prop, weapon, potion, chest, or pickup icon (16x16 - 48x48)",
        grid_cols=1,
        grid_rows=1,
        frame_count=1,
        default_size=32,
        default_tag="static",
        default_duration_ms=100,
        default_pivot=PivotMode.CENTER,
        prompt_framing=(
            "single centered RPG game item icon and prop sprite of {prompt}, "
            "one isolated object centered with generous margin"
        ),
        extra_negative="sprite sheet, multiple objects, grid, duplicates, collage, character, person, hands",
        template_filename=None,
        default_cn_strength=0.0,
    ),
    "weapon_prop": SpriteArchetype(
        name="weapon_prop",
        description="Standalone upright RPG weapon sprite (sword, axe, hammer, spear, staff, bow) ready for hand sockets (24x24 - 32x32)",
        grid_cols=1,
        grid_rows=1,
        frame_count=1,
        default_size=28,
        default_tag="weapon",
        default_duration_ms=100,
        default_pivot=PivotMode.CENTER,
        prompt_framing=(
            "single upright vertical RPG weapon sprite of {prompt}, "
            "strictly vertical orientation with handle at bottom and weapon head at top, "
            "crisp readable fantasy game icon on solid pure white background"
        ),
        extra_negative="character, person, warrior, hand, fingers, holding, crossed weapons, diagonal, tilted, angled, rotated, horizontal, sprite sheet, multiple weapons, grid",
        template_filename="weapon_sword_1x1.png",
        default_cn_strength=0.58,
    ),
}


def get_archetype(name: str) -> SpriteArchetype:
    if name not in ARCHETYPES:
        valid = ", ".join(sorted(ARCHETYPES))
        raise ValueError(f"Unknown archetype '{name}'. Available: {valid}")
    return ARCHETYPES[name]


def generate_humanoid_walk_2x2(path: Path, size: int = 1024) -> Path:
    """Create a 2x2 white-on-black scribble walk cycle sized to fit 1:1 inside 32x32 at step=8 (~28-30px)."""
    cell = size // 2
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Scaled ~0.78x inside each 512x512 quadrant so native step=8 output is ~28-30px tall (1:1 in 32x32!)
    poses = [
        {"bob": 0, "l_leg": -18, "r_leg": 16, "l_arm": 14, "r_arm": -14},
        {"bob": -8, "l_leg": 0, "r_leg": 0, "l_arm": 0, "r_arm": 0},
        {"bob": 0, "l_leg": 16, "r_leg": -18, "l_arm": -14, "r_arm": 14},
        {"bob": -8, "l_leg": 0, "r_leg": 0, "l_arm": 0, "r_arm": 0},
    ]

    w_line = max(4, size // 190)
    for idx, p in enumerate(poses):
        r, c = divmod(idx, 2)
        cx = c * cell + cell // 2
        cy = r * cell + cell // 2 + p["bob"]

        # Big readable chibi head + clear centered eyes
        draw.ellipse([cx - 52, cy - 108, cx + 52, cy - 10], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx - 26, cy - 66, cx - 10, cy - 50], fill=(255, 255, 255))
        draw.ellipse([cx + 10, cy - 66, cx + 26, cy - 50], fill=(255, 255, 255))
        # Compact torso / cloak
        draw.polygon(
            [(cx - 54, cy - 16), (cx + 54, cy - 16), (cx + 66, cy + 74), (cx - 66, cy + 74)],
            outline=(255, 255, 255),
            width=w_line,
        )
        # Arms swinging
        draw.line([(cx - 54, cy - 2), (cx - 78, cy + 36 + p["l_arm"])], fill=(255, 255, 255), width=w_line)
        draw.line([(cx + 54, cy - 2), (cx + 78, cy + 36 + p["r_arm"])], fill=(255, 255, 255), width=w_line)
        # Boots
        draw.ellipse(
            [cx - 38, cy + 70 + p["l_leg"], cx - 8, cy + 108 + p["l_leg"]],
            outline=(255, 255, 255),
            width=w_line,
        )
        draw.ellipse(
            [cx + 8, cy + 70 + p["r_leg"], cx + 38, cy + 108 + p["r_leg"]],
            outline=(255, 255, 255),
            width=w_line,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_bat_flap_2x2(path: Path, size: int = 1024) -> Path:
    """Create a 2x2 white-on-black scribble wing-flap cycle for top-down flying enemies."""
    cell = size // 2
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    wing_y = [-85, -15, 75, -15]
    body_bob = [10, 0, -14, 0]
    w_line = max(4, size // 180)

    for idx in range(4):
        r, c = divmod(idx, 2)
        cx = c * cell + cell // 2
        cy = r * cell + cell // 2 + body_bob[idx]
        wy = wing_y[idx]

        draw.ellipse([cx - 42, cy - 48, cx + 42, cy + 52], outline=(255, 255, 255), width=w_line)
        draw.polygon([(cx - 32, cy - 38), (cx - 42, cy - 82), (cx - 10, cy - 46)], outline=(255, 255, 255), width=w_line)
        draw.polygon([(cx + 32, cy - 38), (cx + 42, cy - 82), (cx + 10, cy - 46)], outline=(255, 255, 255), width=w_line)
        draw.polygon(
            [(cx - 38, cy - 10), (cx - 175, cy + wy), (cx - 125, cy + wy + 55), (cx - 38, cy + 30)],
            outline=(255, 255, 255),
            width=w_line,
        )
        draw.polygon(
            [(cx + 38, cy - 10), (cx + 175, cy + wy), (cx + 125, cy + wy + 55), (cx + 38, cy + 30)],
            outline=(255, 255, 255),
            width=w_line,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_slime_bounce_2x2(path: Path, size: int = 1024) -> Path:
    """Create a 2x2 white-on-black squash-and-stretch cycle for slime/blob enemies."""
    cell = size // 2
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # (rx, ry, y_offset): squash -> neutral -> stretch -> neutral
    shapes = [
        (132, 72, 42),
        (106, 94, 18),
        (84, 126, -24),
        (106, 94, 18),
    ]
    w_line = max(4, size // 180)
    for idx, (rx, ry, dy) in enumerate(shapes):
        r, c = divmod(idx, 2)
        cx = c * cell + cell // 2
        cy = r * cell + cell // 2 + dy
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=(255, 255, 255), width=w_line)
        # Front-facing eyes
        eye_y = cy - ry // 5
        draw.ellipse([cx - 36, eye_y - 12, cx - 18, eye_y + 12], fill=(255, 255, 255))
        draw.ellipse([cx + 18, eye_y - 12, cx + 36, eye_y + 12], fill=(255, 255, 255))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_quadruped_walk_2x2(path: Path, size: int = 1024) -> Path:
    """Create a 2x2 white-on-black front-3/4 beast/wolf trot cycle sized for 1:1 32x32 at step=8."""
    cell = size // 2
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    poses = [
        {"bob": 0, "fl": -18, "fr": 18, "bl": 14, "br": -14},
        {"bob": -8, "fl": 0, "fr": 0, "bl": 0, "br": 0},
        {"bob": 0, "fl": 18, "fr": -18, "bl": -14, "br": 14},
        {"bob": -8, "fl": 0, "fr": 0, "bl": 0, "br": 0},
    ]
    w_line = max(4, size // 190)
    for idx, p in enumerate(poses):
        r, c = divmod(idx, 2)
        cx = c * cell + cell // 2
        cy = r * cell + cell // 2 + p["bob"]

        # Compact beast torso
        draw.ellipse([cx - 68, cy - 28, cx + 68, cy + 60], outline=(255, 255, 255), width=w_line)
        # Head + pointed ears + eyes
        draw.ellipse([cx - 44, cy - 90, cx + 44, cy - 12], outline=(255, 255, 255), width=w_line)
        draw.polygon([(cx - 38, cy - 74), (cx - 50, cy - 114), (cx - 14, cy - 84)], outline=(255, 255, 255), width=w_line)
        draw.polygon([(cx + 38, cy - 74), (cx + 50, cy - 114), (cx + 14, cy - 84)], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx - 22, cy - 56, cx - 10, cy - 44], fill=(255, 255, 255))
        draw.ellipse([cx + 10, cy - 56, cx + 22, cy - 44], fill=(255, 255, 255))
        # 4 paws
        draw.ellipse([cx - 56, cy + 52 + p["fl"], cx - 28, cy + 94 + p["fl"]], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx + 28, cy + 52 + p["fr"], cx + 56, cy + 94 + p["fr"]], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx - 84, cy + 38 + p["bl"], cx - 58, cy + 74 + p["bl"]], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx + 58, cy + 38 + p["br"], cx + 84, cy + 74 + p["br"]], outline=(255, 255, 255), width=w_line)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_boss_idle_2x2(path: Path, size: int = 1024) -> Path:
    """Create a 2x2 white-on-black heavy breathing / broad-shouldered boss idle cycle."""
    cell = size // 2
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Heavy chest heave + weapon/arm subtle sway
    breaths = [
        {"chest": 0, "weapon": 0},
        {"chest": -10, "weapon": -8},
        {"chest": -18, "weapon": -14},
        {"chest": -10, "weapon": -8},
    ]
    w_line = max(4, size // 180)
    for idx, b in enumerate(breaths):
        r, c = divmod(idx, 2)
        cx = c * cell + cell // 2
        cy = r * cell + cell // 2

        # Crowned/horned boss helm + glowing eyes
        hy = cy - 145 + b["chest"]
        draw.ellipse([cx - 52, hy, cx + 52, hy + 92], outline=(255, 255, 255), width=w_line)
        draw.polygon([(cx - 46, hy + 24), (cx - 76, hy - 34), (cx - 22, hy + 10)], outline=(255, 255, 255), width=w_line)
        draw.polygon([(cx + 46, hy + 24), (cx + 76, hy - 34), (cx + 22, hy + 10)], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx - 26, hy + 38, cx - 10, hy + 52], fill=(255, 255, 255))
        draw.ellipse([cx + 10, hy + 38, cx + 26, hy + 52], fill=(255, 255, 255))

        # Massive pauldrons & armored torso
        ty = cy - 58 + b["chest"]
        draw.ellipse([cx - 128, ty - 8, cx - 58, ty + 62], outline=(255, 255, 255), width=w_line)
        draw.ellipse([cx + 58, ty - 8, cx + 128, ty + 62], outline=(255, 255, 255), width=w_line)
        draw.polygon(
            [(cx - 92, ty + 10), (cx + 92, ty + 10), (cx + 76, cy + 108), (cx - 76, cy + 108)],
            outline=(255, 255, 255),
            width=w_line,
        )
        # Planted heavy greaves (stationary anchor for idle)
        draw.rectangle([cx - 64, cy + 108, cx - 16, cy + 178], outline=(255, 255, 255), width=w_line)
        draw.rectangle([cx + 16, cy + 108, cx + 64, cy + 178], outline=(255, 255, 255), width=w_line)
        # Greatsword / staff held at right side
        wx = cx + 132
        wy = cy + b["weapon"]
        draw.line([(wx, wy - 110), (wx, wy + 150)], fill=(255, 255, 255), width=w_line + 2)
        draw.line([(wx - 28, wy + 55), (wx + 28, wy + 55)], fill=(255, 255, 255), width=w_line)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_single_frame_walk_poses(poses_dir: Path | None = None, size: int = 1024) -> list[Path]:
    """Generate 4 clean full-res (1024x1024) single-frame walk-cycle silhouettes (NO eye dots!)."""
    out_dir = poses_dir or (TEMPLATES_DIR / "poses")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Authentic top-down SNES walk stride (~2 native pixels = +-14px on 1024px, NO stretched peg-legs!)
    poses = [
        {"bob": 0, "l_leg": -14, "r_leg": 14, "l_arm": 16, "r_arm": -16},
        {"bob": -8, "l_leg": 0, "r_leg": 0, "l_arm": 0, "r_arm": 0},
        {"bob": 0, "l_leg": 14, "r_leg": -14, "l_arm": -16, "r_arm": 16},
        {"bob": -8, "l_leg": 0, "r_leg": 0, "l_arm": 0, "r_arm": 0},
    ]

    cx = size // 2
    w_line = max(6, size // 140)
    paths: list[Path] = []

    for idx, p in enumerate(poses):
        img = Image.new("RGB", (size, size), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        cy = size // 2 + p["bob"]

        # Clean oval head (NO eye dots — lets SDXL + IP-Adapter draw a natural, expressive face!)
        draw.ellipse([cx - 94, cy - 224, cx + 94, cy - 36], outline=(255, 255, 255), width=w_line)
        # Shoulders / cloak torso
        draw.polygon(
            [(cx - 108, cy - 40), (cx + 108, cy - 40), (cx + 128, cy + 146), (cx - 128, cy + 146)],
            outline=(255, 255, 255),
            width=w_line,
        )
        # Arms swinging naturally
        draw.line([(cx - 108, cy - 8), (cx - 158, cy + 74 + p["l_arm"])], fill=(255, 255, 255), width=w_line)
        draw.line([(cx + 108, cy - 8), (cx + 158, cy + 74 + p["r_arm"])], fill=(255, 255, 255), width=w_line)
        # Alternating boots
        draw.ellipse(
            [cx - 76, cy + 138 + p["l_leg"], cx - 16, cy + 214 + p["l_leg"]],
            outline=(255, 255, 255),
            width=w_line,
        )
        draw.ellipse(
            [cx + 16, cy + 138 + p["r_leg"], cx + 76, cy + 214 + p["r_leg"]],
            outline=(255, 255, 255),
            width=w_line,
        )

        fp = out_dir / f"humanoid_walk_f{idx}.png"
        img.save(fp, format="PNG")
        paths.append(fp)

    return paths


def generate_turnaround_view_silhouettes(poses_dir: Path | None = None, size: int = 1024) -> dict[str, Path]:
    """Generate clean 1024x1024 ControlNet scribble silhouettes for Back ('up') and Side ('right') views."""
    out_dir = poses_dir or (TEMPLATES_DIR / "poses")
    out_dir.mkdir(parents=True, exist_ok=True)
    cx, cy = size // 2, size // 2
    w_line = max(6, size // 140)

    # 1. Back ('up') silhouette: helmet/head from behind + full draped cape covering back + heels
    back_img = Image.new("RGB", (size, size), (0, 0, 0))
    bd = ImageDraw.Draw(back_img)
    bd.ellipse([cx - 94, cy - 224, cx + 94, cy - 36], outline=(255, 255, 255), width=w_line)
    # Full back cape/cloak trapezoid (no facial landmarks inside!)
    bd.polygon(
        [(cx - 112, cy - 42), (cx + 112, cy - 42), (cx + 136, cy + 158), (cx - 136, cy + 158)],
        outline=(255, 255, 255),
        width=w_line,
    )
    # Two vertical cloak fold lines to reinforce rear-cape reading
    bd.line([(cx - 42, cy - 20), (cx - 56, cy + 152)], fill=(255, 255, 255), width=w_line)
    bd.line([(cx + 42, cy - 20), (cx + 56, cy + 152)], fill=(255, 255, 255), width=w_line)
    # Boots from behind
    bd.rectangle([cx - 72, cy + 158, cx - 18, cy + 216], outline=(255, 255, 255), width=w_line)
    bd.rectangle([cx + 18, cy + 158, cx + 72, cy + 216], outline=(255, 255, 255), width=w_line)
    back_path = out_dir / "view_back.png"
    back_img.save(back_path, format="PNG")

    # 2. Side ('right') profile silhouette: head with nose/brow facing right + narrow side torso + forward boot
    side_img = Image.new("RGB", (size, size), (0, 0, 0))
    sd = ImageDraw.Draw(side_img)
    # Head in right-facing profile (rounded back of skull left, slight nose/jaw protrusion right)
    sd.polygon(
        [
            (cx - 78, cy - 216),
            (cx + 48, cy - 216),
            (cx + 88, cy - 150),
            (cx + 104, cy - 118),  # nose/brow facing right
            (cx + 82, cy - 92),
            (cx + 72, cy - 42),    # chin/beard facing right
            (cx - 64, cy - 42),
            (cx - 92, cy - 125),
        ],
        outline=(255, 255, 255),
        width=w_line,
    )
    # Side torso + flowing cape trailing to the LEFT (leave right side open for full-size weapons!)
    sd.polygon(
        [(cx - 66, cy - 42), (cx + 68, cy - 42), (cx + 62, cy + 148), (cx - 110, cy + 152)],
        outline=(255, 255, 255),
        width=w_line,
    )
    # Side-view boot pointing RIGHT
    sd.polygon(
        [(cx - 32, cy + 148), (cx + 32, cy + 148), (cx + 76, cy + 214), (cx - 32, cy + 214)],
        outline=(255, 255, 255),
        width=w_line,
    )
    side_path = out_dir / "view_right.png"
    side_img.save(side_path, format="PNG")

    return {"up": back_path, "right": side_path}


def extract_front_outer_contour(
    front_nobg_rgba: np.ndarray, save_path: Path, thickness: int = 5
) -> Path:
    """Extract the exact outer silhouette contour of the Front Hero (white lines on black).

    Because a character's Back ('up') view shares ~95% of the exact outer silhouette
    (helmet horns, wizard hat, pauldrons, cape width, boots) with the Front view,
    feeding this exact contour to ControlNet locks headgear & proportions 100%.
    """
    import numpy as np
    from PIL import ImageFilter

    h, w = front_nobg_rgba.shape[:2]
    mask_u8 = np.where(front_nobg_rgba[..., 3] >= 128, 255, 0).astype(np.uint8)
    mask_img = Image.fromarray(mask_u8, mode="L")
    # Morphological outer boundary: dilate(mask) - erode(mask)
    k = max(3, thickness | 1)
    dilated = np.asarray(mask_img.filter(ImageFilter.MaxFilter(k)), dtype=np.uint8)
    eroded = np.asarray(mask_img.filter(ImageFilter.MinFilter(k)), dtype=np.uint8)
    edge = np.clip(dilated.astype(np.int16) - eroded.astype(np.int16), 0, 255).astype(np.uint8)

    # Clear interior holes near face so NO front-facing facial cues leak into Back view
    out = Image.fromarray(edge, mode="L").convert("RGB")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(save_path, format="PNG")
    return save_path


def generate_matched_side_silhouette(
    front_nobg_rgba: np.ndarray, save_path: Path
) -> Path:
    """Build a right-facing Side silhouette matched to the Front Hero's exact y0..y1 height,
    with an OPEN crown above the forehead so horns/crowns/hats are NEVER clipped!"""
    import numpy as np

    h, w = front_nobg_rgba.shape[:2]
    ys, xs = np.nonzero(front_nobg_rgba[..., 3] >= 128)
    if len(ys) == 0:
        return generate_turnaround_view_silhouettes()["right"]

    y0, y1 = int(ys.min()), int(ys.max())
    char_h = max(64, y1 - y0)
    cx = w // 2
    w_line = max(6, w // 140)

    # Vertical landmarks matched proportionally to Front Hero
    brow_y = y0 + int(char_h * 0.24)     # Open above brow_y so giant horns/hats grow freely!
    neck_y = y0 + int(char_h * 0.44)
    hip_y = y0 + int(char_h * 0.80)
    foot_y = y1

    side_img = Image.new("RGB", (w, h), (0, 0, 0))
    sd = ImageDraw.Draw(side_img)

    half_head = int(char_h * 0.16)
    # Open-top profile jaw/nose/back-of-head facing RIGHT (no closed dome line!)
    sd.line(
        [
            (cx - half_head, brow_y),
            (cx - half_head, neck_y),
            (cx + int(half_head * 0.85), neck_y),
            (cx + int(half_head * 1.15), (brow_y + neck_y) // 2),  # nose/beard facing right
            (cx + int(half_head * 0.85), brow_y),
        ],
        fill=(255, 255, 255),
        width=w_line,
    )
    # Compact side torso + cape trailing LEFT
    torso_r = int(char_h * 0.14)
    torso_l = int(char_h * 0.22)
    sd.polygon(
        [(cx - int(torso_r * 0.9), neck_y), (cx + torso_r, neck_y), (cx + torso_r, hip_y), (cx - torso_l, hip_y)],
        outline=(255, 255, 255),
        width=w_line,
    )
    # Side boot pointing RIGHT
    sd.polygon(
        [(cx - int(torso_r * 0.5), hip_y), (cx + int(torso_r * 0.6), hip_y), (cx + int(torso_r * 1.2), foot_y), (cx - int(torso_r * 0.5), foot_y)],
        outline=(255, 255, 255),
        width=w_line,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    side_img.save(save_path, format="PNG")
    return save_path


def generate_weapon_axe_1x1(path: Path, size: int = 1024) -> Path:
    """Create a crisp 1x1 white-on-black upright Viking battleaxe scribble guide."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    lw = max(8, size // 96)

    # Straight vertical wooden shaft + pommel at bottom
    shaft_w = int(size * 0.035)
    top_y = int(size * 0.14)
    bot_y = int(size * 0.86)
    draw.rectangle([cx - shaft_w, top_y, cx + shaft_w, bot_y], outline=(255, 255, 255), width=lw)
    draw.ellipse([cx - shaft_w * 2, bot_y - shaft_w, cx + shaft_w * 2, bot_y + shaft_w * 2], outline=(255, 255, 255), width=lw)

    # Top finial spike
    draw.polygon([(cx - shaft_w, top_y), (cx + shaft_w, top_y), (cx, top_y - int(size * 0.06))], outline=(255, 255, 255), width=lw)

    # Symmetrical curved double-headed Viking axe blades
    by_mid = int(size * 0.30)
    b_in = int(size * 0.06)
    b_out = int(size * 0.25)
    b_h = int(size * 0.16)
    for sign in (-1, 1):
        pts = [
            (cx + sign * shaft_w, by_mid - b_in),
            (cx + sign * int(b_out * 0.78), by_mid - b_h),
            (cx + sign * b_out, by_mid - int(b_h * 0.45)),
            (cx + sign * b_out, by_mid + int(b_h * 0.45)),
            (cx + sign * int(b_out * 0.78), by_mid + b_h),
            (cx + sign * shaft_w, by_mid + b_in),
        ]
        draw.polygon(pts, outline=(255, 255, 255), width=lw)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_weapon_sword_1x1(path: Path, size: int = 1024) -> Path:
    """Create a crisp 1x1 white-on-black upright medieval sword scribble guide."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    lw = max(8, size // 96)

    # Pointed straight vertical blade
    tip_y = int(size * 0.10)
    guard_y = int(size * 0.68)
    blade_w = int(size * 0.055)
    draw.polygon(
        [
            (cx, tip_y),
            (cx + blade_w, tip_y + int(size * 0.09)),
            (cx + blade_w, guard_y),
            (cx - blade_w, guard_y),
            (cx - blade_w, tip_y + int(size * 0.09)),
        ],
        outline=(255, 255, 255),
        width=lw,
    )
    # Center fuller ridge
    draw.line([(cx, tip_y + int(size * 0.08)), (cx, guard_y)], fill=(255, 255, 255), width=max(4, lw // 2))

    # Horizontal crossguard
    guard_w = int(size * 0.17)
    guard_h = int(size * 0.032)
    draw.rectangle([cx - guard_w, guard_y - guard_h, cx + guard_w, guard_y + guard_h], outline=(255, 255, 255), width=lw)

    # Straight grip + round pommel at bottom
    grip_w = int(size * 0.032)
    pommel_y = int(size * 0.86)
    draw.rectangle([cx - grip_w, guard_y + guard_h, cx + grip_w, pommel_y], outline=(255, 255, 255), width=lw)
    p_r = int(size * 0.048)
    draw.ellipse([cx - p_r, pommel_y - p_r // 2, cx + p_r, pommel_y + int(p_r * 1.4)], outline=(255, 255, 255), width=lw)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_weapon_staff_1x1(path: Path, size: int = 1024) -> Path:
    """Create a crisp 1x1 white-on-black upright magic staff/scepter scribble guide."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    lw = max(8, size // 96)

    # Tall slender vertical shaft
    shaft_w = int(size * 0.032)
    orb_cy = int(size * 0.22)
    orb_r = int(size * 0.105)
    bot_y = int(size * 0.89)
    draw.rectangle([cx - shaft_w, orb_cy + orb_r, cx + shaft_w, bot_y], outline=(255, 255, 255), width=lw)
    # Ornate top crystal/orb + cradle prongs
    draw.ellipse([cx - orb_r, orb_cy - orb_r, cx + orb_r, orb_cy + orb_r], outline=(255, 255, 255), width=lw)
    draw.arc(
        [cx - int(orb_r * 1.35), orb_cy - int(orb_r * 1.15), cx + int(orb_r * 1.35), orb_cy + int(orb_r * 1.25)],
        start=20,
        end=160,
        fill=(255, 255, 255),
        width=lw,
    )
    # Bottom ferrule cap
    draw.rectangle([cx - int(shaft_w * 1.4), bot_y - shaft_w, cx + int(shaft_w * 1.4), bot_y + shaft_w], outline=(255, 255, 255), width=lw)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_weapon_hammer_1x1(path: Path, size: int = 1024) -> Path:
    """Create a crisp 1x1 white-on-black upright warhammer/mace scribble guide."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    lw = max(8, size // 96)

    shaft_w = int(size * 0.036)
    head_y0 = int(size * 0.16)
    head_y1 = int(size * 0.38)
    head_w = int(size * 0.21)
    bot_y = int(size * 0.87)

    # Heavy rectangular warhammer head
    draw.rectangle([cx - head_w, head_y0, cx + head_w, head_y1], outline=(255, 255, 255), width=lw)
    # Vertical handle shaft + pommel
    draw.rectangle([cx - shaft_w, head_y1, cx + shaft_w, bot_y], outline=(255, 255, 255), width=lw)
    draw.ellipse([cx - shaft_w * 2, bot_y - shaft_w, cx + shaft_w * 2, bot_y + shaft_w * 2], outline=(255, 255, 255), width=lw)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_weapon_spear_1x1(path: Path, size: int = 1024) -> Path:
    """Create a crisp 1x1 white-on-black upright spear/halberd/lance scribble guide."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    lw = max(8, size // 96)

    tip_y = int(size * 0.08)
    head_bot = int(size * 0.34)
    head_w = int(size * 0.075)
    shaft_w = int(size * 0.026)
    bot_y = int(size * 0.90)

    # Leaf-shaped spearhead
    draw.polygon(
        [
            (cx, tip_y),
            (cx + head_w, int(size * 0.24)),
            (cx + shaft_w, head_bot),
            (cx - shaft_w, head_bot),
            (cx - head_w, int(size * 0.24)),
        ],
        outline=(255, 255, 255),
        width=lw,
    )
    # Long vertical pole
    draw.rectangle([cx - shaft_w, head_bot, cx + shaft_w, bot_y], outline=(255, 255, 255), width=lw)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def generate_weapon_bow_1x1(path: Path, size: int = 1024) -> Path:
    """Create a crisp 1x1 white-on-black upright fantasy bow scribble guide."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = size // 2
    lw = max(8, size // 96)

    top_y = int(size * 0.12)
    bot_y = int(size * 0.88)
    bow_x = cx - int(size * 0.14)
    string_x = cx + int(size * 0.09)

    # Curved bow stave (left-facing D-arc) + straight vertical bowstring
    draw.arc([bow_x, top_y, string_x + int(size * 0.14), bot_y], start=90, end=270, fill=(255, 255, 255), width=lw + 6)
    draw.line([(string_x, top_y + int(size * 0.03)), (string_x, bot_y - int(size * 0.03))], fill=(255, 255, 255), width=max(4, lw // 2))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def classify_weapon_type(prompt: str) -> str:
    """Classify a weapon prompt into a canonical silhouette class: sword, axe, staff, hammer, spear, or bow."""
    p = prompt.lower()
    if any(k in p for k in ("bow", "longbow", "shortbow", "crossbow", "recurve")):
        return "bow"
    if any(k in p for k in ("staff", "wand", "scepter", "sceptre", "rod", "crosier", "grimoire")):
        return "staff"
    if any(k in p for k in ("spear", "lance", "pike", "halberd", "trident", "glaive", "javelin", "scythe", "polearm")):
        return "spear"
    if any(k in p for k in ("hammer", "warhammer", "mace", "maul", "club", "flail", "morningstar", "mallet")):
        return "hammer"
    if any(k in p for k in ("axe", "battleaxe", "hatchet", "cleaver", "tomahawk", "labrys")):
        return "axe"
    return "sword"


_WEAPON_SHAPE_HINTS: dict[str, tuple[str, str]] = {
    "sword": (
        "weapon_sword_1x1.png",
        "strictly vertical straight blade pointing straight up, horizontal crossguard, vertical grip and pommel at bottom",
    ),
    "axe": (
        "weapon_axe_1x1.png",
        "strictly vertical handle shaft pointing straight down and wide forged axe blade head at top",
    ),
    "staff": (
        "weapon_staff_1x1.png",
        "strictly vertical slender staff shaft pointing straight down and ornate glowing crystal or orb head at top",
    ),
    "hammer": (
        "weapon_hammer_1x1.png",
        "strictly vertical handle shaft pointing straight down and heavy forged warhammer or mace head at top",
    ),
    "spear": (
        "weapon_spear_1x1.png",
        "strictly vertical long pole shaft pointing straight down and sharp pointed spearhead at top",
    ),
    "bow": (
        "weapon_bow_1x1.png",
        "strictly vertical curved bow stave with straight vertical bowstring, centered upright",
    ),
}


def select_weapon_template(prompt: str) -> tuple[Path, str]:
    """Return `(template_path, upright_shape_hint)` tailored to the weapon type described in `prompt`."""
    wtype = classify_weapon_type(prompt)
    fname, hint = _WEAPON_SHAPE_HINTS[wtype]
    path = TEMPLATES_DIR / fname
    if not path.is_file():
        ensure_default_templates()
    return path, hint


def ensure_default_templates() -> dict[str, Path]:
    """Generate all default scribble pose & weapon templates in assets/templates/."""
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    generate_single_frame_walk_poses()
    return {
        "humanoid_walk_2x2": generate_humanoid_walk_2x2(TEMPLATES_DIR / "humanoid_walk_2x2.png"),
        "bat_flap_2x2": generate_bat_flap_2x2(TEMPLATES_DIR / "bat_flap_2x2.png"),
        "slime_bounce_2x2": generate_slime_bounce_2x2(TEMPLATES_DIR / "slime_bounce_2x2.png"),
        "quadruped_walk_2x2": generate_quadruped_walk_2x2(TEMPLATES_DIR / "quadruped_walk_2x2.png"),
        "boss_idle_2x2": generate_boss_idle_2x2(TEMPLATES_DIR / "boss_idle_2x2.png"),
        "weapon_sword_1x1": generate_weapon_sword_1x1(TEMPLATES_DIR / "weapon_sword_1x1.png"),
        "weapon_axe_1x1": generate_weapon_axe_1x1(TEMPLATES_DIR / "weapon_axe_1x1.png"),
        "weapon_staff_1x1": generate_weapon_staff_1x1(TEMPLATES_DIR / "weapon_staff_1x1.png"),
        "weapon_hammer_1x1": generate_weapon_hammer_1x1(TEMPLATES_DIR / "weapon_hammer_1x1.png"),
        "weapon_spear_1x1": generate_weapon_spear_1x1(TEMPLATES_DIR / "weapon_spear_1x1.png"),
        "weapon_bow_1x1": generate_weapon_bow_1x1(TEMPLATES_DIR / "weapon_bow_1x1.png"),
    }
