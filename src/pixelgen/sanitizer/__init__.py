"""Deterministic pixel-art sanitization engine."""

from .animator import (
    animate_bounce,
    animate_death,
    animate_fireflies,
    animate_flame,
    animate_float,
    animate_hit,
    animate_idle,
    animate_pulse,
    animate_sway,
    animate_walk_4dir,
    animate_walk_8dir,
    animate_walk_cycle_4f,
    animate_walk_side,
    animate_water,
    build_animation_suite,
)
from .atlas import export_animated_gif, pack_master_atlas
from .color import (
    extract_adaptive_palette,
    load_palette,
    quantize_to_palette,
    resolve_palette,
    srgb_to_oklab,
)
from .combat import animate_combat_4dir
from .engine import sanitize_frames, sanitize_spritesheet, slice_spritesheet
from .normals import generate_normal_map_for_image, generate_pixel_normal_map
from .parallax import generate_parallax_layers
from .sidescroller import (
    SIDESCROLLER_ANIMS,
    animate_side_attack,
    animate_side_crouch,
    animate_side_fall,
    animate_side_idle,
    animate_side_jump,
    animate_side_run,
    build_sidescroller_suite,
)
from .sockets import (
    HandSocket,
    composite_weapon_on_frames,
    detect_hand_sockets,
    detect_weapon_grip,
)
from .tileset import (
    build_autotile_tileset,
    build_seam_cross_mask,
    half_offset_wrap,
    render_tileset_demo_map,
    sanitize_tile_to_grid,
)
from .vfx import VFX_PRESETS, generate_vfx_frames

__all__ = [
    "HandSocket",
    "SIDESCROLLER_ANIMS",
    "VFX_PRESETS",
    "animate_bounce",
    "animate_combat_4dir",
    "animate_death",
    "animate_fireflies",
    "animate_flame",
    "animate_float",
    "animate_hit",
    "animate_idle",
    "animate_pulse",
    "animate_side_attack",
    "animate_side_crouch",
    "animate_side_fall",
    "animate_side_idle",
    "animate_side_jump",
    "animate_side_run",
    "animate_sway",
    "animate_walk_4dir",
    "animate_walk_8dir",
    "animate_walk_cycle_4f",
    "animate_walk_side",
    "animate_water",
    "build_animation_suite",
    "build_autotile_tileset",
    "build_seam_cross_mask",
    "build_sidescroller_suite",
    "composite_weapon_on_frames",
    "detect_hand_sockets",
    "detect_weapon_grip",
    "export_animated_gif",
    "extract_adaptive_palette",
    "generate_normal_map_for_image",
    "generate_parallax_layers",
    "generate_pixel_normal_map",
    "generate_vfx_frames",
    "half_offset_wrap",
    "load_palette",
    "pack_master_atlas",
    "quantize_to_palette",
    "render_tileset_demo_map",
    "resolve_palette",
    "sanitize_frames",
    "sanitize_spritesheet",
    "sanitize_tile_to_grid",
    "slice_spritesheet",
    "srgb_to_oklab",
]
