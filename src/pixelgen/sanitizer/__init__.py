"""Deterministic pixel-art sanitization engine."""

from .animator import (
    animate_death,
    animate_hit,
    animate_idle,
    animate_walk_4dir,
    animate_walk_8dir,
    animate_walk_cycle_4f,
    animate_walk_side,
    build_animation_suite,
)
from .color import (
    extract_adaptive_palette,
    load_palette,
    quantize_to_palette,
    resolve_palette,
    srgb_to_oklab,
)
from .combat import animate_combat_4dir
from .engine import sanitize_frames, sanitize_spritesheet, slice_spritesheet
from .sockets import (
    HandSocket,
    composite_weapon_on_frames,
    detect_hand_sockets,
    detect_weapon_grip,
)

__all__ = [
    "HandSocket",
    "animate_combat_4dir",
    "animate_death",
    "animate_hit",
    "animate_idle",
    "animate_walk_4dir",
    "animate_walk_8dir",
    "animate_walk_cycle_4f",
    "animate_walk_side",
    "build_animation_suite",
    "composite_weapon_on_frames",
    "detect_hand_sockets",
    "detect_weapon_grip",
    "extract_adaptive_palette",
    "load_palette",
    "quantize_to_palette",
    "resolve_palette",
    "sanitize_frames",
    "sanitize_spritesheet",
    "slice_spritesheet",
    "srgb_to_oklab",
]
