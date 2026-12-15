"""Data-driven YAML loader for Style & Model presets (zero hardcoded checkpoints/LoRAs/perspectives)."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field
import yaml

from pixelgen.config import STYLES_DIR
from pixelgen.models import OutlineMode, PaletteMode, PaletteSpec


class LoraSpec(BaseModel):
    name: str
    strength_model: float = Field(default=1.0, ge=0.0, le=2.0)
    strength_clip: float = Field(default=1.0, ge=0.0, le=2.0)


class StylePreset(BaseModel):
    name: str
    description: str = ""
    checkpoint: str = "sd_xl_base_1.0.safetensors"
    loras: list[LoraSpec] = Field(
        default_factory=lambda: [LoraSpec(name="pixel-art-xl.safetensors")]
    )
    controlnet: str | None = "controlnet-scribble-sdxl-1.0.safetensors"
    ipadapter: str = "ip-adapter-plus_sdxl_vit-h.safetensors"
    clip_vision: str = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
    width: int = Field(default=1024, ge=512, le=2048)
    height: int = Field(default=1024, ge=512, le=2048)
    steps: int = Field(default=26, ge=4, le=60)
    cfg: float = Field(default=7.0, ge=1.0, le=15.0)
    sampler: str = "euler"
    scheduler: str = "normal"
    prompt_prefix: str = "pixel, pixel art, "
    prompt_suffix: str = (
        "top-down 3/4 indie RPG game perspective, compact 16-bit chibi RPG proportions, "
        "crisp shading, centered with generous margin, floating in pure white void, "
        "solid flat plain white background, retro 16-bit SNES pixel art"
    )
    negative_prompt: str = (
        "blurry, photorealistic, 3d render, sprite sheet, multiple characters, turnaround, "
        "cropped, cut off, floor shadow, cast shadow, ground shadow, pedestal, base, "
        "gray rectangle under feet, bricks, brick wall, border, frame, text, watermark, messy background"
    )
    default_palette: PaletteSpec = Field(
        default_factory=lambda: PaletteSpec(mode=PaletteMode.AUTO, max_colors=24)
    )
    default_outline: OutlineMode = Field(default=OutlineMode.NONE)


def list_style_presets() -> dict[str, StylePreset]:
    """Load all YAML style presets from presets/styles/*.yaml."""
    presets: dict[str, StylePreset] = {}
    if not STYLES_DIR.is_dir():
        return presets
    for fp in sorted(STYLES_DIR.glob("*.yaml")):
        raw = yaml.safe_load(fp.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw.setdefault("name", fp.stem)
            preset = StylePreset.model_validate(raw)
            presets[preset.name] = preset
    return presets


def load_style_preset(name_or_path: str | Path) -> StylePreset:
    """Load a style preset by name from presets/styles/ or explicit YAML path."""
    p = Path(name_or_path)
    if p.is_file():
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        raw.setdefault("name", p.stem)
        return StylePreset.model_validate(raw)
    candidate = STYLES_DIR / f"{name_or_path}.yaml"
    if candidate.is_file():
        raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        raw.setdefault("name", candidate.stem)
        return StylePreset.model_validate(raw)
    available = ", ".join(sorted(list_style_presets().keys()))
    raise FileNotFoundError(
        f"Style preset '{name_or_path}' not found. Available in {STYLES_DIR}: {available}"
    )
