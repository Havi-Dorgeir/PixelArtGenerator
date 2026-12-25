"""Strict data contracts shared between pipeline stages."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from pydantic import BaseModel, Field, model_validator


class OutlineMode(StrEnum):
    NONE = "none"
    SMART = "smart"
    BLACK = "black"
    SEL_OUT = "sel_out"


class BgRemoveMode(StrEnum):
    NONE = "none"
    FLOOD = "flood"
    REMBG = "rembg"


class PaletteMode(StrEnum):
    STRICT = "strict"          # Strictly snap to base palette (even 2-4 colors, 0 additions)
    EXPANDABLE = "expandable"  # Keep base palette, add up to max_colors only for high-error Oklab hues
    AUTO = "auto"              # Extract up to max_colors directly from the sprite frames


class PaletteSpec(BaseModel):
    mode: PaletteMode = Field(default=PaletteMode.AUTO)
    base: str | None = Field(
        default=None,
        description="Palette name (e.g. 'vampire_32', 'downwell_3') or .hex file path (required for strict/expandable unless colors is set).",
    )
    colors: list[str] | None = Field(
        default=None,
        description="Optional inline hex colors (e.g. ['#141013', '#ffffff', '#e02838']). Overrides `base`.",
    )
    max_colors: int = Field(
        default=24,
        ge=2,
        le=256,
        description="Total color cap for 'auto' and 'expandable' modes.",
    )
    expand_threshold: float = Field(
        default=0.075,
        gt=0.0,
        le=1.0,
        description="Oklab distance threshold above which 'expandable' mode adds missing shades.",
    )
    dither: bool = Field(
        default=False,
        description="Apply 2x2 ordered Bayer dithering in Oklab lightness (great for 2-4 color retro styles).",
    )


class PivotMode(StrEnum):
    BOTTOM_CENTER = "bottom_center"
    CENTER = "center"


class AnimationTag(BaseModel):
    name: str = Field(min_length=1)
    from_frame: int = Field(ge=0, description="0-based inclusive start frame")
    to_frame: int = Field(ge=0, description="0-based inclusive end frame")
    duration_ms: int = Field(default=150, ge=20, le=5000)

    @model_validator(mode="after")
    def _validate_range(self) -> AnimationTag:
        if self.to_frame < self.from_frame:
            raise ValueError(
                f"AnimationTag '{self.name}': to_frame ({self.to_frame}) < from_frame ({self.from_frame})"
            )
        return self


class SanitizerConfig(BaseModel):
    target_width: int = Field(default=32, ge=8, le=256)
    target_height: int = Field(default=32, ge=8, le=256)
    palette_name: str = Field(default="vampire_32")
    palette: PaletteSpec | None = Field(
        default=None,
        description="Structured 3-mode palette policy (strict / expandable / auto). Overrides legacy palette_name/max_colors if set.",
    )
    bg_remove: bool = Field(default=True)
    bg_mode: BgRemoveMode = Field(
        default=BgRemoveMode.FLOOD,
        description="Background removal backend: 'flood' (fast Oklab border flood-fill) or 'rembg' (semantic ISNet matting).",
    )
    bg_tolerance: float = Field(
        default=0.045,
        gt=0.0,
        le=1.0,
        description="Oklab perceptual distance threshold for border flood-fill background removal.",
    )
    strip_floor_shadow: bool = Field(
        default=True,
        description="Strip low-chroma border-connected drop shadows under feet.",
    )
    isolate_primary_object: bool = Field(
        default=False,
        description="Keep only the largest connected foreground object (ideal for static_prop to drop duplicate props).",
    )
    alpha_threshold: float = Field(
        default=0.45,
        gt=0.0,
        lt=1.0,
        description="Fraction of opaque source pixels inside a target cell required to mark it opaque.",
    )
    auto_detect_grid: bool = Field(
        default=True,
        description="Auto-detect and snap to native virtual pixel grid (e.g. pixel-art-xl 8x cells) before final projection.",
    )
    max_colors: int = Field(
        default=0,
        ge=0,
        le=256,
        description="Optional per-asset color cap from the master palette (0 = unlimited; keeps small eye/highlight accents intact).",
    )
    orphan_cleanup: bool = Field(default=True)
    outline: OutlineMode = Field(default=OutlineMode.BLACK)
    pivot: PivotMode = Field(default=PivotMode.BOTTOM_CENTER)
    padding: int = Field(default=1, ge=0, le=8)


class SpriteSpec(BaseModel):
    name: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_\-]+$")
    frame_count: int = Field(default=4, ge=1, le=64)
    grid_cols: int = Field(default=4, ge=1, le=16)
    grid_rows: int = Field(default=1, ge=1, le=16)
    animations: list[AnimationTag] = Field(
        default_factory=lambda: [AnimationTag(name="walk", from_frame=0, to_frame=3, duration_ms=140)]
    )
    sanitizer: SanitizerConfig = Field(default_factory=SanitizerConfig)

    @model_validator(mode="after")
    def _validate_frames(self) -> SpriteSpec:
        capacity = self.grid_cols * self.grid_rows
        if self.frame_count > capacity:
            raise ValueError(
                f"frame_count ({self.frame_count}) exceeds grid capacity ({self.grid_cols}x{self.grid_rows}={capacity})"
            )
        for tag in self.animations:
            if tag.to_frame >= self.frame_count:
                raise ValueError(
                    f"AnimationTag '{tag.name}' to_frame ({tag.to_frame}) >= frame_count ({self.frame_count})"
                )
        return self


class ExportManifest(BaseModel):
    """Exact JSON contract consumed by Aseprite's pack_spritesheet.lua."""

    name: str
    width: int
    height: int
    frames: list[str]
    palette_hex: list[str]
    animations: list[AnimationTag]
    output_aseprite: str
    output_sheet_png: str
    output_atlas_json: str


class ExportResult(BaseModel):
    aseprite_path: Path
    sheet_png_path: Path
    atlas_json_path: Path
    preview_png_path: Path | None = None
    frame_paths: list[Path]
