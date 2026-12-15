"""Runtime configuration for local tools (Aseprite, ComfyUI, paths)."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PALETTES_DIR = PROJECT_ROOT / "assets" / "palettes"
TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"
PRESETS_DIR = PROJECT_ROOT / "presets"
STYLES_DIR = PRESETS_DIR / "styles"


class PipelineConfig(BaseModel):
    aseprite_bin: Path = Field(
        default_factory=lambda: Path(
            os.environ.get(
                "PIXELGEN_ASEPRITE_BIN",
                r"E:\SteamLibrary\steamapps\common\Aseprite\Aseprite.exe",
            )
        )
    )
    comfy_dir: Path = Field(
        default_factory=lambda: Path(
            os.environ.get("PIXELGEN_COMFY_DIR", r"E:\ComfyUI")
        )
    )
    comfy_url: str = Field(
        default_factory=lambda: os.environ.get(
            "PIXELGEN_COMFY_URL", "http://127.0.0.1:8188"
        )
    )
    output_dir: Path = Field(
        default_factory=lambda: Path(
            os.environ.get("PIXELGEN_OUTPUT_DIR", str(PROJECT_ROOT / "output"))
        )
    )

    def ensure_aseprite(self) -> Path:
        if not self.aseprite_bin.is_file():
            raise FileNotFoundError(
                f"Aseprite executable not found at: {self.aseprite_bin}. "
                "Set PIXELGEN_ASEPRITE_BIN or update PipelineConfig.aseprite_bin."
            )
        return self.aseprite_bin
