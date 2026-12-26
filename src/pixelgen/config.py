"""Runtime configuration for local tools (Aseprite, ComfyUI, paths)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PALETTES_DIR = PROJECT_ROOT / "assets" / "palettes"
TEMPLATES_DIR = PROJECT_ROOT / "assets" / "templates"
PRESETS_DIR = PROJECT_ROOT / "presets"
STYLES_DIR = PRESETS_DIR / "styles"
LOCAL_CONFIG_PATH = PROJECT_ROOT / "pixelgen.local.json"

_DEFAULT_COMFY_DIR = r"E:\ComfyUI"
_DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
_DEFAULT_ASEPRITE_EXE = r"C:\Program Files\Aseprite\Aseprite.exe"
_ALLOWED_LOCAL_KEYS = ("comfy_dir", "comfy_url", "aseprite_exe", "output_dir")

_EXPECTED_MODELS: tuple[tuple[str, str, bool], ...] = (
    ("sd_xl_base_1.0.safetensors", "SDXL Base", True),
    ("pixel-art-xl.safetensors", "Pixel Art LoRA", True),
    ("controlnet-scribble-sdxl-1.0.safetensors", "ControlNet Scribble", False),
    ("controlnet-depth-sdxl-1.0.safetensors", "ControlNet Depth (3D)", False),
    ("ip-adapter-plus_sdxl_vit-h.safetensors", "IP-Adapter (4/8-Dir)", False),
    ("hunyuan3d-dit-v2_fp16.safetensors", "Hunyuan3D-2.0 (3D)", False),
)

_MODEL_SUBDIRS: tuple[str, ...] = (
    "checkpoints",
    "loras",
    "controlnet",
    "ipadapter",
    "clip_vision",
    "diffusion_models",
    "unet",
)


def _load_local_overrides() -> dict[str, str]:
    """Read machine-local overrides from pixelgen.local.json, returning {} on any error."""
    if not LOCAL_CONFIG_PATH.is_file():
        return {}
    try:
        raw = json.loads(LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
    except Exception:
        return {}


def _resolve_setting(
    env_keys: tuple[str, ...],
    local_keys: tuple[str, ...],
    default: str,
) -> str:
    """Resolve a setting: env var -> pixelgen.local.json -> built-in default."""
    for env_key in env_keys:
        val = os.environ.get(env_key)
        if val:
            return val
    overrides = _load_local_overrides()
    for local_key in local_keys:
        val = overrides.get(local_key)
        if val:
            return val
    return default


def save_local_config(updates: dict[str, str]) -> Path:
    """Merge allowed local config keys into pixelgen.local.json and write formatted JSON."""
    data = _load_local_overrides()
    for key in _ALLOWED_LOCAL_KEYS:
        if key not in updates:
            continue
        raw_val = updates[key]
        if raw_val is None:
            continue
        val = str(raw_val).strip()
        if val or key == "aseprite_exe":
            data[key] = val
    LOCAL_CONFIG_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return LOCAL_CONFIG_PATH


class PipelineConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    aseprite_exe: Path = Field(
        default_factory=lambda: Path(
            _resolve_setting(
                ("PIXELGEN_ASEPRITE_EXE", "PIXELGEN_ASEPRITE_BIN"),
                ("aseprite_exe", "aseprite_bin"),
                _DEFAULT_ASEPRITE_EXE,
            )
        ),
        validation_alias=AliasChoices("aseprite_exe", "aseprite_bin"),
    )
    comfy_dir: Path = Field(
        default_factory=lambda: Path(
            _resolve_setting(
                ("PIXELGEN_COMFY_DIR",),
                ("comfy_dir",),
                _DEFAULT_COMFY_DIR,
            )
        )
    )
    comfy_url: str = Field(
        default_factory=lambda: _resolve_setting(
            ("PIXELGEN_COMFY_URL",),
            ("comfy_url",),
            _DEFAULT_COMFY_URL,
        )
    )
    output_dir: Path = Field(
        default_factory=lambda: Path(
            _resolve_setting(
                ("PIXELGEN_OUTPUT_DIR",),
                ("output_dir",),
                str(PROJECT_ROOT / "output"),
            )
        )
    )

    @property
    def aseprite_bin(self) -> Path:
        """Backward-compatible alias for aseprite_exe."""
        return self.aseprite_exe

    @aseprite_bin.setter
    def aseprite_bin(self, value: Path) -> None:
        self.aseprite_exe = Path(value)

    def ensure_aseprite(self) -> Path:
        if not self.aseprite_exe.is_file():
            raise FileNotFoundError(
                f"Aseprite executable not found at: {self.aseprite_exe}. "
                "Set PIXELGEN_ASEPRITE_EXE or update PipelineConfig.aseprite_exe."
            )
        return self.aseprite_exe


def inspect_environment(config: PipelineConfig) -> dict[str, Any]:
    """Inspect local ComfyUI installation, Aseprite availability, and required/optional models."""
    models_root = config.comfy_dir / "models"
    found_files: set[str] = set()

    if models_root.is_dir():
        try:
            for entry in models_root.iterdir():
                if entry.is_file():
                    found_files.add(entry.name.lower())
        except OSError:
            pass
        for subdir_name in _MODEL_SUBDIRS:
            subdir = models_root / subdir_name
            if not subdir.is_dir():
                continue
            for _, _, filenames in os.walk(subdir):
                for fname in filenames:
                    found_files.add(fname.lower())

    models = [
        {
            "name": name,
            "category": category,
            "found": name.lower() in found_files,
            "required": required,
        }
        for name, category, required in _EXPECTED_MODELS
    ]

    return {
        "comfy_dir": str(config.comfy_dir),
        "comfy_dir_exists": config.comfy_dir.is_dir(),
        "comfy_url": config.comfy_url,
        "aseprite_exe": str(config.aseprite_exe),
        "aseprite_installed": config.aseprite_exe.is_file(),
        "output_dir": str(config.output_dir),
        "models": models,
    }
