"""Python wrapper for headless Aseprite CLI export via pack_spritesheet.lua."""

from __future__ import annotations

import subprocess
from pathlib import Path
from PIL import Image

from pixelgen.config import PipelineConfig
from pixelgen.models import ExportManifest, ExportResult, SpriteSpec

LUA_SCRIPT_PATH = Path(__file__).resolve().parent / "pack_spritesheet.lua"


def _build_preview_strip(
    frames: list[Image.Image], scale: int = 8, cols: int | None = None
) -> Image.Image:
    """Create a crisp nearest-neighbor upscaled preview strip or grid for visual inspection."""
    w, h = frames[0].size
    n = len(frames)
    grid_cols = cols if (cols and cols > 0) else n
    grid_rows = (n + grid_cols - 1) // grid_cols
    strip = Image.new("RGBA", (w * grid_cols, h * grid_rows), (0, 0, 0, 0))
    for i, frame in enumerate(frames):
        r, c = divmod(i, grid_cols)
        strip.paste(frame, (c * w, r * h))
    return strip.resize((strip.width * scale, strip.height * scale), Image.Resampling.NEAREST)


def export_to_aseprite(
    frames: list[Image.Image],
    palette_hex: list[str],
    spec: SpriteSpec,
    config: PipelineConfig | None = None,
    out_dir: Path | None = None,
    preview_scale: int = 8,
    preview_cols: int | None = None,
) -> ExportResult:
    """Write sanitized frames and invoke Aseprite headless CLI to build .aseprite + atlas."""
    cfg = config or PipelineConfig()
    aseprite_bin = cfg.ensure_aseprite()

    target_dir = (out_dir or (cfg.output_dir / spec.name)).resolve()
    frames_dir = target_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_paths: list[Path] = []
    for idx, img in enumerate(frames):
        fp = frames_dir / f"frame_{idx:02d}.png"
        img.save(fp, format="PNG")
        frame_paths.append(fp)

    aseprite_path = target_dir / f"{spec.name}.aseprite"
    sheet_png_path = target_dir / f"{spec.name}_sheet.png"
    atlas_json_path = target_dir / f"{spec.name}.json"
    manifest_path = target_dir / "manifest.json"

    manifest = ExportManifest(
        name=spec.name,
        width=spec.sanitizer.target_width,
        height=spec.sanitizer.target_height,
        frames=[str(p) for p in frame_paths],
        palette_hex=palette_hex,
        animations=spec.animations,
        output_aseprite=str(aseprite_path),
        output_sheet_png=str(sheet_png_path),
        output_atlas_json=str(atlas_json_path),
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    cmd = [
        str(aseprite_bin),
        "-b",
        "--script-param",
        f"manifest={manifest_path}",
        "--script",
        str(LUA_SCRIPT_PATH),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Aseprite CLI failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    for expected in (aseprite_path, sheet_png_path, atlas_json_path):
        if not expected.is_file():
            raise RuntimeError(f"Aseprite completed but did not produce expected file: {expected}")

    preview_path: Path | None = None
    if preview_scale > 1:
        preview_path = target_dir / f"{spec.name}_preview_{preview_scale}x.png"
        _build_preview_strip(frames, scale=preview_scale, cols=preview_cols).save(
            preview_path, format="PNG"
        )

    return ExportResult(
        aseprite_path=aseprite_path,
        sheet_png_path=sheet_png_path,
        atlas_json_path=atlas_json_path,
        preview_png_path=preview_path,
        frame_paths=frame_paths,
    )
