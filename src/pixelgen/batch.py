"""Thin declarative YAML batch runner delegating all execution to PipelineRunner."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field
import yaml

from pixelgen.comfy.launcher import ensure_comfy_running
from pixelgen.config import PipelineConfig
from pixelgen.models import ExportResult, PaletteSpec
from pixelgen.runner import AssetRecipe, PipelineRunner, RecipeMode


class BatchManifest(BaseModel):
    output_dir: Path | None = Field(default=None)
    default_style: str = Field(default="snes_topdown")
    default_palette: PaletteSpec | None = Field(default=None)
    assets: list[AssetRecipe] = Field(min_length=1)


def load_batch_manifest(path: Path) -> BatchManifest:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Batch manifest {path} must be a YAML mapping")
    return BatchManifest.model_validate(raw)


def _recipe_needs_comfy(recipe: AssetRecipe) -> bool:
    if recipe.mode in (RecipeMode.LOCAL_RIG, RecipeMode.EQUIP):
        return False
    if recipe.mode == RecipeMode.SIDESCROLLER and recipe.input_path is not None:
        return False
    return True


def run_batch(
    manifest_path: Path,
    config: PipelineConfig | None = None,
    skip_existing: bool = True,
    auto_start_comfy: bool = True,
    keep_comfy_alive: bool = True,
) -> list[ExportResult]:
    """Execute a full declarative YAML bestiary manifest via PipelineRunner."""
    cfg = config or PipelineConfig()
    manifest = load_batch_manifest(manifest_path)
    base_out = (manifest.output_dir or (cfg.output_dir / manifest_path.stem)).resolve()
    base_out.mkdir(parents=True, exist_ok=True)

    runner = PipelineRunner(cfg)
    results: list[ExportResult] = []
    needs_comfy = any(_recipe_needs_comfy(a) for a in manifest.assets)

    def _run_items(client=None) -> None:
        for idx, item in enumerate(manifest.assets, start=1):
            asset_dir = base_out / item.name
            expected_out = (
                asset_dir / f"{item.name}_tileset.png"
                if item.mode == RecipeMode.TILESET
                else asset_dir / f"{item.name}.aseprite"
            )
            if skip_existing and expected_out.is_file():
                print(f"[{idx}/{len(manifest.assets)}] SKIP existing: {item.name}")
                continue

            recipe = item.model_copy()
            if recipe.style == "snes_topdown" and manifest.default_style != "snes_topdown":
                recipe.style = manifest.default_style
            if recipe.palette is None and manifest.default_palette is not None:
                recipe.palette = manifest.default_palette

            print(
                f"[{idx}/{len(manifest.assets)}] Running '{recipe.name}' "
                f"(mode={recipe.mode.value}, style={recipe.style}, size={recipe.size})..."
            )
            res = runner.run(recipe, out_dir=asset_dir, client=client)
            results.append(res)
            print(f"   -> {res.aseprite_path}")

    if needs_comfy:
        with ensure_comfy_running(cfg, auto_start=auto_start_comfy, keep_alive=keep_comfy_alive) as client:
            _run_items(client=client)
    else:
        _run_items(client=None)

    return results
