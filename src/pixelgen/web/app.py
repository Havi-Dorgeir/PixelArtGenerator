"""FastAPI backend for PixelGen Forge (local Aseprite-style pixel-art studio UI)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image

from pixelgen.comfy import ARCHETYPES, ComfyClient
from pixelgen.config import PALETTES_DIR, PRESETS_DIR, PipelineConfig
from pixelgen.models import BgRemoveMode, OutlineMode, PaletteMode, PaletteSpec
from pixelgen.presets import list_style_presets
from pixelgen.runner import AssetRecipe, PipelineRunner, RecipeMode
from pixelgen.sandbox import build_playable_sandbox_html

STATIC_DIR = Path(__file__).resolve().parent / "static"
AVAILABLE_ANIMATIONS = [
    "idle",
    "walk",
    "hit",
    "death",
    "flame",
    "fireflies",
    "sway",
    "float",
    "water",
]


@dataclass
class _JobState:
    job_id: str
    name: str
    mode: str
    status: str = "running"  # running | done | error
    logs: list[str] = field(default_factory=list)
    result_dir_rel: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None


class _LineCapture(io.TextIOBase):
    def __init__(self, target: list[str], lock: threading.Lock) -> None:
        self._target = target
        self._lock = lock
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            if line:
                with self._lock:
                    self._target.append(line)
                    if len(self._target) > 400:
                        del self._target[:100]
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            with self._lock:
                self._target.append(self._buf.strip())
            self._buf = ""


def _safe_under(root: Path, rel: str) -> Path:
    """Resolve `rel` strictly inside `root`, rejecting path traversal attempts."""
    root_res = root.resolve()
    candidate = (root_res / rel).resolve()
    try:
        candidate.relative_to(root_res)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Access outside output directory is forbidden") from exc
    return candidate


def _file_url(rel_dir: str, filename: str) -> str:
    rel_clean = rel_dir.replace("\\", "/").strip("/")
    return f"/api/files/{quote(rel_clean)}/{quote(filename)}"


def _scan_assets(output_dir: Path) -> list[dict[str, Any]]:
    """Scan output_dir for exported characters, props, and tilesets."""
    if not output_dir.is_dir():
        return []

    items: list[dict[str, Any]] = []
    seen_dirs: set[Path] = set()

    # 1. Tilesets (*_tileset.png)
    for ts_png in sorted(output_dir.rglob("*_tileset.png")):
        parent = ts_png.parent
        # Skip nested godot/unity export copies
        if parent.name in ("godot", "unity") or parent in seen_dirs:
            continue
        seen_dirs.add(parent)
        rel = parent.relative_to(output_dir).as_posix()
        name = ts_png.stem[:-8] if ts_png.stem.endswith("_tileset") else ts_png.stem
        ts_json = parent / f"{name}_tileset.json"
        meta = json.loads(ts_json.read_text(encoding="utf-8")) if ts_json.is_file() else {}
        tile_size = int(meta.get("tile_size", 32))
        palette_hex = meta.get("palette_hex", [])
        demo_png = parent / f"{name}_demo_map_3x.png"
        prev_png = parent / f"{name}_tileset_preview_4x.png"
        items.append(
            {
                "id": rel,
                "name": name,
                "kind": "tileset",
                "rel_dir": rel,
                "width": tile_size,
                "height": tile_size,
                "frames": len(meta.get("tiles", {})) or 16,
                "tags": [{"name": "tileset", "from": 0, "to": 0}],
                "palette_hex": palette_hex[:32],
                "has_sockets": False,
                "has_raw": (parent / "base_seamless_raw.png").is_file(),
                "sheet_url": _file_url(rel, ts_png.name),
                "preview_url": _file_url(rel, demo_png.name if demo_png.is_file() else (prev_png.name if prev_png.is_file() else ts_png.name)),
                "mtime": ts_png.stat().st_mtime,
            }
        )

    # 2. Spritesheets (*_sheet.png)
    for sheet_png in sorted(output_dir.rglob("*_sheet.png")):
        parent = sheet_png.parent
        if parent.name in ("godot", "unity") or parent in seen_dirs:
            continue
        seen_dirs.add(parent)
        rel = parent.relative_to(output_dir).as_posix()
        name = sheet_png.stem[:-6] if sheet_png.stem.endswith("_sheet") else sheet_png.stem
        atlas_json = parent / f"{name}.json"
        if not atlas_json.is_file():
            jsons = [p for p in sorted(parent.glob("*.json")) if p.name != "manifest.json" and not p.name.endswith("_sockets.json")]
            atlas_json = jsons[0] if jsons else None

        fw = fh = 0
        n_frames = 1
        tags: list[dict[str, Any]] = []
        has_sockets = False
        frame_rects: list[dict[str, int]] = []

        try:
            with Image.open(sheet_png) as im:
                sw, sh = im.size
        except Exception:
            continue

        if atlas_json and atlas_json.is_file():
            try:
                data = json.loads(atlas_json.read_text(encoding="utf-8"))
                raw_frames = data.get("frames", [])
                entries = list(raw_frames.values()) if isinstance(raw_frames, dict) else list(raw_frames)
                for e in entries:
                    r = e["frame"]
                    frame_rects.append(
                        {
                            "x": int(r["x"]),
                            "y": int(r["y"]),
                            "w": int(r["w"]),
                            "h": int(r["h"]),
                            "duration": int(e.get("duration", 150)),
                        }
                    )
                if frame_rects:
                    fw, fh = frame_rects[0]["w"], frame_rects[0]["h"]
                    n_frames = len(frame_rects)
                for ft in data.get("meta", {}).get("frameTags", []):
                    tags.append(
                        {
                            "name": str(ft["name"]),
                            "from": int(ft["from"]),
                            "to": int(ft["to"]),
                        }
                    )
                has_sockets = bool(data.get("sockets"))
            except Exception:
                pass

        if fw == 0 or fh == 0:
            fw = fh = sh
            n_frames = max(1, sw // max(1, fw))
            frame_rects = [{"x": i * fw, "y": 0, "w": fw, "h": fh, "duration": 150} for i in range(n_frames)]
        if not tags:
            tags = [{"name": "default", "from": 0, "to": n_frames - 1}]

        # Read palette from manifest.json if present (fast, avoids decoding PNG on every list call)
        palette_hex: list[str] = []
        manifest_p = parent / "manifest.json"
        if manifest_p.is_file():
            try:
                m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
                palette_hex = list(m_data.get("palette_hex", []))[:32]
            except Exception:
                pass

        tag_names = {t["name"].lower() for t in tags}
        is_prop = (
            "props" in rel.lower()
            or "weapon" in rel.lower()
            or bool(tag_names & {"static", "flame", "fireflies", "sway", "float", "water"})
            or (n_frames == 1 and fw <= 64)
        )
        kind = "prop" if is_prop else "character"

        raw_candidates = sorted(parent.glob("*_raw.png"))
        has_raw = bool(raw_candidates) or (parent / "views_raw" / "front_raw.png").is_file()

        items.append(
            {
                "id": rel,
                "name": name,
                "kind": kind,
                "rel_dir": rel,
                "width": fw,
                "height": fh,
                "frames": n_frames,
                "frame_rects": frame_rects,
                "tags": tags,
                "palette_hex": palette_hex,
                "has_sockets": has_sockets,
                "has_raw": has_raw,
                "sheet_url": _file_url(rel, sheet_png.name),
                "preview_url": _file_url(rel, sheet_png.name),
                "mtime": sheet_png.stat().st_mtime,
            }
        )

    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def create_app(config: PipelineConfig | None = None) -> FastAPI:
    """Create the FastAPI application bound to the given PipelineConfig."""
    cfg = config or PipelineConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    runner = PipelineRunner(cfg)

    app = FastAPI(title="PixelGen Forge", version="0.1.0")
    jobs: dict[str, _JobState] = {}
    jobs_lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/meta")
    def api_meta() -> dict[str, Any]:
        presets = list_style_presets()
        comfy_online = False
        try:
            with ComfyClient(cfg.comfy_url, timeout=2.0, max_retries=0) as c:
                comfy_online = c.health_check()
        except Exception:
            comfy_online = False

        return {
            "comfy_url": cfg.comfy_url,
            "comfy_online": comfy_online,
            "output_dir": str(cfg.output_dir),
            "styles": [
                {
                    "name": p.name,
                    "description": p.description,
                    "palette_mode": p.default_palette.mode.value,
                    "palette_base": p.default_palette.base,
                    "outline": p.default_outline.value,
                }
                for p in presets.values()
            ],
            "archetypes": [
                {
                    "name": a.name,
                    "description": a.description,
                    "default_size": a.default_size,
                    "grid": f"{a.grid_cols}x{a.grid_rows}",
                }
                for a in ARCHETYPES.values()
            ],
            "animations": AVAILABLE_ANIMATIONS,
            "outlines": [m.value for m in OutlineMode],
            "palette_modes": [m.value for m in PaletteMode],
            "palettes": sorted(p.stem for p in PALETTES_DIR.glob("*.hex")) if PALETTES_DIR.is_dir() else [],
        }

    @app.post("/api/comfy/free-vram")
    def api_free_vram() -> dict[str, Any]:
        with ComfyClient(cfg.comfy_url, timeout=5.0, max_retries=0) as c:
            ok = c.free_vram(unload_models=True)
        return {"ok": ok}

    @app.get("/api/assets")
    def api_assets() -> dict[str, Any]:
        assets = _scan_assets(cfg.output_dir)
        # Also list prop folders that contain *_sheet.png for Sandbox selector
        prop_dirs = sorted(
            {
                a["rel_dir"].rsplit("/", 1)[0]
                for a in assets
                if a["kind"] == "prop" and "/" in a["rel_dir"]
            }
        )
        return {"assets": assets, "prop_dirs": prop_dirs}

    @app.get("/api/files/{rel_dir:path}/{filename}")
    def api_serve_file(rel_dir: str, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        target_dir = _safe_under(cfg.output_dir, rel_dir)
        fpath = _safe_under(target_dir, filename)
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(fpath)

    @app.post("/api/generate")
    async def api_generate(
        name: str = Form(...),
        mode: str = Form("hero"),
        prompt: str = Form(""),
        style: str = Form("snes_topdown"),
        size: int = Form(64),
        seed: int = Form(42),
        outline: str = Form("black"),
        palette_mode: str = Form("auto"),
        palette_base: str = Form(""),
        max_colors: int = Form(24),
        animations: str = Form("walk"),
        archetype: str = Form("static_prop"),
        isolate_primary: bool = Form(True),
        denoise: float = Form(0.55),
        lock_shape: bool = Form(False),
        num_dirs: int = Form(4),
        use_3d: bool = Form(False),
        overlay_prompt: str = Form(""),
        tile_size: int = Form(32),
        character_rel: str = Form(""),
        weapon_rel: str = Form(""),
        combat: str = Form("none"),
        weapon_scale: float = Form(1.0),
        upload: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_") or f"asset_{int(time.time())}"
        recipe_mode = RecipeMode(mode)

        uploads_dir = cfg.output_dir / "_ui_uploads"
        uploaded_path: Path | None = None
        if upload is not None and upload.filename:
            uploads_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(upload.filename).suffix or ".png"
            uploaded_path = uploads_dir / f"{clean_name}_{uuid.uuid4().hex[:6]}{ext}"
            uploaded_path.write_bytes(await upload.read())

        pal_spec: PaletteSpec | None = None
        if palette_mode:
            pm = PaletteMode(palette_mode)
            base_val = palette_base.strip() or None
            if pm in (PaletteMode.STRICT, PaletteMode.EXPANDABLE) and not base_val:
                pm = PaletteMode.AUTO
            pal_spec = PaletteSpec(mode=pm, base=base_val, max_colors=max(2, min(256, max_colors)))

        anim_list = [a.strip() for a in animations.split(",") if a.strip()]
        input_path: Path | None = uploaded_path
        weapon_path: Path | None = None

        if recipe_mode == RecipeMode.EQUIP:
            if not character_rel or not weapon_rel:
                raise HTTPException(status_code=400, detail="Equip mode requires character_rel and weapon_rel")
            input_path = _safe_under(cfg.output_dir, character_rel)
            w_dir = _safe_under(cfg.output_dir, weapon_rel)
            w_sheets = sorted(w_dir.glob("*_sheet.png")) if w_dir.is_dir() else [w_dir]
            if not w_sheets or not w_sheets[0].is_file():
                raise HTTPException(status_code=404, detail="Weapon sheet PNG not found")
            weapon_path = w_sheets[0]

        recipe = AssetRecipe(
            name=clean_name,
            prompt=prompt.strip(),
            mode=recipe_mode,
            style=style,
            archetype=archetype,
            animations=anim_list or ["walk"],
            input_path=input_path,
            size=max(8, min(256, size)),
            seed=seed,
            outline=OutlineMode(outline) if outline else None,
            palette=pal_spec,
            isolate_primary=isolate_primary if recipe_mode in (RecipeMode.STATIC, RecipeMode.LOCAL_RIG) else None,
            denoise=denoise,
            lock_shape=lock_shape,
            num_dirs=num_dirs,
            use_3d=use_3d or (num_dirs == 8),
            overlay_prompt=overlay_prompt.strip() or None,
            tile_size=tile_size,
            weapon_path=weapon_path,
            weapon_scale=weapon_scale,
            combat=combat,
        )

        job_id = uuid.uuid4().hex[:10]
        state = _JobState(job_id=job_id, name=clean_name, mode=recipe_mode.value)
        with jobs_lock:
            jobs[job_id] = state

        def _worker() -> None:
            cap = _LineCapture(state.logs, jobs_lock)
            try:
                with jobs_lock:
                    state.logs.append(f"[FORGE] Starting '{clean_name}' (mode={recipe_mode.value}, style={style})...")
                with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(cap):
                    res = runner.run(recipe, auto_start_comfy=True)
                cap.flush()
                rel = res.sheet_png_path.parent.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
                with jobs_lock:
                    state.result_dir_rel = rel
                    state.status = "done"
                    state.finished_at = time.time()
                    state.logs.append(f"[DONE] Exported to output/{rel}")
            except Exception as exc:
                cap.flush()
                with jobs_lock:
                    state.status = "error"
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.finished_at = time.time()
                    state.logs.append(f"[ERROR] {state.error}")

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "name": clean_name}

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            st = jobs.get(job_id)
            if st is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return {
                "job_id": st.job_id,
                "name": st.name,
                "mode": st.mode,
                "status": st.status,
                "logs": list(st.logs),
                "result_dir_rel": st.result_dir_rel,
                "error": st.error,
                "elapsed_sec": round((st.finished_at or time.time()) - st.started_at, 1),
            }

    @app.post("/api/rerig")
    def api_rerig(
        rel_dir: str = Form(...),
        animation: str = Form(...),
        size: int = Form(0),
        isolate_primary: bool = Form(False),
    ) -> dict[str, Any]:
        """Instant 0-GPU procedural animation re-rig from an existing asset's raw or sheet PNG."""
        src_dir = _safe_under(cfg.output_dir, rel_dir)
        if not src_dir.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found")

        raws = sorted(src_dir.glob("*_raw.png"))
        if raws:
            in_png = raws[0]
            bg_mode = BgRemoveMode.REMBG
        else:
            sheets = sorted(src_dir.glob("*_sheet.png"))
            if not sheets:
                raise HTTPException(status_code=404, detail="No raw or sheet PNG found in asset folder")
            in_png = sheets[0]
            bg_mode = BgRemoveMode.NONE

        base_name = src_dir.name
        anim_clean = animation.strip().lower()
        out_name = f"{base_name}_{anim_clean}"
        target_size = size if size >= 8 else 48
        if size < 8:
            sheets = sorted(src_dir.glob("*_sheet.png"))
            if sheets:
                with Image.open(sheets[0]) as im:
                    target_size = max(16, min(160, im.height))

        recipe = AssetRecipe(
            name=out_name,
            mode=RecipeMode.LOCAL_RIG,
            input_path=in_png,
            animations=[anim_clean],
            size=target_size,
            bg_mode=bg_mode,
            isolate_primary=isolate_primary,
        )
        res = runner.run(recipe, out_dir=cfg.output_dir / out_name)
        rel = res.sheet_png_path.parent.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
        return {"ok": True, "rel_dir": rel, "name": out_name}

    @app.post("/api/export")
    def api_export(
        rel_dir: str = Form(...),
        engine: str = Form(...),
        ppu: int = Form(32),
        res_prefix: str = Form("res://"),
    ) -> dict[str, Any]:
        target_dir = _safe_under(cfg.output_dir, rel_dir)
        if not target_dir.exists():
            raise HTTPException(status_code=404, detail="Asset directory not found")
        outputs = runner.export_for_engine(
            target_dir,
            engine,
            ppu=ppu,
            res_prefix=res_prefix,
        )
        return {
            "ok": True,
            "engine": engine,
            "files": {k: str(v) for k, v in outputs.items()},
        }

    @app.post("/api/recolor")
    def api_recolor(
        rel_dir: str = Form(...),
        palette: str = Form(...),
        mode: str = Form("nearest"),
        dither: bool = Form(False),
    ) -> dict[str, Any]:
        """Instant 0-GPU palette swap for any asset in output/."""
        target_dir = _safe_under(cfg.output_dir, rel_dir)
        if not target_dir.exists():
            raise HTTPException(status_code=404, detail="Asset directory not found")
        out = runner.recolor_asset(target_dir, palette, mode=mode, dither=dither)
        new_rel = out["dir"].resolve().relative_to(cfg.output_dir.resolve()).as_posix()
        return {"ok": True, "rel_dir": new_rel, "name": out["dir"].name}

    @app.get("/api/sandbox", response_class=HTMLResponse)
    def api_sandbox(
        character: str = Query(...),
        tileset: str = Query(""),
        props: str = Query(""),
    ) -> HTMLResponse:
        char_dir = _safe_under(cfg.output_dir, character)
        if not char_dir.exists():
            raise HTTPException(status_code=404, detail="Character not found")
        ts_dir = _safe_under(cfg.output_dir, tileset) if tileset.strip() else None
        pr_dir = _safe_under(cfg.output_dir, props) if props.strip() else None

        tmp_html = cfg.output_dir / "_ui_sandbox_preview.html"
        build_playable_sandbox_html(char_dir, out_html=tmp_html, tileset_dir=ts_dir, props_dir=pr_dir)
        return HTMLResponse(tmp_html.read_text(encoding="utf-8"))

    @app.post("/api/open-folder")
    def api_open_folder(rel_dir: str = Form(...)) -> dict[str, Any]:
        target = _safe_under(cfg.output_dir, rel_dir)
        if not target.is_dir():
            raise HTTPException(status_code=404, detail="Folder not found")
        if hasattr(os, "startfile"):
            os.startfile(str(target))  # type: ignore[attr-defined]
            return {"ok": True, "path": str(target)}
        return {"ok": False, "path": str(target)}

    themes_dir = (PRESETS_DIR / "themes").resolve()
    _HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
    _ALLOWED_FX = {"none", "snow", "sparks", "stars", "petals"}

    def _validate_theme_payload(raw: dict[str, Any]) -> dict[str, Any]:
        tid = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(raw.get("id") or raw.get("name") or "custom").strip()).lower().strip("_")
        if not tid:
            raise HTTPException(status_code=400, detail="Theme must include a valid 'id' or 'name'")
        name = str(raw.get("name") or tid).strip()[:40]
        icon = str(raw.get("icon") or "🎨").strip()[:4]
        fx = str(raw.get("fx") or "none").strip().lower()
        if fx not in _ALLOWED_FX:
            fx = "none"
        raw_vars = raw.get("vars")
        if not isinstance(raw_vars, dict) or not raw_vars:
            raise HTTPException(status_code=400, detail="Theme JSON must include a non-empty 'vars' dict of CSS variables")
        clean_vars: dict[str, str] = {}
        for k, v in raw_vars.items():
            if not isinstance(k, str) or not k.startswith("--") or not isinstance(v, str) or not _HEX_RE.match(v.strip()):
                raise HTTPException(status_code=400, detail=f"Invalid CSS color variable '{k}': '{v}' (expected #RRGGBB)")
            clean_vars[k] = v.strip()
        fx_colors = [
            c.strip()
            for c in (raw.get("fx_colors") or [])
            if isinstance(c, str) and _HEX_RE.match(c.strip())
        ]
        return {"id": tid, "name": name, "icon": icon, "fx": fx, "fx_colors": fx_colors, "vars": clean_vars}

    @app.get("/api/themes")
    def api_list_themes() -> dict[str, Any]:
        custom_themes: list[dict[str, Any]] = []
        if themes_dir.is_dir():
            for tp in sorted(themes_dir.glob("*.json")):
                try:
                    data = json.loads(tp.read_text(encoding="utf-8"))
                    custom_themes.append(_validate_theme_payload(data))
                except Exception:
                    continue
        return {"themes": custom_themes}

    @app.post("/api/themes")
    async def api_upload_theme(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            payload = json.loads((await file.read()).decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON file: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Theme JSON root must be an object")
        theme = _validate_theme_payload(payload)
        themes_dir.mkdir(parents=True, exist_ok=True)
        save_path = themes_dir / f"{theme['id']}.json"
        save_path.write_text(json.dumps(theme, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "theme": theme}

    return app
