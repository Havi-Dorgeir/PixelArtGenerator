"""FastAPI backend for PixelGen Forge (local Aseprite-style pixel-art studio UI)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
import numpy as np
from PIL import Image

from pixelgen.aseprite import export_to_aseprite
from pixelgen.batch import run_batch
from pixelgen.comfy import (
    ARCHETYPES,
    ComfyClient,
    build_sdxl_sideview_hero_workflow,
    ensure_comfy_running,
)
from pixelgen.config import PALETTES_DIR, PRESETS_DIR, PROJECT_ROOT, PipelineConfig
from pixelgen.models import (
    AnimationTag,
    BgRemoveMode,
    OutlineMode,
    PaletteMode,
    PaletteSpec,
    PivotMode,
    SanitizerConfig,
    SpriteSpec,
)
from pixelgen.presets import list_style_presets, load_style_preset
from pixelgen.runner import AssetRecipe, PipelineRunner, RecipeMode
from pixelgen.sandbox import build_playable_sandbox_html
from pixelgen.sanitizer import (
    SIDESCROLLER_ANIMS,
    VFX_PRESETS,
    build_sidescroller_suite,
    export_animated_gif,
    generate_normal_map_for_image,
    generate_parallax_layers,
    generate_vfx_frames,
    pack_master_atlas,
    sanitize_frames,
)
from pixelgen.sidescroller_sandbox import build_platformer_sandbox_html

STATIC_DIR = Path(__file__).resolve().parent / "static"
AVAILABLE_ANIMATIONS = [
    "idle",
    "walk",
    "attack",
    "hit",
    "death",
    "flame",
    "fireflies",
    "sway",
    "float",
    "water",
    "bounce",
    "pulse",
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


_BATCH_PROGRESS_RE = re.compile(r"\[(\d+)/(\d+)\]")


def _compute_job_progress(st: _JobState, elapsed_sec: float) -> tuple[str, int]:
    """Derive human-readable stage name and 0..100 progress percentage from job logs + elapsed time."""
    if st.status == "done":
        return "Completed", 100
    if st.status == "error":
        return "Error", 0

    stage = "Batch Queue" if st.mode == "batch" else "Initializing"
    pct = 10 if st.mode == "batch" else 5
    seen_stage = False

    for line in st.logs:
        low = line.lower()
        if st.mode == "batch":
            m = _BATCH_PROGRESS_RE.search(line)
            if m:
                idx, total = int(m.group(1)), max(1, int(m.group(2)))
                stage = f"Batch {idx}/{total}"
                pct = max(pct, min(95, 10 + int(((idx - 1) / total) * 85)))
                seen_stage = True

        if "[stage:export]" in low or "exporting aseprite" in low or "export_to_aseprite" in low:
            stage = "Exporting Aseprite"
            pct = max(pct, 95)
            seen_stage = True
        elif "[stage:animate]" in low or "rigging platformer suite" in low or "rigging animation" in low:
            stage = "Rigging Animations"
            pct = max(pct, 90)
            seen_stage = True
        elif "[stage:sanitize]" in low or "sanitizing " in low or "pixelsanitizer" in low or "healing seamless" in low:
            stage = "PixelSanitizer"
            pct = max(pct, 80)
            seen_stage = True
        elif (
            "[stage:gpu]" in low
            or "comfyui ready" in low
            or "building sdxl" in low
            or "generating '" in low
            or "running zero123" in low
            or "building 3d mesh" in low
        ):
            if st.mode != "batch":
                stage = "Generating on GPU"
            pct = max(pct, min(72, 20 + int(elapsed_sec * 1.4)))
            seen_stage = True
        elif "auto-starting" in low or "starting comfyui" in low:
            stage = "Starting ComfyUI"
            pct = max(pct, min(18, 10 + int(elapsed_sec * 0.4)))
            seen_stage = True

    if not seen_stage and st.mode != "batch" and elapsed_sec >= 1.0:
        if st.mode in ("local_rig", "equip"):
            stage = "PixelSanitizer"
            pct = min(85, 35 + int(elapsed_sec * 5))
        else:
            stage = "Generating on GPU"
            pct = min(72, 20 + int(elapsed_sec * 1.4))

    return stage, max(0, min(100, int(pct)))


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
        # Skip nested godot/unity/unreal export copies
        if parent.name in ("godot", "unity", "unreal") or parent in seen_dirs:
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
        ts_raw_candidates = sorted(parent.glob("*_raw.png"))
        ts_raw_url: str | None = None
        if ts_raw_candidates:
            ts_raw_url = _file_url(rel, ts_raw_candidates[0].name)
        elif (parent / "views_raw" / "front_raw.png").is_file():
            ts_raw_url = _file_url(rel + "/views_raw", "front_raw.png")
        ts_norm_candidates = sorted(parent.glob("*_normal.png"))
        ts_normal_url = _file_url(rel, ts_norm_candidates[0].name) if ts_norm_candidates else None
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
                "has_raw": ts_raw_url is not None,
                "raw_url": ts_raw_url,
                "normal_url": ts_normal_url,
                "sheet_url": _file_url(rel, ts_png.name),
                "preview_url": _file_url(rel, demo_png.name if demo_png.is_file() else (prev_png.name if prev_png.is_file() else ts_png.name)),
                "mtime": ts_png.stat().st_mtime,
            }
        )

    # 2. Spritesheets (*_sheet.png)
    for sheet_png in sorted(output_dir.rglob("*_sheet.png")):
        parent = sheet_png.parent
        if parent.name in ("godot", "unity", "unreal") or parent in seen_dirs:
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
        raw_url: str | None = None
        if raw_candidates:
            raw_url = _file_url(rel, raw_candidates[0].name)
        elif (parent / "views_raw" / "front_raw.png").is_file():
            raw_url = _file_url(rel + "/views_raw", "front_raw.png")
        has_raw = raw_url is not None

        norm_candidates = sorted(parent.glob("*_normal.png"))
        normal_url = _file_url(rel, norm_candidates[0].name) if norm_candidates else None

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
                "raw_url": raw_url,
                "normal_url": normal_url,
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

    @app.get("/favicon.png")
    def favicon_png() -> FileResponse:
        fav = STATIC_DIR / "favicon.png"
        if not fav.is_file():
            raise HTTPException(status_code=404, detail="Favicon not found")
        return FileResponse(fav, media_type="image/png")

    @app.get("/favicon.ico")
    def favicon_ico() -> FileResponse:
        from pixelgen.config import ASSETS_DIR

        ico = ASSETS_DIR / "icon" / "pixelgen_forge.ico"
        if ico.is_file():
            return FileResponse(ico, media_type="image/x-icon")
        fav = STATIC_DIR / "favicon.png"
        if fav.is_file():
            return FileResponse(fav, media_type="image/png")
        raise HTTPException(status_code=404, detail="Favicon not found")

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        comfy_online = False
        try:
            with ComfyClient(cfg.comfy_url, timeout=1.5, max_retries=0) as c:
                comfy_online = c.health_check()
        except Exception:
            comfy_online = False
        return {"ok": True, "comfy_online": comfy_online}

    def _fallback_inspect_environment(c: PipelineConfig) -> dict[str, Any]:
        ase_path = getattr(c, "aseprite_exe", None) or getattr(c, "aseprite_bin", Path(""))
        ase_str = "" if str(ase_path) in ("", ".") else str(ase_path)
        ase_ok = bool(ase_str) and Path(ase_str).is_file()
        return {
            "comfy_dir": str(c.comfy_dir),
            "comfy_dir_ok": c.comfy_dir.is_dir(),
            "comfy_url": c.comfy_url,
            "aseprite_exe": ase_str,
            "aseprite_bin": ase_str,
            "aseprite_ok": ase_ok,
            "output_dir": str(c.output_dir),
            "models": [],
        }

    def _inspect_setup_env() -> dict[str, Any]:
        try:
            from pixelgen.config import inspect_environment  # type: ignore[attr-defined]

            env = dict(inspect_environment(cfg))
        except Exception:
            env = _fallback_inspect_environment(cfg)

        comfy_online = False
        try:
            with ComfyClient(cfg.comfy_url, timeout=1.5, max_retries=0) as c:
                comfy_online = c.health_check()
        except Exception:
            comfy_online = False
        env["comfy_online"] = comfy_online
        return env

    @app.get("/api/setup")
    def api_get_setup() -> dict[str, Any]:
        return _inspect_setup_env()

    @app.post("/api/setup")
    def api_post_setup(
        comfy_dir: str = Form(""),
        comfy_url: str = Form(""),
        aseprite_exe: str = Form(""),
    ) -> dict[str, Any]:
        comfy_dir_clean = comfy_dir.strip()
        comfy_url_clean = comfy_url.strip()
        aseprite_clean = aseprite_exe.strip()

        try:
            from pixelgen.config import save_local_config  # type: ignore[attr-defined]

            save_local_config(
                {
                    "comfy_dir": comfy_dir_clean,
                    "comfy_url": comfy_url_clean,
                    "aseprite_exe": aseprite_clean,
                }
            )
        except Exception:
            pass

        if comfy_dir_clean:
            cfg.comfy_dir = Path(comfy_dir_clean)
        if comfy_url_clean:
            cfg.comfy_url = comfy_url_clean
        if hasattr(cfg, "aseprite_exe"):
            setattr(cfg, "aseprite_exe", Path(aseprite_clean))
        if hasattr(cfg, "aseprite_bin"):
            cfg.aseprite_bin = Path(aseprite_clean)

        return {"ok": True, "env": _inspect_setup_env()}

    dl_lock = threading.Lock()
    dl_state: dict[str, Any] = {
        "status": "idle",  # idle | running | done | error | cancelled
        "current_model": "",
        "done_count": 0,
        "total_count": 0,
        "bytes_done": 0,
        "bytes_total": 0,
        "percent": 0.0,
        "speed_mb_s": 0.0,
        "error": "",
        "cancelled": False,
    }

    @app.post("/api/setup/autodetect")
    def api_setup_autodetect() -> dict[str, Any]:
        from pixelgen.config import auto_detect_comfy_dir, save_local_config

        detected = auto_detect_comfy_dir()
        if detected is not None:
            cfg.comfy_dir = detected
            save_local_config({"comfy_dir": str(detected)})
            return {"found": True, "comfy_dir": str(detected), "env": _inspect_setup_env()}
        return {"found": False, "comfy_dir": "", "env": _inspect_setup_env()}

    @app.get("/api/setup/download-status")
    def api_setup_download_status() -> dict[str, Any]:
        with dl_lock:
            return dict(dl_state)

    @app.post("/api/setup/download-cancel")
    def api_setup_download_cancel() -> dict[str, Any]:
        with dl_lock:
            if dl_state["status"] == "running":
                dl_state["cancelled"] = True
            return dict(dl_state)

    @app.post("/api/setup/download-models")
    def api_setup_download_models(target: str = Form("required")) -> dict[str, Any]:
        import httpx
        from pixelgen.config import MODEL_REGISTRY, resolve_comfy_paths

        _, _, effective_comfy = resolve_comfy_paths(cfg.comfy_dir)
        if not effective_comfy.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"ComfyUI folder does not exist: {effective_comfy}. Install ComfyUI Portable and save its folder path first.",
            )

        env = _inspect_setup_env()
        found_map = {m["name"].lower(): bool(m.get("found")) for m in env.get("models", [])}

        target_clean = target.strip().lower()
        queue_items: list[dict[str, Any]] = []
        for m in MODEL_REGISTRY:
            if found_map.get(m["name"].lower()):
                continue
            if target_clean == "required" and m["required"]:
                queue_items.append(m)
            elif target_clean == "all":
                queue_items.append(m)
            elif target_clean == m["name"].lower():
                queue_items.append(m)

        if not queue_items:
            return {"ok": True, "started": False, "message": "Selected model(s) are already installed!", "status": dict(dl_state)}

        with dl_lock:
            if dl_state["status"] == "running":
                raise HTTPException(status_code=409, detail="A model download is already in progress.")
            dl_state.update(
                {
                    "status": "running",
                    "current_model": queue_items[0]["name"],
                    "done_count": 0,
                    "total_count": len(queue_items),
                    "bytes_done": 0,
                    "bytes_total": 0,
                    "percent": 0.0,
                    "speed_mb_s": 0.0,
                    "error": "",
                    "cancelled": False,
                }
            )

        def _dl_worker() -> None:
            models_root = effective_comfy / "models"
            try:
                with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as http:
                    for idx, item in enumerate(queue_items):
                        with dl_lock:
                            if dl_state["cancelled"]:
                                dl_state["status"] = "cancelled"
                                return
                            dl_state["current_model"] = item["name"]
                            dl_state["done_count"] = idx
                            dl_state["bytes_done"] = 0
                            dl_state["bytes_total"] = 0
                            dl_state["percent"] = 0.0

                        dest_dir = models_root / item["subdir"]
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        dest_path = dest_dir / item["name"]
                        part_path = dest_dir / f"{item['name']}.part"

                        t0 = time.monotonic()
                        got = 0
                        with http.stream("GET", item["url"]) as resp:
                            resp.raise_for_status()
                            total = int(resp.headers.get("content-length") or 0)
                            with dl_lock:
                                dl_state["bytes_total"] = total
                            with part_path.open("wb") as fh:
                                for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                                    with dl_lock:
                                        if dl_state["cancelled"]:
                                            dl_state["status"] = "cancelled"
                                            break
                                    if not chunk:
                                        continue
                                    fh.write(chunk)
                                    got += len(chunk)
                                    dt = max(0.05, time.monotonic() - t0)
                                    pct = (got * 100.0 / total) if total > 0 else 0.0
                                    with dl_lock:
                                        dl_state["bytes_done"] = got
                                        dl_state["percent"] = round(pct, 1)
                                        dl_state["speed_mb_s"] = round((got / (1024 * 1024)) / dt, 2)
                        with dl_lock:
                            if dl_state["cancelled"]:
                                try:
                                    part_path.unlink(missing_ok=True)
                                except OSError:
                                    pass
                                dl_state["status"] = "cancelled"
                                return
                        part_path.replace(dest_path)

                with dl_lock:
                    dl_state["done_count"] = len(queue_items)
                    dl_state["percent"] = 100.0
                    dl_state["status"] = "done"
            except Exception as exc:
                with dl_lock:
                    dl_state["status"] = "error"
                    dl_state["error"] = f"{type(exc).__name__}: {exc}"

        threading.Thread(target=_dl_worker, daemon=True).start()
        return {"ok": True, "started": True, "queued": [m["name"] for m in queue_items]}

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
            "sidescroller_animations": list(SIDESCROLLER_ANIMS),
            "vfx_presets": list(VFX_PRESETS),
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
        # Scan parallax folders containing layer_0_sky.png (skipping engine export copies)
        parallax_dirs = (
            sorted(
                {
                    p.parent.relative_to(cfg.output_dir).as_posix()
                    for p in cfg.output_dir.rglob("layer_0_sky.png")
                    if p.parent.name not in ("godot", "unity", "unreal")
                }
            )
            if cfg.output_dir.is_dir()
            else []
        )
        return {"assets": assets, "prop_dirs": prop_dirs, "parallax_dirs": parallax_dirs}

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

    @app.post("/api/sidescroller")
    async def api_sidescroller(
        name: str = Form(...),
        prompt: str = Form(""),
        style: str = Form("sidescroller_gothic"),
        size: int = Form(64),
        seed: int = Form(42),
        outline: str = Form("black"),
        palette_mode: str = Form("auto"),
        max_colors: int = Form(24),
        animations: str = Form("idle,run,jump,fall,crouch,attack,hit,death"),
        upload: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_") or f"sidescroller_{int(time.time())}"
        clamped_size = max(16, min(256, size))
        anim_list = [a.strip().lower() for a in animations.split(",") if a.strip()] or list(SIDESCROLLER_ANIMS)

        uploads_dir = cfg.output_dir / "_ui_uploads"
        uploaded_path: Path | None = None
        if upload is not None and upload.filename:
            uploads_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(upload.filename).suffix or ".png"
            uploaded_path = uploads_dir / f"{clean_name}_{uuid.uuid4().hex[:6]}{ext}"
            uploaded_path.write_bytes(await upload.read())

        outline_mode = OutlineMode(outline) if outline else OutlineMode.BLACK
        pm = PaletteMode(palette_mode) if palette_mode else PaletteMode.AUTO

        job_id = uuid.uuid4().hex[:10]
        state = _JobState(job_id=job_id, name=clean_name, mode="sidescroller")
        with jobs_lock:
            jobs[job_id] = state

        def _side_worker() -> None:
            cap = _LineCapture(state.logs, jobs_lock)
            try:
                with jobs_lock:
                    src_label = "local PNG (0-GPU)" if uploaded_path else f"ComfyUI (style={style}, seed={seed})"
                    state.logs.append(f"[SIDESCROLLER] Starting '{clean_name}' via {src_label}...")

                with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(cap):
                    target_dir = (cfg.output_dir / clean_name).resolve()
                    target_dir.mkdir(parents=True, exist_ok=True)

                    style_preset = None
                    try:
                        style_preset = load_style_preset(style)
                    except FileNotFoundError:
                        style_preset = None

                    eff_pm = pm
                    base_pal = style_preset.default_palette.base if style_preset else None
                    if eff_pm in (PaletteMode.STRICT, PaletteMode.EXPANDABLE) and not base_pal:
                        eff_pm = PaletteMode.AUTO
                    pal_spec = PaletteSpec(
                        mode=eff_pm,
                        base=base_pal if eff_pm in (PaletteMode.STRICT, PaletteMode.EXPANDABLE) else None,
                        max_colors=max(2, min(256, max_colors)),
                    )

                    if uploaded_path is not None:
                        print(f"Loading local side-view sprite: {uploaded_path.name}")
                        with Image.open(uploaded_path) as im:
                            raw_img = im.convert("RGBA")
                        raw_arr = np.asarray(raw_img, dtype=np.uint8)
                        transparent_ratio = float(np.mean(raw_arr[..., 3] < 128))
                        bg_mode = BgRemoveMode.NONE if transparent_ratio > 0.05 else BgRemoveMode.REMBG
                    else:
                        print(f"[STAGE:GPU] Building SDXL side-view hero workflow (style={style}, seed={seed})...")
                        wf = build_sdxl_sideview_hero_workflow(
                            prompt=prompt.strip() or clean_name,
                            style_preset=style_preset,
                            style_name=style,
                            seed=seed,
                            filename_prefix=f"pixelgen_{clean_name}",
                        )
                        with ensure_comfy_running(cfg, auto_start=True) as client:
                            raw_img = client.run_workflow(wf)[0].convert("RGBA")
                        raw_arr = np.asarray(raw_img, dtype=np.uint8)
                        bg_mode = BgRemoveMode.REMBG

                    raw_img.save(target_dir / f"{clean_name}_raw.png", format="PNG")

                    print(f"[STAGE:SANITIZE] Sanitizing side-view hero to {clamped_size}x{clamped_size} (outline={outline_mode.value})...")
                    san_cfg = SanitizerConfig(
                        target_width=clamped_size,
                        target_height=clamped_size,
                        palette=pal_spec,
                        bg_mode=bg_mode,
                        outline=outline_mode,
                        pivot=PivotMode.BOTTOM_CENTER,
                        isolate_primary_object=(bg_mode == BgRemoveMode.REMBG),
                    )
                    clean_frames, pal_hex = sanitize_frames([raw_arr], san_cfg)
                    base_sprite = clean_frames[0]
                    pal_rgb = (
                        np.array(
                            [[int(h.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)] for h in pal_hex],
                            dtype=np.uint8,
                        )
                        if pal_hex
                        else None
                    )

                    print(f"[STAGE:ANIMATE] Rigging platformer suite: {', '.join(anim_list)}...")
                    suite_frames, tags = build_sidescroller_suite(
                        base_sprite,
                        animations=anim_list,
                        palette_rgb=pal_rgb,
                    )

                    print(f"[STAGE:EXPORT] Exporting {len(suite_frames)} frames ({len(tags)} tags) to Aseprite...")
                    grid_cols = min(8, max(1, len(suite_frames)))
                    grid_rows = max(1, (len(suite_frames) + grid_cols - 1) // grid_cols)
                    spec = SpriteSpec(
                        name=clean_name,
                        frame_count=len(suite_frames),
                        grid_cols=grid_cols,
                        grid_rows=grid_rows,
                        animations=tags,
                        sanitizer=san_cfg,
                    )
                    res = export_to_aseprite(
                        suite_frames,
                        pal_hex,
                        spec,
                        cfg,
                        out_dir=target_dir,
                    )

                cap.flush()
                rel = res.sheet_png_path.parent.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
                with jobs_lock:
                    state.result_dir_rel = rel
                    state.status = "done"
                    state.finished_at = time.time()
                    state.logs.append(f"[DONE] Exported {len(suite_frames)} frames ({len(tags)} tags) to output/{rel}")
            except Exception as exc:
                cap.flush()
                with jobs_lock:
                    state.status = "error"
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.finished_at = time.time()
                    state.logs.append(f"[ERROR] {state.error}")

        threading.Thread(target=_side_worker, daemon=True).start()
        return {"job_id": job_id, "name": clean_name}

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            st = jobs.get(job_id)
            if st is None:
                raise HTTPException(status_code=404, detail="Job not found")
            elapsed_sec = round((st.finished_at or time.time()) - st.started_at, 1)
            stage, progress_pct = _compute_job_progress(st, elapsed_sec)
            return {
                "job_id": st.job_id,
                "name": st.name,
                "mode": st.mode,
                "status": st.status,
                "stage": stage,
                "progress_pct": progress_pct,
                "logs": list(st.logs),
                "result_dir_rel": st.result_dir_rel,
                "error": st.error,
                "elapsed_sec": elapsed_sec,
            }

    @app.post("/api/rerig")
    def api_rerig(
        rel_dir: str = Form(...),
        animation: str = Form(...),
        size: int = Form(0),
        isolate_primary: bool = Form(True),
    ) -> dict[str, Any]:
        """Instant 0-GPU procedural animation re-rig from an existing asset's raw or frame-0 sheet PNG."""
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
            # Crop strictly Frame 0 from multi-frame horizontal strips so we never shrink all frames into 1!
            with Image.open(sheets[0]) as sh_im:
                sw, sh = sh_im.size
                if sw > sh:
                    fw = sh
                    f0_path = src_dir / "_rerig_frame0.png"
                    sh_im.crop((0, 0, fw, sh)).save(f0_path, format="PNG")
                    in_png = f0_path
                else:
                    in_png = sheets[0]
            bg_mode = BgRemoveMode.NONE

        base_name = src_dir.name
        anim_clean = animation.strip().lower()
        out_name = f"{base_name}_{anim_clean}"
        target_size = size if size >= 8 else 64
        if size < 8:
            sheets = sorted(src_dir.glob("*_sheet.png"))
            if sheets:
                with Image.open(sheets[0]) as im:
                    target_size = max(32, min(160, im.height))

        recipe = AssetRecipe(
            name=out_name,
            mode=RecipeMode.LOCAL_RIG,
            input_path=in_png,
            animations=[anim_clean],
            size=target_size,
            bg_mode=bg_mode,
            isolate_primary=isolate_primary if bg_mode == BgRemoveMode.REMBG else False,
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

    @app.get("/api/platformer-sandbox", response_class=HTMLResponse)
    def api_platformer_sandbox(
        character: str = Query(...),
        parallax: str = Query(""),
    ) -> HTMLResponse:
        char_dir = _safe_under(cfg.output_dir, character)
        if not char_dir.exists():
            raise HTTPException(status_code=404, detail="Character not found")
        par_dir = _safe_under(cfg.output_dir, parallax) if parallax.strip() else None

        tmp_html = cfg.output_dir / "_ui_platformer_sandbox.html"
        build_platformer_sandbox_html(char_dir, out_html=tmp_html, parallax_dir=par_dir)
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

    @app.post("/api/assets/rename")
    def api_rename_asset(
        rel_dir: str = Form(...),
        new_name: str = Form(...),
    ) -> dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", new_name.strip()).strip("_")
        if not clean_name:
            raise HTTPException(status_code=400, detail="Invalid new name")
        src_dir = _safe_under(cfg.output_dir, rel_dir)
        if not src_dir.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found")
        if src_dir == cfg.output_dir.resolve():
            raise HTTPException(status_code=400, detail="Cannot rename root output directory")

        dst_dir = src_dir.parent / clean_name
        if dst_dir == src_dir:
            return {
                "ok": True,
                "rel_dir": dst_dir.relative_to(cfg.output_dir.resolve()).as_posix(),
                "name": clean_name,
            }
        if dst_dir.exists():
            raise HTTPException(status_code=409, detail=f"Target '{clean_name}' already exists")

        old_name = src_dir.name
        src_dir.rename(dst_dir)

        suffixes = [
            "_sheet.png",
            ".json",
            "_tileset.png",
            "_tileset.json",
            "_normal.png",
            ".aseprite",
        ]
        for suf in suffixes:
            old_f = dst_dir / f"{old_name}{suf}"
            new_f = dst_dir / f"{clean_name}{suf}"
            if old_f.is_file() and not new_f.exists():
                old_f.rename(new_f)

        return {
            "ok": True,
            "rel_dir": dst_dir.relative_to(cfg.output_dir.resolve()).as_posix(),
            "name": clean_name,
        }

    @app.delete("/api/assets")
    def api_delete_asset(rel_dir: str = Query(...)) -> dict[str, Any]:
        target = _safe_under(cfg.output_dir, rel_dir)
        if target == cfg.output_dir.resolve() or not target.is_dir():
            raise HTTPException(status_code=400, detail="Invalid asset directory")
        shutil.rmtree(target)
        return {"ok": True}

    @app.get("/api/assets/{rel_dir:path}/download-zip")
    def api_download_zip(rel_dir: str) -> StreamingResponse:
        target = _safe_under(cfg.output_dir, rel_dir)
        if not target.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(target.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(target).as_posix())
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{target.name}.zip"'},
        )

    @app.get("/api/assets/{rel_dir:path}/gif")
    def api_download_gif(
        rel_dir: str,
        tag: str = Query(""),
        scale: int = Query(6),
        bg: str = Query("#181620"),
    ) -> FileResponse:
        target = _safe_under(cfg.output_dir, rel_dir)
        if not target.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found")
        try:
            gif_path = export_animated_gif(
                target,
                tag_name=tag.strip() or None,
                scale=max(1, min(10, scale)),
                bg_hex=bg.strip() or None,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(gif_path, media_type="image/gif", filename=gif_path.name)

    @app.post("/api/vfx")
    def api_vfx(
        name: str = Form(...),
        effect: str = Form("explosion"),
        size: int = Form(48),
        frames: int = Form(8),
        palette: str = Form("vampire_32"),
        seed: int = Form(42),
    ) -> dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_") or f"vfx_{int(time.time())}"
        clamped_size = max(16, min(128, size))
        clamped_frames = max(4, min(16, frames))
        try:
            vfx_frames, pal_hex, dur_ms = generate_vfx_frames(
                effect,
                size=clamped_size,
                n_frames=clamped_frames,
                palette_name=palette,
                seed=seed,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        spec = SpriteSpec(
            name=clean_name,
            frame_count=len(vfx_frames),
            grid_cols=len(vfx_frames),
            grid_rows=1,
            animations=[
                AnimationTag(
                    name=effect.strip().lower(),
                    from_frame=0,
                    to_frame=len(vfx_frames) - 1,
                    duration_ms=dur_ms,
                )
            ],
            sanitizer=SanitizerConfig(
                target_width=clamped_size,
                target_height=clamped_size,
                palette_name=palette,
            ),
        )
        res = export_to_aseprite(
            vfx_frames,
            pal_hex,
            spec,
            cfg,
            out_dir=cfg.output_dir / clean_name,
        )
        rel = res.sheet_png_path.parent.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
        return {"ok": True, "rel_dir": rel, "name": clean_name}

    @app.post("/api/parallax")
    def api_parallax(
        name: str = Form(...),
        palette: str = Form("gothic_night_16"),
        width: int = Form(256),
        height: int = Form(128),
        seed: int = Form(42),
    ) -> dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_") or f"parallax_{int(time.time())}"
        clamped_w = max(64, min(512, width))
        clamped_h = max(64, min(256, height))
        try:
            layers, pal_hex = generate_parallax_layers(
                palette_name=palette,
                width=clamped_w,
                height=clamped_h,
                seed=seed,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        out_dir = cfg.output_dir / clean_name
        out_dir.mkdir(parents=True, exist_ok=True)
        layer_keys = ("layer_0_sky", "layer_1_mountains", "layer_2_forest", "layer_3_foreground")
        for key in layer_keys:
            layers[key].save(out_dir / f"{key}.png", format="PNG")
        layers["preview"].save(out_dir / "parallax_preview.png", format="PNG")

        meta_doc = {
            "name": clean_name,
            "palette": palette,
            "width": clamped_w,
            "height": clamped_h,
            "seed": seed,
            "palette_hex": pal_hex,
            "layers": [
                {"name": key, "file": f"{key}.png", "speed": speed}
                for key, speed in zip(layer_keys, (0.15, 0.35, 0.7, 1.2))
            ],
            "preview": "parallax_preview.png",
        }
        (out_dir / "parallax.json").write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")

        rel = out_dir.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
        return {
            "ok": True,
            "rel_dir": rel,
            "name": clean_name,
            "layers": {k: _file_url(rel, f"{k}.png") for k in layer_keys},
            "preview_url": _file_url(rel, "parallax_preview.png"),
        }

    @app.post("/api/pack-atlas")
    def api_pack_atlas(
        rel_dirs: str = Form(...),
        name: str = Form("master_atlas"),
    ) -> dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_") or "master_atlas"
        raw_rels = [r.strip() for r in rel_dirs.split(",") if r.strip()]
        if not raw_rels:
            raise HTTPException(status_code=400, detail="No asset directories provided")
        dirs = [_safe_under(cfg.output_dir, r) for r in raw_rels]
        out_dir = cfg.output_dir / clean_name
        try:
            pack_master_atlas(dirs, out_dir, name=clean_name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rel = out_dir.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
        return {
            "ok": True,
            "rel_dir": rel,
            "atlas_url": _file_url(rel, f"{clean_name}.png"),
            "json_url": _file_url(rel, f"{clean_name}.json"),
        }

    @app.get("/api/manifests")
    def api_manifests() -> dict[str, Any]:
        manifests: list[dict[str, str]] = []
        if PROJECT_ROOT.is_dir():
            for p in sorted(PROJECT_ROOT.glob("*.yaml")):
                if not p.is_file():
                    continue
                try:
                    manifests.append({"name": p.name, "content": p.read_text(encoding="utf-8")})
                except Exception:
                    continue
        return {"manifests": manifests}

    @app.post("/api/batch")
    def api_batch(
        yaml_content: str = Form(...),
        overwrite: bool = Form(False),
    ) -> dict[str, Any]:
        if not yaml_content.strip():
            raise HTTPException(status_code=400, detail="YAML manifest content cannot be empty")
        manifest_path = cfg.output_dir / f"_ui_batch_{uuid.uuid4().hex[:6]}.yaml"
        manifest_path.write_text(yaml_content, encoding="utf-8")

        job_id = uuid.uuid4().hex[:10]
        state = _JobState(job_id=job_id, name=manifest_path.stem, mode="batch")
        with jobs_lock:
            jobs[job_id] = state

        def _batch_worker() -> None:
            cap = _LineCapture(state.logs, jobs_lock)
            try:
                with jobs_lock:
                    state.logs.append(f"[BATCH] Starting queue ({manifest_path.name}, overwrite={overwrite})...")
                with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(cap):
                    results = run_batch(
                        manifest_path,
                        config=cfg,
                        skip_existing=not overwrite,
                        auto_start_comfy=True,
                        keep_comfy_alive=True,
                    )
                cap.flush()
                last_rel: str | None = None
                if results:
                    try:
                        last_rel = results[-1].sheet_png_path.parent.resolve().relative_to(cfg.output_dir.resolve()).as_posix()
                    except Exception:
                        last_rel = None
                with jobs_lock:
                    state.result_dir_rel = last_rel
                    state.status = "done"
                    state.finished_at = time.time()
                    state.logs.append(f"[DONE] Batch finished ({len(results)} asset(s) processed).")
            except Exception as exc:
                cap.flush()
                with jobs_lock:
                    state.status = "error"
                    state.error = f"{type(exc).__name__}: {exc}"
                    state.finished_at = time.time()
                    state.logs.append(f"[ERROR] {state.error}")

        threading.Thread(target=_batch_worker, daemon=True).start()
        return {"job_id": job_id}

    @app.post("/api/normal-map")
    def api_normal_map(
        rel_dir: str = Form(...),
        strength: float = Form(1.6),
        bevel_radius: float = Form(4.0),
    ) -> dict[str, Any]:
        target_dir = _safe_under(cfg.output_dir, rel_dir)
        if not target_dir.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found")

        sheets = sorted(target_dir.glob("*_sheet.png"))
        tilesets = sorted(target_dir.glob("*_tileset.png"))
        src_png = sheets[0] if sheets else (tilesets[0] if tilesets else None)
        if src_png is None:
            raise HTTPException(status_code=404, detail="No *_sheet.png or *_tileset.png found")

        stem = src_png.stem
        if stem.endswith("_sheet"):
            base_name = stem[:-6]
        elif stem.endswith("_tileset"):
            base_name = stem[:-8]
        else:
            base_name = stem

        with Image.open(src_png) as im:
            rgba = im.convert("RGBA")
        norm_img = generate_normal_map_for_image(rgba, strength=strength, bevel_radius=bevel_radius)
        norm_path = target_dir / f"{base_name}_normal.png"
        norm_img.save(norm_path)
        return {
            "ok": True,
            "normal_url": _file_url(rel_dir, norm_path.name),
            "path": str(norm_path),
        }

    @app.post("/api/assets/save-frame")
    async def api_save_frame(
        rel_dir: str = Form(...),
        frame_index: int = Form(0),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        target_dir = _safe_under(cfg.output_dir, rel_dir)
        if not target_dir.is_dir():
            raise HTTPException(status_code=404, detail="Asset folder not found")

        sheets = sorted(target_dir.glob("*_sheet.png"))
        if not sheets:
            raise HTTPException(status_code=404, detail="No *_sheet.png found in asset folder")
        sheet_png = sheets[0]
        name = sheet_png.stem[:-6] if sheet_png.stem.endswith("_sheet") else sheet_png.stem

        with Image.open(sheet_png) as im:
            sheet = im.convert("RGBA")
        sw, sh = sheet.size

        atlas_json = target_dir / f"{name}.json"
        if not atlas_json.is_file():
            jsons = [
                p for p in sorted(target_dir.glob("*.json"))
                if p.name != "manifest.json" and not p.name.endswith("_sockets.json")
            ]
            atlas_json = jsons[0] if jsons else None

        rx, ry, rw, rh = frame_index * sh, 0, sh, sh
        if atlas_json and atlas_json.is_file():
            try:
                data = json.loads(atlas_json.read_text(encoding="utf-8"))
                raw_frames = data.get("frames", [])
                entries = list(raw_frames.values()) if isinstance(raw_frames, dict) else list(raw_frames)
                if 0 <= frame_index < len(entries):
                    r = entries[frame_index]["frame"]
                    rx, ry, rw, rh = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
            except Exception:
                pass

        raw_bytes = await file.read()
        try:
            with Image.open(io.BytesIO(raw_bytes)) as fim:
                frame_img = fim.convert("RGBA")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PNG upload: {exc}") from exc

        if frame_img.size != (rw, rh):
            frame_img = frame_img.resize((rw, rh), Image.Resampling.NEAREST)

        sheet.paste(frame_img, (rx, ry))
        sheet.save(sheet_png)
        return {"ok": True}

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
