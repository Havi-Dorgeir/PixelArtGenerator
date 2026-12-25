"""Self-contained zero-dependency HTML5 Canvas WASD + Combat sandbox generator (`pixelgen play`)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from PIL import Image


def build_playable_sandbox_html(
    asset_dir: Path,
    out_html: Path | None = None,
    tileset_dir: Path | None = None,
    props_dir: Path | None = None,
) -> Path:
    """Generate a self-contained `sandbox.html` with embedded spritesheet, JSON atlas,
    optional seamless 3x3 autotile floor (`tileset_dir`), and Y-sorted environment props (`props_dir`).
    """
    asset_dir = asset_dir.resolve()
    sheets = sorted(asset_dir.glob("*_sheet.png"))
    if not sheets:
        raise FileNotFoundError(f"No *_sheet.png found in {asset_dir}")
    sheet_path = sheets[0]
    cand_json = sheet_path.with_name(sheet_path.stem.replace("_sheet", "") + ".json")
    atlas_path = cand_json if cand_json.is_file() else None

    sheet_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    im = Image.open(sheet_path).convert("RGBA")
    sheet_w, sheet_h = im.size
    import numpy as np
    arr = np.asarray(im)
    ys = np.nonzero(arr[..., 3] >= 128)[0]
    feet_y = int(ys.max()) if len(ys) > 0 else (sheet_h - 1)
    # Offset from vertical center of sprite to bottom-most foot pixel (+1px so shadow sits under soles, never between legs)
    feet_offset_px = (feet_y + 1) - (sheet_h / 2.0)

    if atlas_path and atlas_path.is_file():
        atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
        frames_obj = atlas.get("frames", [])
        if isinstance(frames_obj, list) and frames_obj:
            fw = int(frames_obj[0]["frame"]["w"])
            fh = int(frames_obj[0]["frame"]["h"])
        elif isinstance(frames_obj, dict) and frames_obj:
            first = next(iter(frames_obj.values()))
            fw = int(first["frame"]["w"])
            fh = int(first["frame"]["h"])
        else:
            fw = fh = sheet_h
        tags = atlas.get("meta", {}).get("frameTags", [])
    else:
        fw = fh = sheet_h
        n_frames = max(1, sheet_w // fw)
        tags = [{"name": "walk_down", "from": 0, "to": n_frames - 1}]

    title = sheet_path.stem.replace("_sheet", "")
    html_path = out_html or (asset_dir / f"{title}_sandbox.html")

    tileset_b64 = ""
    tile_sz = 32
    if tileset_dir is not None:
        tdir = tileset_dir.resolve()
        t_pngs = sorted(tdir.glob("*_tileset.png")) if tdir.is_dir() else ([tdir] if tdir.is_file() else [])
        if t_pngs:
            t_path = t_pngs[0]
            tileset_b64 = base64.b64encode(t_path.read_bytes()).decode("ascii")
            t_im = Image.open(t_path)
            tile_sz = max(8, t_im.width // 4)

    props_data: list[dict] = []
    if props_dir is not None:
        pdir = props_dir.resolve()
        prop_pngs = sorted(pdir.rglob("*_sheet.png")) if pdir.is_dir() else ([pdir] if pdir.is_file() else [])
        # Scatter props around the arena edges & courtyard corners so center stays clear for walking
        spots = [
            (130, 120), (590, 115), (140, 365), (585, 355),
            (310, 105), (455, 385), (215, 250), (520, 225),
        ]
        for idx, pp in enumerate(prop_pngs[: len(spots)]):
            pim = Image.open(pp).convert("RGBA")
            pw, ph = pim.size
            # Detect multi-frame horizontal prop strip (e.g. 6-frame looping animated torch!)
            n_pf = max(1, pw // ph) if (pw >= ph * 2 and pw % ph == 0) else 1
            pfw = pw // n_pf
            parr = np.asarray(pim.crop((0, 0, pfw, ph)))
            pys = np.nonzero(parr[..., 3] >= 128)[0]
            p_feet = int(pys.max()) + 1 if len(pys) > 0 else ph
            px, py = spots[idx]
            pname = pp.stem.replace("_sheet", "")
            props_data.append(
                {
                    "name": pname,
                    "w": pfw,
                    "h": ph,
                    "frames": n_pf,
                    "glow": any(
                        k in pname.lower()
                        for k in ("torch", "fire", "flame", "brazier", "lantern", "lamp", "jar", "firefly", "rune", "crystal")
                    ),
                    "feetOffset": p_feet - (ph / 2.0),
                    "x": px,
                    "y": py,
                    "b64": base64.b64encode(pp.read_bytes()).decode("ascii"),
                }
            )

    meta_json = json.dumps(
        {
            "title": title,
            "fw": fw,
            "fh": fh,
            "feetOffset": feet_offset_px,
            "tileSize": tile_sz,
            "tags": tags,
        }
    )
    props_json = json.dumps(props_data)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PixelGen Sandbox — {title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #121016; color: #e6e3ed; font-family: Consolas, monospace;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 100vh; gap: 14px; user-select: none;
  }}
  h1 {{ font-size: 16px; color: #a7c5f8; letter-spacing: 0.5px; }}
  .wrap {{
    border: 2px solid #353042; border-radius: 6px; overflow: hidden;
    box-shadow: 0 12px 40px rgba(0,0,0,0.6);
  }}
  canvas {{ display: block; image-rendering: pixelated; cursor: crosshair; }}
  .hud {{
    display: flex; gap: 18px; font-size: 13px; color: #b9b2c9;
    background: #1b1722; padding: 8px 16px; border-radius: 6px; border: 1px solid #2e2938;
  }}
  .hud b {{ color: #7be399; }}
  .controls {{ font-size: 12px; color: #8c849e; }}
  .controls kbd {{
    background: #282334; color: #e6e3ed; padding: 2px 6px; border-radius: 4px;
    border: 1px solid #423b54;
  }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px;
    background: #1b1722; padding: 8px 12px; border-radius: 6px; border: 1px solid #2e2938;
    max-width: 720px; width: 100%;
  }}
  .toolbar-group {{
    display: flex; align-items: center; gap: 6px;
  }}
  .edit-tools {{
    display: none; flex-wrap: wrap; align-items: center; gap: 6px;
    padding-left: 8px; border-left: 1px solid #353042;
  }}
  .edit-tools.visible {{ display: flex; }}
  .tb-btn {{
    background: #262033; color: #cfc9dc; border: 1px solid #3f3752; border-radius: 4px;
    padding: 5px 10px; font-family: inherit; font-size: 12px; cursor: pointer;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
  }}
  .tb-btn:hover {{ background: #322b44; border-color: #5b4f78; color: #fff; }}
  .tb-btn.active {{
    background: #243b30; border-color: #7be399; color: #7be399; font-weight: bold;
  }}
  .tb-btn.accent {{
    background: #233047; border-color: #6b9be8; color: #a7c5f8;
  }}
  .tb-btn.accent:hover {{ background: #2d4060; color: #fff; }}
  .tb-btn.danger {{
    background: #362028; border-color: #8a4356; color: #f09aa8;
  }}
  .tb-btn.danger:hover {{ background: #4a2835; color: #fff; }}
  .tb-btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .tb-select {{
    background: #262033; color: #e6e3ed; border: 1px solid #3f3752; border-radius: 4px;
    padding: 4px 8px; font-family: inherit; font-size: 12px;
  }}
  .tb-select.hidden {{ display: none; }}
</style>
</head>
<body>
  <h1>PixelArtGenerator Live Sandbox — {title} ({fw}x{fh})</h1>
  <div class="toolbar" id="toolbar">
    <div class="toolbar-group">
      <button type="button" class="tb-btn active" id="btnPlayMode">Play Mode</button>
      <button type="button" class="tb-btn" id="btnEditMode">Edit Map (E)</button>
    </div>
    <div class="edit-tools" id="editTools">
      <button type="button" class="tb-btn active" id="btnBrushOverlay" data-brush="overlay">Overlay Tile (LMB)</button>
      <button type="button" class="tb-btn" id="btnBrushBase" data-brush="base">Base Tile (RMB)</button>
      <button type="button" class="tb-btn" id="btnBrushProp" data-brush="prop">Place Prop</button>
      <select class="tb-select hidden" id="propSelect" aria-label="Prop type"></select>
      <button type="button" class="tb-btn danger" id="btnClearProps">Clear Props</button>
      <button type="button" class="tb-btn accent" id="btnExportTmj">Export Tiled (.tmj)</button>
    </div>
  </div>
  <div class="wrap"><canvas id="c" width="720" height="480"></canvas></div>
  <div class="hud">
    <div>Tag: <b id="hudTag">walk_down</b></div>
    <div>Frame: <b id="hudFrame">0</b></div>
    <div>Dir: <b id="hudDir">down</b></div>
    <div>Zoom: <b id="hudZoom">4x</b></div>
    <div>Mode: <b id="hudMode">Play</b></div>
  </div>
  <div class="controls">
    <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> / Arrows: Walk (8-dir) &nbsp;|&nbsp;
    <kbd>Space</kbd> / Click: Attack / Cast &nbsp;|&nbsp;
    <kbd>E</kbd>: Edit Map &nbsp;|&nbsp;
    <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd>: Zoom &nbsp;|&nbsp;
    <kbd>T</kbd>: Shadow &nbsp;|&nbsp;
    <kbd>P</kbd>: Props
  </div>
<script>
const META = {meta_json};
const PROPS = {props_json}.map(p => {{
  const pi = new Image();
  pi.src = "data:image/png;base64," + p.b64;
  return {{ ...p, img: pi }};
}});
const PROP_CATALOG = [];
const _seenPropNames = new Set();
for (const p of PROPS) {{
  if (!_seenPropNames.has(p.name)) {{
    _seenPropNames.add(p.name);
    PROP_CATALOG.push(p);
  }}
}}
const img = new Image();
img.src = "data:image/png;base64,{sheet_b64}";
const tileImg = new Image();
const hasTileset = {str(bool(tileset_b64)).lower()};
if (hasTileset) tileImg.src = "data:image/png;base64,{tileset_b64}";

const DRAW_TILE = 64;
// Mutable 12x8 grid of 0 (base) / 1 (overlay) cells for live 3x3 autotiling
const MAP_LAYOUT = [
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,1,1,1,1,1,0,0,0,0,0,0],
  [0,1,1,1,1,1,0,0,0,0,0,0],
  [0,1,1,1,1,1,0,1,1,1,1,0],
  [0,1,1,1,1,1,0,1,1,1,1,0],
  [0,0,0,0,0,0,0,1,1,1,1,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
];
const MAP_ROWS = MAP_LAYOUT.length;
const MAP_COLS = MAP_LAYOUT[0].length;

// Inspect N/S/E/W neighbors of cell (r, c) and return [col, row] in the 4x4 autotile sheet
function computeAutotileCell(r, c) {{
  if (MAP_LAYOUT[r][c] === 0) {{
    // 2x2 base macro-tile quadrants: even rows -> (3,0)/(3,1), odd rows -> (0,3)/(1,3)
    if (r % 2 === 0) {{
      return [3, c % 2 === 0 ? 0 : 1];
    }}
    return [c % 2 === 0 ? 0 : 1, 3];
  }}
  const n = r > 0 && MAP_LAYOUT[r - 1][c] === 1;
  const s = r < MAP_ROWS - 1 && MAP_LAYOUT[r + 1][c] === 1;
  const w = c > 0 && MAP_LAYOUT[r][c - 1] === 1;
  const e = c < MAP_COLS - 1 && MAP_LAYOUT[r][c + 1] === 1;
  const col = (!w && e) ? 0 : (w && !e) ? 2 : 1;
  const row = (!n && s) ? 0 : (n && !s) ? 2 : 1;
  return [col, row];
}}

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
ctx.imageSmoothingEnabled = false;

const tagMap = {{}};
for (const t of META.tags) tagMap[t.name.toLowerCase()] = t;
const has8Dir = !!(tagMap["walk_down_right"] || tagMap["walk_up_right"]);

let x = canvas.width / 2, y = canvas.height / 2;
let dir = "down", zoom = 4, keys = {{}}, showShadow = true, showProps = true;
let attacking = false, atkFrame = 0, atkTimer = 0;
let walkTimer = 0, walkIdx = 1;

// Level Painter state
let editMode = false;
let activeBrush = "overlay"; // "overlay" | "base" | "prop"
let isPainting = false;
let paintValue = 1;
let hoverX = -1, hoverY = -1, hoverCol = -1, hoverRow = -1;

const btnPlayMode = document.getElementById("btnPlayMode");
const btnEditMode = document.getElementById("btnEditMode");
const editTools = document.getElementById("editTools");
const btnBrushOverlay = document.getElementById("btnBrushOverlay");
const btnBrushBase = document.getElementById("btnBrushBase");
const btnBrushProp = document.getElementById("btnBrushProp");
const propSelect = document.getElementById("propSelect");
const btnClearProps = document.getElementById("btnClearProps");
const btnExportTmj = document.getElementById("btnExportTmj");

if (PROP_CATALOG.length > 0) {{
  PROP_CATALOG.forEach((p, idx) => {{
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.name;
    propSelect.appendChild(opt);
  }});
}} else {{
  btnBrushProp.disabled = true;
  btnBrushProp.title = "No props loaded";
}}

function syncToolbarUI() {{
  btnPlayMode.classList.toggle("active", !editMode);
  btnEditMode.classList.toggle("active", editMode);
  editTools.classList.toggle("visible", editMode);
  btnBrushOverlay.classList.toggle("active", activeBrush === "overlay");
  btnBrushBase.classList.toggle("active", activeBrush === "base");
  btnBrushProp.classList.toggle("active", activeBrush === "prop");
  propSelect.classList.toggle("hidden", !(editMode && activeBrush === "prop" && PROP_CATALOG.length > 0));
  document.getElementById("hudMode").textContent = editMode ? "Edit" : "Play";
}}

function setEditMode(enabled) {{
  editMode = !!enabled;
  isPainting = false;
  keys = {{}};
  syncToolbarUI();
}}

function setBrush(brush) {{
  if (brush === "prop" && PROP_CATALOG.length === 0) return;
  activeBrush = brush;
  syncToolbarUI();
}}

btnPlayMode.addEventListener("click", () => {{ setEditMode(false); btnPlayMode.blur(); }});
btnEditMode.addEventListener("click", () => {{ setEditMode(true); btnEditMode.blur(); }});
btnBrushOverlay.addEventListener("click", () => {{ setBrush("overlay"); btnBrushOverlay.blur(); }});
btnBrushBase.addEventListener("click", () => {{ setBrush("base"); btnBrushBase.blur(); }});
btnBrushProp.addEventListener("click", () => {{ setBrush("prop"); btnBrushProp.blur(); }});
btnClearProps.addEventListener("click", () => {{ PROPS.length = 0; btnClearProps.blur(); }});

function exportTiledMap() {{
  const data = [];
  for (let r = 0; r < MAP_ROWS; r++) {{
    for (let c = 0; c < MAP_COLS; c++) {{
      const [tc, tr] = computeAutotileCell(r, c);
      data.push(tr * 4 + tc + 1); // 1-based GID for 4x4 tileset
    }}
  }}
  const tileSize = META.tileSize || 32;
  const scaleToMap = tileSize / DRAW_TILE;
  const objects = PROPS.map((p, idx) => ({{
    id: idx + 1,
    name: p.name,
    type: "prop",
    x: Math.round(p.x * scaleToMap),
    y: Math.round(p.y * scaleToMap),
    width: p.w,
    height: p.h,
    rotation: 0,
    visible: true,
    properties: [
      {{ name: "frames", type: "int", value: p.frames || 1 }},
      {{ name: "glow", type: "bool", value: !!p.glow }},
    ],
  }}));
  const tmj = {{
    compressionlevel: -1,
    height: MAP_ROWS,
    infinite: false,
    layers: [
      {{
        data,
        height: MAP_ROWS,
        id: 1,
        name: "Ground",
        opacity: 1,
        type: "tilelayer",
        visible: true,
        width: MAP_COLS,
        x: 0,
        y: 0,
      }},
      {{
        draworder: "topdown",
        id: 2,
        name: "Props",
        objects,
        opacity: 1,
        type: "objectgroup",
        visible: true,
        x: 0,
        y: 0,
      }},
    ],
    nextlayerid: 3,
    nextobjectid: objects.length + 1,
    orientation: "orthogonal",
    renderorder: "right-down",
    tiledversion: "1.10.2",
    tileheight: tileSize,
    tilesets: [
      {{
        columns: 4,
        firstgid: 1,
        image: (META.title || "tileset") + "_tileset.png",
        imageheight: tileSize * 4,
        imagewidth: tileSize * 4,
        margin: 0,
        name: "autotile_4x4",
        spacing: 0,
        tilecount: 16,
        tileheight: tileSize,
        tilewidth: tileSize,
      }},
    ],
    tilewidth: tileSize,
    type: "map",
    version: "1.10",
    width: MAP_COLS,
  }};
  const blob = new Blob([JSON.stringify(tmj, null, 2)], {{ type: "application/json" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "pixelgen_level.tmj";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}}

btnExportTmj.addEventListener("click", () => {{ exportTiledMap(); btnExportTmj.blur(); }});
syncToolbarUI();

function getCanvasCoords(e) {{
  const rect = canvas.getBoundingClientRect();
  return {{
    mx: (e.clientX - rect.left) * (canvas.width / rect.width),
    my: (e.clientY - rect.top) * (canvas.height / rect.height),
  }};
}}

function paintTileAt(mx, my, val) {{
  const c = Math.floor(mx / DRAW_TILE);
  const r = Math.floor(my / DRAW_TILE);
  if (r >= 0 && r < MAP_ROWS && c >= 0 && c < MAP_COLS) {{
    MAP_LAYOUT[r][c] = val;
  }}
}}

function removeNearestProp(mx, my, maxDist = 28) {{
  let bestIdx = -1;
  let bestDist = maxDist;
  for (let i = 0; i < PROPS.length; i++) {{
    const d = Math.hypot(PROPS[i].x - mx, PROPS[i].y - my);
    if (d <= bestDist) {{
      bestDist = d;
      bestIdx = i;
    }}
  }}
  if (bestIdx >= 0) PROPS.splice(bestIdx, 1);
}}

function placePropAt(mx, my) {{
  if (PROP_CATALOG.length === 0) return;
  const idx = Math.max(0, Math.min(PROP_CATALOG.length - 1, parseInt(propSelect.value, 10) || 0));
  const tpl = PROP_CATALOG[idx];
  PROPS.push({{
    ...tpl,
    x: Math.round(mx),
    y: Math.round(my),
  }});
  showProps = true;
}}

function resolveTag(prefix, d) {{
  if (tagMap[prefix + "_" + d]) return tagMap[prefix + "_" + d];
  // Graceful fallback from 8-dir to 4-dir when viewing a 4-dir sheet
  if (d.endsWith("_right") && tagMap[prefix + "_right"]) return tagMap[prefix + "_right"];
  if (d.endsWith("_left") && tagMap[prefix + "_left"]) return tagMap[prefix + "_left"];
  return tagMap["cast_" + d] || tagMap["attack_" + d] || tagMap["walk_" + d] || META.tags[0];
}}

function resolveCombatTag(d) {{
  if (tagMap["attack_" + d]) return tagMap["attack_" + d];
  if (tagMap["cast_" + d]) return tagMap["cast_" + d];
  if (d.endsWith("_right")) return tagMap["attack_right"] || tagMap["cast_right"] || null;
  if (d.endsWith("_left")) return tagMap["attack_left"] || tagMap["cast_left"] || null;
  return null;
}}

function triggerAttack() {{
  if (!resolveCombatTag(dir) || attacking) return;
  attacking = true;
  atkFrame = 0;
  atkTimer = 0;
}}

window.addEventListener("keydown", e => {{
  const c = e.code;
  if (c === "KeyE") {{
    setEditMode(!editMode);
    return;
  }}
  if (c === "KeyT") showShadow = !showShadow;
  if (c === "KeyP") showProps = !showProps;
  if (c === "Digit1" || c === "Numpad1") zoom = 3;
  if (c === "Digit2" || c === "Numpad2") zoom = 4;
  if (c === "Digit3" || c === "Numpad3") zoom = 6;
  if (editMode) return;
  keys[c] = true;
  if (c === "Space" || c === "ArrowUp" || c === "ArrowDown" || c === "ArrowLeft" || c === "ArrowRight") {{
    e.preventDefault();
  }}
  if (c === "Space") triggerAttack();
}});
window.addEventListener("keyup", e => {{ keys[e.code] = false; }});
window.addEventListener("blur", () => {{ keys = {{}}; isPainting = false; }});
window.addEventListener("mouseup", () => {{ isPainting = false; }});

canvas.addEventListener("contextmenu", e => {{
  if (editMode) e.preventDefault();
}});

canvas.addEventListener("mousedown", e => {{
  if (!editMode) {{
    if (e.button === 0) triggerAttack();
    return;
  }}
  const {{ mx, my }} = getCanvasCoords(e);
  if (activeBrush === "prop") {{
    if (e.button === 0) {{
      placePropAt(mx, my);
    }} else if (e.button === 2) {{
      removeNearestProp(mx, my, 28);
    }}
  }} else {{
    isPainting = true;
    paintValue = (e.button === 2) ? 0 : (activeBrush === "base" ? 0 : 1);
    paintTileAt(mx, my, paintValue);
  }}
}});

canvas.addEventListener("mousemove", e => {{
  const {{ mx, my }} = getCanvasCoords(e);
  hoverX = mx;
  hoverY = my;
  hoverCol = Math.floor(mx / DRAW_TILE);
  hoverRow = Math.floor(my / DRAW_TILE);
  if (editMode && isPainting && activeBrush !== "prop") {{
    paintTileAt(mx, my, paintValue);
  }}
}});

canvas.addEventListener("mouseleave", () => {{
  hoverX = -1; hoverY = -1; hoverCol = -1; hoverRow = -1;
}});

let last = performance.now();
function loop(now) {{
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;

  let vx = 0, vy = 0;
  if (!editMode) {{
    if (keys["KeyW"] || keys["ArrowUp"]) vy -= 1;
    if (keys["KeyS"] || keys["ArrowDown"]) vy += 1;
    if (keys["KeyA"] || keys["ArrowLeft"]) vx -= 1;
    if (keys["KeyD"] || keys["ArrowRight"]) vx += 1;
  }}

  if (!attacking && (vx !== 0 || vy !== 0)) {{
    const len = Math.hypot(vx, vy);
    const speed = 150;
    x = Math.max(48, Math.min(canvas.width - 48, x + (vx / len) * speed * dt));
    y = Math.max(48, Math.min(canvas.height - 48, y + (vy / len) * speed * dt));
    if (has8Dir && vx !== 0 && vy !== 0) {{
      dir = (vy > 0 ? "down_" : "up_") + (vx > 0 ? "right" : "left");
    }} else if (Math.abs(vx) >= Math.abs(vy)) {{
      dir = vx > 0 ? "right" : "left";
    }} else {{
      dir = vy > 0 ? "down" : "up";
    }}
    const walkStepSec = META.fh >= 84 ? 0.165 : 0.14;
    walkTimer += dt;
    if (walkTimer >= walkStepSec) {{ walkTimer = 0; walkIdx = (walkIdx + 1) % 4; }}
  }} else if (!attacking) {{
    walkIdx = 1; // neutral frame
  }}

  let activeTag = resolveTag("walk", dir);
  let frameNum = activeTag.from + (walkIdx % Math.max(1, activeTag.to - activeTag.from + 1));

  if (attacking) {{
    activeTag = resolveCombatTag(dir) || activeTag;
    const count = Math.max(1, activeTag.to - activeTag.from + 1);
    atkTimer += dt;
    if (atkTimer >= 0.085) {{
      atkTimer = 0;
      atkFrame++;
      if (atkFrame >= count) {{ attacking = false; atkFrame = 0; }}
    }}
    frameNum = activeTag.from + Math.min(atkFrame, count - 1);
  }}

  // Draw seamless 3x3 autotile RPG floor (if embedded) or subtle dungeon tile grid
  if (hasTileset && tileImg.complete) {{
    ctx.imageSmoothingEnabled = false;
    const ts = META.tileSize;
    for (let r = 0; r < MAP_ROWS; r++) {{
      for (let c = 0; c < MAP_COLS; c++) {{
        const [tc, tr] = computeAutotileCell(r, c);
        ctx.drawImage(tileImg, tc * ts, tr * ts, ts, ts, c * DRAW_TILE, r * DRAW_TILE, DRAW_TILE, DRAW_TILE);
      }}
    }}
  }} else {{
    ctx.fillStyle = "#191520";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (let r = 0; r < MAP_ROWS; r++) {{
      for (let c = 0; c < MAP_COLS; c++) {{
        if (MAP_LAYOUT[r][c] === 1) {{
          ctx.fillStyle = "#262034";
          ctx.fillRect(c * DRAW_TILE, r * DRAW_TILE, DRAW_TILE, DRAW_TILE);
          ctx.strokeStyle = "#3a3150";
          ctx.lineWidth = 1;
          ctx.strokeRect(c * DRAW_TILE + 0.5, r * DRAW_TILE + 0.5, DRAW_TILE - 1, DRAW_TILE - 1);
        }}
      }}
    }}
    ctx.strokeStyle = "#241e2e";
    ctx.lineWidth = 1;
    for (let gx = 0; gx < canvas.width; gx += 32) {{
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
    }}
    for (let gy = 0; gy < canvas.height; gy += 32) {{
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
    }}
  }}

  // Build Y-sorted draw queue (player + environment props) so hero walks behind & in front of tables/crates/logs!
  const drawables = [];
  const playerFootY = Math.round(y + META.feetOffset * zoom);
  drawables.push({{
    sortY: playerFootY,
    draw: () => {{
      if (showShadow) {{
        ctx.fillStyle = "rgba(0,0,0,0.32)";
        ctx.beginPath();
        ctx.ellipse(x, playerFootY, 12 * zoom / 2, 3 * zoom / 2, 0, 0, Math.PI * 2);
        ctx.fill();
      }}
      if (img.complete) {{
        const dw = META.fw * zoom, dh = META.fh * zoom;
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(img, frameNum * META.fw, 0, META.fw, META.fh, Math.round(x - dw / 2), Math.round(y - dh / 2), dw, dh);
      }}
    }}
  }});

  if (showProps && PROPS.length > 0) {{
    const pScale = Math.max(2, Math.round(zoom * 0.75));
    const propTick = Math.floor(now / 110);
    for (const p of PROPS) {{
      const pFootY = Math.round(p.y + p.feetOffset * pScale);
      const pf = p.frames > 1 ? (propTick % p.frames) : 0;
      drawables.push({{
        sortY: pFootY,
        draw: () => {{
          if (showShadow) {{
            ctx.fillStyle = "rgba(0,0,0,0.30)";
            ctx.beginPath();
            ctx.ellipse(p.x, pFootY, (p.w * pScale) * 0.36, Math.max(4, pScale * 2.2), 0, 0, Math.PI * 2);
            ctx.fill();
          }}
          if (p.glow) {{
            const flicker = 0.92 + 0.08 * Math.sin(now * 0.015 + p.x);
            const r = Math.round(p.h * pScale * 1.15 * flicker);
            const gx = p.x, gy = Math.round(p.y - p.h * pScale * 0.15);
            const grad = ctx.createRadialGradient(gx, gy, 2, gx, gy, r);
            grad.addColorStop(0, "rgba(255, 196, 86, 0.34)");
            grad.addColorStop(0.5, "rgba(235, 110, 32, 0.14)");
            grad.addColorStop(1, "rgba(235, 110, 32, 0)");
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(gx, gy, r, 0, Math.PI * 2);
            ctx.fill();
          }}
          if (p.img.complete) {{
            const dw = p.w * pScale, dh = p.h * pScale;
            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(p.img, pf * p.w, 0, p.w, p.h, Math.round(p.x - dw / 2), Math.round(p.y - dh / 2), dw, dh);
          }}
        }}
      }});
    }}
  }}

  drawables.sort((a, b) => a.sortY - b.sortY);
  for (const item of drawables) item.draw();

  // Edit Mode overlay: grid lines + hovered tile/prop reticle
  if (editMode) {{
    ctx.strokeStyle = "rgba(167, 197, 248, 0.18)";
    ctx.lineWidth = 1;
    for (let c = 0; c <= MAP_COLS; c++) {{
      const gx = c * DRAW_TILE + 0.5;
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
    }}
    for (let r = 0; r <= MAP_ROWS; r++) {{
      const gy = r * DRAW_TILE + 0.5;
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
    }}
    if (activeBrush === "prop" && hoverX >= 0 && hoverY >= 0) {{
      ctx.strokeStyle = "rgba(123, 227, 153, 0.8)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(hoverX, hoverY, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = "rgba(240, 154, 168, 0.35)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(hoverX, hoverY, 28, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }} else if (hoverRow >= 0 && hoverRow < MAP_ROWS && hoverCol >= 0 && hoverCol < MAP_COLS) {{
      ctx.strokeStyle = activeBrush === "base" ? "rgba(240, 154, 168, 0.9)" : "rgba(123, 227, 153, 0.9)";
      ctx.lineWidth = 2;
      ctx.strokeRect(hoverCol * DRAW_TILE + 1, hoverRow * DRAW_TILE + 1, DRAW_TILE - 2, DRAW_TILE - 2);
    }}
  }}

  document.getElementById("hudTag").textContent = activeTag.name;
  document.getElementById("hudFrame").textContent = frameNum;
  document.getElementById("hudDir").textContent = dir;
  document.getElementById("hudZoom").textContent = zoom + "x";
  requestAnimationFrame(loop);
}}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html_path
