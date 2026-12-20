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
) -> Path:
    """Generate a self-contained `sandbox.html` with embedded spritesheet & JSON atlas.

    Supports WASD/Arrows for 4/8-directional walking, Space/Click for combat (`attack_*` / `cast_*`),
    and an optional embedded seamless 3x3 autotile floor (`tileset_dir`).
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

    meta_json = json.dumps(
        {"title": title, "fw": fw, "fh": fh, "feetOffset": feet_offset_px, "tileSize": tile_sz, "tags": tags}
    )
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
</style>
</head>
<body>
  <h1>PixelArtGenerator Live Sandbox — {title} ({fw}x{fh})</h1>
  <div class="wrap"><canvas id="c" width="720" height="480"></canvas></div>
  <div class="hud">
    <div>Tag: <b id="hudTag">walk_down</b></div>
    <div>Frame: <b id="hudFrame">0</b></div>
    <div>Dir: <b id="hudDir">down</b></div>
    <div>Zoom: <b id="hudZoom">4x</b></div>
  </div>
  <div class="controls">
    <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> / Arrows: Walk (8-dir) &nbsp;|&nbsp;
    <kbd>Space</kbd> / Click: Attack / Cast &nbsp;|&nbsp;
    <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd>: Zoom &nbsp;|&nbsp;
    <kbd>T</kbd>: Toggle Shadow
  </div>
<script>
const META = {meta_json};
const img = new Image();
img.src = "data:image/png;base64,{sheet_b64}";
const tileImg = new Image();
const hasTileset = {str(bool(tileset_b64)).lower()};
if (hasTileset) tileImg.src = "data:image/png;base64,{tileset_b64}";
// 12x8 autotile arena layout using all 2x2 macro-tile quadrants [row, col] for zero wallpaper repetition
const MAP_LAYOUT = [
  [[0,3],[1,3],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3]],
  [[3,0],[0,0],[0,1],[0,1],[0,1],[0,2],[3,0],[3,1],[3,3],[3,1],[3,0],[3,1]],
  [[0,3],[1,0],[1,1],[2,3],[1,1],[1,2],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3]],
  [[3,0],[1,0],[3,2],[1,1],[3,2],[1,2],[3,0],[0,0],[0,1],[0,1],[0,2],[3,1]],
  [[0,3],[2,0],[2,1],[2,1],[2,1],[2,2],[0,3],[1,0],[1,1],[2,3],[1,2],[1,3]],
  [[3,0],[3,1],[3,0],[3,1],[3,0],[3,1],[3,0],[2,0],[2,1],[2,1],[2,2],[3,1]],
  [[0,3],[1,3],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3],[0,3],[1,3]],
  [[3,0],[3,1],[3,0],[3,1],[3,0],[3,1],[3,0],[3,1],[3,0],[3,1],[3,0],[3,1]],
];

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
ctx.imageSmoothingEnabled = false;

const tagMap = {{}};
for (const t of META.tags) tagMap[t.name.toLowerCase()] = t;
const has8Dir = !!(tagMap["walk_down_right"] || tagMap["walk_up_right"]);

let x = canvas.width / 2, y = canvas.height / 2;
let dir = "down", zoom = 4, keys = {{}}, showShadow = true;
let attacking = false, atkFrame = 0, atkTimer = 0;
let walkTimer = 0, walkIdx = 1;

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
  keys[c] = true;
  if (c === "Space" || c === "ArrowUp" || c === "ArrowDown" || c === "ArrowLeft" || c === "ArrowRight") {{
    e.preventDefault();
  }}
  if (c === "Space") triggerAttack();
  if (c === "KeyT") showShadow = !showShadow;
  if (c === "Digit1" || c === "Numpad1") zoom = 3;
  if (c === "Digit2" || c === "Numpad2") zoom = 4;
  if (c === "Digit3" || c === "Numpad3") zoom = 6;
}});
window.addEventListener("keyup", e => {{ keys[e.code] = false; }});
window.addEventListener("blur", () => {{ keys = {{}}; }});
canvas.addEventListener("mousedown", () => triggerAttack());

let last = performance.now();
function loop(now) {{
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;

  let vx = 0, vy = 0;
  if (keys["KeyW"] || keys["ArrowUp"]) vy -= 1;
  if (keys["KeyS"] || keys["ArrowDown"]) vy += 1;
  if (keys["KeyA"] || keys["ArrowLeft"]) vx -= 1;
  if (keys["KeyD"] || keys["ArrowRight"]) vx += 1;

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
    const drawTile = 64;
    for (let r = 0; r < MAP_LAYOUT.length; r++) {{
      for (let c = 0; c < MAP_LAYOUT[r].length; c++) {{
        const [tr, tc] = MAP_LAYOUT[r][c];
        ctx.drawImage(tileImg, tc * ts, tr * ts, ts, ts, c * drawTile, r * drawTile, drawTile, drawTile);
      }}
    }}
  }} else {{
    ctx.fillStyle = "#191520";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#241e2e";
    ctx.lineWidth = 1;
    for (let gx = 0; gx < canvas.width; gx += 32) {{
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, canvas.height); ctx.stroke();
    }}
    for (let gy = 0; gy < canvas.height; gy += 32) {{
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
    }}
  }}

  // Ground contact shadow placed strictly under the soles (feetOffset), never between legs
  if (showShadow) {{
    ctx.fillStyle = "rgba(0,0,0,0.32)";
    ctx.beginPath();
    ctx.ellipse(x, Math.round(y + META.feetOffset * zoom), 12 * zoom / 2, 3 * zoom / 2, 0, 0, Math.PI * 2);
    ctx.fill();
  }}

  if (img.complete) {{
    const dw = META.fw * zoom, dh = META.fh * zoom;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, frameNum * META.fw, 0, META.fw, META.fh, Math.round(x - dw / 2), Math.round(y - dh / 2), dw, dh);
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
