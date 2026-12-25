"""Self-contained zero-dependency HTML5 2D Platformer / Side-Scroller Physics Sandbox generator."""

from __future__ import annotations

import base64
import html as html_lib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _parse_atlas_frames(
    atlas: dict | None,
    sheet_w: int,
    sheet_h: int,
) -> tuple[int, int, list[dict], list[dict]]:
    """Extract frame rectangles, durations, and tags from an Aseprite-style JSON atlas.

    Supports both array and dict ``frames`` layouts, falling back to a single-row
    horizontal strip when no atlas is present.
    """
    frames_list: list[dict] = []
    tags: list[dict] = []

    if atlas is not None:
        raw_frames = atlas.get("frames", [])
        if isinstance(raw_frames, list):
            entries = raw_frames
        elif isinstance(raw_frames, dict):
            entries = list(raw_frames.values())
        else:
            entries = []

        for entry in entries:
            rect = entry.get("frame", {})
            frames_list.append(
                {
                    "x": int(rect.get("x", 0)),
                    "y": int(rect.get("y", 0)),
                    "w": int(rect.get("w", sheet_h)),
                    "h": int(rect.get("h", sheet_h)),
                    "duration": max(30, int(entry.get("duration", 120))),
                }
            )

        raw_tags = atlas.get("meta", {}).get("frameTags", [])
        for tag in raw_tags:
            if "name" in tag and "from" in tag and "to" in tag:
                tags.append(
                    {
                        "name": str(tag["name"]),
                        "from": int(tag["from"]),
                        "to": int(tag["to"]),
                    }
                )

    if frames_list:
        fw = max(1, frames_list[0]["w"])
        fh = max(1, frames_list[0]["h"])
    else:
        fw = fh = max(1, sheet_h)
        n_frames = max(1, sheet_w // fw)
        frames_list = [
            {"x": i * fw, "y": 0, "w": fw, "h": fh, "duration": 120}
            for i in range(n_frames)
        ]

    if not tags:
        tags = [{"name": "idle", "from": 0, "to": len(frames_list) - 1}]

    return fw, fh, frames_list, tags


def _compute_feet_offset(im: Image.Image, frames_list: list[dict], fh: int) -> float:
    """Compute ``feetOffset`` (pixels from frame vertical center to boot soles).

    Inspects opaque pixels (alpha >= 128) within each frame rectangle so both
    single-row strips and multi-row atlases place character boots flush on platforms.
    """
    arr = np.asarray(im)
    img_h, img_w = arr.shape[:2]
    max_foot_y = -1

    for fr in frames_list:
        fx = max(0, min(img_w, fr["x"]))
        fy = max(0, min(img_h, fr["y"]))
        fx2 = max(fx, min(img_w, fr["x"] + fr["w"]))
        fy2 = max(fy, min(img_h, fr["y"] + fr["h"]))
        if fx2 <= fx or fy2 <= fy:
            continue
        alpha = arr[fy:fy2, fx:fx2, 3]
        ys = np.nonzero(alpha >= 128)[0]
        if len(ys) > 0:
            local_max = int(ys.max())
            if local_max > max_foot_y:
                max_foot_y = local_max

    feet_y = max_foot_y if max_foot_y >= 0 else (fh - 1)
    return float((feet_y + 1) - (fh / 2.0))


def _load_parallax_layers(parallax_dir: Path | None) -> list[dict]:
    """Load up to 4 horizontal parallax layers (``layer_0_sky.png``..``layer_3_foreground.png``)."""
    if parallax_dir is None:
        return []
    pdir = Path(parallax_dir).resolve()
    if not pdir.is_dir():
        return []

    layer_specs = [
        ("layer_0_sky.png", 0.08),
        ("layer_1_far.png", 0.22),
        ("layer_2_mid.png", 0.50),
        ("layer_3_foreground.png", 0.85),
    ]
    layers: list[dict] = []
    for idx, (default_name, speed) in enumerate(layer_specs):
        cand: Path | None = pdir / default_name
        if not cand.is_file():
            matches = sorted(pdir.glob(f"layer_{idx}_*.png"))
            cand = matches[0] if matches else None
        if cand is not None and cand.is_file():
            with Image.open(cand) as pim:
                pw, ph = pim.size
            layers.append(
                {
                    "index": idx,
                    "name": cand.name,
                    "speed": speed,
                    "w": pw,
                    "h": ph,
                    "b64": base64.b64encode(cand.read_bytes()).decode("ascii"),
                }
            )
    return layers


def build_platformer_sandbox_html(
    asset_dir: Path,
    out_html: Path | None = None,
    parallax_dir: Path | None = None,
) -> Path:
    """Generate a standalone HTML5 2D Platformer / Side-Scroller Physics Sandbox.

    Reads ``*_sheet.png`` and its companion ``*.json`` atlas from ``asset_dir``,
    auto-computes ``feetOffset`` so the sprite's boots stand flush on platforms,
    optionally base64-embeds 4 parallax layers from ``parallax_dir``, and writes
    ``<name>_platformer_sandbox.html`` (or ``out_html``).
    """
    asset_dir = Path(asset_dir).resolve()
    sheets = sorted(asset_dir.glob("*_sheet.png"))
    if not sheets:
        raise FileNotFoundError(f"No *_sheet.png found in {asset_dir}")
    sheet_path = sheets[0]

    title = sheet_path.stem.replace("_sheet", "")
    cand_json = sheet_path.with_name(f"{title}.json")
    atlas_path: Path | None = cand_json if cand_json.is_file() else None
    if atlas_path is None:
        other_jsons = [
            p for p in sorted(asset_dir.glob("*.json")) if p.name.lower() != "manifest.json"
        ]
        if other_jsons:
            atlas_path = other_jsons[0]

    sheet_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    with Image.open(sheet_path) as raw_im:
        im = raw_im.convert("RGBA")
        sheet_w, sheet_h = im.size
        atlas = json.loads(atlas_path.read_text(encoding="utf-8")) if atlas_path else None
        fw, fh, frames_list, tags = _parse_atlas_frames(atlas, sheet_w, sheet_h)
        feet_offset_px = _compute_feet_offset(im, frames_list, fh)

    parallax_layers = _load_parallax_layers(parallax_dir)
    html_path = Path(out_html) if out_html is not None else (asset_dir / f"{title}_platformer_sandbox.html")
    html_path.parent.mkdir(parents=True, exist_ok=True)

    meta_json = json.dumps(
        {
            "title": title,
            "fw": fw,
            "fh": fh,
            "feetOffset": feet_offset_px,
            "frames": frames_list,
            "tags": tags,
        }
    )
    parallax_json = json.dumps(parallax_layers)
    safe_title = html_lib.escape(title)

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PixelGen Platformer Sandbox — {safe_title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #100e17; color: #e6e3ed; font-family: Consolas, monospace;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 100vh; gap: 12px; padding: 16px; user-select: none;
  }}
  h1 {{ font-size: 16px; color: #a7c5f8; letter-spacing: 0.5px; }}
  .wrap {{
    border: 2px solid #353042; border-radius: 6px; overflow: hidden;
    box-shadow: 0 14px 44px rgba(0, 0, 0, 0.65);
  }}
  canvas {{
    display: block;
    image-rendering: pixelated;
    image-rendering: crisp-edges;
    cursor: crosshair;
  }}
  .hud {{
    display: flex; flex-wrap: wrap; justify-content: center; gap: 16px;
    font-size: 13px; color: #b9b2c9;
    background: #1b1722; padding: 8px 16px; border-radius: 6px; border: 1px solid #2e2938;
  }}
  .hud b {{ color: #7be399; }}
  .controls {{
    font-size: 12px; color: #8c849e; text-align: center; line-height: 1.8;
    max-width: 820px;
  }}
  .controls kbd {{
    background: #282334; color: #e6e3ed; padding: 2px 6px; border-radius: 4px;
    border: 1px solid #423b54;
  }}
</style>
</head>
<body>
  <h1>PixelArtGenerator 2D Platformer Sandbox — {safe_title} ({fw}x{fh})</h1>
  <div class="wrap"><canvas id="c" width="800" height="450"></canvas></div>
  <div class="hud">
    <div>State: <b id="hudState">idle</b></div>
    <div>Tag: <b id="hudTag">idle</b></div>
    <div>Frame: <b id="hudFrame">0</b></div>
    <div>Facing: <b id="hudFacing">right</b></div>
    <div>Zoom: <b id="hudZoom">3x</b></div>
    <div>Ground: <b id="hudGround">yes</b></div>
  </div>
  <div class="controls">
    <kbd>A</kbd>/<kbd>D</kbd> or <kbd>&larr;</kbd>/<kbd>&rarr;</kbd>: Run &nbsp;|&nbsp;
    <kbd>W</kbd>/<kbd>&uarr;</kbd>/<kbd>Space</kbd>: Jump &nbsp;|&nbsp;
    <kbd>S</kbd>/<kbd>&darr;</kbd>: Crouch &nbsp;|&nbsp;
    <kbd>F</kbd>/<kbd>J</kbd>/Click: Attack &nbsp;|&nbsp;
    <kbd>H</kbd>: Hit &nbsp;|&nbsp;
    <kbd>K</kbd>: Death (move to revive) &nbsp;|&nbsp;
    <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd>: Zoom (2x/3x/4x)
  </div>
<script>
const META = {meta_json};
const PARALLAX = {parallax_json}.map(layer => {{
  const im = new Image();
  im.src = "data:image/png;base64," + layer.b64;
  return {{ ...layer, img: im }};
}});

const sheetImg = new Image();
sheetImg.src = "data:image/png;base64,{sheet_b64}";

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
ctx.imageSmoothingEnabled = false;

const tagMap = {{}};
for (const t of META.tags) {{
  tagMap[t.name.toLowerCase()] = t;
}}

function findTag(candidates) {{
  for (const name of candidates) {{
    if (tagMap[name]) return {{ tag: tagMap[name], exact: name === candidates[0] }};
  }}
  return {{ tag: META.tags[0], exact: false }};
}}

const STATE_TAGS = {{
  idle: findTag(["idle", "idle_right", "idle_side", "stand", "walk", "walk_right", "run", "run_right"]),
  run: findTag(["run", "run_right", "run_side", "walk", "walk_right", "walk_side", "idle", "idle_right"]),
  walk: findTag(["walk", "walk_right", "walk_side", "run", "run_right", "idle", "idle_right"]),
  jump: findTag(["jump", "jump_right", "jump_up", "fall", "idle", "idle_right", "walk", "walk_right"]),
  fall: findTag(["fall", "fall_right", "jump_down", "jump", "idle", "idle_right", "walk", "walk_right"]),
  crouch: findTag(["crouch", "crouch_right", "duck", "idle", "idle_right", "walk", "walk_right"]),
  attack: findTag(["attack", "attack_right", "attack_side", "slash", "cast", "cast_right", "strike", "run", "walk", "walk_right", "idle"]),
  hit: findTag(["hit", "hurt", "damage", "hit_right", "idle", "idle_right", "walk", "walk_right"]),
  death: findTag(["death", "die", "dead", "death_right", "hit", "hurt", "idle", "idle_right", "walk", "walk_right"]),
}};

const GROUND_Y = 392;
const PLATFORMS = [
  {{ x: 96,  y: 312, w: 184, h: 20 }},
  {{ x: 320, y: 244, w: 192, h: 20 }},
  {{ x: 544, y: 176, w: 176, h: 20 }},
];

const GRAVITY = 1550;
const JUMP_VEL = -580;
const RUN_SPEED = 240;
const COYOTE_MAX = 0.12;
const JUMP_BUF_MAX = 0.10;
const FEET_FROM_TOP = (META.fh / 2) + META.feetOffset;

const player = {{
  x: 180,
  y: GROUND_Y,
  vx: 0,
  vy: 0,
  facing: 1,
  grounded: true,
  crouching: false,
  coyoteTimer: 0,
  jumpBuffer: 0,
  attacking: false,
  hitTimer: 0,
  dead: false,
  state: "idle",
  animIndex: 0,
  animTimer: 0,
}};

let zoom = META.fh >= 96 ? 2 : 3;
let keys = {{}};
let jumpHeld = false;

function setState(nextState, forceReset) {{
  if (forceReset || player.state !== nextState) {{
    player.state = nextState;
    player.animIndex = 0;
    player.animTimer = 0;
  }}
}}

function triggerAttack() {{
  if (player.dead || player.attacking) return;
  player.attacking = true;
  setState("attack", true);
}}

function triggerHit() {{
  if (player.dead) return;
  player.attacking = false;
  player.hitTimer = 0.32;
  player.vx = -player.facing * 120;
  if (player.grounded) {{
    player.vy = -170;
    player.grounded = false;
  }}
  setState("hit", true);
}}

function triggerDeath() {{
  player.dead = true;
  player.attacking = false;
  player.hitTimer = 0;
  player.vx = 0;
  setState("death", true);
}}

function revivePlayer() {{
  if (!player.dead) return;
  player.dead = false;
  player.hitTimer = 0;
  player.attacking = false;
  setState("idle", true);
}}

const MOVE_CODES = new Set([
  "KeyA", "KeyD", "KeyW", "KeyS",
  "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space",
]);

window.addEventListener("keydown", e => {{
  const c = e.code;
  if (c === "Space" || c === "ArrowUp" || c === "ArrowDown" || c === "ArrowLeft" || c === "ArrowRight") {{
    e.preventDefault();
  }}
  if (c === "Digit1" || c === "Numpad1") {{ zoom = 2; return; }}
  if (c === "Digit2" || c === "Numpad2") {{ zoom = 3; return; }}
  if (c === "Digit3" || c === "Numpad3") {{ zoom = 4; return; }}

  if (player.dead && MOVE_CODES.has(c)) {{
    revivePlayer();
  }}

  const wasDown = !!keys[c];
  keys[c] = true;

  if ((c === "KeyW" || c === "ArrowUp" || c === "Space") && !wasDown) {{
    player.jumpBuffer = JUMP_BUF_MAX;
    jumpHeld = true;
  }}
  if ((c === "KeyF" || c === "KeyJ") && !wasDown) {{
    triggerAttack();
  }}
  if (c === "KeyH" && !wasDown) {{
    triggerHit();
  }}
  if (c === "KeyK" && !wasDown) {{
    triggerDeath();
  }}
}});

window.addEventListener("keyup", e => {{
  const c = e.code;
  keys[c] = false;
  if (c === "KeyW" || c === "ArrowUp" || c === "Space") {{
    jumpHeld = false;
    if (player.vy < -220) {{
      player.vy *= 0.55;
    }}
  }}
}});

window.addEventListener("blur", () => {{
  keys = {{}};
  jumpHeld = false;
}});

canvas.addEventListener("mousedown", e => {{
  if (e.button === 0) {{
    if (player.dead) {{
      revivePlayer();
    }} else {{
      triggerAttack();
    }}
  }}
}});

function getFrameDurationSec(frameIdx) {{
  const fr = META.frames[frameIdx];
  const ms = (fr && fr.duration) ? fr.duration : 110;
  return Math.max(0.035, ms / 1000);
}}

function drawRetroBackground() {{
  const sky = ctx.createLinearGradient(0, 0, 0, GROUND_Y);
  sky.addColorStop(0, "#120f1c");
  sky.addColorStop(0.65, "#1a1628");
  sky.addColorStop(1, "#231d34");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Subtle retro pixel grid
  ctx.strokeStyle = "rgba(120, 108, 160, 0.14)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= canvas.width; gx += 32) {{
    ctx.beginPath();
    ctx.moveTo(gx + 0.5, 0);
    ctx.lineTo(gx + 0.5, GROUND_Y);
    ctx.stroke();
  }}
  for (let gy = 0; gy <= GROUND_Y; gy += 32) {{
    ctx.beginPath();
    ctx.moveTo(0, gy + 0.5);
    ctx.lineTo(canvas.width, gy + 0.5);
    ctx.stroke();
  }}

  // Subtle pixel horizon accents
  ctx.fillStyle = "rgba(167, 197, 248, 0.18)";
  const stars = [
    [64, 48], [148, 76], [232, 36], [356, 62], [448, 40],
    [540, 82], [652, 44], [736, 68], [296, 110], [612, 114],
  ];
  for (const [sx, sy] of stars) {{
    ctx.fillRect(sx, sy, 2, 2);
  }}
}}

function drawParallaxBackground() {{
  ctx.fillStyle = "#120f1c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = false;

  for (const layer of PARALLAX) {{
    if (!layer.img.complete || layer.w <= 0 || layer.h <= 0) continue;
    const drawH = canvas.height;
    const drawW = Math.max(1, Math.round(layer.w * (drawH / layer.h)));
    const rawOffset = player.x * layer.speed;
    const offset = ((rawOffset % drawW) + drawW) % drawW;
    for (let lx = -Math.round(offset); lx < canvas.width; lx += drawW) {{
      ctx.drawImage(layer.img, 0, 0, layer.w, layer.h, lx, 0, drawW, drawH);
    }}
  }}
}}

function drawBricksRect(rx, ry, rw, rh, capColor, fillColor, mortarColor, highlightColor) {{
  ctx.fillStyle = fillColor;
  ctx.fillRect(rx, ry, rw, rh);

  // Brick mortar pattern
  ctx.fillStyle = mortarColor;
  const brickH = 10;
  const brickW = 24;
  for (let by = ry + 4; by < ry + rh; by += brickH) {{
    ctx.fillRect(rx, by, rw, 1);
    const rowIdx = Math.floor((by - ry) / brickH);
    const stagger = (rowIdx % 2) * (brickW / 2);
    for (let bx = rx + stagger; bx < rx + rw; bx += brickW) {{
      ctx.fillRect(bx, by, 1, Math.min(brickH, ry + rh - by));
    }}
  }}

  // Top surface cap + crisp pixel highlight
  ctx.fillStyle = capColor;
  ctx.fillRect(rx, ry, rw, 4);
  ctx.fillStyle = highlightColor;
  ctx.fillRect(rx, ry, rw, 1);

  // Outer pixel outline
  ctx.strokeStyle = "#0b0910";
  ctx.lineWidth = 1;
  ctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);
}}

function drawLevelGeometry() {{
  // Solid ground floor
  drawBricksRect(
    0, GROUND_Y, canvas.width, canvas.height - GROUND_Y,
    "#4e6b58", "#2b2538", "#1d1828", "#7be399"
  );

  // 3 jumpable platforms
  for (const p of PLATFORMS) {{
    ctx.fillStyle = "rgba(0, 0, 0, 0.35)";
    ctx.fillRect(p.x + 3, p.y + p.h, p.w - 2, 5);
    drawBricksRect(
      p.x, p.y, p.w, p.h,
      "#5b6d8a", "#302a42", "#1e1a2b", "#a7c5f8"
    );
  }}
}}

function findSupportY(px, py) {{
  let best = GROUND_Y;
  for (const p of PLATFORMS) {{
    if (px >= p.x - 10 && px <= p.x + p.w + 10 && p.y >= py - 2 && p.y < best) {{
      best = p.y;
    }}
  }}
  return best;
}}

let last = performance.now();

function loop(now) {{
  const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
  last = now;

  // --- Input & Physics ---
  const moveLeft = !!(keys["KeyA"] || keys["ArrowLeft"]);
  const moveRight = !!(keys["KeyD"] || keys["ArrowRight"]);
  const crouchHeld = !!(keys["KeyS"] || keys["ArrowDown"]);

  if (player.hitTimer > 0) {{
    player.hitTimer = Math.max(0, player.hitTimer - dt);
  }}
  if (player.jumpBuffer > 0) {{
    player.jumpBuffer = Math.max(0, player.jumpBuffer - dt);
  }}

  if (!player.dead) {{
    const moveDir = (moveRight ? 1 : 0) - (moveLeft ? 1 : 0);
    player.crouching = player.grounded && crouchHeld && !player.attacking && player.hitTimer <= 0;

    if (player.hitTimer <= 0) {{
      if (player.crouching) {{
        player.vx *= Math.max(0, 1 - 14 * dt);
        if (Math.abs(player.vx) < 4) player.vx = 0;
      }} else if (moveDir !== 0) {{
        player.vx = moveDir * RUN_SPEED;
        player.facing = moveDir;
      }} else {{
        player.vx *= Math.max(0, 1 - 18 * dt);
        if (Math.abs(player.vx) < 4) player.vx = 0;
      }}
    }} else {{
      player.vx *= Math.max(0, 1 - 6 * dt);
    }}

    if (player.grounded) {{
      player.coyoteTimer = COYOTE_MAX;
    }} else {{
      player.coyoteTimer = Math.max(0, player.coyoteTimer - dt);
    }}

    if (player.jumpBuffer > 0 && player.coyoteTimer > 0 && player.hitTimer <= 0) {{
      player.vy = JUMP_VEL;
      player.grounded = false;
      player.crouching = false;
      player.coyoteTimer = 0;
      player.jumpBuffer = 0;
    }}
  }} else {{
    player.vx = 0;
    player.crouching = false;
  }}

  // Integrate velocity & gravity
  const prevY = player.y;
  player.vy += GRAVITY * dt;
  player.x += player.vx * dt;
  player.y += player.vy * dt;

  // Keep player inside horizontal bounds
  const margin = Math.max(20, Math.round((META.fw * zoom) * 0.22));
  if (player.x < margin) {{ player.x = margin; player.vx = 0; }}
  if (player.x > canvas.width - margin) {{ player.x = canvas.width - margin; player.vx = 0; }}

  // Platform one-way landing collision (only when descending)
  player.grounded = false;
  if (player.vy >= 0) {{
    for (const p of PLATFORMS) {{
      if (player.x >= p.x - 10 && player.x <= p.x + p.w + 10) {{
        if (prevY <= p.y + 4 && player.y >= p.y) {{
          player.y = p.y;
          player.vy = 0;
          player.grounded = true;
          break;
        }}
      }}
    }}
  }}

  // Solid ground floor collision
  if (player.y >= GROUND_Y) {{
    player.y = GROUND_Y;
    player.vy = 0;
    player.grounded = true;
  }}

  // --- Animation State Machine ---
  if (player.dead) {{
    setState("death", false);
  }} else if (player.hitTimer > 0) {{
    setState("hit", false);
  }} else if (player.attacking) {{
    setState("attack", false);
  }} else if (!player.grounded) {{
    setState(player.vy < 0 ? "jump" : "fall", false);
  }} else if (player.crouching) {{
    setState("crouch", false);
  }} else if (Math.abs(player.vx) > 12) {{
    setState("run", false);
  }} else {{
    setState("idle", false);
  }}

  const stateEntry = STATE_TAGS[player.state] || STATE_TAGS.idle;
  const activeTag = stateEntry.tag;
  const tagLen = Math.max(1, activeTag.to - activeTag.from + 1);
  const clampedIdx = Math.min(player.animIndex, tagLen - 1);
  const currentFrameIdx = Math.min(META.frames.length - 1, Math.max(0, activeTag.from + clampedIdx));

  // Advance animation timer
  const isOneShot = (player.state === "attack" || player.state === "death" || player.state === "hit");
  const isIdleFallback = (player.state === "idle" && !stateEntry.exact);
  if (!isIdleFallback) {{
    let frameDur = getFrameDurationSec(currentFrameIdx);
    if (player.state === "attack") frameDur = Math.min(frameDur, 0.085);
    player.animTimer += dt;
    if (player.animTimer >= frameDur) {{
      player.animTimer -= frameDur;
      if (isOneShot) {{
        if (player.animIndex < tagLen - 1) {{
          player.animIndex++;
        }} else if (player.state === "attack") {{
          player.attacking = false;
          player.animIndex = 0;
        }}
      }} else {{
        player.animIndex = (player.animIndex + 1) % tagLen;
      }}
    }}
  }} else {{
    player.animIndex = Math.min(1, tagLen - 1);
  }}

  const drawFrameIdx = Math.min(
    META.frames.length - 1,
    Math.max(0, activeTag.from + Math.min(player.animIndex, tagLen - 1))
  );
  const fr = META.frames[drawFrameIdx] || {{ x: 0, y: 0, w: META.fw, h: META.fh }};

  // --- Render ---
  if (PARALLAX.length > 0) {{
    drawParallaxBackground();
  }} else {{
    drawRetroBackground();
  }}
  drawLevelGeometry();

  // Dynamic contact shadow on nearest surface below feet
  const supportY = findSupportY(player.x, player.y);
  const airDist = Math.max(0, supportY - player.y);
  const shadowScale = Math.max(0.35, 1 - airDist / 260);
  ctx.fillStyle = "rgba(0, 0, 0, " + (0.36 * shadowScale).toFixed(2) + ")";
  ctx.beginPath();
  ctx.ellipse(
    Math.round(player.x),
    Math.round(supportY + 1),
    Math.round(7 * zoom * shadowScale),
    Math.max(2, Math.round(1.8 * zoom * shadowScale)),
    0, 0, Math.PI * 2
  );
  ctx.fill();

  // Draw character sprite with boot soles flush on player.y and automatic horizontal flip
  if (sheetImg.complete) {{
    const dw = fr.w * zoom;
    const dh = fr.h * zoom;
    const drawY = Math.round(player.y - FEET_FROM_TOP * zoom);

    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.translate(Math.round(player.x), 0);
    if (player.facing < 0) {{
      ctx.scale(-1, 1);
    }}

    // Subtle visual cues when fallback tags are used for crouch/hit/death
    if (player.dead && !STATE_TAGS.death.exact) {{
      ctx.globalAlpha = 0.65;
    }}
    if (player.hitTimer > 0 && Math.floor(now / 55) % 2 === 0) {{
      ctx.filter = "brightness(2.2) saturate(0.4)";
    }}

    ctx.drawImage(
      sheetImg,
      fr.x, fr.y, fr.w, fr.h,
      Math.round(-dw / 2), drawY, dw, dh
    );
    ctx.restore();

    // Red hit flash tint overlay
    if (player.hitTimer > 0 && Math.floor(now / 55) % 2 === 1) {{
      ctx.save();
      ctx.fillStyle = "rgba(255, 80, 96, 0.22)";
      ctx.fillRect(Math.round(player.x - dw / 2), drawY, dw, dh);
      ctx.restore();
    }}
  }}

  // HUD update
  document.getElementById("hudState").textContent = player.state;
  document.getElementById("hudTag").textContent = activeTag.name;
  document.getElementById("hudFrame").textContent = drawFrameIdx;
  document.getElementById("hudFacing").textContent = player.facing > 0 ? "right" : "left";
  document.getElementById("hudZoom").textContent = zoom + "x";
  document.getElementById("hudGround").textContent = player.grounded ? "yes" : "air";

  requestAnimationFrame(loop);
}}

requestAnimationFrame(loop);
</script>
</body>
</html>
"""

    html_path.write_text(html_doc, encoding="utf-8")
    return html_path
