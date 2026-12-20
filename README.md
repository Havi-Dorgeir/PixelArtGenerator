# PixelArtGenerator (`pixelgen`)

An autonomous, data-driven pipeline for generating **true game-ready pixel art** — not downscaled blurry AI images.

`pixelgen` combines local diffusion (**ComfyUI** + SDXL + `pixel-art-xl`), deterministic pixel-grid reconstruction (**`PixelSanitizer`**), zero-morphing procedural kinematics, and **headless Aseprite CLI** export to produce clean, indexed `.aseprite` files, horizontal spritesheets, and JSON game atlases straight from a prompt or a YAML manifest.

---

## Showcase

All sprites below were generated end-to-end by `pixelgen` with **zero manual cleanup**, strict indexed palettes, binary alpha, and 0% frame-to-frame face/armor morphing:

| Vampire Walk Cycle (64×64) | Skeleton Knight (Batch YAML, 64×64) |
| :---: | :---: |
| ![Vampire Walk](docs/images/vampire_walk.png) | ![Skeleton Knight](docs/images/skeleton_knight_walk.png) |

| Strict 3-Color Downwell Style (`--palette-mode strict`) | Composable Suite (`idle` + `walk` + `hit` + `death`) |
| :---: | :---: |
| ![Viking 3-Color](docs/images/viking_downwell_3color.png) | ![Viking Animation Suite](docs/images/viking_anim_suite.png) |

---

## Why This Exists

Most "AI pixel art" tools fail in real game engines for four reasons:
1. **Mixels** — inconsistent pixel sizes from fractional rescaling.
2. **Dirty alpha** — semi-transparent anti-aliased fringe pixels around silhouettes.
3. **Uncontrolled color counts** — thousands of near-identical RGB gradients instead of an indexed palette.
4. **Animation boiling** — generating animation frames via diffusion makes faces, buttons, and weapons melt between frames.

`pixelgen` enforces hard pixel-art invariants mathematically in Python before packing every asset into a real Aseprite file:
- **Exact integer pixel grid** via autocorrelation virtual-grid detection (with harmonic-aliasing protection) and `1:1` native grid snapping (`scale <= 1.0`).
- **Binary alpha (`0` or `255`)** via semantic matting (`rembg` / `isnet-general-use`) + orphan/island cleanup.
- **3-mode Oklab palette engine:**
  - `strict` — locks strictly to your palette (even 2–3 colors like `downwell_3` or `gameboy_4`, with optional 2×2 Bayer dithering).
  - `expandable` — keeps your base palette and adds extra colors up to `--max-colors` *only* when an accent color exceeds `--expand-threshold` in Oklab space.
  - `auto` — builds a clean adaptive indexed palette from the sprite.
- **0%-morphing procedural animations** — `idle`, `walk`, `hit`, `death`, 4-directional walk cycles (`walk_down`, `walk_up`, `walk_right`, `walk_left`), and 4-directional combat animations (`attack_*` / `cast_*`) generated deterministically in ~50 ms without inventing a single off-palette pixel.
- **Modular Weapon Sockets (`pixelgen equip`)** — generate characters unarmed and weapons separately (`--archetype weapon_prop`), then snap any weapon onto detected hand sockets across all 4 directions with automatic front/back Z-order, zero-mixel integer transforms, and exported JSON socket coordinates.
- **Playable HTML5 Sandbox (`pixelgen play`)** — bundles any exported spritesheet + JSON atlas into a zero-dependency standalone `*_sandbox.html` so you can immediately walk (`WASD`) and attack/cast (`Space` / click) in your browser.
- **Native Aseprite export** — writes indexed `.aseprite` files (index 0 = transparency) with animation tags & frame durations, plus `_sheet.png`, `.json` atlas (with `sockets`), and nearest-neighbor previews.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["CLI / batch.yaml<br/>+ presets/styles/*.yaml"] --> B["ComfyUI (Local)<br/>SDXL + pixel-art-xl<br/>(Optional: Hunyuan3D-2.0 + Depth)"]
    B --> C["PixelSanitizer<br/>rembg -> Virtual Grid Snap<br/>-> Oklab Palette -> Outline"]
    C --> D["Procedural Kinematics<br/>idle / walk / hit / death<br/>& 4-dir walk cycles"]
    D --> E["Headless Aseprite CLI<br/>.aseprite + _sheet.png<br/>+ .json atlas"]
```

Everything is **data-driven**:
- **`presets/styles/*.yaml`** define checkpoints, LoRA chains, samplers, resolutions, prompt wrappers, and default palette policies (`snes_topdown`, `downwell_3color`, `sidescroller_gothic`). Add new art styles without touching Python.
- **`assets/palettes/*.hex`** store reusable palettes (`vampire_32`, `downwell_3`, `gameboy_4`).
- **`bestiary.example.yaml`** lets you batch-generate an entire cast of characters and props in one command.

---

## Requirements

- **Python 3.12+** & [`uv`](https://docs.astral.sh/uv/)
- **NVIDIA GPU with 8 GB+ VRAM** (tested on RTX 3070 8 GB + 64 GB RAM)
- **Local [ComfyUI](https://github.com/comfyanonymous/ComfyUI)** (auto-started by `pixelgen`) with:
  - `sd_xl_base_1.0.safetensors`
  - `pixel-art-xl.safetensors` (LoRA)
  - `controlnet-scribble-sdxl-1.0.safetensors` & `controlnet-depth-sdxl-1.0.safetensors`
  - `ip-adapter-plus_sdxl_vit-h.safetensors` + `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` (`ComfyUI_IPAdapter_plus`)
  - *(Optional, for `--use-3d`)* `hunyuan3d-dit-v2_fp16.safetensors`
- **[Aseprite](https://www.aseprite.org/)** installed locally (used headlessly via CLI)

Configure paths in [`src/pixelgen/config.py`](src/pixelgen/config.py) if your ComfyUI or Aseprite directories differ from the defaults.

---

## Quickstart

```bash
# Install dependencies
uv sync

# List available YAML style presets and archetypes
uv run pixelgen list-styles
uv run pixelgen list-archetypes

# 1. Generate a character with a full animation suite (idle + walk + hit + death) in one .aseprite
uv run pixelgen hero "armored viking warrior" --name viking --style snes_topdown --animations idle,walk,hit,death

# 2. Generate a strict 3-color prop (Downwell style: black, white, red)
uv run pixelgen generate "gothic skull relic" --name skull --style downwell_3color --archetype static_prop --size 32

# 3. Batch-generate an entire bestiary from YAML
uv run pixelgen batch bestiary.example.yaml

# 4. Re-palette & procedurally animate an existing PNG offline (0 GPU required)
uv run pixelgen walk-rig output/viking/viking_raw.png --name viking_3c --palette downwell_3 --palette-mode strict --dither --animations idle,walk,hit,death

# 5. 4- or 8-directional walk cycle (--dirs 4|8) with 3D Front+Back color projection
uv run pixelgen walk-4dir output/viking/viking_raw.png "armored viking warrior" --name viking_8dir --size 64 --candidates 2 --use-3d --dirs 8

# 6. Convert any photo, concept art, 3D render, or sketch into true pixel art via Img2Img
uv run pixelgen img2img concept_art.jpg "medieval plate knight with heraldic shield" --name knight_px --size 96 --denoise 0.45 --lock-shape --animations idle,walk

# 7. Generate a standalone weapon prop & equip it with 4/8-dir combat animations (0 GPU for equip!)
uv run pixelgen generate "glowing holy silver broadsword" --name holy_sword --archetype weapon_prop --size 32
uv run pixelgen equip output/paladin_8dir output/holy_sword/holy_sword_sheet.png --name paladin_8dir_combat --combat slash

# 8. Generate a seamless 3x3 RPG autotile tileset (base + overlay)
uv run pixelgen tileset "flat top-down dark blue-slate cobblestone pavement" --overlay "flat top-down dark midnight pine moss" --name gothic_courtyard --style gothic_night --tile-size 32

# 9. Launch a standalone playable 8-dir WASD + Space/Click HTML5 sandbox on your live tileset
uv run pixelgen play output/paladin_8dir_combat --tileset output/gothic_courtyard --open
```

---

## Current R&D Focus

This project is actively developed in the open (and documented as a devlog series). Recently shipped & next up:
- **Multi-view 3D consistency (`--use-3d --3d-mode depth|zero123`)**: Hunyuan3D-2.0 meshes + pure-Python orthographic depth rendering (`src/pixelgen/mesh3d.py`) + Cross-View Self-Attention + per-band Oklab color-locking (Head / Torso / Legs) to prevent palette drift across turnarounds.
- **Modular Weapon Sockets & 4-Dir Combat (`pixelgen equip --combat slash|cast`)**: zero-mixel 90° weapon swings, tapered pixel crescent smears, and staff magic bursts sampled strictly from the weapon's own pixels.
- **Next up**: seamless autotiling pixel tilesets (3×3 bitmask Wang/Blob tiles) and direct Godot / Unity importer scripts.

---

## Project Structure

```text
PixelArtGenerator/
├── assets/palettes/          # .hex palette definitions (vampire_32, downwell_3, gameboy_4)
├── docs/images/              # Curated README showcase previews
├── presets/styles/           # Data-driven YAML style & model presets
├── src/pixelgen/
│   ├── aseprite/             # Headless Aseprite CLI wrapper + Lua packing script
│   ├── comfy/                # ComfyUI launcher, HTTP client, workflow builders & 2D templates
│   ├── sanitizer/            # Virtual grid detector, Oklab 3-mode palette engine, walk/combat animators, sockets
│   ├── mesh3d.py             # Pure-Python (trimesh + NumPy) orthographic 3D contour & depth renderer
│   ├── zero123.py            # Optional local Zero123++ v1.2 multi-view synthesis bridge
│   ├── sandbox.py            # Standalone zero-dependency HTML5 WASD + combat preview generator
│   ├── runner.py             # Unified PipelineRunner shared by CLI and batch manifests
│   ├── batch.py              # YAML batch manifest loader & runner
│   └── cli.py                # Command-line interface
├── tests/                    # Unit & invariant test suite (pytest)
└── bestiary.example.yaml     # Example multi-asset batch manifest
```

---

## Running Tests

```bash
uv run pytest -v
```
