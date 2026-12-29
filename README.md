<p align="center">
  <img src="assets/icon/pixelgen_forge.png" alt="PixelGen Forge Icon" width="112" />
</p>

# PixelArtGenerator (`pixelgen` / PixelGen Forge)

[![Support on Ko-fi](https://img.shields.io/badge/Support_on-Ko--fi-ff5e5b?style=flat-square&logo=ko-fi&logoColor=white)](https://ko-fi.com/havidorgeir)
[![Monobank Jar](https://img.shields.io/badge/Monobank-Jar-111111?style=flat-square)](https://send.monobank.ua/jar/6hBuKEWiqF)

An autonomous, data-driven pipeline for generating **true game-ready pixel art** — not downscaled blurry AI images.

### Quick Start for Non-Programmers (Windows — No Terminal Required)

1. Click **`Code` → `Download ZIP`** on GitHub and extract anywhere (e.g. `C:\PixelArtGenerator`).
2. Double-click **`Start_PixelGen_Forge.bat`** (auto-installs dependencies on first launch and opens the desktop studio; use **`Start_PixelGen_Forge_Browser.bat`** to open in your browser).
3. **Already works 100% locally with 0 GPU and NO Aseprite:** VFX Forge, 4-Layer Parallax, Oklab Palette Swap, 2D Normal Maps, Level Painter (Tiled `.tmj`), Local Rig, Side-View 2D from your own PNG, and direct exports to **Unreal Engine 5 Paper2D, Godot 4, and Unity**.
4. **Want AI Sprite Generation too? (Optional, NVIDIA 8GB+ GPU):**
   - Download official **[ComfyUI Windows Portable](https://github.com/comfyanonymous/ComfyUI/releases/latest)** and extract it.
   - Click **`🩺 Setup`** in the top bar of PixelGen Forge → click **`🔍 Auto-Detect`** (or paste your ComfyUI folder) → click **`⬇ Download Required Models`** to automatically fetch and place the models into the right folders.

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

| Instant 0-GPU Palette Swap (`Nearest` & `Ramp` Oklab Recolor) |
| :---: |
| ![Palette Swap Showcase](docs/images/palette_swap_showcase.png) |

| 0-GPU 2D Normal Map & Dynamic Torchlight (UE5 / Godot 4 / Unity Ready) |
| :---: |
| ![2D Normal Map Showcase](docs/images/normal_map_lighting_showcase.png) |

| 0-GPU Pixel VFX Forge (`explosion`, `slash_arc`, `portal`, `lightning`) | 0-GPU 4-Layer Seamless Parallax Backgrounds |
| :---: | :---: |
| ![VFX Forge Showcase](docs/images/vfx_forge_showcase.png) | ![Parallax Showcase](docs/images/parallax_showcase.png) |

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
- **0%-morphing procedural animations** — `idle`, `walk`, `hit`, `death`, 4- and 8-directional walk cycles (`walk_down`..`walk_up_left`), 4/8-directional combat (`attack_*` / `cast_*`), and looping environment animations (`flame`, `fireflies`, `sway`, `float`, `water`) generated deterministically in ~50 ms without inventing a single off-palette pixel.
- **Modular Weapon Sockets (`pixelgen equip`)** — generate characters unarmed and weapons separately (`--archetype weapon_prop`), then snap any weapon onto detected hand sockets across all 4 or 8 directions with automatic front/back Z-order, zero-mixel integer transforms, and exported JSON socket coordinates.
- **Seamless 3×3 RPG Autotile Tilesets (`pixelgen tileset`)** — mathematically seamless 2×2 macro-tiles via half-offset wrap + pure-layer cross-seam inpaint, unified indexed palettes, and 8×6 demo maps.
- **Native Game-Engine Exporters (`pixelgen export`)** — one-click export into **Unreal Engine 5 Paper2D** (`.paper2dsprites` + `import_to_ue5.py` auto-building `UPaperFlipbook` / `UPaperTileSet` with `TF_NEAREST` & `TMGS_NO_MIPMAPS`), **Godot 4** (`SpriteFrames.tres` + `TileSet.tres` with 3×3 terrain peering bits), and **Unity** (`TextureImporter` `.png.meta` with Point filter & Multiple bottom-up slices).
- **Local Retro Web UI (`pixelgen ui` or `Start_PixelGen_Forge.bat`)** — zero-build FastAPI + Vanilla JS retro pixel-art studio (`Forge` / `Gallery` / `Batch` / `Sandbox`) featuring live integer-zoom animated viewport, clickable timeline strip, **`Compare`** (`Raw` vs `Sanitized`), **`💡 Light`** dynamic 2D normal-map torchlight preview, **`✏ Fix`** 1px palette-locked pixel editor, instant 0-GPU Re-Rig (`flame`/`fireflies`/`sway`/`float`/`water`/`bounce`/`pulse`) & Palette Swap, Gallery Pro (`ZIP`/`Rename`/`Delete`), 8-language UI (`EN/UK/RU/ES/DE/FR/ZH/JA`), auto holiday calendar themes with per-holiday opt-out, and custom `.json` theme upload/export.
- **Interactive Level Painter & Playable HTML5 Sandbox (`pixelgen play`)** — paint 3×3 autotiles live (`Edit Map (E)`), place/remove Y-sorted animated props, export to **Tiled (`.tmj`)**, and immediately playtest with `WASD` + `Space` combat.
- **0-GPU 2D Normal Map Generator (`src/pixelgen/sanitizer/normals.py`)** — synthesizes tangent-space pixel-art normal maps (`*_normal.png`) from alpha-distance bevels + Oklab Sobel micro-relief, auto-imported by UE5 (`TC_NORMALMAP`), Godot 4, and Unity exporters.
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

### 1-Click Launch on Windows (No Programming Required!)
1. Download or clone this repository.
2. Double-click **`Start_PixelGen_Forge.bat`** — on first run it automatically installs `uv` + Python dependencies, starts the local studio server, and opens **PixelGen Forge** as a clean standalone desktop app window!
3. Prefer a regular browser tab? Double-click **`Start_PixelGen_Forge_Browser.bat`**.
4. Want a Desktop shortcut with the pixel-art anvil icon? Double-click **`Create_Desktop_Shortcut.bat`**.

### Developer CLI Quickstart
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

# 10. Export directly to Unreal Engine 5 (Paper2D), Godot 4 (.tres), or Unity (.png.meta)
uv run pixelgen export output/paladin_8dir_combat --engine unreal
uv run pixelgen export output/paladin_8dir_combat --engine godot
uv run pixelgen export output/paladin_8dir_combat --engine unity --ppu 64

# 11. Launch PixelGen Forge local retro pixel-art Web UI (http://127.0.0.1:8765)
uv run pixelgen ui

# 12. Generate 0-GPU Pixel VFX, 4-Layer Parallax Backgrounds, Crisp Animated GIFs, or Master Texture Atlases
uv run pixelgen vfx explosion --name fx_explosion --size 48 --frames 8 --palette vampire_32
uv run pixelgen parallax --name bg_nordic --palette gothic_night_16 --width 256 --height 128
uv run pixelgen gif output/paladin_8dir_combat --tag walk_down --scale 6
uv run pixelgen pack output/paladin_8dir_combat output/fx_explosion --name game_master_atlas
```

---

## Current R&D Focus

This project is actively developed in the open (and documented as a devlog series). Recently shipped & next up:
- **Multi-view 3D consistency (`--use-3d --dirs 8`)**: Hunyuan3D-2.0 meshes + Front+Back orthographic color projection (`src/pixelgen/mesh3d.py`) + Cross-View Self-Attention + per-band Oklab color-locking (Head / Torso / Legs).
- **Native Game-Engine Exporters (`pixelgen export --engine unreal|godot|unity`)**: Paper2D `.paper2dsprites` + `import_to_ue5.py`, Godot 4 `SpriteFrames`/`TileSet` `.tres`, and Unity Point-filtered `.png.meta`.
- **PixelGen Forge Web UI (`pixelgen ui`)**: retro 3-pane studio with live animated viewport, 0-GPU Re-Rig (`flame`/`fireflies`/`sway`/`float`/`water`) & Palette Swap, 8-language i18n, and customizable holiday/JSON themes.
- **Next up**: interactive Level Painter inside the Sandbox tab and Batch Queue manager in the Web UI.

---

## Project Structure

```text
PixelArtGenerator/
├── assets/palettes/          # .hex palette definitions (vampire_32, valhalla_*, gothic_night_16, downwell_3, gameboy_4)
├── docs/images/              # Curated README showcase previews
├── presets/styles/           # Data-driven YAML style & model presets
├── presets/themes/           # Custom retro Web UI JSON themes (e.g. cyber_dos.json)
├── src/pixelgen/
│   ├── aseprite/             # Headless Aseprite CLI wrapper + Lua packing script
│   ├── comfy/                # Resilient ComfyUI launcher, HTTP client (auto-retry/free_vram) & workflows
│   ├── sanitizer/            # Virtual grid detector, Oklab palette engine & swap, walk/combat/env animators, sockets, tilesets
│   ├── web/                  # Local PixelGen Forge Web UI (FastAPI backend + retro Vanilla JS studio)
│   ├── exporters.py          # Native Unreal Engine 5 Paper2D, Godot 4 (.tres), and Unity (.png.meta) exporters
│   ├── mesh3d.py             # Pure-Python (trimesh + NumPy) orthographic 3D contour & color projection renderer
│   ├── zero123.py            # Optional local Zero123++ v1.2 multi-view synthesis bridge
│   ├── sandbox.py            # Standalone zero-dependency HTML5 WASD + combat + Y-sorted props preview generator
│   ├── runner.py             # Unified PipelineRunner shared by CLI, Web UI, and batch manifests
│   ├── batch.py              # YAML batch manifest loader & runner
│   └── cli.py                # Thin command-line facade
├── tests/                    # Unit & invariant test suite (pytest)
└── bestiary.example.yaml     # Example multi-asset batch manifest
```

---

## Running Tests

```bash
uv run pytest -v
```
