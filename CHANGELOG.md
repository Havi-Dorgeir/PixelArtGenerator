# Changelog

All notable changes to **PixelArtGenerator (`pixelgen` / PixelGen Forge)** are documented here.

## [2.0.0] — 2026-12-25

### Added
- **Pixel VFX Forge (0 GPU, 7 procedural effects)** — `src/pixelgen/sanitizer/vfx.py`, `pixelgen vfx`, and Web UI `VFX & BG` tab: `explosion`, `hit_spark`, `slash_arc`, `magic_nova`, `portal`, `heal_aura`, and `lightning` with strict binary alpha and Oklab palette mapping.
- **4-Layer Seamless Parallax Background Builder (0 GPU)** — `src/pixelgen/sanitizer/parallax.py`, `pixelgen parallax`, and live multi-speed scrolling preview in Web UI (`layer_0_sky`, `layer_1_mountains`, `layer_2_forest`, `layer_3_foreground`).
- **Master Texture Atlas Packer** — `src/pixelgen/sanitizer/atlas.py`, `pixelgen pack`, and Gallery `📦 Pack Atlas` button (shelf-packs multiple assets into one power-of-two RGBA atlas + JSON for 1-draw-call rendering).
- **Crisp Animated GIF Exporter** — `pixelgen gif` and `🎬 GIF` button in Web UI (nearest-neighbor integer scaling, zero ghosting, per-frame ms durations).
- **Onion Skinning (`👻 Onion`)** in the Web UI Live Viewport & Quick Pixel Fix editor (red previous frame + cyan next frame overlay).

## [1.0.0] — 2026-12-25

### Added
- **PixelGen Forge Local Retro Web UI (`pixelgen ui`):**
  - Authentic retro pixel-bevel 3-pane studio (`Forge`, `Gallery`, `Batch`, `Sandbox`) built on FastAPI + zero-build Vanilla JS.
  - **8-language UI (`EN`, `UK`, `RU`, `ES`, `DE`, `FR`, `ZH`, `JA`)** with automatic browser locale detection.
  - **Auto Holiday Calendar Theme Engine** (`New Year`, `Christmas`, `Halloween`, `Lunar New Year`, `Eid`, `Sakura`, `Retro Forge Dark`, `Retro Parchment Light`) with per-holiday opt-out checkboxes, toggleable 2×2 pixel seasonal effects, and **custom `.json` theme upload/export** (includes `presets/themes/cyber_dos.json`).
  - **Gallery Pro:** instant `Rename`, `Delete`, `Download .zip`, and `Compare` (`Raw SDXL` vs `Sanitized`) mode.
  - **Batch Queue tab:** edit & run YAML batch manifests with live stdout console streaming.
  - **Quick Pixel Fix (`✏ Fix`):** 1px palette-locked brush, RMB eraser (`alpha=0`), `Alt+Click` eyedropper, `Ctrl+Z` undo, and direct `Save Frame` to `*_sheet.png`.
  - **0-GPU Palette Swap (`Nearest` / `Ramp` Oklab)** right inside the Asset & Export dock.
- **2D Normal Map Generator (`src/pixelgen/sanitizer/normals.py`):**
  - Pure-NumPy tangent-space normal map synthesis (`*_normal.png`, `#8080FF` neutral) combining alpha-distance bevel cushions with Oklab lightness Sobel micro-relief.
  - Real-time interactive **2D Torchlight Preview (`💡 Light`)** in the Web UI viewport.
- **Interactive Level Painter (`src/pixelgen/sandbox.py`):**
  - Live `Edit Map (E)` ↔ `Play Mode` toggle inside the HTML5 sandbox with real-time 3×3 autotile bitmask painting, Y-sorted prop placement/removal, and **Tiled `.tmj` JSON map export**.
- **Native Game-Engine Exporters (`pixelgen export`):**
  - **Unreal Engine 5 (Paper2D):** `.paper2dsprites` + `import_to_ue5.py` auto-setting `TF_NEAREST`/`TMGS_NO_MIPMAPS`, building `UPaperFlipbook`/`UPaperTileSet`, and importing companion `*_normal.png` as `TC_NORMALMAP`.
  - **Godot 4:** `SpriteFrames.tres` + `TileSet.tres` (with 3×3 terrain peering bits) + companion normal maps & sockets.
  - **Unity:** `TextureImporter` `.png.meta` (Point filter, Multiple bottom-up slices, customizable PPU).
- **Expanded 0-GPU Procedural Animations:**
  - `flame`, `fireflies`, `sway` (frozen trunk wind sway), `float`, `water` (toroidal seamless ripples), `bounce` (integer squash-and-stretch), and `pulse`.
- **Core Reliability & Architecture:**
  - `isolate_primary_object` for `static_prop`, smart Oklab specular-vs-gap hole discrimination, `ComfyClient` VRAM flush (`free_vram`) & auto-reconnect retries, and unified `PipelineRunner` (`RecipeMode.EQUIP`, `RecipeMode.TILESET`).
- **One-Click Windows Launcher:** `Start_PixelGen_Forge.bat`.
