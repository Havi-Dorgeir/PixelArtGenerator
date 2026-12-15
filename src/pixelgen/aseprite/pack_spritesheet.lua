-- Headless Aseprite packager invoked by pixelgen via:
--   Aseprite.exe -b --script pack_spritesheet.lua --script-param manifest=<path>

local manifest_path = app.params["manifest"]
if not manifest_path or manifest_path == "" then
  error("Missing required --script-param manifest=<path>")
end

local f = io.open(manifest_path, "r")
if not f then
  error("Cannot open manifest file: " .. tostring(manifest_path))
end
local raw_json = f:read("*a")
f:close()

local manifest = json.decode(raw_json)
if not manifest then
  error("Failed to decode manifest JSON")
end

local function hex_to_color(hex)
  local clean = hex:gsub("^#", "")
  local r = tonumber(clean:sub(1, 2), 16)
  local g = tonumber(clean:sub(3, 4), 16)
  local b = tonumber(clean:sub(5, 6), 16)
  return Color{ r = r, g = g, b = b, a = 255 }
end

local sprite = Sprite(manifest.width, manifest.height, ColorMode.RGB)
sprite.layers[1].name = "Sprite"

-- Build palette with index 0 reserved for transparency, 1..N for game palette
local pal_list = manifest.palette_hex or {}
local pal = Palette(#pal_list + 1)
pal:setColor(0, Color{ r = 0, g = 0, b = 0, a = 0 })
for i, hex in ipairs(pal_list) do
  pal:setColor(i, hex_to_color(hex))
end
sprite:setPalette(pal)

-- Populate frames
local frames = manifest.frames or {}
if #frames == 0 then
  error("Manifest contains no frames")
end

for i, frame_path in ipairs(frames) do
  if i > 1 then
    sprite:newEmptyFrame()
  end
  local img = Image{ fromFile = frame_path }
  if not img then
    error("Failed to load frame image: " .. tostring(frame_path))
  end
  sprite:newCel(sprite.layers[1], sprite.frames[i], img, Point(0, 0))
end

-- Apply animation tags and frame durations (manifest uses 0-based indices)
for _, anim in ipairs(manifest.animations or {}) do
  local from_f = anim.from_frame + 1
  local to_f = anim.to_frame + 1
  local dur_sec = (anim.duration_ms or 150) / 1000.0
  for idx = from_f, to_f do
    sprite.frames[idx].duration = dur_sec
  end
  local tag = sprite:newTag(from_f, to_f)
  tag.name = anim.name
end

-- Convert to authentic Indexed color mode (transparent color = index 0)
app.activeSprite = sprite
app.command.ChangePixelFormat{ format = "indexed", dithering = "none" }
sprite.transparentColor = 0

-- Save native .aseprite
sprite:saveAs(manifest.output_aseprite)

-- Export horizontal spritesheet PNG + JSON atlas for game engines
app.command.ExportSpriteSheet{
  ui = false,
  askOverwrite = false,
  type = SpriteSheetType.HORIZONTAL,
  textureFilename = manifest.output_sheet_png,
  dataFilename = manifest.output_atlas_json,
  dataFormat = SpriteSheetDataFormat.JSON_ARRAY,
  listLayers = false,
  listTags = true,
  listSlices = false,
}

sprite:close()
