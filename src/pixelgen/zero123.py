"""Local Zero123++ v1.2 Multi-View Diffusion runner (Path B — Reference-Attention 3D views).

Runs `sudo-ai/zero123plus-v1.2` (~3.4 GB VRAM, ~12s on RTX 3070) in an isolated subprocess
using ComfyUI's CUDA Python venv so 100% of VRAM is released before SDXL refinement.

Zero123++ v1.2 outputs a 640x960 (2x3 grid of 320x320) multi-view sheet:
  (0, 0):  30 deg az, +20 deg elev (Front-Right 3/4)
  (0, 1):  90 deg az, -10 deg elev (Side Right)
  (1, 0): 150 deg az, +20 deg elev (Back-Right 3/4)
  (1, 1): 210 deg az, -10 deg elev (Back-Left 3/4)
  (2, 0): 270 deg az, +20 deg elev (Side Left, top-down +20 deg — mirrors to Side Right!)
  (2, 1): 330 deg az, -10 deg elev (Front-Left 3/4)
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from PIL import Image, ImageOps

from pixelgen.config import PipelineConfig

DEFAULT_COMFY_DIR = PipelineConfig().comfy_dir
ZERO123_MODEL_DIR = DEFAULT_COMFY_DIR / "models" / "zero123plus-v1.2"
ZERO123_CUSTOM_PIPELINE = "sudo-ai/zero123plus-pipeline"

_WORKER_SCRIPT = r"""
import os, sys
from pathlib import Path
import torch
from PIL import Image
from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler

in_path = Path(sys.argv[1])
out_grid_path = Path(sys.argv[2])
model_dir = Path(sys.argv[3])
seed = int(sys.argv[4])
steps = int(sys.argv[5])

# Use local downloaded model directory on SSD (fallback to HF hub ID if not present)
src = str(model_dir) if model_dir.is_dir() else "sudo-ai/zero123plus-v1.2"
pipe = DiffusionPipeline.from_pretrained(
    src,
    custom_pipeline="sudo-ai/zero123plus-pipeline",
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
    pipe.scheduler.config, timestep_spacing="trailing"
)
pipe.to("cuda:0")

cond = Image.open(in_path).convert("RGB")
gen = torch.Generator(device="cuda:0").manual_seed(seed)
result = pipe(cond, num_inference_steps=steps, generator=gen).images[0]
out_grid_path.parent.mkdir(parents=True, exist_ok=True)
result.save(out_grid_path, format="PNG")
print("ZERO123_OK", out_grid_path)
"""


def slice_zero123_grid(grid_img: Image.Image) -> dict[str, Image.Image]:
    """Slice a 2x3 Zero123++ v1.2 grid (640x960) into named 320x320 angle tiles."""
    w, h = grid_img.size
    tw, th = w // 2, h // 3
    tiles = {
        "az30_p20": grid_img.crop((0, 0, tw, th)),
        "az90_m10": grid_img.crop((tw, 0, tw * 2, th)),
        "az150_p20": grid_img.crop((0, th, tw, th * 2)),
        "az210_m10": grid_img.crop((tw, th, tw * 2, th * 2)),
        "az270_p20": grid_img.crop((0, th * 2, tw, th * 3)),
        "az330_m10": grid_img.crop((tw, th * 2, tw * 2, th * 3)),
    }
    # In Zero123++ v1.2, tile (2,0) (az270_p20) already faces RIGHT with +20 deg top-down elevation!
    tiles["side_right_topdown"] = tiles["az270_p20"]
    return tiles


def run_zero123_multiview(
    ref_square_png: Path,
    out_dir: Path,
    seed: int = 42,
    steps: int = 36,
    comfy_dir: Path = DEFAULT_COMFY_DIR,
) -> dict[str, Path]:
    """Run Zero123++ v1.2 in ComfyUI's CUDA venv and save the 6-view grid + extracted side tiles."""
    py_exe = comfy_dir / ".venv" / "Scripts" / "python.exe"
    if not py_exe.is_file():
        raise FileNotFoundError(f"CUDA Python venv not found at {py_exe}")

    out_dir.mkdir(parents=True, exist_ok=True)
    grid_path = out_dir / "zero123_grid.png"
    model_dir = comfy_dir / "models" / "zero123plus-v1.2"

    env = os.environ.copy()
    env["HF_HOME"] = str(comfy_dir / "models" / "huggingface")

    proc = subprocess.run(
        [str(py_exe), "-c", _WORKER_SCRIPT, str(ref_square_png), str(grid_path), str(model_dir), str(seed), str(steps)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0 or not grid_path.is_file():
        raise RuntimeError(
            f"Zero123++ failed (rc={proc.returncode}):\nSTDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
        )

    grid_img = Image.open(grid_path).convert("RGBA")
    tiles = slice_zero123_grid(grid_img)
    saved: dict[str, Path] = {"grid": grid_path}
    for key in ("az90_m10", "az270_p20", "side_right_topdown"):
        p = out_dir / f"zero123_{key}.png"
        tiles[key].save(p, format="PNG")
        saved[key] = p
    return saved
