"""ComfyUI headless API client, workflow builders, and 2D pose templates."""

from .client import ComfyClient
from .launcher import ensure_comfy_running
from .templates import (
    ARCHETYPES,
    SpriteArchetype,
    classify_weapon_type,
    ensure_default_templates,
    extract_front_outer_contour,
    generate_matched_side_silhouette,
    generate_single_frame_walk_poses,
    generate_turnaround_view_silhouettes,
    get_archetype,
    select_weapon_template,
)
from .workflows import (
    GenerationParams,
    build_hunyuan3d_mesh_workflow,
    build_sdxl_depth_turnaround_workflow,
    build_sdxl_hero_workflow,
    build_sdxl_img2img_workflow,
    build_sdxl_ipadapter_view_workflow,
    build_sdxl_pixel_refine_workflow,
    build_sdxl_pixel_sheet_workflow,
    build_sdxl_seam_inpaint_workflow,
    build_sdxl_seamless_tile_workflow,
    build_sdxl_sideview_hero_workflow,
)

__all__ = [
    "ARCHETYPES",
    "ComfyClient",
    "GenerationParams",
    "SpriteArchetype",
    "build_hunyuan3d_mesh_workflow",
    "build_sdxl_depth_turnaround_workflow",
    "build_sdxl_hero_workflow",
    "build_sdxl_img2img_workflow",
    "build_sdxl_ipadapter_view_workflow",
    "build_sdxl_pixel_refine_workflow",
    "build_sdxl_pixel_sheet_workflow",
    "build_sdxl_seam_inpaint_workflow",
    "build_sdxl_seamless_tile_workflow",
    "build_sdxl_sideview_hero_workflow",
    "classify_weapon_type",
    "ensure_comfy_running",
    "ensure_default_templates",
    "extract_front_outer_contour",
    "generate_matched_side_silhouette",
    "generate_single_frame_walk_poses",
    "generate_turnaround_view_silhouettes",
    "get_archetype",
    "select_weapon_template",
]
