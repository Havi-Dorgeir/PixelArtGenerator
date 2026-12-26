"""Data-driven ComfyUI API workflow graph builders driven by YAML StylePreset definitions."""

from __future__ import annotations

import random
from pydantic import BaseModel, Field

from pixelgen.comfy.templates import get_archetype, select_weapon_template
from pixelgen.presets import StylePreset, load_style_preset


class GenerationParams(BaseModel):
    prompt: str = Field(min_length=1, description="Core creature/character/prop description")
    archetype: str = Field(default="humanoid_walk", description="Sprite archetype preset name")
    style: str = Field(default="snes_topdown", description="StylePreset name or YAML path")
    controlnet_strength: float = Field(default=0.65, ge=0.0, le=2.0)
    controlnet_end_percent: float = Field(default=0.75, gt=0.0, le=1.0)
    steps: int | None = Field(default=None, ge=4, le=60)
    cfg: float | None = Field(default=None, ge=1.0, le=15.0)
    seed: int | None = Field(default=None)


def _attach_checkpoint_and_loras(
    workflow: dict[str, dict], style: StylePreset
) -> tuple[list, list, list]:
    """Build CheckpointLoaderSimple + arbitrary N-LoRA chain from StylePreset.

    Returns (model_ref, clip_ref, vae_ref).
    """
    workflow["1"] = {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": style.checkpoint},
    }
    model_ref: list = ["1", 0]
    clip_ref: list = ["1", 1]
    vae_ref: list = ["1", 2]

    for idx, lora in enumerate(style.loras):
        node_id = f"lora_{idx}"
        workflow[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora.name,
                "strength_model": lora.strength_model,
                "strength_clip": lora.strength_clip,
            },
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]

    return model_ref, clip_ref, vae_ref


def build_sdxl_pixel_sheet_workflow(
    params: GenerationParams,
    control_image_name: str | None = None,
    filename_prefix: str = "pixelgen_raw",
    style_preset: StylePreset | None = None,
) -> dict:
    """Build a ComfyUI API prompt dict for 2x2 sheets or 1x1 props using a StylePreset."""
    style = style_preset or load_style_preset(params.style)
    arch = get_archetype(params.archetype)
    seed = params.seed if params.seed is not None else random.randint(1, 2**31 - 1)

    framed_prompt = arch.prompt_framing.format(prompt=params.prompt)
    if arch.name == "static_prop":
        # Omit biome landscape prompt_prefix (e.g. 'misty forest, grass, stones') so props stay a SINGLE isolated object
        full_positive = (
            f"pixel art, ONE single isolated centered 16-bit RPG game prop of {params.prompt}, "
            f"single standalone object only, large centered on pure solid white background, "
            f"crisp 16-bit pixel clusters, clean dark pixel outline, no ground, no scene"
        )
        full_negative = (
            f"multiple objects, collection, set of items, sprite sheet, tileset, collage, grid, "
            f"forest, landscape, ground, grass patch, scene, background, tiny scattered items, "
            f"sticker, white border, drop shadow, floor shadow, {style.negative_prompt}, {arch.extra_negative}"
        )
    elif arch.name == "weapon_prop":
        _, shape_hint = select_weapon_template(params.prompt)
        # Strip biome/character prefixes so weapons render as a SINGLE crisp upright item on pure white
        full_positive = (
            f"pixel art, ONE single isolated upright vertical 16-bit RPG weapon icon of {params.prompt}, "
            f"{shape_hint}, perfectly straight vertical alignment, centered on pure solid white background, "
            f"crisp 16-bit pixel clusters, clean dark pixel outline, symmetrical forged proportions, no ground, no scene"
        )
        full_negative = (
            f"diagonal, tilted, angled, rotated, 45 degree, horizontal, crooked, bent, warped, "
            f"multiple weapons, crossed weapons, pair of weapons, weapon set, collection, sprite sheet, collage, grid, "
            f"character, person, warrior, knight, hand, fingers, holding, arm, forest, landscape, ground, scene, background, "
            f"sticker, white border, drop shadow, floor shadow, {style.negative_prompt}, {arch.extra_negative}"
        )
    else:
        full_positive = f"{style.prompt_prefix}{framed_prompt}, {style.prompt_suffix}"
        full_negative = f"{style.negative_prompt}, {arch.extra_negative}"

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": full_positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": full_negative, "clip": clip_ref}}
    workflow["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": style.width, "height": style.height, "batch_size": 1},
    }

    pos_ref: list = ["3", 0]
    neg_ref: list = ["4", 0]

    if control_image_name and style.controlnet and params.controlnet_strength > 0.0:
        workflow["6"] = {"class_type": "LoadImage", "inputs": {"image": control_image_name}}
        workflow["7"] = {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": style.controlnet},
        }
        workflow["8"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["7", 0],
                "image": ["6", 0],
                "strength": params.controlnet_strength,
                "start_percent": 0.0,
                "end_percent": params.controlnet_end_percent,
            },
        }
        pos_ref = ["8", 0]
        neg_ref = ["8", 1]

    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["5", 0],
            "seed": seed,
            "steps": params.steps or style.steps,
            "cfg": params.cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": 1.0,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_hero_workflow(
    prompt: str,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    seed: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    filename_prefix: str = "pixelgen_hero",
) -> dict:
    """Generate a single full-resolution Hero sprite driven entirely by `StylePreset`."""
    style = style_preset or load_style_preset(style_name)
    actual_seed = seed if seed is not None else random.randint(1, 2**31 - 1)

    positive = f"{style.prompt_prefix}single full body game character sprite of {prompt}, {style.prompt_suffix}"
    unarmed_neg = (
        "weapon, sword, axe, battleaxe, shield, spear, staff, hammer, dagger, holding object, "
        if "unarmed" in prompt.lower()
        else ""
    )
    negative = f"{unarmed_neg}{style.negative_prompt}"

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": style.width, "height": style.height, "batch_size": 1},
    }
    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["5", 0],
            "seed": actual_seed,
            "steps": steps or style.steps,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": 1.0,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_sideview_hero_workflow(
    prompt: str,
    style_preset: StylePreset | None = None,
    style_name: str = "sidescroller_gothic",
    seed: int | None = None,
    steps: int | None = None,
    cfg: float | None = None,
    filename_prefix: str = "pixelgen_sideview_hero",
) -> dict:
    """Generate a single full-resolution strict 2D side-view platformer Hero sprite facing RIGHT."""
    style = style_preset or load_style_preset(style_name)
    actual_seed = seed if seed is not None else random.randint(1, 2**31 - 1)

    prefix = style.prompt_prefix
    positive = (
        f"{prefix}strict 2D side-scroller platformer character sprite, full body strict SIDE PROFILE facing RIGHT, "
        f"standing upright in ready pose, {prompt}, single isolated character centered on pure solid white background, "
        f"crisp pixel clusters, clean dark outline"
    )
    unarmed_neg = (
        "weapon, sword, axe, battleaxe, shield, spear, staff, hammer, dagger, holding object, "
        if "unarmed" in prompt.lower()
        else ""
    )
    neg = f"{unarmed_neg}{style.negative_prompt}"
    negative = (
        f"{neg}, top-down view, overhead view, isometric, front view, facing camera, 3/4 view, "
        f"multiple characters, sprite sheet, character sheet, equipment sheet, inventory icons, "
        f"floating weapons, floating shields, collage, grid, turnaround, multiple poses, "
        f"floor shadow, cast shadow, platform, ground tiles, text, watermark"
    )

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": style.width, "height": style.height, "batch_size": 1},
    }
    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["5", 0],
            "seed": actual_seed,
            "steps": steps or style.steps,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": 1.0,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_ipadapter_view_workflow(
    prompt: str,
    ref_image_name: str,
    view: str,
    pose_image_name: str | None = None,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    seed: int = 42,
    steps: int | None = None,
    cfg: float | None = None,
    ip_weight: float | None = None,
    cn_strength: float = 0.42,
    filename_prefix: str = "pixelgen_view",
) -> dict:
    """Generate a consistent Back ('up') or Side-Right ('right') view via IP-Adapter Style Transfer."""
    style = style_preset or load_style_preset(style_name)

    if view == "up":
        has_cape = any(k in prompt.lower() for k in ("cloak", "cape", "robe", "mantle"))
        back_garment = "full back of cloak and cape, " if has_cape else "back of shoulders and armor, no cape, "
        cape_neg = "" if has_cape else "cape, cloak, mantle, "
        view_pos = (
            "BACK VIEW, REAR VIEW, SEEN FROM BEHIND, facing completely away from camera, "
            "back of head fully covered with hair or helmet, back of identical helmet and headgear, "
            f"{back_garment}back of armor, heels of boots, isolated on pure solid white background"
        )
        view_neg = (
            f"{cape_neg}front view, face, eyes, mouth, nose, beard, mustache, chest, looking at camera, portrait, "
            "bald, bald spot, tonsure, shiny scalp, white highlight on head, "
            "sticker, white border, white outline, grey background, gray background, drop shadow, cast shadow, floor shadow"
        )
        weight = ip_weight if ip_weight is not None else 0.62
        ip_start = 0.16  # Let prompt establish rear-view pose before IP-Adapter injects colors/materials
        cn_end = 0.65  # Exact mirrored front outer contour locks horns/helmet/pauldrons!
        positive = f"{style.prompt_prefix}{view_pos}, single full body sprite of {prompt}, {style.prompt_suffix}"
    elif view == "right":
        view_pos = (
            "SIDE VIEW PROFILE FACING RIGHT, walking to the right, facing strictly right, "
            "wearing the EXACT SAME helmet and headgear from reference, identical armor and cape, "
            "clear side profile silhouette"
        )
        view_neg = "front view, back view, rear view, facing camera, looking at camera, facing left"
        weight = ip_weight if ip_weight is not None else 0.75
        ip_start = 0.10
        cn_end = 0.55
        positive = f"{style.prompt_prefix}single full body sprite of {prompt}, {view_pos}, {style.prompt_suffix}"
    else:
        raise ValueError(f"Unsupported view '{view}'. Expected 'up' or 'right'.")

    unarmed_neg = (
        "weapon, sword, axe, battleaxe, shield, spear, staff, hammer, dagger, holding object, "
        if "unarmed" in prompt.lower()
        else ""
    )
    negative = f"{unarmed_neg}{view_neg}, {style.negative_prompt}"

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    workflow["12"] = {
        "class_type": "IPAdapterModelLoader",
        "inputs": {"ipadapter_file": style.ipadapter},
    }
    workflow["13"] = {
        "class_type": "CLIPVisionLoader",
        "inputs": {"clip_name": style.clip_vision},
    }
    workflow["14"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
    workflow["15"] = {
        "class_type": "IPAdapterAdvanced",
        "inputs": {
            "model": model_ref,
            "ipadapter": ["12", 0],
            "clip_vision": ["13", 0],
            "image": ["14", 0],
            "weight": weight,
            # K+V scaling with 'ease out' preserves BOTH material colors AND headgear structure!
            "weight_type": "style transfer",
            "combine_embeds": "concat",
            "start_at": ip_start,
            "end_at": 1.0,
            "embeds_scaling": "K+V",
        },
    }
    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": style.width, "height": style.height, "batch_size": 1},
    }

    pos_ref: list = ["3", 0]
    neg_ref: list = ["4", 0]
    if pose_image_name and style.controlnet and cn_strength > 0.0:
        workflow["6"] = {"class_type": "LoadImage", "inputs": {"image": pose_image_name}}
        workflow["7"] = {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": style.controlnet},
        }
        workflow["8"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["7", 0],
                "image": ["6", 0],
                "strength": cn_strength,
                "start_percent": 0.0,
                "end_percent": cn_end,
            },
        }
        pos_ref = ["8", 0]
        neg_ref = ["8", 1]

    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["15", 0],
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["5", 0],
            "seed": seed,
            "steps": steps or style.steps,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": 1.0,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_hunyuan3d_mesh_workflow(
    ref_image_name: str,
    checkpoint: str = "hunyuan3d-dit-v2_fp16.safetensors",
    seed: int = 42,
    steps: int = 20,
    cfg: float = 6.0,
    octree_resolution: int = 256,
    filename_prefix: str = "pixelgen_3d/mesh",
) -> dict:
    """Build native ComfyUI Hunyuan3D 2.0 Image-to-3D GLB mesh workflow."""
    return {
        "54": {
            "class_type": "ImageOnlyCheckpointLoader",
            "inputs": {"ckpt_name": checkpoint},
        },
        "56": {"class_type": "LoadImage", "inputs": {"image": ref_image_name}},
        "51": {
            "class_type": "CLIPVisionEncode",
            "inputs": {"clip_vision": ["54", 1], "image": ["56", 0], "crop": "center"},
        },
        "80": {
            "class_type": "Hunyuan3Dv2Conditioning",
            "inputs": {"clip_vision_output": ["51", 0]},
        },
        "66": {
            "class_type": "EmptyLatentHunyuan3Dv2",
            "inputs": {"resolution": 3072, "batch_size": 1},
        },
        "70": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["54", 0], "shift": 1.0},
        },
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["70", 0],
                "positive": ["80", 0],
                "negative": ["80", 1],
                "latent_image": ["66", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "61": {
            "class_type": "VAEDecodeHunyuan3D",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["54", 2],
                "num_chunks": 8000,
                "octree_resolution": octree_resolution,
            },
        },
        "81": {
            "class_type": "VoxelToMesh",
            "inputs": {
                "voxel": ["61", 0],
                "algorithm": "surface net",
                "threshold": 0.6,
            },
        },
        "82": {
            "class_type": "SaveGLB",
            "inputs": {"mesh": ["81", 0], "filename_prefix": filename_prefix},
        },
    }


def build_sdxl_depth_turnaround_workflow(
    prompt: str,
    init_sheet_name: str,
    mask_sheet_name: str,
    depth_sheet_name: str,
    ref_image_name: str,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    depth_controlnet: str = "controlnet-depth-sdxl-1.0.safetensors",
    seed: int = 42,
    steps: int | None = None,
    cfg: float | None = None,
    ip_weight: float = 0.52,
    cn_strength: float = 0.72,
    cn_end: float = 0.82,
    denoise: float = 0.62,
    view_hint: str = "strict SIDE PROFILE FACING RIGHT",
    filename_prefix: str = "pixelgen_turnaround_3d",
) -> dict:
    """Build Cross-View Self-Attention Turnaround Inpainting + 3D Depth ControlNet workflow.

    Single latent tensor (1280x640 = Front | Target View):
    - Slot 0 (Front) is pinned via SetLatentNoiseMask(mask=0), so SDXL UNet Self-Attention
      directly attends to the exact un-noised Front Hero pixels when generating the target view!
    - Slot 1 is initialized with the color-projected 3D mesh render (Front+Back RGB baked onto 3D faces)
      and refined at moderate denoise (~0.62) so helmet/cape/armor colors NEVER drift across angles!
    """
    style = style_preset or load_style_preset(style_name)

    positive = (
        f"{style.prompt_prefix}"
        f"two-view game character turnaround sprite sheet on solid pure white background, "
        f"left is front view, right is {view_hint} of the EXACT SAME character, "
        f"identical helmet, identical horns, identical armor, identical colors and pixel art style, "
        f"{prompt}, {style.prompt_suffix}"
    )
    unarmed_neg = (
        "weapon, sword, axe, battleaxe, shield, spear, staff, hammer, dagger, holding object, "
        if "unarmed" in prompt.lower()
        else ""
    )
    negative = (
        f"{unarmed_neg}grid lines, borders, text, labels, extra characters, direct front view on right side, "
        f"sticker, white border, white outline, drop shadow, floor shadow, deformed limbs, blurry, {style.negative_prompt}"
    )

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    # IP-Adapter Style Transfer as secondary material/palette anchor alongside direct Self-Attention
    workflow["12"] = {
        "class_type": "IPAdapterModelLoader",
        "inputs": {"ipadapter_file": style.ipadapter},
    }
    workflow["13"] = {
        "class_type": "CLIPVisionLoader",
        "inputs": {"clip_name": style.clip_vision},
    }
    workflow["14"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
    workflow["15"] = {
        "class_type": "IPAdapterAdvanced",
        "inputs": {
            "model": model_ref,
            "ipadapter": ["12", 0],
            "clip_vision": ["13", 0],
            "image": ["14", 0],
            "weight": ip_weight,
            "weight_type": "style transfer",
            "combine_embeds": "concat",
            "start_at": 0.12,
            "end_at": 1.0,
            "embeds_scaling": "K+V",
        },
    }

    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}

    # Load 1536x512 Init Sheet (Front Hero in Slot 0) & Inpaint Mask (0 on Slot 0, 255 on Slots 1 & 2)
    workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": init_sheet_name}}
    workflow["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
    workflow["22"] = {"class_type": "LoadImage", "inputs": {"image": mask_sheet_name}}
    workflow["23"] = {"class_type": "ImageToMask", "inputs": {"image": ["22", 0], "channel": "red"}}
    workflow["24"] = {
        "class_type": "SetLatentNoiseMask",
        "inputs": {"samples": ["21", 0], "mask": ["23", 0]},
    }

    # Apply SDXL Depth ControlNet across the entire 3-view turnaround sheet
    workflow["6"] = {"class_type": "LoadImage", "inputs": {"image": depth_sheet_name}}
    workflow["7"] = {
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": depth_controlnet},
    }
    workflow["8"] = {
        "class_type": "ControlNetApplyAdvanced",
        "inputs": {
            "positive": ["3", 0],
            "negative": ["4", 0],
            "control_net": ["7", 0],
            "image": ["6", 0],
            "strength": cn_strength,
            "start_percent": 0.0,
            "end_percent": cn_end,
        },
    }

    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["15", 0],
            "positive": ["8", 0],
            "negative": ["8", 1],
            "latent_image": ["24", 0],
            "seed": seed,
            "steps": steps or style.steps,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": denoise,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_pixel_refine_workflow(
    prompt: str,
    init_image_name: str,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    seed: int = 42,
    steps: int = 20,
    cfg: float = 6.5,
    denoise: float = 0.38,
    filename_prefix: str = "pixelgen_refine",
) -> dict:
    """Low-denoise SDXL + pixel-art-xl Img2Img pass to snap a Zero123++ render onto a crisp pixel grid.

    At denoise ~0.35-0.42, SDXL preserves 100% of Zero123++'s exact 3D colors (e.g. blue helmet stays blue!)
    while converting soft 3D shading into razor-sharp step=8 pixel-art clusters.
    """
    style = style_preset or load_style_preset(style_name)
    unarmed_neg = (
        "weapon, sword, axe, battleaxe, shield, spear, staff, hammer, dagger, holding object, "
        if "unarmed" in prompt.lower()
        else ""
    )
    positive = (
        f"{style.prompt_prefix}crisp 16-bit pixel art side profile sprite of {prompt}, "
        f"facing strictly right, clean dark pixel outline, flat solid white background, {style.prompt_suffix}"
    )
    negative = f"{unarmed_neg}blurry, 3d render, smooth shading, anti-aliased, {style.negative_prompt}"

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": init_image_name}}
    workflow["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["21", 0],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": denoise,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_img2img_workflow(
    prompt: str,
    init_image_name: str,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    seed: int = 42,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float = 0.55,
    control_image_name: str | None = None,
    cn_strength: float = 0.55,
    filename_prefix: str = "pixelgen_img2img",
) -> dict:
    """General-purpose SDXL + pixel-art-xl Image-to-Image workflow with optional silhouette lock.

    Covers three core workflows:
    - Photo / concept-art / 3D-render -> authentic pixel art (denoise ~0.45-0.60)
    - Existing sprite reskin / armor tier variation (denoise ~0.50-0.65, --lock-shape)
    - Rough hand-drawn sketch -> detailed pixel-art sprite (denoise ~0.70-0.80, --lock-shape)
    """
    style = style_preset or load_style_preset(style_name)
    unarmed_neg = (
        "weapon, sword, axe, battleaxe, shield, spear, staff, hammer, dagger, holding object, "
        if "unarmed" in prompt.lower()
        else ""
    )
    positive = (
        f"{style.prompt_prefix}single crisp game sprite of {prompt}, "
        f"isolated on pure solid white background, {style.prompt_suffix}"
    )
    negative = (
        f"{unarmed_neg}sticker, white border, white outline, drop shadow, cast shadow, floor shadow, "
        f"blurry, 3d render, smooth shading, anti-aliased, {style.negative_prompt}"
    )

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)

    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": init_image_name}}
    workflow["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}

    pos_ref: list = ["3", 0]
    neg_ref: list = ["4", 0]
    if control_image_name and style.controlnet and cn_strength > 0.0:
        workflow["6"] = {"class_type": "LoadImage", "inputs": {"image": control_image_name}}
        workflow["7"] = {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": style.controlnet},
        }
        workflow["8"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": ["7", 0],
                "image": ["6", 0],
                "strength": cn_strength,
                "start_percent": 0.0,
                "end_percent": 0.75,
            },
        }
        pos_ref = ["8", 0]
        neg_ref = ["8", 1]

    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": ["21", 0],
            "seed": seed,
            "steps": steps or style.steps,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": denoise,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_seamless_tile_workflow(
    prompt: str,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    seed: int = 42,
    steps: int | None = None,
    cfg: float | None = None,
    filename_prefix: str = "pixelgen_tile",
) -> dict:
    """Generate a flat orthographic top-down game texture tile (full-bleed, zero borders/objects)."""
    style = style_preset or load_style_preset(style_name)
    positive = (
        f"{style.prompt_prefix}full-bleed edge-to-edge seamless repeatable top-down 2d rpg ground surface of {prompt}, "
        f"flat orthographic overhead view filling 100 percent of the image, gentle subtle shading, soft uniform surface, "
        f"clean readable 16-bit pixel art clusters"
    )
    negative = (
        f"character, person, sprite, isolated object, isolated tile, floating island, square block, empty margin, "
        f"platformer, side view, cross section, dirt underside, soil layer, cliff edge, bevel, 3d cube, "
        f"white background, beige background, border, frame, grid lines, water, lake, puddle, "
        f"window, arch, doorway, door, building, tower, facade, stairs, trees, bushes, large boulders, deep black holes, "
        f"high contrast harsh dark shadows, perspective, horizon, sky, text, vignette, blurry, 3d render, {style.negative_prompt}"
    )

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)
    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["5"] = {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": 768, "height": 768, "batch_size": 1},
    }
    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["5", 0],
            "seed": seed,
            "steps": steps or 18,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": 1.0,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow


def build_sdxl_seam_inpaint_workflow(
    prompt: str,
    wrapped_image_name: str,
    cross_mask_name: str,
    style_preset: StylePreset | None = None,
    style_name: str = "snes_topdown",
    seed: int = 42,
    steps: int | None = None,
    cfg: float | None = None,
    denoise: float = 0.62,
    filename_prefix: str = "pixelgen_tile_seamless",
) -> dict:
    """Heal the central cross seam of a half-offset wrapped texture so outer borders become 100% seamless."""
    style = style_preset or load_style_preset(style_name)
    # Intentionally omit style.prompt_prefix so unrelated biome nouns (e.g. 'slate stones' on a grass layer)
    # never bleed into the healed seam cross!
    positive = (
        f"pixel art, crisp 16-bit seamless repeatable top-down 2d rpg ground texture of {prompt}, "
        f"flat orthographic overhead view, seamlessly matching surrounding pixels"
    )
    negative = (
        f"seam, line, cross, path, road, stones, bushes, trees, border, grid, character, object, "
        f"white background, blurry, {style.negative_prompt}"
    )

    workflow: dict[str, dict] = {}
    model_ref, clip_ref, vae_ref = _attach_checkpoint_and_loras(workflow, style)
    workflow["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}}
    workflow["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}}
    workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": wrapped_image_name}}
    workflow["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": vae_ref}}
    workflow["22"] = {"class_type": "LoadImage", "inputs": {"image": cross_mask_name}}
    workflow["23"] = {"class_type": "ImageToMask", "inputs": {"image": ["22", 0], "channel": "red"}}
    workflow["24"] = {
        "class_type": "SetLatentNoiseMask",
        "inputs": {"samples": ["21", 0], "mask": ["23", 0]},
    }
    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["24", 0],
            "seed": seed,
            "steps": steps or 18,
            "cfg": cfg or style.cfg,
            "sampler_name": style.sampler,
            "scheduler": style.scheduler,
            "denoise": denoise,
        },
    }
    workflow["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": vae_ref}}
    workflow["11"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
    }
    return workflow
