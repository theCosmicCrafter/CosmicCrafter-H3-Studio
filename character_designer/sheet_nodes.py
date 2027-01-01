"""Modular Character Designer sheet planning and compositing nodes.

The prompt vocabulary and layout engine are vendored from the GPL-3.0
5tar5ystem MMH3 Character Sheet Builder (see sheetlib/NOTICE-5TAR5YSTEM.txt).
These nodes expose that vocabulary as small model-agnostic planning utilities:
the planners stay lightweight unless optional MODEL/CLIP/VAE inputs are connected;
when all three are present they can batch-render the selected cells internally.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import os
import re
import threading
import time
from typing import Any

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image

from .sheetlib.face_blur import blur_boxes, detect_faces, load_detector, settings_for_scope
from .sheetlib.sheet_layout import array_to_image, caption_band_height, compose_from_arrays, frame_sharpness, layout_rects, pick_frame_index
from .sheetlib.sheet_spec import (
    CELL_ASPECTS,
    ENGINE_IMAGE,
    EXPRESSION_KEYS,
    IMAGE_MEDIUMS,
    NO_HEAD_DETAIL_VIEWS,
    ANATOMY_DETAIL_VIEWS,
    POSE_KEYS,
    VIEW_KEYS,
    SheetCell,
    SheetLayoutSpec,
    SheetRef,
    SheetRenderSpec,
    SheetSpec,
    build_cell_prompt,
    build_sheet_prompt,
    cell_matrix,
    cell_shot_lines,
)

SCHEMA = "character-designer-sheet/v1"
MAX_SHEET_CELLS = 64

POSE_SETS = {
    "all_13": list(POSE_KEYS),
    "basic_5": ["neutral", "a-pose", "t-pose", "sitting", "walking"],
    "action_6": ["walking", "crouching", "kneeling", "contrapposto", "reach-camera", "hair-touch"],
    "custom": [],
}

CORE_VIEWS = ["front", "three-quarter", "profile", "back"]
CLASSIC_13_VIEWS = [
    "face",
    "face-profile",
    "face-three-quarter",
    "portrait",
    "portrait-three-quarter",
    "head-back",
    "front",
    "three-quarter",
    "profile",
    "back",
    "hands",
    "feet",
    "legs",
]
SAFE_DETAIL_VIEWS = [key for key in VIEW_KEYS if key not in {"breasts", "groin", "butt"}]


def _cell_negative_prompt(base_negative: str, view: Any) -> str:
    """Combine the sheet negative with crop constraints diffusion backends can actually use."""
    key = str(view or "").strip().lower()
    additions: list[str] = []
    if key in NO_HEAD_DETAIL_VIEWS:
        additions.extend(["face", "head", "eyes", "portrait", "full body"])
    if key in ANATOMY_DETAIL_VIEWS:
        additions.extend(["clothing", "fabric", "underwear", "shirt", "pants"])
    parts = [part.strip() for part in str(base_negative or "").split(",") if part.strip()]
    lowered = {part.lower() for part in parts}
    for part in additions:
        if part.lower() not in lowered:
            parts.append(part)
            lowered.add(part.lower())
    return ", ".join(parts)

EXPRESSION_SETS = {
    "basic_6": ["neutral", "smile", "surprised", "anger", "crying", "fear"],
    "extended_12": ["neutral", "smile", "smirk", "frown", "anger", "fear", "surprised", "embarrassed", "crying", "laugh", "pout", "determined"],
    "all_22": list(EXPRESSION_KEYS),
    "custom": [],
}


def _split_keys(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    parts = value.replace("\n", ",").replace(";", ",").split(",")
    return [part.strip().lower().replace(" ", "-") for part in parts if part.strip()]


def _choose_keys(selected_set: str, sets: dict[str, list[str]], custom: str, valid: set[str], label: str) -> list[str]:
    keys = list(sets.get(selected_set, []))
    if selected_set == "custom":
        keys = _split_keys(custom)
    unknown = [key for key in keys if key not in valid]
    if unknown:
        raise ValueError(f"Unknown {label}: {', '.join(unknown)}")
    deduped: list[str] = []
    for key in keys:
        if key not in deduped:
            deduped.append(key)
    if not deduped:
        raise ValueError(f"Choose at least one {label}")
    return deduped


def _layout_spec(layout: str, columns: int, short_edge: int, aspect: str, gap: int, padding: int, captions: bool, background: str, fit: str) -> SheetLayoutSpec:
    return SheetLayoutSpec(
        layout=str(layout or "grid"),
        columns=max(1, int(columns or 1)),
        short_edge=max(256, int(short_edge or 1536)),
        aspect=str(aspect or "3:2"),
        gap=max(0, int(gap or 0)),
        padding=max(0, int(padding or 0)),
        captions=bool(captions),
        background=str(background or "#101014"),
        fit=str(fit or "contain"),
    )


def _reference_roles(reference_roles: str, reference_style: str, global_prompt: str) -> tuple[str, list[SheetRef]]:
    refs: list[SheetRef] = []
    lines = [line.strip() for line in str(reference_roles or "").splitlines() if line.strip()]
    if reference_style == "none" or not lines:
        return global_prompt, refs

    plain_lines: list[str] = []
    for index, line in enumerate(lines[:16]):
        if ":" in line:
            slot_text, role = line.split(":", 1)
            try:
                slot = max(1, int(slot_text.strip())) - 1
            except ValueError:
                slot = index
                role = line
        else:
            slot = index
            role = line
        role = role.strip()
        if not role:
            continue
        refs.append(SheetRef(kind="picture", file=f"reference_{slot + 1}", role=role, index=slot, source=slot))
        plain_lines.append(f"Reference {slot + 1} supplies {role}.")

    if reference_style == "plain_roles" and plain_lines:
        global_prompt = (global_prompt.strip() + "\n" if global_prompt.strip() else "") + "\n".join(plain_lines)
        return global_prompt, []
    if reference_style != "h3_tags":
        return global_prompt, []
    refs.sort(key=lambda ref: ref.index)
    for position, ref in enumerate(refs):
        ref.index = position
    return global_prompt, refs


def _make_cells(mode: str, pose_keys: list[str], view_keys: list[str], expression_keys: list[str]) -> list[dict[str, Any]]:
    if mode == "pose_sheet":
        return cell_matrix(views=[view_keys[0]], poses=pose_keys, expressions=["neutral"])
    if mode == "view_sheet":
        return cell_matrix(views=view_keys, poses=["neutral"], expressions=["neutral"])
    if mode == "expression_sheet":
        return cell_matrix(views=[view_keys[0]], poses=["neutral"], expressions=expression_keys, allow_custom_expressions=True)
    cells: list[dict[str, Any]] = []
    for view in view_keys:
        for pose in pose_keys:
            for expression in expression_keys:
                cells.append({
                    "id": f"{view}-{pose}-{expression}",
                    "view": view,
                    "pose": pose,
                    "expression": expression,
                })
    return cells


def _generic_sheet_prompt(spec: SheetSpec, cells: list[SheetCell], canvas: tuple[int, int]) -> str:
    """Plain natural-language one-pass prompt for non-H3 image models.

    One-pass prompts need the global layout stated once, prominently. Repeating the
    complete framing/background closure inside every panel makes the prompt long enough
    that modern encoders lose the actual sheet structure, and it can contradict the
    requested caption treatment.
    """
    lines: list[str] = []
    if spec.global_prompt.strip():
        lines.append(spec.global_prompt.strip())
    medium = IMAGE_MEDIUMS.get(spec.render.image_medium, spec.render.image_medium)
    if spec.render.image_medium and spec.render.image_medium not in IMAGE_MEDIUMS.values():
        medium = spec.render.image_medium
    if medium:
        lines.append(str(medium))

    columns = max(1, int(spec.layout.columns or 1))
    rows = (len(cells) + columns - 1) // columns
    empty_slots = rows * columns - len(cells)
    caption_instruction = (
        "Include one small legible caption beneath each populated panel, exactly matching its listed label. "
        if spec.layout.captions else
        "Do not include text, letters, or captions. "
    )
    empty_instruction = f" Leave the final {empty_slots} grid slot{'s' if empty_slots != 1 else ''} empty and plain." if empty_slots else ""
    lines.append(
        f"Create one completed static character reference sheet in a strict uniform grid of {columns} columns by {rows} rows, "
        f"with exactly {len(cells)} populated panels arranged left-to-right and top-to-bottom.{empty_instruction} "
        f"The sheet is {int(canvas[0])}x{int(canvas[1])} pixels. Separate panels with thin consistent dark gutters. "
        "Use the same person in every populated panel: identical identity, hair, face, body proportions, wardrobe, lighting, backdrop, and figure scale. "
        "Every figure must be fully visible inside its own panel with a plain seamless neutral backdrop. "
        + caption_instruction
    )
    for index, cell in enumerate(cells, start=1):
        description = " ".join(cell_shot_lines(spec, cell))
        if cell.extra_prompt.strip():
            description += " " + cell.extra_prompt.strip()
        lines.append(f"Panel {index}, {cell.label}: {description}")
    lines.append(
        "Draw every populated panel completely and separately. Do not merge, drop, repeat, reorder, overlap, or crop panels. "
        "No watermarks, borders outside the grid gutters, or extra people."
    )
    if spec.negative_prompt.strip():
        lines.append("Avoid: " + spec.negative_prompt.strip())
    return "\n\n".join(lines)


def _compact_caption(cell: SheetCell, cells: list[SheetCell]) -> str:
    """Short sheet caption naming the dimension that varies across the sheet."""
    poses = {item.pose for item in cells}
    expressions = {item.expression for item in cells}
    if len(expressions) > 1:
        return cell.expression_label
    if len(poses) > 1:
        return cell.pose_label_override.strip() or cell.pose_option.label
    return cell.label


def _sheet_payload(
    *,
    sheet_type: str,
    name: str,
    character_description: str,
    negative_prompt: str,
    medium: str,
    reference_roles: str,
    reference_style: str,
    pose_guidance: str,
    raw_cells: list[dict[str, Any]],
    layout_spec: SheetLayoutSpec,
    background: str,
    prompt_style: str,
    embed_negative_in_prompt: bool,
) -> tuple[SheetSpec, list[SheetCell], list[dict[str, Any]], dict[str, Any], str]:
    if len(raw_cells) > MAX_SHEET_CELLS:
        raise ValueError(f"The sheet plan has {len(raw_cells)} cells; the maximum is {MAX_SHEET_CELLS}. Narrow the pose/view/expression selection or split the matrix into smaller sequential sheets.")
    cells = [SheetCell(**cell) for cell in raw_cells]
    if not cells:
        raise ValueError("The sheet plan contains no enabled cells")
    global_prompt = str(character_description or "").strip()
    if pose_guidance and pose_guidance.strip():
        global_prompt = (global_prompt + "\n" if global_prompt else "") + "Additional pose/scene guidance: " + pose_guidance.strip()
    global_prompt, refs = _reference_roles(reference_roles, reference_style, global_prompt)
    render = SheetRenderSpec(
        background=str(background or "neutral"),
        image_medium=IMAGE_MEDIUMS.get(str(medium or "photo"), str(medium or "")),
        engine=ENGINE_IMAGE,
        export_video=False,
        continuity="off",
        single_pass=True,
    )
    spec = SheetSpec(
        name=str(name or sheet_type or "character_sheet"),
        global_prompt=global_prompt,
        negative_prompt=str(negative_prompt or "") if embed_negative_in_prompt else "",
        refs=refs,
        cells=cells,
        layout=layout_spec,
        render=render,
    )
    canvas, rects = layout_rects(cells, layout_spec)
    if prompt_style == "h3_structured":
        sheet_prompt = build_sheet_prompt(spec, cells, size=canvas, rects=rects, engine=ENGINE_IMAGE)
        if layout_spec.captions:
            sheet_prompt = re.sub(
                r"\s*No text, no letters, no caption[^.\n]*\.?",
                "",
                sheet_prompt,
                flags=re.IGNORECASE,
            ).strip()
    else:
        sheet_prompt = _generic_sheet_prompt(spec, cells, canvas)

    cell_payload: list[dict[str, Any]] = []
    for index, cell in enumerate(cells):
        rect = rects[index] if index < len(rects) else [0, 0, 0, 0]
        cell_payload.append({
            "index": index,
            "id": cell.id,
            "sheet_type": sheet_type,
            "sheet_name": spec.name,
            "label": cell.label,
            "caption": _compact_caption(cell, cells),
            "view": cell.view,
            "pose": cell.pose,
            "expression": cell.expression,
            "prompt": build_cell_prompt(spec, cell),
            "negative_prompt": _cell_negative_prompt(negative_prompt, cell.view),
            "rect": [int(value) for value in rect],
        })

    layout_payload = {
        "schema": SCHEMA,
        "sheet_type": sheet_type,
        "name": spec.name,
        "width": int(canvas[0]),
        "height": int(canvas[1]),
        "layout": layout_spec.layout,
        "columns": int(layout_spec.columns),
        "short_edge": int(layout_spec.short_edge),
        "aspect": layout_spec.aspect,
        "gap": int(layout_spec.gap),
        "padding": int(layout_spec.padding),
        "captions": bool(layout_spec.captions),
        "caption_band": int(caption_band_height(layout_spec, canvas)),
        "background": layout_spec.background,
        "fit": layout_spec.fit,
        "rects": [[int(value) for value in rect] for rect in rects],
        "cell_count": len(cells),
    }
    return spec, cells, cell_payload, layout_payload, sheet_prompt


def _plan_execute(
    *,
    sheet_type: str,
    mode: str,
    name: str,
    character_description: str,
    negative_prompt: str,
    medium: str,
    reference_roles: str,
    reference_style: str,
    pose_guidance: str,
    pose_keys: list[str],
    view_keys: list[str],
    expression_keys: list[str],
    layout: str,
    columns: int,
    short_edge: int,
    aspect: str,
    gap: int,
    padding: int,
    captions: bool,
    background: str,
    background_color: str,
    fit: str,
    prompt_style: str,
    embed_negative_in_prompt: bool,
    cell_overrides: Any = None,
) -> io.NodeOutput:
    raw_cells = _make_cells(mode, pose_keys, view_keys, expression_keys)
    if callable(cell_overrides):
        raw_cells = [dict(cell, **(cell_overrides(index, cell) or {})) for index, cell in enumerate(raw_cells)]
    layout_spec = _layout_spec(layout, columns, short_edge, aspect, gap, padding, captions, background_color, fit)
    _spec, cells, cell_payload, layout_payload, sheet_prompt = _sheet_payload(
        sheet_type=sheet_type,
        name=name,
        character_description=character_description,
        negative_prompt=negative_prompt,
        medium=medium,
        reference_roles=reference_roles,
        reference_style=reference_style,
        pose_guidance=pose_guidance,
        raw_cells=raw_cells,
        layout_spec=layout_spec,
        background=background,
        prompt_style=prompt_style,
        embed_negative_in_prompt=embed_negative_in_prompt,
    )
    cells_json = json.dumps({"schema": SCHEMA, "sheet_type": sheet_type, "name": _spec.name, "negative_prompt": str(negative_prompt or ""), "cells": cell_payload}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    layout_json = json.dumps(layout_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if layout_spec.layout == "turnaround":
        rows = 1
        out_columns = len(cells)
    elif layout_spec.layout == "hero-left":
        rows = max(1, math.ceil(max(0, len(cells) - 1) / max(1, int(layout_spec.columns))))
        out_columns = int(layout_spec.columns)
    else:
        rows = math.ceil(len(cells) / max(1, int(layout_spec.columns)))
        out_columns = int(layout_spec.columns)
    return io.NodeOutput(sheet_prompt, cells_json, layout_json, len(cells), rows, out_columns, str(negative_prompt or ""), int(layout_payload["width"]), int(layout_payload["height"]))


def _layout_inputs(default_layout: str, default_columns: int) -> list[Any]:
    return [
        io.Combo.Input("layout", options=["grid", "hero-left", "turnaround"], default=default_layout, tooltip="Sheet layout. hero-left makes cell 1 a tall hero panel."),
        io.Int.Input("columns", default=default_columns, min=1, max=16, step=1, tooltip="Cell-grid columns. For hero-left this is the grid beside the hero."),
        io.Int.Input("short_edge", default=1536, min=512, max=4096, step=16, tooltip="Sheet short edge in pixels."),
        io.Combo.Input("aspect", options=list(CELL_ASPECTS), default="3:2", tooltip="Whole-sheet aspect ratio."),
        io.Int.Input("gap", default=16, min=0, max=128, step=1),
        io.Int.Input("padding", default=24, min=0, max=256, step=1),
        io.Boolean.Input("captions", default=True, label_on="captions", label_off="no captions"),
        io.Combo.Input("background", options=["neutral", "tan", "white", "grey", "black", "green", "blue", "custom"], default="neutral", tooltip="Prompted backdrop behind the character inside panels."),
        io.String.Input("background_color", default="#101014", tooltip="Composer background color as a hex value."),
        io.Combo.Input("fit", options=["contain", "cover", "stretch"], default="contain", tooltip="How generated panel images fit their cells in the composer."),
    ]


def _sampler_options(kind: str) -> list[str]:
    fallback_samplers = ["euler", "euler_ancestral", "heun", "heunpp2", "dpm_2", "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde", "ddim", "uni_pc", "uni_pc_bh2"]
    fallback_schedulers = ["simple", "normal", "karras", "exponential", "sgm_uniform", "ddim_uniform", "beta", "linear_quadratic", "kl_optimal"]
    try:
        import comfy.samplers  # ComfyUI runtime; unavailable in the pure CPU test stub.
        values = list(comfy.samplers.KSampler.SAMPLERS if kind == "sampler" else comfy.samplers.KSampler.SCHEDULERS)
        return values or (fallback_samplers if kind == "sampler" else fallback_schedulers)
    except Exception:
        return fallback_samplers if kind == "sampler" else fallback_schedulers


def _batch_generation_inputs(expression_transfer: bool = False, pose_control: bool = False) -> list[Any]:
    inputs = [
        io.Model.Input("model", optional=True, tooltip="Optional diffusion model. When model, clip, and vae are all connected, the planner batch-renders every selected cell internally."),
        io.Clip.Input("clip", optional=True, tooltip="Optional text encoder used by internal batch rendering."),
        io.Vae.Input("vae", optional=True, tooltip="Optional VAE used by internal batch rendering."),
        io.Int.Input("batch_width", default=768, min=256, max=4096, step=16, optional=True, tooltip="Pixel width used for every internally rendered cell. The composer fits it into the planned sheet cell."),
        io.Int.Input("batch_height", default=1024, min=256, max=4096, step=16, optional=True, tooltip="Pixel height used for every internally rendered cell."),
        io.Int.Input("batch_seed", default=0, min=0, max=0xffffffffffffffff, optional=True, tooltip="Base seed. Fixed mode reuses it for cross-cell identity consistency; per-cell mode increments it by cell index."),
        io.Int.Input("batch_steps", default=16, min=1, max=10000, step=1, optional=True),
        io.Float.Input("batch_cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01, optional=True),
        io.Combo.Input("batch_sampler", options=_sampler_options("sampler"), default="euler", optional=True),
        io.Combo.Input("batch_scheduler", options=_sampler_options("scheduler"), default="simple", optional=True),
        io.Combo.Input("batch_seed_mode", options=["fixed", "per_cell"], default="fixed", optional=True, tooltip="fixed reuses identical noise for identity continuity; per_cell increments the seed for more variation."),
        io.Image.Input("reference_images", optional=True, tooltip="Optional reference image batch for modern native reference-latent conditioning. Flux3 Klein reads these as <ref_image_0>, <ref_image_1>, and so on."),
        io.Combo.Input("batch_reference_mode", options=["off", "user", "first_cell", "user_and_first_cell"], default="off", optional=True, tooltip="off disables reference conditioning; user uses connected reference images; first_cell reuses the first generated cell as the identity reference for later cells; user_and_first_cell combines both."),
        io.Float.Input("batch_reference_end_percent", default=1.0, min=0.05, max=1.0, step=0.05, round=0.01, optional=True, tooltip="When reference conditioning stops in the denoise schedule. Lower values preserve identity early while giving later denoise steps more freedom for expression/pose changes."),
    ]
    if pose_control:
        inputs.extend([
            io.Image.Input("pose_control_images", optional=True, tooltip="Optional aligned control-image batch from Character Designer | Pose Control Batch Builder. cell_order maps batch index to planned cell index; repeat_first applies the first image to every cell; canonical_pose_order expects the canonical 13-pose order."),
            io.ControlNet.Input("pose_control_net", optional=True, tooltip="Optional backend-appropriate ControlNet/Control LoRA loaded separately for the connected MODEL. H3 Studio does not choose or lock you to one diffusion backend."),
            io.Combo.Input("pose_control_method", options=["auto", "controlnet", "reference", "both", "off"], default="auto", optional=True, tooltip="auto uses a connected ControlNet when present, otherwise uses control images as native visual reference latents. reference/both are for backends such as Flux/Kontext-style edit models that consume structural reference images; controlnet is for backends with a true ControlNet/Control LoRA object."),
            io.Combo.Input("pose_control_map_mode", options=["auto", "cell_order", "repeat_first", "canonical_pose_order", "off"], default="auto", optional=True, tooltip="auto uses connected controls in cell order, or disables pose control when nothing is connected. cell_order requires one control image per planned cell. repeat_first uses the first control image everywhere. canonical_pose_order maps cells by the canonical 13-pose order and can reuse poses across matrix rows."),
            io.Float.Input("pose_control_strength", default=1.0, min=0.0, max=2.0, step=0.05, round=0.01, optional=True, tooltip="ControlNet strength for exact body/pose structure. Use 0 to temporarily bypass connected control without rewiring."),
            io.Float.Input("pose_control_start_percent", default=0.0, min=0.0, max=1.0, step=0.05, round=0.01, optional=True),
            io.Float.Input("pose_control_end_percent", default=1.0, min=0.0, max=1.0, step=0.05, round=0.01, optional=True),
            io.Combo.Input("pose_reference_encoder", options=["auto", "text_only", "multimodal", "krea2_edit"], default="auto", optional=True, tooltip="How structural reference images are encoded. auto uses exact Krea2 edit tokens for Krea2 and text-only reference latents elsewhere; choose multimodal manually only for backends whose adapter expects vision tokens."),
        ])
    if expression_transfer:
        inputs.extend([
            io.Combo.Input("batch_expression_mode", options=["diffusion", "transfer"], default="diffusion", optional=True, tooltip="diffusion renders every expression independently; transfer renders or uses one neutral identity anchor and geometrically transfers every expression from it for much stronger cross-cell identity."),
            io.Combo.Input("transfer_source", options=["generated_neutral", "connected_reference"], default="generated_neutral", optional=True, tooltip="generated_neutral diffusion-renders one neutral anchor first; connected_reference uses the first connected reference image as the source portrait."),
            io.Float.Input("transfer_strength", default=1.0, min=0.0, max=2.0, step=0.05, round=0.01, optional=True),
            io.Float.Input("transfer_crop_factor", default=1.7, min=1.2, max=3.0, step=0.05, round=0.01, optional=True, tooltip="Face crop context for expression transfer. Increase if hair or chin is clipped."),
            io.Combo.Input("transfer_style", options=["A", "B"], default="A", optional=True, tooltip="Expression variation where available. B is often the stronger or subtler alternate depending on expression."),
            io.Combo.Input("transfer_refine_mode", options=["off", "non_neutral", "all"], default="off", optional=True, tooltip="Optional low-denoise diffusion refinement after geometric transfer. non_neutral preserves the exact source pixels for the neutral anchor while refining expression cells; all refines every cell. Requires connected MODEL, CLIP, and VAE."),
            io.Float.Input("transfer_refine_denoise", default=0.50, min=0.05, max=0.8, step=0.05, round=0.01, optional=True, tooltip="Lower values preserve identity/framing more strongly; higher values give the diffusion backend more freedom to synthesize tears, teeth, skin detail, and other absent high-frequency features."),
            io.String.Input("captured_expression_json", optional=True, force_input=True, tooltip="Connect expression_json from Character Designer | Expression Capture, then use 'captured' or the capture's custom name in custom_expressions."),
        ])
    return inputs


def _batch_generation_outputs() -> list[Any]:
    return [
        io.Image.Output("sheet_image", display_name="sheet_image"),
        io.Image.Output("cell_images", display_name="cell_images"),
        io.String.Output("batch_report_json", display_name="batch_report_json"),
    ]


def _fit_image_area(image: torch.Tensor, max_pixels: int, snap: int = 1) -> torch.Tensor:
    """Downscale one IMAGE frame to fit a vision/reference pixel budget without upscaling."""
    import torch.nn.functional as F

    if image is None or not torch.is_tensor(image):
        raise ValueError("reference vision images must be ComfyUI IMAGE frames")
    frame = image
    if len(frame.shape) == 3:
        frame = frame.unsqueeze(0)
    if len(frame.shape) != 4 or int(frame.shape[0]) != 1:
        raise ValueError("reference vision images must have shape [1,H,W,3]")
    samples = frame[..., :3].detach().to(dtype=torch.float32).movedim(-1, 1)
    height, width = int(samples.shape[-2]), int(samples.shape[-1])
    scale = min(1.0, math.sqrt(float(max_pixels) / max(1.0, float(width * height))))
    new_width = max(int(round(width * scale / snap)) * snap, snap)
    new_height = max(int(round(height * scale / snap)) * snap, snap)
    if (new_width, new_height) != (width, height):
        samples = F.interpolate(samples, size=(new_height, new_width), mode="area")
    return samples.movedim(1, -1).clamp(0, 1).contiguous()


def _resolve_pose_reference_encoder(clip: Any, requested: str) -> str:
    requested = str(requested or "auto").strip().lower()
    if requested != "auto":
        return requested
    tokenizer = getattr(clip, "tokenizer", None)
    tokenizer_name = (type(tokenizer).__name__ + " " + type(tokenizer).__module__).lower()
    if "krea2" in tokenizer_name:
        return "krea2_edit"
    return "text_only"


def _krea2_template() -> str:
    try:
        from comfy.text_encoders.krea2 import KREA2_TEMPLATE
        return KREA2_TEMPLATE
    except Exception:
        return "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


def _encode_clip_text(clip: Any, text: str, vl_images: list[torch.Tensor] | None = None, reference_encoder: str = "text_only") -> Any:
    text = str(text or "")
    images = list(vl_images or [])
    if images and reference_encoder != "text_only":
        vision_images = [_fit_image_area(image, 384 * 384) for image in images]
        try:
            if reference_encoder == "krea2_edit":
                image_prompt = "".join(
                    f"Picture {index + 1}: <|vision_start|><|image_pad|><|vision_end|>"
                    for index in range(len(vision_images))
                )
                tokens = clip.tokenize(image_prompt + text, images=vision_images, llama_template=_krea2_template())
            else:
                tokens = clip.tokenize(text, images=vision_images)
        except TypeError as exc:
            if "images" not in str(exc) and "llama_template" not in str(exc):
                raise
            tokens = clip.tokenize(text)
    else:
        tokens = clip.tokenize(text)
    return clip.encode_from_tokens_scheduled(tokens)


def _conditioning_set_values(conditioning: Any, values: dict[str, Any]) -> Any:
    """Small local equivalent of node_helpers.conditioning_set_values.

    Keeping this local avoids importing ComfyUI's node helper module in the pure unit-test
    environment while matching the runtime behavior needed for reference latents.
    """
    out: list[Any] = []
    for entry in conditioning:
        updated = [entry[0], entry[1].copy()]
        updated[1].update(values)
        out.append(updated)
    return out


def _conditioning_set_values_with_timestep_range(conditioning: Any, values: dict[str, Any], start_percent: float = 0.0, end_percent: float = 1.0) -> Any:
    """Apply conditioning values only inside a timestep range, matching ComfyUI semantics."""
    if start_percent > end_percent:
        return conditioning
    eps = 1e-5
    out: list[Any] = []
    for entry in conditioning:
        cond_start = float(entry[1].get("start_percent", 0.0))
        cond_end = float(entry[1].get("end_percent", 1.0))
        intersect_start = max(float(start_percent), cond_start)
        intersect_end = min(float(end_percent), cond_end)
        if intersect_start >= intersect_end:
            out.append(entry)
            continue
        if intersect_start > cond_start:
            out.extend(_conditioning_set_values([entry], {"start_percent": cond_start, "end_percent": intersect_start}))
        ranged_values = dict(values)
        ranged_values.update({"start_percent": intersect_start, "end_percent": intersect_end})
        out.extend(_conditioning_set_values([entry], ranged_values))
        if intersect_end < cond_end:
            out.extend(_conditioning_set_values([entry], {"start_percent": intersect_end + eps, "end_percent": cond_end}))
    return out


def _with_reference_latents(conditioning: Any, reference_latents: list[Any], end_percent: float = 1.0, reference_method: str | None = None) -> Any:
    if not reference_latents:
        return conditioning
    values = {"reference_latents": list(reference_latents)}
    if reference_method:
        values["reference_latents_method"] = str(reference_method)
    end = max(0.0, min(1.0, float(end_percent)))
    if end >= 1.0:
        return _conditioning_set_values(conditioning, values)
    return _conditioning_set_values_with_timestep_range(conditioning, values, 0.0, end)


def _with_scheduled_reference_latents(
    conditioning: Any,
    identity_refs: list[Any],
    identity_end_percent: float = 1.0,
    pose_ref: Any = None,
    pose_start_percent: float = 0.0,
    pose_end_percent: float = 1.0,
    reference_method: str | None = None,
) -> Any:
    """Apply identity and structural pose reference latents with independent timestep ranges."""
    if pose_ref is None:
        return _with_reference_latents(conditioning, identity_refs, identity_end_percent, reference_method)
    id_list = list(identity_refs or [])
    id_end = max(0.0, min(1.0, float(identity_end_percent)))
    p_start = max(0.0, min(1.0, float(pose_start_percent)))
    p_end = max(0.0, min(1.0, float(pose_end_percent)))
    raw_bounds = {0.0, 1.0}
    if id_list:
        raw_bounds.add(id_end)
    if p_end > p_start:
        raw_bounds.add(p_start)
        raw_bounds.add(p_end)
    bounds = sorted(raw_bounds)
    eps = 1e-5
    out: list[Any] = []
    for entry in conditioning:
        cond_start = float(entry[1].get("start_percent", 0.0))
        cond_end = float(entry[1].get("end_percent", 1.0))
        active_slices: list[tuple[float, float, list[Any]]] = []
        for idx in range(len(bounds) - 1):
            a = max(cond_start, bounds[idx])
            b = min(cond_end, bounds[idx + 1])
            if b - a <= 1e-6:
                continue
            mid = 0.5 * (a + b)
            refs: list[Any] = []
            if id_list and mid <= id_end:
                refs.extend(id_list)
            if p_end > p_start and p_start <= mid <= p_end:
                refs.append(pose_ref)
            active_slices.append((a, b, refs))
        if not active_slices:
            out.append(entry)
            continue
        for pos, (a, b, refs) in enumerate(active_slices):
            s = a if pos == 0 else min(b, a + eps)
            e = b
            values: dict[str, Any] = {"start_percent": s, "end_percent": e}
            if refs:
                values["reference_latents"] = refs
                if reference_method:
                    values["reference_latents_method"] = str(reference_method)
            out.extend(_conditioning_set_values([entry], values))
    return out


def _split_image_frames(images: Any) -> list[torch.Tensor]:
    """Split a 3D [H,W,C] or 4D [N,H,W,C] IMAGE tensor into [1,H,W,3] frames."""
    if images is None or not torch.is_tensor(images):
        return []
    batch = images
    if len(batch.shape) == 3:
        batch = batch.unsqueeze(0)
    if len(batch.shape) != 4 or int(batch.shape[0]) < 1:
        return []
    return [batch[index:index + 1, :, :, :3] for index in range(int(batch.shape[0]))]


def _encode_reference_images(vae: Any, images: Any) -> list[Any]:
    """Encode a ComfyUI IMAGE batch as independent reference latents."""
    return [vae.encode(frame) for frame in _split_image_frames(images)]


def _resize_pose_control_image(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resize one control image to the render rectangle without distorting pose geometry."""
    import torch.nn.functional as F

    if image is None or not torch.is_tensor(image) or len(image.shape) != 4 or int(image.shape[0]) != 1:
        raise ValueError("pose control images must be ComfyUI IMAGE frames with shape [1,H,W,3]")
    source_height, source_width = int(image.shape[1]), int(image.shape[2])
    if source_height < 1 or source_width < 1:
        raise ValueError("pose control image has empty dimensions")
    target_width, target_height = int(width), int(height)
    source_aspect = source_width / source_height
    target_aspect = target_width / target_height
    work = image[..., :3].detach().to(dtype=torch.float32)
    if abs(source_aspect - target_aspect) > 0.001:
        if source_aspect > target_aspect:
            crop_width = max(1, int(round(source_height * target_aspect)))
            left = max(0, (source_width - crop_width) // 2)
            work = work[:, :, left:left + crop_width, :]
        else:
            crop_height = max(1, int(round(source_width / target_aspect)))
            top = max(0, (source_height - crop_height) // 2)
            work = work[:, top:top + crop_height, :, :]
    if int(work.shape[1]) != target_height or int(work.shape[2]) != target_width:
        work = work.movedim(-1, 1)
        work = F.interpolate(work, size=(target_height, target_width), mode="bilinear", align_corners=False, antialias=True)
        work = work.movedim(1, -1)
    return work.clamp(0, 1).contiguous()


def _pose_control_batch_count(images: Any) -> int:
    if images is None or not torch.is_tensor(images) or len(images.shape) != 4:
        return 0
    return int(images.shape[0])


def _pose_control_index(cell: dict[str, Any], cell_index: int, mode: str) -> int:
    if mode == "repeat_first":
        return 0
    if mode == "canonical_pose_order":
        pose = str(cell.get("pose") or "neutral").strip().lower()
        if pose not in POSE_KEYS:
            raise ValueError(f"canonical_pose_order cannot map unknown pose {pose!r} in cell {cell_index + 1}")
        return list(POSE_KEYS).index(pose)
    return int(cell_index)


def _apply_pose_controlnet(positive: Any, negative: Any, control_net: Any, image: torch.Tensor, strength: float, start_percent: float, end_percent: float, vae: Any) -> tuple[Any, Any]:
    """Apply one control image using ComfyUI's advanced ControlNet conditioning semantics."""
    control_hint = image.movedim(-1, 1)
    cnets: dict[Any, Any] = {}

    def apply(conditioning: Any) -> list[Any]:
        out: list[Any] = []
        for entry in conditioning:
            data = entry[1].copy()
            previous = data.get("control")
            if previous in cnets:
                c_net = cnets[previous]
            else:
                c_net = control_net.copy().set_cond_hint(
                    control_hint,
                    float(strength),
                    (float(start_percent), float(end_percent)),
                    vae=vae,
                )
                c_net.set_previous_controlnet(previous)
                cnets[previous] = c_net
            data["control"] = c_net
            data["control_apply_to_uncond"] = False
            out.append([entry[0], data])
        return out

    return apply(positive), apply(negative)


def _reference_prompt_clause(reference_count: int, view: Any) -> str:
    refs = ", ".join(f"<ref_image_{index}>" for index in range(reference_count))
    plural = "s" if reference_count != 1 else ""
    key = str(view or "").strip().lower()
    if key in NO_HEAD_DETAIL_VIEWS:
        return (
            f"Visual identity reference{plural}: {refs}. Preserve only the traits visible in this detail crop: "
            "body proportions, skin tone, anatomy, and any visible clothing. Use the reference only for identity continuity, "
            "not for expression, pose, framing, lighting, or background; do not use it to add a head or face."
        )
    return (
        f"Visual identity reference{plural}: {refs}. Preserve the same person's face, hair, body proportions, "
        "skin tone, and clothing. Use the reference only for identity continuity, not for expression, pose, "
        "framing, lighting, or background; follow this cell's own prompt for those."
    )

def _pose_control_prompt_clause(reference_index: int, view: Any) -> str:
    key = str(view or "").strip().lower()
    crop_note = (
        "For this detail crop, match only the body structure visible inside the crop and never use the control image to add a head or face. "
        if key in NO_HEAD_DETAIL_VIEWS else ""
    )
    return (
        f"Structural pose control reference: <ref_image_{reference_index}>. Treat it as an aligned control map, not as content: "
        "strictly preserve its exact body posture, torso orientation, shoulder/elbow/wrist/hand placement, hip/knee/ankle/foot angles, "
        "silhouette, and camera framing while following this cell's prompt for identity, wardrobe, expression, lighting, style, and background. "
        "Do not copy skeleton colors, control-map colors, clay/mannequin colors, black background, or faceless mannequin skin. "
        + crop_note
    )


def _encode_scheduled_reference_conditioning(
    clip: Any,
    base_prompt: str,
    view: Any,
    identity_refs: list[Any],
    identity_frames: list[torch.Tensor],
    identity_end_percent: float = 1.0,
    pose_ref: Any = None,
    pose_frame: torch.Tensor | None = None,
    pose_start_percent: float = 0.0,
    pose_end_percent: float = 1.0,
    reference_encoder: str = "text_only",
    reference_method: str | None = None,
    include_prompt_clauses: bool = True,
    precomputed_base_cond: Any = None,
) -> Any:
    """Encode prompt + reference latents per active timestep slice so <ref_image_N> indices always match."""
    id_list = list(identity_refs or [])
    id_frames = list(identity_frames or [])
    id_end = max(0.0, min(1.0, float(identity_end_percent)))
    p_start = max(0.0, min(1.0, float(pose_start_percent)))
    p_end = max(0.0, min(1.0, float(pose_end_percent)))

    raw_bounds = {0.0, 1.0}
    if id_list:
        raw_bounds.add(id_end)
    if pose_ref is not None and p_end > p_start:
        raw_bounds.add(p_start)
        raw_bounds.add(p_end)
    bounds = sorted(raw_bounds)

    slices: list[tuple[float, float, list[Any], list[torch.Tensor], bool]] = []
    for idx in range(len(bounds) - 1):
        a = bounds[idx]
        b = bounds[idx + 1]
        if b - a <= 1e-6:
            continue
        mid = 0.5 * (a + b)
        slice_id_refs: list[Any] = []
        slice_id_frames: list[torch.Tensor] = []
        if id_list and mid <= id_end:
            slice_id_refs.extend(id_list)
            if len(id_frames) == len(id_list):
                slice_id_frames.extend(id_frames)
        has_pose = pose_ref is not None and p_end > p_start and p_start <= mid <= p_end
        slices.append((a, b, slice_id_refs, slice_id_frames, has_pose))

    if not slices:
        slices = [(0.0, 1.0, [], [], False)]

    eps = 1e-5
    encoded_cache: dict[tuple[str, tuple[int, ...]], Any] = {}
    out: list[Any] = []
    for pos, (a, b, slice_id_refs, slice_id_frames, has_pose) in enumerate(slices):
        s = a if pos == 0 else min(b, a + eps)
        e = b

        slice_refs = list(slice_id_refs)
        slice_frames = list(slice_id_frames)
        pose_ref_index: int | None = None
        if has_pose:
            pose_ref_index = len(slice_refs)
            slice_refs.append(pose_ref)
            if pose_frame is not None and len(slice_frames) == len(slice_id_refs):
                slice_frames.append(pose_frame)

        if include_prompt_clauses:
            slice_prompt = _prompt_with_references(base_prompt, len(slice_id_refs), view, pose_ref_index)
        else:
            slice_prompt = str(base_prompt or "")

        vl_frames = slice_frames if (slice_frames and len(slice_frames) == len(slice_refs) and reference_encoder != "text_only") else []
        cache_key = (slice_prompt, tuple(id(frame) for frame in vl_frames))
        if cache_key not in encoded_cache:
            if not vl_frames and precomputed_base_cond is not None and slice_prompt == str(base_prompt or ""):
                encoded_cache[cache_key] = precomputed_base_cond
            else:
                encoded_cache[cache_key] = _encode_clip_text(clip, slice_prompt, vl_frames, reference_encoder)

        values: dict[str, Any] = {"start_percent": s, "end_percent": e}
        if slice_refs:
            values["reference_latents"] = slice_refs
            if reference_method:
                values["reference_latents_method"] = str(reference_method)
        out.extend(_conditioning_set_values(encoded_cache[cache_key], values))
    return out


def _use_reference_conditioning_for_view(view: Any) -> bool:
    return str(view or "").strip().lower() not in NO_HEAD_DETAIL_VIEWS

def _prompt_with_references(prompt: str, reference_count: int, view: Any, pose_reference_index: int | None = None) -> str:
    base = str(prompt or "").rstrip()
    clauses: list[str] = []
    if reference_count > 0:
        clauses.append(_reference_prompt_clause(reference_count, view))
    if pose_reference_index is not None:
        clauses.append(_pose_control_prompt_clause(int(pose_reference_index), view))
    if not clauses:
        return str(prompt or "")
    return (base + "\n" if base else "") + "\n".join(clauses)


def _latent_compression(model: Any) -> int:
    try:
        latent_format = model.get_model_object("latent_format")
        return max(1, int(getattr(latent_format, "spacial_downscale_ratio", 8) or 8))
    except Exception:
        return 8


def _decode_sampled_latent(vae: Any, samples: Any) -> torch.Tensor:
    latent = samples["samples"] if isinstance(samples, dict) else samples
    if getattr(latent, "is_nested", False):
        latent = latent.unbind()[0]
    images = vae.decode(latent)
    if len(images.shape) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


def _stable_cache_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _tensor_cache_digest(tensor: Any) -> str | None:
    if not torch.is_tensor(tensor):
        return None
    digest = hashlib.sha256()
    digest.update(str(tuple(int(dim) for dim in tensor.shape)).encode("utf-8"))
    digest.update(str(tensor.dtype).encode("utf-8"))
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _sampled_tensor_bytes(tensor: Any, samples: int = 16) -> bytes | None:
    if not torch.is_tensor(tensor):
        return None
    try:
        flat = tensor.detach().reshape(-1)
        if int(flat.numel()) < 1:
            return b""
        count = min(int(samples), int(flat.numel()))
        if count == 1:
            indices = torch.zeros(1, dtype=torch.long, device=flat.device)
        else:
            steps = torch.arange(count, dtype=torch.long, device=flat.device)
            indices = (steps * int(flat.numel() - 1)) // int(count - 1)
        values = flat[indices].detach().cpu()
        if values.is_complex():
            values = torch.view_as_real(values)
        if values.dtype not in {torch.float32, torch.float64}:
            values = values.to(dtype=torch.float32)
        return values.contiguous().numpy().tobytes()
    except Exception:
        return None


def _digest_patch_value(value: Any, digest: Any, depth: int = 0) -> bool:
    if depth > 5:
        return False
    if torch.is_tensor(value):
        sample = _sampled_tensor_bytes(value)
        if sample is None:
            return False
        digest.update(b"tensor")
        digest.update(str(tuple(int(dim) for dim in value.shape)).encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(sample)
        return True
    if isinstance(value, dict):
        if len(value) > 4096:
            return False
        digest.update(b"dict")
        for key in sorted(value.keys(), key=str):
            digest.update(str(key).encode("utf-8", "replace"))
            if not _digest_patch_value(value[key], digest, depth + 1):
                return False
        return True
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            return False
        digest.update(b"seq")
        for item in value:
            if not _digest_patch_value(item, digest, depth + 1):
                return False
        return True
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        digest.update(repr(value).encode("utf-8", "replace"))
        return True
    if isinstance(value, (torch.device, torch.dtype, torch.Size, enum.Enum, type)):
        digest.update((type(value).__module__ + "." + type(value).__qualname__).encode("utf-8", "replace"))
        digest.update(repr(value).encode("utf-8", "replace"))
        return True
    state_dict = getattr(value, "state_dict", None)
    if callable(state_dict):
        try:
            state = state_dict()
        except Exception:
            return False
        if not isinstance(state, dict) or len(state) > 4096:
            return False
        digest.update(b"module")
        digest.update((type(value).__module__ + "." + type(value).__qualname__).encode("utf-8", "replace"))
        for attr in sorted(vars(value)) if hasattr(value, "__dict__") else []:
            if attr.startswith("_"):
                continue
            attr_value = getattr(value, attr, None)
            if isinstance(attr_value, (str, bytes, int, float, bool, torch.device, torch.dtype, enum.Enum)):
                digest.update(attr.encode("utf-8", "replace"))
                if not _digest_patch_value(attr_value, digest, depth + 1):
                    return False
        for key in sorted(state.keys(), key=str):
            digest.update(str(key).encode("utf-8", "replace"))
            if not _digest_patch_value(state[key], digest, depth + 1):
                return False
        return True
    return False


def _state_dict_owner(component: Any) -> Any | None:
    candidates = [component]
    for attr in ("model", "cond_stage_model", "first_stage_model"):
        try:
            candidates.append(getattr(component, attr, None))
        except Exception:
            pass
    for candidate in candidates:
        if candidate is not None and callable(getattr(candidate, "state_dict", None)):
            return candidate
    return None


def _diffusion_component_digest(component: Any) -> str | None:
    """Return a deterministic sampled identity digest for a Comfy diffusion component.

    Full multi-GB weight hashes would defeat the cache they protect, so this hashes the
    state-dict structure plus deterministic samples. Patch contents are included when they
    are representable; hook/model-option state that cannot be fingerprinted makes the
    component ineligible for disk-cache resume instead of risking stale reuse.
    """
    if component is None:
        return None
    try:
        patch_owner = getattr(component, "patcher", None)
        if patch_owner is None:
            patch_owner = component
        if getattr(patch_owner, "current_hooks", None) is not None or getattr(patch_owner, "forced_hooks", None) is not None:
            return None
        additional_models = getattr(patch_owner, "additional_models", None)
        if additional_models:
            return None

        digest = hashlib.sha256()
        model_options = getattr(patch_owner, "model_options", None)
        if model_options:
            digest.update(b"model_options")
            if not isinstance(model_options, dict) or not _digest_patch_value(model_options, digest):
                return None
        digest.update((type(component).__module__ + "." + type(component).__qualname__).encode("utf-8", "replace"))
        layer_idx = getattr(component, "layer_idx", None)
        digest.update(b"clip_layer_idx")
        digest.update(repr(layer_idx).encode("utf-8", "replace"))
        owner = _state_dict_owner(component)
        if owner is None:
            return None
        state = owner.state_dict()
        keys = sorted(str(key) for key in state.keys())
        digest.update(str(len(keys)).encode("ascii"))
        if keys:
            for key in keys:
                tensor = state[key]
                digest.update(key.encode("utf-8", "replace"))
                if torch.is_tensor(tensor):
                    digest.update(str(tuple(int(dim) for dim in tensor.shape)).encode("utf-8"))
                    digest.update(str(tensor.dtype).encode("utf-8"))
                else:
                    digest.update(type(tensor).__qualname__.encode("utf-8", "replace"))
            step = max(1, len(keys) // 128)
            sampled_keys = keys[::step][:128]
            for key in sampled_keys:
                tensor = state[key]
                if torch.is_tensor(tensor):
                    sample = _sampled_tensor_bytes(tensor)
                    if sample is None:
                        return None
                    digest.update(sample)
        for patch_attr in ("patches", "object_patches", "weight_wrapper_patches"):
            patches = getattr(patch_owner, patch_attr, None)
            if patches:
                digest.update(patch_attr.encode("ascii"))
                if not _digest_patch_value(patches, digest):
                    return None
        return digest.hexdigest()
    except Exception:
        return None


def _diffusion_component_cache_settings(model: Any, clip: Any, vae: Any) -> tuple[dict[str, Any], str]:
    digests = {
        "model": _diffusion_component_digest(model),
        "clip": _diffusion_component_digest(clip),
        "vae": _diffusion_component_digest(vae),
    }
    missing = [name for name, value in digests.items() if not value]
    return digests, "+".join(missing)


def _cell_cache_fingerprint(kind: str, cell: dict[str, Any], cell_index: int, settings: dict[str, Any]) -> str:
    payload = {
        "schema": "character-designer-cell-cache/v1",
        "kind": kind,
        "cell_index": int(cell_index),
        "cell": cell,
        "settings": settings,
    }
    return hashlib.sha256(_stable_cache_json(payload).encode("utf-8")).hexdigest()


def _save_cell_to_store(image: torch.Tensor, cell: dict[str, Any], sheet_name: str, cell_index: int, cache_fingerprint: str | None = None) -> str:
    """Persist one rendered cell image and manifest into output/CharacterDesignerSheets."""
    safe_sheet = _safe_path_component(sheet_name or cell.get("sheet_name") or cell.get("sheet_type") or "character_sheet")
    store_dir = _cell_store_dir(safe_sheet)
    filename = _cell_store_base_filename(cell, cell_index)
    path = os.path.join(store_dir, filename)
    arr = image[0].detach().cpu().numpy()
    array_to_image(arr).save(path)
    height, width = int(image.shape[1]), int(image.shape[2])
    manifest = {
        "schema": SCHEMA,
        "cache_fingerprint": cache_fingerprint,
        "sheet_name": safe_sheet,
        "cell_index": int(cell_index),
        "id": str(cell.get("id") or f"cell-{cell_index + 1}"),
        "label": str(cell.get("label") or cell.get("caption") or f"cell {cell_index + 1}"),
        "filename": filename,
        "width": width,
        "height": height,
        "view": str(cell.get("view") or ""),
        "pose": str(cell.get("pose") or ""),
        "expression": str(cell.get("expression") or ""),
    }
    manifest_path = _cell_store_manifest_path(store_dir, cell_index, cell)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return path


def _try_load_cached_cell(cell: dict[str, Any], sheet_name: str, cell_index: int, expected_hw: tuple[int, int] | None = None, expected_fingerprint: str | None = None) -> torch.Tensor | None:
    """Return a cached [1,H,W,3] tensor when it matches the cell id, size, and render fingerprint."""
    safe_sheet = _safe_path_component(sheet_name or cell.get("sheet_name") or cell.get("sheet_type") or "character_sheet")
    store_dir = _cell_store_dir(safe_sheet)
    identity_path = _cell_store_manifest_path(store_dir, cell_index, cell)
    legacy_path = _cell_store_legacy_manifest_path(store_dir, cell_index)
    manifest_path = identity_path if os.path.exists(identity_path) else legacy_path
    if not os.path.exists(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            saved_manifest = json.load(handle)
        expected_id = str(cell.get("id") or f"cell-{cell_index + 1}")
        saved_id = str(saved_manifest.get("id") or expected_id)
        filename = os.path.basename(str(saved_manifest.get("filename") or ""))
        image_path = os.path.join(store_dir, filename)
        if saved_id != expected_id or not filename or not os.path.exists(image_path):
            return None
        if expected_fingerprint is not None and str(saved_manifest.get("cache_fingerprint") or "") != expected_fingerprint:
            return None
        with Image.open(image_path) as pil:
            arr = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
        if expected_hw is not None and (int(arr.shape[0]), int(arr.shape[1])) != expected_hw:
            return None
        return torch.from_numpy(arr)[None,].float()
    except (OSError, json.JSONDecodeError):
        return None


def _render_cells_internally(model: Any, clip: Any, vae: Any, cells: list[dict[str, Any]], negative_prompt: str, width: int, height: int, seed: int, steps: int, cfg: float, sampler_name: str, scheduler: str, seed_mode: str, reference_images: Any = None, reference_mode: str = "off", reference_end_percent: float = 1.0, pose_control_images: Any = None, pose_control_net: Any = None, pose_control_method: str = "auto", pose_control_map_mode: str = "auto", pose_control_strength: float = 1.0, pose_control_start_percent: float = 0.0, pose_control_end_percent: float = 1.0, pose_reference_encoder: str = "auto", sheet_name: str = "", batch_cache_mode: str = "off") -> tuple[torch.Tensor, dict[str, Any]]:
    if not cells:
        raise ValueError("The sheet plan contains no cells to batch-render")
    import comfy.model_management
    import comfy.sample
    import comfy.utils
    import latent_preview

    cache_mode = str(batch_cache_mode or "off").strip().lower()
    valid_cache_modes = {"off", "save_cells", "resume_and_save"}
    if cache_mode not in valid_cache_modes:
        raise ValueError(f"Unknown batch_cache_mode {cache_mode!r}; choose one of: {', '.join(sorted(valid_cache_modes))}")

    compression = _latent_compression(model)
    render_width = max(compression, int(round(int(width) / compression)) * compression)
    render_height = max(compression, int(round(int(height) / compression)) * compression)
    negative_cache: dict[str, Any] = {}
    frames: list[torch.Tensor] = []
    reference_mode = str(reference_mode or "off").strip().lower()
    valid_reference_modes = {"off", "user", "first_cell", "user_and_first_cell"}
    if reference_mode not in valid_reference_modes:
        raise ValueError(f"Unknown batch_reference_mode {reference_mode!r}; choose one of: {', '.join(sorted(valid_reference_modes))}")
    user_reference_frames = _split_image_frames(reference_images) if reference_mode in {"user", "user_and_first_cell"} else []
    user_references = [vae.encode(frame) for frame in user_reference_frames] if user_reference_frames else []
    if reference_mode in {"user", "user_and_first_cell"} and not user_references:
        raise ValueError("batch_reference_mode requires reference_images to be connected")
    self_references: list[Any] = []
    self_reference_frames: list[torch.Tensor] = []
    requested_pose_control_method = str(pose_control_method or "auto").strip().lower()
    valid_pose_control_methods = {"auto", "off", "controlnet", "reference", "both"}
    if requested_pose_control_method not in valid_pose_control_methods:
        raise ValueError(f"Unknown pose_control_method {requested_pose_control_method!r}; choose one of: {', '.join(sorted(valid_pose_control_methods))}")
    requested_pose_control_mode = str(pose_control_map_mode or "auto").strip().lower()
    valid_pose_control_modes = {"auto", "off", "cell_order", "repeat_first", "canonical_pose_order"}
    if requested_pose_control_mode not in valid_pose_control_modes:
        raise ValueError(f"Unknown pose_control_map_mode {requested_pose_control_mode!r}; choose one of: {', '.join(sorted(valid_pose_control_modes))}")
    pose_control_count = _pose_control_batch_count(pose_control_images)
    pose_control_connected = pose_control_count > 0 or pose_control_net is not None
    active_pose_control_mode = requested_pose_control_mode
    if active_pose_control_mode == "auto":
        active_pose_control_mode = "cell_order" if pose_control_connected else "off"
    active_pose_control_method = requested_pose_control_method
    if active_pose_control_method == "auto":
        if not pose_control_connected or active_pose_control_mode == "off":
            active_pose_control_method = "off"
        elif pose_control_net is not None:
            active_pose_control_method = "controlnet"
        else:
            active_pose_control_method = "reference"
    if active_pose_control_mode == "off" or active_pose_control_method == "off" or float(pose_control_strength) == 0.0:
        active_pose_control_method = "off"
    valid_pose_reference_encoders = {"auto", "text_only", "multimodal", "krea2_edit"}
    requested_pose_reference_encoder = str(pose_reference_encoder or "auto").strip().lower()
    if requested_pose_reference_encoder not in valid_pose_reference_encoders:
        raise ValueError(f"Unknown pose_reference_encoder {requested_pose_reference_encoder!r}; choose one of: {', '.join(sorted(valid_pose_reference_encoders))}")
    active_pose_reference_encoder = _resolve_pose_reference_encoder(clip, requested_pose_reference_encoder)
    pose_control_indices: list[int] = []
    pose_control_reference_latent_cache: dict[tuple[int, int, int], Any] = {}
    structural_reference_used = False
    if active_pose_control_method != "off":
        if active_pose_control_method in {"controlnet", "both"} and pose_control_net is None:
            raise ValueError(f"pose_control_method={active_pose_control_method} requires pose_control_net to be connected")
        if pose_control_count < 1:
            raise ValueError("pose control requires pose_control_images to be connected")
        if active_pose_control_mode == "cell_order" and pose_control_count != len(cells):
            raise ValueError(f"cell_order pose control received {pose_control_count} image(s) for {len(cells)} planned cell(s); connect exactly one control image per cell or use repeat_first/canonical_pose_order")
        if active_pose_control_mode == "canonical_pose_order":
            required_indices = [_pose_control_index(cell, index, active_pose_control_mode) for index, cell in enumerate(cells)]
            if required_indices and max(required_indices) >= pose_control_count:
                raise ValueError(f"canonical_pose_order requires control images in canonical 13-pose order through index {max(required_indices)}, but received {pose_control_count} image(s)")
        # Control references are encoded after crop/resize alignment inside the cell loop.
    first_reference_cell = next(
        (cell for cell in cells if _use_reference_conditioning_for_view(cell.get("view"))),
        None,
    )
    diffusion_component_digests, unfingerprintable_components = _diffusion_component_cache_settings(model, clip, vae)
    cache_settings = {
        "diffusion_components": diffusion_component_digests,
        "render_width": render_width,
        "render_height": render_height,
        "negative_prompt": str(negative_prompt or ""),
        "seed": int(seed),
        "steps": int(steps),
        "cfg": float(cfg),
        "sampler": str(sampler_name),
        "scheduler": str(scheduler),
        "seed_mode": str(seed_mode),
        "reference_mode": reference_mode,
        "reference_end_percent": float(reference_end_percent),
        "reference_images_digest": _tensor_cache_digest(reference_images) if reference_mode in {"user", "user_and_first_cell"} else None,
        "first_cell_reference_source": first_reference_cell if reference_mode in {"first_cell", "user_and_first_cell"} else None,
        "pose_control_method": active_pose_control_method,
        "pose_control_mode": active_pose_control_mode,
        "pose_control_strength": float(pose_control_strength),
        "pose_control_start_percent": float(pose_control_start_percent),
        "pose_control_end_percent": float(pose_control_end_percent),
        "pose_reference_encoder": active_pose_reference_encoder,
        "pose_control_images_digest": _tensor_cache_digest(pose_control_images) if active_pose_control_method != "off" else None,
    }
    cache_resume_disabled_reason = ""
    if active_pose_control_method in {"controlnet", "both"}:
        cache_resume_disabled_reason = "controlnet_state_not_fingerprintable"
    elif unfingerprintable_components:
        cache_resume_disabled_reason = "diffusion_component_state_not_fingerprintable:" + unfingerprintable_components
    cache_resume_enabled = not cache_resume_disabled_reason
    cache_fingerprints = [
        _cell_cache_fingerprint("pose_sheet", cell, index, cache_settings)
        for index, cell in enumerate(cells)
    ]
    started = time.time()
    cached_cell_count = 0
    rendered_cell_count = 0
    total_steps = max(1, len(cells) * max(1, int(steps)))
    pbar = comfy.utils.ProgressBar(total_steps) if hasattr(comfy.utils, "ProgressBar") else None
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    for index, cell in enumerate(cells):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if cache_mode == "resume_and_save" and cache_resume_enabled:
            cached_image = _try_load_cached_cell(cell, sheet_name, index, expected_hw=(render_height, render_width), expected_fingerprint=cache_fingerprints[index])
            if cached_image is not None:
                frames.append(cached_image)
                cached_cell_count += 1
                if (
                    not self_references
                    and reference_mode in {"first_cell", "user_and_first_cell"}
                    and _use_reference_conditioning_for_view(cell.get("view"))
                ):
                    self_references = _encode_reference_images(vae, cached_image)
                    self_reference_frames = [cached_image[:1, :, :, :3]]
                if pbar is not None:
                    pbar.update(max(1, int(steps)))
                continue
        prompt = str(cell.get("prompt") or "")
        cell_negative_prompt = str(cell.get("negative_prompt") or negative_prompt)
        if cell_negative_prompt not in negative_cache:
            negative_cache[cell_negative_prompt] = _encode_clip_text(clip, cell_negative_prompt)
        negative = negative_cache[cell_negative_prompt]
        identity_references = list(user_references)
        identity_reference_frames = list(user_reference_frames)
        if reference_mode in {"first_cell", "user_and_first_cell"}:
            identity_references.extend(self_references)
            identity_reference_frames.extend(self_reference_frames)
        # Native visual references carry framing as well as identity. They are useful for
        # consistently framed portrait/expression cells, but forcing them into tightly
        # cropped no-head detail cells can pull the reference framing (especially faces)
        # back into the crop. Detail continuity is therefore left to the shared prompt,
        # fixed seed, and crop-specific negative constraints.
        if not _use_reference_conditioning_for_view(cell.get("view")):
            identity_references = []
            identity_reference_frames = []
        control_index = None
        control_image = None
        structural_pose_ref = None
        structural_pose_frame = None
        if active_pose_control_method != "off" and float(pose_control_strength) != 0.0:
            control_index = _pose_control_index(cell, index, active_pose_control_mode)
            if control_index < 0 or control_index >= pose_control_count:
                raise ValueError(f"pose control image index {control_index} is outside the connected {pose_control_count}-image batch for cell {index + 1}")
            aligned_control_image = _resize_pose_control_image(pose_control_images[control_index:control_index + 1, :, :, :3], render_width, render_height)
            if active_pose_control_method in {"reference", "both"}:
                cache_key = (control_index, render_width, render_height)
                if cache_key not in pose_control_reference_latent_cache:
                    pose_control_reference_latent_cache[cache_key] = vae.encode(aligned_control_image)
                structural_pose_ref = pose_control_reference_latent_cache[cache_key]
                structural_pose_frame = aligned_control_image
                structural_reference_used = True
            if active_pose_control_method in {"controlnet", "both"}:
                control_image = aligned_control_image
        reference_method = "index_timestep_zero" if active_pose_reference_encoder == "krea2_edit" else None
        positive = _encode_scheduled_reference_conditioning(
            clip,
            prompt,
            cell.get("view"),
            identity_references,
            identity_reference_frames,
            reference_end_percent,
            pose_ref=structural_pose_ref,
            pose_frame=structural_pose_frame,
            pose_start_percent=pose_control_start_percent,
            pose_end_percent=pose_control_end_percent,
            reference_encoder=active_pose_reference_encoder,
            reference_method=reference_method,
            include_prompt_clauses=True,
        )
        negative = _encode_scheduled_reference_conditioning(
            clip,
            cell_negative_prompt,
            cell.get("view"),
            identity_references,
            identity_reference_frames,
            reference_end_percent,
            pose_ref=structural_pose_ref,
            pose_frame=structural_pose_frame,
            pose_start_percent=pose_control_start_percent,
            pose_end_percent=pose_control_end_percent,
            reference_encoder=active_pose_reference_encoder,
            reference_method=reference_method,
            include_prompt_clauses=False,
            precomputed_base_cond=negative,
        )
        if control_image is not None:
            positive, negative = _apply_pose_controlnet(
                positive,
                negative,
                pose_control_net,
                control_image,
                float(pose_control_strength),
                float(pose_control_start_percent),
                float(pose_control_end_percent),
                vae,
            )
        if control_index is not None:
            pose_control_indices.append(control_index)
        latent_image = torch.zeros((1, 4, render_height // compression, render_width // compression), dtype=torch.float32)
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)
        cell_seed = (int(seed) + (index if seed_mode == "per_cell" else 0)) & 0xffffffffffffffff
        noise = comfy.sample.prepare_noise(latent_image, cell_seed, None)
        preview_callback = latent_preview.prepare_callback(model, int(steps))

        def callback(step, x0, x, total_step_count):
            if pbar is not None:
                pbar.update(1)
            if callable(preview_callback):
                preview_callback(step, x0, x, total_step_count)

        samples = comfy.sample.sample(
            model,
            noise,
            int(steps),
            float(cfg),
            str(sampler_name),
            str(scheduler),
            positive,
            negative,
            latent_image,
            denoise=1.0,
            disable_noise=False,
            start_step=None,
            last_step=None,
            force_full_denoise=False,
            noise_mask=None,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=cell_seed,
        )
        image = _decode_sampled_latent(vae, {"samples": samples})[:1].detach().to(device="cpu", dtype=torch.float32).clone()
        frames.append(image)
        rendered_cell_count += 1
        if cache_mode in {"save_cells", "resume_and_save"}:
            _save_cell_to_store(image, cell, sheet_name, index, cache_fingerprint=cache_fingerprints[index])
        if (
            not self_references
            and reference_mode in {"first_cell", "user_and_first_cell"}
            and _use_reference_conditioning_for_view(cell.get("view"))
        ):
            self_references = _encode_reference_images(vae, image)
            self_reference_frames = [image[:1, :, :, :3]]
        del positive, latent_image, noise, samples
    batch = torch.cat(frames, dim=0)
    report = {
        "schema": SCHEMA,
        "batch_render": True,
        "cell_count": len(frames),
        "batch_cache_mode": cache_mode,
        "cache_resume_enabled": bool(cache_resume_enabled),
        "cache_resume_disabled_reason": cache_resume_disabled_reason,
        "cached_cell_count": cached_cell_count,
        "rendered_cell_count": rendered_cell_count,
        "requested_width": int(width),
        "requested_height": int(height),
        "render_width": render_width,
        "render_height": render_height,
        "latent_compression": compression,
        "seed": int(seed),
        "seed_mode": str(seed_mode),
        "steps": int(steps),
        "cfg": float(cfg),
        "sampler": str(sampler_name),
        "scheduler": str(scheduler),
        "per_cell_negative_prompts": any(str(cell.get("negative_prompt") or "") != str(negative_prompt or "") for cell in cells),
        "reference_mode": reference_mode,
        "user_reference_count": len(user_references),
        "self_reference_count": len(self_references),
        "reference_latents_used": bool(user_references or self_references or structural_reference_used),
        "reference_end_percent": float(reference_end_percent),
        "pose_control_method": active_pose_control_method,
        "requested_pose_control_method": requested_pose_control_method,
        "pose_control_mode": active_pose_control_mode,
        "requested_pose_control_mode": requested_pose_control_mode,
        "pose_control_image_count": pose_control_count,
        "pose_control_indices": pose_control_indices,
        "pose_control_strength": float(pose_control_strength),
        "pose_control_start_percent": float(pose_control_start_percent),
        "pose_control_end_percent": float(pose_control_end_percent),
        "pose_reference_encoder": active_pose_reference_encoder,
        "requested_pose_reference_encoder": requested_pose_reference_encoder,
        "pose_control_used": bool(pose_control_indices),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    return batch, report


def _resize_images_for_refinement(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    import torch.nn.functional as F

    if images is None or not torch.is_tensor(images) or len(images.shape) != 4:
        raise ValueError("expression refinement requires a ComfyUI IMAGE batch")
    batch = images[..., :3].detach().to(device="cpu", dtype=torch.float32).movedim(-1, 1)
    if int(batch.shape[-2]) != int(height) or int(batch.shape[-1]) != int(width):
        batch = F.interpolate(batch, size=(int(height), int(width)), mode="bilinear", align_corners=False, antialias=True)
    return batch.movedim(1, -1).clamp(0, 1).contiguous()


def _aspect_preserving_refine_size(source_w: int, source_h: int, target_w: int, target_h: int, compression: int = 8) -> tuple[int, int]:
    """Choose a compression-aligned refinement size preserving source aspect ratio."""
    snap = max(1, int(compression or 8))
    sw = max(1, int(source_w))
    sh = max(1, int(source_h))
    area = max(float(snap * snap), float(max(1, int(target_w)) * max(1, int(target_h))))
    aspect = sw / float(sh)
    rw = max(snap, int(round(math.sqrt(area * aspect) / snap)) * snap)
    rh = max(snap, int(round(math.sqrt(area / aspect) / snap)) * snap)
    return rw, rh


def _expression_refinement_negative_constraints(expression: str) -> str:
    expression = str(expression or "neutral").strip().lower()
    if expression not in EXPRESSION_KEYS:
        return ""
    additions: list[str] = []
    if expression != "crying":
        additions.append("crying, tears, tear tracks, watery eyes, sweat drops")
    if expression not in {"smile", "smirk", "laugh", "closed-eyes", "wink", "embarrassed", "pleasure"}:
        additions.append("smiling, grinning, laughing, happy expression")
    if expression != "anger":
        additions.append("angry scowl, furious expression")
    return ", ".join(additions)


def _expression_refinement_positive_constraints(expression: str) -> str:
    expression = str(expression or "neutral").strip().lower()
    if expression not in EXPRESSION_KEYS:
        return "Expression detail target: match the transferred captured expression faithfully, preserving its exact eye, brow, cheek, and mouth detail."
    if expression == "crying":
        return "Expression detail target: wet eyes and visible tears, wet swollen lower eyelids, glossy tear tracks running down both cheeks, raised pinched brows, mouth corners pulled down, unmistakably crying."
    if expression == "anger":
        return "Expression detail target: dry eyes and dry cheeks, knitted brows, a hard fixed stare, mouth corners pulled down, unmistakably angry."
    if expression in {"smile", "smirk", "laugh", "closed-eyes", "wink", "embarrassed", "pleasure"}:
        return "Expression detail target: dry eyes and dry cheeks, lifted mouth corners, engaged eyes, unmistakably positive."
    if expression in {"tongue-out", "ahego"}:
        return "Expression detail target: natural open mouth with visible tongue detail matching the requested expression."
    return "Expression detail target: dry eyes and dry cheeks, with facial detail matching the requested expression."


def _expression_face_region_mask(face_mask: Any, height: int, width: int) -> torch.Tensor | None:
    """Resize LivePortrait's face paste mask to the refinement frame."""
    if not torch.is_tensor(face_mask):
        return None
    mask = face_mask.detach().to(device="cpu", dtype=torch.float32)
    if mask.dim() == 4:
        mask = mask[0]
    if mask.dim() == 3:
        if int(mask.shape[0]) == 1:
            mask = mask[0]
        elif int(mask.shape[-1]) in {1, 3}:
            mask = mask[..., 0]
    if mask.dim() != 2:
        return None
    if int(mask.shape[0]) != int(height) or int(mask.shape[1]) != int(width):
        import torch.nn.functional as F
        mask = F.interpolate(mask[None, None], size=(int(height), int(width)), mode="bilinear", align_corners=False)[0, 0]
    return mask.clamp(0, 1).contiguous()


def _fallback_face_region_mask(height: int, width: int) -> torch.Tensor:
    """Central face-shaped fallback; never a whole-frame refinement mask."""
    yy = torch.arange(height, dtype=torch.float32)[:, None]
    xx = torch.arange(width, dtype=torch.float32)[None, :]
    center_x = width * 0.5
    center_y = height * 0.43
    radius_x = max(12.0, width * 0.31)
    radius_y = max(16.0, height * 0.43)
    distance = torch.sqrt(((xx - center_x) / radius_x) ** 2 + ((yy - center_y) / radius_y) ** 2)
    edge = torch.clamp((1.08 - distance) / 0.30, 0.0, 1.0)
    smooth = edge * edge * (3.0 - 2.0 * edge)
    return smooth.expand(1, height, width).contiguous()


def _expression_refinement_region_mask(image: torch.Tensor, expression: str, face_mask: Any = None) -> tuple[torch.Tensor, str]:
    """Pixel mask limiting refinement to expressive facial regions.

    Low-denoise refinement is needed mainly to synthesize teeth/open mouths and
    crying detail. It must never rewrite the whole image: doing so changes the
    armor, hair, lighting, background, and perceived identity. LivePortrait's
    paste mask bounds full-face expressions; mouth-only expressions are further
    restricted to the mouth/chin area so their eyes remain anchored.
    """
    frame = image[0] if image.dim() == 4 else image
    height, width = int(frame.shape[-3]), int(frame.shape[-2])
    expr = str(expression or "neutral").strip().lower()
    face_region = _expression_face_region_mask(face_mask, height, width)
    if face_region is None:
        face_region = _fallback_face_region_mask(height, width)[0]
    rgb = (frame[..., :3].detach().cpu().clamp(0, 1) * 255).byte().numpy()
    landmarks = None
    try:
        from .expression_engine.engine import ENGINE
        landmarks = ENGINE.face_landmarks(rgb)
    except Exception:
        landmarks = None

    eye_detail_expressions = expr in {"crying", "ahego"} or expr not in EXPRESSION_KEYS
    if landmarks:
        yy = torch.arange(height, dtype=torch.float32)[:, None]
        xx = torch.arange(width, dtype=torch.float32)[None, :]
        nose_y = float(landmarks["nose"][1])
        mouth_x = (float(landmarks["right_mouth"][0]) + float(landmarks["left_mouth"][0])) * 0.5
        mouth_y = (float(landmarks["right_mouth"][1]) + float(landmarks["left_mouth"][1])) * 0.5
        mouth_width = abs(float(landmarks["right_mouth"][0]) - float(landmarks["left_mouth"][0]))
        nose_mouth = max(8.0, mouth_y - nose_y)
        radius_x = max(18.0, mouth_width * 1.08)
        radius_y = max(14.0, nose_mouth * 1.85)
        center_y = mouth_y + nose_mouth * 0.15

        def ellipse(cx, cy, rx, ry, feather_width=0.32):
            dist = torch.sqrt(((xx - float(cx)) / max(1.0, float(rx))) ** 2 + ((yy - float(cy)) / max(1.0, float(ry))) ** 2)
            edge_width = torch.clamp((1.12 - dist) / max(0.05, float(feather_width)), 0.0, 1.0)
            return edge_width * edge_width * (3.0 - 2.0 * edge_width)

        def vertical_channel(cx, top, bottom, half_width, feather=5.0):
            x_edge = torch.clamp((float(half_width) + feather - torch.abs(xx - float(cx))) / max(1.0, 2.0 * feather), 0.0, 1.0)
            y_start = torch.clamp((yy - (float(top) - feather)) / max(1.0, 2.0 * feather), 0.0, 1.0)
            y_end = torch.clamp(((float(bottom) + feather) - yy) / max(1.0, 2.0 * feather), 0.0, 1.0)
            edge = torch.minimum(torch.minimum(x_edge, y_start), y_end)
            return edge * edge * (3.0 - 2.0 * edge)

        mouth_mask = ellipse(mouth_x, center_y, radius_x, radius_y)
        detail_mask = mouth_mask
        mask_mode = "mouth_region_preserve_eyes"
        if eye_detail_expressions:
            eye_distance = max(12.0, abs(float(landmarks["right_eye"][0]) - float(landmarks["left_eye"][0])))
            eye_rx = max(12.0, eye_distance * 0.34)
            # Extend downward from the eyelids along the tear/wetness path without
            # opening up the cheeks, jawline, nose bridge, hair, or face contour.
            eye_ry = max(10.0, eye_distance * 0.46)
            eye_shift = eye_distance * 0.15
            right_eye = ellipse(float(landmarks["right_eye"][0]), float(landmarks["right_eye"][1]) + eye_shift, eye_rx, eye_ry, 0.38)
            left_eye = ellipse(float(landmarks["left_eye"][0]), float(landmarks["left_eye"][1]) + eye_shift, eye_rx, eye_ry, 0.38)
            eye_mask = torch.maximum(right_eye, left_eye)
            # Crying reads primarily through the brow-eye complex. Open a small
            # brow band while still keeping the forehead, hairline, nose bridge,
            # and face contour anchored by the surrounding pixels.
            brow_rx = max(12.0, eye_distance * 0.38)
            brow_ry = max(6.0, eye_distance * 0.20)
            brow_shift = eye_distance * 0.24
            right_brow = ellipse(float(landmarks["right_eye"][0]), float(landmarks["right_eye"][1]) - brow_shift, brow_rx, brow_ry, 0.42)
            left_brow = ellipse(float(landmarks["left_eye"][0]), float(landmarks["left_eye"][1]) - brow_shift, brow_rx, brow_ry, 0.42)
            detail_mask = torch.maximum(mouth_mask, torch.maximum(eye_mask, torch.maximum(right_brow, left_brow)))
            mask_mode = "mouth_eye_brow_detail_region" if expr in {"crying", "ahego"} else "mouth_eye_brow_detail_region_captured"
            if expr == "crying":
                tear_half_width = max(3.5, eye_distance * 0.13)
                tear_top_offset = eye_distance * 0.10
                tear_bottom_offset = eye_distance * 1.10
                right_tear = vertical_channel(
                    float(landmarks["right_eye"][0]),
                    float(landmarks["right_eye"][1]) + tear_top_offset,
                    float(landmarks["right_eye"][1]) + tear_bottom_offset,
                    tear_half_width,
                )
                left_tear = vertical_channel(
                    float(landmarks["left_eye"][0]),
                    float(landmarks["left_eye"][1]) + tear_top_offset,
                    float(landmarks["left_eye"][1]) + tear_bottom_offset,
                    tear_half_width,
                )
                detail_mask = torch.maximum(detail_mask, torch.maximum(right_tear, left_tear))
                mask_mode = "mouth_eye_brow_tear_detail_region"
        return (detail_mask * face_region).unsqueeze(0).contiguous(), mask_mode

    if eye_detail_expressions:
        # Without landmarks there is no safe way to localize detail synthesis;
        # use the bounded face fallback rather than the historical whole-frame mask.
        return face_region.unsqueeze(0).contiguous(), "face_region_detail_fallback"

    split_y = height * 0.56
    feather = max(6.0, height * 0.07)
    y = torch.arange(height, dtype=torch.float32)[:, None]
    edge = torch.clamp((y - (float(split_y) - feather)) / max(1.0, 2.0 * feather), 0.0, 1.0)
    smooth = edge * edge * (3.0 - 2.0 * edge)
    return (smooth * face_region).expand(1, height, width).contiguous(), "lower_face_preserve_eyes"


def _refine_expression_images(model: Any, clip: Any, vae: Any, images: torch.Tensor, cells: list[dict[str, Any]], negative_prompt: str, width: int, height: int, seed: int, steps: int, cfg: float, sampler_name: str, scheduler: str, seed_mode: str, refine_mode: str, denoise: float, cell_indices: list[int] | None = None, face_masks: Any = None) -> tuple[torch.Tensor, dict[str, Any]]:
    """Low-denoise image-to-image refinement for geometry-transferred expressions."""
    import comfy.model_management
    import comfy.sample
    import comfy.utils
    import latent_preview

    refine_mode = str(refine_mode or "off").strip().lower()
    valid_modes = {"off", "non_neutral", "all"}
    if refine_mode not in valid_modes:
        raise ValueError(f"Unknown transfer_refine_mode {refine_mode!r}; choose one of: {', '.join(sorted(valid_modes))}")
    compression = _latent_compression(model)
    render_width = max(compression, int(round(int(width) / compression)) * compression)
    render_height = max(compression, int(round(int(height) / compression)) * compression)
    resized = _resize_images_for_refinement(images, render_width, render_height)
    negative_cache: dict[str, Any] = {}
    frames: list[torch.Tensor] = []
    refined_indices: list[int] = []
    skipped_indices: list[int] = []
    mask_modes: list[str] = []
    started = time.time()
    sheet_indices = list(cell_indices) if cell_indices is not None else list(range(len(cells)))
    if len(sheet_indices) != len(cells):
        raise ValueError("cell_indices must match the number of expression images being refined")
    # Generic image-reference latents are not a substitute for disentangled
    # identity conditioning in low-denoise expression edits. Live A/B testing
    # showed that, when active, they pull the edited region back toward the
    # neutral source and suppress the expression; when inactive they add no
    # protection because exact pixel compositing already anchors identity
    # outside the anatomical detail mask. Keep this refinement text-only until
    # a purpose-trained identity/expression backend is integrated.
    for local_index, cell in enumerate(cells):
        index = int(sheet_indices[local_index])
        comfy.model_management.throw_exception_if_processing_interrupted()
        source = resized[local_index:local_index + 1]
        expression = str(cell.get("expression") or "neutral").strip().lower()
        should_refine = refine_mode == "all" or (refine_mode == "non_neutral" and expression != "neutral")
        if not should_refine:
            frames.append(source)
            skipped_indices.append(index)
            continue
        prompt = str(cell.get("prompt") or "").rstrip()
        refinement_clause = (
            "Image-to-image expression refinement: preserve exactly the same person, identity, face geometry, pose, "
            "framing, hair, skin tone, lighting, wardrobe, and background. Keep the transferred expression direction, "
            "but synthesize natural expression-specific facial detail, skin texture, teeth or tears only where the "
            "expression calls for them. Do not change the identity, crop, or composition."
        )
        refinement_clause += " " + _expression_refinement_positive_constraints(expression)
        prompt = (prompt + "\n" if prompt else "") + refinement_clause
        cell_negative_prompt = str(cell.get("negative_prompt") or negative_prompt)
        expression_negative = _expression_refinement_negative_constraints(expression)
        if expression_negative:
            cell_negative_prompt = (cell_negative_prompt + ", " if cell_negative_prompt else "") + expression_negative
        if cell_negative_prompt not in negative_cache:
            negative_cache[cell_negative_prompt] = _encode_clip_text(clip, cell_negative_prompt)
        negative_base = negative_cache[cell_negative_prompt]
        positive = _encode_clip_text(clip, prompt)
        negative = negative_base
        latent_image = vae.encode(source)
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent_image)
        cell_seed = (int(seed) + 1009 + (index if seed_mode == "per_cell" else 0)) & 0xffffffffffffffff
        noise = comfy.sample.prepare_noise(latent_image, cell_seed, None)
        local_face_mask = face_masks[local_index:local_index + 1] if torch.is_tensor(face_masks) and int(face_masks.shape[0]) > local_index else None
        noise_mask, mask_mode = _expression_refinement_region_mask(source, expression, local_face_mask)
        mask_modes.append(mask_mode)
        callback = latent_preview.prepare_callback(model, int(steps))
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
        samples = comfy.sample.sample(
            model,
            noise,
            int(steps),
            float(cfg),
            str(sampler_name),
            str(scheduler),
            positive,
            negative,
            latent_image,
            denoise=float(denoise),
            disable_noise=False,
            start_step=None,
            last_step=None,
            force_full_denoise=False,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=cell_seed,
        )
        refined = _decode_sampled_latent(vae, {"samples": samples})[:1].detach().to(device="cpu", dtype=torch.float32).clone()
        pixel_mask = noise_mask
        if pixel_mask.dim() == 3:
            pixel_mask = pixel_mask.unsqueeze(-1)
        if int(pixel_mask.shape[1]) != int(source.shape[1]) or int(pixel_mask.shape[2]) != int(source.shape[2]):
            import torch.nn.functional as F
            pixel_mask = F.interpolate(pixel_mask.movedim(-1, 1), size=(int(source.shape[1]), int(source.shape[2])), mode="bilinear", align_corners=False).movedim(1, -1)
        pixel_mask = pixel_mask.to(device=refined.device, dtype=refined.dtype).clamp(0, 1)
        frames.append((source.to(device=refined.device, dtype=refined.dtype) * (1.0 - pixel_mask) + refined * pixel_mask).clamp(0, 1))
        refined_indices.append(index)
        del positive, latent_image, noise, samples
    batch = torch.cat(frames, dim=0)
    report = {
        "mode": refine_mode,
        "denoise": float(denoise),
        "requested_width": int(width),
        "requested_height": int(height),
        "render_width": render_width,
        "render_height": render_height,
        "latent_compression": compression,
        "refined_indices": refined_indices,
        "skipped_indices": skipped_indices,
        "refined_count": len(refined_indices),
        "expression_negative_constraints": True,
        "expression_positive_constraints": True,
        "regional_mask_modes": mask_modes,
        "identity_reference_count": 0,
        "identity_reference_end_percent": None,
        "identity_reference_mode": "disabled_generic_reference_suppresses_expression",
        "pixel_space_region_composite": True,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    return batch, report


def _render_expression_transfer_sheet(model: Any, clip: Any, vae: Any, cells: list[dict[str, Any]], negative_prompt: str, width: int, height: int, seed: int, steps: int, cfg: float, sampler_name: str, scheduler: str, seed_mode: str, reference_images: Any = None, reference_mode: str = "off", reference_end_percent: float = 1.0, transfer_source: str = "generated_neutral", transfer_strength: float = 1.0, transfer_crop_factor: float = 1.7, transfer_style_index: int = 0, anchor_cells: list[dict[str, Any]] | None = None, transfer_refine_mode: str = "off", transfer_refine_denoise: float = 0.50, captured_expression_json: Any = None, sheet_name: str = "", batch_cache_mode: str = "off") -> tuple[torch.Tensor, dict[str, Any]]:
    """Render an expression sheet from one identity anchor instead of resampling every cell."""
    if not cells:
        raise ValueError("The sheet plan contains no cells to batch-render")
    cache_mode = str(batch_cache_mode or "off").strip().lower()
    if cache_mode not in {"off", "save_cells", "resume_and_save"}:
        raise ValueError(f"Unknown batch_cache_mode {cache_mode!r}; choose one of: off, resume_and_save, save_cells")
    supported_views = {"face", "portrait", "portrait-three-quarter"}
    bad_views = sorted({str(cell.get("view") or "face") for cell in cells} - supported_views)
    if bad_views:
        raise ValueError("expression transfer requires a view containing the whole face (face, portrait, or portrait-three-quarter); unsupported: " + ", ".join(bad_views))
    refine_mode = str(transfer_refine_mode or "off").strip().lower()
    valid_refine_modes = {"off", "non_neutral", "all"}
    if refine_mode not in valid_refine_modes:
        raise ValueError(f"Unknown transfer_refine_mode {refine_mode!r}; choose one of: {', '.join(sorted(valid_refine_modes))}")
    started = time.time()
    source_mode = str(transfer_source or "generated_neutral").strip().lower()
    if source_mode not in {"generated_neutral", "connected_reference"}:
        raise ValueError("transfer_source must be generated_neutral or connected_reference")
    diffusion_required = source_mode == "generated_neutral" or refine_mode != "off"
    if diffusion_required:
        diffusion_component_digests, unfingerprintable_components = _diffusion_component_cache_settings(model, clip, vae)
    else:
        diffusion_component_digests, unfingerprintable_components = {"not_used": True}, ""
    cache_resume_disabled_reason = "diffusion_component_state_not_fingerprintable:" + unfingerprintable_components if unfingerprintable_components else ""
    cache_resume_enabled = not cache_resume_disabled_reason
    cache_settings = {
        "diffusion_components": diffusion_component_digests,
        "width": int(width),
        "height": int(height),
        "negative_prompt": str(negative_prompt or ""),
        "seed": int(seed),
        "steps": int(steps),
        "cfg": float(cfg),
        "sampler": str(sampler_name),
        "scheduler": str(scheduler),
        "seed_mode": str(seed_mode),
        "reference_mode": str(reference_mode or "off"),
        "reference_end_percent": float(reference_end_percent),
        "reference_images_digest": _tensor_cache_digest(reference_images),
        "transfer_source": source_mode,
        "transfer_strength": float(transfer_strength),
        "transfer_crop_factor": float(transfer_crop_factor),
        "transfer_style_index": int(transfer_style_index),
        "transfer_refine_mode": refine_mode,
        "transfer_refine_denoise": float(transfer_refine_denoise),
        "captured_expression": captured_expression_json,
        "anchor_cells": anchor_cells or [],
        "expression_transfer_refinement_version": 2,
    }
    cache_fingerprints = [
        _cell_cache_fingerprint("expression_transfer", cell, index, cache_settings)
        for index, cell in enumerate(cells)
    ]
    cached_frames: dict[int, torch.Tensor] = {}
    missing_indices: list[int] = []
    if cache_mode == "resume_and_save" and cache_resume_enabled:
        for index, cell in enumerate(cells):
            cached = _try_load_cached_cell(cell, sheet_name, index, expected_fingerprint=cache_fingerprints[index])
            if cached is not None:
                cached_frames[index] = cached
            else:
                missing_indices.append(index)
    else:
        missing_indices = list(range(len(cells)))

    resumed_cell_count = len(cached_frames)
    rendered_cell_count = len(missing_indices)
    saved_cell_count = 0
    transfer_items: list[dict[str, Any]] = []
    anchor_report: dict[str, Any] = {"mode": source_mode}
    refinement_report: dict[str, Any] = {"mode": refine_mode, "refined_count": 0}

    _face_masks = None
    if missing_indices:
        if source_mode == "connected_reference":
            if reference_images is None or not torch.is_tensor(reference_images) or len(reference_images.shape) < 4 or int(reference_images.shape[0]) < 1:
                raise ValueError("transfer_source=connected_reference requires reference_images to be connected")
            source = reference_images[:1, :, :, :3].detach().to(device="cpu", dtype=torch.float32).clone()
            anchor_report["source"] = "first_connected_reference_image"
        else:
            if not anchor_cells:
                raise ValueError("generated_neutral expression transfer requires a neutral anchor cell prompt")
            anchor_batch, diffusion_report = _render_cells_internally(
                model, clip, vae, anchor_cells[:1], negative_prompt, width, height, seed, steps, cfg,
                sampler_name, scheduler, seed_mode, reference_images, reference_mode, reference_end_percent,
            )
            source = anchor_batch[:1].detach().to(device="cpu", dtype=torch.float32).clone()
            anchor_report["source"] = "generated_neutral_anchor"
            anchor_report["diffusion"] = diffusion_report
        missing_cells = [cells[i] for i in missing_indices]
        expressions = [str(cell.get("expression") or "neutral") for cell in missing_cells]
        from .expression_transfer import render_expression_batch
        rendered_batch, _face_masks, transfer_items = render_expression_batch(
            source,
            expressions,
            strength=float(transfer_strength),
            crop_factor=float(transfer_crop_factor),
            style_index=int(transfer_style_index),
            captured_expression=captured_expression_json,
        )
        if refine_mode == "off":
            refinement_report = {"mode": "off", "refined_count": 0}
        elif model is not None and clip is not None and vae is not None:
            refine_w, refine_h = int(width), int(height)
            if source_mode == "connected_reference":
                refine_w, refine_h = _aspect_preserving_refine_size(int(source.shape[2]), int(source.shape[1]), width, height, _latent_compression(model))
            rendered_batch, refinement_report = _refine_expression_images(
                model, clip, vae, rendered_batch, missing_cells, negative_prompt, refine_w, refine_h, seed, steps, cfg,
                sampler_name, scheduler, seed_mode, refine_mode, float(transfer_refine_denoise), cell_indices=missing_indices,
                face_masks=_face_masks,
            )
        else:
            refinement_report = {
                "mode": refine_mode,
                "denoise": float(transfer_refine_denoise),
                "refined_count": 0,
                "skipped": True,
                "reason": "model_clip_vae_not_connected",
            }
        for local_pos, cell_idx in enumerate(missing_indices):
            frame = rendered_batch[local_pos:local_pos + 1]
            cached_frames[cell_idx] = frame
            if cache_mode in {"save_cells", "resume_and_save"}:
                _save_cell_to_store(frame, cells[cell_idx], sheet_name, cell_idx, cache_fingerprint=cache_fingerprints[cell_idx])
                saved_cell_count += 1
    else:
        anchor_report["source"] = "resumed_all_cells_from_disk_cache"

    ordered_frames = [cached_frames[i] for i in range(len(cells))]
    target_h = int(ordered_frames[0].shape[1])
    target_w = int(ordered_frames[0].shape[2])
    batch = torch.cat(
        [_harmonize_frame_size(f, target_h, target_w, "fit_first") for f in ordered_frames],
        dim=0,
    )
    report = {
        "schema": SCHEMA,
        "batch_render": True,
        "expression_render_mode": "transfer",
        "cell_count": len(cells),
        "batch_cache_mode": cache_mode,
        "cache_resume_enabled": bool(cache_resume_enabled),
        "cache_resume_disabled_reason": cache_resume_disabled_reason,
        "resumed_cell_count": resumed_cell_count,
        "rendered_cell_count": rendered_cell_count,
        "saved_cell_count": saved_cell_count,
        "requested_width": int(width),
        "requested_height": int(height),
        "seed": int(seed),
        "seed_mode": str(seed_mode),
        "steps": int(steps),
        "cfg": float(cfg),
        "sampler": str(sampler_name),
        "scheduler": str(scheduler),
        "reference_mode": str(reference_mode),
        "reference_end_percent": float(reference_end_percent),
        "transfer_source": source_mode,
        "transfer_strength": float(transfer_strength),
        "transfer_crop_factor": float(transfer_crop_factor),
        "transfer_style_index": int(transfer_style_index),
        "transfer_refine_mode": refine_mode,
        "transfer_refine_denoise": float(transfer_refine_denoise),
        "captured_expression_connected": bool(str(captured_expression_json or "").strip()) if isinstance(captured_expression_json, str) else captured_expression_json is not None,
        "refinement": refinement_report,
        "anchor": anchor_report,
        "transfer_items": transfer_items,
        "face_mask_batch_items": int(_face_masks.shape[0]) if _face_masks is not None else 0,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    return batch, report


def _planner_batch_tail(plan_output: io.NodeOutput, model: Any, clip: Any, vae: Any, width: int, height: int, seed: int, steps: int, cfg: float, sampler_name: str, scheduler: str, seed_mode: str, reference_images: Any = None, reference_mode: str = "off", reference_end_percent: float = 1.0, expression_transfer_options: dict[str, Any] | None = None, anchor_cells_json: str | None = None, pose_control_options: dict[str, Any] | None = None, batch_cache_mode: str = "off") -> tuple[Any, Any, str]:
    connected = [model is not None, clip is not None, vae is not None]
    transfer_options = expression_transfer_options or {}
    transfer_reference_only = (
        str(transfer_options.get("mode") or "diffusion") == "transfer"
        and str(transfer_options.get("source") or "generated_neutral") == "connected_reference"
        and torch.is_tensor(reference_images)
        and len(reference_images.shape) == 4
        and int(reference_images.shape[0]) > 0
    )
    if not any(connected) and not transfer_reference_only:
        placeholder = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
        report = {"schema": SCHEMA, "batch_render": False, "reason": "model_clip_vae_not_connected"}
        return placeholder, placeholder.clone(), json.dumps(report, sort_keys=True, separators=(",", ":"))
    if not all(connected) and not transfer_reference_only:
        missing = [name for name, present in zip(("model", "clip", "vae"), connected) if not present]
        raise ValueError(f"Internal batch rendering requires model, clip, and vae together; missing: {', '.join(missing)}")
    cells_json = str(plan_output[1])
    layout_json = str(plan_output[2])
    negative_prompt = str(plan_output[6] or "")
    document = _parse_sheet_document(cells_json)
    sheet_name = str(document.get("name") or document.get("sheet_type") or "")
    cells = _parse_sheet_cells(cells_json)
    if str(transfer_options.get("mode") or "diffusion") == "transfer":
        anchor_cells = _parse_sheet_cells(anchor_cells_json) if anchor_cells_json else None
        batch, report = _render_expression_transfer_sheet(
            model, clip, vae, cells, negative_prompt, width, height, seed, steps, cfg, sampler_name, scheduler, seed_mode,
            reference_images, reference_mode, reference_end_percent,
            str(transfer_options.get("source") or "generated_neutral"),
            float(transfer_options.get("strength", 1.0)),
            float(transfer_options.get("crop_factor", 1.7)),
            int(transfer_options.get("style_index", 0)),
            anchor_cells,
            str(transfer_options.get("refine_mode", "off")),
            float(transfer_options.get("refine_denoise", 0.50)),
            transfer_options.get("captured_expression_json"),
            sheet_name=sheet_name,
            batch_cache_mode=batch_cache_mode,
        )
    else:
        pose_options = pose_control_options or {}
        batch, report = _render_cells_internally(
            model, clip, vae, cells, negative_prompt, width, height, seed, steps, cfg, sampler_name, scheduler, seed_mode,
            reference_images, reference_mode, reference_end_percent,
            pose_options.get("images"), pose_options.get("control_net"), str(pose_options.get("method") or "auto"), str(pose_options.get("map_mode") or "auto"),
            float(pose_options.get("strength", 1.0)), float(pose_options.get("start_percent", 0.0)), float(pose_options.get("end_percent", 1.0)),
            str(pose_options.get("reference_encoder") or "auto"),
            sheet_name=sheet_name,
            batch_cache_mode=batch_cache_mode,
        )
    composed = CharacterDesignerSheetComposer.execute(batch, cells_json=cells_json, layout_json=layout_json, allow_partial=False)
    report["sheet_width"] = int(composed[3])
    report["sheet_height"] = int(composed[4])
    return composed[0], batch, json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _finish_planner_output(plan_output: io.NodeOutput, model: Any, clip: Any, vae: Any, width: int, height: int, seed: int, steps: int, cfg: float, sampler_name: str, scheduler: str, seed_mode: str, reference_images: Any = None, reference_mode: str = "off", reference_end_percent: float = 1.0, expression_transfer_options: dict[str, Any] | None = None, anchor_cells_json: str | None = None, pose_control_options: dict[str, Any] | None = None, batch_cache_mode: str = "off") -> io.NodeOutput:
    sheet_image, cell_images, report_json = _planner_batch_tail(plan_output, model, clip, vae, width, height, seed, steps, cfg, sampler_name, scheduler, seed_mode, reference_images, reference_mode, reference_end_percent, expression_transfer_options, anchor_cells_json, pose_control_options, batch_cache_mode=batch_cache_mode)
    return io.NodeOutput(*plan_output, sheet_image, cell_images, report_json)


class CharacterDesignerPoseSheetPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerPoseSheetPlanner",
            display_name="Character Designer | Pose Sheet Planner",
            category="Character Designer/Sheets",
            description="Plan a modular pose/view character sheet. With no diffusion inputs it emits prompts and layout only; with MODEL, CLIP, and VAE connected it internally batch-renders exactly the selected cells and returns the composed sheet.",
            search_aliases=["Character Designer", "character sheet", "pose sheet", "13 poses", "turnaround", "model agnostic"],
            not_idempotent=True,
            inputs=[
                io.String.Input("character_description", multiline=True, default="", tooltip="Identity, body, wardrobe, style, and continuity description shared by every cell."),
                io.Combo.Input("sheet_mode", options=["pose_sheet", "view_sheet", "pose_view_matrix"], default="pose_sheet", tooltip="pose_sheet: all selected poses in one view. view_sheet: selected views in neutral pose. matrix: cross-product."),
                io.Combo.Input("pose_set", options=[*list(POSE_SETS), "from_control"], default="all_13"),
                io.String.Input("custom_poses", multiline=True, default="", optional=True, tooltip="Comma/newline separated pose keys used when pose_set is custom."),
                io.Combo.Input("view_set", options=["front_only", "core_4_views", "classic_13_views", "all_safe_views", "custom"], default="front_only"),
                io.String.Input("custom_views", multiline=True, default="", optional=True, tooltip="Comma/newline separated view keys used when view_set is custom."),
                io.Combo.Input("medium", options=list(IMAGE_MEDIUMS), default="photo"),
                io.String.Input("negative_prompt", multiline=True, default="", optional=True),
                io.String.Input("reference_roles", multiline=True, default="", optional=True, tooltip="One role per line, optionally '1: face and hair'. Used for reference-aware prompts."),
                io.Combo.Input("reference_style", options=["plain_roles", "h3_tags", "none"], default="plain_roles", tooltip="plain_roles is model-agnostic; h3_tags emits <Picture N> ownership language."),
                io.Combo.Input("prompt_style", options=["model_agnostic", "h3_structured"], default="model_agnostic", tooltip="model_agnostic uses plain natural language; h3_structured uses MiniMax-style prompt sections."),
                io.String.Input("pose_guidance", optional=True, force_input=True, tooltip="Optional prompt_hint or pose guidance from Character Designer 3D Poser."),
                *_layout_inputs("grid", 5),
                io.Boolean.Input("embed_negative_in_prompt", default=False, label_on="embed in positive", label_off="separate negative", tooltip="Off is the backend-standard path: negative_prompt is emitted separately. On also embeds it in positive prompt text for backends with no negative conditioning input."),
                io.String.Input("sheet_name", default="pose_sheet", optional=True, tooltip="Stable folder/manifest name used by Cell Image Saver and Saved Cell Batch Loader. Change it when multiple characters or independent sheets coexist."),
                *_batch_generation_inputs(pose_control=True),
                io.Combo.Input("batch_cache_mode", options=["off", "save_cells", "resume_and_save"], default="off", optional=True, tooltip="off renders in memory only; save_cells writes each finished cell to output/CharacterDesignerSheets/<sheet_name>/cells as it completes; resume_and_save reloads matching saved cells from disk and only renders missing ones."),
            ],
            outputs=[
                io.String.Output("sheet_prompt", display_name="sheet_prompt"),
                io.String.Output("cells_json", display_name="cells_json"),
                io.String.Output("layout_json", display_name="layout_json"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("rows", display_name="rows"),
                io.Int.Output("columns", display_name="columns"),
                io.String.Output("negative_prompt", display_name="negative_prompt"),
                io.Int.Output("sheet_width", display_name="sheet_width"),
                io.Int.Output("sheet_height", display_name="sheet_height"),
                *_batch_generation_outputs(),
            ],
        )

    @classmethod
    def execute(cls, character_description="", sheet_name="pose_sheet", sheet_mode="pose_sheet", pose_set="all_13", custom_poses="", view_set="front_only", custom_views="", medium="photo", negative_prompt="", embed_negative_in_prompt=False, reference_roles="", reference_style="plain_roles", prompt_style="model_agnostic", pose_guidance=None, layout="grid", columns=5, short_edge=1536, aspect="3:2", gap=16, padding=24, captions=True, background="neutral", background_color="#101014", fit="contain", model=None, clip=None, vae=None, batch_width=768, batch_height=1024, batch_seed=0, batch_steps=16, batch_cfg=1.0, batch_sampler="euler", batch_scheduler="simple", batch_seed_mode="fixed", reference_images=None, batch_reference_mode="off", batch_reference_end_percent=1.0, pose_control_images=None, pose_control_net=None, pose_control_method="auto", pose_control_map_mode="auto", pose_control_strength=1.0, pose_control_start_percent=0.0, pose_control_end_percent=1.0, pose_reference_encoder="auto", batch_cache_mode="off") -> io.NodeOutput:
        is_from_control = str(pose_set or "").strip().lower() == "from_control"
        pose_control_active = (
            _pose_control_batch_count(pose_control_images) > 0
            and str(pose_control_method or "auto").strip().lower() != "off"
            and str(pose_control_map_mode or "auto").strip().lower() != "off"
            and float(pose_control_strength) != 0.0
        )
        custom_control_labels = [
            part.strip()
            for part in re.split(r"[\r\n,;]+", str(custom_poses or ""))
            if part.strip()
        ] if is_from_control else []
        if is_from_control:
            from_control_count = len(custom_control_labels) if custom_control_labels else max(1, _pose_control_batch_count(pose_control_images))
            pose_keys = ["neutral"] * from_control_count
        else:
            pose_keys = _choose_keys(pose_set, POSE_SETS, custom_poses, set(POSE_KEYS), "pose keys")
        view_presets = {
            "front_only": ["front"],
            "core_4_views": CORE_VIEWS,
            "classic_13_views": CLASSIC_13_VIEWS,
            "all_safe_views": SAFE_DETAIL_VIEWS,
            "custom": [],
        }
        view_keys = _choose_keys(view_set, view_presets, custom_views, set(VIEW_KEYS), "view keys")
        control_pose_override = None
        if is_from_control or (str(sheet_mode or "").strip().lower() == "view_sheet" and pose_control_active):
            def control_pose_override(index, _cell):
                if not is_from_control:
                    return {
                        "pose_prompt_override": "Keep the exact pose and limb positions shown in the connected 3D pose control reference for this camera angle.",
                    }
                matrix_mode = str(sheet_mode or "").strip().lower() == "pose_view_matrix"
                label_index = index
                if matrix_mode and pose_keys:
                    label_index = index % len(pose_keys)
                has_custom_label = label_index < len(custom_control_labels)
                generated_index = index if matrix_mode else label_index
                custom_label = custom_control_labels[label_index] if has_custom_label else f"Control Pose {generated_index + 1}"
                if not pose_control_active:
                    replacement_pose = f"{custom_label}." if has_custom_label else "Hold the body pose selected for this sheet cell."
                elif has_custom_label:
                    replacement_pose = f"{custom_label} as described by the connected 3D pose control reference."
                else:
                    replacement_pose = "Match the exact body pose, limb placement, and framing shown in the connected 3D pose control reference."
                return {
                    "id": f"control-{index + 1}",
                    "pose": custom_label.lower().replace(" ", "-")[:48],
                    "caption": custom_label,
                    "pose_prompt_override": replacement_pose,
                    "pose_label_override": custom_label,
                }

        planned = _plan_execute(
            sheet_type="pose_sheet", mode=sheet_mode, name=str(sheet_name or "pose_sheet"), character_description=character_description,
            negative_prompt=negative_prompt, medium=medium, reference_roles=reference_roles, reference_style=reference_style,
            pose_guidance=pose_guidance or "", pose_keys=pose_keys, view_keys=view_keys, expression_keys=["neutral"],
            layout=layout, columns=columns, short_edge=short_edge, aspect=aspect, gap=gap, padding=padding,
            captions=captions, background=background, background_color=background_color, fit=fit,
            prompt_style=prompt_style, embed_negative_in_prompt=embed_negative_in_prompt,
            cell_overrides=control_pose_override,
        )
        pose_control_options = {
            "images": pose_control_images,
            "control_net": pose_control_net,
            "method": str(pose_control_method or "auto"),
            "map_mode": str(pose_control_map_mode or "auto"),
            "strength": float(pose_control_strength),
            "start_percent": float(pose_control_start_percent),
            "end_percent": float(pose_control_end_percent),
            "reference_encoder": str(pose_reference_encoder or "auto"),
        }
        return _finish_planner_output(planned, model, clip, vae, batch_width, batch_height, batch_seed, batch_steps, batch_cfg, batch_sampler, batch_scheduler, batch_seed_mode, reference_images, batch_reference_mode, batch_reference_end_percent, pose_control_options=pose_control_options, batch_cache_mode=batch_cache_mode)


class CharacterDesignerExpressionSheetPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerExpressionSheetPlanner",
            display_name="Character Designer | Expression Sheet Planner",
            category="Character Designer/Sheets",
            description="Plan a separate expression/emotion sheet. It stays lightweight without diffusion inputs, or internally batch-renders the selected expressions when MODEL, CLIP, and VAE are connected.",
            search_aliases=["Character Designer", "expression sheet", "emotion shots", "face sheet", "model agnostic"],
            not_idempotent=True,
            inputs=[
                io.String.Input("character_description", multiline=True, default=""),
                io.Combo.Input("expression_set", options=list(EXPRESSION_SETS), default="basic_6"),
                io.String.Input("custom_expressions", multiline=True, default="", optional=True),
                io.Combo.Input("view", options=["face", "portrait", "portrait-three-quarter", "eyes", "mouth"], default="face"),
                io.Combo.Input("medium", options=list(IMAGE_MEDIUMS), default="photo"),
                io.String.Input("negative_prompt", multiline=True, default="", optional=True),
                io.String.Input("reference_roles", multiline=True, default="", optional=True),
                io.Combo.Input("reference_style", options=["plain_roles", "h3_tags", "none"], default="plain_roles"),
                io.Combo.Input("prompt_style", options=["model_agnostic", "h3_structured"], default="model_agnostic"),
                io.String.Input("pose_guidance", optional=True, force_input=True),
                *_layout_inputs("grid", 3),
                io.Boolean.Input("embed_negative_in_prompt", default=False, label_on="embed in positive", label_off="separate negative", tooltip="Off is the backend-standard path: negative_prompt is emitted separately. On also embeds it in positive prompt text for backends with no negative conditioning input."),
                io.String.Input("sheet_name", default="expression_sheet", optional=True, tooltip="Stable folder/manifest name used by Cell Image Saver and Saved Cell Batch Loader. Change it when multiple characters or independent sheets coexist."),
                *_batch_generation_inputs(expression_transfer=True),
                io.Combo.Input("batch_cache_mode", options=["off", "save_cells", "resume_and_save"], default="off", optional=True, tooltip="off renders in memory only; save_cells writes each finished cell to output/CharacterDesignerSheets/<sheet_name>/cells as it completes; resume_and_save reloads matching saved cells from disk and only renders missing ones."),
            ],
            outputs=[
                io.String.Output("sheet_prompt", display_name="sheet_prompt"),
                io.String.Output("cells_json", display_name="cells_json"),
                io.String.Output("layout_json", display_name="layout_json"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("rows", display_name="rows"),
                io.Int.Output("columns", display_name="columns"),
                io.String.Output("negative_prompt", display_name="negative_prompt"),
                io.Int.Output("sheet_width", display_name="sheet_width"),
                io.Int.Output("sheet_height", display_name="sheet_height"),
                *_batch_generation_outputs(),
            ],
        )

    @classmethod
    def execute(cls, character_description="", sheet_name="expression_sheet", expression_set="basic_6", custom_expressions="", view="face", medium="photo", negative_prompt="", embed_negative_in_prompt=False, reference_roles="", reference_style="plain_roles", prompt_style="model_agnostic", pose_guidance=None, layout="grid", columns=3, short_edge=1536, aspect="3:2", gap=16, padding=24, captions=True, background="neutral", background_color="#101014", fit="contain", model=None, clip=None, vae=None, batch_width=768, batch_height=1024, batch_seed=0, batch_steps=16, batch_cfg=1.0, batch_sampler="euler", batch_scheduler="simple", batch_seed_mode="fixed", reference_images=None, batch_reference_mode="off", batch_reference_end_percent=1.0, batch_expression_mode="diffusion", transfer_source="generated_neutral", transfer_strength=1.0, transfer_crop_factor=1.7, transfer_style="A", transfer_refine_mode="off", transfer_refine_denoise=0.50, captured_expression_json=None, batch_cache_mode="off") -> io.NodeOutput:
        valid_expression_keys = set(EXPRESSION_KEYS)
        valid_expression_keys.add("captured")
        captured_aliases = {"captured"}
        captured_recipe = None
        if captured_expression_json is not None and str(captured_expression_json).strip():
            from .expression_transfer import captured_expression_aliases, parse_captured_expression
            captured_recipe = parse_captured_expression(captured_expression_json)
            captured_aliases = captured_expression_aliases(captured_recipe)
            valid_expression_keys.update(captured_aliases)
        expression_keys = _choose_keys(expression_set, EXPRESSION_SETS, custom_expressions, valid_expression_keys, "expression keys")
        if any(key in captured_aliases for key in expression_keys) and captured_recipe is None:
            raise ValueError("expression 'captured' requires captured_expression_json from Character Designer | Expression Capture")
        if view not in VIEW_KEYS:
            raise ValueError(f"Unknown expression-sheet view: {view}")
        planned = _plan_execute(
            sheet_type="expression_sheet", mode="expression_sheet", name=str(sheet_name or "expression_sheet"), character_description=character_description,
            negative_prompt=negative_prompt, medium=medium, reference_roles=reference_roles, reference_style=reference_style,
            pose_guidance=pose_guidance or "", pose_keys=["neutral"], view_keys=[view], expression_keys=expression_keys,
            layout=layout, columns=columns, short_edge=short_edge, aspect=aspect, gap=gap, padding=padding,
            captions=captions, background=background, background_color=background_color, fit=fit,
            prompt_style=prompt_style, embed_negative_in_prompt=embed_negative_in_prompt,
        )
        anchor_cells_json = None
        if str(batch_expression_mode or "diffusion") == "transfer" and str(transfer_source or "generated_neutral") == "generated_neutral":
            anchor_planned = _plan_execute(
                sheet_type="expression_sheet", mode="expression_sheet", name=str(sheet_name or "expression_sheet"), character_description=character_description,
                negative_prompt=negative_prompt, medium=medium, reference_roles=reference_roles, reference_style=reference_style,
                pose_guidance=pose_guidance or "", pose_keys=["neutral"], view_keys=[view], expression_keys=["neutral"],
                layout=layout, columns=columns, short_edge=short_edge, aspect=aspect, gap=gap, padding=padding,
                captions=captions, background=background, background_color=background_color, fit=fit,
                prompt_style=prompt_style, embed_negative_in_prompt=embed_negative_in_prompt,
            )
            anchor_cells_json = str(anchor_planned[1])
        transfer_options = {
            "mode": str(batch_expression_mode or "diffusion"),
            "source": str(transfer_source or "generated_neutral"),
            "strength": float(transfer_strength),
            "crop_factor": float(transfer_crop_factor),
            "style_index": 1 if str(transfer_style).upper() == "B" else 0,
            "refine_mode": str(transfer_refine_mode or "off"),
            "refine_denoise": float(transfer_refine_denoise),
            "captured_expression_json": captured_expression_json,
        }
        return _finish_planner_output(planned, model, clip, vae, batch_width, batch_height, batch_seed, batch_steps, batch_cfg, batch_sampler, batch_scheduler, batch_seed_mode, reference_images, batch_reference_mode, batch_reference_end_percent, transfer_options, anchor_cells_json, batch_cache_mode=batch_cache_mode)


def _parse_sheet_document(cells_json: Any) -> dict[str, Any]:
    if not isinstance(cells_json, str) or not cells_json.strip():
        return {}
    try:
        parsed = json.loads(cells_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"cells_json is invalid JSON: {exc}") from exc
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return {"cells": parsed}
    raise ValueError("cells_json must be a planner object with a cells array")


def _parse_sheet_cells(cells_json: Any) -> list[dict[str, Any]]:
    parsed = _parse_sheet_document(cells_json)
    cells = parsed.get("cells")
    if not isinstance(cells, list):
        return []
    return [cell for cell in cells if isinstance(cell, dict)]


def _find_cell_index_by_id(cells: list[dict[str, Any]], cell_id: str) -> int:
    """Resolve a planned cell by id, attribute key, or normalized label; fail closed."""
    query = str(cell_id or "").strip().lower()
    norm = re.sub(r"\s+", "-", query)
    for index, cell in enumerate(cells):
        cid = str(cell.get("id") or "").strip().lower()
        if cid == query or cid == norm:
            return index
    for index, cell in enumerate(cells):
        for field in ("view", "pose", "expression"):
            val = str(cell.get(field) or "").strip().lower()
            if val and (val == query or val == norm):
                return index
        for field in ("label", "caption"):
            val = str(cell.get(field) or "").strip().lower()
            val_norm = re.sub(r"\s+", "-", val)
            if val and (val == query or val_norm == norm):
                return index
    available = ", ".join(str(cell.get("id") or f"cell-{i + 1}") for i, cell in enumerate(cells[:16]))
    suffix = "..." if len(cells) > 16 else ""
    raise ValueError(f"cell_id {cell_id!r} was not found in cells_json (available: {available}{suffix})")


def _harmonize_frame_size(frame: torch.Tensor, target_h: int, target_w: int, mode: str) -> torch.Tensor:
    """Harmonize one [1,H,W,C] IMAGE frame to (target_h, target_w) for mixed-size batching."""
    import torch.nn.functional as F

    cur_h, cur_w = int(frame.shape[1]), int(frame.shape[2])
    if (cur_h, cur_w) == (target_h, target_w):
        return frame
    m = str(mode or "error").strip().lower()
    if m in {"pad_to_max", "pad"}:
        work = frame
        if cur_h > target_h or cur_w > target_w:
            scale = min(target_h / float(cur_h), target_w / float(cur_w))
            new_h = max(1, int(round(cur_h * scale)))
            new_w = max(1, int(round(cur_w * scale)))
            work = F.interpolate(work.movedim(-1, 1), size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True).movedim(1, -1)
            cur_h, cur_w = new_h, new_w
        canvas = torch.zeros((int(work.shape[0]), target_h, target_w, int(work.shape[3])), dtype=work.dtype, device=work.device)
        top = max(0, (target_h - cur_h) // 2)
        left = max(0, (target_w - cur_w) // 2)
        canvas[:, top:top + cur_h, left:left + cur_w, :] = work
        return canvas
    if m in {"fit_first", "fit"}:
        src_aspect = cur_w / max(1.0, float(cur_h))
        dst_aspect = target_w / max(1.0, float(target_h))
        work = frame
        if abs(src_aspect - dst_aspect) > 0.001:
            if src_aspect > dst_aspect:
                crop_w = max(1, int(round(cur_h * dst_aspect)))
                left = max(0, (cur_w - crop_w) // 2)
                work = work[:, :, left:left + crop_w, :]
            else:
                crop_h = max(1, int(round(cur_w / dst_aspect)))
                top = max(0, (cur_h - crop_h) // 2)
                work = work[:, top:top + crop_h, :, :]
        work = F.interpolate(work.movedim(-1, 1), size=(target_h, target_w), mode="bilinear", align_corners=False, antialias=True).movedim(1, -1)
        return work.clamp(0, 1).contiguous()
    if m in {"stretch_to_first", "resize_to_first", "stretch"}:
        work = F.interpolate(frame.movedim(-1, 1), size=(target_h, target_w), mode="bilinear", align_corners=False, antialias=True).movedim(1, -1)
        return work.clamp(0, 1).contiguous()
    raise ValueError(f"Unsupported size_mismatch_mode {mode!r}")


class CharacterDesignerCellPromptSelector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerCellPromptSelector",
            display_name="Character Designer | Cell Prompt Selector",
            category="Character Designer/Sheets",
            description="Select one cell prompt from a pose/expression sheet plan so several model branches can run in parallel or sequence.",
            search_aliases=["Character Designer", "cell prompt", "sheet selector", "parallel sheet"],
            inputs=[
                io.String.Input("cells_json", force_input=True, tooltip="cells_json from a Character Designer sheet planner."),
                io.Int.Input("cell_index", default=0, min=0, max=255, step=1),
                io.String.Input("cell_id", default="", optional=True, tooltip="Optional cell id (e.g. 'front-a-pose-neutral'), view, pose, expression, or label. When non-empty, overrides cell_index."),
            ],
            outputs=[
                io.String.Output("prompt", display_name="prompt"),
                io.String.Output("label", display_name="label"),
                io.Int.Output("cell_index", display_name="cell_index"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.String.Output("cell_json", display_name="cell_json"),
                io.String.Output("negative_prompt", display_name="negative_prompt"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
            ],
        )

    @classmethod
    def execute(cls, cells_json, cell_index=0, cell_id="") -> io.NodeOutput:
        cells = _parse_sheet_cells(cells_json)
        if not cells:
            raise ValueError("cells_json contains no cells")
        if isinstance(cell_id, str) and cell_id.strip():
            index = _find_cell_index_by_id(cells, cell_id)
        else:
            index = int(cell_index)
            if index < 0 or index >= len(cells):
                raise ValueError(f"cell_index {index} is outside the planned {len(cells)} cells")
        cell = cells[index]
        document = _parse_sheet_document(cells_json)
        rect = cell.get("rect") if isinstance(cell.get("rect"), list) else []
        width = int(rect[2]) if len(rect) >= 4 else 0
        height = int(rect[3]) if len(rect) >= 4 else 0
        return io.NodeOutput(
            str(cell.get("prompt") or ""),
            str(cell.get("label") or cell.get("id") or f"cell {index + 1}"),
            index,
            len(cells),
            json.dumps(cell, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            str(cell.get("negative_prompt") or document.get("negative_prompt") or ""),
            width,
            height,
        )


def _layout_from_json(value: Any) -> dict[str, Any]:
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


class CharacterDesignerSheetComposer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerSheetComposer",
            display_name="Character Designer | Sheet Composer",
            category="Character Designer/Sheets",
            description="Composite one image per planned cell into a reusable character sheet. Works with images generated in parallel or sequential branches.",
            search_aliases=["Character Designer", "sheet composer", "contact sheet", "character reference sheet"],
            inputs=[
                io.Image.Input("images", tooltip="One image per planned cell, in cell order."),
                io.String.Input("cells_json", optional=True, force_input=True),
                io.String.Input("layout_json", optional=True, force_input=True),
                io.Combo.Input("layout", options=["plan", "grid", "hero-left", "turnaround"], default="plan"),
                io.Int.Input("columns", default=0, min=0, max=16, step=1, tooltip="0 uses the plan or automatic square-ish layout."),
                io.Int.Input("short_edge", default=0, min=0, max=4096, step=16, tooltip="0 uses the plan or 1536."),
                io.Combo.Input("aspect", options=["plan", *CELL_ASPECTS], default="plan"),
                io.Combo.Input("captions", options=["plan", "show", "hide"], default="plan", tooltip="plan preserves captions from layout_json."),
                io.String.Input("background_color", default="", optional=True, tooltip="Blank uses the plan or #101014."),
                io.Combo.Input("fit", options=["plan", "contain", "cover", "stretch"], default="plan"),
                io.Boolean.Input("allow_partial", default=False, label_on="partial sheet", label_off="exact cell count", tooltip="Off requires the image batch count to match cells_json when a plan is connected."),
            ],
            outputs=[
                io.Image.Output("sheet_image", display_name="sheet_image"),
                io.String.Output("layout_json", display_name="layout_json"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
            ],
        )

    @classmethod
    def execute(cls, images, cells_json=None, layout_json=None, layout="plan", columns=0, short_edge=0, aspect="plan", captions="plan", background_color="", fit="plan", allow_partial=False) -> io.NodeOutput:
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("images must be an IMAGE batch with shape [N,H,W,3]")
        count = int(images.shape[0])
        if count == 0:
            raise ValueError("images batch is empty")
        planned_cells = _parse_sheet_cells(cells_json or "")
        planned_layout = _layout_from_json(layout_json or "")
        if count > MAX_SHEET_CELLS:
            raise ValueError(f"Sheet composer supports at most {MAX_SHEET_CELLS} cells")
        if planned_cells and count != len(planned_cells) and not allow_partial:
            raise ValueError(f"Sheet composer received {count} images but cells_json plans {len(planned_cells)} cells. Enable allow_partial only for an intentional partial sheet.")

        cell_objects: list[SheetCell] = []
        captions_list: list[str] = []
        for index in range(count):
            source = planned_cells[index] if index < len(planned_cells) else {}
            cell = SheetCell(
                id=str(source.get("id") or f"cell-{index + 1}"),
                view=str(source.get("view") or "front"),
                pose=str(source.get("pose") or "neutral"),
                expression=str(source.get("expression") or "neutral"),
                caption=str(source.get("caption") or source.get("label") or ""),
            )
            cell_objects.append(cell)
            captions_list.append(str(source.get("caption") or source.get("label") or cell.label))

        chosen_layout = str(planned_layout.get("layout") or "grid") if layout == "plan" else layout
        chosen_columns = int(planned_layout.get("columns") or 0) if columns == 0 else int(columns)
        if chosen_columns <= 0:
            chosen_columns = max(1, math.ceil(math.sqrt(count)))
        chosen_short_edge = int(planned_layout.get("short_edge") or 1536) if int(short_edge) <= 0 else int(short_edge)
        chosen_aspect = str(planned_layout.get("aspect") or "3:2") if aspect == "plan" else aspect
        chosen_fit = str(planned_layout.get("fit") or "contain") if fit == "plan" else fit
        chosen_background = str(background_color or planned_layout.get("background") or "#101014")
        captions_enabled = bool(planned_layout.get("captions", True)) if captions == "plan" else captions == "show"
        spec = SheetLayoutSpec(
            layout=chosen_layout,
            columns=chosen_columns,
            short_edge=chosen_short_edge,
            aspect=chosen_aspect,
            gap=max(0, int(planned_layout["gap"])) if planned_layout.get("gap") is not None else 16,
            padding=max(0, int(planned_layout["padding"])) if planned_layout.get("padding") is not None else 24,
            captions=bool(captions_enabled),
            background=chosen_background,
            fit=chosen_fit,
        )
        arrays = [images[index].detach().cpu().numpy() for index in range(count)]
        composed = compose_from_arrays(arrays, spec, cells=cell_objects, captions=captions_list)
        arr = np.asarray(composed).astype(np.float32) / 255.0
        sheet_tensor = torch.from_numpy(arr)[None,]
        canvas, rects = layout_rects(cell_objects, spec, canvas=(composed.width, composed.height))
        payload = {
            "schema": SCHEMA,
            "width": int(composed.width),
            "height": int(composed.height),
            "sheet_type": str(planned_layout.get("sheet_type") or ""),
            "layout": spec.layout,
            "columns": int(spec.columns),
            "short_edge": int(spec.short_edge),
            "aspect": spec.aspect,
            "gap": int(spec.gap),
            "padding": int(spec.padding),
            "captions": bool(spec.captions),
            "caption_band": int(caption_band_height(spec, (composed.width, composed.height))),
            "background": spec.background,
            "fit": spec.fit,
            "cell_count": count,
            "rects": [[int(v) for v in rect] for rect in rects],
        }
        return io.NodeOutput(sheet_tensor, json.dumps(payload, sort_keys=True, separators=(",", ":")), count, int(composed.width), int(composed.height))


def _cell_slot_inputs() -> list[Any]:
    return [
        io.Image.Input(f"cell_{index:02d}", optional=True, tooltip=f"One-frame image for planned cell {index}. Connect generation branches in cell order.")
        for index in range(1, MAX_SHEET_CELLS + 1)
    ]


class CharacterDesignerCellImageAssembler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerCellImageAssembler",
            display_name="Character Designer | Cell Image Assembler",
            category="Character Designer/Sheets",
            description="Assemble one-frame outputs from parallel or sequential cell branches into one ordered IMAGE batch for Sheet Composer.",
            search_aliases=["Character Designer", "cell assembler", "batch assembler", "parallel branches", "sheet batch"],
            inputs=[
                io.Boolean.Input("require_contiguous", default=True, label_on="require ordered slots", label_off="skip empty slots", tooltip="On prevents accidental reordering: every slot before the last connected cell must be filled."),
                *_cell_slot_inputs(),
                io.Combo.Input("size_mismatch_mode", options=["error", "pad_to_max", "fit_first", "stretch_to_first"], default="error", optional=True, tooltip="How to handle mixed cell dimensions such as hero-left sheets. error requires uniform sizes."),
            ],
            outputs=[
                io.Image.Output("images", display_name="images"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.String.Output("report_json", display_name="report_json"),
            ],
        )

    @classmethod
    def execute(cls, require_contiguous=True, size_mismatch_mode="error", **cell_inputs) -> io.NodeOutput:
        slots = [cell_inputs.get(f"cell_{index:02d}") for index in range(1, MAX_SHEET_CELLS + 1)]
        connected = [index for index, image in enumerate(slots) if isinstance(image, torch.Tensor)]
        if not connected:
            raise ValueError("Connect at least one one-frame cell image")
        last = connected[-1]
        missing = [index + 1 for index in range(0, last + 1) if not isinstance(slots[index], torch.Tensor)]
        if require_contiguous and missing:
            raise ValueError(f"Cell image slots are not contiguous; missing slots: {', '.join(map(str, missing))}. Fill them or disable require_contiguous intentionally.")

        mismatch_mode = str(size_mismatch_mode or "error").strip().lower()
        if mismatch_mode not in {"error", "pad_to_max", "fit_first", "stretch_to_first"}:
            raise ValueError(f"Unknown size_mismatch_mode {mismatch_mode!r}")

        frames: list[torch.Tensor] = []
        report_slots: list[dict[str, Any]] = []
        original_shapes: list[list[int]] = []
        first_shape: tuple[int, int, int] | None = None
        for index in connected:
            image = slots[index]
            if image.ndim != 4:
                raise ValueError(f"cell_{index + 1:02d} must be an IMAGE batch with shape [N,H,W,C]")
            if int(image.shape[0]) != 1:
                raise ValueError(f"cell_{index + 1:02d} contains {int(image.shape[0])} frames. Use Frame Picker first so every cell contributes exactly one image.")
            current = (int(image.shape[1]), int(image.shape[2]), int(image.shape[3]))
            if first_shape is None:
                first_shape = current
            elif current != first_shape:
                if mismatch_mode == "error":
                    raise ValueError(f"cell_{index + 1:02d} has shape {current}, but earlier cells use {first_shape}. Generate or resize every cell to the same dimensions.")
                if current[2] != first_shape[2]:
                    raise ValueError(f"cell_{index + 1:02d} has {current[2]} channels, expected {first_shape[2]}")
            frames.append(image)
            original_shapes.append(list(current))
            report_slots.append({"slot": index + 1, "batch_index": len(frames) - 1})

        final_hw = (first_shape[0], first_shape[1]) if first_shape else (0, 0)
        if len({(s[0], s[1]) for s in original_shapes}) > 1:
            if mismatch_mode == "pad_to_max":
                target_h = max(s[0] for s in original_shapes)
                target_w = max(s[1] for s in original_shapes)
            else:
                target_h, target_w = final_hw
            frames = [_harmonize_frame_size(frame, target_h, target_w, mismatch_mode) for frame in frames]
            final_hw = (target_h, target_w)
        batch = torch.cat(frames, dim=0)
        report = {
            "schema": SCHEMA,
            "slots": report_slots,
            "cell_count": len(frames),
            "contiguous": not missing,
            "size_mismatch_mode": mismatch_mode,
            "original_shapes": original_shapes,
            "shape": [final_hw[0], final_hw[1], first_shape[2] if first_shape else 0],
        }
        return io.NodeOutput(batch, len(frames), json.dumps(report, sort_keys=True, separators=(",", ":")))


class CharacterDesignerSheetCellExtractor(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerSheetCellExtractor",
            display_name="Character Designer | Sheet Cell Extractor",
            category="Character Designer/Sheets",
            description="Crop one or all uniformly sized panels back out of a composed or one-pass generated character sheet using its layout_json.",
            search_aliases=["Character Designer", "sheet slicer", "cell extractor", "panel crop", "reference extraction"],
            inputs=[
                io.Image.Input("sheet_image", tooltip="One composed sheet image."),
                io.String.Input("layout_json", force_input=True, tooltip="layout_json emitted by a sheet planner or composer."),
                io.String.Input("cells_json", optional=True, force_input=True, tooltip="Optional planner cells_json used to label extraction results."),
                io.Combo.Input("mode", options=["single_cell", "all_uniform_batch"], default="single_cell", tooltip="all_uniform_batch requires every crop to have identical dimensions, as in ordinary grid layouts."),
                io.Int.Input("cell_index", default=0, min=0, max=255, step=1),
                io.Boolean.Input("include_caption_band", default=False, label_on="include captions", label_off="image only", tooltip="Includes the caption area below the image rect when captions are enabled."),
                io.String.Input("cell_id", default="", optional=True, tooltip="Optional cell id, view, pose, expression, or label for single_cell mode. When non-empty, requires cells_json and overrides cell_index."),
                io.Boolean.Input("scale_to_image", default=False, optional=True, tooltip="Proportionally scale layout rects when sheet_image has been upscaled or resized relative to layout_json."),
                io.Combo.Input("non_uniform_mode", options=["error", "pad_to_max", "resize_to_first"], default="error", optional=True, tooltip="How all_uniform_batch handles mixed-size layouts such as hero-left."),
            ],
            outputs=[
                io.Image.Output("images", display_name="images"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
                io.String.Output("manifest_json", display_name="manifest_json"),
            ],
        )

    @classmethod
    def execute(cls, sheet_image, layout_json=None, cells_json=None, mode="single_cell", cell_index=0, include_caption_band=False, cell_id="", scale_to_image=False, non_uniform_mode="error") -> io.NodeOutput:
        if not isinstance(sheet_image, torch.Tensor) or sheet_image.ndim != 4 or int(sheet_image.shape[0]) != 1:
            raise ValueError("sheet_image must be exactly one IMAGE with shape [1,H,W,3]")
        layout = _layout_from_json(layout_json or "")
        rects = layout.get("rects")
        if not isinstance(rects, list) or not rects:
            raise ValueError("layout_json does not contain a non-empty rects array")
        sheet_h = int(sheet_image.shape[1])
        sheet_w = int(sheet_image.shape[2])
        expected_w = int(layout.get("width") or sheet_w)
        expected_h = int(layout.get("height") or sheet_h)
        scale_x = 1.0
        scale_y = 1.0
        if (expected_w, expected_h) != (sheet_w, sheet_h):
            if not bool(scale_to_image):
                raise ValueError(f"sheet_image is {sheet_w}x{sheet_h}, but layout_json describes {expected_w}x{expected_h}. Recompose or extract at the planned resolution, or enable scale_to_image.")
            scale_x = sheet_w / float(max(1, expected_w))
            scale_y = sheet_h / float(max(1, expected_h))

        planned_cells = _parse_sheet_cells(cells_json or "")
        if mode == "all_uniform_batch":
            indexes = list(range(len(rects)))
        elif isinstance(cell_id, str) and cell_id.strip():
            if not planned_cells:
                raise ValueError("cell_id lookup requires cells_json to be connected")
            indexes = [_find_cell_index_by_id(planned_cells, cell_id)]
        else:
            indexes = [int(cell_index)]
        for index in indexes:
            if index < 0 or index >= len(rects):
                raise ValueError(f"cell_index {index} is outside the {len(rects)} layout rects")
        crops: list[torch.Tensor] = []
        manifest: list[dict[str, Any]] = []
        base_caption_band = int(layout.get("caption_band") or 22)
        caption_extra = int(round(base_caption_band * scale_y)) if include_caption_band and bool(layout.get("captions", True)) else 0
        arr = sheet_image[0].detach().cpu().numpy()
        for output_position, index in enumerate(indexes):
            rect = rects[index]
            if not isinstance(rect, list) or len(rect) < 4:
                raise ValueError(f"layout rect {index} is invalid")
            rx, ry, rw, rh = [int(value) for value in rect[:4]]
            x = int(round(rx * scale_x))
            y = int(round(ry * scale_y))
            w = max(1, int(round(rw * scale_x)))
            h = max(1, int(round(rh * scale_y)))
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(sheet_w, x + w)
            y1 = min(sheet_h, y + h + caption_extra)
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f"layout rect {index} is empty or outside the sheet")
            crop = torch.from_numpy(arr[y0:y1, x0:x1, :3].copy()).float()[None,]
            crops.append(crop)
            source = planned_cells[index] if index < len(planned_cells) else {}
            manifest.append({
                "cell_index": index,
                "output_index": output_position,
                "id": str(source.get("id") or f"cell-{index + 1}"),
                "label": str(source.get("label") or source.get("caption") or f"cell {index + 1}"),
                "rect": [x0, y0, int(x1 - x0), int(y1 - y0)],
            })
        shapes = {(int(crop.shape[1]), int(crop.shape[2])) for crop in crops}
        if len(shapes) != 1:
            if mode == "all_uniform_batch":
                nu_mode = str(non_uniform_mode or "error").strip().lower()
                if nu_mode == "error":
                    raise ValueError("The extracted panels do not have uniform dimensions. Use single_cell extraction, a uniform grid layout, or set non_uniform_mode.")
                if nu_mode == "pad_to_max":
                    target_h = max(int(crop.shape[1]) for crop in crops)
                    target_w = max(int(crop.shape[2]) for crop in crops)
                elif nu_mode == "resize_to_first":
                    target_h, target_w = int(crops[0].shape[1]), int(crops[0].shape[2])
                else:
                    raise ValueError(f"Unknown non_uniform_mode {nu_mode!r}")
                crops = [_harmonize_frame_size(crop, target_h, target_w, nu_mode) for crop in crops]
                shapes = {(target_h, target_w)}
            else:
                raise ValueError("Internal extractor error: a single crop produced inconsistent dimensions")
        batch = torch.cat(crops, dim=0)
        height, width = next(iter(shapes))
        payload = {"schema": SCHEMA, "mode": mode, "include_caption_band": bool(include_caption_band), "scale_to_image": bool(scale_to_image), "non_uniform_mode": str(non_uniform_mode), "cells": manifest}
        return io.NodeOutput(batch, len(crops), width, height, json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _safe_path_component(value: Any, fallback: str = "character_sheet") -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value or "").strip()).strip(".-_")
    return text or fallback


def _output_directory() -> str:
    import folder_paths  # ComfyUI runtime module; imported lazily so CPU planner tests do not need it.
    return folder_paths.get_output_directory()


def _cell_store_dir(sheet_name: str) -> str:
    safe_sheet = _safe_path_component(sheet_name)
    path = os.path.join(_output_directory(), "CharacterDesignerSheets", safe_sheet, "cells")
    os.makedirs(path, exist_ok=True)
    return path


def _cell_manifest_identity(cell: dict[str, Any] | None, cell_index: int) -> str:
    if cell:
        return _safe_path_component(cell.get("id") or cell.get("label") or f"cell-{cell_index + 1}", f"cell-{cell_index + 1}")
    return f"cell-{int(cell_index) + 1}"


def _cell_store_manifest_path(store_dir: str, cell_index: int, cell: dict[str, Any] | None = None) -> str:
    return os.path.join(store_dir, f"cell_{_cell_manifest_identity(cell, cell_index)}.json")


def _cell_store_legacy_manifest_path(store_dir: str, cell_index: int) -> str:
    return os.path.join(store_dir, f"cell_{int(cell_index) + 1:02d}.json")


def _cell_store_base_filename(cell: dict[str, Any], cell_index: int) -> str:
    identity = _safe_path_component(cell.get("id") or cell.get("label") or f"cell-{cell_index + 1}", f"cell-{cell_index + 1}")
    return f"cell_{int(cell_index) + 1:02d}_{identity}.png"


def _parse_single_cell_json(cell_json: Any) -> dict[str, Any]:
    if not isinstance(cell_json, str) or not cell_json.strip():
        raise ValueError("cell_json is required; connect it from Cell Prompt Selector")
    try:
        parsed = json.loads(cell_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"cell_json is invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("cell_json must contain one cell object")
    return parsed


class CharacterDesignerCellImageSaver(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerCellImageSaver",
            display_name="Character Designer | Cell Image Saver",
            category="Character Designer/Sheets",
            description="Persist one finished cell image and its manifest under output/CharacterDesignerSheets so sequential runs can be recomposed without re-rendering.",
            search_aliases=["Character Designer", "cell saver", "sheet store", "sequential sheet", "recompose"],
            is_output_node=True,
            not_idempotent=True,
            inputs=[
                io.Image.Input("image", tooltip="Exactly one finished cell image. Use Frame Picker before this node when the branch returns multiple candidates."),
                io.String.Input("cell_json", force_input=True, tooltip="cell_json from Cell Prompt Selector."),
                io.String.Input("sheet_name", default="", optional=True, tooltip="Blank uses the planner sheet name. Set the same custom name on the loader when running multiple independent sheets."),
                io.Boolean.Input("overwrite", default=True, label_on="replace cell", label_off="version cell", tooltip="Overwrite the canonical cell image. Off writes numbered versions and updates the manifest to the newest file."),
            ],
            outputs=[
                io.Image.Output("image", display_name="image"),
                io.String.Output("image_path", display_name="image_path"),
                io.String.Output("manifest_json", display_name="manifest_json"),
            ],
        )

    @classmethod
    def execute(cls, image, cell_json=None, sheet_name="", overwrite=True) -> io.NodeOutput:
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or int(image.shape[0]) != 1:
            raise ValueError("Cell Image Saver requires exactly one IMAGE with shape [1,H,W,3]. Use Frame Picker first for multi-frame batches.")
        cell = _parse_single_cell_json(cell_json or "")
        cell_index = int(cell.get("index") or 0)
        if cell_index < 0:
            raise ValueError("cell_json contains a negative cell index")
        inferred_sheet = cell.get("sheet_name") or cell.get("sheet_type") or "character_sheet"
        safe_sheet = _safe_path_component(sheet_name or inferred_sheet)
        store_dir = _cell_store_dir(safe_sheet)
        filename = _cell_store_base_filename(cell, cell_index)
        if not overwrite:
            stem, ext = os.path.splitext(filename)
            counter = 2
            candidate = filename
            while os.path.exists(os.path.join(store_dir, candidate)):
                candidate = f"{stem}_{counter:03d}{ext}"
                counter += 1
            filename = candidate
        path = os.path.join(store_dir, filename)
        arr = image[0].detach().cpu().numpy()
        array_to_image(arr).save(path)
        height, width = int(image.shape[1]), int(image.shape[2])
        manifest = {
            "schema": SCHEMA,
            "sheet_name": safe_sheet,
            "cell_index": cell_index,
            "id": str(cell.get("id") or f"cell-{cell_index + 1}"),
            "label": str(cell.get("label") or cell.get("caption") or f"cell {cell_index + 1}"),
            "filename": filename,
            "width": width,
            "height": height,
            "view": str(cell.get("view") or ""),
            "pose": str(cell.get("pose") or ""),
            "expression": str(cell.get("expression") or ""),
        }
        manifest_path = _cell_store_manifest_path(store_dir, cell_index, cell)
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return io.NodeOutput(image, path, json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


class CharacterDesignerSavedCellBatchLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerSavedCellBatchLoader",
            display_name="Character Designer | Saved Cell Batch Loader",
            category="Character Designer/Sheets",
            description="Load previously saved cell images in planned cell order for recomposition without re-rendering. Intended for sequential or resumed sheet runs.",
            search_aliases=["Character Designer", "saved cells", "sheet loader", "resume sheet", "recompose"],
            not_idempotent=True,
            inputs=[
                io.String.Input("cells_json", force_input=True, tooltip="cells_json from the original sheet planner."),
                io.String.Input("sheet_name", default="", optional=True, tooltip="Blank uses the planner sheet name. Must match Cell Image Saver when a custom name was used."),
                io.Combo.Input("missing_mode", options=["error", "black_placeholder"], default="error", tooltip="error is safest. black_placeholder preserves cell order while making missing cells visibly black in the report and output."),
                io.Combo.Input("size_mismatch_mode", options=["error", "pad_to_max", "fit_first", "stretch_to_first"], default="error", optional=True, tooltip="How to handle saved cells with differing dimensions such as hero-left sheets."),
            ],
            outputs=[
                io.Image.Output("images", display_name="images"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("missing_count", display_name="missing_count"),
                io.String.Output("manifest_json", display_name="manifest_json"),
            ],
        )

    @classmethod
    def execute(cls, cells_json=None, sheet_name="", missing_mode="error", size_mismatch_mode="error") -> io.NodeOutput:
        document = _parse_sheet_document(cells_json or "")
        cells = _parse_sheet_cells(cells_json or "")
        if not cells:
            raise ValueError("cells_json contains no planned cells")
        mismatch_mode = str(size_mismatch_mode or "error").strip().lower()
        if mismatch_mode not in {"error", "pad_to_max", "fit_first", "stretch_to_first"}:
            raise ValueError(f"Unknown size_mismatch_mode {mismatch_mode!r}")
        inferred_sheet = document.get("name") or document.get("sheet_type") or "character_sheet"
        safe_sheet = _safe_path_component(sheet_name or inferred_sheet)
        store_dir = _cell_store_dir(safe_sheet)
        entries: list[dict[str, Any]] = []
        missing: list[int] = []
        arrays: list[np.ndarray | None] = []
        shapes: list[tuple[int, int]] = []
        first_shape: tuple[int, int] | None = None
        for position, cell in enumerate(cells):
            cell_index = int(cell.get("index") if cell.get("index") is not None else position)
            identity_path = _cell_store_manifest_path(store_dir, cell_index, cell)
            legacy_path = _cell_store_legacy_manifest_path(store_dir, cell_index)
            manifest_path = identity_path if os.path.exists(identity_path) else legacy_path
            entry = {"cell_index": cell_index, "id": str(cell.get("id") or f"cell-{cell_index + 1}"), "label": str(cell.get("label") or f"cell {cell_index + 1}"), "missing": False}
            arr = None
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r", encoding="utf-8") as handle:
                        saved_manifest = json.load(handle)
                    saved_id = str(saved_manifest.get("id") or entry["id"])
                    filename = os.path.basename(str(saved_manifest.get("filename") or ""))
                    image_path = os.path.join(store_dir, filename)
                    if saved_id == entry["id"] and filename and os.path.exists(image_path):
                        with Image.open(image_path) as pil:
                            arr = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
                        entry.update({"filename": filename, "width": int(arr.shape[1]), "height": int(arr.shape[0])})
                        current = (int(arr.shape[0]), int(arr.shape[1]))
                        shapes.append(current)
                        if first_shape is None:
                            first_shape = current
                        elif current != first_shape and mismatch_mode == "error":
                            raise ValueError(f"Saved cell {cell_index + 1} is {current[1]}x{current[0]}, but earlier cells are {first_shape[1]}x{first_shape[0]}. Re-save consistent cell sizes or set size_mismatch_mode.")
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Could not load saved cell {cell_index + 1}: {exc}") from exc
            if arr is None:
                missing.append(cell_index + 1)
                entry["missing"] = True
            arrays.append(arr)
            entries.append(entry)
        if missing and missing_mode == "error":
            raise ValueError(f"Saved cells are missing for {safe_sheet}: {', '.join(map(str, missing))}. Run those branches through Cell Image Saver or choose black_placeholder intentionally.")
        if first_shape is None:
            raise ValueError(f"No saved cell images were found for {safe_sheet}")
        if len(set(shapes)) > 1:
            if mismatch_mode == "pad_to_max":
                target_h = max(s[0] for s in shapes)
                target_w = max(s[1] for s in shapes)
            else:
                target_h, target_w = first_shape
        else:
            target_h, target_w = first_shape
        filled: list[torch.Tensor] = []
        for arr in arrays:
            if arr is None:
                filled.append(torch.zeros((1, target_h, target_w, 3), dtype=torch.float32))
            else:
                frame = torch.from_numpy(arr)[None,].float()
                if (int(frame.shape[1]), int(frame.shape[2])) != (target_h, target_w):
                    frame = _harmonize_frame_size(frame, target_h, target_w, mismatch_mode)
                filled.append(frame)
        batch = torch.cat(filled, dim=0)
        payload = {"schema": SCHEMA, "sheet_name": safe_sheet, "store_dir": store_dir, "cell_count": len(cells), "missing_count": len(missing), "missing_cells": missing, "size_mismatch_mode": mismatch_mode, "cells": entries}
        return io.NodeOutput(batch, len(cells), len(missing), json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


class CharacterDesignerFramePicker(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerFramePicker",
            display_name="Character Designer | Frame Picker",
            category="Character Designer/Sheets",
            description="Pick the settled, last, sharpest, or manually selected frame from a generated image batch before compositing a sheet.",
            search_aliases=["Character Designer", "frame picker", "sharpest frame", "video frame", "sheet cell"],
            inputs=[
                io.Image.Input("frames", tooltip="IMAGE batch treated as candidate frames."),
                io.Combo.Input("mode", options=["auto", "last", "sharpest", "manual"], default="auto", tooltip="auto follows the sheet convention of using the settled final frame."),
                io.Int.Input("frame_index", default=0, min=0, max=9999, step=1, tooltip="Frame used when mode is manual."),
                io.Int.Input("skip", default=0, min=0, max=9999, step=1, tooltip="Leading frames excluded from automatic/sharpest selection."),
                io.Int.Input("settle", default=0, min=0, max=9999, step=1, tooltip="When nonzero, only the last N frames are candidates."),
            ],
            outputs=[
                io.Image.Output("image", display_name="image"),
                io.Int.Output("frame_index", display_name="frame_index"),
                io.Int.Output("frame_count", display_name="frame_count"),
                io.String.Output("report_json", display_name="report_json"),
            ],
        )

    @classmethod
    def execute(cls, frames, mode="auto", frame_index=0, skip=0, settle=0) -> io.NodeOutput:
        if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or int(frames.shape[0]) < 1:
            raise ValueError("frames must be a non-empty IMAGE batch")
        count = int(frames.shape[0])
        arrays = [frames[index].detach().cpu().numpy() for index in range(count)]
        explicit = int(frame_index) if mode == "manual" else None
        index = pick_frame_index(
            list(range(count)),
            mode=mode,
            explicit=explicit,
            skip=int(skip),
            settle=int(settle),
            load=lambda position: arrays[position],
        )
        sharpness = frame_sharpness(arrays[index])
        report = {
            "schema": SCHEMA,
            "mode": mode,
            "frame_index": int(index),
            "frame_count": count,
            "sharpness": round(float(sharpness), 4),
            "skip": int(skip),
            "settle": int(settle),
        }
        return io.NodeOutput(frames[index:index + 1], int(index), count, json.dumps(report, sort_keys=True, separators=(",", ":")))


_YUNET_LOCK = threading.Lock()
_YUNET_CACHE: dict[tuple[str, float], Any] = {}


def _detect_faces_yunet(rgb_uint8: np.ndarray, conf: float) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Detect all face boxes in an RGB uint8 image using the bundled OpenCV YuNet model."""
    try:
        import cv2
    except Exception:
        return [], False
    if not hasattr(cv2, "FaceDetectorYN"):
        return [], False
    yunet_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expression_engine", "yunet", "face_detection_yunet_2023mar.onnx")
    if not os.path.isfile(yunet_path):
        return [], False
    height, width = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
    if height < 1 or width < 1:
        return [], True
    bgr = np.ascontiguousarray(rgb_uint8[:, :, ::-1])
    cache_key = (yunet_path, round(float(conf), 4))
    with _YUNET_LOCK:
        det = _YUNET_CACHE.get(cache_key)
        if det is None:
            det = cv2.FaceDetectorYN.create(yunet_path, "", (width, height), float(conf), 0.3, 50)
            _YUNET_CACHE[cache_key] = det
        else:
            det.setInputSize((width, height))
        _, faces = det.detect(bgr)
    boxes: list[tuple[int, int, int, int]] = []
    if faces is not None:
        for face in faces:
            x, y, fw, fh = (float(face[0]), float(face[1]), float(face[2]), float(face[3]))
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(width, int(round(x + fw)))
            y2 = min(height, int(round(y + fh)))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
    return boxes, True


class CharacterDesignerReferencePrivacyBlur(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerReferencePrivacyBlur",
            display_name="Character Designer | Reference Privacy Blur",
            category="Character Designer/References",
            description="Blur detected faces in reference images so clothing, pose, or background references do not contribute a second identity.",
            search_aliases=["Character Designer", "reference blur", "face blur", "privacy", "identity reference"],
            inputs=[
                io.Image.Input("images", tooltip="Reference IMAGE batch. Faces are blurred independently in every frame."),
                io.Combo.Input("scope", options=["face", "hair", "head"], default="hair", tooltip="How much of the head around each detected face is covered."),
                io.Float.Input("confidence", default=0.25, min=0.05, max=0.95, step=0.05),
                io.Boolean.Input("strict", default=False, label_on="fail if unavailable", label_off="pass through", tooltip="Off matches the upstream safety policy: missing detector/dependencies pass the original image through with a warning."),
            ],
            outputs=[
                io.Image.Output("images", display_name="images"),
                io.String.Output("report_json", display_name="report_json"),
                io.Int.Output("faces_detected", display_name="faces_detected"),
                io.Int.Output("faces_blurred", display_name="faces_blurred"),
            ],
        )

    @classmethod
    def execute(cls, images, scope="hair", confidence=0.25, strict=False) -> io.NodeOutput:
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or int(images.shape[0]) < 1:
            raise ValueError("images must be a non-empty IMAGE batch")
        detector = load_detector()
        detector_kind = "yolo" if detector is not None else "none"
        reports = []
        outputs = []
        detected_total = 0
        blurred_total = 0
        for batch_index in range(int(images.shape[0])):
            arr = images[batch_index].detach().cpu().numpy()
            if arr.dtype != np.uint8:
                arr = np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0
                arr = arr.astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            if arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            boxes = []
            warning = ""
            if detector is not None:
                try:
                    # Ultralytics YOLO expects BGR input matching cv2.imread.
                    bgr = np.ascontiguousarray(arr[:, :, ::-1])
                    boxes = detect_faces(bgr, conf=float(confidence), detector=detector)
                except Exception as exc:
                    if strict:
                        raise ValueError(f"face detection failed on batch item {batch_index}: {exc}") from exc
                    warning = f"face detection failed: {exc}; image passed through"
            else:
                try:
                    yunet_boxes, yunet_available = _detect_faces_yunet(arr, conf=float(confidence))
                    if yunet_available:
                        detector_kind = "yunet"
                        boxes = yunet_boxes
                    else:
                        if strict:
                            raise ValueError("face detector not found at models/ultralytics/bbox/face_yolov8m.pt and YuNet fallback is unavailable")
                        warning = "face detector unavailable; image passed through"
                except ValueError:
                    raise
                except Exception as exc:
                    if strict:
                        raise ValueError(f"face detection failed on batch item {batch_index}: {exc}") from exc
                    warning = f"face detection failed: {exc}; image passed through"
            detected_total += len(boxes)
            if boxes:
                patch = settings_for_scope(scope)
                kwargs = {key: float(patch[key]) for key in ("pad_x", "pad_y", "pad_up", "sigma", "feather")}
                arr = blur_boxes(arr, boxes, **kwargs)
                blurred_total += len(boxes)
            outputs.append(arr.astype(np.float32) / 255.0)
            reports.append({"index": batch_index, "faces_detected": len(boxes), "faces_blurred": len(boxes) if boxes else 0, "warning": warning})
        result = torch.from_numpy(np.stack(outputs, axis=0)).float()
        payload = {"schema": SCHEMA, "detector": detector_kind, "scope": scope, "confidence": float(confidence), "strict": bool(strict), "items": reports}
        return io.NodeOutput(result, json.dumps(payload, sort_keys=True, separators=(",", ":")), detected_total, blurred_total)


from .expression_nodes import CharacterDesignerExpressionCapture, CharacterDesignerExpressionPreset, CharacterDesignerExpressionTransfer


CHARACTER_DESIGNER_SHEET_NODES = [
    CharacterDesignerPoseSheetPlanner,
    CharacterDesignerExpressionSheetPlanner,
    CharacterDesignerExpressionCapture,
    CharacterDesignerExpressionPreset,
    CharacterDesignerExpressionTransfer,
    CharacterDesignerCellPromptSelector,
    CharacterDesignerSheetComposer,
    CharacterDesignerCellImageAssembler,
    CharacterDesignerSheetCellExtractor,
    CharacterDesignerCellImageSaver,
    CharacterDesignerSavedCellBatchLoader,
    CharacterDesignerFramePicker,
    CharacterDesignerReferencePrivacyBlur,
]
