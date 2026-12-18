"""Modular Character Designer sheet planning and compositing nodes.

The prompt vocabulary and layout engine are vendored from the GPL-3.0
5tar5ystem MMH3 Character Sheet Builder (see sheetlib/NOTICE-5TAR5YSTEM.txt).
These nodes expose that vocabulary as small model-agnostic planning utilities:
nothing here samples H3 or any other diffusion model.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import torch
from comfy_api.latest import io

from .sheetlib.face_blur import blur_boxes, detect_faces, load_detector, settings_for_scope
from .sheetlib.sheet_layout import compose_from_arrays, frame_sharpness, layout_rects, pick_frame_index
from .sheetlib.sheet_spec import (
    CELL_ASPECTS,
    ENGINE_IMAGE,
    EXPRESSION_KEYS,
    IMAGE_MEDIUMS,
    POSE_KEYS,
    VIEW_KEYS,
    SheetCell,
    SheetLayoutSpec,
    SheetRef,
    SheetRenderSpec,
    SheetSpec,
    build_cell_prompt,
    build_sheet_prompt,
    cell_closing_lines,
    cell_matrix,
    cell_shot_lines,
)

SCHEMA = "character-designer-sheet/v1"
MAX_SHEET_CELLS = 24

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
    return [part.strip().lower() for part in parts if part.strip()]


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
        return cell_matrix(views=[view_keys[0]], poses=["neutral"], expressions=expression_keys)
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
    """Plain natural-language one-pass prompt for non-H3 image models."""
    lines: list[str] = []
    if spec.global_prompt.strip():
        lines.append(spec.global_prompt.strip())
    medium = IMAGE_MEDIUMS.get(spec.render.image_medium, spec.render.image_medium)
    if spec.render.image_medium and spec.render.image_medium not in IMAGE_MEDIUMS.values():
        medium = spec.render.image_medium
    if medium:
        lines.append(str(medium))
    lines.append(
        f"Create one completed static character reference sheet of the same person in exactly {len(cells)} separate panels. "
        f"The sheet is {int(canvas[0])}x{int(canvas[1])} pixels. Keep identity, hair, body proportions, wardrobe, lighting, backdrop, and figure scale consistent across every panel."
    )
    for index, cell in enumerate(cells, start=1):
        description = " ".join(cell_shot_lines(spec, cell) + cell_closing_lines(spec, cell))
        if cell.extra_prompt.strip():
            description += " " + cell.extra_prompt.strip()
        lines.append(f"Panel {index}, {cell.label}: {description}")
    lines.append(
        "Draw every panel completely and separately. Do not merge, drop, repeat, reorder, or crop panels. "
        "No text, letters, captions, borders, watermarks, or extra people."
    )
    if spec.negative_prompt.strip():
        lines.append("Avoid: " + spec.negative_prompt.strip())
    return "\n\n".join(lines)


def _compact_caption(cell: SheetCell, cells: list[SheetCell]) -> str:
    """Short sheet caption naming the dimension that varies across the sheet."""
    poses = {item.pose for item in cells}
    expressions = {item.expression for item in cells}
    if len(expressions) > 1:
        return cell.expression_option.label
    if len(poses) > 1:
        return cell.pose_option.label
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
) -> tuple[SheetSpec, list[SheetCell], list[dict[str, Any]], dict[str, Any], str]:
    if len(raw_cells) > MAX_SHEET_CELLS:
        raise ValueError(f"The sheet plan has {len(raw_cells)} cells; the maximum is {MAX_SHEET_CELLS}. Narrow the pose/view/expression selection.")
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
        negative_prompt=str(negative_prompt or ""),
        refs=refs,
        cells=cells,
        layout=layout_spec,
        render=render,
    )
    canvas, rects = layout_rects(cells, layout_spec)
    if prompt_style == "h3_structured":
        sheet_prompt = build_sheet_prompt(spec, cells, size=canvas, rects=rects, engine=ENGINE_IMAGE)
    else:
        sheet_prompt = _generic_sheet_prompt(spec, cells, canvas)

    cell_payload: list[dict[str, Any]] = []
    for index, cell in enumerate(cells):
        rect = rects[index] if index < len(rects) else [0, 0, 0, 0]
        cell_payload.append({
            "index": index,
            "id": cell.id,
            "label": cell.label,
            "caption": _compact_caption(cell, cells),
            "view": cell.view,
            "pose": cell.pose,
            "expression": cell.expression,
            "prompt": build_cell_prompt(spec, cell),
            "rect": [int(value) for value in rect],
        })

    rows = 0
    columns = 0
    for rect in rects:
        rows = max(rows, int(round((rect[1] + rect[3]) / max(1, canvas[1])) * 1000))
        columns = max(columns, int(round((rect[0] + rect[2]) / max(1, canvas[0])) * 1000))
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
) -> io.NodeOutput:
    raw_cells = _make_cells(mode, pose_keys, view_keys, expression_keys)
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
    )
    cells_json = json.dumps({"schema": SCHEMA, "sheet_type": sheet_type, "cells": cell_payload}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    layout_json = json.dumps(layout_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    rows = math.ceil(len(cells) / max(1, int(layout_spec.columns)))
    return io.NodeOutput(sheet_prompt, cells_json, layout_json, len(cells), rows, int(layout_spec.columns))


def _layout_inputs(default_layout: str, default_columns: int) -> list[Any]:
    return [
        io.Combo.Input("layout", options=["grid", "hero-left", "turnaround"], default=default_layout, tooltip="Sheet layout. hero-left makes cell 1 a tall hero panel."),
        io.Int.Input("columns", default=default_columns, min=1, max=8, step=1, tooltip="Cell-grid columns. For hero-left this is the grid beside the hero."),
        io.Int.Input("short_edge", default=1536, min=512, max=4096, step=16, tooltip="Sheet short edge in pixels."),
        io.Combo.Input("aspect", options=list(CELL_ASPECTS), default="3:2", tooltip="Whole-sheet aspect ratio."),
        io.Int.Input("gap", default=16, min=0, max=128, step=1),
        io.Int.Input("padding", default=24, min=0, max=256, step=1),
        io.Boolean.Input("captions", default=True, label_on="captions", label_off="no captions"),
        io.Combo.Input("background", options=["neutral", "tan", "white", "grey", "black", "green", "blue", "custom"], default="neutral", tooltip="Prompted backdrop behind the character inside panels."),
        io.String.Input("background_color", default="#101014", tooltip="Composer background color as a hex value."),
        io.Combo.Input("fit", options=["contain", "cover", "stretch"], default="contain", tooltip="How generated panel images fit their cells in the composer."),
    ]


class CharacterDesignerPoseSheetPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerPoseSheetPlanner",
            display_name="Character Designer | Pose Sheet Planner",
            category="Character Designer/Sheets",
            description="Plan a modular pose/view character sheet. Outputs a one-pass sheet prompt plus per-cell prompts for parallel or sequential rendering; no model is sampled here.",
            search_aliases=["Character Designer", "character sheet", "pose sheet", "13 poses", "turnaround", "model agnostic"],
            inputs=[
                io.String.Input("character_description", multiline=True, default="", tooltip="Identity, body, wardrobe, style, and continuity description shared by every cell."),
                io.Combo.Input("sheet_mode", options=["pose_sheet", "view_sheet", "pose_view_matrix"], default="pose_sheet", tooltip="pose_sheet: all selected poses in one view. view_sheet: selected views in neutral pose. matrix: cross-product."),
                io.Combo.Input("pose_set", options=list(POSE_SETS), default="all_13"),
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
            ],
            outputs=[
                io.String.Output("sheet_prompt", display_name="sheet_prompt"),
                io.String.Output("cells_json", display_name="cells_json"),
                io.String.Output("layout_json", display_name="layout_json"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("rows", display_name="rows"),
                io.Int.Output("columns", display_name="columns"),
            ],
        )

    @classmethod
    def execute(cls, character_description="", sheet_mode="pose_sheet", pose_set="all_13", custom_poses="", view_set="front_only", custom_views="", medium="photo", negative_prompt="", reference_roles="", reference_style="plain_roles", prompt_style="model_agnostic", pose_guidance=None, layout="grid", columns=5, short_edge=1536, aspect="3:2", gap=16, padding=24, captions=True, background="neutral", background_color="#101014", fit="contain") -> io.NodeOutput:
        pose_keys = _choose_keys(pose_set, POSE_SETS, custom_poses, set(POSE_KEYS), "pose keys")
        view_presets = {
            "front_only": ["front"],
            "core_4_views": CORE_VIEWS,
            "classic_13_views": CLASSIC_13_VIEWS,
            "all_safe_views": SAFE_DETAIL_VIEWS,
            "custom": [],
        }
        view_keys = _choose_keys(view_set, view_presets, custom_views, set(VIEW_KEYS), "view keys")
        return _plan_execute(
            sheet_type="pose_sheet", mode=sheet_mode, name="pose_sheet", character_description=character_description,
            negative_prompt=negative_prompt, medium=medium, reference_roles=reference_roles, reference_style=reference_style,
            pose_guidance=pose_guidance or "", pose_keys=pose_keys, view_keys=view_keys, expression_keys=["neutral"],
            layout=layout, columns=columns, short_edge=short_edge, aspect=aspect, gap=gap, padding=padding,
            captions=captions, background=background, background_color=background_color, fit=fit,
            prompt_style=prompt_style,
        )


class CharacterDesignerExpressionSheetPlanner(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerExpressionSheetPlanner",
            display_name="Character Designer | Expression Sheet Planner",
            category="Character Designer/Sheets",
            description="Plan a separate expression/emotion sheet. It can run beside or after the pose sheet because it owns no monolithic generation state.",
            search_aliases=["Character Designer", "expression sheet", "emotion shots", "face sheet", "model agnostic"],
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
            ],
            outputs=[
                io.String.Output("sheet_prompt", display_name="sheet_prompt"),
                io.String.Output("cells_json", display_name="cells_json"),
                io.String.Output("layout_json", display_name="layout_json"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.Int.Output("rows", display_name="rows"),
                io.Int.Output("columns", display_name="columns"),
            ],
        )

    @classmethod
    def execute(cls, character_description="", expression_set="basic_6", custom_expressions="", view="face", medium="photo", negative_prompt="", reference_roles="", reference_style="plain_roles", prompt_style="model_agnostic", pose_guidance=None, layout="grid", columns=3, short_edge=1536, aspect="3:2", gap=16, padding=24, captions=True, background="neutral", background_color="#101014", fit="contain") -> io.NodeOutput:
        expression_keys = _choose_keys(expression_set, EXPRESSION_SETS, custom_expressions, set(EXPRESSION_KEYS), "expression keys")
        if view not in VIEW_KEYS:
            raise ValueError(f"Unknown expression-sheet view: {view}")
        return _plan_execute(
            sheet_type="expression_sheet", mode="expression_sheet", name="expression_sheet", character_description=character_description,
            negative_prompt=negative_prompt, medium=medium, reference_roles=reference_roles, reference_style=reference_style,
            pose_guidance=pose_guidance or "", pose_keys=["neutral"], view_keys=[view], expression_keys=expression_keys,
            layout=layout, columns=columns, short_edge=short_edge, aspect=aspect, gap=gap, padding=padding,
            captions=captions, background=background, background_color=background_color, fit=fit,
            prompt_style=prompt_style,
        )


def _parse_sheet_cells(cells_json: Any) -> list[dict[str, Any]]:
    if not isinstance(cells_json, str) or not cells_json.strip():
        return []
    try:
        parsed = json.loads(cells_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"cells_json is invalid JSON: {exc}") from exc
    cells = parsed.get("cells") if isinstance(parsed, dict) else parsed
    if not isinstance(cells, list):
        raise ValueError("cells_json must be a planner object with a cells array")
    return [cell for cell in cells if isinstance(cell, dict)]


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
            ],
            outputs=[
                io.String.Output("prompt", display_name="prompt"),
                io.String.Output("label", display_name="label"),
                io.Int.Output("cell_index", display_name="cell_index"),
                io.Int.Output("cell_count", display_name="cell_count"),
                io.String.Output("cell_json", display_name="cell_json"),
            ],
        )

    @classmethod
    def execute(cls, cells_json, cell_index=0) -> io.NodeOutput:
        cells = _parse_sheet_cells(cells_json)
        if not cells:
            raise ValueError("cells_json contains no cells")
        index = int(cell_index)
        if index < 0 or index >= len(cells):
            raise ValueError(f"cell_index {index} is outside the planned {len(cells)} cells")
        cell = cells[index]
        return io.NodeOutput(str(cell.get("prompt") or ""), str(cell.get("label") or cell.get("id") or f"cell {index + 1}"), index, len(cells), json.dumps(cell, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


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
                io.Int.Input("columns", default=0, min=0, max=8, step=1, tooltip="0 uses the plan or automatic square-ish layout."),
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
            gap=int(planned_layout.get("gap") or 16),
            padding=int(planned_layout.get("padding") or 24),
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
            "layout": spec.layout,
            "columns": int(spec.columns),
            "short_edge": int(spec.short_edge),
            "aspect": spec.aspect,
            "captions": bool(spec.captions),
            "background": spec.background,
            "fit": spec.fit,
            "cell_count": count,
            "rects": [[int(v) for v in rect] for rect in rects],
        }
        return io.NodeOutput(sheet_tensor, json.dumps(payload, sort_keys=True, separators=(",", ":")), count, int(composed.width), int(composed.height))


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
        reports = []
        outputs = []
        detected_total = 0
        blurred_total = 0
        if detector is None:
            message = "face detector not found at models/ultralytics/bbox/face_yolov8m.pt"
            if strict:
                raise ValueError(message)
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
            if detector is None:
                warning = "face detector unavailable; image passed through"
            else:
                try:
                    boxes = detect_faces(arr, conf=float(confidence), detector=detector)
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
        payload = {"schema": SCHEMA, "scope": scope, "confidence": float(confidence), "strict": bool(strict), "items": reports}
        return io.NodeOutput(result, json.dumps(payload, sort_keys=True, separators=(",", ":")), detected_total, blurred_total)


CHARACTER_DESIGNER_SHEET_NODES = [
    CharacterDesignerPoseSheetPlanner,
    CharacterDesignerExpressionSheetPlanner,
    CharacterDesignerCellPromptSelector,
    CharacterDesignerSheetComposer,
    CharacterDesignerFramePicker,
    CharacterDesignerReferencePrivacyBlur,
]
