"""ComfyUI nodes for identity-preserving expression transfer."""

from __future__ import annotations

import json
import os
import re

import torch
from comfy_api.latest import io

from .expression_engine import engine as FE
from .expression_transfer import captured_photo_recipe, parse_captured_expression, read_expression_frame, render_expression
from .sheetlib.sheet_spec import EXPRESSION_KEYS


def _preset_directory() -> str | None:
    try:
        import folder_paths
    except Exception:
        return None
    return os.path.join(folder_paths.get_user_directory(), "character_designer", "expression_presets")


def _clean_preset_name(value) -> str:
    name = str(value or "").strip().lower().replace(" ", "-")
    if name.endswith(".json"):
        name = name[:-5]
    name = re.sub(r"[^a-z0-9._-]+", "-", name).strip(".-_")
    return name or "captured"


def _preset_path(value) -> str:
    directory = _preset_directory()
    if not directory:
        raise ValueError("ComfyUI user directory is unavailable; cannot access saved expression presets")
    return os.path.join(directory, _clean_preset_name(value) + ".json")


def _list_presets() -> list[str]:
    directory = _preset_directory()
    if not directory or not os.path.isdir(directory):
        return []
    return sorted(os.path.splitext(name)[0] for name in os.listdir(directory) if name.endswith(".json"))


def _save_preset(name, encoded: str) -> str:
    path = _preset_path(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(encoded)
    return path


def _load_preset(name) -> tuple[dict, str]:
    path = _preset_path(name)
    if not os.path.isfile(path):
        raise ValueError(f"saved expression preset '{_clean_preset_name(name)}' was not found")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle), path


class CharacterDesignerExpressionCapture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerExpressionCapture",
            display_name="Character Designer | Expression Capture",
            category="Character Designer/Sheets",
            description="Read the actual facial expression from a user photo or video frame and export it as a reusable captured-expression preset.",
            search_aliases=["Character Designer", "expression capture", "facial capture", "expression preset", "LivePortrait"],
            inputs=[
                io.Image.Input("images", tooltip="Photo or video-frame IMAGE batch containing the expression to capture."),
                io.String.Input("expression_name", default="captured", tooltip="Reusable expression name. Use 'captured' or this name in custom_expressions."),
                io.Int.Input("frame_index", default=0, min=0, max=9999, step=1, tooltip="Which connected batch frame to read. Use 0 for a single photo."),
                io.Float.Input("crop_factor", default=1.7, min=1.2, max=3.0, step=0.05, round=0.01, tooltip="Face crop context used while reading the expression."),
                io.Boolean.Input("include_head_pose", default=False, label_on="include head pose", label_off="expression only", tooltip="Off transfers facial expression only. On also tries to reproduce the captured head pitch/yaw/roll relative to the target face."),
                io.Boolean.Input("save_preset", default=False, label_on="save preset", label_off="output only", tooltip="Save the captured expression into ComfyUI's user/character_designer/expression_presets folder for reuse by Expression Preset."),
            ],
            outputs=[
                io.String.Output("expression_json", display_name="expression_json"),
                io.String.Output("report_json", display_name="report_json"),
                io.Int.Output("frame_count", display_name="frame_count"),
            ],
        )

    @classmethod
    def execute(cls, images, expression_name="captured", frame_index=0, crop_factor=1.7, include_head_pose=False, save_preset=False) -> io.NodeOutput:
        frame = read_expression_frame(images, crop_factor=float(crop_factor), frame_index=int(frame_index))
        recipe = captured_photo_recipe(str(expression_name or "captured"), frame, include_head_pose=bool(include_head_pose))
        report = {
            "schema": "character-designer-expression-capture/v1",
            "name": recipe["name"],
            "label": recipe["label"],
            "frame_index": int(frame_index),
            "frame_count": int(images.shape[0]),
            "crop_factor": float(crop_factor),
            "crop_square": frame["crop_square"],
            "head_rotation": frame["rot"],
            "head_motion": bool(include_head_pose),
        }
        encoded = json.dumps(recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if bool(save_preset):
            report["preset_path"] = _save_preset(recipe["name"], encoded)
        return io.NodeOutput(
            encoded,
            json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            int(images.shape[0]),
        )


class CharacterDesignerExpressionPreset(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        presets = _list_presets()
        return io.Schema(
            node_id="CharacterDesignerExpressionPreset",
            display_name="Character Designer | Expression Preset",
            category="Character Designer/Sheets",
            description="Load a saved captured-expression preset for reuse in expression transfer or expression sheets.",
            search_aliases=["Character Designer", "expression preset", "captured expression", "facial capture"],
            not_idempotent=True,
            inputs=[
                io.Combo.Input("preset", options=presets or ["captured"], tooltip="Saved expression preset. Newly saved files may require refreshing node definitions or restarting ComfyUI."),
                io.String.Input("preset_name", default="", optional=True, tooltip="Optional exact preset name override, useful when the saved preset is not yet present in the dropdown."),
            ],
            outputs=[
                io.String.Output("expression_json", display_name="expression_json"),
                io.String.Output("report_json", display_name="report_json"),
            ],
        )

    @classmethod
    def execute(cls, preset="captured", preset_name="") -> io.NodeOutput:
        requested = str(preset_name or "").strip() or str(preset or "").strip()
        if not requested:
            raise ValueError("choose or enter a saved expression preset")
        payload, path = _load_preset(requested)
        recipe = parse_captured_expression(payload)
        encoded = json.dumps(recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        report = {
            "schema": "character-designer-expression-preset/v1",
            "name": recipe["name"],
            "label": recipe["label"],
            "head_motion": bool(recipe.get("head_motion")),
            "preset_path": path,
        }
        return io.NodeOutput(encoded, json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


class CharacterDesignerExpressionTransfer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerExpressionTransfer",
            display_name="Character Designer | Expression Transfer",
            category="Character Designer/Sheets",
            description="Apply a controlled expression to a portrait while preserving identity by geometric expression transfer instead of diffusion resampling.",
            search_aliases=["Character Designer", "expression transfer", "facial expression", "LivePortrait", "identity preserving"],
            inputs=[
                io.Image.Input("image", tooltip="Portrait or face image batch. Each image is processed independently."),
                io.Combo.Input("expression", options=list(EXPRESSION_KEYS) + ["captured"], default="smile"),
                io.Combo.Input("style", options=["A", "B"], default="A", tooltip="Wardrobe variation where available; custom and captured recipes ignore this."),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05, round=0.01),
                io.Float.Input("crop_factor", default=1.7, min=1.2, max=3.0, step=0.05, round=0.01, tooltip="Face crop context. Increase if hair or chin is clipped; decrease for a tighter face edit."),
                io.String.Input("captured_expression_json", optional=True, force_input=True, tooltip="Connect expression_json from Character Designer | Expression Capture when expression is 'captured' or the capture's custom name."),
                io.String.Input("custom_expression", default="", optional=True, tooltip="Optional expression key or captured preset name override. When non-empty, overrides the expression dropdown."),
            ],
            outputs=[
                io.Image.Output("image", display_name="image"),
                io.Mask.Output("face_mask", display_name="face_mask"),
                io.String.Output("report_json", display_name="report_json"),
            ],
        )

    @classmethod
    def execute(cls, image, expression="smile", style="A", strength=1.0, crop_factor=1.7, captured_expression_json=None, custom_expression="") -> io.NodeOutput:
        if image is None or not torch.is_tensor(image):
            raise ValueError("image must be a ComfyUI IMAGE tensor")
        selected_expression = str(custom_expression or "").strip() or expression
        frames = []
        masks = []
        reports = []
        style_index = 1 if str(style).upper() == "B" else 0
        with FE.ENGINE.inference():
            try:
                for index in range(int(image.shape[0])):
                    frame, mask, metadata = render_expression(
                        image[index:index + 1],
                        selected_expression,
                        strength=float(strength),
                        crop_factor=float(crop_factor),
                        style_index=style_index,
                        captured_expression=captured_expression_json,
                        auto_offload=False,
                    )
                    metadata["batch_index"] = index
                    frames.append(frame)
                    masks.append(mask)
                    reports.append(metadata)
            finally:
                FE.ENGINE.offload()
        report = {"schema": "character-designer-expression-transfer/v1", "items": reports}
        return io.NodeOutput(torch.cat(frames, dim=0), torch.cat(masks, dim=0), json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
