"""ComfyUI nodes for identity-preserving expression transfer."""

from __future__ import annotations

import json

import torch
from comfy_api.latest import io

from .expression_transfer import render_expression
from .sheetlib.sheet_spec import EXPRESSION_KEYS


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
                io.Combo.Input("expression", options=list(EXPRESSION_KEYS), default="smile"),
                io.Combo.Input("style", options=["A", "B"], default="A", tooltip="Wardrobe variation where available; custom recipes ignore this."),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05, round=0.01),
                io.Float.Input("crop_factor", default=1.7, min=1.2, max=3.0, step=0.05, round=0.01, tooltip="Face crop context. Increase if hair or chin is clipped; decrease for a tighter face edit."),
            ],
            outputs=[
                io.Image.Output("image", display_name="image"),
                io.Mask.Output("face_mask", display_name="face_mask"),
                io.String.Output("report_json", display_name="report_json"),
            ],
        )

    @classmethod
    def execute(cls, image, expression="smile", style="A", strength=1.0, crop_factor=1.7) -> io.NodeOutput:
        if image is None or not torch.is_tensor(image):
            raise ValueError("image must be a ComfyUI IMAGE tensor")
        frames = []
        masks = []
        reports = []
        style_index = 1 if str(style).upper() == "B" else 0
        for index in range(int(image.shape[0])):
            frame, mask, metadata = render_expression(
                image[index:index + 1],
                expression,
                strength=float(strength),
                crop_factor=float(crop_factor),
                style_index=style_index,
            )
            metadata["batch_index"] = index
            frames.append(frame)
            masks.append(mask)
            reports.append(metadata)
        report = {"schema": "character-designer-expression-transfer/v1", "items": reports}
        return io.NodeOutput(torch.cat(frames, dim=0), torch.cat(masks, dim=0), json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
