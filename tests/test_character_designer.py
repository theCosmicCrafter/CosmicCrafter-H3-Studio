"""CPU tests for the modular Character Designer sheet nodes.

These tests use a small comfy_api v3 stub so the pure Python planning and PIL
compositing logic can run without a ComfyUI server. Torch is still required;
ComfyUI installations provide it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

import torch


def install_comfy_stub():
    comfy_api = types.ModuleType("comfy_api")
    latest = types.ModuleType("comfy_api.latest")

    class NodeOutput(tuple):
        def __new__(cls, *values):
            return tuple.__new__(cls, values)

    class Schema:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class IOType:
        @classmethod
        def Input(cls, *args, **kwargs):
            return ("input", cls.__name__, args, kwargs)

        @classmethod
        def Output(cls, *args, **kwargs):
            return ("output", cls.__name__, args, kwargs)

    class Custom:
        def __init__(self, name):
            self.name = name

        def Input(self, *args, **kwargs):
            return ("input", self.name, args, kwargs)

        def Output(self, *args, **kwargs):
            return ("output", self.name, args, kwargs)

    class IO:
        ComfyNode = type("ComfyNode", (), {})
        String = type("String", (IOType,), {})
        Int = type("Int", (IOType,), {})
        Float = type("Float", (IOType,), {})
        Boolean = type("Boolean", (IOType,), {})
        Combo = type("Combo", (IOType,), {})
        Image = type("Image", (IOType,), {})
        Mask = type("Mask", (IOType,), {})

    IO.NodeOutput = NodeOutput
    IO.Schema = Schema
    IO.Custom = Custom

    class ComfyExtension:
        pass

    io = IO()
    latest.io = io
    latest.ComfyExtension = ComfyExtension
    comfy_api.latest = latest
    sys.modules["comfy_api"] = comfy_api
    sys.modules["comfy_api.latest"] = latest


def load_sheet_nodes():
    install_comfy_stub()
    repo = Path(__file__).resolve().parents[1]
    package = types.ModuleType("h3studio_test")
    package.__path__ = [str(repo)]
    sys.modules["h3studio_test"] = package
    subpackage = types.ModuleType("h3studio_test.character_designer")
    subpackage.__path__ = [str(repo / "character_designer")]
    sys.modules["h3studio_test.character_designer"] = subpackage
    spec = importlib.util.spec_from_file_location(
        "h3studio_test.character_designer.sheet_nodes",
        repo / "character_designer" / "sheet_nodes.py",
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "h3studio_test.character_designer"
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sheet_nodes = load_sheet_nodes()


class CharacterDesignerPlannerTest(unittest.TestCase):
    def test_default_pose_sheet_is_the_13_pose_sheet(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A silver-haired test character"
        )
        self.assertEqual(result[3], 13)
        self.assertNotIn("subject_definitions:", result[0])
        cells = json.loads(result[1])["cells"]
        self.assertEqual(cells[0]["pose"], "neutral")
        self.assertEqual(cells[-1]["pose"], "hair-touch")
        self.assertEqual(len({cell["id"] for cell in cells}), 13)

    def test_expression_sheet_is_independent(self):
        result = sheet_nodes.CharacterDesignerExpressionSheetPlanner.execute(
            character_description="A test character", expression_set="basic_6"
        )
        self.assertEqual(result[3], 6)
        cells = json.loads(result[1])["cells"]
        self.assertEqual([cell["expression"] for cell in cells], ["neutral", "smile", "surprised", "anger", "crying", "fear"])
        self.assertTrue(all(cell["pose"] == "neutral" for cell in cells))

    def test_h3_structured_prompt_is_explicitly_opt_in(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            prompt_style="h3_structured",
            reference_style="h3_tags",
            reference_roles="1: face and hair",
        )
        self.assertIn("subject_definitions:", result[0])
        self.assertIn("<Picture 1>", result[0])

    def test_matrix_limit_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "maximum"):
            sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
                character_description="A test character",
                sheet_mode="pose_view_matrix",
                pose_set="all_13",
                view_set="core_4_views",
            )


class CharacterDesignerUtilityNodeTest(unittest.TestCase):
    def test_cell_prompt_selector(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(character_description="A test character")
        selected = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 0)
        self.assertEqual(selected[2], 0)
        self.assertEqual(selected[3], 13)
        self.assertIn("test character", selected[0])

    def test_sheet_composer_composites_exact_cells(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character", pose_set="custom", custom_poses="neutral,a-pose", columns=2, short_edge=256
        )
        cells = json.loads(plan[1])
        images = torch.rand(2, 32, 40, 3)
        result = sheet_nodes.CharacterDesignerSheetComposer.execute(
            images,
            cells_json=plan[1],
            layout_json=plan[2],
            captions="hide",
        )
        self.assertEqual(tuple(result[0].shape), (1, 256, 384, 3))
        self.assertEqual(result[2], 2)
        self.assertEqual((result[3], result[4]), (384, 256))
        self.assertEqual(len(cells["cells"]), 2)

    def test_sheet_composer_rejects_accidental_partial_batches(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character", pose_set="custom", custom_poses="neutral,a-pose"
        )
        with self.assertRaisesRegex(ValueError, "received 1 images"):
            sheet_nodes.CharacterDesignerSheetComposer.execute(
                torch.rand(1, 16, 16, 3), cells_json=plan[1], layout_json=plan[2]
            )

    def test_frame_picker_manual_and_last(self):
        frames = torch.rand(4, 8, 8, 3)
        manual = sheet_nodes.CharacterDesignerFramePicker.execute(frames, mode="manual", frame_index=2)
        self.assertEqual(manual[1], 2)
        last = sheet_nodes.CharacterDesignerFramePicker.execute(frames, mode="last")
        self.assertEqual(last[1], 3)
        self.assertEqual(tuple(manual[0].shape), (1, 8, 8, 3))

    def test_reference_privacy_blur_passes_through_without_detector(self):
        images = torch.rand(1, 16, 16, 3)
        result = sheet_nodes.CharacterDesignerReferencePrivacyBlur.execute(images, strict=False)
        self.assertEqual(tuple(result[0].shape), tuple(images.shape))
        self.assertEqual(result[2], 0)
        report = json.loads(result[1])
        self.assertIn("items", report)


if __name__ == "__main__":
    unittest.main()
