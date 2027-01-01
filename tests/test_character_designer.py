"""CPU tests for the modular Character Designer sheet nodes.

These tests use a small comfy_api v3 stub so the pure Python planning and PIL
compositing logic can run without a ComfyUI server. Torch is still required;
ComfyUI installations provide it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import sys
import tempfile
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
        Model = type("Model", (IOType,), {})
        Clip = type("Clip", (IOType,), {})
        Vae = type("Vae", (IOType,), {})
        ControlNet = type("ControlNet", (IOType,), {})

    class Autogrow:
        Type = dict

        class TemplatePrefix:
            def __init__(self, input, prefix, min=1, max=10):
                self.input = input
                self.prefix = prefix
                self.min = min
                self.max = max

        @classmethod
        def Input(cls, *args, **kwargs):
            return ("input", "COMFY_AUTOGROW_V3", args, kwargs)

    class MultiType:
        @classmethod
        def Input(cls, id, types, **kwargs):
            return ("input", "COMFY_MULTITYPE_V3", (id, types), kwargs)

    IO.Autogrow = Autogrow
    IO.MultiType = MultiType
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
expression_transfer = importlib.import_module("h3studio_test.character_designer.expression_transfer")
control_companions = importlib.import_module("h3studio_test.character_designer.control_companions")


class CharacterDesignerPlannerTest(unittest.TestCase):
    def test_planner_without_model_connections_stays_lightweight(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(character_description="A test character")
        self.assertEqual(len(result), 12)
        self.assertEqual(tuple(result[9].shape), (1, 64, 64, 3))
        self.assertEqual(tuple(result[10].shape), (1, 64, 64, 3))
        report = json.loads(result[11])
        self.assertFalse(report["batch_render"])
        self.assertEqual(report["reason"], "model_clip_vae_not_connected")

    def test_planner_rejects_partial_batch_model_connections(self):
        with self.assertRaisesRegex(ValueError, "missing: clip, vae"):
            sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(character_description="A test character", model=object())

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
                view_set="custom",
                custom_views="front,breasts,groin,butt,face",
            )

    def test_all_29_explicit_views_are_valid_sheet_cells(self):
        all_views = ",".join(sheet_nodes.VIEW_KEYS)
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            sheet_mode="view_sheet",
            view_set="custom",
            custom_views=all_views,
        )
        self.assertEqual(result[3], 29)
        cells = json.loads(result[1])["cells"]
        self.assertEqual(len(cells), 29)
        self.assertEqual(len({cell["view"] for cell in cells}), 29)
        self.assertIn("torso", {cell["view"] for cell in cells})
        self.assertIn("chest", {cell["view"] for cell in cells})

        kwargs = {f"cell_{index:02d}": torch.zeros(1, 8, 8, 3) for index in range(1, 30)}
        assembled = sheet_nodes.CharacterDesignerCellImageAssembler.execute(**kwargs)
        self.assertEqual(assembled[1], 29)
        self.assertEqual(tuple(assembled[0].shape), (29, 8, 8, 3))

    def test_detail_crop_prompts_do_not_pull_face_or_clothing_back(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A consistent adult woman character, silver-white hair in a short bob, violet eyes, fit natural body, same face and body in every panel",
            sheet_mode="view_sheet",
            view_set="custom",
            custom_views="face,chest,groin,feet,butt",
            negative_prompt="bad anatomy",
        )
        cells = {cell["view"]: cell for cell in json.loads(result[1])["cells"]}
        self.assertIn("catchlight in the eyes", cells["face"]["prompt"])
        self.assertNotIn("catchlight in the eyes", cells["chest"]["prompt"])
        self.assertNotIn("under the jaw", cells["chest"]["prompt"])
        self.assertIn("unclothed groin", cells["groin"]["prompt"])
        self.assertIn("skin tone and anatomy", cells["groin"]["prompt"])
        self.assertNotIn("body proportions and clothing", cells["groin"]["prompt"])
        for view in ("chest", "groin", "feet", "butt"):
            self.assertIn("Final crop constraint:", cells[view]["prompt"])
            self.assertIn("outside the frame", cells[view]["prompt"])
            self.assertIn("editorial close-up detail photography", cells[view]["prompt"])
            self.assertNotIn("editorial portrait photography", cells[view]["prompt"])
            self.assertNotIn("Single person against", cells[view]["prompt"])
        self.assertTrue(cells["chest"]["prompt"].startswith("Chest and upper torso: Framed from the collarbone"))
        self.assertIn("everything above the collarbone line outside the frame", cells["chest"]["prompt"])
        self.assertIn("everything above the collarbone line is outside the frame", cells["chest"]["prompt"])
        self.assertIn("hips and hands are outside the frame", cells["chest"]["prompt"])
        self.assertIn("fit natural body", cells["chest"]["prompt"])
        self.assertNotIn("silver-white hair", cells["chest"]["prompt"])
        self.assertNotIn("violet eyes", cells["chest"]["prompt"])
        self.assertNotIn("same face and body", cells["chest"]["prompt"])
        self.assertNotIn("fine hair detail", cells["chest"]["prompt"])
        self.assertNotIn("identity, hair", cells["chest"]["prompt"])
        self.assertIn("continuous flat seamless", cells["feet"]["prompt"])
        self.assertNotIn("no floor", cells["feet"]["prompt"])
        self.assertIn("seen directly from behind", cells["butt"]["prompt"])
        self.assertIn("front torso are outside the frame", cells["butt"]["prompt"])
        self.assertEqual(cells["face"]["negative_prompt"], "bad anatomy")
        self.assertIn("head", cells["chest"]["negative_prompt"])
        self.assertIn("full body", cells["chest"]["negative_prompt"])
        self.assertIn("clothing", cells["groin"]["negative_prompt"])
        self.assertIn("underwear", cells["groin"]["negative_prompt"])
        selected = sheet_nodes.CharacterDesignerCellPromptSelector.execute(result[1], cell_index=2)
        self.assertEqual(selected[5], cells["groin"]["negative_prompt"])

    def test_pose_override_suppresses_canonical_lying_final_instruction(self):
        spec_mod = importlib.import_module("h3studio_test.character_designer.sheetlib.sheet_spec")
        parsed = spec_mod.parse_sheet_spec({"cells": [{
            "id": "control-1",
            "view": "front",
            "pose": "lying",
            "posePromptOverride": "Match the seated controlled pose.",
        }]})
        prompt = spec_mod.build_cell_prompt(parsed, parsed.cells[0])
        self.assertIn("Match the seated controlled pose.", prompt)
        self.assertNotIn("camera directly overhead", prompt)

    def test_lying_pose_prompt_uses_coherent_overhead_surface(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            sheet_mode="pose_sheet",
            pose_set="custom",
            custom_poses="lying",
        )
        prompt = json.loads(result[1])["cells"][0]["prompt"]
        self.assertIn("photographed squarely from directly above", prompt)
        self.assertIn("continuous flat seamless", prompt)
        self.assertIn("camera directly overhead", prompt)
        self.assertNotIn("no floor", prompt)

    def test_13_pose_by_4_view_matrix_is_valid(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            sheet_mode="pose_view_matrix",
            pose_set="all_13",
            view_set="custom",
            custom_views="front,breasts,groin,butt",
        )
        self.assertEqual(result[3], 52)
        cells = json.loads(result[1])["cells"]
        self.assertEqual(len(cells), 52)
        self.assertEqual(len({cell["view"] for cell in cells}), 4)
        self.assertEqual(len({cell["pose"] for cell in cells}), 13)

        kwargs = {f"cell_{index:02d}": torch.zeros(1, 8, 8, 3) for index in range(1, 53)}
        assembled = sheet_nodes.CharacterDesignerCellImageAssembler.execute(**kwargs)
        self.assertEqual(assembled[1], 52)
        self.assertEqual(tuple(assembled[0].shape), (52, 8, 8, 3))


class CharacterDesignerUtilityNodeTest(unittest.TestCase):
    def test_cell_prompt_selector(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(character_description="A test character")
        selected = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 0)
        self.assertEqual(selected[2], 0)
        self.assertEqual(selected[3], 13)
        self.assertIn("test character", selected[0])

    def test_sheet_composer_composites_exact_cells(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character", pose_set="custom", custom_poses="neutral,a-pose", columns=2, short_edge=512
        )
        cells = json.loads(plan[1])
        images = torch.rand(2, 32, 40, 3)
        result = sheet_nodes.CharacterDesignerSheetComposer.execute(
            images,
            cells_json=plan[1],
            layout_json=plan[2],
            captions="hide",
        )
        self.assertEqual(tuple(result[0].shape), (1, 512, 768, 3))
        self.assertEqual(result[2], 2)
        self.assertEqual((result[3], result[4]), (768, 512))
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



    def test_pose_prompt_no_longer_contradicts_floor_poses(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character", pose_set="custom", custom_poses="sitting"
        )
        cell_prompt = json.loads(result[1])["cells"][0]["prompt"]
        self.assertIn("Seated on the floor", cell_prompt)
        self.assertNotIn("standing, weight even", cell_prompt.lower())
        self.assertNotIn("arms clear of the body", cell_prompt.lower())

    def test_turnaround_rows_metadata_is_one_row(self):
        result = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character", sheet_mode="view_sheet", pose_set="basic_5", view_set="core_4_views", layout="turnaround"
        )
        self.assertEqual(result[4], 1)


class CharacterDesignerAssemblyExtractionTest(unittest.TestCase):
    def small_plan(self):
        return sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            negative_prompt="blurry, extra limbs",
            pose_set="custom",
            custom_poses="neutral,a-pose",
            columns=2,
            short_edge=512,
        )

    def test_negative_prompt_and_cell_dimensions_are_exposed(self):
        plan = self.small_plan()
        self.assertEqual(plan[6], "blurry, extra limbs")
        document = json.loads(plan[1])
        layout = json.loads(plan[2])
        self.assertEqual(document["negative_prompt"], "blurry, extra limbs")
        self.assertEqual(plan[7], layout["width"])
        self.assertEqual(plan[8], layout["height"])
        self.assertGreater(plan[7], 0)
        self.assertGreater(plan[8], 0)
        selected = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 1)
        self.assertEqual(selected[5], "blurry, extra limbs")
        self.assertGreater(selected[6], 0)
        self.assertGreater(selected[7], 0)
        self.assertNotIn("Do not include: blurry, extra limbs", selected[0])
        embedded = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            negative_prompt="blurry, extra limbs",
            embed_negative_in_prompt=True,
            pose_set="custom",
            custom_poses="neutral,a-pose",
        )
        embedded_selected = sheet_nodes.CharacterDesignerCellPromptSelector.execute(embedded[1], 0)
        self.assertIn("Do not include: blurry, extra limbs", embedded_selected[0])

    def test_cell_image_assembler_orders_contiguous_slots(self):
        first = torch.zeros(1, 8, 8, 3)
        second = torch.ones(1, 8, 8, 3)
        result = sheet_nodes.CharacterDesignerCellImageAssembler.execute(cell_01=first, cell_02=second)
        self.assertEqual(tuple(result[0].shape), (2, 8, 8, 3))
        self.assertEqual(result[1], 2)
        self.assertAlmostEqual(float(result[0][0].mean()), 0.0)
        self.assertAlmostEqual(float(result[0][1].mean()), 1.0)

    def test_cell_image_assembler_rejects_gaps_and_multi_frame_cells(self):
        image = torch.rand(1, 8, 8, 3)
        with self.assertRaisesRegex(ValueError, "missing slots"):
            sheet_nodes.CharacterDesignerCellImageAssembler.execute(cell_01=image, cell_03=image)
        with self.assertRaisesRegex(ValueError, "Use Frame Picker"):
            sheet_nodes.CharacterDesignerCellImageAssembler.execute(cell_01=torch.rand(2, 8, 8, 3))

    def test_sheet_cell_extractor_recovers_composited_panels(self):
        plan = self.small_plan()
        first = torch.zeros(1, 32, 40, 3)
        second = torch.ones(1, 32, 40, 3)
        composed = sheet_nodes.CharacterDesignerSheetComposer.execute(
            torch.cat([first, second], dim=0), cells_json=plan[1], layout_json=plan[2], captions="hide"
        )
        extracted = sheet_nodes.CharacterDesignerSheetCellExtractor.execute(
            composed[0], layout_json=composed[1], cells_json=plan[1], mode="all_uniform_batch"
        )
        self.assertEqual(extracted[1], 2)
        self.assertEqual(tuple(extracted[0].shape)[0], 2)
        layout = json.loads(composed[1])
        x, y, w, h = layout["rects"][1]
        center = extracted[0][1, h // 2, w // 2]
        self.assertGreater(float(center.mean()), 0.9)

    def test_cell_saver_and_saved_batch_loader_recompose_in_order(self):
        plan = self.small_plan()
        first = torch.zeros(1, 8, 8, 3)
        second = torch.ones(1, 8, 8, 3)
        original_output_directory = sheet_nodes._output_directory
        with tempfile.TemporaryDirectory() as tmp:
            sheet_nodes._output_directory = lambda: tmp
            try:
                cell0 = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 0)[4]
                cell1 = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 1)[4]
                saved0 = sheet_nodes.CharacterDesignerCellImageSaver.execute(first, cell_json=cell0)
                self.assertTrue(os.path.exists(saved0[1]))
                with self.assertRaisesRegex(ValueError, "Saved cells are missing"):
                    sheet_nodes.CharacterDesignerSavedCellBatchLoader.execute(plan[1])
                partial = sheet_nodes.CharacterDesignerSavedCellBatchLoader.execute(plan[1], missing_mode="black_placeholder")
                self.assertEqual(partial[2], 1)
                sheet_nodes.CharacterDesignerCellImageSaver.execute(second, cell_json=cell1)
                loaded = sheet_nodes.CharacterDesignerSavedCellBatchLoader.execute(plan[1])
                self.assertEqual(loaded[1], 2)
                self.assertEqual(loaded[2], 0)
                self.assertEqual(tuple(loaded[0].shape), (2, 8, 8, 3))
                self.assertAlmostEqual(float(loaded[0][0].mean()), 0.0, places=4)
                self.assertAlmostEqual(float(loaded[0][1].mean()), 1.0, places=4)
            finally:
                sheet_nodes._output_directory = original_output_directory

    def test_saved_cells_match_identity_across_multi_pass_matrix_runs(self):
        first = torch.full((1, 8, 8, 3), 0.25)
        second = torch.ones(1, 8, 8, 3)
        original_output_directory = sheet_nodes._output_directory
        with tempfile.TemporaryDirectory() as tmp:
            sheet_nodes._output_directory = lambda: tmp
            try:
                front_plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
                    character_description="A test character",
                    sheet_name="matrix_test",
                    pose_set="custom",
                    custom_poses="neutral,a-pose",
                    view_set="custom",
                    custom_views="front",
                )
                breasts_plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
                    character_description="A test character",
                    sheet_name="matrix_test",
                    pose_set="custom",
                    custom_poses="neutral,a-pose",
                    view_set="custom",
                    custom_views="breasts",
                )
                matrix_plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
                    character_description="A test character",
                    sheet_name="matrix_test",
                    sheet_mode="pose_view_matrix",
                    pose_set="custom",
                    custom_poses="neutral,a-pose",
                    view_set="custom",
                    custom_views="front,breasts",
                )
                front_cell = sheet_nodes.CharacterDesignerCellPromptSelector.execute(front_plan[1], 0)[4]
                breasts_cell = sheet_nodes.CharacterDesignerCellPromptSelector.execute(breasts_plan[1], 0)[4]
                sheet_nodes.CharacterDesignerCellImageSaver.execute(first, cell_json=front_cell)
                sheet_nodes.CharacterDesignerCellImageSaver.execute(second, cell_json=breasts_cell)

                loaded = sheet_nodes.CharacterDesignerSavedCellBatchLoader.execute(matrix_plan[1], missing_mode="black_placeholder")
                self.assertEqual(loaded[1], 4)
                self.assertEqual(loaded[2], 2)
                self.assertAlmostEqual(float(loaded[0][0].mean()), 0.25, places=2)
                self.assertAlmostEqual(float(loaded[0][2].mean()), 1.0, places=4)
            finally:
                sheet_nodes._output_directory = original_output_directory

    def test_reference_prompt_clause_is_view_aware(self):
        face_clause = sheet_nodes._reference_prompt_clause(2, "face")
        self.assertIn("<ref_image_0>", face_clause)
        self.assertIn("<ref_image_1>", face_clause)
        self.assertIn("face, hair, body proportions", face_clause)

        feet_clause = sheet_nodes._reference_prompt_clause(1, "feet")
        self.assertIn("body proportions, skin tone, anatomy", feet_clause)
        self.assertIn("do not use it to add a head or face", feet_clause.lower())
        self.assertNotIn("Preserve the same person's face", feet_clause)

    def test_no_head_detail_views_skip_visual_reference_conditioning(self):
        self.assertTrue(sheet_nodes._use_reference_conditioning_for_view("face"))
        self.assertTrue(sheet_nodes._use_reference_conditioning_for_view("front"))
        self.assertFalse(sheet_nodes._use_reference_conditioning_for_view("chest"))
        self.assertFalse(sheet_nodes._use_reference_conditioning_for_view("feet"))
        self.assertFalse(sheet_nodes._use_reference_conditioning_for_view("butt"))

    def test_reference_latents_are_appended_without_mutating_conditioning(self):
        base_cond = [[torch.zeros(1, 1), {"pooled_output": "x"}]]
        refs = [torch.ones(1, 4, 2, 2)]
        conditioned = sheet_nodes._with_reference_latents(base_cond, refs)
        self.assertIsNone(base_cond[0][1].get("reference_latents"))
        self.assertEqual(conditioned[0][1]["reference_latents"], refs)
        self.assertEqual(conditioned[0][1]["pooled_output"], "x")

    def test_reference_latents_can_release_after_early_denoise_range(self):
        base_cond = [[torch.zeros(1, 1), {"pooled_output": "x"}]]
        refs = [torch.ones(1, 4, 2, 2)]
        conditioned = sheet_nodes._with_reference_latents(base_cond, refs, 0.35)
        self.assertEqual(len(conditioned), 2)
        self.assertEqual(conditioned[0][1]["start_percent"], 0.0)
        self.assertEqual(conditioned[0][1]["end_percent"], 0.35)
        self.assertIn("reference_latents", conditioned[0][1])
        self.assertNotIn("reference_latents", conditioned[1][1])
        self.assertAlmostEqual(conditioned[1][1]["start_percent"], 0.35 + 1e-5)
        self.assertEqual(conditioned[1][1]["end_percent"], 1.0)

    def test_reference_image_encoding_uses_each_batch_item_in_order(self):
        class FakeVae:
            def encode(self, image):
                return {"shape": tuple(image.shape), "mean": float(image.mean())}

        images = torch.cat([torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8, 3)], dim=0)
        encoded = sheet_nodes._encode_reference_images(FakeVae(), images)
        self.assertEqual(len(encoded), 2)
        self.assertEqual(encoded[0]["shape"], (1, 8, 8, 3))
        self.assertEqual(encoded[0]["mean"], 0.0)
        self.assertEqual(encoded[1]["mean"], 1.0)

    def test_expression_recipes_cover_character_designer_vocabulary(self):
        from h3studio_test.character_designer.expression_transfer import SLIDERS, expression_recipe

        for key in sheet_nodes.EXPRESSION_KEYS:
            with self.subTest(expression=key):
                left, right, description, recipe_source = expression_recipe(key)
                self.assertIsInstance(description, str)
                self.assertTrue(description)
                self.assertIsInstance(recipe_source, str)
                self.assertTrue(recipe_source)
                for params in (left, right):
                    for slider in SLIDERS:
                        self.assertIsInstance(float(params.get(slider, 0.0)), float)
                    self.assertIsInstance(params.get("kp", []), list)

        left, right, _, _ = expression_recipe("neutral")
        self.assertTrue(all(float(left.get(slider, 0.0)) == 0.0 for slider in SLIDERS))
        self.assertEqual(left.get("kp", []), [])
        self.assertTrue(all(float(right.get(slider, 0.0)) == 0.0 for slider in SLIDERS))

    def test_tuned_core_expression_recipes_have_expected_face_part_directions(self):
        from h3studio_test.character_designer.expression_transfer import expression_recipe

        anger, _, anger_description, anger_source = expression_recipe("anger")
        self.assertEqual(anger_source, "tuned_granular")
        self.assertLess(float(anger["eyebrow"]), 0.0)
        self.assertGreater(float(anger["blink"]), 0.0)
        self.assertIn("mouth corners pulled down", anger_description)

        crying, _, crying_description, crying_source = expression_recipe("crying")
        self.assertEqual(crying_source, "tuned_granular")
        self.assertGreater(float(crying["eyebrow"]), 0.0)
        self.assertLess(float(crying["blink"]), 0.0)
        self.assertIn("mouth corners pulled down", crying_description)

        smile, _, smile_description, smile_source = expression_recipe("smile")
        self.assertEqual(smile_source, "tuned_granular")
        self.assertLess(float(smile["blink"]), 0.0)
        self.assertIn("raised cheeks", smile_description)
        self.assertTrue(any(index == 20 and axis == 1 and value < 0 for index, axis, value in smile["kp"]))

    def test_expression_refinement_resize_produces_comfy_image_batch(self):
        images = torch.ones((2, 20, 10, 3))
        resized = sheet_nodes._resize_images_for_refinement(images, 32, 48)
        self.assertEqual(tuple(resized.shape), (2, 48, 32, 3))
        self.assertGreaterEqual(float(resized.min()), 0.0)
        self.assertLessEqual(float(resized.max()), 1.0)

    def test_expression_refinement_negative_constraints_reduce_cross_expression_bleed(self):
        anger_negative = sheet_nodes._expression_refinement_negative_constraints("anger")
        self.assertIn("tears", anger_negative)
        self.assertIn("watery eyes", anger_negative)
        self.assertIn("smiling", anger_negative)
        self.assertNotIn("angry scowl", anger_negative)

        crying_negative = sheet_nodes._expression_refinement_negative_constraints("crying")
        self.assertNotIn("tears", crying_negative)
        self.assertIn("smiling", crying_negative)
        self.assertIn("angry scowl", crying_negative)

        smile_negative = sheet_nodes._expression_refinement_negative_constraints("smile")
        self.assertIn("tears", smile_negative)
        self.assertNotIn("smiling", smile_negative)

        anger_positive = sheet_nodes._expression_refinement_positive_constraints("anger")
        self.assertIn("dry eyes and dry cheeks", anger_positive)
        self.assertIn("unmistakably angry", anger_positive)
        crying_positive = sheet_nodes._expression_refinement_positive_constraints("crying")
        self.assertIn("wet eyes and visible tears", crying_positive)
        smile_positive = sheet_nodes._expression_refinement_positive_constraints("smile")
        self.assertIn("dry eyes and dry cheeks", smile_positive)

    def test_expression_face_region_mask_accepts_liveportrait_hwc_mask(self):
        face_mask = torch.zeros((16, 8, 3))
        face_mask[4:12, 2:6, 0] = 1.0
        resized = sheet_nodes._expression_face_region_mask(face_mask, 16, 8)
        self.assertIsNotNone(resized)
        self.assertEqual(tuple(resized.shape), (16, 8))
        self.assertEqual(float(resized.max()), 1.0)
        self.assertGreater(float(resized[8, 4]), 0.9)

    def test_expression_refinement_region_mask_preserves_non_crying_eyes(self):
        image = torch.zeros((1, 64, 64, 3))
        mask, mode = sheet_nodes._expression_refinement_region_mask(image, "anger")
        self.assertEqual(tuple(mask.shape), (1, 64, 64))
        self.assertEqual(mode, "lower_face_preserve_eyes")
        self.assertEqual(float(mask[0, 0, 0]), 0.0)
        self.assertEqual(float(mask[0, -1, 0]), 0.0)
        self.assertGreater(float(mask[0, 45, 32]), 0.9)
        self.assertEqual(float(mask[0, 55, 5]), 0.0)

        crying_mask, crying_mode = sheet_nodes._expression_refinement_region_mask(image, "crying")
        self.assertEqual(crying_mode, "face_region_detail_fallback")
        self.assertEqual(float(crying_mask.min()), 0.0)
        self.assertEqual(float(crying_mask.max()), 1.0)
        self.assertEqual(float(crying_mask[0, 0, 0]), 0.0)
        self.assertEqual(float(crying_mask[0, -1, -1]), 0.0)

    def test_expression_transfer_rejects_non_face_views_before_model_work(self):
        cells = [{"view": "eyes", "expression": "smile"}]
        with self.assertRaisesRegex(ValueError, "requires a view containing the whole face"):
            sheet_nodes._render_expression_transfer_sheet(None, None, None, cells, "", 512, 512, 0, 1, 1.0, "euler", "simple", "fixed")

    def test_expression_transfer_connected_reference_requires_image_batch(self):
        cells = [{"view": "face", "expression": "smile"}]
        with self.assertRaisesRegex(ValueError, "requires reference_images"):
            sheet_nodes._render_expression_transfer_sheet(
                None, None, None, cells, "", 512, 512, 0, 1, 1.0, "euler", "simple", "fixed",
                transfer_source="connected_reference",
            )

    def test_connected_reference_expression_transfer_does_not_require_diffusion_inputs(self):
        original = sheet_nodes._render_expression_transfer_sheet

        def fake_transfer(model, clip, vae, cells, *args, **kwargs):
            self.assertIsNone(model)
            self.assertIsNone(clip)
            self.assertIsNone(vae)
            count = len(cells)
            return torch.zeros((count, 16, 16, 3)), {"batch_render": True, "expression_render_mode": "transfer"}

        sheet_nodes._render_expression_transfer_sheet = fake_transfer
        try:
            result = sheet_nodes.CharacterDesignerExpressionSheetPlanner.execute(
                character_description="A test character",
                expression_set="custom",
                custom_expressions="smile",
                batch_expression_mode="transfer",
                transfer_source="connected_reference",
                reference_images=torch.zeros((1, 32, 32, 3)),
                captions=False,
            )
        finally:
            sheet_nodes._render_expression_transfer_sheet = original
        report = json.loads(result[-1])
        self.assertTrue(report["batch_render"])
        self.assertEqual(report["expression_render_mode"], "transfer")
        self.assertEqual(tuple(result[-2].shape), (1, 16, 16, 3))

    def test_captured_expression_preset_roundtrip_and_aliases(self):
        matrix = [[0.01 * index, 0.0, 0.0] for index in range(21)]
        recipe = expression_transfer.captured_photo_recipe(
            "My Smile",
            {"exp": matrix, "rot": [1.0, -2.0, 3.0]},
            include_head_pose=True,
        )
        encoded = json.dumps(recipe)
        parsed = expression_transfer.parse_captured_expression(encoded)
        self.assertEqual(parsed["format"], expression_transfer.CAPTURE_FORMAT)
        self.assertEqual(parsed["exp"][20][0], 0.2)
        self.assertEqual(parsed["rot"], [1.0, -2.0, 3.0])
        self.assertIn("my-smile", expression_transfer.captured_expression_aliases(parsed))
        self.assertTrue(expression_transfer.captured_expression_matches(parsed, "captured"))
        self.assertTrue(expression_transfer.captured_expression_matches(parsed, "My Smile"))
        self.assertFalse(expression_transfer.captured_expression_matches(parsed, "smile"))

    def test_captured_expression_validation_rejects_wrong_shape(self):
        recipe = {
            "format": expression_transfer.CAPTURE_FORMAT,
            "kind": "photo",
            "name": "bad",
            "exp": [[0.0, 0.0, 0.0]],
        }
        with self.assertRaisesRegex(ValueError, "21x3"):
            expression_transfer.parse_captured_expression(recipe)

    def test_expression_planner_accepts_captured_expression_keys(self):
        matrix = [[0.0, 0.0, 0.0] for _ in range(21)]
        recipe = expression_transfer.captured_photo_recipe("My Smile", {"exp": matrix, "rot": [0.0, 0.0, 0.0]})
        result = sheet_nodes.CharacterDesignerExpressionSheetPlanner.execute(
            character_description="A test character",
            expression_set="custom",
            custom_expressions="neutral,my smile",
            captured_expression_json=json.dumps(recipe),
            captions=False,
        )
        cells = json.loads(result[1])["cells"]
        self.assertEqual([cell["expression"] for cell in cells], ["neutral", "my-smile"])
        self.assertEqual(cells[1]["caption"], "My Smile")
        report = json.loads(result[-1])
        self.assertFalse(report["batch_render"])

    def test_expression_planner_requires_capture_json_for_captured_key(self):
        with self.assertRaisesRegex(ValueError, "requires captured_expression_json"):
            sheet_nodes.CharacterDesignerExpressionSheetPlanner.execute(
                character_description="A test character",
                expression_set="custom",
                custom_expressions="captured",
                captions=False,
            )

    def test_expression_capture_node_schema_exposes_preset_controls(self):
        schema = sheet_nodes.CharacterDesignerExpressionCapture.define_schema().kwargs
        names = [item[2][0] for item in schema["inputs"] if len(item) > 2 and item[2]]
        self.assertIn("images", names)
        self.assertIn("expression_name", names)
        self.assertIn("frame_index", names)
        self.assertIn("include_head_pose", names)
        self.assertIn("save_preset", names)
        preset_schema = sheet_nodes.CharacterDesignerExpressionPreset.define_schema().kwargs
        preset_names = [item[2][0] for item in preset_schema["inputs"] if len(item) > 2 and item[2]]
        self.assertIn("preset", preset_names)
        self.assertIn("preset_name", preset_names)

    def test_expression_transfer_refinement_validates_mode_even_without_diffusion(self):
        cells = [{"view": "face", "expression": "smile"}]
        with self.assertRaisesRegex(ValueError, "Unknown transfer_refine_mode"):
            sheet_nodes._render_expression_transfer_sheet(
                None, None, None, cells, "", 512, 512, 0, 1, 1.0, "euler", "simple", "fixed",
                reference_images=torch.zeros((1, 32, 32, 3)),
                transfer_source="connected_reference",
                transfer_refine_mode="sometimes",
            )


    def test_control_pack_expander_accepts_poser3d_control_contract(self):
        height, width = 4, 5
        image = torch.zeros((1, height, width, 3))
        pack = {
            "shaded_mesh": image,
            "openpose": image,
            "depth": image,
            "normal": image,
            "color_id": image,
            "object_masks": torch.zeros((1, height, width)),
            "alpha_mask": torch.zeros((1, height, width)),
            "keypoints": {"people": []},
            "manifest": {
                "schema": "poser3d-control-pack/v1",
                "width": width,
                "height": height,
                "object_count": 0,
                "people_count": 0,
                "passes": ["openpose"],
            },
        }
        result = control_companions.CharacterDesignerControlPackExpander.execute(pack)
        self.assertEqual(len(result), 9)
        self.assertIs(result[0], image)
        self.assertEqual(json.loads(result[7])["people"], [])
        self.assertEqual(json.loads(result[8])["schema"], "poser3d-control-pack/v1")

    def test_pose_control_batch_builder_concatenates_slots_in_numeric_order(self):
        def pack(value, height=8, width=6):
            return {
                "openpose": torch.full((1, height, width, 3), float(value)),
                "manifest": {
                    "schema": "character-designer-control-pack/v1",
                    "width": width,
                    "height": height,
                    "object_count": 1,
                    "people_count": 1,
                    "passes": ["openpose"],
                },
            }

        result = control_companions.CharacterDesignerPoseControlBatchBuilder.execute(
            control_packs={
                "control_pack10": pack(0.3),
                "control_pack2": pack(0.2),
                "control_pack0": pack(0.1),
            },
            pass_type="openpose",
        )
        batch = result[0]
        self.assertEqual(tuple(batch.shape), (3, 8, 6, 3))
        self.assertAlmostEqual(float(batch[0].mean()), 0.1, places=5)
        self.assertAlmostEqual(float(batch[1].mean()), 0.2, places=5)
        self.assertAlmostEqual(float(batch[2].mean()), 0.3, places=5)
        report = json.loads(result[1])
        self.assertEqual([item["slot"] for item in report["order"]], ["control_pack0", "control_pack2", "control_pack10"])
        self.assertEqual(result[2], 3)
        self.assertEqual((result[3], result[4]), (6, 8))

    def test_pose_control_batch_builder_rejects_mismatched_dimensions(self):
        def pack(height, width):
            return {
                "openpose": torch.zeros((1, height, width, 3)),
                "manifest": {"width": width, "height": height, "passes": ["openpose"]},
            }

        with self.assertRaisesRegex(ValueError, "aspect"):
            control_companions.CharacterDesignerPoseControlBatchBuilder.execute(
                control_packs={"control_pack0": pack(8, 6), "control_pack1": pack(9, 6)},
                pass_type="openpose",
            )

    def test_pose_control_batch_builder_accepts_color_id_derived_from_label_id_pass(self):
        pack = {
            "color_id": torch.full((1, 8, 6, 3), 0.4),
            "manifest": {"width": 6, "height": 8, "passes": ["label_id", "openpose"]},
        }
        result = control_companions.CharacterDesignerPoseControlBatchBuilder.execute(
            control_packs={"control_pack0": pack},
            pass_type="color_id",
        )
        self.assertEqual(tuple(result[0].shape), (1, 8, 6, 3))
        self.assertAlmostEqual(float(result[0].mean()), 0.4, places=5)

    def test_pose_control_batch_builder_rejects_uncaptured_fallback_pack(self):
        pack = {
            "openpose": torch.zeros((1, 8, 6, 3)),
            "manifest": {"width": 6, "height": 8, "available": False, "passes": []},
        }
        with self.assertRaisesRegex(ValueError, "no captured control passes"):
            control_companions.CharacterDesignerPoseControlBatchBuilder.execute(
                control_packs={"control_pack0": pack},
                pass_type="openpose",
            )

    def test_pose_control_mapping_and_resize_helpers(self):
        self.assertEqual(sheet_nodes._pose_control_index({"pose": "neutral"}, 7, "canonical_pose_order"), 0)
        self.assertEqual(sheet_nodes._pose_control_index({"pose": "neutral"}, 7, "repeat_first"), 0)
        self.assertEqual(sheet_nodes._pose_control_index({"pose": "neutral"}, 7, "cell_order"), 7)
        self.assertIn("aligned control map", sheet_nodes._pose_control_prompt_clause(1, "front"))
        self.assertIn("<ref_image_1>", sheet_nodes._pose_control_prompt_clause(1, "front"))
        self.assertIn("never use the control image to add a head or face", sheet_nodes._pose_control_prompt_clause(0, "feet"))
        combined = sheet_nodes._prompt_with_references("base prompt", 1, "front", 1)
        self.assertIn("Visual identity reference", combined)
        self.assertIn("Structural pose control reference", combined)
        resized = sheet_nodes._resize_pose_control_image(torch.zeros((1, 20, 10, 3)), 32, 32)
        self.assertEqual(tuple(resized.shape), (1, 32, 32, 3))

    def test_pose_reference_encoder_resolution_and_fit(self):
        class Tokenizer:
            pass

        class Krea2Tokenizer:
            def tokenize_with_weights(self, text, return_word_ids=False, images=[], llama_template=None):
                return {}

        class Clip:
            tokenizer = Tokenizer()

        class KreaClip:
            tokenizer = Krea2Tokenizer()

        self.assertEqual(sheet_nodes._resolve_pose_reference_encoder(Clip(), "auto"), "text_only")
        self.assertEqual(sheet_nodes._resolve_pose_reference_encoder(KreaClip(), "auto"), "krea2_edit")
        self.assertEqual(sheet_nodes._resolve_pose_reference_encoder(Clip(), "multimodal"), "multimodal")
        fitted = sheet_nodes._fit_image_area(torch.zeros((1, 1024, 768, 3)), 384 * 384)
        self.assertLessEqual(int(fitted.shape[1]) * int(fitted.shape[2]), 384 * 384 + 384)
        self.assertEqual(tuple(fitted.shape[0:1]) + tuple(fitted.shape[3:4]), (1, 3))

    def test_pose_control_schema_is_pose_planner_only_and_appended(self):
        pose_schema = sheet_nodes.CharacterDesignerPoseSheetPlanner.define_schema().kwargs
        expression_schema = sheet_nodes.CharacterDesignerExpressionSheetPlanner.define_schema().kwargs

        def names(schema):
            return [item[2][0] for item in schema["inputs"] if len(item) > 2 and item[2]]

        pose_names = names(pose_schema)
        expression_names = names(expression_schema)
        self.assertIn("pose_control_images", pose_names)
        self.assertIn("pose_control_net", pose_names)
        self.assertIn("pose_control_method", pose_names)
        self.assertIn("pose_control_map_mode", pose_names)
        self.assertLess(pose_names.index("batch_reference_end_percent"), pose_names.index("pose_control_method"))
        self.assertLess(pose_names.index("pose_control_method"), pose_names.index("pose_control_map_mode"))
        self.assertLess(pose_names.index("pose_control_map_mode"), pose_names.index("pose_control_strength"))
        self.assertNotIn("pose_control_map_mode", expression_names)
        control_schema = control_companions.CharacterDesignerPoseControlBatchBuilder.define_schema().kwargs
        self.assertEqual(control_schema["node_id"], "CharacterDesignerPoseControlBatchBuilder")

    def test_expression_transfer_widgets_append_after_existing_batch_widgets(self):
        expression_schema = sheet_nodes.CharacterDesignerExpressionSheetPlanner.define_schema().kwargs
        pose_schema = sheet_nodes.CharacterDesignerPoseSheetPlanner.define_schema().kwargs

        def names(schema):
            return [item[2][0] for item in schema["inputs"] if len(item) > 2 and item[2]]

        expression_names = names(expression_schema)
        pose_names = names(pose_schema)
        self.assertLess(expression_names.index("batch_reference_end_percent"), expression_names.index("batch_expression_mode"))
        self.assertLess(expression_names.index("batch_expression_mode"), expression_names.index("transfer_crop_factor"))
        self.assertLess(expression_names.index("transfer_style"), expression_names.index("transfer_refine_mode"))
        self.assertLess(expression_names.index("transfer_refine_mode"), expression_names.index("transfer_refine_denoise"))
        self.assertLess(expression_names.index("transfer_refine_denoise"), expression_names.index("captured_expression_json"))
        self.assertIn("transfer_source", expression_names)
        self.assertIn("transfer_strength", expression_names)
        self.assertNotIn("batch_expression_mode", pose_names)
        self.assertNotIn("transfer_crop_factor", pose_names)
        self.assertNotIn("captured_expression_json", pose_names)

    def test_poser_controlled_gui_workflow_is_clean_and_browser_compatible(self):
        repo = Path(__file__).resolve().parents[1]
        workflow = json.loads((repo / "workflows" / "CharacterDesigner_PoserControlledBatch_Krea2.json").read_text(encoding="utf-8"))
        self.assertEqual(set(workflow.get("extra", {})), {"ds"})
        self.assertEqual(len(workflow["nodes"]), 11)
        self.assertEqual(workflow["last_node_id"], max(node["id"] for node in workflow["nodes"]))
        self.assertEqual(workflow["last_link_id"], max(link[0] for link in workflow["links"]))
        self.assertEqual([link[0] for link in workflow["links"]], sorted(link[0] for link in workflow["links"]))
        for node in workflow["nodes"]:
            self.assertNotIn("widgets_values_named", node)
            self.assertNotIn("ue_properties", node.get("properties") or {})
            self.assertNotIn("extensions", node)
            self.assertNotIn("ndSuperSelectorEnabled", node)
            self.assertNotIn("ndPowerEnabled", node)
            self.assertTrue(node.get("title"))

        def bounds(node):
            x, y = node["pos"]
            width, height = node.get("size") or [0, 0]
            return x, y, x + width, y + height

        for index, first in enumerate(workflow["nodes"]):
            ax1, ay1, ax2, ay2 = bounds(first)
            for second in workflow["nodes"][index + 1:]:
                bx1, by1, bx2, by2 = bounds(second)
                overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
                self.assertEqual(overlap, 0, f"nodes {first['id']} and {second['id']} overlap")

        nodes = {node["type"]: node for node in workflow["nodes"] if node["type"] not in {"CharacterDesigner3DPoser", "SaveImage"}}
        self.assertEqual(nodes["UNETLoader"]["widgets_values"][0], "Krea 2\\krea2_turbo_fp8_scaled.safetensors")
        self.assertEqual(nodes["LoraLoaderModelOnly"]["widgets_values"][0], "Krea 2\\krea2_turbo_openpose_controlnet.safetensors")
        self.assertEqual(nodes["Krea2OstrisEditModelPatch"]["widgets_values"][0], True)
        planner = nodes["CharacterDesignerPoseSheetPlanner"]
        self.assertEqual(planner["widgets_values"][23:27], [1024, 1024, 912001, 10])
        self.assertEqual(planner["widgets_values"][33], "reference")
        self.assertEqual(planner["widgets_values"][38], "auto")
        self.assertEqual(planner["widgets_values"][39], "off")
        input_names = {entry.get("name") for node in workflow["nodes"] for entry in node.get("inputs") or []}
        self.assertIn("control_packs.control_pack0", input_names)
        self.assertIn("control_packs.control_pack1", input_names)
        self.assertIn("control_packs.control_pack2", input_names)

    def test_pose_control_zero_values_exact_counts_and_reference_reporting_regressions(self):
        repo = Path(__file__).resolve().parents[1]
        planner_js = (repo / "js" / "character_designer_sheet_planner.js").read_text(encoding="utf-8")
        self.assertNotIn('Number(widgetValue(node, "pose_control_strength", 1)) || 1', planner_js)
        self.assertNotIn('Number(widgetValue(node, "pose_control_end_percent", 1)) || 1', planner_js)
        self.assertIn('numericWidgetValue(node, "pose_control_strength", 1)', planner_js)
        self.assertIn('numericWidgetValue(node, "pose_control_end_percent", 1)', planner_js)

        sheet_src = inspect.getsource(sheet_nodes._render_cells_internally)
        module_src = (repo / "character_designer" / "sheet_nodes.py").read_text(encoding="utf-8")
        self.assertNotIn("def _clip_supports_image_tokens", module_src)
        self.assertIn("cache_key = (control_index, render_width, render_height)", sheet_src)
        self.assertIn("pose_control_count != len(cells)", sheet_src)
        self.assertIn("connect exactly one control image per cell or use repeat_first/canonical_pose_order", sheet_src)
        self.assertIn("structural_reference_used = True", sheet_src)
        self.assertIn('"reference_latents_used": bool(user_references or self_references or structural_reference_used)', sheet_src)
        self.assertIn('[_harmonize_frame_size(f, target_h, target_w, "fit_first") for f in ordered_frames]', module_src)
        self.assertNotIn('[_harmonize_frame_size(f, target_w, target_h, "fit_first") for f in ordered_frames]', module_src)
        self.assertIn("cell_indices: list[int] | None = None", module_src)
        self.assertIn("cell_indices=missing_indices", module_src)

    def test_opencv_runtime_dependency_is_declared(self):
        repo = Path(__file__).resolve().parents[1]
        dependency = "opencv-python-headless>=4.8,<6"
        self.assertIn(dependency, (repo / "requirements.txt").read_text(encoding="utf-8"))
        self.assertIn(dependency, (repo / "pyproject.toml").read_text(encoding="utf-8"))

    def test_liveportrait_weight_files_are_hash_pinned(self):
        engine = expression_transfer.FE
        self.assertIn("resolve/59f30f36d7b791929c25437df7461d5b0e0010b1/", engine.WEIGHT_URL)
        self.assertEqual(set(engine.WEIGHT_SHA256), set(engine.WEIGHTS))
        name = next(iter(engine.WEIGHT_SHA256))
        original = engine.WEIGHT_SHA256[name]
        with tempfile.TemporaryDirectory() as directory:
            weight_path = os.path.join(directory, "weight.safetensors")
            with open(weight_path, "wb") as handle:
                handle.write(b"pinned weight bytes")
            expected = hashlib.sha256(b"pinned weight bytes").hexdigest()
            engine.WEIGHT_SHA256[name] = expected
            try:
                engine._validate_weight_file(name, weight_path)
                with open(weight_path, "ab") as handle:
                    handle.write(b"corrupt")
                with self.assertRaisesRegex(RuntimeError, "sha256 mismatch"):
                    engine._validate_weight_file(name, weight_path)
            finally:
                engine.WEIGHT_SHA256[name] = original

    def test_planner_icons_do_not_depend_on_uncleared_bitmap_artwork(self):
        repo = Path(__file__).resolve().parents[1]
        frontend = (repo / "js" / "character_designer_sheet_planner.js").read_text(encoding="utf-8")
        self.assertIn("function personFigure", frontend)
        self.assertNotIn("mannequin-atlas", frontend)
        self.assertNotIn("face_right", frontend)
        self.assertFalse((repo / "js" / "assets").exists())

    def test_composer_preserves_zero_gap_padding_and_turnaround_columns(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            sheet_mode="view_sheet",
            view_set="core_4_views",
            layout="turnaround",
            columns=2,
            gap=0,
            padding=0,
            short_edge=512,
        )
        self.assertEqual(plan[5], 4)
        layout = json.loads(plan[2])
        self.assertEqual(layout["gap"], 0)
        self.assertEqual(layout["padding"], 0)
        composed = sheet_nodes.CharacterDesignerSheetComposer.execute(
            torch.rand(4, 32, 32, 3),
            cells_json=plan[1],
            layout_json=plan[2],
            columns=12,
            captions="hide",
        )
        out_layout = json.loads(composed[1])
        self.assertEqual(out_layout["gap"], 0)
        self.assertEqual(out_layout["padding"], 0)
        self.assertEqual(out_layout["columns"], 12)
        composer_schema = sheet_nodes.CharacterDesignerSheetComposer.define_schema().kwargs
        col_input = next(i for i in composer_schema["inputs"] if i[2][0] == "columns")
        self.assertEqual(col_input[3]["max"], 16)

    def test_sheet_layout_auto_contrast_and_caption_band_scaling(self):
        sheet_layout = importlib.import_module("h3studio_test.character_designer.sheetlib.sheet_layout")
        spec_1k = sheet_nodes.SheetLayoutSpec(short_edge=1536, captions=True, background="#ffffff")
        self.assertEqual(sheet_layout.caption_band_height(spec_1k), 22)
        spec_3k = sheet_nodes.SheetLayoutSpec(short_edge=3072, captions=True, background="#ffffff")
        self.assertEqual(sheet_layout.caption_band_height(spec_3k), 44)
        self.assertEqual(sheet_layout._caption_color((255, 255, 255)), (24, 26, 32))
        self.assertEqual(sheet_layout._caption_color((16, 16, 20)), (232, 232, 238))

        dense_cells = [sheet_nodes.SheetCell(id=f"c{index}") for index in range(64)]
        dense_layout = sheet_nodes.SheetLayoutSpec(
            layout="grid", short_edge=4096, aspect="1:1", columns=1, padding=24, gap=0, captions=True
        )
        canvas, rects = sheet_layout.layout_rects(dense_cells, dense_layout)
        band = sheet_layout.effective_caption_band(dense_cells, dense_layout, canvas)
        self.assertEqual(canvas, (4096, 4096))
        self.assertEqual(band, 31)
        self.assertEqual(rects[0][3], 32)
        self.assertLessEqual(rects[0][3] + band, 63)

        spanned_cell = sheet_nodes.SheetCell(id="span", place={"row": 0, "col": 0, "rowSpan": 16, "colSpan": 1})
        custom_layout = sheet_nodes.SheetLayoutSpec(
            layout="custom", short_edge=512, aspect="1:1", columns=1, padding=24, gap=0, captions=True
        )
        canvas, _ = sheet_layout.layout_rects([spanned_cell], custom_layout)
        self.assertGreater(sheet_layout.effective_caption_band([spanned_cell], custom_layout, canvas), 0)

        tiny_row_cells = [sheet_nodes.SheetCell(id=f"t{index}") for index in range(64)]
        tiny_row_layout = sheet_nodes.SheetLayoutSpec(
            layout="grid", short_edge=512, aspect="3:2", columns=5, padding=24, gap=0, captions=True
        )
        tiny_canvas, _ = sheet_layout.layout_rects(tiny_row_cells, tiny_row_layout)
        self.assertEqual(sheet_layout.effective_caption_band(tiny_row_cells, tiny_row_layout, tiny_canvas), 0)

    def test_scheduled_reference_latents_decouple_identity_and_pose_ranges(self):
        base_cond = [[torch.zeros(1, 1), {"pooled_output": "x"}]]
        id_ref = [torch.ones(1, 4, 2, 2)]
        pose_ref = torch.full((1, 4, 2, 2), 2.0)
        out = sheet_nodes._with_scheduled_reference_latents(
            base_cond,
            id_ref,
            identity_end_percent=0.35,
            pose_ref=pose_ref,
            pose_start_percent=0.2,
            pose_end_percent=0.8,
        )
        # Intervals: [0.0, 0.2] (id), [0.2, 0.35] (id+pose), [0.35, 0.8] (pose), [0.8, 1.0] (none)
        self.assertEqual(len(out), 4)
        self.assertEqual(len(out[0][1]["reference_latents"]), 1)
        self.assertEqual(len(out[1][1]["reference_latents"]), 2)
        self.assertEqual(len(out[2][1]["reference_latents"]), 1)
        self.assertAlmostEqual(float(out[2][1]["reference_latents"][0].mean()), 2.0)
        self.assertNotIn("reference_latents", out[3][1])

    def test_render_cells_internally_skips_redundant_neg_and_caches_cells(self):
        comfy_mod = types.ModuleType("comfy")
        mm_mod = types.ModuleType("comfy.model_management")
        mm_mod.throw_exception_if_processing_interrupted = lambda: None
        sample_mod = types.ModuleType("comfy.sample")
        sample_mod.fix_empty_latent_channels = lambda model, latent: latent
        sample_mod.prepare_noise = lambda latent, seed, batch_inds: torch.zeros_like(latent)
        sample_calls = []

        def fake_sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image, callback=None, **kwargs):
            sample_calls.append(kwargs.get("seed"))
            for step in range(steps):
                if callback:
                    callback(step, None, None, steps)
            return torch.full_like(latent_image, 0.5)

        sample_mod.sample = fake_sample
        utils_mod = types.ModuleType("comfy.utils")
        utils_mod.PROGRESS_BAR_ENABLED = False
        pbar_updates = []

        class FakePbar:
            def __init__(self, total):
                self.total = total

            def update(self, n):
                pbar_updates.append(n)

        utils_mod.ProgressBar = FakePbar
        lp_mod = types.ModuleType("latent_preview")
        lp_mod.prepare_callback = lambda model, steps: None

        comfy_mod.model_management = mm_mod
        comfy_mod.sample = sample_mod
        comfy_mod.utils = utils_mod
        prev_modules = {k: sys.modules.get(k) for k in ("comfy", "comfy.model_management", "comfy.sample", "comfy.utils", "latent_preview")}
        sys.modules.update({
            "comfy": comfy_mod,
            "comfy.model_management": mm_mod,
            "comfy.sample": sample_mod,
            "comfy.utils": utils_mod,
            "latent_preview": lp_mod,
        })

        encode_calls = []

        class FakeModel:
            def state_dict(self):
                return {"model.weight": torch.ones((2, 2))}

        class FakeClip:
            def tokenize(self, text, **kwargs):
                encode_calls.append(text)
                return text

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.zeros(1, 1), {"text": tokens}]]

            def state_dict(self):
                return {"clip.weight": torch.ones((2, 2)) * 2}

        class FakeVae:
            def encode(self, image):
                return torch.zeros((1, 4, 4, 4))

            def state_dict(self):
                return {"vae.weight": torch.ones((2, 2)) * 3}

            def decode(self, latent):
                return torch.full((1, 32, 32, 3), 0.5)

        cells = [
            {"id": "front-neutral-neutral", "view": "front", "pose": "neutral", "expression": "neutral", "prompt": "p0", "negative_prompt": "neg"},
            {"id": "front-a-pose-neutral", "view": "front", "pose": "a-pose", "expression": "neutral", "prompt": "p1", "negative_prompt": "neg"},
        ]
        orig_out_dir = sheet_nodes._output_directory
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sheet_nodes._output_directory = lambda: tmp
                # 3D reference image + save_cells
                ref_3d = torch.zeros((32, 32, 3))
                batch1, rep1 = sheet_nodes._render_cells_internally(
                    FakeModel(), FakeClip(), FakeVae(), cells, "neg", 32, 32, 10, 2, 1.0, "euler", "simple", "fixed",
                    reference_images=ref_3d, reference_mode="user", sheet_name="cache_test", batch_cache_mode="save_cells",
                )
                self.assertEqual(tuple(batch1.shape), (2, 32, 32, 3))
                self.assertEqual(rep1["rendered_cell_count"], 2)
                self.assertEqual(rep1["cached_cell_count"], 0)
                # Negative encoded only once for text_only despite 2 cells + user reference!
                self.assertEqual(encode_calls.count("neg"), 1)
                self.assertEqual(sum(pbar_updates), 4)

                # Resume: should skip both sampler calls
                sample_calls.clear()
                batch2, rep2 = sheet_nodes._render_cells_internally(
                    FakeModel(), FakeClip(), FakeVae(), cells, "neg", 32, 32, 10, 2, 1.0, "euler", "simple", "fixed",
                    reference_images=ref_3d, reference_mode="user", sheet_name="cache_test", batch_cache_mode="resume_and_save",
                )
                self.assertEqual(tuple(batch2.shape), (2, 32, 32, 3))
                self.assertEqual(rep2["cached_cell_count"], 2)
                self.assertEqual(rep2["rendered_cell_count"], 0)
                self.assertEqual(len(sample_calls), 0)

                changed_cells = [dict(cell, prompt=cell["prompt"] + " changed") for cell in cells]
                sample_calls.clear()
                batch3, rep3 = sheet_nodes._render_cells_internally(
                    FakeModel(), FakeClip(), FakeVae(), changed_cells, "neg", 32, 32, 10, 2, 1.0, "euler", "simple", "fixed",
                    reference_images=ref_3d, reference_mode="user", sheet_name="cache_test", batch_cache_mode="resume_and_save",
                )
                self.assertEqual(tuple(batch3.shape), (2, 32, 32, 3))
                self.assertEqual(rep3["cached_cell_count"], 0)
                self.assertEqual(rep3["rendered_cell_count"], 2)
                self.assertEqual(len(sample_calls), 2)

                sheet_nodes._render_cells_internally(
                    FakeModel(), FakeClip(), FakeVae(), cells, "neg", 32, 32, 10, 2, 1.0, "euler", "simple", "fixed",
                    reference_mode="first_cell", sheet_name="cache_first_cell_test", batch_cache_mode="save_cells",
                )
                sample_calls.clear()
                _batch_fc, rep_fc = sheet_nodes._render_cells_internally(
                    FakeModel(), FakeClip(), FakeVae(), cells, "neg", 32, 32, 10, 2, 1.0, "euler", "simple", "fixed",
                    reference_mode="first_cell", sheet_name="cache_first_cell_test", batch_cache_mode="resume_and_save",
                )
                self.assertEqual(rep_fc["cached_cell_count"], 2)
                changed_first = [dict(cells[0], prompt=cells[0]["prompt"] + " identity change"), cells[1]]
                sample_calls.clear()
                _batch_fc2, rep_fc2 = sheet_nodes._render_cells_internally(
                    FakeModel(), FakeClip(), FakeVae(), changed_first, "neg", 32, 32, 10, 2, 1.0, "euler", "simple", "fixed",
                    reference_mode="first_cell", sheet_name="cache_first_cell_test", batch_cache_mode="resume_and_save",
                )
                self.assertEqual(rep_fc2["cached_cell_count"], 0)
                self.assertEqual(rep_fc2["rendered_cell_count"], 2)
        finally:
            sheet_nodes._output_directory = orig_out_dir
            for k, v in prev_modules.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_expression_refinement_aspect_and_captured_constraints(self):
        rw, rh = sheet_nodes._aspect_preserving_refine_size(1024, 1024, 768, 1024, 8)
        self.assertEqual(rw, rh)
        self.assertEqual(rw % 8, 0)
        self.assertEqual(sheet_nodes._expression_refinement_negative_constraints("my-smile"), "")
        self.assertNotIn("smiling", sheet_nodes._expression_refinement_negative_constraints("embarrassed"))
        self.assertNotIn("smiling", sheet_nodes._expression_refinement_negative_constraints("pleasure"))
        self.assertIn("captured expression", sheet_nodes._expression_refinement_positive_constraints("my-smile"))
        img = torch.zeros((1, 32, 32, 3))
        _, mode_cap = sheet_nodes._expression_refinement_region_mask(img, "my-smile")
        _, mode_ahego = sheet_nodes._expression_refinement_region_mask(img, "ahego")
        self.assertEqual(mode_cap, "face_region_detail_fallback")
        self.assertEqual(mode_ahego, "face_region_detail_fallback")

    def test_expression_preset_not_idempotent_and_transfer_custom_expression(self):
        preset_schema = sheet_nodes.CharacterDesignerExpressionPreset.define_schema().kwargs
        self.assertTrue(preset_schema.get("not_idempotent"))
        transfer_schema = sheet_nodes.CharacterDesignerExpressionTransfer.define_schema().kwargs
        names = [item[2][0] for item in transfer_schema["inputs"] if len(item) > 2 and item[2]]
        self.assertEqual(names[-1], "custom_expression")

    def test_reference_privacy_blur_rgb_bgr_and_yunet_fallback(self):
        orig_load = sheet_nodes.load_detector
        orig_detect = sheet_nodes.detect_faces
        orig_yunet = sheet_nodes._detect_faces_yunet
        seen_bgr = []

        def fake_detect(arr, conf=0.25, detector=None):
            seen_bgr.append(arr[0, 0].tolist())
            return [(2, 2, 10, 10)]

        # RGB pixel [255, 0, 10] -> BGR pixel [10, 0, 255]
        rgb_img = torch.zeros((1, 16, 16, 3))
        rgb_img[0, :, :, 0] = 1.0
        rgb_img[0, :, :, 2] = 10.0 / 255.0
        try:
            sheet_nodes.load_detector = lambda: object()
            sheet_nodes.detect_faces = fake_detect
            out, rep_json, det, blur = sheet_nodes.CharacterDesignerReferencePrivacyBlur.execute(rgb_img)
            self.assertEqual(seen_bgr[0], [10, 0, 255])
            self.assertEqual(det, 1)
            self.assertEqual(blur, 1)
            self.assertEqual(json.loads(rep_json)["detector"], "yolo")

            # YuNet fallback when YOLO unavailable
            sheet_nodes.load_detector = lambda: None
            sheet_nodes._detect_faces_yunet = lambda arr, conf=0.25: ([(2, 2, 10, 10)], True)
            out_y, rep_y, det_y, blur_y = sheet_nodes.CharacterDesignerReferencePrivacyBlur.execute(rgb_img)
            self.assertEqual(json.loads(rep_y)["detector"], "yunet")
            self.assertEqual(det_y, 1)

            # Neither available -> strict=False passes through, strict=True raises
            sheet_nodes._detect_faces_yunet = lambda arr, conf=0.25: ([], False)
            out_p, rep_p, det_p, _ = sheet_nodes.CharacterDesignerReferencePrivacyBlur.execute(rgb_img, strict=False)
            self.assertEqual(json.loads(rep_p)["detector"], "none")
            self.assertEqual(det_p, 0)
            with self.assertRaisesRegex(ValueError, "YuNet fallback is unavailable"):
                sheet_nodes.CharacterDesignerReferencePrivacyBlur.execute(rgb_img, strict=True)
        finally:
            sheet_nodes.load_detector = orig_load
            sheet_nodes.detect_faces = orig_detect
            sheet_nodes._detect_faces_yunet = orig_yunet

    def test_mixed_size_assembler_loader_and_extractor_upgrades(self):
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            pose_set="custom",
            custom_poses="neutral,a-pose",
            layout="hero-left",
            columns=1,
            short_edge=512,
        )
        # cell_id lookup on PromptSelector
        sel = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], cell_index=0, cell_id="front-a-pose-neutral")
        self.assertEqual(sel[2], 1)
        with self.assertRaisesRegex(ValueError, "was not found"):
            sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], cell_index=0, cell_id="missing-cell")

        # Mixed-size Assembler
        hero = torch.ones((1, 48, 24, 3))
        small = torch.zeros((1, 24, 24, 3))
        for mode, expected_hw in (("pad_to_max", (48, 24)), ("fit_first", (48, 24)), ("stretch_to_first", (48, 24))):
            res = sheet_nodes.CharacterDesignerCellImageAssembler.execute(cell_01=hero, cell_02=small, size_mismatch_mode=mode)
            self.assertEqual(tuple(res[0].shape), (2, expected_hw[0], expected_hw[1], 3))

        # Mixed-size SavedCellBatchLoader
        orig_out_dir = sheet_nodes._output_directory
        with tempfile.TemporaryDirectory() as tmp:
            sheet_nodes._output_directory = lambda: tmp
            try:
                c0 = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 0)[4]
                c1 = sheet_nodes.CharacterDesignerCellPromptSelector.execute(plan[1], 1)[4]
                sheet_nodes.CharacterDesignerCellImageSaver.execute(hero, cell_json=c0)
                sheet_nodes.CharacterDesignerCellImageSaver.execute(small, cell_json=c1)
                loaded = sheet_nodes.CharacterDesignerSavedCellBatchLoader.execute(plan[1], size_mismatch_mode="pad_to_max")
                self.assertEqual(tuple(loaded[0].shape), (2, 48, 24, 3))
            finally:
                sheet_nodes._output_directory = orig_out_dir

        # SheetCellExtractor: scale_to_image, cell_id, non_uniform_mode on hero-left
        composed = sheet_nodes.CharacterDesignerSheetComposer.execute(
            res[0], cells_json=plan[1], layout_json=plan[2], captions="hide"
        )
        upscaled = torch.nn.functional.interpolate(composed[0].movedim(-1, 1), scale_factor=2.0, mode="bilinear", align_corners=False).movedim(1, -1)
        ext_id = sheet_nodes.CharacterDesignerSheetCellExtractor.execute(
            upscaled, layout_json=composed[1], cells_json=plan[1], mode="single_cell", cell_id="a-pose", scale_to_image=True
        )
        self.assertEqual(ext_id[1], 1)
        ext_all = sheet_nodes.CharacterDesignerSheetCellExtractor.execute(
            upscaled, layout_json=composed[1], cells_json=plan[1], mode="all_uniform_batch", scale_to_image=True, non_uniform_mode="pad_to_max"
        )
        self.assertEqual(ext_all[1], 2)

    def test_new_optional_inputs_are_appended_last(self):
        def names(cls):
            schema = cls.define_schema().kwargs
            return [item[2][0] for item in schema["inputs"] if len(item) > 2 and item[2]]

        pose_names = names(sheet_nodes.CharacterDesignerPoseSheetPlanner)
        self.assertEqual(pose_names[-2:], ["pose_reference_encoder", "batch_cache_mode"])
        expr_names = names(sheet_nodes.CharacterDesignerExpressionSheetPlanner)
        self.assertEqual(expr_names[-2:], ["captured_expression_json", "batch_cache_mode"])
        self.assertEqual(names(sheet_nodes.CharacterDesignerCellPromptSelector)[-1], "cell_id")
        self.assertEqual(names(sheet_nodes.CharacterDesignerCellImageAssembler)[-1], "size_mismatch_mode")
        self.assertEqual(names(sheet_nodes.CharacterDesignerSavedCellBatchLoader)[-1], "size_mismatch_mode")
        self.assertEqual(names(sheet_nodes.CharacterDesignerSheetCellExtractor)[-3:], ["cell_id", "scale_to_image", "non_uniform_mode"])

    def test_frontend_planner_fixes_present(self):
        repo = Path(__file__).resolve().parents[1]
        frontend = (repo / "js" / "character_designer_sheet_planner.js").read_text(encoding="utf-8")
        for needle in ("numericWidgetValue", "normalizeSelectionKeys", "batch_cache_mode", "cdsp-inspector", "prevGridScrolls"):
            self.assertIn(needle, frontend)

    def test_character_designer_routes_import_and_register_gracefully_without_server(self):
        server_mod = types.ModuleType("server")
        server_mod.PromptServer = type("PromptServer", (), {"instance": None})
        prev_server = sys.modules.get("server")
        sys.modules["server"] = server_mod
        try:
            routes_mod = importlib.import_module("h3studio_test.character_designer.routes")
            self.assertFalse(routes_mod.register())
        finally:
            if prev_server is None:
                sys.modules.pop("server", None)
            else:
                sys.modules["server"] = prev_server

    def test_vendored_yunet_model_is_present_and_unignored(self):
        repo = Path(__file__).resolve().parents[1]
        yunet_rel = "character_designer/expression_engine/yunet/face_detection_yunet_2023mar.onnx"
        self.assertTrue((repo / yunet_rel).is_file())
        gitignore = (repo / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(f"!{yunet_rel}", gitignore)

    def test_pose_estimator_geometry_and_live_yolo(self):
        import numpy as np
        from PIL import Image
        pose_mod = importlib.import_module("h3studio_test.character_designer.pose_estimator")
        front_kps = {
            "nose": [0.50, 0.20, 0.95],
            "left_eye": [0.52, 0.18, 0.90],
            "right_eye": [0.48, 0.18, 0.90],
            "left_shoulder": [0.60, 0.35, 0.95],
            "right_shoulder": [0.40, 0.35, 0.95],
            "left_hip": [0.57, 0.60, 0.90],
            "right_hip": [0.43, 0.60, 0.90],
        }
        g_front = pose_mod.analyze_pose_geometry(front_kps)
        self.assertEqual(g_front["facing"], "front")
        self.assertLess(abs(g_front["yaw_deg"]), 22.0)

        back_kps = {
            "nose": [0.50, 0.20, 0.05],
            "left_eye": [0.48, 0.18, 0.05],
            "right_eye": [0.52, 0.18, 0.05],
            "left_shoulder": [0.40, 0.35, 0.90],
            "right_shoulder": [0.60, 0.35, 0.90],
            "left_hip": [0.43, 0.60, 0.90],
            "right_hip": [0.57, 0.60, 0.90],
        }
        g_back = pose_mod.analyze_pose_geometry(back_kps)
        self.assertEqual(g_back["facing"], "back")

        if os.environ.get("H3_RUN_LIVE_POSE_ESTIMATOR") == "1" and pose_mod.find_pose_model_path() is not None:
            sample_path = Path(r"F:\Comfy-Desktop\ComfyUI-Shared\input\vespera_front.png")
            if sample_path.is_file():
                with Image.open(sample_path) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                res = pose_mod.estimate_pose_from_rgb(arr)
            else:
                res = pose_mod.estimate_pose_from_rgb(np.zeros((128, 128, 3), dtype=np.uint8))
            self.assertIn("found", res)
            self.assertIn("keypoints", res)

    def test_pose_estimator_rejects_images_over_pixel_budget_before_decode(self):
        import base64
        import io
        from PIL import Image
        pose_mod = importlib.import_module("h3studio_test.character_designer.pose_estimator")
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (255, 255, 255)).save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        old_limit = pose_mod.MAX_POSE_ESTIMATE_PIXELS
        pose_mod.MAX_POSE_ESTIMATE_PIXELS = 32
        try:
            with self.assertRaisesRegex(ValueError, "pose-estimation limit"):
                pose_mod.estimate_pose_from_base64(encoded)
        finally:
            pose_mod.MAX_POSE_ESTIMATE_PIXELS = old_limit

    def test_poser_sheet_pack_expands_through_batch_builder(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        comp_mod = importlib.import_module("h3studio_test.character_designer.control_companions")
        Poser = poser_mod.CharacterDesigner3DPoser
        Builder = comp_mod.CharacterDesignerPoseControlBatchBuilder

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (20, 40, 60)).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        node_id = "test-sheet-pack-node"
        Poser.store_node_state(node_id, b64, "", {"schema": "character-designer-scene/v1"}, None)
        Poser.store_sheet_pack(
            node_id,
            {
                "schema": "character-designer-sheet-pack/v1",
                "preset": "core_4",
                "frames": [
                    {"id": "front", "label": "Front", "angle_deg": 0, "passes": {"openpose": b64, "depth": b64}},
                    {"id": "left", "label": "3/4 Left", "angle_deg": -45, "passes": {"openpose": b64, "depth": b64}},
                    {"id": "side", "label": "Side", "angle_deg": -90, "passes": {"openpose": b64, "depth": b64}},
                    {"id": "back", "label": "Back", "angle_deg": 180, "passes": {"openpose": b64, "depth": b64}},
                ],
            },
        )
        Poser.hidden = type("Hidden", (), {"unique_id": node_id})()
        core = Poser.execute_core(False)
        self.assertIn("sheet_pack", core["control_pack"])
        self.assertEqual(core["control_pack"]["manifest"]["sheet_pack_count"], 4)

        out = Builder.execute(control_packs={"control_pack0": core["control_pack"]}, pass_type="openpose")
        batch_tensor, report_json, count, w, h = getattr(out, "args", out)
        self.assertEqual(tuple(batch_tensor.shape), (4, 64, 64, 3))
        self.assertEqual(count, 4)

        live_small = {
            "manifest": {"passes": ["openpose"], "width": 32, "height": 32},
            "openpose": torch.zeros((1, 32, 32, 3), dtype=torch.float32),
        }
        mixed_out = Builder.execute(control_packs={"control_pack0": core["control_pack"], "control_pack1": live_small}, pass_type="openpose")
        mixed_batch, mixed_report_json, mixed_count, mixed_w, mixed_h = getattr(mixed_out, "args", mixed_out)
        self.assertEqual(mixed_count, 5)
        self.assertEqual(tuple(mixed_batch.shape), (5, 64, 64, 3))
        self.assertEqual((mixed_w, mixed_h), (64, 64))
        mixed_report = json.loads(mixed_report_json)
        live_report = mixed_report["order"][-1]
        self.assertEqual((live_report["width"], live_report["height"]), (64, 64))
        self.assertEqual((live_report["source_width"], live_report["source_height"]), (32, 32))

        decoded_native = Poser.decode_sheet_pack(
            {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": b64}}]},
            False,
            128,
            32,
        )
        self.assertEqual((decoded_native["width"], decoded_native["height"]), (64, 64))
        self.assertEqual(tuple(decoded_native["passes"]["openpose"].shape), (1, 64, 64, 3))

        label_img = Image.new("RGB", (64, 64), (1, 0, 0))
        label_buf = io.BytesIO()
        label_img.save(label_buf, format="PNG")
        label_b64 = "data:image/png;base64," + base64.b64encode(label_buf.getvalue()).decode("ascii")
        decoded_color = Poser.decode_sheet_pack(
            {
                "schema": "character-designer-sheet-pack/v1",
                "objects": [{"label": 1, "name": "figure", "color": "#ff0000"}],
                "frames": [{"id": "front", "passes": {"label_id": label_b64}}],
            },
            False,
            64,
            64,
        )
        self.assertIn("color_id", decoded_color["passes"])
        color_out = Builder.execute(control_packs={"control_pack0": {"manifest": {}, "sheet_pack": decoded_color}}, pass_type="color_id")
        color_batch, _, color_count, _, _ = getattr(color_out, "args", color_out)
        self.assertEqual(color_count, 1)
        self.assertGreater(float(color_batch[0, 0, 0, 0]), 0.99)

        recapture_id = "test-rejected-recapture-preserves-pack"
        with Poser._state_lock:
            Poser.sheet_packs.clear()
            Poser.latest_sheet_pack = {}
        original_pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": b64}}]}
        stored, accepted, _ = Poser.try_store_sheet_pack(recapture_id, original_pack, 10**9)
        self.assertTrue(accepted)
        current_cache_bytes = Poser.cache_bytes()
        bigger_pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": b64, "depth": b64, "normal": b64, "shaded_mesh": b64}}]}
        _, accepted_replacement, reason = Poser.try_store_sheet_pack(recapture_id, bigger_pack, current_cache_bytes)
        self.assertFalse(accepted_replacement)
        self.assertEqual(reason, "memory_limit")
        with Poser._state_lock:
            self.assertEqual(list(Poser.sheet_packs[recapture_id]["frames"][0]["passes"].keys()), ["openpose"])
        Poser.clear_sheet_pack(recapture_id)

        pack_only_id = "test-sheet-pack-status-node"
        Poser.store_sheet_pack(
            pack_only_id,
            {"schema": "character-designer-sheet-pack/v1", "preset": "one", "frames": [{"id": "front", "passes": {"openpose": b64}}]},
        )
        status = Poser.describe_node_state(pack_only_id)
        self.assertFalse(status["has_pose"])
        self.assertEqual(status["sheet_pack_frames"], 1)
        cache_with_orphan_pack = Poser.cache_bytes()
        Poser.clear_sheet_pack(pack_only_id)
        self.assertGreater(cache_with_orphan_pack, Poser.cache_bytes())
        Poser.store_sheet_pack(
            pack_only_id,
            {"schema": "character-designer-sheet-pack/v1", "preset": "one", "frames": [{"id": "front", "passes": {"openpose": b64}}]},
        )
        self.assertEqual((w, h), (64, 64))
        report = json.loads(report_json)
        self.assertEqual([item["frame_id"] for item in report["order"]], ["front", "left", "side", "back"])
        Poser.clear_sheet_pack(node_id)
        Poser.clear_sheet_pack(pack_only_id)

    def test_sheet_pack_clear_rejects_stale_revision(self):
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        node_id = "test-clear-pack-revision-node"
        image = "data:image/png;base64," + ("A" * 128)
        pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": image}}]}
        try:
            Poser.store_sheet_pack(node_id, pack, revision=4)
            self.assertFalse(Poser.clear_sheet_pack(node_id, revision=3))
            with Poser._state_lock:
                self.assertIn(node_id, Poser.sheet_packs)
            self.assertTrue(Poser.clear_sheet_pack(node_id, revision=4))
            with Poser._state_lock:
                self.assertNotIn(node_id, Poser.sheet_packs)
        finally:
            with Poser._state_lock:
                Poser.sheet_packs.pop(node_id, None)
                Poser.control_modes.pop(node_id, None)
                Poser.state_revisions.pop(node_id, None)

    def test_node_owned_pose_does_not_borrow_fallback_control_state(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (20, 40, 60)).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        node_id = "test-node-owned-state-separation"
        fallback_bundle = {
            "schema": "character-designer-control-pack/v1",
            "width": 16,
            "height": 16,
            "objects": [],
            "keypoints": {"people": []},
            "passes": {"openpose": b64},
        }
        try:
            Poser.store_latest_state(b64, "", {"schema": "character-designer-scene/v1", "objects": [{"name": "fallback"}]}, fallback_bundle, None, "single_pose")
            Poser.store_node_state(node_id, b64, "", {}, None, {}, "single_pose")
            Poser.hidden = type("Hidden", (), {"unique_id": node_id})()
            core = Poser.execute_core(False)
            scene = json.loads(core["scene_json"])
            self.assertNotIn({"name": "fallback"}, scene.get("objects") or [])
            self.assertEqual(core["control_pack"]["manifest"].get("object_count"), 0)
            self.assertFalse(core["control_pack"]["manifest"].get("available"))
        finally:
            with Poser._state_lock:
                Poser.poses.pop(node_id, None)
                Poser.scene_metadata.pop(node_id, None)
                Poser.control_bundles.pop(node_id, None)
                Poser.sheet_packs.pop(node_id, None)
                Poser.control_modes.pop(node_id, None)
                Poser.latest_pose_b64 = ""
                Poser.latest_bg_b64 = ""
                Poser.latest_scene_metadata = {}
                Poser.latest_control_bundle = {}
                Poser.latest_sheet_pack = {}
                Poser.latest_control_mode = "single_pose"

    def test_sheet_pack_rejects_frames_without_shared_complete_pass(self):
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        image = "data:image/png;base64," + ("A" * 128)
        mixed_pack = {
            "schema": "character-designer-sheet-pack/v1",
            "frames": [
                {"id": "front", "passes": {"depth": image}},
                {"id": "back", "passes": {"normal": image}},
            ],
        }
        self.assertEqual(Poser.normalize_sheet_pack(mixed_pack), {})
        missing_middle_frame = {
            "schema": "character-designer-sheet-pack/v1",
            "frames": [
                {"id": "front", "passes": {"openpose": image}},
                {"id": "side", "passes": {}},
                {"id": "back", "passes": {"openpose": image}},
            ],
        }
        self.assertEqual(Poser.normalize_sheet_pack(missing_middle_frame), {})
        valid_pack = {
            "schema": "character-designer-sheet-pack/v1",
            "frames": [
                {"id": "front", "passes": {"openpose": image, "depth": image}},
                {"id": "back", "passes": {"openpose": image}},
            ],
        }
        normalized = Poser.normalize_sheet_pack(valid_pack)
        self.assertEqual(len(normalized["frames"]), 2)
        self.assertEqual(set(normalized["frames"][1]["passes"]), {"openpose"})
        self.assertEqual(normalized["complete_passes"], ["openpose"])

    def test_sheet_pack_color_ids_use_stable_union_palette(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        def label_png(label):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), (label, 0, 0)).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        decoded = Poser.decode_sheet_pack({"schema": "character-designer-sheet-pack/v1", "frames": [
            {"id": "one", "passes": {"label_id": label_png(1)}},
            {"id": "two", "passes": {"label_id": label_png(2)}},
        ]}, False, 8, 8)
        first = decoded["passes"]["color_id"][0, 0, 0].tolist()
        second = decoded["passes"]["color_id"][1, 0, 0].tolist()
        self.assertEqual([round(v * 255) for v in first], list(Poser.fallback_palette(0)))
        self.assertEqual([round(v * 255) for v in second], list(Poser.fallback_palette(1)))

    def test_node_sheet_pack_mode_does_not_use_fallback_pack_availability(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (20, 40, 60)).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        node_id = "test-node-pack-availability-separation"
        pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": b64}}]}
        try:
            Poser.store_sheet_pack("", pack, revision=1)
            Poser.store_node_state(node_id, b64, "", {}, None, "sheet_pack", revision=2)
            with Poser._state_lock:
                self.assertEqual(Poser.control_modes[node_id], "single_pose")
        finally:
            with Poser._state_lock:
                Poser.latest_sheet_pack = {}
                Poser.latest_control_mode = "single_pose"
                Poser.poses.pop(node_id, None)
                Poser.scene_metadata.pop(node_id, None)
                Poser.control_bundles.pop(node_id, None)
                Poser.sheet_packs.pop(node_id, None)
                Poser.control_modes.pop(node_id, None)
                Poser.state_revisions.pop("", None)
                Poser.state_revisions.pop(node_id, None)

    def test_sheet_pack_decode_skips_incomplete_passes(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (20, 40, 60)).save(buf, format="PNG")
        image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        pack = {"schema": "character-designer-sheet-pack/v1", "frames": [
            {"id": "front", "passes": {"openpose": image, "depth": image}},
            {"id": "back", "passes": {"openpose": image}},
        ]}
        decoded_names = []
        original_decode_pil = Poser.decode_pil
        def tracking_decode(cls, encoded, *args, **kwargs):
            decoded_names.append(encoded)
            return original_decode_pil(encoded, *args, **kwargs)
        Poser.decode_pil = classmethod(tracking_decode)
        try:
            decoded = Poser.decode_sheet_pack(pack, False, 16, 16)
        finally:
            Poser.decode_pil = original_decode_pil
        self.assertIsNotNone(decoded)
        self.assertEqual(sorted(decoded["passes"]), ["openpose"])
        self.assertEqual(len(decoded_names), 2)

    def test_sheet_pack_memory_limit_reclaims_other_packs(self):
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        old_id = "test-memory-old-pack-node"
        new_id = "test-memory-new-pack-node"
        fake_image = "data:image/png;base64," + ("A" * 512)
        pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": fake_image}}]}
        try:
            Poser.store_node_state(old_id, "pose", "", {}, None, "single_pose")
            Poser.store_sheet_pack(old_id, pack)
            max_bytes = Poser.cache_bytes()
            _, accepted, reason = Poser.try_store_sheet_pack(new_id, pack, max_bytes)
            self.assertTrue(accepted)
            self.assertEqual(reason, "")
            with Poser._state_lock:
                self.assertNotIn(old_id, Poser.sheet_packs)
                self.assertEqual(Poser.control_modes.get(old_id), "single_pose")
                self.assertIn(new_id, Poser.sheet_packs)
        finally:
            Poser.clear_sheet_pack(old_id)
            Poser.clear_sheet_pack(new_id)
            with Poser._state_lock:
                Poser.poses.pop(old_id, None)
                Poser.poses.pop(new_id, None)
                Poser.scene_metadata.pop(old_id, None)
                Poser.scene_metadata.pop(new_id, None)
                Poser.control_bundles.pop(old_id, None)
                Poser.control_bundles.pop(new_id, None)
                Poser.control_modes.pop(old_id, None)
                Poser.control_modes.pop(new_id, None)

    def test_sheet_pack_rejection_rolls_back_reclaimed_packs(self):
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        old_id = "test-memory-rollback-old-node"
        new_id = "test-memory-rollback-new-node"
        small_image = "data:image/png;base64," + ("A" * 512)
        large_image = "data:image/png;base64," + ("B" * 1024)
        small_pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": small_image}}]}
        large_pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": large_image}}]}
        old_latest = None
        with Poser._state_lock:
            old_latest = (Poser.latest_pose_b64, Poser.latest_bg_b64, Poser.latest_scene_metadata, Poser.latest_control_bundle, Poser.latest_control_mode)
            Poser.latest_pose_b64 = "x" * 4096
            Poser.latest_bg_b64 = ""
            Poser.latest_scene_metadata = {}
            Poser.latest_control_bundle = {}
            Poser.latest_control_mode = "single_pose"
        try:
            Poser.store_sheet_pack(old_id, small_pack)
            max_bytes = Poser.cache_bytes()
            _, accepted, reason = Poser.try_store_sheet_pack(new_id, large_pack, max_bytes)
            self.assertFalse(accepted)
            self.assertEqual(reason, "memory_limit")
            with Poser._state_lock:
                self.assertIn(old_id, Poser.sheet_packs)
                self.assertEqual(Poser.control_modes.get(old_id), "sheet_pack")
        finally:
            Poser.clear_sheet_pack(old_id)
            Poser.clear_sheet_pack(new_id)
            with Poser._state_lock:
                Poser.poses.pop(old_id, None)
                Poser.poses.pop(new_id, None)
                Poser.scene_metadata.pop(old_id, None)
                Poser.scene_metadata.pop(new_id, None)
                Poser.control_bundles.pop(old_id, None)
                Poser.control_bundles.pop(new_id, None)
                Poser.control_modes.pop(old_id, None)
                Poser.control_modes.pop(new_id, None)
                if old_latest is not None:
                    (Poser.latest_pose_b64, Poser.latest_bg_b64, Poser.latest_scene_metadata, Poser.latest_control_bundle, Poser.latest_control_mode) = old_latest

    def test_sheet_pack_send_without_pack_is_downgraded(self):
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        node_id = "test-sheet-pack-downgrade-node"
        try:
            with Poser._state_lock:
                Poser.latest_sheet_pack = {}
                Poser.sheet_packs.pop(node_id, None)
            accepted = Poser.store_node_state(node_id, "pose", "", {}, None, "sheet_pack")
            self.assertTrue(accepted)
            self.assertEqual(Poser.current_control_mode(node_id), "single_pose")
        finally:
            with Poser._state_lock:
                Poser.poses.pop(node_id, None)
                Poser.scene_metadata.pop(node_id, None)
                Poser.control_bundles.pop(node_id, None)
                Poser.sheet_packs.pop(node_id, None)
                Poser.control_modes.pop(node_id, None)

    def test_sheet_pack_recapture_becomes_newest_eviction_candidate(self):
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        Poser = poser_mod.CharacterDesigner3DPoser
        first_id = "test-sheet-pack-recency-first"
        second_id = "test-sheet-pack-recency-second"
        image = "data:image/png;base64," + ("A" * 256)
        pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "passes": {"openpose": image}}]}
        with Poser._state_lock:
            original_packs = dict(Poser.sheet_packs)
            original_modes = dict(Poser.control_modes)
            Poser.sheet_packs.clear()
            Poser.control_modes.clear()
        try:
            Poser.store_sheet_pack(first_id, pack)
            Poser.store_sheet_pack(second_id, pack)
            Poser.store_sheet_pack(first_id, pack)
            with Poser._state_lock:
                self.assertEqual(list(Poser.sheet_packs.keys()), [second_id, first_id])
        finally:
            with Poser._state_lock:
                Poser.sheet_packs.clear()
                Poser.sheet_packs.update(original_packs)
                Poser.control_modes.clear()
                Poser.control_modes.update(original_modes)

    def test_expression_engine_offload_and_restore(self):
        eng_mod = importlib.import_module("h3studio_test.character_designer.expression_engine.engine")
        eng = eng_mod.Engine()

        class _FakeNet:
            def __init__(self):
                self.dev = torch.device("cpu")

            def to(self, d):
                self.dev = torch.device(d)
                return self

        class _FakeNets:
            def __init__(self):
                self.device = torch.device("cpu")
                self.m = {"a": _FakeNet(), "b": _FakeNet()}

            def to(self, device):
                if self.device == device:
                    return self
                for net in self.m.values():
                    net.to(device)
                self.device = device
                return self

        eng._nets = _FakeNets()
        eng._nets.to(torch.device("meta"))
        self.assertEqual(eng._nets.device, torch.device("meta"))
        eng.offload()
        self.assertEqual(eng._nets.device, torch.device("cpu"))
        self.assertIsNotNone(eng._nets)

    def test_poser3d_turntable_pack_expands_through_batch_builder(self):
        comp_mod = importlib.import_module("h3studio_test.character_designer.control_companions")
        Builder = comp_mod.CharacterDesignerPoseControlBatchBuilder
        t = torch.ones((3, 32, 32, 3), dtype=torch.float32) * 0.25
        fake_poser3d_pack = {
            "manifest": {"schema": "poser3d-control-pack/v1", "passes": ["openpose"]},
            "turntable_pack": {
                "schema": "poser3d-turntable-pack/v1",
                "preset": "custom",
                "frames": [
                    {"id": "v0", "label": "0", "angle_deg": 0},
                    {"id": "v1", "label": "90", "angle_deg": 90},
                    {"id": "v2", "label": "180", "angle_deg": 180},
                ],
                "passes": {"openpose": t},
            },
        }
        out = Builder.execute(control_packs={"control_pack0": fake_poser3d_pack}, pass_type="openpose")
        batch_tensor, report_json, count, w, h = getattr(out, "args", out)
        self.assertEqual(tuple(batch_tensor.shape), (3, 32, 32, 3))
        self.assertEqual(count, 3)
        self.assertEqual((w, h), (32, 32))
        self.assertEqual(len(json.loads(report_json)["order"]), 3)

    def test_sample_keypoint_depths_and_phase_b_frontend_presets(self):
        import numpy as np
        pose_mod = importlib.import_module("h3studio_test.character_designer.pose_estimator")
        depth = np.full((64, 64), 0.4, dtype=np.float32)
        depth[16:28, 28:36] = 0.75  # wrist closer to camera
        kps = {
            "left_hip": [0.45, 0.60, 0.9],
            "right_hip": [0.55, 0.60, 0.9],
            "right_wrist": [0.50, 0.35, 0.9],
        }
        z_map = pose_mod.sample_keypoint_depths(depth, kps)
        self.assertIn("right_wrist", z_map)
        self.assertGreater(z_map["right_wrist"], 0.2)

        repo = Path(__file__).resolve().parents[1]
        rig_src = (repo / "character_designer" / "frontend" / "skeletonRig.js").read_text(encoding="utf-8")
        self.assertIn("originalTransformsByModel", rig_src)
        self.assertIn("skinnedMesh.updateMatrixWorld(true);", rig_src)
        app_src = (repo / "character_designer" / "frontend" / "app.js").read_text(encoding="utf-8")
        planner_js = (repo / "js" / "character_designer_sheet_planner.js").read_text(encoding="utf-8")
        dyn_js = (repo / "js" / "h3_dynamic_ui.js").read_text(encoding="utf-8")

        for pose_name in ("A-Pose", "T-Pose", "Contrapposto", "Arms Crossed", "Hand Through Hair", "Lying"):
            self.assertIn(f'"{pose_name}"', rig_src)
        self.assertIn("projectionYawRad", rig_src)
        self.assertIn("shoulderSpanRatio = ls && rs ? (ls[0] - rs[0]) / torsoPx : 0", rig_src)
        self.assertIn("lateralWeight = Math.cos(projectionYawRad)", rig_src)
        self.assertIn("forwardWeight = Math.sin(projectionYawRad)", rig_src)
        self.assertIn("depthLateralWeight = -Math.sin(projectionYawRad)", rig_src)
        self.assertIn("depthForwardWeight = Math.cos(projectionYawRad)", rig_src)
        self.assertIn("endHasCameraDepth = Number.isFinite(kpZ[endKpName])", rig_src)
        self.assertIn("zLeft = isCameraDepth ? zWorld * depthLateralWeight : 0", rig_src)
        self.assertIn("zForward = isCameraDepth ? zWorld * depthForwardWeight : zWorld", rig_src)
        self.assertIn("ctx.left, dx * lateralWeight + zLeft", rig_src)
        self.assertIn("ctx.forward, dx * forwardWeight + zForward", rig_src)
        self.assertIn("poses_sheet_13", app_src)
        self.assertIn("hand-through-hair", app_src)
        self.assertIn("/CharacterDesigner/ClearSheetPack", app_src)
        self.assertIn("Pose pack capture requires the standard mannequin rig", app_src)
        self.assertNotIn("setInterval(", planner_js)
        self.assertIn("widget.hidden = true", dyn_js)

    def test_scheduled_reference_conditioning_reindexes_ref_image_per_slice(self):
        class _FakeClip:
            def tokenize(self, text, **kwargs):
                return text

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.zeros(1, 1), {"prompt": tokens}]]

        id_ref = [torch.ones((1, 16, 4, 4))]
        id_frame = [torch.zeros((1, 32, 32, 3))]
        pose_ref = torch.full((1, 16, 4, 4), 2.0)
        pose_frame = torch.ones((1, 32, 32, 3))

        out = sheet_nodes._encode_scheduled_reference_conditioning(
            _FakeClip(),
            "Base prompt",
            "front",
            id_ref,
            id_frame,
            identity_end_percent=0.35,
            pose_ref=pose_ref,
            pose_frame=pose_frame,
            pose_start_percent=0.0,
            pose_end_percent=1.0,
            reference_encoder="text_only",
            include_prompt_clauses=True,
        )
        self.assertEqual(len(out), 2)
        early_prompt = out[0][1]["prompt"]
        late_prompt = out[1][1]["prompt"]
        self.assertIn("Visual identity reference: <ref_image_0>", early_prompt)
        self.assertIn("Structural pose control reference: <ref_image_1>", early_prompt)
        self.assertNotIn("Visual identity reference", late_prompt)
        self.assertIn("Structural pose control reference: <ref_image_0>", late_prompt)
        self.assertEqual(len(out[0][1]["reference_latents"]), 2)
        self.assertEqual(len(out[1][1]["reference_latents"]), 1)

    def test_scheduled_reference_conditioning_releases_vision_and_latents_after_cutoffs(self):
        class _FakeClip:
            def tokenize(self, text, **kwargs):
                images = kwargs.get("images") or []
                return (text, len(images))

            def encode_from_tokens_scheduled(self, tokens):
                text, image_count = tokens
                return [[torch.full((1, 1), float(image_count)), {"prompt": text, "vision_image_count": image_count}]]

        id_ref = [torch.ones((1, 16, 4, 4))]
        id_frame = [torch.zeros((1, 32, 32, 3))]
        pose_ref = torch.full((1, 16, 4, 4), 2.0)
        pose_frame = torch.ones((1, 32, 32, 3))
        out = sheet_nodes._encode_scheduled_reference_conditioning(
            _FakeClip(),
            "Base prompt",
            "front",
            id_ref,
            id_frame,
            identity_end_percent=0.35,
            pose_ref=pose_ref,
            pose_frame=pose_frame,
            pose_start_percent=0.2,
            pose_end_percent=0.8,
            reference_encoder="multimodal",
            include_prompt_clauses=True,
        )
        self.assertEqual(len(out), 4)
        self.assertEqual(len(out[0][1]["reference_latents"]), 1)
        self.assertEqual(len(out[1][1]["reference_latents"]), 2)
        self.assertEqual(len(out[2][1]["reference_latents"]), 1)
        self.assertNotIn("reference_latents", out[3][1])
        self.assertEqual(out[3][1]["vision_image_count"], 0)
        self.assertEqual(out[3][1]["prompt"], "Base prompt")
        self.assertNotIn("Visual identity reference", out[3][1]["prompt"])
        self.assertNotIn("Structural pose control reference", out[3][1]["prompt"])

    def test_from_control_pose_set_and_view_sheet_strip_conflicting_neutral_text(self):
        fake_controls = torch.zeros((4, 64, 64, 3))
        plan_fc = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="Elf warrior",
            sheet_mode="pose_sheet",
            pose_set="from_control",
            custom_poses="Hands on Hips, Seated on bench, Kneeling, Arms Raised",
            view_set="front_only",
            pose_control_images=fake_controls,
            short_edge=512,
        )
        cells_fc = json.loads(plan_fc[1])["cells"]
        self.assertEqual(len(cells_fc), 4)
        self.assertEqual(cells_fc[1]["label"], "Seated on bench")
        self.assertIn("Seated on bench", cells_fc[1]["prompt"])
        self.assertNotIn("arms relaxed at the sides", cells_fc[1]["prompt"])
        self.assertNotIn("Seated on the floor", cells_fc[1]["prompt"])
        self.assertIn("Seated on bench as described by the connected 3D pose control reference", plan_fc[0])
        self.assertNotIn("arms relaxed at the sides", plan_fc[0])

        plan_vs = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="Elf warrior",
            sheet_mode="view_sheet",
            view_set="core_4_views",
            pose_control_images=fake_controls,
            short_edge=512,
        )
        cells_vs = json.loads(plan_vs[1])["cells"]
        self.assertEqual(len(cells_vs), 4)
        for cell in cells_vs:
            self.assertNotIn("arms relaxed at the sides", cell["prompt"])
            self.assertIn("connected 3D pose control reference", cell["prompt"])

        plan_portrait = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="Elf warrior",
            sheet_mode="view_sheet",
            view_set="custom",
            custom_views="portrait",
            pose_control_images=fake_controls,
            short_edge=512,
        )
        portrait_cell = json.loads(plan_portrait[1])["cells"][0]
        self.assertIn("connected 3D pose control reference", portrait_cell["prompt"])
        self.assertNotIn("arms relaxed at the sides", portrait_cell["prompt"])

        for disabled_kwargs in ({"pose_control_map_mode": "off"}, {"pose_control_strength": 0.0}):
            disabled_plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
                character_description="Elf warrior",
                sheet_mode="view_sheet",
                view_set="custom",
                custom_views="portrait",
                pose_control_images=fake_controls,
                short_edge=512,
                **disabled_kwargs,
            )
            disabled_cell = json.loads(disabled_plan[1])["cells"][0]
            self.assertNotIn("connected 3D pose control reference", disabled_cell["prompt"])

        inactive_fc = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="Elf warrior",
            sheet_mode="pose_sheet",
            pose_set="from_control",
            custom_poses="Hands on Hips, Seated on bench",
            view_set="front_only",
            pose_control_images=fake_controls,
            pose_control_method="off",
            short_edge=512,
        )
        inactive_cells = json.loads(inactive_fc[1])["cells"]
        self.assertEqual([cell["id"] for cell in inactive_cells], ["control-1", "control-2"])
        self.assertNotIn("connected 3D pose control reference", inactive_fc[0])

    def test_diffusion_component_cache_identity_and_cutoff_boundaries(self):
        class Component:
            def __init__(self, value):
                self.value = value

            def state_dict(self):
                return {"weight": torch.full((8, 8), self.value)}

        digest_a = sheet_nodes._diffusion_component_digest(Component(1.0))
        digest_b = sheet_nodes._diffusion_component_digest(Component(2.0))
        self.assertTrue(digest_a)
        self.assertNotEqual(digest_a, digest_b)

        clip_a = Component(1.0)
        clip_b = Component(1.0)
        clip_a.layer_idx = -1
        clip_b.layer_idx = -2
        self.assertNotEqual(
            sheet_nodes._diffusion_component_digest(clip_a),
            sheet_nodes._diffusion_component_digest(clip_b),
        )

        class Hooked(Component):
            current_hooks = object()

        self.assertIsNone(sheet_nodes._diffusion_component_digest(Hooked(1.0)))

        class Patcher:
            def __init__(self, strength):
                self.patches = {"lora": ("weight", strength)}

        class WrappedClip(Component):
            def __init__(self, strength):
                super().__init__(1.0)
                self.patcher = Patcher(strength)

        self.assertNotEqual(
            sheet_nodes._diffusion_component_digest(WrappedClip(0.5)),
            sheet_nodes._diffusion_component_digest(WrappedClip(0.75)),
        )
        digests, missing = sheet_nodes._diffusion_component_cache_settings(Component(1.0), Component(2.0), Component(3.0))
        self.assertEqual(missing, "")
        self.assertTrue(all(digests.values()))

        class RuntimePatcher:
            def __init__(self):
                self.model_options = {"load_device": torch.device("cpu"), "dtype": torch.float32}

        class RuntimeWrapped(Component):
            def __init__(self):
                super().__init__(1.0)
                self.patcher = RuntimePatcher()

        self.assertTrue(sheet_nodes._diffusion_component_digest(RuntimeWrapped()))

        class SamplingPatch(torch.nn.Module):
            def __init__(self, shift):
                super().__init__()
                self.shift = shift
                self.register_buffer("sigmas", torch.linspace(0.0, 1.0, 16))

        class ObjectPatched(Component):
            def __init__(self, shift):
                super().__init__(1.0)
                self.object_patches = {"model_sampling": SamplingPatch(shift)}

        object_digest_a = sheet_nodes._diffusion_component_digest(ObjectPatched(1.15))
        object_digest_b = sheet_nodes._diffusion_component_digest(ObjectPatched(2.0))
        self.assertTrue(object_digest_a)
        self.assertNotEqual(object_digest_a, object_digest_b)

        base_cond = [[torch.zeros(1, 1), {"pooled_output": "x"}]]
        conditioned = sheet_nodes._with_reference_latents(base_cond, [torch.ones(1, 4, 2, 2)], 0.35)
        self.assertEqual(conditioned[0][1]["end_percent"], 0.35)
        self.assertAlmostEqual(conditioned[1][1]["start_percent"], 0.35 + 1e-5)
        active = [item for item in conditioned if item[1]["start_percent"] <= 0.35 <= item[1]["end_percent"]]
        self.assertEqual(len(active), 1)

    def test_pose_estimator_geometry_is_aspect_invariant(self):
        pose_mod = importlib.import_module("h3studio_test.character_designer.pose_estimator")

        def scaled_keypoints(aspect):
            # Keep the same physical shoulder/torso distances while expressing them in
            # independently normalized x/y image coordinates for this canvas aspect.
            base = {
                "nose": (0.50, 0.20, 0.95),
                "left_eye": (0.51, 0.18, 0.90),
                "right_eye": (0.49, 0.18, 0.90),
                "left_shoulder": (0.55, 0.35, 0.95),
                "right_shoulder": (0.45, 0.35, 0.95),
                "left_hip": (0.53, 0.62, 0.90),
                "right_hip": (0.47, 0.62, 0.90),
            }
            return {
                name: [0.5 + (x - 0.5) / aspect, y, confidence]
                for name, (x, y, confidence) in base.items()
            }

        square = pose_mod.analyze_pose_geometry(scaled_keypoints(1.0), 500, 500)
        wide = pose_mod.analyze_pose_geometry(scaled_keypoints(2.0), 1000, 500)
        tall = pose_mod.analyze_pose_geometry(scaled_keypoints(0.5), 500, 1000)
        self.assertAlmostEqual(square["yaw_deg"], wide["yaw_deg"], places=4)
        self.assertAlmostEqual(square["yaw_deg"], tall["yaw_deg"], places=4)
        self.assertEqual(square["facing"], wide["facing"])
        self.assertEqual(square["facing"], tall["facing"])

    def test_explicit_single_pose_mode_overrides_retained_sheet_pack(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        comp_mod = importlib.import_module("h3studio_test.character_designer.control_companions")
        Poser = poser_mod.CharacterDesigner3DPoser
        Builder = comp_mod.CharacterDesignerPoseControlBatchBuilder

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (20, 40, 60)).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        node_id = "test-explicit-mode-node"
        Poser.store_sheet_pack(node_id, {"schema": "character-designer-sheet-pack/v1", "frames": [
            {"id": "front", "passes": {"openpose": b64}},
            {"id": "side", "passes": {"openpose": b64}},
        ]})
        Poser.store_node_state(node_id, b64, "", {"schema": "character-designer-scene/v1"}, None)
        Poser.hidden = type("Hidden", (), {"unique_id": node_id})()
        original_decode_sheet_pack = Poser.decode_sheet_pack
        def fail_decode_sheet_pack(cls, *args, **kwargs):
            raise AssertionError("inactive sheet pack should not be decoded")
        Poser.decode_sheet_pack = classmethod(fail_decode_sheet_pack)
        try:
            core = Poser.execute_core(False)
        finally:
            Poser.decode_sheet_pack = original_decode_sheet_pack
        self.assertEqual(core["control_pack"]["manifest"]["control_mode"], "single_pose")
        # Simulate the real captured single-pose pass metadata that a normal Send carries.
        core["control_pack"]["manifest"]["passes"] = ["openpose"]
        out = Builder.execute(control_packs={"control_pack0": core["control_pack"]}, pass_type="openpose")
        batch_tensor, _report_json, count, _w, _h = getattr(out, "args", out)
        self.assertEqual(count, 1)
        self.assertEqual(tuple(batch_tensor.shape), (1, 32, 32, 3))

    def test_sheet_pack_missing_pass_and_stale_revisions_fail_closed(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        comp_mod = importlib.import_module("h3studio_test.character_designer.control_companions")
        Poser = poser_mod.CharacterDesigner3DPoser
        Builder = comp_mod.CharacterDesignerPoseControlBatchBuilder

        pack = {
            "manifest": {"control_mode": "sheet_pack", "passes": ["openpose", "normal"]},
            "normal": torch.zeros((1, 16, 16, 3), dtype=torch.float32),
            "sheet_pack": {
                "frames": [{"id": "front"}],
                "passes": {"openpose": torch.zeros((2, 16, 16, 3), dtype=torch.float32)},
            },
        }
        with self.assertRaisesRegex(ValueError, "active sheet pack does not contain"):
            Builder.execute(control_packs={"control_pack0": pack}, pass_type="normal")
        incomplete_active = {
            "manifest": {"control_mode": "sheet_pack", "passes": ["normal"]},
            "normal": torch.zeros((1, 16, 16, 3), dtype=torch.float32),
        }
        with self.assertRaisesRegex(ValueError, "missing or incomplete"):
            Builder.execute(control_packs={"control_pack0": incomplete_active}, pass_type="normal")
        invalid_batch_active = {
            "manifest": {"control_mode": "sheet_pack", "passes": ["normal"]},
            "normal": torch.zeros((1, 16, 16, 3), dtype=torch.float32),
            "sheet_pack": {"frames": [{"id": "front"}], "passes": {"normal": torch.zeros((0, 16, 16, 3), dtype=torch.float32)}},
        }
        with self.assertRaisesRegex(ValueError, "not a non-empty IMAGE batch"):
            Builder.execute(control_packs={"control_pack0": invalid_batch_active}, pass_type="normal")
        modeless_invalid_batch = {
            "manifest": {"passes": ["normal"]},
            "normal": torch.zeros((1, 16, 16, 3), dtype=torch.float32),
            "sheet_pack": {"frames": [{"id": "front"}], "passes": {"normal": torch.zeros((0, 16, 16, 3), dtype=torch.float32)}},
        }
        with self.assertRaisesRegex(ValueError, "not a non-empty IMAGE batch"):
            Builder.execute(control_packs={"control_pack0": modeless_invalid_batch}, pass_type="normal")
        turntable_pack = {
            "manifest": {"control_mode": "turntable_pack", "passes": ["openpose"]},
            "turntable_pack": pack["sheet_pack"],
        }
        turntable_out = Builder.execute(control_packs={"control_pack0": turntable_pack}, pass_type="openpose")
        self.assertEqual(getattr(turntable_out, "args", turntable_out)[2], 2)
        pack["manifest"]["control_mode"] = "single_pose"
        out = Builder.execute(control_packs={"control_pack0": pack}, pass_type="normal")
        self.assertEqual(getattr(out, "args", out)[2], 1)

        node_id = "test-state-revision-node"
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (1, 2, 3)).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        with Poser._state_lock:
            Poser.state_revisions.pop(node_id, None)
            Poser.poses.pop(node_id, None)
            Poser.control_modes.pop(node_id, None)
        self.assertTrue(Poser.store_node_state(node_id, b64, "", {}, None, "single_pose", revision=5))
        self.assertEqual(Poser.current_state_revision(node_id), 5)
        self.assertFalse(Poser.store_node_state(node_id, b64, "", {}, None, "sheet_pack", revision=4))
        self.assertEqual(Poser.control_modes[node_id], "single_pose")
        raw_pack = {"schema": "character-designer-sheet-pack/v1", "frames": [{"id": "front", "pose_name": "Attention", "passes": {"openpose": b64}}]}
        _, accepted, reason = Poser.try_store_sheet_pack(node_id, raw_pack, 10**9, revision=4)
        self.assertFalse(accepted)
        self.assertEqual(reason, "stale")
        self.assertEqual(Poser.normalize_sheet_pack(raw_pack)["frames"][0]["pose_name"], "Attention")
        _, accepted, reason = Poser.try_store_sheet_pack(node_id, raw_pack, 1, revision=7)
        self.assertFalse(accepted)
        self.assertEqual(reason, "memory_limit")
        self.assertEqual(Poser.current_state_revision(node_id), 5)
        self.assertTrue(Poser.store_node_state(node_id, b64, "", {}, None, "single_pose", revision=6))
        with Poser._state_lock:
            Poser.state_revisions.pop(node_id, None)
            Poser.poses.pop(node_id, None)
            Poser.scene_metadata.pop(node_id, None)
            Poser.control_bundles.pop(node_id, None)
            Poser.sheet_packs.pop(node_id, None)
            Poser.control_modes.pop(node_id, None)

    def test_sheet_pack_decoded_memory_budget_and_pose_override_roundtrip(self):
        import base64
        import io
        from PIL import Image
        poser_mod = importlib.import_module("h3studio_test.character_designer.poser_node")
        spec_mod = importlib.import_module("h3studio_test.character_designer.sheetlib.sheet_spec")
        Poser = poser_mod.CharacterDesigner3DPoser

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (20, 40, 60)).save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        raw_pack = {"schema": "character-designer-sheet-pack/v1", "frames": [
            {"id": "one", "passes": {"openpose": b64}},
            {"id": "two", "passes": {"openpose": b64}},
        ]}
        old_limit = Poser.MAX_SHEET_PACK_DECODED_BYTES
        Poser.MAX_SHEET_PACK_DECODED_BYTES = 1024
        try:
            with self.assertRaisesRegex(ValueError, "decoded image data exceeds"):
                Poser.decode_sheet_pack(raw_pack, False, 64, 64)
        finally:
            Poser.MAX_SHEET_PACK_DECODED_BYTES = old_limit

        with self.assertRaisesRegex(ValueError, "pixel safety limit"):
            Poser.decode_pil(b64, max_pixels=1024)
        background = Poser.decode_pil(b64, max_pixels=4096, resize_to=(16, 16))
        self.assertEqual(background.size, (16, 16))

        indexed = Image.new("P", (64, 64))
        indexed.putpalette([channel for value in range(256) for channel in (value, value, value)])
        for y in range(64):
            for x in range(64):
                indexed.putpixel((x, y), (x * 4 + y) % 256)
        indexed_buf = io.BytesIO()
        indexed.save(indexed_buf, format="PNG")
        indexed_b64 = "data:image/png;base64," + base64.b64encode(indexed_buf.getvalue()).decode("ascii")
        resized_indexed = Poser.decode_pil(indexed_b64, max_pixels=4096, resize_to=(16, 16))
        self.assertEqual(resized_indexed.mode, "RGB")
        self.assertGreater(len({pixel[0] % 4 for pixel in resized_indexed.getdata()}), 1)

        decoded_named = Poser.decode_sheet_pack({"schema": "character-designer-sheet-pack/v1", "frames": [
            {"id": "one", "pose_name": "Attention", "passes": {"openpose": b64}},
        ]}, False, 64, 64)
        self.assertEqual(decoded_named["frames"][0]["pose_name"], "Attention")

        parsed = spec_mod.parse_sheet_spec({"cells": [{
            "id": "control-1",
            "pose": "neutral",
            "posePromptOverride": "Match the seated controlled pose.",
            "poseLabelOverride": "Captured seated pose",
        }]})
        serialized = parsed.to_dict()["cells"][0]
        self.assertEqual(serialized["posePromptOverride"], "Match the seated controlled pose.")
        self.assertEqual(serialized["poseLabelOverride"], "Captured seated pose")
        restored = spec_mod.parse_sheet_spec({"cells": [serialized]})
        self.assertEqual(restored.cells[0].pose_prompt_override, "Match the seated controlled pose.")
        self.assertEqual(restored.cells[0].pose_label_override, "Captured seated pose")

        custom = spec_mod.parse_sheet_spec({"cells": [{"id": "expr-1", "expression": "bright-smile-capture"}]})
        self.assertEqual(custom.cells[0].expression, "bright-smile-capture")
        custom_prompt = spec_mod.build_cell_prompt(custom, custom.cells[0])
        self.assertIn("Facial expression: Bright Smile Capture.", custom_prompt)
        self.assertNotIn("neutral, relaxed expression", custom_prompt.lower())

    def test_from_control_matrix_labels_repeat_per_view(self):
        out = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            sheet_mode="pose_view_matrix",
            pose_set="from_control",
            custom_poses="Seated;Arms Raised",
            view_set="custom",
            custom_views="front,back",
            pose_control_images=torch.zeros((4, 16, 16, 3), dtype=torch.float32),
        )
        cells = json.loads(out[1])["cells"]
        self.assertEqual([cell["id"] for cell in cells], ["control-1", "control-2", "control-3", "control-4"])
        self.assertEqual([cell["caption"] for cell in cells], ["Seated", "Arms Raised", "Seated", "Arms Raised"])

    def test_from_control_matrix_generated_labels_remain_unique(self):
        out = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            sheet_mode="pose_view_matrix",
            pose_set="from_control",
            custom_poses="",
            view_set="custom",
            custom_views="front,back",
            pose_control_method="off",
        )
        cells = json.loads(out[1])["cells"]
        self.assertEqual([cell["id"] for cell in cells], ["control-1", "control-2"])
        self.assertEqual([cell["caption"] for cell in cells], ["Control Pose 1", "Control Pose 2"])

    def test_from_control_labels_accept_semicolons(self):
        out = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="A test character",
            pose_set="from_control",
            custom_poses="Seated; Arms Raised",
            pose_control_images=torch.zeros((2, 16, 16, 3), dtype=torch.float32),
        )
        cells = json.loads(out[1])["cells"]
        self.assertEqual(len(cells), 2)
        self.assertEqual(cells[0]["caption"], "Seated")
        self.assertEqual(cells[1]["caption"], "Arms Raised")

    def test_frontend_hardening_regressions_present(self):
        repo = Path(__file__).resolve().parents[1]
        rig_src = (repo / "character_designer" / "frontend" / "skeletonRig.js").read_text(encoding="utf-8")
        app_src = (repo / "character_designer" / "frontend" / "app.js").read_text(encoding="utf-8")
        planner_js = (repo / "js" / "character_designer_sheet_planner.js").read_text(encoding="utf-8")
        designer_js = (repo / "js" / "character_designer.js").read_text(encoding="utf-8")
        engine_src = (repo / "character_designer" / "expression_engine" / "engine.py").read_text(encoding="utf-8")
        routes_src = (repo / "character_designer" / "routes.py").read_text(encoding="utf-8")

        self.assertIn("_ikReleaseActiveDrag", rig_src)
        self.assertIn("if (_ikReleaseActiveDrag) _ikReleaseActiveDrag();", rig_src)
        self.assertIn("Pose matching requires the standard mannequin rig", rig_src)
        self.assertIn("imageAspect", rig_src)
        self.assertIn("pt[0] * imageAspect", rig_src)
        self.assertIn("fitDistance", app_src)
        self.assertIn("camera.fov", app_src)
        self.assertIn("captureAspect", app_src)
        self.assertIn("projectedBoxDimensions", app_src)
        self.assertIn("fitDistance(projected.width, size.y, projected.depth)", app_src)
        self.assertIn('sendMemoryToNode("sheet_pack")', app_src)
        self.assertIn("control_mode: effectiveControlMode", app_src)
        self.assertIn("const effectiveControlMode = controlMode || activeControlMode", app_src)
        self.assertIn("controlModeTrackingSuspended", app_src)
        self.assertIn("sceneEditRevision += 1", app_src)
        self.assertIn("state_revision: sceneEditRevision", app_src)
        self.assertIn("state_revision: revision", app_src)
        self.assertIn("retryStale", app_src)
        self.assertIn("restoredRevision", app_src)
        self.assertIn("poseEstimateGeneration", app_src)
        self.assertIn("captureBaseRevision", app_src)
        self.assertIn("revisionChanged", app_src)
        self.assertIn("rootInsideMesh", rig_src)
        self.assertIn("_cdspHost", planner_js)
        self.assertIn("pose_name", app_src)
        self.assertIn("postSheetPack", app_src)
        self.assertIn("scheduleAutoSync", app_src)
        self.assertIn("restorePendingAutoSync", app_src)
        self.assertIn('out.control_mode === "single_pose"', app_src)
        self.assertIn('await sendMemoryToNode("single_pose")', app_src)
        self.assertIn('sceneEditRevision === sendRevision', app_src)
        self.assertIn('controls.clearDeltas?.()', app_src)
        self.assertIn('poseEstimateGeneration += 1;', app_src)
        self.assertIn('intersects[0].point', app_src)
        self.assertIn('-frame Sheet Pack', app_src)
        self.assertIn('state_revision: sceneEditRevision', app_src)
        self.assertIn("sceneEditRevision !== sendRevision", app_src)
        self.assertIn("scheduleAutoSync(0)", app_src)
        self.assertIn("projectionYawRad", rig_src)
        self.assertIn("VIEW_VARIANT_AXIS", planner_js)
        self.assertIn("id: \"control-1\"", planner_js)
        self.assertIn("poses ? 1 : 0", planner_js)
        self.assertIn("Control Pose ${index + 1}", planner_js)
        self.assertIn("preserveOrder", planner_js)
        self.assertIn("normalizeSelectionKeys(keys, config.items, Boolean(config.allowExtra), true)", planner_js)
        self.assertIn("activeControlMode = \"single_pose\"", app_src)
        self.assertIn("from_control", planner_js)
        self.assertIn("splitControlLabels", planner_js)
        self.assertIn("controlIndex += 1", planner_js)
        self.assertIn("fromControl ? `control-${controlIndex}`", planner_js)
        self.assertIn("roundHalfEven", planner_js)
        self.assertIn('el("button", `cdsp-cell', planner_js)
        self.assertIn('cell.setAttribute("aria-pressed"', planner_js)
        self.assertIn('host.addEventListener("focusout"', planner_js)
        self.assertIn("Date.now()", designer_js)
        self.assertIn("self.device = None", engine_src)
        self.assertIn("weight_orig", engine_src)
        self.assertIn('tempfile.mkstemp(prefix="last_loaded-"', routes_src)

    def test_h3_structured_sheet_prompt_uses_control_pose_overrides(self):
        fake_controls = torch.zeros((2, 64, 64, 3))
        plan = sheet_nodes.CharacterDesignerPoseSheetPlanner.execute(
            character_description="Elf warrior",
            sheet_mode="pose_sheet",
            pose_set="from_control",
            custom_poses="Seated on bench, Arms Raised",
            view_set="front_only",
            pose_control_images=fake_controls,
            prompt_style="h3_structured",
            short_edge=512,
        )
        self.assertIn("Seated on bench as described by the connected 3D pose control reference", plan[0])
        self.assertIn("Arms Raised as described by the connected 3D pose control reference", plan[0])
        self.assertNotIn("arms relaxed at the sides", plan[0])
        cells = json.loads(plan[1])["cells"]
        self.assertEqual([cell["id"] for cell in cells], ["control-1", "control-2"])
        self.assertEqual(cells[0]["caption"], "Seated on bench")


if __name__ == "__main__":
    unittest.main()
