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

    IO.Autogrow = Autogrow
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

    def test_reference_release_switches_vision_conditioning_to_text_only_after_cutoff(self):
        vision_tensor = torch.zeros(1, 1)
        text_tensor = torch.ones(1, 1)
        vision_cond = [[vision_tensor, {"pooled_output": "vision"}]]
        text_cond = [[text_tensor, {"pooled_output": "text"}]]
        refs = [torch.ones(1, 4, 2, 2)]
        conditioned = sheet_nodes._with_reference_latents(
            vision_cond,
            refs,
            0.35,
            "index_timestep_zero",
            post_release_conditioning=text_cond,
        )
        self.assertEqual(len(conditioned), 2)
        self.assertIs(conditioned[0][0], vision_tensor)
        self.assertIn("reference_latents", conditioned[0][1])
        self.assertEqual(conditioned[0][1]["end_percent"], 0.35)
        self.assertIs(conditioned[1][0], text_tensor)
        self.assertEqual(conditioned[1][1]["pooled_output"], "text")
        self.assertNotIn("reference_latents", conditioned[1][1])
        self.assertNotIn("reference_latents_method", conditioned[1][1])
        self.assertAlmostEqual(conditioned[1][1]["start_percent"], 0.35 + 1e-5)

    def test_structural_pose_references_count_toward_reference_latents_used_report(self):
        source = inspect.getsource(sheet_nodes._render_cells_internally)
        self.assertIn("structural_reference_used = False", source)
        self.assertIn("structural_reference_used = True", source)
        self.assertIn('"reference_latents_used": bool(user_references or self_references or structural_reference_used)', source)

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

    def test_expression_refinement_region_mask_preserves_non_crying_eyes(self):
        image = torch.zeros((1, 64, 64, 3))
        mask, mode = sheet_nodes._expression_refinement_region_mask(image, "anger")
        self.assertEqual(tuple(mask.shape), (1, 64, 64))
        self.assertEqual(mode, "lower_face_preserve_eyes")
        self.assertEqual(float(mask[0, 0, 0]), 0.0)
        self.assertEqual(float(mask[0, -1, 0]), 1.0)

        crying_mask, crying_mode = sheet_nodes._expression_refinement_region_mask(image, "crying")
        self.assertEqual(crying_mode, "full_face_crying")
        self.assertEqual(float(crying_mask.min()), 1.0)
        self.assertEqual(float(crying_mask.max()), 1.0)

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

        with self.assertRaisesRegex(ValueError, "dimensions"):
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
        sheet_nodes._validate_cell_order_pose_control_count(2, 2)
        with self.assertRaisesRegex(ValueError, "exactly one control image per cell"):
            sheet_nodes._validate_cell_order_pose_control_count(3, 2)
        with self.assertRaisesRegex(ValueError, "exactly one control image per cell"):
            sheet_nodes._validate_cell_order_pose_control_count(1, 2)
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
        input_names = {entry.get("name") for node in workflow["nodes"] for entry in node.get("inputs") or []}
        self.assertIn("control_packs.control_pack0", input_names)
        self.assertIn("control_packs.control_pack1", input_names)
        self.assertIn("control_packs.control_pack2", input_names)

    def test_pose_control_ui_preserves_zero_and_latent_cache_keys_by_dimensions(self):
        repo = Path(__file__).resolve().parents[1]
        planner_js = (repo / "js" / "character_designer_sheet_planner.js").read_text(encoding="utf-8")
        self.assertNotIn('Number(widgetValue(node, "pose_control_strength", 1)) || 1', planner_js)
        self.assertNotIn('Number(widgetValue(node, "pose_control_end_percent", 1)) || 1', planner_js)
        self.assertIn('finiteNumber(widgetValue(node, "pose_control_strength", 1), 1)', planner_js)
        self.assertIn('finiteNumber(widgetValue(node, "pose_control_end_percent", 1), 1)', planner_js)

        sheet_src = (repo / "character_designer" / "sheet_nodes.py").read_text(encoding="utf-8")
        self.assertIn("cache_key = (control_index, render_width, render_height)", sheet_src)
        self.assertIn('vision_reference_conditioning_active = bool(vl_reference_frames) and active_pose_reference_encoder != "text_only"', sheet_src)
        self.assertNotIn("def _clip_supports_image_tokens", sheet_src)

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


if __name__ == "__main__":
    unittest.main()
