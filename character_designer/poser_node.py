import base64
import json
import re
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from .control_companions import CharacterDesignerControlPackInfo, CharacterDesignerKeypointFormatter, CharacterDesignerMaskSelector, CharacterDesignerRegionComposer
from .sheet_nodes import CHARACTER_DESIGNER_SHEET_NODES


CONTROL_SCHEMA = "character-designer-control-pack/v1"
MAX_BASE64_CHARS = 100_000_000


class CharacterDesigner3DPoser(io.ComfyNode):
    """Outputs the pose render and aligned control planes pushed by the editor.

    Each node instance owns a slot in ``poses`` keyed by its graph node id,
    pushed over ``POST /CharacterDesigner``. Pushes without a node_id land in global
    fallback slots so headless/external clients still work. State lives in
    process memory and resets whenever ComfyUI restarts.
    """

    poses = {}
    scene_metadata = {}
    control_bundles = {}

    latest_pose_b64 = ""
    latest_bg_b64 = ""
    latest_scene_metadata = {}
    latest_control_bundle = {}

    MAX_POSE_CACHE_BYTES = 128 * 1024 * 1024

    @classmethod
    def control_bundle_bytes(cls, bundle):
        if not isinstance(bundle, dict):
            return 0
        passes = bundle.get("passes")
        if not isinstance(passes, dict):
            return 0
        return sum(len(value) for value in passes.values() if isinstance(value, str))

    @classmethod
    def cache_bytes(cls):
        total = 0
        for node_id, (pose, bg) in cls.poses.items():
            total += len(pose) + len(bg) + cls.control_bundle_bytes(cls.control_bundles.get(node_id))
        return total

    @classmethod
    def store_node_state(cls, node_id, pose_b64, bg_b64, scene_metadata, control_bundle=None):
        if node_id in cls.poses:
            cls.poses.pop(node_id, None)
            cls.scene_metadata.pop(node_id, None)
            cls.control_bundles.pop(node_id, None)
        cls.poses[node_id] = (pose_b64, bg_b64)
        cls.scene_metadata[node_id] = scene_metadata
        cls.control_bundles[node_id] = cls.normalize_control_bundle(control_bundle)

        while len(cls.poses) > 1 and cls.cache_bytes() > cls.MAX_POSE_CACHE_BYTES:
            oldest_id = next(iter(cls.poses))
            if oldest_id == node_id:
                break
            cls.poses.pop(oldest_id, None)
            cls.scene_metadata.pop(oldest_id, None)
            cls.control_bundles.pop(oldest_id, None)

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesigner3DPoser",
            display_name="Character Designer | 3D Poser",
            category="Character Designer/Pose",
            description="Pose a 3D scene and output aligned control planes for ControlNet, regional prompting, reference, and image-to-image workflows.",
            search_aliases=["3D Poser", "3D Pose", "Pose Editor", "Mannequin", "NodeRig", "OpenPose", "Depth", "Normal", "ControlNet", "Character Designer"],
            not_idempotent=True,
            inputs=[
                io.Boolean.Input(
                    "flip_horizontal",
                    default=False,
                    label_on="↔ Flipped",
                    label_off="Normal",
                    tooltip="Mirror all spatial image, mask, and keypoint outputs horizontally.",
                ),
            ],
            outputs=[
                io.Image.Output("pose_image", display_name="pose_image", tooltip="Full scene render as composed in the editor."),
                io.Image.Output("background_image", display_name="background_image", tooltip="Background plate only. A black frame matching the pose size when no background was pushed."),
                io.String.Output("scene_json", display_name="scene_json", tooltip="Versioned scene metadata: camera, objects, lighting, lens, rig transforms, and control-pass summary."),
                io.String.Output("prompt_hint", display_name="prompt_hint", tooltip="Prompt guidance generated from the current scene and camera."),
                io.Int.Output("width", display_name="width", tooltip="Rendered width in pixels."),
                io.Int.Output("height", display_name="height", tooltip="Rendered height in pixels."),
                io.Image.Output("shaded_mesh_image", display_name="shaded_mesh_image", tooltip="Clean shaded objects on black, without helpers, grid, floor, or background. Suitable for direct 3D-pose adapters."),
                io.Image.Output("openpose_image", display_name="openpose_image", tooltip="Exact model-projected OpenPose-style skeleton image; no pose detector is used."),
                io.Image.Output("depth_image", display_name="depth_image", tooltip="Camera-depth control image, near white and far black."),
                io.Image.Output("normal_image", display_name="normal_image", tooltip="Camera-space surface-normal control image."),
                io.Image.Output("color_id_image", display_name="color_id_image", tooltip="Flat instance-color object visualization generated from exact object labels."),
                io.Mask.Output("object_masks", display_name="object_masks", tooltip="Batch of binary object/body masks in control_pack_json object order."),
                io.Mask.Output("alpha_mask", display_name="alpha_mask", tooltip="Combined foreground silhouette mask."),
                io.String.Output("pose_keypoints_json", display_name="pose_keypoints_json", tooltip="OpenPose-compatible keypoint JSON with exact projected model joints."),
                io.String.Output("control_pack_json", display_name="control_pack_json", tooltip="Binary-free control-pack manifest: object order, labels, dimensions, depth range, pass availability, and recommended use."),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, flip_horizontal: bool = False) -> io.NodeOutput:
        node_id = str(getattr(cls.hidden, "unique_id", "") or "")
        pose_b64, bg_b64 = cls.poses.get(node_id, (cls.latest_pose_b64, cls.latest_bg_b64))
        if not pose_b64:
            raise RuntimeError(
                "Character Designer 3D Poser has no pose to output — open the editor inside "
                "the node and click 'Send to node' (or POST /CharacterDesigner) before queueing."
            )
        pose_tensor = cls.decode_image(pose_b64, flip_horizontal)
        if bg_b64:
            bg_tensor = cls.decode_image(bg_b64, flip_horizontal)
        else:
            h, w = pose_tensor.shape[1], pose_tensor.shape[2]
            bg_tensor = torch.zeros((1, h, w, 3), dtype=torch.float32)

        metadata = cls.scene_metadata.get(node_id)
        if not isinstance(metadata, dict) or not metadata:
            metadata = cls.latest_scene_metadata
        if not isinstance(metadata, dict):
            metadata = {}
        metadata = dict(metadata)
        metadata.setdefault("schema", "character-designer-scene/v1")
        metadata.setdefault("node_id", node_id)

        render = metadata.get("render")
        if not isinstance(render, dict):
            render = {}
        else:
            render = dict(render)
        metadata["render"] = render

        actual_height, actual_width = int(pose_tensor.shape[1]), int(pose_tensor.shape[2])
        width = cls.positive_int(render.get("width"), actual_width)
        height = cls.positive_int(render.get("height"), actual_height)
        render["width"] = width
        render["height"] = height

        bundle = cls.control_bundles.get(node_id)
        if not isinstance(bundle, dict) or not bundle:
            bundle = cls.latest_control_bundle
        control = cls.decode_control_bundle(bundle, flip_horizontal, actual_width, actual_height)
        metadata["control_pack"] = control["manifest"]

        prompt_hint = metadata.get("prompt_hint")
        if not isinstance(prompt_hint, str) or not prompt_hint.strip():
            prompt_hint = cls.build_prompt_hint(metadata)
        metadata["prompt_hint"] = prompt_hint
        scene_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        control_pack_json = json.dumps(control["manifest"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        pose_keypoints_json = json.dumps(control["keypoints"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))

        return io.NodeOutput(
            pose_tensor,
            bg_tensor,
            scene_json,
            prompt_hint,
            width,
            height,
            control["shaded_mesh"],
            control["openpose"],
            control["depth"],
            control["normal"],
            control["color_id"],
            control["object_masks"],
            control["alpha_mask"],
            pose_keypoints_json,
            control_pack_json,
        )

    @classmethod
    def fingerprint_inputs(cls, flip_horizontal: bool = False):
        return float("NaN")

    @staticmethod
    def positive_int(value, fallback):
        try:
            number = int(value)
        except (TypeError, ValueError):
            return int(fallback)
        return number if number > 0 else int(fallback)

    @staticmethod
    def normalize_scene_metadata(scene):
        if isinstance(scene, dict):
            return scene
        if isinstance(scene, str) and scene.strip():
            try:
                parsed = json.loads(scene)
            except json.JSONDecodeError:
                return {"schema": "character-designer-scene/v1", "raw_scene": scene}
            return parsed if isinstance(parsed, dict) else {"schema": "character-designer-scene/v1", "scene_value": parsed}
        return {}

    @staticmethod
    def normalize_control_bundle(bundle):
        if not isinstance(bundle, dict):
            return {}
        if bundle.get("schema") != CONTROL_SCHEMA:
            return {}
        passes = bundle.get("passes")
        if not isinstance(passes, dict):
            return {}
        clean_passes = {key: value for key, value in passes.items() if isinstance(value, str) and value.startswith("data:image/")}
        if not clean_passes:
            return {}
        clean = dict(bundle)
        clean["passes"] = clean_passes
        clean["objects"] = bundle.get("objects") if isinstance(bundle.get("objects"), list) else []
        clean["keypoints"] = bundle.get("keypoints") if isinstance(bundle.get("keypoints"), dict) else {"people": []}
        return clean

    @staticmethod
    def build_prompt_hint(metadata):
        objects = metadata.get("objects") if isinstance(metadata.get("objects"), list) else []
        parts = [
            "Preserve the exact body pose, body orientation, viewpoint, perspective, framing, scale, grounding, object placement, and occlusions from the visual control references.",
        ]
        if len(objects) > 1:
            parts.append("Keep the posed figure in the same spatial relationship to the other scene objects.")
        return chr(10).join(parts)

    @staticmethod
    def strip_image_prefix(b64_str):
        return re.sub('^data:image/.+;base64,', '', b64_str or "")

    @classmethod
    def decode_pil(cls, b64_str, flip=False):
        if not isinstance(b64_str, str) or not b64_str:
            raise ValueError("missing image data")
        if len(b64_str) > MAX_BASE64_CHARS:
            raise ValueError("image payload exceeds the 100 million character safety limit")
        image_data = base64.b64decode(cls.strip_image_prefix(b64_str), validate=True)
        with Image.open(BytesIO(image_data)) as source:
            img = source.convert("RGB").copy()
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return img

    @classmethod
    def decode_image(cls, b64_str, flip=False):
        img = cls.decode_pil(b64_str, flip)
        image_np = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(image_np)[None,]

    @staticmethod
    def black_image(width, height):
        return torch.zeros((1, height, width, 3), dtype=torch.float32)

    @staticmethod
    def parse_hex_color(value, fallback):
        if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            return fallback
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))

    @staticmethod
    def fallback_palette(index):
        hue = (index * 137.508) % 360
        import colorsys
        r, g, b = colorsys.hls_to_rgb(hue / 360.0, 0.56, 0.82)
        return tuple(int(round(channel * 255)) for channel in (r, g, b))

    @classmethod
    def flip_keypoint_frame(cls, frame, width):
        if not isinstance(frame, dict):
            return frame
        flipped = json.loads(json.dumps(frame))
        width_minus_one = max(0, int(width) - 1)

        def flip_flat(values):
            if not isinstance(values, list):
                return values
            result = list(values)
            for index in range(0, len(result) - 2, 3):
                if isinstance(result[index], (int, float)) and result[index + 2] != 0:
                    result[index] = width_minus_one - result[index]
            return result

        for person in flipped.get("people", []) if isinstance(flipped.get("people"), list) else []:
            for key in ("pose_keypoints_2d", "face_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d"):
                person[key] = flip_flat(person.get(key))
        return flipped

    @classmethod
    def decode_control_bundle(cls, bundle, flip, width, height):
        bundle = cls.normalize_control_bundle(bundle)
        available = bool(bundle)
        keypoints = bundle.get("keypoints") if available else {"version": "character-designer-openpose/v1", "canvas_width": width, "canvas_height": height, "people": []}
        if flip:
            keypoints = cls.flip_keypoint_frame(keypoints, width)

        def pass_tensor(name):
            encoded = bundle.get("passes", {}).get(name) if available else ""
            if not encoded:
                return cls.black_image(width, height), None
            img = cls.decode_pil(encoded, flip)
            if img.size != (width, height):
                raise RuntimeError(f"Character Designer control pass '{name}' is {img.size[0]}x{img.size[1]}, but the pose output is {width}x{height}. Re-send the current editor state before queueing.")
            arr = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(arr)[None,], img

        shaded, _ = pass_tensor("shaded_mesh")
        openpose, _ = pass_tensor("openpose")
        depth, _ = pass_tensor("depth")
        normal, _ = pass_tensor("normal")
        _, label_img = pass_tensor("label_id")

        object_entries = bundle.get("objects", []) if available else []
        object_entries = [entry for entry in object_entries if isinstance(entry, dict)]
        if label_img is not None:
            label_arr = np.array(label_img)
            labels = np.rint(label_arr[:, :, 0]).astype(np.int32)
            if not object_entries:
                unique = sorted(int(value) for value in np.unique(labels) if value > 0)
                object_entries = [{"index": index, "label": value, "name": f"object_{value}", "color": None} for index, value in enumerate(unique)]
            masks = []
            used_entries = []
            union = np.zeros((height, width), dtype=bool)
            for fallback_index, entry in enumerate(object_entries):
                try:
                    label = int(entry.get("label", fallback_index + 1))
                except (TypeError, ValueError):
                    continue
                mask = labels == label
                masks.append(mask.astype(np.float32))
                used_entries.append(entry)
                union |= mask
            if masks:
                object_masks = torch.from_numpy(np.stack(masks, axis=0)).float()
                alpha = torch.from_numpy(union.astype(np.float32))[None,]
            else:
                object_masks = torch.zeros((1, height, width), dtype=torch.float32)
                alpha = torch.zeros((1, height, width), dtype=torch.float32)
            color_arr = np.zeros((height, width, 3), dtype=np.uint8)
            manifest_objects = []
            for mask_index, entry in enumerate(used_entries):
                label = int(entry.get("label", mask_index + 1))
                color = cls.parse_hex_color(entry.get("color"), cls.fallback_palette(mask_index))
                color_arr[labels == label] = color
                clean_entry = {key: entry.get(key) for key in ("index", "label", "id", "name", "root_name", "asset_id", "color") if key in entry}
                clean_entry["mask_index"] = mask_index
                manifest_objects.append(clean_entry)
            color_id = torch.from_numpy(color_arr.astype(np.float32) / 255.0)[None,]
        else:
            object_masks = torch.zeros((1, height, width), dtype=torch.float32)
            alpha = torch.zeros((1, height, width), dtype=torch.float32)
            color_id = cls.black_image(width, height)
            manifest_objects = []

        passes_available = sorted(bundle.get("passes", {}).keys()) if available else []
        people = keypoints.get("people", []) if isinstance(keypoints, dict) else []
        manifest = {
            "schema": CONTROL_SCHEMA,
            "available": available,
            "width": width,
            "height": height,
            "object_count": len(manifest_objects),
            "objects": manifest_objects,
            "people_count": len(people) if isinstance(people, list) else 0,
            "passes": passes_available,
            "depth_range": bundle.get("depth_range", {}) if available else {},
            "revision": bundle.get("revision", "") if available else "",
            "mask_order": "object_masks batch indices correspond to objects[].mask_index",
            "recommended_use": {
                "primary": "openpose_image + depth_image through separate ControlNets",
                "optional": "normal_image for difficult occlusion or foreshortening",
                "regional": "object_masks or color_id_image for per-object identity and regional prompting",
                "direct_mesh": "shaded_mesh_image for adapters trained on shaded 3D body meshes"
            }
        }
        return {
            "shaded_mesh": shaded,
            "openpose": openpose,
            "depth": depth,
            "normal": normal,
            "color_id": color_id,
            "object_masks": object_masks,
            "alpha_mask": alpha,
            "keypoints": keypoints if isinstance(keypoints, dict) else {"people": []},
            "manifest": manifest,
        }


CHARACTER_DESIGNER_NODE_CLASSES = [
    CharacterDesigner3DPoser,
    CharacterDesignerMaskSelector,
    CharacterDesignerKeypointFormatter,
    CharacterDesignerRegionComposer,
    CharacterDesignerControlPackInfo,
    *CHARACTER_DESIGNER_SHEET_NODES,
]


class CharacterDesignerExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(CHARACTER_DESIGNER_NODE_CLASSES)
