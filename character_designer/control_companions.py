import colorsys
import json
import re

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io


POSE_KEYPOINT_IO = io.Custom("POSE_KEYPOINT")
CONTROL_PACK_IO = io.Custom("CHARACTER_DESIGNER_CONTROL_PACK")
POSER3D_CONTROL_PACK_IO = io.Custom("POSER3D_CONTROL_PACK")


def _control_pack_input(name, tooltip):
    if hasattr(io, "MultiType"):
        return io.MultiType.Input(name, types=[CONTROL_PACK_IO, POSER3D_CONTROL_PACK_IO], tooltip=tooltip)
    return CONTROL_PACK_IO.Input(name, tooltip=tooltip)


def parse_json_object(value, label):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} is empty")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return parsed


def _resize_control_frames(batch, target_shape, pass_type):
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    mode = "nearest" if pass_type in {"color_id", "label_id"} else "bilinear"
    kwargs = {} if mode == "nearest" else {"align_corners": False, "antialias": True}
    resized = F.interpolate(batch.movedim(-1, 1), size=(target_h, target_w), mode=mode, **kwargs).movedim(1, -1)
    return resized.clamp(0, 1).contiguous()


def _compatible_control_aspect(shape, expected_shape):
    aspect = float(shape[1]) / max(1.0, float(shape[0]))
    expected_aspect = float(expected_shape[1]) / max(1.0, float(expected_shape[0]))
    return abs(aspect - expected_aspect) <= 0.005


def extract_control_pack(value):
    data = parse_json_object(value, "control_pack_json")
    if data.get("schema") in {"character-designer-control-pack/v1", "poser3d-control-pack/v1"}:
        return data
    nested = data.get("control_pack")
    if isinstance(nested, dict) and nested.get("schema") in {"character-designer-control-pack/v1", "poser3d-control-pack/v1"}:
        return nested
    return data


def control_objects(control_pack):
    objects = control_pack.get("objects", [])
    return objects if isinstance(objects, list) else []


ANIMA_LLLITE_PALETTE = (
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (0, 128, 128),
    (170, 110, 40),
    (128, 0, 0),
    (0, 0, 128),
)


def color_for_index(index, mode="vivid"):
    if mode == "anima_lllite":
        return ANIMA_LLLITE_PALETTE[index % len(ANIMA_LLLITE_PALETTE)]
    if mode == "grayscale":
        value = 0.25 + 0.65 * ((index + 1) / 16.0)
        return tuple(int(round(value * 255)) for _ in range(3))
    lightness = 0.58 if mode == "vivid" else 0.72
    saturation = 0.82 if mode == "vivid" else 0.48
    hue = ((index * 137.508) % 360) / 360.0
    r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
    return tuple(int(round(channel * 255)) for channel in (r, g, b))


def normalize_keypoints(values):
    if values is None:
        return None
    if not isinstance(values, list):
        return None
    if all(isinstance(number, (int, float)) for number in values):
        return values
    flattened = []
    for point in values:
        if not isinstance(point, list) or len(point) < 3:
            return None
        flattened.extend([point[0], point[1], point[2]])
    return flattened


def normalize_pose_frame(value):
    frame = parse_json_object(value, "pose_keypoints_json")
    people = frame.get("people", [])
    if not isinstance(people, list):
        people = []
    normalized_people = []
    for person in people:
        if not isinstance(person, dict):
            continue
        clean = dict(person)
        for key in ("pose_keypoints_2d", "face_keypoints_2d", "hand_left_keypoints_2d", "hand_right_keypoints_2d"):
            clean[key] = normalize_keypoints(clean.get(key))
        normalized_people.append(clean)
    return {
        "version": frame.get("version", "character-designer-openpose/v1"),
        "canvas_width": int(frame.get("canvas_width", frame.get("width", 0)) or 0),
        "canvas_height": int(frame.get("canvas_height", frame.get("height", 0)) or 0),
        "people": normalized_people,
    }


class CharacterDesignerControlPackExpander(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerControlPackExpander",
            display_name="Character Designer | Control Pack Expander",
            category="Character Designer/Pose/Control",
            description="Expand the 3D Poser control_pack output into aligned pose-control images, masks, keypoints, and manifest JSON only when a workflow needs them.",
            search_aliases=["Character Designer", "control pack", "OpenPose", "depth", "normal", "object masks", "ControlNet"],
            inputs=[
                _control_pack_input("control_pack", tooltip="control_pack output from Character Designer | 3D Poser or 3D Poser."),
            ],
            outputs=[
                io.Image.Output("shaded_mesh_image", display_name="shaded_mesh_image", tooltip="Clean shaded objects on black, without helpers, grid, floor, or background."),
                io.Image.Output("openpose_image", display_name="openpose_image", tooltip="Exact model-projected OpenPose-style skeleton image."),
                io.Image.Output("depth_image", display_name="depth_image", tooltip="Camera-depth control image, near white and far black."),
                io.Image.Output("normal_image", display_name="normal_image", tooltip="Camera-space surface-normal control image."),
                io.Image.Output("color_id_image", display_name="color_id_image", tooltip="Flat instance-color object visualization generated from exact object labels."),
                io.Mask.Output("object_masks", display_name="object_masks", tooltip="Batch of binary object/body masks in control_pack_json object order."),
                io.Mask.Output("alpha_mask", display_name="alpha_mask", tooltip="Combined foreground silhouette mask."),
                io.String.Output("pose_keypoints_json", display_name="pose_keypoints_json", tooltip="OpenPose-compatible keypoint JSON with exact projected model joints."),
                io.String.Output("control_pack_json", display_name="control_pack_json", tooltip="Binary-free control-pack manifest with object order, dimensions, labels, depth range, and pass availability."),
            ],
        )

    @classmethod
    def execute(cls, control_pack) -> io.NodeOutput:
        if not isinstance(control_pack, dict) or not isinstance(control_pack.get("manifest"), dict):
            raise ValueError("Connect the control_pack output from Character Designer | 3D Poser")
        required_images = ("shaded_mesh", "openpose", "depth", "normal", "color_id", "object_masks", "alpha_mask")
        missing = [name for name in required_images if name not in control_pack]
        if missing:
            raise ValueError("Character Designer control_pack is incomplete: " + ", ".join(missing))
        keypoints_json = control_pack.get("pose_keypoints_json")
        if not isinstance(keypoints_json, str) or not keypoints_json:
            keypoints_json = json.dumps(control_pack.get("keypoints", {"people": []}), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        manifest_json = control_pack.get("control_pack_json")
        if not isinstance(manifest_json, str) or not manifest_json:
            manifest_json = json.dumps(control_pack.get("manifest", {}), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return io.NodeOutput(
            control_pack["shaded_mesh"],
            control_pack["openpose"],
            control_pack["depth"],
            control_pack["normal"],
            control_pack["color_id"],
            control_pack["object_masks"],
            control_pack["alpha_mask"],
            keypoints_json,
            manifest_json,
        )


def _autogrow_slot_order(key):
    match = re.search(r"(\d+)$", str(key))
    return int(match.group(1)) if match else 0


class CharacterDesignerPoseControlBatchBuilder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerPoseControlBatchBuilder",
            display_name="Character Designer | Pose Control Batch Builder",
            category="Character Designer/Pose/Control",
            description="Collect control_pack outputs from multiple lightweight 3D Poser nodes into one aligned control-image batch for exact per-cell pose control. This consumes Poser scene output; it does not embed or replace the full Poser 3D editor.",
            search_aliases=["Character Designer", "pose control batch", "OpenPose batch", "depth batch", "ControlNet", "3D Poser"],
            inputs=[
                io.Autogrow.Input(
                    "control_packs",
                    template=io.Autogrow.TemplatePrefix(
                        input=_control_pack_input("control_pack", tooltip="control_pack output from Character Designer | 3D Poser or 3D Poser. Connect slots in the same order as the planned sheet cells."),
                        prefix="control_pack",
                        min=1,
                        max=64,
                    ),
                    tooltip="Connect one control_pack per pose/cell. Slots are ordered numerically: control_pack0, control_pack1, and so on.",
                ),
                io.Combo.Input("pass_type", options=["openpose", "depth", "normal", "shaded_mesh", "color_id"], default="openpose", tooltip="Which aligned Poser control pass to batch. Choose the pass expected by the ControlNet/Control LoRA you connect to the sheet planner."),
            ],
            outputs=[
                io.Image.Output("control_images", display_name="control_images", tooltip="IMAGE batch ordered by control-pack slot index. Connect to pose_control_images on Character Designer | Pose Sheet Planner."),
                io.String.Output("control_order_json", display_name="control_order_json", tooltip="Ordering, dimensions, pass availability, and source metadata for debugging exact pose-control wiring."),
                io.Int.Output("image_count", display_name="image_count"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
            ],
        )

    @classmethod
    def execute(cls, control_packs: io.Autogrow.Type = None, pass_type="openpose", **kwargs) -> io.NodeOutput:
        pass_type = str(pass_type or "openpose").strip().lower()
        valid_passes = {"openpose", "depth", "normal", "shaded_mesh", "color_id"}
        if pass_type not in valid_passes:
            raise ValueError(f"Unknown pose-control pass_type {pass_type!r}; choose one of: {', '.join(sorted(valid_passes))}")
        packs = dict(control_packs or {})
        for key, value in kwargs.items():
            if re.fullmatch(r"control_pack\d+", str(key)) or str(key).startswith("control_packs.control_pack"):
                packs[str(key).rsplit(".", 1)[-1]] = value
        entries = []
        for key in sorted(packs.keys(), key=_autogrow_slot_order):
            control_pack = packs.get(key)
            if control_pack is not None:
                entries.append((key, control_pack))
        if not entries:
            raise ValueError("Connect at least one control_pack output from Character Designer | 3D Poser")
        frames = []
        sources = []
        expected_shape = None
        for output_index, (slot, control_pack) in enumerate(entries):
            if not isinstance(control_pack, dict) or not isinstance(control_pack.get("manifest"), dict):
                raise ValueError(f"{slot} is not a Character Designer control_pack; connect the control_pack output from Character Designer | 3D Poser")
            manifest = control_pack.get("manifest") or {}
            sheet_pack = control_pack.get("sheet_pack") or control_pack.get("turntable_pack")
            control_mode = str(manifest.get("control_mode") or "").strip().lower()
            pack_control_modes = {"sheet_pack", "turntable_pack", "turntable"}
            sheet_pack_active = not control_mode or control_mode in pack_control_modes
            sheet_pack_passes = sheet_pack.get("passes") if isinstance(sheet_pack, dict) else None
            if control_mode in pack_control_modes and (not isinstance(sheet_pack_passes, dict) or not sheet_pack_passes):
                raise ValueError(f"{slot} is in sheet_pack mode, but its captured pack is missing or incomplete; recapture the Sheet Pack or send a single pose")
            if sheet_pack_active and isinstance(sheet_pack_passes, dict) and sheet_pack_passes and pass_type not in sheet_pack_passes:
                raise ValueError(f"{slot} active sheet pack does not contain the requested {pass_type!r} pass; recapture including that pass or choose one of: {', '.join(sorted(str(name) for name in sheet_pack_passes))}")
            if sheet_pack_active and isinstance(sheet_pack_passes, dict) and pass_type in sheet_pack_passes:
                pack_batch = sheet_pack_passes[pass_type]
                if torch.is_tensor(pack_batch) and pack_batch.ndim == 4 and int(pack_batch.shape[0]) > 0:
                    shape = tuple(int(value) for value in pack_batch.shape[1:3])
                    if expected_shape is None:
                        expected_shape = shape
                    elif shape != expected_shape:
                        if not _compatible_control_aspect(shape, expected_shape):
                            raise ValueError(f"{slot} sheet_pack has aspect {shape[1]}x{shape[0]}, but earlier control packs use {expected_shape[1]}x{expected_shape[0]}; recapture with matching framing")
                        pack_batch = _resize_control_frames(pack_batch, expected_shape, pass_type)
                        shape = expected_shape
                    pack_frames = sheet_pack.get("frames") or []
                    for f_idx in range(int(pack_batch.shape[0])):
                        f_meta = pack_frames[f_idx] if f_idx < len(pack_frames) else {}
                        frames.append(pack_batch[f_idx:f_idx + 1, ..., :3].detach().to(dtype=torch.float32))
                        sources.append({
                            "slot": str(slot),
                            "output_index": len(frames) - 1,
                            "frame_id": str(f_meta.get("id") or f"frame_{f_idx + 1}"),
                            "label": str(f_meta.get("label") or f"Angle {f_idx + 1}"),
                            "pose_name": str(f_meta.get("pose_name") or ""),
                            "angle_deg": float(f_meta.get("angle_deg") or 0.0),
                            "width": shape[1],
                            "height": shape[0],
                        })
                    continue
                if control_mode in pack_control_modes:
                    raise ValueError(f"{slot} sheet_pack pass {pass_type!r} is missing or is not a non-empty IMAGE batch; recapture the Sheet Pack or send a single pose")

            passes = manifest.get("passes", [])
            required_source_passes = {"label_id", "color_id"} if pass_type == "color_id" else {pass_type}
            if isinstance(passes, list) and not passes:
                raise ValueError(f"{slot} has no captured control passes; pose the Poser node and click Send to node before queueing")
            if isinstance(passes, list) and not required_source_passes.intersection(str(item) for item in passes):
                raise ValueError(f"{slot} does not contain the requested {pass_type!r} pass; available passes: {', '.join(str(item) for item in passes)}")
            frame = control_pack.get(pass_type)
            if frame is None or not torch.is_tensor(frame) or len(frame.shape) != 4 or int(frame.shape[0]) != 1:
                raise ValueError(f"{slot} pass {pass_type!r} is missing or is not one IMAGE frame")
            shape = tuple(int(value) for value in frame.shape[1:3])
            if expected_shape is None:
                expected_shape = shape
            elif shape != expected_shape:
                if not _compatible_control_aspect(shape, expected_shape):
                    raise ValueError(f"{slot} has aspect {shape[1]}x{shape[0]}, but earlier control packs use {expected_shape[1]}x{expected_shape[0]}; use matching Poser render aspect ratios")
                frame = _resize_control_frames(frame, expected_shape, pass_type)
                shape = expected_shape
            frames.append(frame[..., :3].detach().to(dtype=torch.float32))
            sources.append({
                "slot": str(slot),
                "output_index": len(frames) - 1,
                "width": shape[1],
                "height": shape[0],
                "source_width": int(manifest.get("width", shape[1]) or shape[1]),
                "source_height": int(manifest.get("height", shape[0]) or shape[0]),
                "object_count": int(manifest.get("object_count", 0) or 0),
                "people_count": int(manifest.get("people_count", 0) or 0),
                "passes": list(passes) if isinstance(passes, list) else [],
            })
        batch = torch.cat(frames, dim=0).clamp(0, 1).contiguous()
        height, width = int(batch.shape[1]), int(batch.shape[2])
        report = {
            "schema": "character-designer-pose-control-batch/v1",
            "pass_type": pass_type,
            "image_count": int(batch.shape[0]),
            "width": width,
            "height": height,
            "order": sources,
            "mapping_note": "control_images batch index equals output_index; connect slots in planned sheet-cell order for cell_order mapping",
        }
        return io.NodeOutput(
            batch,
            json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            int(batch.shape[0]),
            width,
            height,
        )


class CharacterDesignerMaskSelector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerMaskSelector",
            display_name="Character Designer | Pose Mask Selector",
            category="Character Designer/Pose/Control",
            description="Select one object/body mask from a Character Designer object_masks batch by index or object name.",
            search_aliases=["Character Designer", "mask", "object mask", "region", "ControlNet"],
            inputs=[
                io.Mask.Input("object_masks", tooltip="MASK batch from the Control Pack Expander."),
                io.String.Input("control_pack_json", multiline=True, force_input=True, tooltip="control_pack_json from the Control Pack Expander, or scene_json from the 3D Poser node."),
                io.Int.Input("object_index", default=0, min=0, max=255, tooltip="Mask batch index to select when object_name is empty or does not match."),
                io.String.Input("object_name", default="", optional=True, tooltip="Optional case-insensitive object, root, or asset name to select."),
            ],
            outputs=[
                io.Mask.Output("mask", display_name="mask"),
                io.Int.Output("selected_index", display_name="selected_index"),
                io.Int.Output("object_count", display_name="object_count"),
                io.String.Output("object_json", display_name="object_json"),
            ],
        )

    @classmethod
    def execute(cls, object_masks, control_pack_json, object_index=0, object_name="") -> io.NodeOutput:
        if not isinstance(object_masks, torch.Tensor) or object_masks.ndim != 3:
            raise ValueError("object_masks must be a MASK batch with shape [N,H,W]")
        count = int(object_masks.shape[0])
        if count == 0:
            raise ValueError("object_masks batch is empty")
        pack = extract_control_pack(control_pack_json)
        objects = control_objects(pack)
        index = int(object_index)
        query = (object_name or "").strip().lower()
        if query:
            for fallback_index, entry in enumerate(objects):
                names = [entry.get("name"), entry.get("root_name"), entry.get("asset_id"), entry.get("id")]
                if any(query in str(name).lower() for name in names if name is not None):
                    index = int(entry.get("mask_index", entry.get("index", fallback_index)))
                    break
        if index < 0 or index >= count:
            raise ValueError(f"Selected mask index {index} is outside the object_masks batch of {count} masks")
        entry = objects[index] if index < len(objects) and isinstance(objects[index], dict) else {"index": index}
        summary = dict(entry)
        summary["selected_index"] = index
        summary["object_count"] = count
        return io.NodeOutput(object_masks[index:index + 1], index, count, json.dumps(summary, sort_keys=True, separators=(",", ":")))


class CharacterDesignerKeypointFormatter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerKeypointFormatter",
            display_name="Character Designer | Keypoint Formatter",
            category="Character Designer/Pose/Control",
            description="Normalize Character Designer exact projected keypoints into OpenPose JSON, compact text, CSV, or POSE_KEYPOINT format.",
            search_aliases=["Character Designer", "OpenPose", "DWPose", "POSE_KEYPOINT", "keypoints"],
            inputs=[
                io.String.Input("pose_keypoints_json", multiline=True, force_input=True, tooltip="pose_keypoints_json from the Control Pack Expander."),
                io.Combo.Input("output_format", options=["pose_keypoint", "openpose_json", "compact_json", "csv"], default="pose_keypoint", tooltip="Text representation to emit on formatted_json. The POSE_KEYPOINT output is always populated."),
            ],
            outputs=[
                io.String.Output("formatted_json", display_name="formatted_json"),
                POSE_KEYPOINT_IO.Output("pose_keypoint", display_name="pose_keypoint"),
                io.Int.Output("people_count", display_name="people_count"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
            ],
        )

    @classmethod
    def execute(cls, pose_keypoints_json, output_format="pose_keypoint") -> io.NodeOutput:
        frame = normalize_pose_frame(pose_keypoints_json)
        people_count = len(frame["people"])
        width = frame["canvas_width"]
        height = frame["canvas_height"]
        if output_format == "openpose_json":
            formatted = json.dumps(frame, ensure_ascii=False, indent=2)
        elif output_format == "csv":
            rows = ["person,keypoint_index,x,y,confidence"]
            for person_index, person in enumerate(frame["people"]):
                values = person.get("pose_keypoints_2d") or []
                for index in range(0, len(values) - 2, 3):
                    rows.append(f"{person_index},{index // 3},{values[index]},{values[index + 1]},{values[index + 2]}")
            formatted = "\n".join(rows)
        else:
            formatted = json.dumps(frame, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return io.NodeOutput(formatted, [frame], people_count, width, height)


class CharacterDesignerRegionComposer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerRegionComposer",
            display_name="Character Designer | Region Composer",
            category="Character Designer/Pose/Control",
            description="Composite a Character Designer object mask batch into a stable instance-color region map for regional prompting and color-ID workflows.",
            search_aliases=["Character Designer", "regional prompting", "region color", "instance mask", "Anima regional"],
            inputs=[
                io.Mask.Input("object_masks", tooltip="MASK batch from the Control Pack Expander."),
                io.String.Input("control_pack_json", multiline=True, force_input=True, tooltip="control_pack_json from the Control Pack Expander, or scene_json from the 3D Poser node."),
                io.Combo.Input("palette", options=["vivid", "pastel", "grayscale", "anima_lllite"], default="vivid", tooltip="Color palette used for the instance-color composite. anima_lllite uses the BV/Anima LLLite palette and white background."),
                io.Boolean.Input("later_objects_on_top", default=True, label_on="later on top", label_off="earlier on top", tooltip="Resolve overlapping object masks by letting later batch entries cover earlier entries."),
            ],
            outputs=[
                io.Image.Output("region_image", display_name="region_image"),
                io.Mask.Output("combined_mask", display_name="combined_mask"),
                io.String.Output("region_json", display_name="region_json"),
                io.Int.Output("object_count", display_name="object_count"),
            ],
        )

    @classmethod
    def execute(cls, object_masks, control_pack_json, palette="vivid", later_objects_on_top=True) -> io.NodeOutput:
        if not isinstance(object_masks, torch.Tensor) or object_masks.ndim != 3:
            raise ValueError("object_masks must be a MASK batch with shape [N,H,W]")
        count = int(object_masks.shape[0])
        if count == 0:
            raise ValueError("object_masks batch is empty")
        masks = object_masks.detach().cpu().numpy()
        height, width = masks.shape[1], masks.shape[2]
        labels = np.zeros((height, width), dtype=np.int32)
        indices = range(count) if later_objects_on_top else range(count - 1, -1, -1)
        for index in indices:
            labels[masks[index] >= 0.5] = index + 1
        image = np.full((height, width, 3), 255 if palette == "anima_lllite" else 0, dtype=np.uint8)
        pack = extract_control_pack(control_pack_json)
        objects = control_objects(pack)
        entries = []
        for index in range(count):
            color = color_for_index(index, palette)
            image[labels == index + 1] = color
            source = objects[index] if index < len(objects) and isinstance(objects[index], dict) else {}
            entries.append({
                "mask_index": index,
                "label": index + 1,
                "color": "#%02x%02x%02x" % color,
                "name": source.get("name", f"object_{index + 1}"),
                "root_name": source.get("root_name"),
                "asset_id": source.get("asset_id"),
                "pixels": int(np.count_nonzero(labels == index + 1)),
            })
        combined = torch.from_numpy((labels > 0).astype(np.float32))[None,]
        region_image = torch.from_numpy(image.astype(np.float32) / 255.0)[None,]
        region_json = json.dumps({
            "schema": "character-designer-region-map/v1",
            "width": width,
            "height": height,
            "palette": palette,
            "later_objects_on_top": bool(later_objects_on_top),
            "object_count": count,
            "objects": entries,
        }, sort_keys=True, separators=(",", ":"))
        return io.NodeOutput(region_image, combined, region_json, count)


class CharacterDesignerControlPackInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesignerControlPackInfo",
            display_name="Character Designer | Control Pack Info",
            category="Character Designer/Pose/Control",
            description="Inspect a Character Designer control pack and expose its dimensions, object count, people count, and human-readable wiring summary.",
            search_aliases=["Character Designer", "control pack", "metadata", "OpenPose depth normal"],
            inputs=[
                io.String.Input("control_pack_json", multiline=True, force_input=True, tooltip="control_pack_json from the Control Pack Expander, or scene_json from the 3D Poser node."),
            ],
            outputs=[
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
                io.Int.Output("object_count", display_name="object_count"),
                io.Int.Output("people_count", display_name="people_count"),
                io.String.Output("summary", display_name="summary"),
            ],
        )

    @classmethod
    def execute(cls, control_pack_json) -> io.NodeOutput:
        pack = extract_control_pack(control_pack_json)
        width = int(pack.get("width", 0) or 0)
        height = int(pack.get("height", 0) or 0)
        objects = control_objects(pack)
        object_count = int(pack.get("object_count", len(objects)) or 0)
        people_count = int(pack.get("people_count", 0) or 0)
        passes = pack.get("passes", [])
        passes_text = ", ".join(passes) if isinstance(passes, list) and passes else "no aligned passes"
        summary = "\n".join([
            f"Character Designer control pack: {width}x{height}, {object_count} object(s), {people_count} posed bodie(s).",
            f"Available passes: {passes_text}.",
            "Recommended wiring: openpose_image and depth_image into separate ControlNets; use object_masks with Character Designer Mask Selector or Region Composer for regional prompting.",
        ])
        return io.NodeOutput(width, height, object_count, people_count, summary)
