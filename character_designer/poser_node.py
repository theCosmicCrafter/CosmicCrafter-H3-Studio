import base64
import json
import re
import threading
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from .control_companions import CONTROL_PACK_IO, CharacterDesignerControlPackExpander, CharacterDesignerControlPackInfo, CharacterDesignerKeypointFormatter, CharacterDesignerMaskSelector, CharacterDesignerPoseControlBatchBuilder, CharacterDesignerRegionComposer
from .sheet_nodes import CHARACTER_DESIGNER_SHEET_NODES


CONTROL_SCHEMA = "character-designer-control-pack/v1"
SHEET_PACK_PASS_KEYS = ("openpose", "depth", "normal", "shaded_mesh", "label_id")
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
    sheet_packs = {}
    control_modes = {}
    state_revisions = {}
    _state_lock = threading.RLock()

    latest_pose_b64 = ""
    latest_bg_b64 = ""
    latest_scene_metadata = {}
    latest_control_bundle = {}
    latest_sheet_pack = {}
    latest_control_mode = "single_pose"

    MAX_POSE_CACHE_BYTES = 128 * 1024 * 1024
    MAX_BASE64_CHARS = MAX_BASE64_CHARS
    MAX_IMAGE_PIXELS = 25_000_000
    MAX_BACKGROUND_PIXELS = 64_000_000
    MAX_SHEET_PACK_DECODED_BYTES = 1536 * 1024 * 1024

    @classmethod
    def control_bundle_bytes(cls, bundle):
        if not isinstance(bundle, dict):
            return 0
        passes = bundle.get("passes")
        if not isinstance(passes, dict):
            return 0
        return sum(len(value) for value in passes.values() if isinstance(value, str))

    @classmethod
    def sheet_pack_bytes(cls, pack):
        if not isinstance(pack, dict):
            return 0
        total = 0
        for frame in pack.get("frames") or []:
            if not isinstance(frame, dict):
                continue
            passes = frame.get("passes")
            if isinstance(passes, dict):
                total += sum(len(value) for value in passes.values() if isinstance(value, str))
        return total

    @classmethod
    def cache_bytes(cls):
        with cls._state_lock:
            total = len(cls.latest_pose_b64) + len(cls.latest_bg_b64)
            total += cls.control_bundle_bytes(cls.latest_control_bundle)
            total += cls.sheet_pack_bytes(cls.latest_sheet_pack)
            for node_id, (pose, bg) in cls.poses.items():
                total += len(pose) + len(bg) + cls.control_bundle_bytes(cls.control_bundles.get(node_id))
            for pack in cls.sheet_packs.values():
                total += cls.sheet_pack_bytes(pack)
            return total

    @classmethod
    def _revision_key(cls, node_id=""):
        return str(node_id or "")

    @classmethod
    def _normalized_revision(cls, revision):
        if revision is None:
            return None
        try:
            revision = int(revision)
        except (TypeError, ValueError):
            return None
        return revision if revision >= 0 else None

    @classmethod
    def _is_revision_current_locked(cls, node_id, revision):
        revision = cls._normalized_revision(revision)
        if revision is None:
            return True
        key = cls._revision_key(node_id)
        return revision >= int(cls.state_revisions.get(key, -1))

    @classmethod
    def _commit_revision_locked(cls, node_id, revision):
        revision = cls._normalized_revision(revision)
        if revision is None:
            return
        key = cls._revision_key(node_id)
        current = int(cls.state_revisions.get(key, -1))
        cls.state_revisions[key] = max(current, revision)

    @classmethod
    def _accept_revision_locked(cls, node_id, revision):
        """Return whether a browser state write is current under the state lock."""
        if not cls._is_revision_current_locked(node_id, revision):
            return False
        cls._commit_revision_locked(node_id, revision)
        return True

    @classmethod
    def current_state_revision(cls, node_id=""):
        with cls._state_lock:
            return int(cls.state_revisions.get(cls._revision_key(node_id), -1))

    @classmethod
    def store_latest_state(cls, pose_b64, bg_b64, scene_metadata, control_bundle=None, control_mode="single_pose", revision=None):
        with cls._state_lock:
            if not cls._accept_revision_locked("", revision):
                return False
            if control_mode == "sheet_pack" and not cls.latest_sheet_pack:
                control_mode = "single_pose"
            cls.latest_pose_b64 = pose_b64
            cls.latest_bg_b64 = bg_b64
            cls.latest_scene_metadata = scene_metadata
            cls.latest_control_bundle = cls.normalize_control_bundle(control_bundle)
            cls.latest_control_mode = "sheet_pack" if control_mode == "sheet_pack" else "single_pose"
        return True

    @classmethod
    def store_sheet_pack(cls, node_id, sheet_pack, revision=None):
        clean = cls.normalize_sheet_pack(sheet_pack)
        with cls._state_lock:
            if not cls._accept_revision_locked(node_id, revision):
                return {}
            if node_id:
                cls.sheet_packs.pop(node_id, None)
                cls.sheet_packs[node_id] = clean
                cls.control_modes[node_id] = "sheet_pack"
            else:
                cls.latest_sheet_pack = clean
                cls.latest_control_mode = "sheet_pack"
        return clean

    @classmethod
    def _reclaim_sheet_pack_space_locked(cls, node_id, projected_total, max_bytes):
        """Evict inactive/orphaned then oldest other packs so a fresh capture can fit.

        The pack being replaced is never evicted here; it is subtracted by the caller and
        remains untouched until the replacement is accepted. Evicting another node's pack
        also drops that node back to single-pose mode so execution cannot use stale memory.
        """
        if projected_total <= int(max_bytes):
            return projected_total

        original_sheet_packs = dict(cls.sheet_packs)
        original_latest_pack = cls.latest_sheet_pack
        original_latest_mode = cls.latest_control_mode
        affected_modes = {}

        def remember_mode(key):
            if key not in affected_modes:
                affected_modes[key] = (key in cls.control_modes, cls.control_modes.get(key))

        def evict_node_pack(key):
            nonlocal projected_total
            pack = cls.sheet_packs.pop(key, None)
            if not isinstance(pack, dict):
                return
            remember_mode(key)
            projected_total -= cls.sheet_pack_bytes(pack)
            if key in cls.poses or key in cls.scene_metadata or key in cls.control_bundles:
                cls.control_modes[key] = "single_pose"
            else:
                cls.control_modes.pop(key, None)

        def evict_latest_pack():
            nonlocal projected_total
            if not isinstance(cls.latest_sheet_pack, dict) or not cls.latest_sheet_pack:
                return
            projected_total -= cls.sheet_pack_bytes(cls.latest_sheet_pack)
            cls.latest_sheet_pack = {}
            cls.latest_control_mode = "single_pose"

        def rollback_evictions():
            cls.sheet_packs.clear()
            cls.sheet_packs.update(original_sheet_packs)
            for key, (had_mode, mode) in affected_modes.items():
                if had_mode:
                    cls.control_modes[key] = mode
                else:
                    cls.control_modes.pop(key, None)
            cls.latest_sheet_pack = original_latest_pack
            cls.latest_control_mode = original_latest_mode

        inactive_keys = []
        active_keys = []
        for key in list(cls.sheet_packs.keys()):
            if key == node_id:
                continue
            orphan = key not in cls.poses and key not in cls.scene_metadata and key not in cls.control_bundles
            inactive = cls.control_modes.get(key) != "sheet_pack"
            (inactive_keys if inactive or orphan else active_keys).append(key)

        for key in inactive_keys:
            if projected_total <= int(max_bytes):
                return projected_total
            evict_node_pack(key)

        if node_id and projected_total > int(max_bytes) and cls.latest_control_mode != "sheet_pack":
            evict_latest_pack()

        for key in active_keys:
            if projected_total <= int(max_bytes):
                return projected_total
            evict_node_pack(key)

        if node_id and projected_total > int(max_bytes):
            evict_latest_pack()
        if projected_total > int(max_bytes):
            rollback_evictions()
        return projected_total

    @classmethod
    def try_store_sheet_pack(cls, node_id, sheet_pack, max_bytes, revision=None):
        """Atomically store a normalized pack only when it is current and fits the memory budget."""
        clean = cls.normalize_sheet_pack(sheet_pack)
        if not clean:
            return {}, False, "invalid"
        with cls._state_lock:
            if not cls._is_revision_current_locked(node_id, revision):
                return clean, False, "stale"
            if node_id:
                previous = cls.sheet_packs.get(node_id) or {}
            else:
                previous = cls.latest_sheet_pack or {}
            clean_bytes = cls.sheet_pack_bytes(clean)
            if clean_bytes > int(max_bytes):
                return clean, False, "memory_limit"
            projected_total = cls.cache_bytes() - cls.sheet_pack_bytes(previous) + clean_bytes
            if projected_total > int(max_bytes):
                projected_total = cls._reclaim_sheet_pack_space_locked(node_id, projected_total, int(max_bytes))
            if projected_total > int(max_bytes):
                return clean, False, "memory_limit"
            if node_id:
                cls.sheet_packs.pop(node_id, None)
                cls.sheet_packs[node_id] = clean
                cls.control_modes[node_id] = "sheet_pack"
            else:
                cls.latest_sheet_pack = clean
                cls.latest_control_mode = "sheet_pack"
            cls._commit_revision_locked(node_id, revision)
        return clean, True, ""

    @classmethod
    def clear_sheet_pack(cls, node_id="", revision=None):
        with cls._state_lock:
            if not cls._is_revision_current_locked(node_id, revision):
                return False
            if node_id:
                cls.sheet_packs.pop(node_id, None)
                cls.control_modes[node_id] = "single_pose"
            else:
                cls.latest_sheet_pack = {}
                cls.latest_control_mode = "single_pose"
            cls._commit_revision_locked(node_id, revision)
        return True


    @classmethod
    def current_control_mode(cls, node_id=""):
        key = str(node_id or "")
        with cls._state_lock:
            if key:
                return cls.control_modes.get(key, cls.latest_control_mode)
            return cls.latest_control_mode

    @classmethod
    def describe_node_state(cls, node_id=""):
        key = str(node_id or "")
        with cls._state_lock:
            if key and (
                key in cls.poses
                or key in cls.sheet_packs
                or key in cls.scene_metadata
                or key in cls.control_bundles
            ):
                pose_b64, bg_b64 = cls.poses.get(key, ("", ""))
                metadata = cls.scene_metadata.get(key, {})
                bundle = cls.control_bundles.get(key, {})
                sheet_pack = cls.sheet_packs.get(key, {})
            elif not key:
                pose_b64, bg_b64 = cls.latest_pose_b64, cls.latest_bg_b64
                metadata = cls.latest_scene_metadata
                bundle = cls.latest_control_bundle
                sheet_pack = cls.latest_sheet_pack
            else:
                pose_b64, bg_b64, metadata, bundle, sheet_pack = "", "", {}, {}, {}
            snapshot_revision = int(cls.state_revisions.get(cls._revision_key(key), -1))

        if not pose_b64:
            return {
                "node_id": key,
                "has_pose": False,
                "has_background": False,
                "control_pack_available": False,
                "sheet_pack_frames": len((sheet_pack or {}).get("frames") or []) if isinstance(sheet_pack, dict) else 0,
                "state_revision": snapshot_revision,
                "summary": "Character Designer 3D Poser has not received a scene yet.",
            }
        if not isinstance(metadata, dict):
            metadata = {}
        render = metadata.get("render") if isinstance(metadata.get("render"), dict) else {}
        normalized_bundle = cls.normalize_control_bundle(bundle)
        width = cls.positive_int(render.get("width"), normalized_bundle.get("width", 0))
        height = cls.positive_int(render.get("height"), normalized_bundle.get("height", 0))
        pack_frames = len((sheet_pack or {}).get("frames") or []) if isinstance(sheet_pack, dict) else 0
        return {
            "node_id": key,
            "has_pose": True,
            "has_background": bool(bg_b64),
            "control_pack_available": bool(normalized_bundle),
            "sheet_pack_frames": pack_frames,
            "state_revision": snapshot_revision,
            "width": width,
            "height": height,
            "passes": list(normalized_bundle.get("passes", {}).keys()),
            "summary": f"Character Designer 3D Poser ready ({width}x{height}, {pack_frames} sheet-pack frame(s)).",
        }

    @classmethod
    def store_node_state(cls, node_id, pose_b64, bg_b64, scene_metadata, control_bundle=None, control_mode="single_pose", revision=None):
        with cls._state_lock:
            if not cls._accept_revision_locked(node_id, revision):
                return False
            available_sheet_pack = cls.sheet_packs.get(node_id) if node_id else cls.latest_sheet_pack
            if control_mode == "sheet_pack" and not available_sheet_pack:
                control_mode = "single_pose"
            if node_id in cls.poses:
                cls.poses.pop(node_id, None)
                cls.scene_metadata.pop(node_id, None)
                cls.control_bundles.pop(node_id, None)
            cls.poses[node_id] = (pose_b64, bg_b64)
            cls.scene_metadata[node_id] = scene_metadata
            cls.control_bundles[node_id] = cls.normalize_control_bundle(control_bundle)
            cls.control_modes[node_id] = "sheet_pack" if control_mode == "sheet_pack" else "single_pose"

            while len(cls.poses) > 1 and cls.cache_bytes() > cls.MAX_POSE_CACHE_BYTES:
                oldest_id = next(iter(cls.poses))
                if oldest_id == node_id:
                    break
                cls.poses.pop(oldest_id, None)
                cls.scene_metadata.pop(oldest_id, None)
                cls.control_bundles.pop(oldest_id, None)
                cls.sheet_packs.pop(oldest_id, None)
                cls.control_modes.pop(oldest_id, None)
        return True

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CharacterDesigner3DPoser",
            display_name="Character Designer | 3D Poser",
            category="Character Designer/Pose",
            description="Pose a 3D scene and output aligned control planes for ControlNet, regional prompting, reference, and image-to-image workflows.",
            search_aliases=["3D Poser", "3D Pose", "Pose Editor", "Mannequin", "OpenPose", "Depth", "Normal", "ControlNet", "Character Designer"],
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
                CONTROL_PACK_IO.Output("control_pack", display_name="control_pack", tooltip="In-memory aligned control pack. Connect to Character Designer | Control Pack Expander only when control images, masks, or keypoints are needed."),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute_core(cls, flip_horizontal: bool = False):
        node_id = str(getattr(cls.hidden, "unique_id", "") or "")
        with cls._state_lock:
            node_pose_entry = cls.poses.get(node_id) if node_id else None
            if node_pose_entry and node_pose_entry[0]:
                pose_b64, bg_b64 = node_pose_entry
                metadata_raw = cls.scene_metadata.get(node_id) or {}
                bundle_raw = cls.control_bundles.get(node_id) or {}
                sheet_pack_raw = cls.sheet_packs.get(node_id) or {}
                control_mode = cls.control_modes.get(node_id, "single_pose")
            else:
                pose_b64, bg_b64 = cls.latest_pose_b64, cls.latest_bg_b64
                metadata_raw = cls.latest_scene_metadata
                bundle_raw = cls.latest_control_bundle
                sheet_pack_raw = cls.latest_sheet_pack
                control_mode = cls.latest_control_mode
        if not pose_b64:
            raise RuntimeError(
                "Character Designer 3D Poser has no pose to output — open the editor inside "
                "the node and click 'Send to node' (or POST /CharacterDesigner) before queueing."
            )
        pose_tensor = cls.decode_image(pose_b64, flip_horizontal)
        actual_height, actual_width = int(pose_tensor.shape[1]), int(pose_tensor.shape[2])
        if bg_b64:
            bg_img = cls.decode_pil(
                bg_b64,
                flip_horizontal,
                max_pixels=cls.MAX_BACKGROUND_PIXELS,
                resize_to=(actual_width, actual_height),
            )
            if bg_img.size != (actual_width, actual_height):
                bg_img = bg_img.resize((actual_width, actual_height), Image.Resampling.LANCZOS)
            bg_tensor = torch.from_numpy(np.array(bg_img, dtype=np.float32) / 255.0).unsqueeze(0)
        else:
            bg_tensor = torch.zeros((1, actual_height, actual_width, 3), dtype=torch.float32)

        metadata = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}
        metadata.setdefault("schema", "character-designer-scene/v1")
        metadata.setdefault("node_id", node_id)

        render = metadata.get("render")
        if not isinstance(render, dict):
            render = {}
        else:
            render = dict(render)
        metadata["render"] = render

        width = cls.positive_int(render.get("width"), actual_width)
        height = cls.positive_int(render.get("height"), actual_height)
        render["width"] = width
        render["height"] = height

        control = cls.decode_control_bundle(bundle_raw, flip_horizontal, actual_width, actual_height)
        control["manifest"]["control_mode"] = "sheet_pack" if control_mode == "sheet_pack" else "single_pose"
        decoded_pack = cls.decode_sheet_pack(sheet_pack_raw, flip_horizontal, actual_width, actual_height) if control_mode == "sheet_pack" else None
        if decoded_pack is not None:
            control["sheet_pack"] = decoded_pack
            control["manifest"]["sheet_pack_count"] = decoded_pack["count"]
            control["manifest"]["sheet_pack_preset"] = decoded_pack["preset"]
        metadata["control_pack"] = control["manifest"]

        prompt_hint = metadata.get("prompt_hint")
        if not isinstance(prompt_hint, str) or not prompt_hint.strip():
            prompt_hint = cls.build_prompt_hint(metadata)
        metadata["prompt_hint"] = prompt_hint
        scene_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        control_pack_json = json.dumps(control["manifest"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        pose_keypoints_json = json.dumps(control["keypoints"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))

        control["pose_keypoints_json"] = pose_keypoints_json
        control["control_pack_json"] = control_pack_json
        return {
            "pose_tensor": pose_tensor,
            "background_tensor": bg_tensor,
            "scene_json": scene_json,
            "prompt_hint": prompt_hint,
            "width": width,
            "height": height,
            "control_pack": control,
        }

    @classmethod
    def execute(cls, flip_horizontal: bool = False) -> io.NodeOutput:
        result = cls.execute_core(flip_horizontal)
        return io.NodeOutput(
            result["pose_tensor"],
            result["background_tensor"],
            result["scene_json"],
            result["prompt_hint"],
            result["width"],
            result["height"],
            result["control_pack"],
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
    def normalize_sheet_pack(pack):
        if not isinstance(pack, dict):
            return {}
        raw_frames = pack.get("frames")
        if not isinstance(raw_frames, list) or not raw_frames:
            return {}
        clean_frames = []
        for idx, frame in enumerate(raw_frames[:64]):
            if not isinstance(frame, dict):
                return {}
            passes = frame.get("passes")
            if not isinstance(passes, dict):
                return {}
            clean_passes = {
                key: value
                for key, value in passes.items()
                if key in SHEET_PACK_PASS_KEYS and isinstance(value, str) and value.startswith("data:image/")
            }
            if not clean_passes:
                return {}
            clean_frames.append({
                "id": str(frame.get("id") or f"frame_{idx + 1}"),
                "label": str(frame.get("label") or f"Angle {idx + 1}"),
                "angle_deg": float(frame.get("angle_deg") or 0.0),
                "pose_name": str(frame.get("pose_name") or ""),
                "passes": clean_passes,
            })
        if not clean_frames:
            return {}
        complete_passes = set(SHEET_PACK_PASS_KEYS)
        for frame in clean_frames:
            complete_passes.intersection_update(frame["passes"].keys())
        if not complete_passes:
            return {}
        clean_objects = []
        raw_objects = pack.get("objects")
        if isinstance(raw_objects, list):
            for index, entry in enumerate(raw_objects[:254]):
                if not isinstance(entry, dict):
                    continue
                try:
                    label = int(entry.get("label", index + 1))
                except (TypeError, ValueError):
                    continue
                clean_objects.append({
                    key: entry.get(key)
                    for key in ("index", "label", "id", "name", "root_name", "asset_id", "color")
                    if key in entry
                } | {"label": label})
        return {
            "schema": "character-designer-sheet-pack/v1",
            "preset": str(pack.get("preset") or "custom"),
            "objects": clean_objects,
            "frames": clean_frames,
            "complete_passes": sorted(complete_passes),
        }

    @classmethod
    def color_id_from_label_tensor(cls, label_tensor, object_entries=None):
        """Build one RGB color-ID frame from a [1,H,W,3] label-ID tensor."""
        if not torch.is_tensor(label_tensor) or label_tensor.ndim != 4 or int(label_tensor.shape[0]) < 1:
            return None
        labels = np.rint(label_tensor[0, :, :, 0].detach().cpu().numpy() * 255.0).astype(np.int32)
        entries = [entry for entry in (object_entries or []) if isinstance(entry, dict)]
        if not entries:
            unique = sorted(int(value) for value in np.unique(labels) if value > 0)
            entries = [{"label": value} for value in unique]
        height, width = int(label_tensor.shape[1]), int(label_tensor.shape[2])
        color_arr = np.zeros((height, width, 3), dtype=np.uint8)
        used = 0
        for fallback_index, entry in enumerate(entries):
            try:
                label = int(entry.get("label", fallback_index + 1))
            except (TypeError, ValueError):
                continue
            color = cls.parse_hex_color(entry.get("color"), cls.fallback_palette(fallback_index))
            color_arr[labels == label] = color
            used += 1
        if not used:
            return torch.zeros((1, height, width, 3), dtype=torch.float32)
        return torch.from_numpy(color_arr.astype(np.float32) / 255.0)[None,].float()

    @classmethod
    def decode_sheet_pack(cls, raw_pack, flip, width, height):
        pack = cls.normalize_sheet_pack(raw_pack)
        if not pack:
            return None
        frame_count = len(pack["frames"])
        shared_passes = set(pack.get("complete_passes") or SHEET_PACK_PASS_KEYS)
        frames_meta = []
        pass_tensors = {}
        pass_frame_counts = {}
        source_size = None
        reserved_decoded_bytes = 0

        def reserve_pass_bytes(height_value, width_value):
            nonlocal reserved_decoded_bytes
            reserved_decoded_bytes += frame_count * int(height_value) * int(width_value) * 3 * 4
            if reserved_decoded_bytes > cls.MAX_SHEET_PACK_DECODED_BYTES:
                raise ValueError(
                    "sheet_pack decoded image data exceeds the "
                    f"{cls.MAX_SHEET_PACK_DECODED_BYTES // (1024 * 1024)} MiB safety limit; capture fewer frames or a smaller resolution"
                )

        for frame_index, frame in enumerate(pack["frames"]):
            frames_meta.append({
                "id": frame["id"],
                "label": frame["label"],
                "angle_deg": frame["angle_deg"],
                "pose_name": frame.get("pose_name") or "",
            })
            for pass_name in SHEET_PACK_PASS_KEYS:
                if pass_name not in shared_passes:
                    continue
                encoded = frame["passes"].get(pass_name)
                if not encoded:
                    continue
                img = cls.decode_pil(encoded, flip)
                if source_size is None:
                    source_size = img.size
                elif img.size != source_size:
                    raise ValueError("sheet_pack frames must share one capture size; recapture the pack instead of mixing resolutions")
                arr = np.array(img).astype(np.float32) / 255.0
                arr_height, arr_width = int(arr.shape[0]), int(arr.shape[1])
                if pass_name not in pass_tensors:
                    reserve_pass_bytes(arr_height, arr_width)
                    pass_tensors[pass_name] = torch.empty((frame_count, arr_height, arr_width, 3), dtype=torch.float32)
                    pass_frame_counts[pass_name] = 0
                target = pass_tensors[pass_name]
                if int(target.shape[1]) != arr_height or int(target.shape[2]) != arr_width:
                    raise ValueError("sheet_pack passes must share one capture size; recapture the pack instead of mixing resolutions")
                target[frame_index].copy_(torch.from_numpy(arr))
                pass_frame_counts[pass_name] += 1
        if source_size is not None:
            width, height = source_size
        passes = {
            name: tensor.contiguous()
            for name, tensor in pass_tensors.items()
            if pass_frame_counts.get(name) == frame_count
        }
        if "label_id" in passes:
            label_tensor = passes["label_id"]
            color_bytes = int(label_tensor.numel()) * int(label_tensor.element_size())
            if reserved_decoded_bytes + color_bytes > cls.MAX_SHEET_PACK_DECODED_BYTES:
                raise ValueError(
                    "sheet_pack decoded image data exceeds the "
                    f"{cls.MAX_SHEET_PACK_DECODED_BYTES // (1024 * 1024)} MiB safety limit; capture fewer frames or a smaller resolution"
                )
            color_entries = list(pack.get("objects") or [])
            known_labels = set()
            for entry in color_entries:
                try:
                    known_labels.add(int(entry.get("label", 0)))
                except (TypeError, ValueError, AttributeError):
                    continue
            observed_labels = set()
            for index in range(frame_count):
                frame_labels = np.rint(label_tensor[index, :, :, 0].detach().cpu().numpy() * 255.0).astype(np.int32)
                observed_labels.update(int(value) for value in np.unique(frame_labels) if value > 0)
            for label in sorted(observed_labels - known_labels):
                color_entries.append({"label": label})
            color_pass = torch.empty_like(label_tensor)
            for index in range(frame_count):
                color_frame = cls.color_id_from_label_tensor(label_tensor[index:index + 1], color_entries)
                if not torch.is_tensor(color_frame):
                    color_pass = None
                    break
                color_pass[index].copy_(color_frame[0])
            if torch.is_tensor(color_pass):
                passes["color_id"] = color_pass.contiguous()
        if not passes:
            return None
        return {
            "schema": pack["schema"],
            "preset": pack["preset"],
            "count": len(frames_meta),
            "width": int(width),
            "height": int(height),
            "frames": frames_meta,
            "passes": passes,
        }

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
    def decode_pil(cls, b64_str, flip=False, max_pixels=None, resize_to=None):
        if not isinstance(b64_str, str) or not b64_str:
            raise ValueError("missing image data")
        if len(b64_str) > MAX_BASE64_CHARS:
            raise ValueError("image payload exceeds the 100 million character safety limit")
        pixel_limit = cls.MAX_IMAGE_PIXELS if max_pixels is None else int(max_pixels)
        image_data = base64.b64decode(cls.strip_image_prefix(b64_str), validate=True)
        with Image.open(BytesIO(image_data)) as source:
            width, height = source.size
            if int(width) * int(height) > pixel_limit:
                raise ValueError(f"image dimensions {width}x{height} exceed the {pixel_limit}-pixel safety limit")
            target_size = None
            if resize_to is not None:
                target_size = (max(1, int(resize_to[0])), max(1, int(resize_to[1])))
            if target_size and (width, height) != target_size:
                try:
                    source.draft("RGB", target_size)
                except Exception:
                    pass
                resize_source = source if source.mode == "RGB" else source.convert("RGB")
                img = resize_source.resize(target_size, Image.Resampling.LANCZOS)
                if img.mode != "RGB":
                    img = img.convert("RGB")
            else:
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
    CharacterDesignerControlPackExpander,
    CharacterDesignerPoseControlBatchBuilder,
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
