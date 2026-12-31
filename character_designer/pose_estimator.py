"""Offline 2D/3D-oriented pose estimation for Character Designer 3D Poser.

Uses locally installed YOLO-pose weights (e.g. ``yolo11s-pose.pt``,
``yolo11n-pose.pt``) via ``ultralytics`` so photo-to-pose runs locally without
external API calls or bundled model weights. The optional model/runtime packages
are user-supplied and are not vendored by this package.
"""

from __future__ import annotations

import base64
import logging
import math
import os
import re
import threading
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageOps

_LOG = logging.getLogger("character_designer.pose_estimator")

# Normalized keypoints do not benefit from extremely large source photos, but
# decoding one can exhaust a ComfyUI worker. Keep the feature-specific pixel
# budget explicit and checked before EXIF transpose/RGB conversion.
MAX_POSE_ESTIMATE_PIXELS = 16_777_216

COCO_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

_POSE_LOCK = threading.Lock()
_POSE_CACHE: dict[str, Any] = {}
_DEPTH_LOCK = threading.Lock()
_DEPTH_CACHE: dict[str, Any] = {}
_DEPTH_CANDIDATES = (
    "depth_anything_v2_vits.onnx",
    "depth_anything_v2_vitb.onnx",
    "depth_anything_v2_vitl.onnx",
)
_WEIGHT_CANDIDATES = (
    "yolo11s-pose.pt",
    "yolo11n-pose.pt",
    "yolo11m-pose.pt",
    "yolo11s-pose.onnx",
    "yolo11n-pose.onnx",
    "yolov8s-pose.pt",
    "yolov8n-pose.pt",
)


def find_pose_model_path() -> str | None:
    """Locate a local YOLO-pose weight file in ComfyUI or D:\\models directories."""
    roots: list[str] = []
    try:
        import folder_paths

        models_dir = getattr(folder_paths, "models_dir", "")
        if models_dir:
            roots.append(models_dir)
    except Exception:
        pass
    if os.path.isdir(r"D:\models") and r"D:\models" not in roots:
        roots.append(r"D:\models")

    subdirs = ("detection", "ultralytics", "yolo", "")
    for root in roots:
        for sub in subdirs:
            folder = os.path.join(root, sub) if sub else root
            if not os.path.isdir(folder):
                continue
            for name in _WEIGHT_CANDIDATES:
                candidate = os.path.join(folder, name)
                if os.path.isfile(candidate):
                    return candidate
            try:
                for entry in sorted(os.listdir(folder)):
                    low = entry.lower()
                    if "pose" in low and low.endswith((".pt", ".onnx")):
                        candidate = os.path.join(folder, entry)
                        if os.path.isfile(candidate):
                            return candidate
            except OSError:
                continue
    return None


def _get_pose_model() -> tuple[Any, str]:
    path = find_pose_model_path()
    if not path:
        raise FileNotFoundError(
            "No local YOLO pose weights found (expected yolo11s-pose.pt / yolo11n-pose.pt under models/detection or models/ultralytics)."
        )
    with _POSE_LOCK:
        model = _POSE_CACHE.get(path)
        if model is None:
            from ultralytics import YOLO

            model = YOLO(path)
            _POSE_CACHE[path] = model
        return model, os.path.basename(path)


def _kp_ok(keypoints: dict[str, list[float]], name: str, min_conf: float = 0.3) -> bool:
    pt = keypoints.get(name)
    return bool(pt and len(pt) >= 3 and float(pt[2]) >= min_conf)


def analyze_pose_geometry(keypoints: dict[str, list[float]], width: int | None = None, height: int | None = None) -> dict[str, Any]:
    """Infer coarse body yaw (deg), facing label, and torso lean (deg) from COCO-17 keypoints."""
    try:
        x_scale = float(width) / float(height) if width and height else 1.0
    except (TypeError, ValueError, ZeroDivisionError):
        x_scale = 1.0
    if not math.isfinite(x_scale) or x_scale <= 0:
        x_scale = 1.0
    has_ls = _kp_ok(keypoints, "left_shoulder", 0.25)
    has_rs = _kp_ok(keypoints, "right_shoulder", 0.25)
    has_lh = _kp_ok(keypoints, "left_hip", 0.25)
    has_rh = _kp_ok(keypoints, "right_hip", 0.25)

    ls = keypoints.get("left_shoulder")
    rs = keypoints.get("right_shoulder")
    lh = keypoints.get("left_hip")
    rh = keypoints.get("right_hip")

    # Estimate torso height in normalized image coordinates
    torso_h = 0.30
    s_mid_x = s_mid_y = h_mid_x = h_mid_y = None
    if has_ls and has_rs:
        s_mid_x = 0.5 * (ls[0] + rs[0])
        s_mid_y = 0.5 * (ls[1] + rs[1])
    elif has_ls or has_rs:
        ref = ls if has_ls else rs
        s_mid_x, s_mid_y = ref[0], ref[1]

    if has_lh and has_rh:
        h_mid_x = 0.5 * (lh[0] + rh[0])
        h_mid_y = 0.5 * (lh[1] + rh[1])
    elif has_lh or has_rh:
        ref = lh if has_lh else rh
        h_mid_x, h_mid_y = ref[0], ref[1]

    if s_mid_y is not None and h_mid_y is not None:
        dy = h_mid_y - s_mid_y
        dx = ((h_mid_x - s_mid_x) * x_scale) if (h_mid_x is not None and s_mid_x is not None) else 0.0
        torso_h = max(0.08, math.hypot(dx, dy))
        torso_lean_deg = math.degrees(math.atan2((s_mid_x - h_mid_x) * x_scale, max(1e-4, dy)))
    else:
        torso_lean_deg = 0.0

    # Front vs Back check using nose + eyes visibility and shoulder order.
    # In image coords (x right, y down), a front-facing person has their left_shoulder at larger x than right_shoulder.
    nose_ok = _kp_ok(keypoints, "nose", 0.35)
    eye_ok = _kp_ok(keypoints, "left_eye", 0.35) or _kp_ok(keypoints, "right_eye", 0.35)
    shoulder_span = ((ls[0] - rs[0]) * x_scale) if (has_ls and has_rs) else 0.0
    expected_front_width = max(0.08, torso_h * 0.72)

    yaw_deg = 0.0
    facing = "front"
    if has_ls and has_rs:
        ratio = max(-1.0, min(1.0, shoulder_span / expected_front_width))
        if abs(ratio) < 0.28:
            # Side profile: pick left vs right from nose x relative to shoulder midpoint
            if nose_ok and s_mid_x is not None:
                if keypoints["nose"][0] < s_mid_x:
                    yaw_deg = -82.0
                    facing = "side_left"
                else:
                    yaw_deg = 82.0
                    facing = "side_right"
            else:
                yaw_deg = -80.0 if shoulder_span < 0 else 80.0
                facing = "side_left" if yaw_deg < 0 else "side_right"
        elif shoulder_span < 0 and not nose_ok and not eye_ok:
            yaw_deg = 175.0
            facing = "back"
        else:
            # Front or three-quarter
            angle = math.degrees(math.acos(max(0.0, min(1.0, abs(ratio)))))
            if nose_ok and s_mid_x is not None and abs((keypoints["nose"][0] - s_mid_x) * x_scale) > 0.01:
                sign = -1.0 if keypoints["nose"][0] < s_mid_x else 1.0
            else:
                sign = 1.0 if ratio >= 0 else -1.0
            yaw_deg = sign * angle
            if abs(yaw_deg) >= 22.0:
                facing = "three_quarter_left" if yaw_deg < 0 else "three_quarter_right"
            else:
                facing = "front"

    return {
        "yaw_deg": round(float(yaw_deg), 2),
        "torso_lean_deg": round(float(max(-45.0, min(45.0, torso_lean_deg))), 2),
        "facing": facing,
    }


def find_depth_model_path() -> str | None:
    """Locate a local DepthAnything V2 ONNX file in ComfyUI or D:\\models directories."""
    roots: list[str] = []
    try:
        import folder_paths

        models_dir = getattr(folder_paths, "models_dir", "")
        if models_dir:
            roots.append(models_dir)
    except Exception:
        pass
    if os.path.isdir(r"D:\models") and r"D:\models" not in roots:
        roots.append(r"D:\models")

    subdirs = ("depthanything", "depth", "depth_anything", "onnx", "")
    for root in roots:
        for sub in subdirs:
            folder = os.path.join(root, sub) if sub else root
            if not os.path.isdir(folder):
                continue
            for name in _DEPTH_CANDIDATES:
                candidate = os.path.join(folder, name)
                if os.path.isfile(candidate):
                    return candidate
            try:
                for entry in sorted(os.listdir(folder)):
                    low = entry.lower()
                    if "depth" in low and "anything" in low and low.endswith(".onnx"):
                        candidate = os.path.join(folder, entry)
                        if os.path.isfile(candidate):
                            return candidate
            except OSError:
                continue
    return None


def _get_depth_session() -> tuple[Any, str] | tuple[None, None]:
    path = find_depth_model_path()
    if not path:
        return None, None
    try:
        import onnxruntime as ort
    except ImportError:
        return None, None
    with _DEPTH_LOCK:
        session = _DEPTH_CACHE.get(path)
        if session is None:
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
            try:
                session = ort.InferenceSession(path, providers=providers)
            except Exception:
                session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            _DEPTH_CACHE[path] = session
        return session, os.path.basename(path)


def estimate_depth_map(rgb_uint8: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """Run DepthAnything V2 ONNX on an RGB uint8 [H,W,3] image -> normalized [0,1] disparity map."""
    session, backend_name = _get_depth_session()
    if session is None:
        return None, None
    with Image.fromarray(rgb_uint8) as im:
        resized = im.resize((518, 518), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]
    inp_name = session.get_inputs()[0].name
    with _DEPTH_LOCK:
        out = session.run(None, {inp_name: normed})[0]
    depth = np.squeeze(out).astype(np.float32)
    d_min = float(np.min(depth))
    d_max = float(np.max(depth))
    if d_max - d_min > 1e-6:
        depth = (depth - d_min) / (d_max - d_min)
    else:
        depth = np.zeros_like(depth, dtype=np.float32)
    return depth, backend_name


def sample_keypoint_depths(depth_map: np.ndarray, keypoints: dict[str, list[float]]) -> dict[str, float]:
    """Sample relative forward/back Z offsets from a normalized [0,1] disparity map."""
    if depth_map is None or depth_map.ndim != 2 or not keypoints:
        return {}
    dh, dw = int(depth_map.shape[0]), int(depth_map.shape[1])
    raw: dict[str, float] = {}
    for name, pt in keypoints.items():
        if not isinstance(pt, (list, tuple)) or len(pt) < 3 or float(pt[2]) < 0.25:
            continue
        cx = max(0, min(dw - 1, int(round(float(pt[0]) * (dw - 1)))))
        cy = max(0, min(dh - 1, int(round(float(pt[1]) * (dh - 1)))))
        patch = depth_map[max(0, cy - 2):min(dh, cy + 3), max(0, cx - 2):min(dw, cx + 3)]
        if patch.size:
            raw[name] = float(np.median(patch))
    if not raw:
        return {}
    hip_vals = [raw[k] for k in ("left_hip", "right_hip") if k in raw]
    if not hip_vals:
        hip_vals = [raw[k] for k in ("left_shoulder", "right_shoulder") if k in raw]
    baseline = float(np.mean(hip_vals)) if hip_vals else float(np.median(list(raw.values())))
    out: dict[str, float] = {}
    for name, val in raw.items():
        rel_z = max(-0.55, min(0.55, (val - baseline) * 1.4))
        out[name] = round(float(rel_z), 4)
    return out


def estimate_pose_from_rgb(rgb_uint8: np.ndarray, conf: float = 0.25, use_depth: bool = True) -> dict[str, Any]:
    """Run local YOLO-pose inference on an RGB uint8 [H,W,3] image."""
    if rgb_uint8 is None or rgb_uint8.ndim != 3 or rgb_uint8.shape[0] < 8 or rgb_uint8.shape[1] < 8:
        raise ValueError("image must be a non-empty RGB array")
    h, w = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
    model, backend_name = _get_pose_model()
    bgr_uint8 = np.ascontiguousarray(rgb_uint8[..., ::-1])
    with _POSE_LOCK:
        results = model.predict(bgr_uint8, conf=float(conf), verbose=False)

    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return {
            "found": False,
            "detected_count": 0,
            "width": w,
            "height": h,
            "keypoints": {},
            "keypoints_z": {},
            "yaw_deg": 0.0,
            "torso_lean_deg": 0.0,
            "facing": "unknown",
            "backend": backend_name,
            "depth_backend": None,
        }

    r0 = results[0]
    kps_xy = r0.keypoints.xy.detach().cpu().numpy()
    kps_conf = r0.keypoints.conf.detach().cpu().numpy() if r0.keypoints.conf is not None else np.ones(kps_xy.shape[:2], dtype=np.float32)

    best_idx = 0
    if r0.boxes is not None and len(r0.boxes.xyxy) > 1:
        boxes = r0.boxes.xyxy.detach().cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        best_idx = int(np.argmax(areas))

    xy = kps_xy[best_idx]
    sc = kps_conf[best_idx]
    keypoints: dict[str, list[float]] = {}
    for idx, name in enumerate(COCO_NAMES):
        if idx >= len(xy):
            break
        x_norm = round(float(xy[idx][0]) / max(1, w), 5)
        y_norm = round(float(xy[idx][1]) / max(1, h), 5)
        c_val = round(float(sc[idx]), 4)
        keypoints[name] = [x_norm, y_norm, c_val]

    keypoints_z: dict[str, float] = {}
    depth_backend: str | None = None
    if use_depth:
        try:
            depth_map, depth_backend = estimate_depth_map(rgb_uint8)
            if depth_map is not None:
                keypoints_z = sample_keypoint_depths(depth_map, keypoints)
        except Exception as exc:
            _LOG.warning("Optional DepthAnything Z estimation failed, continuing with 2D pose: %s", exc)
            keypoints_z = {}
            depth_backend = None

    geom = analyze_pose_geometry(keypoints, w, h)
    return {
        "found": True,
        "detected_count": int(len(kps_xy)),
        "width": w,
        "height": h,
        "keypoints": keypoints,
        "keypoints_z": keypoints_z,
        **geom,
        "backend": backend_name,
        "depth_backend": depth_backend,
    }


def estimate_pose_from_base64(image_b64: str, max_chars: int = 100_000_000) -> dict[str, Any]:
    """Decode a base64/data-URI image and estimate its COCO-17 pose."""
    if not isinstance(image_b64, str) or not image_b64.strip():
        raise ValueError("missing image_base64")
    if len(image_b64) > max_chars:
        raise ValueError("image payload exceeds safety limit")
    raw_b64 = re.sub(r"^data:image/.+;base64,", "", image_b64.strip())
    image_bytes = base64.b64decode(raw_b64, validate=True)
    with Image.open(BytesIO(image_bytes)) as im:
        width, height = im.size
        pixels = int(width) * int(height)
        if pixels > MAX_POSE_ESTIMATE_PIXELS:
            raise ValueError(
                f"image is {width}x{height} ({pixels / 1_000_000:.1f} MP), exceeding the "
                f"{MAX_POSE_ESTIMATE_PIXELS / 1_000_000:.1f} MP pose-estimation limit; resize the photo first"
            )
        im = ImageOps.exif_transpose(im)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return estimate_pose_from_rgb(rgb)
