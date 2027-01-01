"""Identity-preserving expression transfer for Character Designer.

The renderer uses the compact LivePortrait-based engine vendored in
``expression_engine``.  It deliberately treats expression transfer as a geometry
edit of one source portrait rather than independent resampling, which is what
keeps identity stable across an expression sheet.
"""

from __future__ import annotations

import functools
import json
import math
import os
from typing import Any

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
import torch

from .expression_engine import engine as FE

HERE = os.path.dirname(os.path.abspath(__file__))


def serialized_expression_operation(func):
    """Hold the engine inference lock across preparation, rendering, and offload."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with FE.ENGINE.inference():
            return func(*args, **kwargs)
    return wrapper


PRESET_FILE = os.path.join(HERE, "expression_presets", "expressions.json")
CAPTURE_FORMAT = "character-designer-captured-expression/v1"
SLIDERS = ("pitch", "yaw", "roll", "blink", "eyebrow", "wink", "pupil_x", "pupil_y", "aaa", "eee", "woo", "smile")
HEAD = ("pitch", "yaw", "roll")


def _zero() -> dict[str, Any]:
    out = {name: 0.0 for name in SLIDERS}
    out["kp"] = []
    return out


def params(**values: float) -> dict[str, Any]:
    out = _zero()
    for key, value in values.items():
        if key in out:
            out[key] = float(value)
    return out


def with_kp(base: dict[str, Any], *offsets: tuple[int, int, float]) -> dict[str, Any]:
    out = dict(base)
    out["kp"] = list(base.get("kp", [])) + [[int(index), int(axis), float(value)] for index, axis, value in offsets]
    return out


def scaled(p: dict[str, Any], amount: float) -> dict[str, Any]:
    out = {name: float(p.get(name, 0.0)) * float(amount) for name in SLIDERS}
    out["kp"] = [[int(index), int(axis), float(value) * float(amount)] for index, axis, value in p.get("kp", [])]
    return out


def add(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = {name: float(a.get(name, 0.0)) + float(b.get(name, 0.0)) for name in SLIDERS}
    out["kp"] = list(a.get("kp", [])) + list(b.get("kp", []))
    return out


def _corner_offsets(amount: float) -> list[list[float]]:
    """Mouth-corner control; positive lifts the corners, negative pulls them down."""
    return [[20, 1, -0.01 * amount], [14, 1, -0.02 * amount], [17, 1, 0.0065 * amount], [17, 2, 0.003 * amount]]


def _cheek_offsets(amount: float) -> list[list[float]]:
    return [[13, 1, -0.00275 * amount], [16, 1, -0.00275 * amount], [3, 1, -0.0035 * amount], [7, 1, -0.0035 * amount]]


def _lip_press_offsets(amount: float) -> list[list[float]]:
    return [[19, 1, -0.006 * amount], [20, 2, -0.012 * amount]]


def granular_params(
    *,
    brow_raise: float = 0.0,
    brow_knit: float = 0.0,
    eyes_narrow: float = 0.0,
    cheek_raise: float = 0.0,
    mouth_corners: float = 0.0,
    lips_press: float = 0.0,
    lips_stretch: float = 0.0,
    pucker: float = 0.0,
    mouth_open: float = 0.0,
    smile: float = 0.0,
    pupil_x: float = 0.0,
    pupil_y: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
) -> dict[str, Any]:
    """Face-part-oriented control composition used by H3MD's expression studio."""
    out = params(
        eyebrow=brow_raise - brow_knit,
        blink=-eyes_narrow,
        smile=smile,
        aaa=mouth_open,
        eee=lips_stretch,
        woo=pucker,
        pupil_x=pupil_x,
        pupil_y=pupil_y,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
    )
    out["kp"] = _cheek_offsets(cheek_raise) + _lip_press_offsets(lips_press) + _corner_offsets(mouth_corners)
    return out


def _mirrored_same(base: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    return base, dict(base, kp=list(base.get("kp", [])))


def tuned_core_recipe(key: str, style_index: int = 0) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Calibrated replacements for core expressions whose raw wardrobe presets are too ambiguous."""
    style_index = 1 if int(style_index) > 0 else 0
    if key == "smile":
        if style_index:
            base = granular_params(brow_raise=0.5, eyes_narrow=1.0, cheek_raise=0.8, mouth_corners=0.65, lips_press=0.45, smile=0.08)
            left, right = _mirrored_same(base)
            return left, right, "small closed-lip smile with lifted mouth corners, raised cheeks, and softened eyes"
        base = granular_params(brow_raise=1.0, eyes_narrow=2.0, cheek_raise=1.8, mouth_corners=1.05, smile=0.18)
        left, right = _mirrored_same(base)
        return left, right, "warm engaged smile with lifted mouth corners, raised cheeks, and softened eyes"
    if key == "anger":
        if style_index:
            base = granular_params(brow_knit=20.0, eyes_narrow=2.5, mouth_corners=-1.2, lips_press=0.9, lips_stretch=5.0, mouth_open=3.0, pitch=4.0)
            left, right = _mirrored_same(base)
            return left, right, "hard anger with knitted brows, tense glaring eyes, pressed mouth, and lowered chin"
        base = granular_params(brow_knit=18.0, eyes_narrow=-2.0, mouth_corners=-1.15, lips_press=0.7, mouth_open=4.0, pitch=4.0)
        left, right = _mirrored_same(base)
        return left, right, "cold glaring anger with knitted brows, wide fixed eyes, mouth corners pulled down, and lowered chin"
    if key == "crying":
        if style_index:
            base = granular_params(brow_raise=10.0, brow_knit=5.0, eyes_narrow=8.0, mouth_corners=-1.35, lips_stretch=3.0, mouth_open=38.0, pitch=4.0)
            left, right = _mirrored_same(base)
            return left, right, "open crying wail with pinched raised brows, squeezed eyes, open mouth, and mouth corners pulled down"
        base = granular_params(brow_raise=10.0, brow_knit=5.0, eyes_narrow=3.0, mouth_corners=-1.5, lips_press=0.6, mouth_open=10.0, pitch=4.0)
        left, right = _mirrored_same(base)
        return left, right, "watery restrained crying with pinched raised brows, strained eyes, trembling pressed mouth, and mouth corners pulled down"
    raise KeyError(key)


def load_presets(path: str = PRESET_FILE) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)["expressions"]


def style_sides(style: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    both = style.get("both", {})
    left = add(scaled(both, 1.0), scaled(style.get("left", {}), 1.0))
    right = add(scaled(both, 1.0), scaled(style.get("right", {}), 1.0))
    return left, right


def builtin_recipe(expression_id: str, style_index: int = 0) -> tuple[dict[str, Any], dict[str, Any], str]:
    for expression in load_presets():
        if expression.get("id") == expression_id:
            styles = expression.get("styles") or []
            if not styles:
                break
            style = styles[min(max(int(style_index), 0), len(styles) - 1)]
            left, right = style_sides(style)
            return left, right, str(style.get("en") or expression.get("en") or expression_id)
    raise KeyError(expression_id)


def mirrored(base: dict[str, Any], *, left_smile: float = 0.0, right_smile: float = 0.0) -> tuple[dict[str, Any], dict[str, Any]]:
    left = dict(base)
    right = dict(base)
    left["kp"] = list(base.get("kp", []))
    right["kp"] = list(base.get("kp", []))
    left["smile"] = float(base.get("smile", 0.0)) + left_smile
    right["smile"] = float(base.get("smile", 0.0)) + right_smile
    return left, right


# Recipes for Character Designer's expression vocabulary. Where possible these build
# on the measured H3MD wardrobe; the additional entries use the same control space so
# the renderer remains deterministic and inspectable.
def custom_recipe(key: str) -> tuple[dict[str, Any], dict[str, Any], str]:
    z = _zero()
    if key == "neutral":
        return z, dict(z, kp=[]), "neutral relaxed face"
    if key == "smirk":
        base = params(smile=0.35, blink=-1.5, eyebrow=1.0)
        left, right = mirrored(base, left_smile=0.38, right_smile=-0.12)
        return left, right, "small asymmetric one-sided smirk"
    if key == "frown":
        base = with_kp(params(smile=-0.75, blink=-2.0, eyebrow=-5.0), (14, 1, 0.004), (20, 1, 0.003))
        return base, dict(base, kp=list(base["kp"])), "frown with mouth corners pulled down and brows lowered"
    if key == "closed-eyes":
        base = params(smile=0.35, blink=-12.0, eyebrow=1.0)
        return base, dict(base, kp=[]), "eyes closed and relaxed with a soft closed-mouth smile"
    if key == "lips-parted":
        base = params(aaa=10.0, smile=0.05)
        return base, dict(base, kp=[]), "lips slightly parted with a relaxed calm face"
    if key == "wink":
        base = params(smile=0.55, wink=1.2, blink=-1.0, eyebrow=1.0)
        return base, dict(base, kp=[]), "one eye closed in a wink with a small engaged smile"
    if key == "determined":
        base = with_kp(params(smile=-0.18, blink=-4.5, eyebrow=-4.0), (1, 1, 0.002), (2, 1, -0.002))
        return base, dict(base, kp=list(base["kp"])), "determined narrowed steady eyes and set jaw"
    if key == "pain":
        base = params(blink=-10.0, eyebrow=-3.0, aaa=28.0, smile=-0.55, pitch=2.0)
        return base, dict(base, kp=[]), "pain grimace with squeezed eyes and open strained mouth"
    if key == "aroused":
        base = params(blink=-4.0, eyebrow=2.0, aaa=12.0, smile=0.2, pupil_y=1.0)
        return base, dict(base, kp=[]), "heavy-lidded aroused expression with parted lips"
    if key == "pleasure":
        base = params(blink=-8.0, eyebrow=4.0, aaa=24.0, smile=0.55, pitch=-4.0)
        return base, dict(base, kp=[]), "deep pleasure with half-closed eyes and open mouth"
    if key == "orgasm":
        base = params(blink=-11.0, eyebrow=3.0, aaa=42.0, smile=0.25, pitch=-6.0)
        return base, dict(base, kp=[]), "peak expression with squeezed eyes and wide gasping mouth"
    if key == "tongue-out":
        # LivePortrait has no tongue synthesis channel; this opens/loosens the mouth and
        # lifts the chin, but tongue geometry still requires diffusion or another renderer.
        base = params(aaa=30.0, smile=0.15, blink=-1.0, pitch=-4.0)
        return base, dict(base, kp=[]), "mouth open and lips relaxed with chin slightly lifted"
    if key == "ahego":
        # Same renderer limitation as tongue-out: approximate the face pose and rolled-up
        # gaze, but not the tongue itself.
        base = params(aaa=42.0, smile=0.2, blink=-3.0, eyebrow=5.0, pupil_y=4.0, pitch=-5.0)
        return base, dict(base, kp=[]), "mouth wide open with raised brows and eyes rolled upward"
    raise KeyError(key)


BUILTIN_EXPRESSION_MAP = {
    "smile": "smile",
    "anger": "angry",
    "fear": "fear",
    "surprised": "surprised",
    "embarrassed": "shy_smile",
    "crying": "crying",
    "laugh": "laugh",
    "pout": "pout",
    "disgust": "disgust",
}


def expression_recipe(key: str, style_index: int = 0) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    normalized = str(key or "neutral").strip().lower()
    if normalized in {"smile", "anger", "crying"}:
        left, right, description = tuned_core_recipe(normalized, style_index)
        return left, right, description, "tuned_granular"
    builtin = BUILTIN_EXPRESSION_MAP.get(normalized)
    if builtin:
        left, right, description = builtin_recipe(builtin, style_index)
        return left, right, description, builtin
    left, right, description = custom_recipe(normalized)
    return left, right, description, "custom"


def _same(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(float(left.get(name, 0.0)) == float(right.get(name, 0.0)) for name in SLIDERS) and list(left.get("kp", [])) == list(right.get("kp", []))


def _capture_key(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", "-").replace(" ", "-")


def _validate_expression_matrix(value: Any) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 21:
        raise ValueError("captured expression exp must be a 21x3 array")
    matrix: list[list[float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("captured expression exp must be a 21x3 array")
        values = [float(row[0]), float(row[1]), float(row[2])]
        if not all(math.isfinite(number) for number in values):
            raise ValueError("captured expression exp must contain only finite numbers")
        matrix.append(values)
    return matrix


@serialized_expression_operation
def read_expression_frame(images: torch.Tensor, crop_factor: float = 1.7, frame_index: int = 0, auto_offload: bool = True) -> dict[str, Any]:
    """Read LivePortrait's absolute expression coefficients from one frame of an IMAGE batch."""
    if images is None or not torch.is_tensor(images) or len(images.shape) != 4 or int(images.shape[0]) < 1:
        raise ValueError("expression capture requires a non-empty ComfyUI IMAGE batch")
    index = int(frame_index)
    if index < 0 or index >= int(images.shape[0]):
        raise ValueError(f"capture frame_index {index} is outside the connected {int(images.shape[0])}-image batch")
    rgb = (images[index, ..., :3].detach().cpu().clamp(0, 1) * 255).byte().numpy()
    engine = FE.ENGINE
    try:
        if engine.face_box(rgb) is None:
            raise ValueError("expression capture could not detect a face in the selected frame")
        square = engine.crop_square(rgb, float(crop_factor))
        info = engine.read(rgb, square)
        return {
            "exp": _validate_expression_matrix(info["exp"][0].detach().cpu().float().tolist()),
            "rot": [float(info["pitch"]), float(info["yaw"]), float(info["roll"])],
            "crop_square": [int(square[0]), int(square[1]), int(square[2])],
        }
    finally:
        if auto_offload:
            engine.offload()


def captured_photo_recipe(name: str, frame_info: dict[str, Any], label: str = "", description: str = "", include_head_pose: bool = False) -> dict[str, Any]:
    """Serialize one captured photo expression as a portable reusable preset."""
    clean_name = _capture_key(name) or "captured"
    recipe = {
        "format": CAPTURE_FORMAT,
        "version": 1,
        "kind": "photo",
        "name": clean_name,
        "label": str(label or name or clean_name),
        "en": str(description or f"the captured facial expression '{label or name or clean_name}'"),
        "head_motion": bool(include_head_pose),
        "exp": _validate_expression_matrix(frame_info.get("exp")),
    }
    if include_head_pose:
        rot = frame_info.get("rot") or [0.0, 0.0, 0.0]
        recipe["rot"] = [float(rot[0]), float(rot[1]), float(rot[2])]
        if not all(math.isfinite(number) for number in recipe["rot"]):
            raise ValueError("captured expression rot must contain only finite numbers")
    return recipe


def parse_captured_expression(payload: Any) -> dict[str, Any] | None:
    """Parse and validate a capture preset from JSON text or an already-decoded object."""
    if payload is None:
        return None
    if isinstance(payload, str):
        if not payload.strip():
            return None
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"captured_expression_json is invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("captured_expression_json must contain one captured expression object")
    if payload.get("format") != CAPTURE_FORMAT:
        raise ValueError(f"captured expression format must be {CAPTURE_FORMAT}")
    if payload.get("kind") != "photo":
        raise ValueError("only photo captured expressions are currently supported")
    recipe = dict(payload)
    recipe["name"] = _capture_key(recipe.get("name")) or "captured"
    recipe["label"] = str(recipe.get("label") or recipe["name"])
    recipe["exp"] = _validate_expression_matrix(recipe.get("exp"))
    recipe["head_motion"] = bool(recipe.get("head_motion"))
    if recipe["head_motion"]:
        rot = recipe.get("rot") or [0.0, 0.0, 0.0]
        if not isinstance(rot, list) or len(rot) != 3:
            raise ValueError("captured expression rot must be a three-number array")
        recipe["rot"] = [float(rot[0]), float(rot[1]), float(rot[2])]
        if not all(math.isfinite(number) for number in recipe["rot"]):
            raise ValueError("captured expression rot must contain only finite numbers")
    return recipe


def captured_expression_aliases(recipe: dict[str, Any] | None) -> set[str]:
    if not recipe:
        return set()
    return {"captured", _capture_key(recipe.get("name")), _capture_key(recipe.get("label"))} - {""}


def captured_expression_matches(recipe: dict[str, Any] | None, expression: str) -> bool:
    return bool(recipe) and _capture_key(expression) in captured_expression_aliases(recipe)


class ExpressionFaceEditor:
    """One prepared source portrait; renders expressions without resampling identity."""

    def __init__(self, image_hwc_float: torch.Tensor, crop_factor: float = 1.7):
        self.engine = FE.ENGINE
        tensor = image_hwc_float[0] if image_hwc_float.dim() == 4 else image_hwc_float
        self.source_tensor = tensor[..., :3].detach().cpu().clamp(0, 1).float()
        self.source_rgb = (self.source_tensor * 255).byte().numpy()
        self.psi = self.engine.prepare(self.source_rgb, float(crop_factor))
        self.pipe = self.engine.nets()

    def _motion(self, p: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        source = self.psi.x_s_info
        expression = torch.zeros_like(source["exp"])
        rotation = FE.expression_offsets(
            expression,
            float(p.get("blink", 0.0)),
            float(p.get("eyebrow", 0.0)),
            float(p.get("wink", 0.0)),
            float(p.get("pupil_x", 0.0)),
            float(p.get("pupil_y", 0.0)),
            float(p.get("aaa", 0.0)),
            float(p.get("eee", 0.0)),
            float(p.get("woo", 0.0)),
            float(p.get("smile", 0.0)),
            float(p.get("pitch", 0.0)),
            -float(p.get("yaw", 0.0)),
            float(p.get("roll", 0.0)),
        )
        for index, axis, value in p.get("kp", []):
            expression[0, int(index), int(axis)] += float(value)
        return expression, rotation

    def _decode(self, expression_delta: torch.Tensor, rotation_delta: torch.Tensor) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("[CharacterDesigner] expression transfer requires opencv-python-headless; install CosmicCrafter-H3-Studio's requirements and restart ComfyUI")
        source = self.psi.x_s_info
        source_expression = source["exp"].clone() + source["kp"]
        rotation = FE.rotation_matrix(
            source["pitch"] + rotation_delta[0],
            source["yaw"] + rotation_delta[1],
            source["roll"] + rotation_delta[2],
        )
        keypoints = source["scale"] * ((source_expression + expression_delta) @ rotation) + source["t"]
        keypoints = self.pipe.stitching(self.psi.x_s_user, keypoints)
        output = self.pipe.warp_decode(self.psi.f_s_user, self.psi.x_s_user, keypoints)
        return self.pipe.parse_output(output["out"])[0]

    def render_crop_captured(self, expression_absolute: list[list[float]], rotation_delta: tuple[float, float, float] = (0.0, 0.0, 0.0), strength: float = 1.0) -> np.ndarray:
        """Render captured absolute expression coefficients on this source face.

        LivePortrait reads expression as absolute coefficients. Replacing the
        source coefficients with the captured coefficients makes the result
        independent of how expressive the target anchor happened to be. Point 5
        x/y is kept from the target face, matching H3MD's capture behavior, so
        the capture does not drag the target face off its own center.
        """
        source = self.psi.x_s_info
        expression_delta = torch.zeros_like(source["exp"])
        captured = torch.tensor(expression_absolute, dtype=expression_delta.dtype, device=expression_delta.device).view_as(expression_delta)
        difference = captured - source["exp"]
        difference[0, 5, 0:2] = 0
        expression_delta += difference * float(strength)
        rotation = torch.tensor([float(value) * float(strength) for value in rotation_delta], dtype=torch.float32)
        return self._decode(expression_delta, rotation)

    def render_captured(self, recipe: dict[str, Any], strength: float = 1.0) -> np.ndarray:
        rotation_delta = (0.0, 0.0, 0.0)
        if recipe.get("head_motion") and recipe.get("rot"):
            source = self.psi.x_s_info
            captured_rotation = recipe["rot"]
            source_rotation = [float(source["pitch"]), float(source["yaw"]), float(source["roll"])]
            rotation_delta = tuple(float(captured_rotation[index]) - float(source_rotation[index]) for index in range(3))
        return self.paste(self.render_crop_captured(recipe["exp"], rotation_delta, strength))

    def render_crop(self, left: dict[str, Any], right: dict[str, Any]) -> np.ndarray:
        head = {name: left.get(name, 0.0) for name in HEAD}
        left = dict(left, **head)
        right = dict(right, **head)
        left_expression, rotation = self._motion(left)
        if _same(left, right):
            return self._decode(left_expression, rotation)
        right_expression, _ = self._motion(right)
        left_crop = self._decode(left_expression, rotation).astype(np.float32)
        right_crop = self._decode(right_expression, rotation).astype(np.float32)
        width = left_crop.shape[1]
        x = np.arange(width, dtype=np.float32)
        middle, feather = width * 0.5, width * 0.06
        mix = np.clip((x - (middle - feather)) / (2 * feather), 0, 1)[None, :, None]
        return np.clip(left_crop * (1 - mix) + right_crop * mix, 0, 255).astype(np.uint8)

    def paste(self, crop: np.ndarray) -> np.ndarray:
        height, width = self.psi.src_rgb.shape[:2]
        full = cv2.warpAffine(crop, self.psi.crop_trans_m, (width, height), cv2.INTER_LINEAR)
        out = self.psi.mask_ori * full + (1 - self.psi.mask_ori) * self.psi.src_rgb
        return np.clip(out, 0, 255).astype(np.uint8)

    def render(self, left: dict[str, Any], right: dict[str, Any]) -> np.ndarray:
        return self.paste(self.render_crop(left, right))

    def face_mask(self) -> np.ndarray:
        return np.clip(self.psi.mask_ori[..., 0], 0, 1).astype(np.float32)


def image_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb.astype(np.float32) / 255.0)[None].float()


@serialized_expression_operation
def render_expression(image: torch.Tensor, expression: str, strength: float = 1.0, crop_factor: float = 1.7, style_index: int = 0, captured_expression: Any = None, auto_offload: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Render one expression on one IMAGE tensor item.

    Returns ``(image, face_mask, metadata)``.  The neutral expression returns the
    source pixels unchanged: warping and decoding neutral would only lose detail.
    """
    key = str(expression or "neutral").strip().lower()
    captured = parse_captured_expression(captured_expression)
    if _capture_key(key) == "captured" and captured is None:
        raise ValueError("expression 'captured' requires captured_expression_json from Expression Capture")
    try:
        editor = ExpressionFaceEditor(image, crop_factor)
        if captured_expression_matches(captured, key):
            if float(strength) == 0.0:
                rgb = editor.source_rgb.copy()
            else:
                rgb = editor.render_captured(captured, strength)
            description = str(captured.get("en") or captured.get("label") or "captured expression")
            recipe_source = "captured"
        else:
            left, right, description, recipe_source = expression_recipe(key, style_index)
            left = scaled(left, strength)
            right = scaled(right, strength)
            if key == "neutral" or float(strength) == 0.0:
                rgb = editor.source_rgb.copy()
            else:
                rgb = editor.render(left, right)
        metadata = {
            "expression": key,
            "recipe_source": recipe_source,
            "description": description,
            "strength": float(strength),
            "crop_factor": float(crop_factor),
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
        }
        if recipe_source == "captured":
            metadata["captured_name"] = str(captured.get("name") or "captured")
            metadata["captured_head_motion"] = bool(captured.get("head_motion"))
        return image_to_tensor(rgb), torch.from_numpy(editor.face_mask())[None].float(), metadata
    finally:
        if auto_offload:
            FE.ENGINE.offload()


@serialized_expression_operation
def render_expression_batch(image: torch.Tensor, expressions: list[str], strength: float = 1.0, crop_factor: float = 1.7, style_index: int = 0, captured_expression: Any = None, auto_offload: bool = True) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Render several expressions from one prepared source portrait."""
    captured = parse_captured_expression(captured_expression)
    if any(_capture_key(expression) == "captured" for expression in expressions) and captured is None:
        raise ValueError("expression 'captured' requires captured_expression_json from Expression Capture")
    try:
        editor = ExpressionFaceEditor(image, crop_factor)
        frames: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        metadata: list[dict[str, Any]] = []
        mask = torch.from_numpy(editor.face_mask())[None].float()
        for expression in expressions:
            key = str(expression or "neutral").strip().lower()
            uses_capture = captured_expression_matches(captured, key)
            if uses_capture:
                if float(strength) == 0.0:
                    rgb = editor.source_rgb.copy()
                else:
                    rgb = editor.render_captured(captured, strength)
                description = str(captured.get("en") or captured.get("label") or "captured expression")
                recipe_source = "captured"
            else:
                left, right, description, recipe_source = expression_recipe(key, style_index)
                left = scaled(left, strength)
                right = scaled(right, strength)
                if key == "neutral" or float(strength) == 0.0:
                    rgb = editor.source_rgb.copy()
                else:
                    rgb = editor.render(left, right)
            frames.append(image_to_tensor(rgb))
            masks.append(mask.clone())
            item = {
                "expression": key,
                "recipe_source": recipe_source,
                "description": description,
                "strength": float(strength),
                "crop_factor": float(crop_factor),
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
            }
            if uses_capture:
                item["captured_name"] = str(captured.get("name") or "captured")
                item["captured_head_motion"] = bool(captured.get("head_motion"))
            metadata.append(item)
        return torch.cat(frames, dim=0), torch.cat(masks, dim=0), metadata
    finally:
        if auto_offload:
            FE.ENGINE.offload()
