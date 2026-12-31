"""HTTP routes for the Character Designer embedded 3D Poser.

The editor iframe is browser-rendered and posts aligned PNG/control passes here.
Routes are unique to Character Designer so this pack can coexist with the
standalone Poser3D package.
"""

import asyncio
import base64
import os
import re
import tempfile
from io import BytesIO

from PIL import Image

from .pose_estimator import estimate_pose_from_base64
from .poser_node import CharacterDesigner3DPoser

base_dir = os.path.dirname(os.path.realpath(__file__))
_REGISTERED = False
_RETRY_SCHEDULED = False
_MAX_GLB_BYTES = 256 * 1024 * 1024


def _schedule_registration_retry():
    global _RETRY_SCHEDULED
    if _RETRY_SCHEDULED:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            return
    if loop.is_closed():
        return
    _RETRY_SCHEDULED = True

    def attempt_register():
        global _RETRY_SCHEDULED
        _RETRY_SCHEDULED = False
        register()

    loop.call_later(0.5, attempt_register)


def register() -> bool:
    """Register static asset and editor-state routes once."""
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        import folder_paths
        import server
        from aiohttp import web
    except ImportError:
        return False

    instance = getattr(server.PromptServer, "instance", None)
    if instance is None:
        _schedule_registration_retry()
        return False

    app = instance.app
    if getattr(app, "_character_designer_routes_registered", False):
        _REGISTERED = True
        return True

    os.makedirs(os.path.join(base_dir, "input_3d"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "assets", "models"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "assets", "objects"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "assets", "characters"), exist_ok=True)

    app.add_routes([
        web.static("/character_designer_ui", os.path.join(base_dir, "frontend")),
        web.static("/character_designer_assets", os.path.join(base_dir, "assets")),
    ])

    routes = instance.routes

    @routes.post("/CharacterDesigner")
    async def character_designer_post(request):
        try:
            data = await request.json()
            if "image_base64" not in data or not isinstance(data["image_base64"], str):
                return web.json_response({"status": "error", "message": "Missing image_base64"}, status=400)
            pose = data["image_base64"]
            bg = data.get("background_base64") or ""
            if not isinstance(bg, str):
                return web.json_response({"status": "error", "message": "Invalid background_base64"}, status=400)
            if len(pose) > CharacterDesigner3DPoser.MAX_BASE64_CHARS or len(bg) > CharacterDesigner3DPoser.MAX_BASE64_CHARS:
                return web.json_response({"status": "error", "message": "Image payload exceeds safety limit"}, status=413)
            node_id = str(data.get("node_id") or "")
            scene_metadata = CharacterDesigner3DPoser.normalize_scene_metadata(
                data.get("scene") if "scene" in data else data.get("scene_json", {})
            )
            control_bundle = data.get("control_bundle") if isinstance(data.get("control_bundle"), dict) else None
            control_mode = str(data.get("control_mode") or "single_pose")
            revision = data.get("state_revision")
            if node_id:
                accepted = CharacterDesigner3DPoser.store_node_state(node_id, pose, bg, scene_metadata, control_bundle, control_mode, revision)
            else:
                accepted = CharacterDesigner3DPoser.store_latest_state(pose, bg, scene_metadata, control_bundle, control_mode, revision)
            if not accepted:
                return web.json_response({"status": "stale", "message": "A newer scene state has already been synchronized", "state_revision": CharacterDesigner3DPoser.current_state_revision(node_id)})
            return web.json_response({"status": "success", "message": "Images and scene metadata synchronized with node memory", "control_mode": CharacterDesigner3DPoser.current_control_mode(node_id)})
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)

    @routes.get("/CharacterDesigner/Status")
    async def character_designer_status(request):
        node_id = str(request.rel_url.query.get("node_id", "") or "")
        return web.json_response(CharacterDesigner3DPoser.describe_node_state(node_id))

    @routes.get("/CharacterDesigner/GLBStatus")
    async def character_designer_glb_status(request):
        filepath = os.path.join(base_dir, "assets", "models", "last_loaded.glb")
        return web.json_response({"exists": os.path.exists(filepath)})

    @routes.post("/CharacterDesigner/SaveInput")
    async def character_designer_save_input(request):
        try:
            data = await request.json()
            image_base64 = data.get("image_base64")
            if not image_base64 or not isinstance(image_base64, str):
                return web.json_response({"status": "error", "message": "Missing image_base64"}, status=400)
            if len(image_base64) > CharacterDesigner3DPoser.MAX_BASE64_CHARS:
                return web.json_response({"status": "error", "message": "Image payload exceeds safety limit"}, status=413)
            input_dir = folder_paths.get_input_directory()
            filepath = os.path.join(input_dir, "character_designer_pose.png")
            base64_data = re.sub(r"^data:image/.+;base64,", "", image_base64)
            image_bytes = base64.b64decode(base64_data, validate=True)
            with Image.open(BytesIO(image_bytes)) as img:
                img.save(filepath)
            return web.json_response({"status": "success", "message": "Saved to /input/ successfully!"})
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)

    @routes.post("/CharacterDesigner/UploadGLB")
    async def character_designer_upload_glb(request):
        tmp_path = None
        try:
            reader = await request.multipart()
            field = await reader.next()
            if field is None or field.name != "file":
                return web.json_response({"status": "error", "message": "No file field sent in the form"}, status=400)
            filename = (field.filename or "").lower()
            if not filename.endswith((".glb", ".gltf")):
                return web.json_response({"status": "error", "message": "Only .glb or .gltf files are supported"}, status=400)
            if request.content_length and request.content_length > _MAX_GLB_BYTES:
                return web.json_response({"status": "error", "message": "Model upload exceeds the 256 MiB limit"}, status=413)
            models_dir = os.path.join(base_dir, "assets", "models")
            filepath = os.path.join(models_dir, "last_loaded.glb")
            fd, tmp_path = tempfile.mkstemp(prefix="last_loaded-", suffix=".tmp", dir=models_dir)
            total_bytes = 0
            with os.fdopen(fd, "wb") as handle:
                while True:
                    chunk = await field.read_chunk()
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _MAX_GLB_BYTES:
                        return web.json_response({"status": "error", "message": "Model upload exceeds the 256 MiB limit"}, status=413)
                    handle.write(chunk)
            os.replace(tmp_path, filepath)
            tmp_path = None
            return web.json_response({"status": "success", "message": "GLB upload processed", "url": "/character_designer_assets/models/last_loaded.glb"})
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @routes.post("/CharacterDesigner/ClearGLB")
    async def character_designer_clear_glb(request):
        try:
            filepath = os.path.join(base_dir, "assets", "models", "last_loaded.glb")
            if os.path.exists(filepath):
                os.remove(filepath)
            return web.json_response({"status": "success", "message": "Temporary file deleted successfully!"})
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)

    @routes.post("/CharacterDesigner/EstimatePose")
    async def character_designer_estimate_pose(request):
        try:
            data = await request.json()
            image_base64 = data.get("image_base64")
            if not image_base64 or not isinstance(image_base64, str):
                return web.json_response({"status": "error", "message": "Missing image_base64"}, status=400)
            if len(image_base64) > CharacterDesigner3DPoser.MAX_BASE64_CHARS:
                return web.json_response({"status": "error", "message": "Image payload exceeds safety limit"}, status=413)
            result = await asyncio.to_thread(
                estimate_pose_from_base64,
                image_base64,
                CharacterDesigner3DPoser.MAX_BASE64_CHARS,
            )
            return web.json_response({"status": "success", **result})
        except ValueError as e:
            return web.json_response({"status": "error", "message": str(e)}, status=400)
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)

    @routes.post("/CharacterDesigner/SheetPack")
    async def character_designer_sheet_pack(request):
        try:
            data = await request.json()
            node_id = str(data.get("node_id") or "")
            sheet_pack = data.get("sheet_pack")
            if not isinstance(sheet_pack, dict):
                return web.json_response({"status": "error", "message": "Missing sheet_pack object"}, status=400)
            raw_frames = sheet_pack.get("frames")
            if not isinstance(raw_frames, list) or not raw_frames:
                return web.json_response({"status": "error", "message": "sheet_pack.frames must be a non-empty list"}, status=400)
            if len(raw_frames) > 64:
                return web.json_response({"status": "error", "message": "sheet_pack.frames exceeds 64-frame limit"}, status=400)
            stored, accepted, reject_reason = CharacterDesigner3DPoser.try_store_sheet_pack(
                node_id,
                sheet_pack,
                CharacterDesigner3DPoser.MAX_POSE_CACHE_BYTES,
                data.get("state_revision"),
            )
            if not stored:
                return web.json_response({"status": "error", "message": "sheet_pack contained no valid image passes"}, status=400)
            if not accepted and reject_reason == "stale":
                return web.json_response({"status": "stale", "message": "A newer scene state has already been synchronized", "state_revision": CharacterDesigner3DPoser.current_state_revision(node_id), "frame_count": len(stored["frames"]), "preset": stored["preset"]})
            if not accepted:
                return web.json_response({"status": "error", "message": "sheet_pack payload exceeds memory limit"}, status=413)
            return web.json_response({
                "status": "success",
                "frame_count": len(stored["frames"]),
                "preset": stored["preset"],
            })
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)

    @routes.post("/CharacterDesigner/ClearSheetPack")
    async def character_designer_clear_sheet_pack(request):
        try:
            data = await request.json() if request.can_read_body else {}
            node_id = str((data or {}).get("node_id") or "")
            accepted = CharacterDesigner3DPoser.clear_sheet_pack(node_id, (data or {}).get("state_revision"))
            if not accepted:
                return web.json_response({"status": "stale", "message": "A newer sheet pack has already been synchronized", "state_revision": CharacterDesigner3DPoser.current_state_revision(node_id)})
            return web.json_response({"status": "success"})
        except Exception as e:
            return web.json_response({"status": "error", "message": str(e)}, status=500)

    setattr(app, "_character_designer_routes_registered", True)
    _REGISTERED = True
    return True
