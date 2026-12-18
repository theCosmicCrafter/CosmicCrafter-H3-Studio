"""HTTP routes for the Character Designer embedded 3D Poser.

The editor iframe is browser-rendered and posts aligned PNG/control passes here.
Routes are unique to Character Designer so this pack can coexist with the
standalone Poser3D package.
"""

import base64
import os
import re
from io import BytesIO

import server
from aiohttp import web
from PIL import Image

import folder_paths

from .poser_node import CharacterDesigner3DPoser

base_dir = os.path.dirname(os.path.realpath(__file__))
_REGISTERED = False


def register() -> bool:
    """Register static asset and editor-state routes once."""
    global _REGISTERED
    if _REGISTERED:
        return True
    app = server.PromptServer.instance.app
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
    setattr(app, "_character_designer_routes_registered", True)
    _REGISTERED = True
    return True


@server.PromptServer.instance.routes.post("/CharacterDesigner")
async def character_designer_post(request):
    try:
        data = await request.json()
        if "image_base64" not in data:
            return web.json_response({"status": "error", "message": "Missing image_base64"}, status=400)
        pose = data["image_base64"]
        bg = data.get("background_base64") or ""
        node_id = str(data.get("node_id") or "")
        scene_metadata = CharacterDesigner3DPoser.normalize_scene_metadata(
            data.get("scene") if "scene" in data else data.get("scene_json", {})
        )
        control_bundle = data.get("control_bundle") if isinstance(data.get("control_bundle"), dict) else None
        if node_id:
            CharacterDesigner3DPoser.store_node_state(node_id, pose, bg, scene_metadata, control_bundle)
        else:
            CharacterDesigner3DPoser.latest_pose_b64 = pose
            CharacterDesigner3DPoser.latest_bg_b64 = bg
            CharacterDesigner3DPoser.latest_scene_metadata = scene_metadata
            CharacterDesigner3DPoser.latest_control_bundle = CharacterDesigner3DPoser.normalize_control_bundle(control_bundle)
        return web.json_response({"status": "success", "message": "Images and scene metadata synchronized with node memory"})
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@server.PromptServer.instance.routes.get("/CharacterDesigner/GLBStatus")
async def character_designer_glb_status(request):
    filepath = os.path.join(base_dir, "assets", "models", "last_loaded.glb")
    return web.json_response({"exists": os.path.exists(filepath)})


@server.PromptServer.instance.routes.post("/CharacterDesigner/SaveInput")
async def character_designer_save_input(request):
    try:
        data = await request.json()
        image_base64 = data.get("image_base64")
        if not image_base64:
            return web.json_response({"status": "error", "message": "Missing image_base64"}, status=400)
        input_dir = folder_paths.get_input_directory()
        filepath = os.path.join(input_dir, "character_designer_pose.png")
        base64_data = re.sub(r"^data:image/.+;base64,", "", image_base64)
        image_bytes = base64.b64decode(base64_data)
        img = Image.open(BytesIO(image_bytes))
        img.save(filepath)
        return web.json_response({"status": "success", "message": "Saved to /input/ successfully!"})
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@server.PromptServer.instance.routes.post("/CharacterDesigner/UploadGLB")
async def character_designer_upload_glb(request):
    try:
        reader = await request.multipart()
        field = await reader.next()
        if field.name != "file":
            return web.json_response({"status": "error", "message": "No file field sent in the form"}, status=400)
        filename = (field.filename or "").lower()
        if not filename.endswith((".glb", ".gltf")):
            return web.json_response({"status": "error", "message": "Only .glb or .gltf files are supported"}, status=400)
        if request.content_length and request.content_length > 256 * 1024 * 1024:
            return web.json_response({"status": "error", "message": "Model upload exceeds the 256 MiB limit"}, status=413)
        filepath = os.path.join(base_dir, "assets", "models", "last_loaded.glb")
        with open(filepath, "wb") as handle:
            while True:
                chunk = await field.read_chunk()
                if not chunk:
                    break
                handle.write(chunk)
        return web.json_response({"status": "success", "message": "GLB upload processed", "url": "/character_designer_assets/models/last_loaded.glb"})
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@server.PromptServer.instance.routes.post("/CharacterDesigner/ClearGLB")
async def character_designer_clear_glb(request):
    try:
        filepath = os.path.join(base_dir, "assets", "models", "last_loaded.glb")
        if os.path.exists(filepath):
            os.remove(filepath)
        return web.json_response({"status": "success", "message": "Temporary file deleted successfully!"})
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=500)
