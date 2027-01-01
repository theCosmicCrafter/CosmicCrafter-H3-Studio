"""MiniMax H3 Motion Context / MultiRef / latent-masking custom nodes.

Also vendors the H3 Continuity authoring layer (MIT, upstream
ComfyUI-H3-Continuity-Studio @ 16cc1779): its 19 V3 nodes and the Character
Designer V3 nodes are bridged into the active node mappings below, its
``/h3c/*`` routes self-register here, and its Studio frontend ships under
``js/`` alongside this pack's own extensions.

ComfyUI provides ``folder_paths`` before loading custom nodes.  Keeping the
package import harmless when that module is absent lets the repository's
standalone CPU/static tests run without pretending a full ComfyUI installation
is available.
"""

try:
    import folder_paths as _folder_paths  # noqa: F401
except ModuleNotFoundError:
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}
else:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from .h3_continuity import routes as _h3c_routes
    _h3c_routes.register()
    from .character_designer import routes as _character_designer_routes
    _character_designer_routes.register()

    # ComfyUI's loader currently takes the V1 lane and returns before calling
    # comfy_entrypoint whenever NODE_CLASS_MAPPINGS exists. The executor and
    # object-info layers already understand V3 ComfyNode classes in that same
    # mapping, so register the V3 schema IDs explicitly to keep both lanes visible.
    from .h3_continuity.extension import H3C_NODE_CLASSES
    from .character_designer.poser_node import CHARACTER_DESIGNER_NODE_CLASSES
    for _node_cls in [*H3C_NODE_CLASSES, *CHARACTER_DESIGNER_NODE_CLASSES]:
        _schema = _node_cls.GET_SCHEMA()
        NODE_CLASS_MAPPINGS[_schema.node_id] = _node_cls
        if _schema.display_name:
            NODE_DISPLAY_NAME_MAPPINGS[_schema.node_id] = _schema.display_name

WEB_DIRECTORY = "./js"


async def comfy_entrypoint():
    """V3 extension surface: H3C_* and CharacterDesigner* nodes (V1 mappings coexist)."""
    from .h3_continuity.extension import comfy_entrypoint as _ep
    return await _ep()


__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
    "comfy_entrypoint",
]
