# Third-party notices

## H3 Continuity Studio (vendored)

The `h3_continuity/` package, `mcp_adapter/`, `skills/`, `docs/continuity/`,
`guide/`, `examples/continuity/`, `tests/h3c/`, and `tools/h3c/` directories
are vendored from ComfyUI-H3-Continuity-Studio
(https://github.com/KadoBOT/ComfyUI-H3-Continuity-Studio), MIT License,
copyright (c) 2026 H3 Continuity contributors. See `VENDORED.md` for the
pinned commit and `h3_continuity/LICENSE` for the license text. The Apache
License 2.0 copy at `APACHE-2.0.txt` covers the adapted MiniMax H3
Singularity prompt-writing specification in `h3_continuity/story_prompts.py`.

Attribution carried over from upstream THIRD_PARTY_NOTICES.md:

- `h3_continuity/story_prompts.py` shot-writing guidance is adapted from the
  MiniMax H3 Singularity prompt-writing specification by WarmBloodAban
  (Apache-2.0; upstream model card at revision af671d9).
- `h3_continuity/check_frames.py` texture measure is a NumPy port of
  `texture_band_rms` from ComfyUI-MiniMaxH3-PrefixStream by knoic (MIT).
- Paired context noise, audio feather, take ratings/lineage, per-box video
  windows: ideas from the same PrefixStream project.
- H3 Sigmas Tail: independent implementation of an idea from
  ComfyUI-H3-Motion-Context by NikoDemon80 (GPL-3.0); contains none of that
  project's code.
- `h3_continuity/h3_guide/` prompt guides and MiniMax H3 model weights are
  NOT included; they carry their own terms (see `h3_guide/NOTICE`).

## This pack

CosmicCrafter-H3-Studio runtime code is GPL-3.0-only (see LICENSE).

## Character Designer

`character_designer/` combines separately attributed upstream bodies of
work inside this GPL-3.0-only package:

- The interactive 3D Poser editor, browser control-pass renderer, mannequin
  assets, and aligned control-pack backend are adapted from an upstream
  Apache-2.0 3D pose-editor codebase. See
  `character_designer/UPSTREAM-3D-POSER-LICENSE.txt`. Bundled
  MakeHuman-derived body assets remain CC0 as documented in
  `character_designer/assets/characters/README.md`.
- The sheet vocabulary, prompt planner, layout/compositor, frame picking, and
  face-blur logic in `character_designer/sheetlib/` are vendored from
  5tar5ystem-MMH3-Character-Sheet-Builder
  (https://github.com/The5toryofthe5ecret5tar5ystem/5tar5ystem-MMH3-Character-Sheet-Builder),
  GPL-3.0, copyright upstream contributors. See
  `character_designer/sheetlib/NOTICE-5TAR5YSTEM.txt` and
  `character_designer/sheetlib/LICENSE-5TAR5YSTEM.txt`. The ComfyUI node
  wrappers in `character_designer/sheet_nodes.py` are modular adaptations for
  this GPL package and intentionally do not reproduce the upstream monolithic
  node or web application.
- The expression-transfer engine in `character_designer/expression_engine/`
  is adapted from H3MD Expression Studio, AGPL-3.0, with license/notice files
  retained in that directory. It includes MIT-licensed LivePortrait network
  code and the MIT-licensed OpenCV YuNet detector. LivePortrait model weights
  are not vendored; a pinned upstream revision is downloaded on first use into
  ComfyUI's `models/liveportrait` folder and verified by SHA-256.
- The visual planner's pose, view, and expression icons are original inline
  SVG/interface geometry created for this package. No upstream planner bitmap
  artwork is vendored.
- Photo-to-pose support dynamically uses optional user-installed Ultralytics
  YOLO pose weights/runtime and optional DepthAnything V2 ONNX weights with
  `onnxruntime`. None of those packages or weights are vendored by this
  repository; users must obtain them from their upstream sources and comply
  with the corresponding licenses.

## Absorbed nodes

- `h3_facefix.py` (`PixelAIH3FaceSizeFade`) is a faithful port of the node
  from ComfyUI-H3-FaceFix-PixelAILabs
  (https://github.com/Pixelailabs/ComfyUI-H3-FaceFix-PixelAILabs), MIT
  License, copyright (c) 2026 PixelAI Labs. Node id, behaviour and the
  example workflow (`examples/PixelAI_H3_FaceFix.json`) are kept identical
  so upstream workflows resolve unchanged. The workflow itself depends on
  third-party packs that are NOT vendored: ComfyUI-H3-FaceRefine
  (Carasibana), MaskVidExperiments (drozbay), ComfyUI-VOSR2 (ylchen333),
  ComfyUI-KJNodes (kijai), ComfyUI-VideoHelperSuite (Kosinkadink) and
  ComfyUI-Impact-Subpack (ltdrdata); each carries its own licence.
