# Character Designer

Character Designer is the character-focused section of CosmicCrafter H3 Studio. Despite living in the H3 Studio pack, the sheet planner/composer nodes are **model-agnostic**: they do not load or sample MiniMax H3, Flux, SDXL, Krea, Anima, or any other diffusion model. They produce prompts, cell plans, control data, and finished composite images that can be wired into whichever generation backend the user prefers.

The suite deliberately avoids the monolithic character-sheet pattern. Pose sheets, expression sheets, frame selection, privacy preprocessing, 3D pose control, and final compositing are separate nodes so they can run in parallel branches or sequential graph sections.

## Node groups

| Node | Purpose |
| --- | --- |
| **Character Designer \| 3D Poser** | Embedded large-preview Three.js posing/scene editor. Outputs the composed render, background, scene metadata, prompt hint, dimensions, and one in-memory `control_pack`. |
| **Character Designer \| Control Pack Expander** | Expands `control_pack` only when needed into aligned shaded mesh, exact OpenPose, depth, normals, color ID, object masks, alpha, keypoints, and manifest JSON. This keeps the main editor node compact and its preview large. |
| **Character Designer \| Pose Mask Selector** | Selects one object/body mask from the 3D Poser mask batch. |
| **Character Designer \| Keypoint Formatter** | Formats exact projected keypoints as JSON or `POSE_KEYPOINT` for pose-control ecosystems. |
| **Character Designer \| Region Composer** | Builds color-region layout/control images from object masks for regional prompting or region-aware backends. |
| **Character Designer \| Control Pack Info** | Reports dimensions, pass availability, object order, people count, and recommended control use. |
| **Character Designer \| Pose Sheet Planner** | Plans pose/view sheets. Default `pose_sheet + all_13 + front_only` produces all 13 supported poses as separate cells. `view_sheet` and `pose_view_matrix` are also available. |
| **Character Designer \| Expression Sheet Planner** | Plans emotion sheets independently of pose sheets. Presets cover 6 basic, 12 extended, or all 22 expressions. |
| **Character Designer \| Cell Prompt Selector** | Selects one cell prompt from a planner so multiple generation branches can render cells in parallel or sequence. |
| **Character Designer \| Sheet Composer** | Composites one generated image per cell into a captionable character sheet. |
| **Character Designer \| Frame Picker** | Picks the settled/last/sharpest/manual frame from an image batch before compositing. |
| **Character Designer \| Reference Privacy Blur** | Blurs detected faces in non-identity references so clothing, body, pose, or backdrop references do not import a second identity. |

## Architecture

```text
3D Poser
  ├─ pose/background images -> reference/edit/backend nodes
  ├─ prompt_hint ───────────> Pose Sheet Planner pose_guidance (optional)
  └─ control_pack ──────────> Control Pack Expander -> control planes/masks/keypoints

Pose Sheet Planner ─────┐
                        ├─ sheet_prompt -> one-pass generation -> Sheet Composer
Expression Planner ─────┘
       └─ cells_json -> Cell Prompt Selector(s) -> independent generation branches
                           -> Frame Picker(s) -> Sheet Composer
```

The pose sheet and expression sheet do not share execution state. They can be queued together, arranged in parallel branches, or chained one after another.

## Pose-sheet modes

**Pose Sheet Planner** has three modes:

| Mode | Result |
| --- | --- |
| `pose_sheet` | Selected poses in the first selected view. Default: all 13 poses in the front view. |
| `view_sheet` | Selected views in a neutral pose, suitable for turnaround/reference sheets. |
| `pose_view_matrix` | Cross-product of selected views/poses/expressions, capped at 24 cells. |

Available pose keys:

`neutral`, `a-pose`, `t-pose`, `sitting`, `kneeling`, `crouching`, `lying`, `walking`, `contrapposto`, `hands-on-hips`, `arms-crossed`, `reach-camera`, `hair-touch`

Useful view presets include `front_only`, `core_4_views`, `classic_13_views`, `all_safe_views`, and `custom`. Custom lists accept comma- or newline-separated keys.

## Expression sheets

The expression planner is separate by design. Default `basic_6` contains:

`neutral`, `smile`, `surprised`, `anger`, `crying`, `fear`

`extended_12` adds common acting/emotion states. `all_22` exposes the complete upstream expression vocabulary. Custom comma/newline-separated expression keys are supported.

## Prompt styles

Both planners support:

- `model_agnostic` — plain natural-language sheet prompt suitable for Flux, SDXL, Krea, Anima, Ming, H3 image, and other backends.
- `h3_structured` — MiniMax-style structured sections inherited from the 5tar5ystem planner for users who want H3-shaped prompting.

Reference roles are optional. `plain_roles` writes model-neutral sentences such as “Reference 1 supplies face and hair.” `h3_tags` additionally enables `<Picture N>` ownership language for H3-style reference conditioning.

## One-pass versus per-cell rendering

Every planner outputs:

| Output | Use |
| --- | --- |
| `sheet_prompt` | Feed one image-generation branch for a one-pass sheet. |
| `cells_json` | Feed one or more **Cell Prompt Selector** nodes for exact per-cell prompts. |
| `layout_json` | Feed **Sheet Composer** to preserve the planned layout. |
| `cell_count`, `rows`, `columns` | Graph inspection/control metadata. |

### One-pass pattern

```text
Planner.sheet_prompt -> prompt encode -> image sampler -> Sheet Composer
Planner.cells_json  --------------------------------------^
Planner.layout_json --------------------------------------^
```

For a one-pass generation there is usually only one already-composited image, so **Sheet Composer is optional** in that path. Use it when you want a normalized/captioned board or when the backend produced panels as separate images.

### Parallel per-cell pattern

```text
cells_json -> Cell Prompt Selector 0 -> generation branch 0 -> Frame Picker -> Sheet Composer image 1
cells_json -> Cell Prompt Selector 1 -> generation branch 1 -> Frame Picker -> Sheet Composer image 2
...
```

ComfyUI does not dynamically loop ordinary nodes, so parallel branches are created explicitly. This is intentional: seeds, models, LoRAs, control inputs, and sampling settings can differ per cell. Use the user's preferred image-batch/combine nodes to merge branch outputs into one batch in cell order before **Sheet Composer**. For sequential operation, reuse the same generation branch and collect outputs in order before the composer.

## 3D Poser integration

**Character Designer | 3D Poser** is the embedded browser editor. Its main node stays compact so the viewport remains large. Connect its `control_pack` output to **Character Designer | Control Pack Expander** when a workflow needs exact control planes; those planes are the parts only a 3D scene can know:

- exact projected OpenPose skeletons, without a detector;
- linear camera depth fitted to the actual meshes;
- camera-space normals;
- shaded mesh renders for 3D-pose adapters;
- object ID/color and per-object masks;
- structured keypoint and scene metadata.

Downstream ControlNet, adapter, regional prompting, IP-Adapter/reference, and sampler nodes remain user-selectable. Character Designer does not force one diffusion backend. Camera focal length/framing is scene-relevant; aperture, vignette, chromatic aberration, and distortion are visual reference effects and are excluded from control-pass capture.

Graphs created with the initial monolithic-output integration need one manual migration: add **Control Pack Expander**, connect `control_pack`, and reconnect the former control-plane outputs from the expander. New graphs should use the compact main Poser outputs by default.

The Poser `prompt_hint` output can connect to either planner's optional `pose_guidance` input. For exact pose transfer, prefer connecting the Poser's visual/keypoint controls to the generation backend as well; prompt text alone is not exact pose control.

## Reference Privacy Blur

Use this before feeding non-identity references into a character pipeline. For example, a full-body outfit photo can supply clothing without also supplying the photographed person's face. The node uses the same YOLO face detector convention as the upstream 5tar5ystem pack: `models/ultralytics/bbox/face_yolov8m.pt` when available.

By default a missing detector or detection failure passes the original image through and reports a warning, matching the upstream safety policy. Enable `strict` when a missing blur should fail the graph instead.

## Provenance and licensing

The 3D Poser is adapted from the Apache-2.0 NodeRig/ComfyUI-3D-Pose-Editor codebase and retains its license/notice. The pure sheet vocabulary, planner, layout/compositor, frame picker, and face-blur logic are vendored from the GPL-3.0 5tar5ystem MMH3 Character Sheet Builder. H3 Studio is GPL-3.0-only, so the combined package is license-compatible; attribution is in `THIRD_PARTY_NOTICES.md` and `character_designer/sheetlib/NOTICE-5TAR5YSTEM.txt`.

## Current boundaries

- The planners do not sample images themselves; connect the prompts to the desired backend.
- The composer expects one image per planned cell for the classic composite path.
- Expression sheets are intentionally separate rather than merged into the 13-pose sheet.
- H3-specific RefMod export and the upstream monolithic web app are not copied into this first integration.
- Face-blur detection is optional and depends on the local YOLO face model being present.
