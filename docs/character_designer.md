# Character Designer

Character Designer is the character-focused section of CosmicCrafter H3 Studio. Despite living in the H3 Studio pack, the sheet planner/composer nodes are **model-agnostic and backend-independent**. With no MODEL/CLIP/VAE connected, the planners are lightweight planning nodes: they produce prompts, cell plans, control data, layout JSON, and finished composite images that can be wired into whichever generation backend the user prefers. When all three optional diffusion inputs are connected, the same planner node can instead render its selected cells internally in one concise batch and output the finished sheet directly.

The suite still avoids forcing a monolithic character-sheet pattern. Integrated batch rendering is optional; pose sheets, expression sheets, frame selection, privacy preprocessing, 3D pose control, disk-backed rendering, and final compositing remain modular nodes so advanced graphs can run parallel branches, sequential passes, retries, custom seeds, or backend-specific controls.

## Node groups

| Node | Purpose |
| --- | --- |
| **Character Designer \| 3D Poser** | Embedded large-preview Three.js posing/scene editor. Outputs the composed render, background, scene metadata, prompt hint, dimensions, and one in-memory `control_pack`. |
| **Character Designer \| Control Pack Expander** | Expands `control_pack` only when needed into aligned shaded mesh, exact OpenPose, depth, normals, color ID, object masks, alpha, keypoints, and manifest JSON. This keeps the main editor node compact and its preview large. |
| **Character Designer \| Pose Control Batch Builder** | Collects ordinary Poser `control_pack` outputs, or expands a captured turntable/13-pose sheet pack inside one Poser control pack, into one aligned IMAGE batch for exact internal-batch pose control. |
| **Character Designer \| Pose Mask Selector** | Selects one object/body mask from the 3D Poser mask batch. |
| **Character Designer \| Keypoint Formatter** | Formats exact projected keypoints as JSON or `POSE_KEYPOINT` for pose-control ecosystems. |
| **Character Designer \| Region Composer** | Builds color-region layout/control images from object masks for regional prompting or region-aware backends. |
| **Character Designer \| Control Pack Info** | Reports dimensions, pass availability, object order, people count, and recommended control use. |
| **Character Designer \| Pose Sheet Planner** | Plans pose/view sheets and can optionally batch-render them internally when MODEL/CLIP/VAE are connected. Default `pose_sheet + all_13 + front_only` produces all 13 supported poses as separate cells. `view_sheet` and `pose_view_matrix` are also available. |
| **Character Designer \| Expression Sheet Planner** | Plans emotion sheets independently of pose sheets, with the same optional internal batch mode. Presets cover 6 basic, 12 extended, or all 22 expressions. |
| **Character Designer \| Cell Prompt Selector** | Selects one cell prompt from a planner so multiple generation branches can render cells in parallel or sequence. Also exposes that cell's planned width/height and crop-aware negative prompt. |
| **Character Designer \| Cell Image Assembler** | Collects one-frame outputs from numbered cell slots into one correctly ordered IMAGE batch for the composer. |
| **Character Designer \| Sheet Composer** | Composites one generated image per cell into a captionable character sheet. |
| **Character Designer \| Sheet Cell Extractor** | Crops one panel, or a uniform grid of panels, back out of a composed or one-pass sheet for reuse as references. |
| **Character Designer \| Cell Image Saver** | Persists one finished cell image plus manifest under `output/CharacterDesignerSheets/<sheet>/cells` so branches can finish independently or across separate queue runs. |
| **Character Designer \| Saved Cell Batch Loader** | Reloads saved cell images in planned cell order for recomposition without re-rendering. |
| **Character Designer \| Frame Picker** | Picks the settled/last/sharpest/manual frame from an image batch before compositing. |
| **Character Designer \| Reference Privacy Blur** | Blurs detected faces in non-identity references so clothing, body, pose, or backdrop references do not import a second identity. |

## Architecture

```text
3D Poser
  ├─ pose/background images -> reference/edit/backend nodes
  ├─ prompt_hint ───────────> Pose Sheet Planner pose_guidance (optional)
  └─ control_pack ──────────> Control Pack Expander -> control planes/masks/keypoints

Pose Sheet Planner ─────┬─ no model inputs: prompt/layout planning only
                        ├─ optional MODEL+CLIP+VAE -> internal per-cell batch -> finished sheet_image
                        ├─ sheet_prompt -> one-pass generation -> Sheet Composer
Expression Planner ─────┘
       └─ cells_json -> Cell Prompt Selector(s) -> independent generation branches
                           -> Frame Picker(s) -> Sheet Composer
```

The pose sheet and expression sheet do not share execution state. They can be queued together, arranged in parallel branches, or chained one after another.

## Visual planner interface

Both sheet planners open with an embedded visual planner rather than a long list of mode/set controls. The original widgets remain the canonical workflow values; the interface only writes them. Hidden duplicates such as `pose_set`, `custom_poses`, `view_set`, `custom_views`, layout, dimensions, captions, fit, and medium are therefore still serialized into the workflow and passed unchanged to backend execution. There is no second planner state file or separate execution path.

The interface provides:

- shaded faceted-mannequin view artwork, shaded pose glyphs, and expression cards;
- pose-sheet mode tabs for poses, views, and matrices;
- preset dropdowns plus manual custom selection;
- live selected-cell counts, including matrix cross-products;
- an interactive cell inspector for cell index, ID, planned pixel dimensions, and labels;
- Layout, Style, Prompts, and Settings tabs that expose the canonical text, negative-prompt, reference, sheet-name, layout, dimension, caption, backdrop, composer-color, fit, prompt-serialization, and internal-batch controls without showing duplicate raw widgets;
- an exact-geometry layout preview derived from the same rows, columns, padding, gaps, captions, and aspect calculations used by the backend compositor, with mannequin artwork as a visual guide;
- batch disk-cache controls for long runs (`off`, `save_cells`, `resume_and_save`).

Selecting a preset stores that preset in the canonical widget. Changing any card stores an ordered comma-separated custom list in the corresponding custom-key widget. Wide nodes use the full-width planner layout; narrow nodes use one scrollable column. A plan larger than the backend's 64-cell cap is called out in the footer rather than silently truncated. Batch width, height, base seed, steps, CFG, sampler, scheduler, fixed/per-cell seed behavior, native reference mode, pose-control strength/timestep range, reference encoder, and disk-cache mode are exposed in Settings. The batch widgets append after the original planner widgets so old positional serialized workflows remain compatible.

## Pose-sheet modes

**Pose Sheet Planner** has three modes:

| Mode | Result |
| --- | --- |
| `pose_sheet` | Selected poses in the first selected view. Default: all 13 poses in the front view. |
| `view_sheet` | Selected views in a neutral pose, suitable for turnaround/reference sheets. |
| `pose_view_matrix` | Cross-product of selected views/poses, capped at 64 cells. |

Available pose keys:

`neutral`, `a-pose`, `t-pose`, `sitting`, `kneeling`, `crouching`, `lying`, `walking`, `contrapposto`, `hands-on-hips`, `arms-crossed`, `reach-camera`, `hair-touch`

Useful view presets include `front_only`, `core_4_views`, `classic_13_views`, `all_safe_views`, and `custom`. Custom lists accept comma- or newline-separated keys. Detail/body-part keys include `hands`, `eyes`, `legs`, `torso`, `chest`, `mouth`, `feet`, `breasts`, `groin`, and `butt`, so a batch can contain exactly the selected mix rather than an all-or-nothing preset.

## Expression sheets

The expression planner is separate by design. Default `basic_6` contains:

`neutral`, `smile`, `surprised`, `anger`, `crying`, `fear`

`extended_12` adds common acting/emotion states. `all_22` exposes the complete upstream expression vocabulary. Custom comma/newline-separated expression keys are supported.

## Prompt styles

Both planners support:

- `model_agnostic` — plain natural-language sheet prompt suitable for Flux, SDXL, Krea, Anima, Ming, H3 image, and other backends.
- `h3_structured` — MiniMax-style structured sections inherited from the 5tar5ystem planner for users who want H3-shaped prompting.

Reference roles are optional. `plain_roles` writes model-neutral sentences such as “Reference 1 supplies face and hair.” `h3_tags` additionally enables `<Picture N>` ownership language for H3-style reference conditioning.

## Workflow templates

`workflows/CharacterDesigner_Modular_Sheet_Template.json` is a validated modular two-cell skeleton. The red/blue **Empty Image** nodes are placeholders: replace each one with the generation branch for that cell, using the matching selector's prompt, negative prompt, width, and height. The template shows the intended selector → branch → assembler → composer → extractor chain without forcing any diffusion backend.

The package also includes backend-ready checkpoint workflows. They use ordinary ComfyUI checkpoint loading, text encoding, exact-size latents, KSampler, and VAE decode nodes rather than a bundled black-box sampler. Those checkpoint graphs are compatibility/starting-point templates, not the recommended current-generation path. For Flux3, Qwen Image, Ming, MOSS, Krea2, and other componentized backends, keep the model, text encoder, VAE, latent type, sampling shift, steps, and CFG matched to that backend's native component stack. The integrated Flux3 Klein workflows below are the current concrete reference implementations.

| Workflow | Use |
| --- | --- |
| `CharacterDesigner_IntegratedBatch_Flux3Klein_13Pose.json` | Recommended concise production path: seven nodes total. Flux3 Klein UNet/CLIP/VAE connect directly into one Pose Sheet Planner; the planner internally renders all 13 selected pose cells in order and outputs the finished sheet plus the individual cell batch. |
| `CharacterDesigner_IntegratedBatch_Flux3Klein_MixMatch.json` | Concise arbitrary-selection example: one queue run generates only the selected `legs`, `torso`, `hands`, and `face` cells, then composes them. Use the visual cards to mix any supported poses, views, expressions, or matrix subsets instead of running all-or-nothing bundles. |
| `CharacterDesigner_IntegratedBatch_Flux3Klein_FullCharacter.json` | Concise full-character example: eight nodes total. One queue run shares the same Flux3 model components across a body/detail planner (`face`, `hands`, `chest`, `torso`, `legs`, `feet`, `breasts`, `groin`, `butt`) and an independent basic-six expression planner, saving one detail sheet and one expression sheet. |
| `CharacterDesigner_OnePass_Sheet_Checkpoint.json` | Generate the whole sheet in one sampler pass at the exact planned sheet dimensions, then extract the uniform panels. |
| `CharacterDesigner_OnePass_Sheet_Flux3Klein_Example.json` | Simple current-generation one-pass Flux3 Klein workflow. This is the easiest path and closest to the original character-sheet workflow: one exact-size latent, one sampler pass, one final sheet. Captions default off because small diffusion-generated text is usually illegible. The tradeoff is weaker pose/grid/identity control because the diffusion model must preserve the whole sheet layout itself. Use the parallel workflow only when independent per-cell control, retries, seeds, or control inputs matter. |
| `CharacterDesigner_PoseSheet_13Cell_Parallel_Checkpoint.json` | Render all 13 pose cells as independent branches with per-cell prompts, dimensions, seeds, disk saving, ordered assembly, composition, and extraction. |
| `CharacterDesigner_PoseSheet_13Cell_Parallel_Flux3Klein_Example.json` | Current-generation Flux3 Klein example of the same 13-cell parallel graph. It uses componentized UNET/CLIP/VAE loading, the Qwen3-VL Flux3 text encoder, exact 16-pixel-aligned 624×672 cell latents, a fixed shared seed, 16 steps, CFG 1, and euler/simple sampling. It is a starting point, not a promise of exact identity or pose adherence. |
| `CharacterDesigner_Matrix52_Flux3Klein_Pass1_Front.json` through `Pass4_Butt.json` | Advanced exact-control 52-cell pose/view matrix generation. Run all four 13-cell passes in any order. They share one `sheet_name`, use fixed 624×960 portrait cells, and save collision-free cell images to disk. |
| `CharacterDesigner_Matrix52_Flux3Klein_Recompose.json` | After all four matrix passes finish, load the 52 saved cells in matrix order and compose one 13-column by 4-row sheet, one row per view, without re-rendering. |
| `CharacterDesigner_ExpressionSheet_6Cell_Parallel_Checkpoint.json` | Render the basic six expressions as an independent parallel expression sheet. |
| `CharacterDesigner_Sequential_Cell_Render_Checkpoint.json` | Render one selected `cell_index` per queue run and save it to the sheet's disk store; increment the index between runs. |
| `CharacterDesigner_Sheet_Recompose_From_Disk.json` | Reload a completed sequential disk store, compose the sheet, and extract panels without re-rendering. |
| `CharacterDesigner_Poser_Guided_OnePass_Checkpoint.json` | Wire 3D Poser prompt guidance and control planes into a one-pass sheet skeleton; click **Send to node** in the Poser before queueing. |
| `CharacterDesigner_PoserControlledBatch_Krea2.json` | Browser-validated concise GUI graph: two large-preview Poser nodes -> Pose Control Batch Builder -> one internally batched Pose Sheet Planner using the Krea2 OpenPose control LoRA. Pose the embedded Poser nodes and click **Send to node** before queueing. |
| `CharacterDesigner_3DPoser_Batch_Flux3Klein.json` | Poser-guided Flux3 Klein batch reference with control-pass previews, showing how the embedded Poser, Control Pack Expander, Pose Control Batch Builder, and internal planner batch fit together. |

“Parallel” means independent graph branches with independent settings. ComfyUI's scheduler still decides how much GPU work can run at once.

## Integrated batch, one-pass, and external per-cell rendering

### Integrated concise batch

Connect `MODEL`, `CLIP`, and `VAE` to the planner to enable internal batch rendering. The planner loops through exactly the selected cells inside one node execution, samples them in order, decodes them, composes the sheet, and returns `sheet_image`, `cell_images`, and `batch_report_json` in addition to the ordinary planning outputs. Disconnect all three diffusion inputs to return to lightweight planning mode. Connect only some of them and execution fails with a clear missing-input error rather than silently choosing the wrong mode.

Internal batch mode is intentionally simple and backend-agnostic: it uses ComfyUI's core sampler API and does not load models itself. `fixed` seed mode reuses the same noise for identity continuity; `per_cell` increments the base seed when more variation is wanted. `batch_cache_mode` (`off`, `save_cells`, `resume_and_save`) lets long internal batches checkpoint finished cells to `output/CharacterDesignerSheets/<sheet_name>/cells` and resume without re-rendering completed cells. It supports one shared pose-control path for the batch, but not independently varied per-cell LoRAs, retries, or mixed sampler/backend settings; use the modular external-branch workflows for those advanced cases.

### Native reference-conditioned identity

Flux3 Klein supports multi-reference latent conditioning natively; no FaceID/InstantID/PuLID-style SD1.5 identity adapter is required. Internal batch mode exposes this through `reference_images`, `batch_reference_mode`, and `batch_reference_end_percent`:

- `off` keeps the prompt/fixed-seed-only behavior.
- `user` encodes connected IMAGE references through the VAE and addresses them in the prompt as `<ref_image_0>`, `<ref_image_1>`, and so on.
- `first_cell` uses the first generated reference-eligible cell as the identity anchor for later cells, so a sheet can self-anchor without a separate reference graph.
- `user_and_first_cell` combines both anchors.

`batch_reference_end_percent` releases the visual reference after the early denoise range. A value around `0.35` is the validated starting point: it preserves identity while restoring expression freedom. At `1.0`, the reference remains active for the whole denoise and can freeze the reference expression, pose, or framing. Native visual references carry composition as well as identity, so they are automatically skipped for tightly cropped no-head detail views (`chest`, `hands`, `legs`, `torso`, `feet`, `breasts`, `groin`, `butt`); those crops rely on the shared character prompt, fixed seed, and crop-aware negatives instead of importing a face or portrait framing back into the crop. Reference conditioning is backend-specific metadata understood by Flux3 Klein. Other backends may ignore it; use external adapter branches when a backend requires one.

### Exact Poser-driven body control

The lightweight Poser integration stays separate from the full Poser 3D project: the embedded editor only emits scene/control data, and H3 Studio consumes it. For exact per-cell body control, connect each Poser node's `control_pack` output to **Pose Control Batch Builder** in the same order as the planned cells, choose the pass expected by the backend (`openpose` is the usual starting point), then connect `control_images` to the Pose Sheet Planner's `pose_control_images` input.

The planner supports two backend-independent control routes:

- `controlnet` applies a connected backend-appropriate ControlNet/Control LoRA object using ComfyUI's advanced control-conditioning semantics. Flux-family workflows require this route for strict spatial pose/prop-layout adherence; suitable external Flux ControlNet repos include [`Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0`](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0) and [`InstantX/FLUX.1-dev-Controlnet-Union`](https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union).
- `reference` sends each aligned control image through the backend's native reference-latent path. This is the practical route for Krea2/Kontext-style edit adapters that consume OpenPose maps as structural references rather than classic CONTROL_NET objects. On Flux3 Klein without a ControlNet, reference-only mode is best treated as identity/pose guidance rather than strict spatial enforcement.
- `auto` uses a connected ControlNet when one exists and otherwise uses the reference path; `both` is available for experimental backends that benefit from both signals.

The Krea2 example requires the external Ostris Krea2 edit-node pack plus the Krea2 Turbo UNet, OpenPose control LoRA, Qwen3-VL Krea2 text encoder, and Qwen Image VAE named in the workflow; H3 Studio wires and batches those components but does not bundle or lock you to them. `pose_control_map_mode=cell_order` expects one control image per planned cell. `repeat_first` applies one pose everywhere. `canonical_pose_order` expects controls in the canonical 13-pose order and is useful when a matrix repeats poses across multiple views. The controls are resized proportionally to each cell's render rectangle and center-cropped only if the capture and render aspect ratios differ. This preserves proportions but not necessarily the full camera framing; match the Poser capture aspect ratio to the batch cell aspect ratio when hands, props, or other edge details must remain exact. For Krea2 pose control, use the Ostris edit model patch with **`kv_cache` enabled** and the OpenPose control LoRA around weight 0.8-1.0; upstream validation shows `kv_cache` disabled causes blotchy artifacts and weaker pose adherence. Kontext-friendly cell sizes near one megapixel, such as 1024×1024 or 1248×832, are the safest quality baseline. Structural visual references use the separate `pose_control_start_percent`/`pose_control_end_percent` timestep range, independent of the identity reference release range; the same start/end percentages also apply to the classic ControlNet route.

### Identity-preserving expression transfer

The Expression Sheet Planner also has a backend-independent `transfer` mode. Instead of independently diffusing every expression, it prepares one source portrait once and geometrically transfers the selected expressions from that same face, so cross-cell identity is exact by construction. The neutral cell reuses the source pixels unchanged rather than losing detail through an unnecessary resynthesis pass.

Two source modes are available:

- `generated_neutral` uses the connected diffusion backend once to create a neutral anchor, then transfers every selected expression from that anchor. This is the concise generated-character path.
- `connected_reference` uses the first connected `reference_images` item as the portrait anchor. This path does not require `MODEL`, `CLIP`, or `VAE` at all, so it also works as a lightweight expression-sheet renderer for an existing character image.

`transfer_strength` scales the expression vectors, `transfer_crop_factor` controls how much face/hair context is included, and `transfer_style` selects the A/B expression variation. The core smile/anger/crying recipes use calibrated face-part controls (brow knit/raise, cheek lift, mouth-corner direction, lip pressure, eye narrowing) rather than the raw upstream wardrobe values, which were too ambiguous for still sheets. Transfer mode requires a view containing the whole face (`face`, `portrait`, or `portrait-three-quarter`); eye-only and mouth-only crops remain diffusion-mode views. **Character Designer | Expression Transfer** exposes the same renderer as a standalone node with image, face-mask, and JSON-report outputs.

**Character Designer | Expression Capture** reads the actual 21×3 LivePortrait expression coefficients from one photo or one frame in an IMAGE batch. Its `expression_json` output is a portable captured-expression preset; connect it to the planner's `captured_expression_json` input or to standalone Expression Transfer, then use `captured` or the capture's custom name in `custom_expressions`. Unlike slider recipes, captured expressions replace the target face's coefficients rather than adding source-relative offsets, so the target anchor does not need to be perfectly neutral. Point 5 x/y remains target-relative, matching the upstream capture behavior, so the capture does not drag the face off center. Enable `save_preset` to write the preset under ComfyUI's `user/character_designer/expression_presets` folder; **Character Designer | Expression Preset** can reload it in later workflows. `include_head_pose` is optional and off by default because facial-expression transfer is usually desired without copying the source photo's head pitch/yaw/roll.

`transfer_refine_mode` optionally applies a low-denoise image-to-image pass after geometric transfer when `MODEL`, `CLIP`, and `VAE` are connected. `non_neutral` refines only expression cells and leaves the neutral anchor exact; `all` refines every cell. `transfer_refine_denoise` controls the tradeoff: lower values preserve identity/framing, while higher values give the backend more freedom to synthesize tears, teeth, pores, and other detail the geometric renderer cannot invent. Refinement also adds expression-aware positive targets and negative constraints: non-crying cells are explicitly steered toward dry eyes/cheeks, crying cells toward visible tears, and non-smiling cells away from smile drift. Non-crying refinement uses a landmark-aware mouth-region mask so teeth/mouth detail can improve while the eye region remains geometrically exact. Crying uses tightly bounded mouth/eye/brow regions plus narrow vertical tear channels; ahego and captured expressions use mouth/eye/brow detail regions without invented tear channels, all inside LivePortrait's face paste region, never a whole-frame mask, and the refined pixels are composited back onto the geometric transfer so armor, hair, lighting, background, framing, and the non-expression facial regions remain anchored. The generic reference-latent identity anchor was removed after live A/B validation showed that it suppresses expression change when active and adds no protection when inactive: exact pixel compositing is the correct anchor for this generic-backend path. This reduces identity drift and cross-expression contamination without changing the user workflow, including at CFG 1 where negatives alone may have little effect. The concise Flux3 Klein workflow enables `non_neutral` at `0.50`; refinement defaults off for backward compatibility and is skipped with an explicit report reason when diffusion inputs are absent.

Concise examples are included: `CharacterDesigner_ExpressionTransfer_ConnectedReference.json` (three nodes, no diffusion inputs), `CharacterDesigner_ExpressionCapture_Reuse.json` (capture one source expression, save it as a preset, and apply it in the same sheet run), `CharacterDesigner_ExpressionTransfer_Flux3Klein.json` (six nodes, generated neutral anchor plus low-denoise expression refinement), and `CharacterDesigner_ExpressionTransfer_Single.json` (standalone one-expression transfer).

The current transfer renderer is a compact LivePortrait keypoint/warping engine. On first use it downloads the official LivePortrait safetensors into ComfyUI's `models/liveportrait` folder; the Hugging Face revision and SHA-256 hashes are pinned so corrupted or substituted weights fail closed. That makes it portable across diffusion backends and very strong for identity, pose geometry, eye closure, brow motion, mouth shape, and head movement. Its remaining limitation is detail synthesis: tears, tongue geometry, pores, and other features absent from the source are exactly what the optional refinement pass is for. Flux3/Klein reference attention controls are optional backend-specific enhancements, not a dependency of the transfer path.

Purpose-trained expression editors were evaluated before choosing this architecture. MagicFace is the closest currently usable open model for photorealistic human closeups because it combines relative action-unit control, identity conditioning, and explicit background/pose conditioning; an upstream sample runs successfully in ComfyUI's modern Python environment. It is not a universal replacement here: it requires tightly aligned 512×512 face crops and additional parsing/pose preprocessing, is human/photo-centric rather than anime or non-humanoid, carries several gigabytes of SD1.5-era weights, and its action units do not directly synthesize tears. Arc2Face's Expression Adapter is strong for identity-preserving face generation but less exact for editing an existing sheet cell, while Microsoft VASA's disentangled face latent system has no usable public implementation. The correct backend-independent design is therefore the implemented hybrid: LivePortrait supplies cross-style geometric expression deformation, generic diffusion is restricted to anatomical detail synthesis and exact compositing, and a purpose-trained realistic-human backend can remain a future optional addition rather than a required dependency.

Every planner outputs:

| Output | Use |
| --- | --- |
| `sheet_prompt` | Feed one image-generation branch for a one-pass sheet. |
| `cells_json` | Feed one or more **Cell Prompt Selector** nodes for exact per-cell prompts. |
| `layout_json` | Feed **Sheet Composer** to preserve the planned layout. |
| `cell_count`, `rows`, `columns` | Graph inspection/control metadata. |
| `negative_prompt` | Feed the backend's negative-conditioning input. Positive prompts keep negative text out by default; enable `embed_negative_in_prompt` only for backends with no negative-conditioning input. Detail cells carry crop-aware per-cell negatives inside `cells_json`: no-head crops reject face/head/full-body framing, while the explicitly selected anatomy crops also reject clothing so those cards do not contradict themselves. Detail prompts also lead with their exact crop, omit head-only identity clauses (while retaining body/skin/clothing/body-hair continuity), and end with positive spatial crop constraints (for example, collarbone-to-waist chest framing, feet-only framing, or rear-buttocks-only framing) so portrait-oriented identity wording cannot pull a face back into those cells. |
| `sheet_width`, `sheet_height` | Feed exact one-pass latent dimensions. For per-cell branches, use each selector's own `width` and `height` instead. |

### One-pass pattern

```text
Planner.sheet_prompt -> prompt encode -> image sampler -> Sheet Composer
Planner.cells_json  --------------------------------------^
Planner.layout_json --------------------------------------^
```

For a one-pass generation there is usually only one already-composited image, so **Sheet Composer is optional** in that path. Use it when you want a normalized/captioned board or when the backend produced panels as separate images.

### Parallel per-cell pattern

```text
cells_json -> Cell Prompt Selector 0 -> generation branch 0 -> Frame Picker -> Cell Image Assembler cell_01
cells_json -> Cell Prompt Selector 1 -> generation branch 1 -> Frame Picker -> Cell Image Assembler cell_02
...
Cell Image Assembler.images -> Sheet Composer.images
```

ComfyUI does not dynamically loop ordinary nodes, so parallel branches are created explicitly. This is intentional: seeds, models, LoRAs, control inputs, and sampling settings can differ per cell. **Cell Prompt Selector** supports lookup by `cell_index` or `cell_id`. **Cell Image Assembler** keeps the graph explicit while preventing accidental batch-order mistakes: numbered slots map to planned cell numbers, multi-frame cell outputs are rejected until **Frame Picker** chooses one frame, contiguous-slot checking catches skipped branches, and `size_mismatch_mode` (`error`, `pad_to_max`, `fit_first`, `stretch_to_first`) handles mixed-dimension layouts such as `hero-left`. Disable `require_contiguous` only when intentionally omitting cells.

For sequential or resumable operation, insert **Cell Image Saver** after each generation branch. It writes one image plus a small manifest to `output/CharacterDesignerSheets/<sheet-name>/cells`. Manifest identity comes from the planned cell ID, not only its pass-local index, so separate pose/view passes can contribute to one larger matrix without overwriting each other. After the independent branches or queue runs finish, use **Saved Cell Batch Loader** with the final matrix `cells_json`; it reloads every cell in planned order and feeds **Sheet Composer** without re-rendering. Set the planner's `sheet_name` when multiple characters or independent sheets coexist so their stores cannot collide. The loader fails closed when cells are missing; `black_placeholder` is available only for intentional partial/in-progress sheets.

A 13×4 pose/view matrix is 52 cells. Do not connect it directly to the ordinary 13-branch parallel example: that graph can only generate 13 cells in one queue run. Use the four Matrix52 pass workflows and then the Matrix52 recompose workflow, or split the matrix into smaller sheets.

Use the selector's `width` and `height` outputs where the backend accepts dynamic sizing. Each output is the exact planned panel rectangle, not the whole sheet size.

## Extracting panels for references

**Sheet Cell Extractor** uses `layout_json` geometry to crop panels back out of a composed sheet or a correctly sized one-pass generated sheet:

- `single_cell` extracts one planned panel by `cell_index` or `cell_id`.
- `all_uniform_batch` extracts every panel when all rectangles have the same dimensions, as in ordinary grid layouts.
- `include_caption_band` is off by default so references contain the image rather than the compositor's label text.

The sheet image resolution must match the `layout_json` dimensions unless `scale_to_image` is enabled for upscaled/resized sheets. This fail-closed check prevents silently cropping the wrong regions after a resize. Mixed-size `hero-left` sheets can be extracted with `single_cell` or with `all_uniform_batch` plus `non_uniform_mode` (`pad_to_max` / `resize_to_first`); uniform grids can be extracted as one batch.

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

The Poser dock includes **Capture Pack** presets for aligned multi-angle turntables, four core poses, or the full 13-pose sheet. The captured sheet pack travels inside the same `control_pack` output; **Pose Control Batch Builder** automatically expands it into one control image per frame, so `canonical_pose_order` can map the full 13-pose batch onto matching planner cells. Capture the pack and click **Send to node** before queueing.

**Photo → Pose** matches the mannequin to a reference photo entirely through local inference when optional user-supplied packages/weights are installed. The feature looks for Ultralytics YOLO pose weights such as `yolo11s-pose.pt` or `yolo11n-pose.pt` under ComfyUI's `models` directory, and optionally uses DepthAnything V2 ONNX weights plus `onnxruntime` for approximate forward/back depth. These optional dependencies and weights are not bundled; if they are absent the button reports that pose estimation is unavailable and the rest of the Poser still works. A photo can also be dragged onto the viewport.

## Reference Privacy Blur

Use this before feeding non-identity references into a character pipeline. For example, a full-body outfit photo can supply clothing without also supplying the photographed person's face. The node uses the YOLO face detector (`models/ultralytics/bbox/face_yolov8m.pt`) when available and automatically falls back to the bundled OpenCV YuNet detector when YOLO is absent.

By default, if neither detector is available or detection fails, the original image passes through with a warning, matching the upstream safety policy. Enable `strict` when a missing blur should fail the graph instead.

## Provenance and licensing

The 3D Poser is adapted from an upstream Apache-2.0 3D pose-editor codebase and retains its license/notice. The pure sheet vocabulary, prompt planner, layout/compositor, frame picker, and face-blur logic are vendored from the GPL-3.0 5tar5ystem MMH3 Character Sheet Builder. The expression-transfer engine is adapted from H3MD Expression Studio (AGPL-3.0) and includes the MIT-licensed LivePortrait network code and OpenCV YuNet detector; its license texts/notices are in `character_designer/expression_engine/`. GPLv3 and AGPLv3 are explicitly compatible for combined works, but the AGPL network-source requirement can apply when a modified combined work is offered for remote network interaction; redistribution must preserve both license notices and corresponding-source obligations. The visual planner icons are original inline SVG/interface geometry created for this package, and no upstream planner bitmap artwork is vendored. Other attribution is in `THIRD_PARTY_NOTICES.md` and `character_designer/sheetlib/NOTICE-5TAR5YSTEM.txt`.

## Current boundaries

- Integrated batch rendering is deliberately concise, not a replacement for every advanced graph: it does not expose independently varied per-cell LoRAs, ControlNets, IP-Adapters, retries, or mixed backend settings. One shared pose-control mechanism can be applied across the batch through Poser control images plus either a ControlNet object or native structural references. Native identity reference images are shared across the batch rather than independently varied per cell.
- The composer expects one image per planned cell for the classic external composite path; **Cell Image Assembler** is the supported in-graph ordering node, while **Cell Image Saver** + **Saved Cell Batch Loader** are the supported sequential/resumable path.
- Expression sheets are intentionally separate rather than merged into the 13-pose sheet.
- Expression transfer preserves identity and face geometry but is not a detail-synthesis model. Use `transfer_refine_mode` for tears, tongue geometry, pores, teeth, and other absent high-frequency features; geometric capture can reproduce expression motion across identities, but it cannot invent mouth/teeth detail that was never present in a closed-mouth target anchor. A future parametric-3D control-reference path can improve geometry further but is not required for the current hybrid.
- Expression capture requires a detectable humanlike face in the selected frame. It extracts one frame at a time; video-file decoding should happen through ComfyUI's normal video/frame loading nodes before capture.
- H3-specific RefMod export and the upstream monolithic web app are not copied into this integration.
- Face-blur detection uses the local YOLO face model when present and otherwise falls back to the bundled YuNet detector.
