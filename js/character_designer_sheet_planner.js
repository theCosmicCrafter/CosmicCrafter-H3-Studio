import { app } from "../../scripts/app.js";

const POSES = [
  ["neutral", "Neutral"], ["a-pose", "A-pose"], ["t-pose", "T-pose"],
  ["sitting", "Sitting"], ["kneeling", "Kneeling"], ["crouching", "Crouching"],
  ["lying", "Lying"], ["walking", "Walking"], ["contrapposto", "Contrapposto"],
  ["hands-on-hips", "Hands on hips"], ["arms-crossed", "Arms crossed"],
  ["reach-camera", "Reach to camera"], ["hair-touch", "Hand through hair"],
].map(([key, label]) => ({ key, label }));

const VIEWS = [
  ["face", "Face"], ["portrait", "Portrait"], ["portrait-three-quarter", "Portrait ¾"],
  ["front", "Front"], ["three-quarter", "Body ¾"], ["profile", "Side"],
  ["profile-left", "Side left"], ["profile-right", "Side right"], ["back", "Back"],
  ["three-quarter-right", "Body ¾ right"], ["three-quarter-back", "Back ¾"],
  ["face-profile", "Head profile"], ["face-profile-left", "Head left"], ["face-profile-right", "Head right"],
  ["face-three-quarter", "Head ¾"], ["head-back", "Back of head"],
  ["high-angle", "High angle"], ["low-angle", "Low angle"], ["over-shoulder", "Over shoulder"],
  ["hands", "Hands"], ["eyes", "Eyes"], ["legs", "Legs"], ["torso", "Torso"], ["chest", "Chest"], ["mouth", "Mouth"], ["feet", "Feet"],
  ["breasts", "Breasts"], ["groin", "Groin"], ["butt", "Butt"],
].map(([key, label]) => ({ key, label }));

const VIEW_VARIANT_AXIS = {
  front: "pose", "three-quarter": "pose", "three-quarter-right": "pose", profile: "pose",
  "profile-left": "pose", "profile-right": "pose", "three-quarter-back": "pose", back: "pose",
  "high-angle": "pose", "low-angle": "pose", "over-shoulder": "pose",
  face: "expression", portrait: "expression", "portrait-three-quarter": "expression",
  "face-profile": "expression", "face-profile-left": "expression", "face-profile-right": "expression",
  "face-three-quarter": "expression", eyes: "expression", mouth: "expression",
};

const EXPRESSIONS = [
  ["neutral", "Neutral"], ["smile", "Smile"], ["smirk", "Smirk"], ["frown", "Frown"],
  ["anger", "Anger"], ["fear", "Fear"], ["surprised", "Surprised"], ["embarrassed", "Embarrassed"],
  ["crying", "Crying"], ["closed-eyes", "Eyes closed"], ["lips-parted", "Lips parted"], ["laugh", "Laugh"],
  ["pout", "Pout"], ["wink", "Wink"], ["disgust", "Disgust"], ["determined", "Determined"],
  ["pain", "Pain"], ["aroused", "Aroused"], ["pleasure", "Pleasure"], ["orgasm", "Orgasm"],
  ["tongue-out", "Tongue out"], ["ahego", "Ahego"],
].map(([key, label]) => ({ key, label }));

const POSE_PRESETS = {
  all_13: POSES.map(x => x.key),
  basic_5: ["neutral", "a-pose", "t-pose", "sitting", "walking"],
  action_6: ["walking", "crouching", "kneeling", "contrapposto", "reach-camera", "hair-touch"],
};
const VIEW_PRESETS = {
  front_only: ["front"],
  core_4_views: ["front", "three-quarter", "profile", "back"],
  classic_13_views: ["face", "face-profile", "face-three-quarter", "portrait", "portrait-three-quarter", "head-back", "front", "three-quarter", "profile", "back", "hands", "feet", "legs"],
  all_safe_views: VIEWS.map(x => x.key).filter(key => !["breasts", "groin", "butt"].includes(key)),
};
const EXPRESSION_PRESETS = {
  basic_6: ["neutral", "smile", "surprised", "anger", "crying", "fear"],
  extended_12: ["neutral", "smile", "smirk", "frown", "anger", "fear", "surprised", "embarrassed", "crying", "laugh", "pout", "determined"],
  all_22: EXPRESSIONS.map(x => x.key),
};
const MAX_SHEET_CELLS = 64;
const MEDIUM_OPTIONS = [
  ["match", "Match reference"], ["photo", "Photographic"], ["cinematic", "Cinematic"], ["cgi", "CGI"],
  ["render3d", "3D render"], ["cartoon", "Cartoon"], ["anime", "Anime"], ["comic", "Comic"],
  ["painting", "Painting"], ["watercolour", "Watercolour"], ["pixel", "Pixel art"], ["none", "No medium instruction"],
];
const ASPECTS = ["3:4", "9:16", "2:3", "1:1", "4:3", "3:2", "16:9", "21:9"];
const COMMON_HIDDEN_WIDGETS = [
  "character_description", "negative_prompt", "reference_roles", "reference_style", "prompt_style",
  "embed_negative_in_prompt", "sheet_name",
  "batch_width", "batch_height", "batch_seed", "batch_steps", "batch_cfg", "batch_sampler", "batch_scheduler", "batch_seed_mode", "batch_reference_mode", "batch_reference_end_percent", "batch_cache_mode",
];
const HIDDEN_POSE_WIDGETS = [
  ...COMMON_HIDDEN_WIDGETS,
  "sheet_mode", "pose_set", "custom_poses", "view_set", "custom_views", "medium",
  "pose_control_images", "pose_control_net", "pose_control_method", "pose_control_map_mode", "pose_control_strength", "pose_control_start_percent", "pose_control_end_percent", "pose_reference_encoder",
  "layout", "columns", "short_edge", "aspect", "gap", "padding", "captions", "background", "background_color", "fit",
];
const HIDDEN_EXPRESSION_WIDGETS = [
  ...COMMON_HIDDEN_WIDGETS,
  "expression_set", "custom_expressions", "view", "medium",
  "layout", "columns", "short_edge", "aspect", "gap", "padding", "captions", "background", "background_color", "fit",
  "batch_expression_mode", "transfer_source", "transfer_strength", "transfer_crop_factor", "transfer_style", "transfer_refine_mode", "transfer_refine_denoise",
];

function injectStyle() {
  if (document.getElementById("cd-sheet-planner-style")) return;
  const style = document.createElement("style");
  style.id = "cd-sheet-planner-style";
  style.textContent = `
.cdsp{box-sizing:border-box;width:100%;height:100%;min-height:650px;padding:12px;border-radius:12px;background:linear-gradient(180deg,#172028 0%,#121a22 100%);color:#dce8f1;font:12px/1.35 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;overflow:auto;border:1px solid #2d3f4f;box-shadow:inset 0 1px 0 rgba(255,255,255,.025)}
.cdsp *{box-sizing:border-box}.cdsp button,.cdsp select,.cdsp input,.cdsp textarea{font:inherit}.cdsp button{font-family:inherit}
.cdsp-header{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;margin-bottom:8px}.cdsp-title{font-size:15px;font-weight:750;color:#f1f7fb;letter-spacing:.01em}.cdsp-subtitle{font-size:11px;color:#8fa5b7;margin-top:2px}.cdsp-count{font-size:11px;color:#7ed7c6;white-space:nowrap;padding-top:2px}
.cdsp-modes{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:6px 0 10px}.cdsp-mode,.cdsp-smallbtn{border:1px solid #3a4e61;background:#1c2731;color:#c9d9e5;border-radius:8px;padding:5px 9px;cursor:pointer}.cdsp-mode.active{background:#124b41;border-color:#27c49c;color:#d4fff2}.cdsp-smallbtn:hover,.cdsp-mode:hover{border-color:#688da7}.cdsp-preset{flex:1;min-width:140px;background:#101820;color:#dce8f1;border:1px solid #3a4e61;border-radius:8px;padding:5px 7px}
.cdsp-section{margin:7px 0}.cdsp-section-title{display:flex;justify-content:space-between;color:#93abbe;font-size:10px;margin:0 1px 5px;text-transform:uppercase;letter-spacing:.055em}.cdsp-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(90px,1fr));gap:7px;max-height:270px;overflow:auto;padding-right:2px;scrollbar-color:#3a5266 transparent}.cdsp-grid.compact{max-height:196px}
.cdsp-card{position:relative;min-height:106px;border:1px solid #354a5c;border-radius:10px;background:linear-gradient(180deg,#202b35,#1a242e);color:#dce8f1;padding:6px 5px 7px;display:flex;flex-direction:column;align-items:center;justify-content:flex-start;gap:4px;cursor:pointer;transition:border-color .12s,background .12s,transform .12s}.cdsp-card:hover{border-color:#6c8fa8;background:#23303b;transform:translateY(-1px)}.cdsp-card.selected{border-color:#28c99e;background:linear-gradient(180deg,#17483f,#153832);box-shadow:inset 0 0 0 1px rgba(40,201,158,.28),0 0 0 1px rgba(40,201,158,.08)}
.cdsp-art{width:60px;height:60px;display:grid;place-items:center;color:#becad4;flex:none}.cdsp-card.selected .cdsp-art{color:#becad4}.cdsp-art svg{width:100%;height:100%;display:block;filter:drop-shadow(0 3px 4px rgba(0,0,0,.24))}
.cdsp-card-label{font-size:10px;line-height:1.15;text-align:center;min-height:22px;display:flex;align-items:center;color:#d7e4ee}.cdsp-check{position:absolute;top:5px;right:5px;width:16px;height:16px;border-radius:50%;display:grid;place-items:center;background:#23bd90;color:white;font-size:11px;opacity:0;box-shadow:0 1px 4px rgba(0,0,0,.35)}.cdsp-card.selected .cdsp-check{opacity:1}
.cdsp-detail{margin-top:8px;border-top:1px solid #2c3d4c;padding-top:8px}.cdsp-tabs{display:flex;gap:4px;border-bottom:1px solid #314557;margin-bottom:8px}.cdsp-tab{border:1px solid transparent;border-bottom:none;background:transparent;color:#91a8ba;border-radius:8px 8px 0 0;padding:6px 10px;cursor:pointer}.cdsp-tab.active{color:#d9fff4;background:#16252e;border-color:#314557;margin-bottom:-1px}.cdsp-tab:hover{color:#d5e6f0}
.cdsp-controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}.cdsp-control{min-width:0}.cdsp-control>label{display:block;color:#8fa7ba;font-size:10px;margin:0 1px 3px}.cdsp-control select,.cdsp-control input[type=number],.cdsp-control input[type=text],.cdsp-control textarea{width:100%;background:#0e161e;color:#dce8f1;border:1px solid #3a4e61;border-radius:8px;padding:6px 7px;outline:none}.cdsp-control select:focus,.cdsp-control input:focus,.cdsp-control textarea:focus{border-color:#2abb98}.cdsp-control textarea{min-height:76px;resize:vertical;line-height:1.35}.cdsp-control textarea.short{min-height:54px}.cdsp-control input[type=color]{width:100%;height:31px;padding:2px;background:#0e161e;border:1px solid #3a4e61;border-radius:8px}.cdsp-checkrow{display:flex!important;align-items:center;gap:6px;color:#c8d9e5!important;font-size:11px!important;padding-top:5px}.cdsp-wide2{grid-column:1/-1}
.cdsp-previewwrap{margin-top:9px}.cdsp-preview-head{display:flex;justify-content:space-between;color:#93abbe;font-size:10px;text-transform:uppercase;letter-spacing:.05em;margin-bottom:5px}.cdsp-preview{position:relative;width:100%;overflow:hidden;border-radius:9px;border:1px solid #344858;background:#0d141b;margin:0 auto}.cdsp-cell{position:absolute;overflow:hidden;border:1px solid rgba(125,156,178,.5);background:#18232c;padding:0;color:inherit;font:inherit;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;cursor:pointer;transition:border-color .1s}.cdsp-cell:hover{border-color:#78c2ad}.cdsp-cell.selected{border-color:#28c99e;box-shadow:inset 0 0 0 1px rgba(40,201,158,.45)}
.cdsp-inspector{margin-top:6px;padding:5px 8px;border:1px solid #2e4254;border-radius:7px;background:#101820;color:#c8d9e5;font-size:10px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.cdsp-extrabar{display:flex;gap:6px;align-items:center;margin-top:6px}.cdsp-extrabar input{flex:1;min-width:120px;background:#0e161e;color:#dce8f1;border:1px solid #3a4e61;border-radius:8px;padding:5px 7px;outline:none}.cdsp-extrabar input:focus{border-color:#2abb98}.cdsp-seedrow{display:flex;gap:4px;align-items:center}.cdsp-seedrow input{flex:1;min-width:0}.cdsp-seedbtn{padding:5px 7px;flex:none}.cdsp-cell-art{position:absolute;inset:1px 1px 15px;display:grid;place-items:center;color:#bfcad4;opacity:.92}.cdsp-cell-art svg{width:100%;height:100%}.cdsp-cell>span{position:relative;z-index:2;width:100%;padding:1px 2px;color:#a9bdcc;background:rgba(8,13,18,.72);font-size:8px;line-height:1.1;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.cdsp-caption{position:absolute;left:0;right:0;bottom:12px;height:1px;background:rgba(126,157,179,.35)}
.cdsp-foot{display:flex;justify-content:space-between;gap:8px;border-top:1px solid #2c3d4c;color:#8fa7ba;font-size:10px;margin-top:9px;padding-top:7px}.cdsp-warn{color:#e7bc73}
.cdsp.wide{display:block}.cdsp.wide .cdsp-grid{grid-template-columns:repeat(auto-fill,minmax(92px,1fr));max-height:330px}.cdsp.wide .cdsp-grid.compact{max-height:208px}.cdsp.wide .cdsp-controls{grid-template-columns:repeat(4,minmax(0,1fr))}.cdsp.wide .cdsp-matrix{display:grid;grid-template-columns:1fr 1fr;gap:8px}.cdsp-hint{color:#8fa7ba;font-size:10px;line-height:1.35;margin:6px 0}
`;
  document.head.append(style);
}

function splitKeys(value) {
  return String(value || "").replace(/\n/g, ",").replace(/;/g, ",").split(",").map(x => x.trim().toLowerCase().replace(/\s+/g, "-")).filter(Boolean);
}
function splitControlLabels(value) {
  return String(value || "").replace(/\n/g, ",").replace(/;/g, ",").split(",").map(x => x.trim()).filter(Boolean);
}
function sameKeys(a, b) {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}
function normalizeSelectionKeys(keys, canonical, allowExtra = false, preserveOrder = false) {
  const seen = new Set();
  const deduped = [];
  for (const key of keys) {
    if (key && !seen.has(key)) { seen.add(key); deduped.push(key); }
  }
  const canonicalSet = new Set(canonical.map(x => x.key));
  if (preserveOrder) return allowExtra ? deduped : deduped.filter(key => canonicalSet.has(key));
  const ordered = canonical.map(x => x.key).filter(key => seen.has(key));
  if (!allowExtra) return ordered;
  for (const key of deduped) if (!canonicalSet.has(key)) ordered.push(key);
  return ordered;
}
function findPreset(keys, presets) {
  for (const [name, values] of Object.entries(presets)) if (sameKeys(keys, values)) return name;
  return "custom";
}
function widget(node, name) {
  return node.widgets?.find(item => item.name === name);
}
function widgetValue(node, name, fallback = "") {
  const item = widget(node, name);
  return item && item.value !== undefined ? item.value : fallback;
}
function numericWidgetValue(node, name, fallback) {
  const raw = widgetValue(node, name, fallback);
  if (raw === "" || raw === null || raw === undefined) return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}
function graphTransaction(node, change) {
  const graph = node.graph;
  const graphEvents = typeof graph?.beforeChange === "function" && typeof graph?.afterChange === "function";
  const canvasEvents = typeof app?.canvas?.emitBeforeChange === "function" && typeof app?.canvas?.emitAfterChange === "function";
  if (canvasEvents) app.canvas.emitBeforeChange();
  try {
    if (graphEvents) {
      graph.beforeChange(node);
      try { change(); } finally { graph.afterChange(node); }
    } else change();
  } finally {
    if (canvasEvents) app.canvas.emitAfterChange();
  }
  node.setDirtyCanvas?.(true, true);
}
function setWidget(node, name, value) {
  const item = widget(node, name);
  if (!item || item.value === value) return;
  graphTransaction(node, () => {
    const previous = item.value;
    item.value = value;
    item.callback?.(value);
    node.onWidgetChanged?.(name, value, previous, item);
  });
}
function setWidgetQuiet(node, name, value) {
  const item = widget(node, name);
  if (!item || item.value === value) return;
  const previous = item.value;
  item.value = value;
  item.callback?.(value);
  node.onWidgetChanged?.(name, value, previous, item);
  node.setDirtyCanvas?.(true, true);
}
function hideWidget(item) {
  if (!item) return;
  item.hidden = true;
  item.options ??= {};
  item.options.hidden = true;
  const element = item.element ?? item.inputEl;
  if (element) element.hidden = true;
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function personFigure(orientation) {
  const profile = orientation.startsWith("profile");
  const back = orientation === "back";
  const threeQuarter = orientation.startsWith("three-quarter");
  const mirror = orientation.endsWith("left");
  const transform = mirror ? ` transform="translate(64 0) scale(-1 1)"` : "";
  let head;
  if (profile) {
    head = `<path d="M31 6c-5 0-9 4-9 9 0 4 2 7 5 8l1 5h7l-1-5c4-1 7-4 7-8 0-5-4-9-10-9z" fill="currentColor" opacity=".9"/><path d="M39 15l4 2-3 2" fill="none" stroke="#26323c" stroke-width="1.2" opacity=".5"/><path d="M34 14h3" stroke="#26323c" stroke-width="1.2" opacity=".45"/>`;
  } else if (back) {
    head = `<ellipse cx="32" cy="14" rx="8" ry="9" fill="currentColor" opacity=".9"/><path d="M26 13q6-5 12 0M29 21h6" fill="none" stroke="#26323c" stroke-width="1.2" opacity=".38"/>`;
  } else {
    const gaze = threeQuarter ? `<path d="M35 14h4" stroke="#26323c" stroke-width="1.2" opacity=".5"/>` : `<path d="M27 14h4m4 0h4" stroke="#26323c" stroke-width="1.2" opacity=".45"/>`;
    head = `<ellipse cx="32" cy="14" rx="8" ry="9" fill="currentColor" opacity=".9"/>${gaze}<path d="M30 18q2 1 4 0" fill="none" stroke="#26323c" stroke-width="1" opacity=".35"/>`;
  }
  const torso = profile
    ? `<path d="M29 24q6-2 9 1l3 17q-7 4-16 1l3-17z" fill="currentColor" opacity=".58"/><path d="M29 25l-5 15m13-15l5 15" stroke="currentColor" stroke-width="4" opacity=".72" stroke-linecap="round"/>`
    : `<path d="M24 24q8-4 16 0l3 18q-11 5-22 0l3-18z" fill="currentColor" opacity=".58"/><path d="M25 25l-7 14m21-14l7 14" stroke="currentColor" stroke-width="4" opacity=".72" stroke-linecap="round"/>`;
  const legs = profile
    ? `<path d="M30 42l-3 15m9-15l4 15" stroke="currentColor" stroke-width="5" opacity=".82" stroke-linecap="round"/><path d="M24 58h8m5 0h8" stroke="currentColor" stroke-width="3" opacity=".82" stroke-linecap="round"/>`
    : `<path d="M28 42l-2 15m9-15l2 15" stroke="currentColor" stroke-width="5" opacity=".82" stroke-linecap="round"/><path d="M21 58h9m5 0h9" stroke="currentColor" stroke-width="3" opacity=".82" stroke-linecap="round"/>`;
  return `<g${transform}>${head}${torso}${legs}</g>`;
}
function orientationForView(key) {
  if (key === "back" || key === "head-back" || key === "three-quarter-back" || key === "butt" || key === "over-shoulder") return key === "three-quarter-back" ? "three-quarter" : "back";
  if (key.includes("profile") || key === "profile-left" || key === "profile-right") return key.includes("left") ? "profile-left" : "profile-right";
  if (key.includes("three-quarter")) return key.includes("left") ? "three-quarter-left" : "three-quarter-right";
  return "front";
}
function viewCropRect(key) {
  const crops = {
    face: [22, 3, 20, 20], portrait: [19, 3, 26, 29], "portrait-three-quarter": [19, 3, 26, 29],
    "face-profile": [22, 3, 20, 20], "face-profile-left": [22, 3, 20, 20], "face-profile-right": [22, 3, 20, 20],
    "face-three-quarter": [22, 3, 20, 20], "head-back": [22, 3, 20, 20],
    eyes: [21, 8, 22, 8], mouth: [21, 14, 22, 8], hands: [8, 25, 48, 15],
    legs: [21, 40, 22, 20], torso: [20, 20, 24, 22], chest: [20, 19, 24, 14],
    breasts: [20, 21, 24, 11], groin: [22, 34, 20, 10], butt: [22, 35, 20, 12], feet: [18, 53, 28, 9],
  };
  return crops[key] || null;
}
function cameraCue(key) {
  if (key === "high-angle") return `<path d="M51 5v11m0 0l-4-4m4 4l4-4" fill="none" stroke="#61dec1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
  if (key === "low-angle") return `<path d="M51 59V48m0 0l-4 4m4-4l4 4" fill="none" stroke="#61dec1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>`;
  if (key === "over-shoulder") return `<path d="M4 62q7-19 21-11" fill="none" stroke="#61dec1" stroke-width="5" opacity=".55" stroke-linecap="round"/>`;
  return "";
}
function viewIcon(key) {
  const orientation = orientationForView(key);
  const crop = viewCropRect(key);
  const scale = crop ? Math.min(56 / crop[2], 56 / crop[3], 3.2) : 1;
  const x = crop ? (64 - crop[2] * scale) / 2 - crop[0] * scale : 0;
  const y = crop ? (64 - crop[3] * scale) / 2 - crop[1] * scale : 0;
  const transform = crop ? ` transform="translate(${x.toFixed(2)} ${y.toFixed(2)}) scale(${scale.toFixed(3)})"` : "";
  const cropFrame = crop ? `<rect x="2" y="2" width="60" height="60" rx="6" fill="none" stroke="#61dec1" stroke-width="1.5" opacity=".65"/>` : "";
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><ellipse cx="32" cy="60" rx="19" ry="3" fill="currentColor" opacity=".09"/><g${transform} stroke-linecap="round" stroke-linejoin="round">${personFigure(orientation)}</g>${cropFrame}${cameraCue(key)}</svg>`;
}

function basePoseJoints() {
  return {
    head: [32, 8], neck: [32, 15], pelvis: [32, 34],
    shoulderL: [26, 18], elbowL: [23, 26], handL: [22, 34],
    shoulderR: [38, 18], elbowR: [41, 26], handR: [42, 34],
    hipL: [29, 34], kneeL: [28, 45], footL: [27, 56],
    hipR: [35, 34], kneeR: [36, 45], footR: [37, 56],
  };
}
function poseJoints(key) {
  const j = basePoseJoints();
  const poses = {
    "a-pose": { elbowL: [21, 27], handL: [17, 34], elbowR: [43, 27], handR: [47, 34], kneeL: [26, 45], footL: [24, 56], kneeR: [38, 45], footR: [40, 56] },
    "t-pose": { elbowL: [19, 18], handL: [12, 18], elbowR: [45, 18], handR: [52, 18] },
    sitting: { pelvis: [32, 36], hipL: [29, 36], hipR: [35, 36], kneeL: [21, 42], footL: [25, 54], kneeR: [43, 42], footR: [39, 54], elbowL: [25, 29], handL: [22, 39], elbowR: [39, 29], handR: [42, 39] },
    kneeling: { hipL: [29, 35], kneeL: [27, 47], footL: [22, 54], hipR: [35, 35], kneeR: [37, 47], footR: [42, 54] },
    crouching: { head: [32, 10], neck: [32, 18], pelvis: [32, 31], shoulderL: [26, 20], shoulderR: [38, 20], hipL: [29, 31], hipR: [35, 31], kneeL: [21, 38], footL: [25, 54], kneeR: [43, 38], footR: [39, 54], elbowL: [24, 29], handL: [22, 38], elbowR: [40, 29], handR: [42, 38] },
    lying: { head: [10, 42], neck: [16, 42], pelvis: [38, 42], shoulderL: [18, 37], elbowL: [24, 34], handL: [31, 35], shoulderR: [18, 47], elbowR: [25, 51], handR: [32, 49], hipL: [38, 38], kneeL: [48, 36], footL: [57, 34], hipR: [38, 46], kneeR: [48, 49], footR: [57, 51] },
    walking: { elbowL: [24, 27], handL: [20, 34], elbowR: [42, 25], handR: [47, 31], kneeL: [25, 45], footL: [18, 54], kneeR: [40, 43], footR: [47, 51] },
    contrapposto: { head: [30, 8], neck: [30, 15], pelvis: [34, 34], shoulderL: [24, 18], shoulderR: [36, 18], hipL: [31, 34], hipR: [37, 34], kneeL: [29, 45], footL: [28, 56], kneeR: [41, 44], footR: [38, 55], elbowL: [22, 27], handL: [23, 35], elbowR: [40, 27], handR: [43, 34] },
    "hands-on-hips": { elbowL: [19, 25], handL: [28, 31], elbowR: [45, 25], handR: [36, 31] },
    "arms-crossed": { elbowL: [22, 27], handL: [40, 27], elbowR: [42, 28], handR: [25, 29] },
    "reach-camera": { elbowL: [23, 26], handL: [22, 34], elbowR: [44, 15], handR: [51, 9] },
    "hair-touch": { elbowL: [23, 26], handL: [22, 34], elbowR: [41, 16], handR: [35, 5] },
  };
  Object.assign(j, poses[key] || {});
  return j;
}
function limb(j, a, b, c) {
  return `<path d="M${j[a][0]} ${j[a][1]}L${j[b][0]} ${j[b][1]}L${j[c][0]} ${j[c][1]}"/>`;
}
function poseIcon(key) {
  const j = poseJoints(key);
  const floor = key === "lying" ? '<ellipse cx="34" cy="55" rx="24" ry="3" fill="currentColor" opacity=".10"/>' : '<ellipse cx="32" cy="58" rx="18" ry="3" fill="currentColor" opacity=".12"/>';
  const reach = key === "reach-camera" ? `<circle cx="${j.handR[0]}" cy="${j.handR[1]}" r="4.5" fill="currentColor" opacity=".35"/><path d="M54 5l3-3M56 10h4" stroke="currentColor" stroke-width="1.7" opacity=".55"/>` : "";
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><g fill="none" stroke-linecap="round" stroke-linejoin="round">${floor}
    <g stroke="currentColor" opacity=".24" stroke-width="7">${limb(j, "shoulderL", "elbowL", "handL")}${limb(j, "shoulderR", "elbowR", "handR")}${limb(j, "hipL", "kneeL", "footL")}${limb(j, "hipR", "kneeR", "footR")}</g>
    <line x1="${j.neck[0]}" y1="${j.neck[1]}" x2="${j.pelvis[0]}" y2="${j.pelvis[1]}" stroke="currentColor" stroke-width="11" opacity=".88"/>
    <g stroke="currentColor" opacity=".95" stroke-width="5.2">${limb(j, "shoulderL", "elbowL", "handL")}${limb(j, "shoulderR", "elbowR", "handR")}${limb(j, "hipL", "kneeL", "footL")}${limb(j, "hipR", "kneeR", "footR")}</g>
    <g stroke="#eef5f8" opacity=".24" stroke-width="1.25">${limb(j, "shoulderL", "elbowL", "handL")}${limb(j, "hipR", "kneeR", "footR")}</g>
    <circle cx="${j.head[0]}" cy="${j.head[1]}" r="7.1" fill="currentColor" opacity=".94" stroke="none"/>
    <path d="M${j.head[0] - 3} ${j.head[1] - 1}h6M${j.head[0] - 2} ${j.head[1] + 3}q2 1.5 4 0" stroke="#26323c" stroke-width="1.2" opacity=".45"/>
    <circle cx="${j.handL[0]}" cy="${j.handL[1]}" r="2.2" fill="currentColor" stroke="none"/><circle cx="${j.handR[0]}" cy="${j.handR[1]}" r="2.2" fill="currentColor" stroke="none"/>
    <circle cx="${j.footL[0]}" cy="${j.footL[1]}" r="2.3" fill="currentColor" stroke="none"/><circle cx="${j.footR[0]}" cy="${j.footR[1]}" r="2.3" fill="currentColor" stroke="none"/>${reach}
  </g></svg>`;
}
function expressionIcon(key) {
  const eyes = {
    neutral: "M24 29h4m8 0h4", smile: "M23 28q3-4 6 0m6 0q3-4 6 0", smirk: "M24 29h4m8 0h4", frown: "M22 26l7 3m6 0l7-3", anger: "M21 25l8 4m6 0l8-4", fear: "M23 26q3-3 6 0m6 0q3-3 6 0", surprised: "M23 26q3-3 6 0m6 0q3-3 6 0", embarrassed: "M23 29q3 3 6 0m6 0q3 3 6 0", crying: "M23 29h5m8 0h5", "closed-eyes": "M23 30q3 3 6 0m6 0q3 3 6 0", "lips-parted": "M24 29h4m8 0h4", laugh: "M23 28q3-4 6 0m6 0q3-4 6 0", pout: "M24 29h4m8 0h4", wink: "M23 29q3 3 6 0m6-1h5", disgust: "M22 27l7 2m6 0l7-2", determined: "M22 27l7 2m6 0l7-2", pain: "M23 28q3-3 6 0m6 0q3-3 6 0", aroused: "M23 28q3-4 6 0m6 0q3-4 6 0", pleasure: "M23 29q3 3 6 0m6 0q3 3 6 0", orgasm: "M23 28q3-4 6 0m6 0q3-4 6 0", "tongue-out": "M24 29h4m8 0h4", ahego: "M23 28l5 4m0-4l-5 4m8-4l5 4m0-4l-5 4",
  }[key] || "M24 29h4m8 0h4";
  const mouth = {
    neutral: "M28 40h8", smile: "M26 38q6 8 12 0", smirk: "M28 40q6 2 10-3", frown: "M27 42q5-5 10 0", anger: "M27 41h10M25 36h14", fear: "M29 39a3 4 0 1 0 .1 0z", surprised: "M32 37a3 5 0 1 0 .1 0z", embarrassed: "M27 40q5 2 10 0M21 35l3 2m16-2l3 2", crying: "M27 41q5-4 10 0M24 32l-2 7m18-7l2 7", "closed-eyes": "M27 39q5 5 10 0", "lips-parted": "M27 38q5 3 10 0q-2 5-5 5t-5-5z", laugh: "M25 37q7 10 14 0q-7 4-14 0z", pout: "M29 40q3-2 6 0q-3 3-6 0z", wink: "M26 38q6 7 12 0", disgust: "M26 41q6-4 12 0", determined: "M27 40h10", pain: "M26 40l3-2 3 2 3-2 3 2", aroused: "M27 38q5 6 10 0", pleasure: "M26 38q6 7 12 0", orgasm: "M25 37q7 10 14 0", "tongue-out": "M27 38h10q-1 8-5 8t-5-8z", ahego: "M27 38h10q-1 9-5 9t-5-9z",
  }[key] || "M28 40h8";
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M32 8c-10 0-16 8-16 18 0 12 7 21 16 21s16-9 16-21c0-10-6-18-16-18z" fill="currentColor" opacity=".16"/><g fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M32 8c-10 0-16 8-16 18 0 12 7 21 16 21s16-9 16-21c0-10-6-18-16-18z"/><path d="${eyes}"/><path d="${mouth}"/></g></svg>`;
}
function iconFor(kind, key) {
  if (kind === "pose") return poseIcon(key);
  if (kind === "view") return viewIcon(key);
  return expressionIcon(key);
}

function parseAspect(aspect) {
  const [w, h] = String(aspect || "3:2").split(":").map(Number);
  return w > 0 && h > 0 ? w / h : 1.5;
}
function canvasSize(shortEdge, aspect) {
  const ratio = parseAspect(aspect);
  const short = Math.max(256, Number(shortEdge) || 1536);
  let width, height;
  if (ratio >= 1) { height = short; width = Math.round(short * ratio); }
  else { width = short; height = Math.round(short / ratio); }
  return [Math.max(32, Math.floor(width / 16) * 16), Math.max(32, Math.floor(height / 16) * 16)];
}
function roundHalfEven(value) {
  const floor = Math.floor(value);
  const fraction = value - floor;
  if (fraction < 0.5) return floor;
  if (fraction > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}
function captionBandHeight(captions, canvas) {
  if (!captions) return 0;
  const short = Math.max(256, Math.min(canvas[0], canvas[1]));
  return short <= 1536 ? 22 : Math.min(48, roundHalfEven(22 * (short / 1536)));
}
function layoutRects(count, state) {
  const [sheetW, sheetH] = canvasSize(state.shortEdge, state.aspect);
  const pad = Math.max(0, Number(state.padding) || 0);
  const gap = Math.max(0, Number(state.gap) || 0);
  const contentW = Math.max(32, sheetW - 2 * pad);
  const contentH = Math.max(32, sheetH - 2 * pad);
  if (!count) return { canvas: [sheetW, sheetH], rects: [], captionBand: 0 };
  let columns = Math.max(1, Number(state.columns) || 1);
  let rows;
  if (state.layout === "turnaround") { columns = count; rows = 1; }
  else if (state.layout === "hero-left") rows = Math.max(1, Math.ceil(Math.max(0, count - 1) / columns));
  else rows = Math.max(1, Math.ceil(count / columns));
  const totalColumns = state.layout === "hero-left" ? columns + 1 : columns;
  const colW = (contentW - gap * (totalColumns - 1)) / totalColumns;
  const rowH = (contentH - gap * (rows - 1)) / rows;
  const rawCaptionBand = Math.max(0, Math.min(
    captionBandHeight(state.captions, [sheetW, sheetH]),
    Math.floor(rowH - 32)
  ));
  const captionBand = rawCaptionBand >= 14 ? rawCaptionBand : 0;
  const rects = [];
  for (let position = 0; position < count; position++) {
    let col, row, colSpan = 1, rowSpan = 1;
    if (state.layout === "hero-left" && position === 0) { col = 0; row = 0; rowSpan = rows; }
    else if (state.layout === "hero-left") {
      const slot = position - 1;
      col = 1 + (slot % columns);
      row = Math.floor(slot / columns);
    } else if (state.layout === "turnaround") { col = position; row = 0; }
    else { col = position % columns; row = Math.floor(position / columns); }
    const x = pad + roundHalfEven(col * (colW + gap));
    const y = pad + roundHalfEven(row * (rowH + gap));
    const w = roundHalfEven(colW * colSpan + gap * (colSpan - 1));
    let h = roundHalfEven(rowH * rowSpan + gap * (rowSpan - 1));
    if (captionBand) h -= captionBand;
    rects.push([x, y, Math.max(32, w), Math.max(32, h)]);
  }
  return { canvas: [sheetW, sheetH], rects, captionBand };
}
function readLayout(node) {
  return {
    layout: widgetValue(node, "layout", "grid"), columns: numericWidgetValue(node, "columns", 5),
    shortEdge: numericWidgetValue(node, "short_edge", 1536), aspect: widgetValue(node, "aspect", "3:2"),
    gap: numericWidgetValue(node, "gap", 16), padding: numericWidgetValue(node, "padding", 24),
    captions: widgetValue(node, "captions", true) === true, background: widgetValue(node, "background", "neutral"),
    backgroundColor: widgetValue(node, "background_color", "#101014"), fit: widgetValue(node, "fit", "contain"),
    medium: widgetValue(node, "medium", "photo"),
  };
}
function selectionConfig(type, kind) {
  if (type === "expression") return { items: EXPRESSIONS, presets: EXPRESSION_PRESETS, setWidget: "expression_set", customWidget: "custom_expressions", icon: "expression", allowExtra: true };
  if (kind === "view") return { items: VIEWS, presets: VIEW_PRESETS, setWidget: "view_set", customWidget: "custom_views", icon: "view", allowExtra: false };
  return { items: POSES, presets: POSE_PRESETS, setWidget: "pose_set", customWidget: "custom_poses", icon: "pose", allowExtra: false };
}
function readSelection(node, config) {
  const preset = widgetValue(node, config.setWidget, "custom");
  if (config.setWidget === "pose_set" && preset === "from_control") {
    const labels = splitControlLabels(widgetValue(node, config.customWidget, ""));
    return labels.length ? labels : ["Control Pose 1"];
  }
  if (preset !== "custom" && config.presets[preset]) return [...config.presets[preset]];
  return normalizeSelectionKeys(splitKeys(widgetValue(node, config.customWidget, "")), config.items, Boolean(config.allowExtra), true);
}
function writeSelection(node, config, keys) {
  const normalized = normalizeSelectionKeys(keys, config.items, Boolean(config.allowExtra), true);
  const preset = findPreset(normalized, config.presets);
  if (preset !== "custom") setWidget(node, config.setWidget, preset);
  else {
    setWidget(node, config.setWidget, "custom");
    setWidget(node, config.customWidget, normalized.join(","));
  }
}
function deferPlannerRender(node) {
  setTimeout(() => node._cdspRender?.(), 0);
}
function selectionCount(node, type) {
  if (type === "expression") return readSelection(node, selectionConfig(type)).length;
  const mode = widgetValue(node, "sheet_mode", "pose_sheet");
  const poses = readSelection(node, selectionConfig(type, "pose")).length;
  const views = readSelection(node, selectionConfig(type, "view")).length;
  if (mode === "pose_sheet") {
    const activeView = readSelection(node, selectionConfig(type, "view"))[0] || "front";
    return (VIEW_VARIANT_AXIS[activeView] || "single") === "pose" ? poses : (poses ? 1 : 0);
  }
  if (mode === "view_sheet") return views;
  return poses * views;
}
function cellDescriptors(node, type) {
  if (type === "expression") {
    const view = widgetValue(node, "view", "face");
    return readSelection(node, selectionConfig(type)).map(key => {
      const known = EXPRESSIONS.find(x => x.key === key);
      return { key, iconKind: "expression", label: known ? known.label : key, id: `${view}-neutral-${key}` };
    });
  }
  const mode = widgetValue(node, "sheet_mode", "pose_sheet");
  const poses = readSelection(node, selectionConfig(type, "pose"));
  const views = readSelection(node, selectionConfig(type, "view"));
  const explicitControlLabels = splitControlLabels(widgetValue(node, "custom_poses", ""));
  const poseLabel = key => POSES.find(x => x.key === key)?.label || key;
  const viewLabel = key => VIEWS.find(x => x.key === key)?.label || key;
  if (mode === "pose_sheet") {
    const activeView = views[0] || "front";
    const fromControl = widgetValue(node, "pose_set", "") === "from_control";
    if (!poses.length) return [];
    if ((VIEW_VARIANT_AXIS[activeView] || "single") !== "pose") {
      if (fromControl) {
        return [{ key: activeView, iconKind: "view", label: `${poses[0] || "Control Pose 1"} · ${viewLabel(activeView)}`, id: "control-1" }];
      }
      return [{ key: activeView, iconKind: "view", label: `${poseLabel("neutral")} · ${viewLabel(activeView)}`, id: `${activeView}-neutral-neutral` }];
    }
    return poses.map((key, index) => ({ key, iconKind: "pose", label: poseLabel(key), id: fromControl ? `control-${index + 1}` : `${activeView}-${key}-neutral` }));
  }
  const fromControl = widgetValue(node, "pose_set", "") === "from_control";
  if (mode === "view_sheet") {
    return views.map((key, index) => fromControl
      ? { key, iconKind: "view", label: `${poses[index] || `Control Pose ${index + 1}`} · ${viewLabel(key)}`, id: `control-${index + 1}` }
      : { key, iconKind: "view", label: viewLabel(key), id: `${key}-neutral-neutral` });
  }
  const cells = [];
  let controlIndex = 0;
  for (const view of views) for (const pose of poses) {
    controlIndex += 1;
    const generatedControlLabel = fromControl && !explicitControlLabels.length ? `Control Pose ${controlIndex}` : poseLabel(pose);
    cells.push({ key: view, pose, iconKind: "view", label: `${viewLabel(view)} · ${generatedControlLabel}`, id: fromControl ? `control-${controlIndex}` : `${view}-${pose}-neutral` });
  }
  return cells;
}
function makeSelect(options, current, onChange) {
  const select = document.createElement("select");
  for (const [value, label] of options) {
    const option = document.createElement("option");
    option.value = value; option.textContent = label;
    select.append(option);
  }
  select.value = current;
  select.addEventListener("change", () => onChange(select.value));
  return select;
}
function widgetOptions(node, name, fallback) {
  const values = widget(node, name)?.options?.values;
  if (Array.isArray(values) && values.length) return values.map(value => [String(value), String(value)]);
  return fallback;
}
function control(labelText, input, wide = false) {
  const wrap = el("div", `cdsp-control${wide ? " cdsp-wide2" : ""}`);
  const label = el("label", "", labelText);
  wrap.append(label, input);
  return wrap;
}
function numberInput(value, min, max, step, onChange) {
  const input = document.createElement("input");
  input.type = "number"; input.min = min; input.max = max; input.step = step; input.value = value;
  input.addEventListener("change", () => {
    const parsed = Number(input.value);
    const clamped = Math.max(min, Math.min(max, Number.isFinite(parsed) ? parsed : min));
    input.value = clamped;
    onChange(clamped);
  });
  return input;
}
function textInput(node, name, multiline = false, placeholder = "") {
  const input = document.createElement(multiline ? "textarea" : "input");
  if (!multiline) input.type = "text";
  input.value = widgetValue(node, name, "");
  input.placeholder = placeholder;
  input.spellcheck = false;
  input.addEventListener("input", () => setWidgetQuiet(node, name, input.value));
  input.addEventListener("change", () => setWidgetQuiet(node, name, input.value));
  return input;
}
function checkboxControl(labelText, checked, onChange) {
  const box = el("div", "cdsp-control");
  const label = el("label", "", labelText);
  const row = el("label", "cdsp-checkrow");
  const input = document.createElement("input");
  input.type = "checkbox"; input.checked = checked;
  input.addEventListener("change", () => onChange(input.checked));
  row.append(input, document.createTextNode(labelText === "Captions" ? "show" : "enabled"));
  box.append(label, row);
  return box;
}
function makeCardSection(node, type, kind, title, compact) {
  const config = selectionConfig(type, kind);
  const selected = readSelection(node, config);
  const section = el("div", "cdsp-section");
  const head = el("div", "cdsp-section-title");
  head.append(el("span", "", title), el("span", "", `${selected.length} selected`));
  if (kind === "pose" && widgetValue(node, "pose_set", "") === "from_control") {
    section.append(head);
    const labelInput = document.createElement("textarea");
    labelInput.value = widgetValue(node, "custom_poses", "");
    labelInput.placeholder = "Control pose labels, one per line or comma-separated";
    labelInput.rows = 4;
    labelInput.spellcheck = false;
    labelInput.addEventListener("change", () => {
      setWidget(node, "custom_poses", labelInput.value);
      deferPlannerRender(node);
    });
    section.append(labelInput, el("div", "cdsp-hint", "Labels are preserved in order and matched to the connected control frames. Leave blank to resolve the control batch count when the backend executes."));
    return section;
  }
  const grid = el("div", `cdsp-grid${compact ? " compact" : ""}`);
  for (const item of config.items) {
    const card = el("button", `cdsp-card${selected.includes(item.key) ? " selected" : ""}`);
    card.type = "button";
    card.title = item.label;
    const icon = el("span", "cdsp-art");
    icon.innerHTML = iconFor(config.icon, item.key);
    const label = el("span", "cdsp-card-label", item.label);
    const check = el("span", "cdsp-check", "✓");
    card.append(icon, label, check);
    card.addEventListener("click", () => {
      const current = readSelection(node, config);
      const next = current.includes(item.key) ? current.filter(key => key !== item.key) : [...current, item.key];
      writeSelection(node, config, next);
      node._cdspRender?.();
    });
    grid.append(card);
  }
  section.append(head, grid);
  if (type === "expression") {
    const canonicalSet = new Set(config.items.map(x => x.key));
    const extras = selected.filter(key => !canonicalSet.has(key));
    const extraBar = el("div", "cdsp-extrabar");
    const capBtn = el("button", `cdsp-mode${extras.includes("captured") ? " active" : ""}`, extras.includes("captured") ? "✓ captured" : "+ captured");
    capBtn.type = "button";
    capBtn.title = "Include 'captured' expression from connected Expression Capture / Preset node";
    capBtn.addEventListener("click", () => {
      const current = readSelection(node, config);
      const next = current.includes("captured") ? current.filter(k => k !== "captured") : [...current, "captured"];
      writeSelection(node, config, next);
      node._cdspRender?.();
    });
    const extraInput = document.createElement("input");
    extraInput.type = "text";
    extraInput.value = extras.join(", ");
    extraInput.placeholder = "Extra/captured keys (e.g. captured, my-smile)";
    extraInput.spellcheck = false;
    extraInput.addEventListener("change", () => {
      const current = readSelection(node, config).filter(k => canonicalSet.has(k));
      const typed = splitKeys(extraInput.value);
      writeSelection(node, config, [...current, ...typed]);
      deferPlannerRender(node);
    });
    extraBar.append(capBtn, extraInput);
    section.append(extraBar);
  }
  return section;
}
function makePresetControl(node, type, kind) {
  const config = selectionConfig(type, kind);
  const select = document.createElement("select");
  select.className = "cdsp-preset";
  const presetLabels = type === "expression"
    ? [["basic_6", "Basic · 6 expressions"], ["extended_12", "Extended · 12 expressions"], ["all_22", "All · 22 expressions"], ["custom", "Custom expressions"]]
    : kind === "view"
      ? [["front_only", "Front view only"], ["core_4_views", "Core · 4 views"], ["classic_13_views", "Classic · 13 views"], ["all_safe_views", "All safe views"], ["custom", "Custom views"]]
      : [["all_13", "All · 13 poses"], ["basic_5", "Basic · 5 poses"], ["action_6", "Action · 6 poses"], ["from_control", "From connected control"], ["custom", "Custom poses"]];
  for (const [value, label] of presetLabels) {
    const option = document.createElement("option"); option.value = value; option.textContent = label; select.append(option);
  }
  select.value = widgetValue(node, config.setWidget, "custom");
  select.dataset.cdspPresetKind = `${type}-${kind}`;
  select.addEventListener("change", () => {
    const hadFocus = document.activeElement === select;
    const value = select.value;
    if (value === "from_control") setWidget(node, config.setWidget, value);
    else if (value !== "custom" && config.presets[value]) writeSelection(node, config, config.presets[value]);
    else setWidget(node, config.setWidget, "custom");
    node._cdspRender?.();
    if (hadFocus) node._cdspHost?.querySelector(`select[data-cdsp-preset-kind="${type}-${kind}"]`)?.focus();
  });
  return select;
}
function makeLayoutPreview(node, type, layout, cells) {
  const geometry = layoutRects(cells.length, layout);
  const [sheetW, sheetH] = geometry.canvas;
  const captionBand = geometry.captionBand || 0;
  const previewWrap = el("div", "cdsp-previewwrap");
  const previewHead = el("div", "cdsp-preview-head");
  const pixels = sheetW * sheetH;
  previewHead.append(el("span", "", "Sheet preview"), el("span", "", `${sheetW.toLocaleString()} × ${sheetH.toLocaleString()} · ${(pixels / 1000000).toFixed(2)} MP`));
  const preview = el("div", "cdsp-preview");
  const ratio = sheetW / sheetH;
  preview.style.maxWidth = ratio >= 1 ? "100%" : `${Math.round(190 * ratio)}px`;
  preview.style.aspectRatio = `${sheetW} / ${sheetH}`;
  preview.style.height = ratio >= 1 ? "auto" : "190px";
  if (ratio >= 1) preview.style.maxHeight = "190px";
  let selectedIdx = Number.isInteger(node._cdspSelectedPreviewIndex) ? node._cdspSelectedPreviewIndex : -1;
  if (selectedIdx >= geometry.rects.length) selectedIdx = -1;
  geometry.rects.forEach((rect, index) => {
    const cell = el("button", `cdsp-cell${selectedIdx === index ? " selected" : ""}`);
    cell.type = "button";
    cell.setAttribute("aria-pressed", selectedIdx === index ? "true" : "false");
    cell.setAttribute("aria-label", `Inspect preview cell ${index + 1}: ${(cells[index] || {}).label || `Cell ${index + 1}`}`);
    cell.dataset.cdspCellIndex = String(index);
    Object.assign(cell.style, {
      left: `${rect[0] / sheetW * 100}%`, top: `${rect[1] / sheetH * 100}%`,
      width: `${rect[2] / sheetW * 100}%`, height: `${(rect[3] + captionBand) / sheetH * 100}%`,
    });
    const art = el("span", "cdsp-cell-art");
    const descriptor = cells[index] || { iconKind: "pose", key: "neutral" };
    art.innerHTML = iconFor(descriptor.iconKind, descriptor.key);
    cell.append(art);
    if (captionBand > 0) cell.append(el("i", "cdsp-caption"));
    cell.append(el("span", "", descriptor.label || `Cell ${index + 1}`));
    cell.addEventListener("click", () => {
      const hadFocus = document.activeElement === cell;
      node._cdspSelectedPreviewIndex = node._cdspSelectedPreviewIndex === index ? -1 : index;
      node._cdspRender?.();
      if (hadFocus) node._cdspHost?.querySelector(`[data-cdsp-cell-index="${index}"]`)?.focus();
    });
    preview.append(cell);
  });
  previewWrap.append(previewHead, preview);
  if (selectedIdx >= 0 && geometry.rects[selectedIdx]) {
    const r = geometry.rects[selectedIdx];
    const desc = cells[selectedIdx] || {};
    const inspector = el("div", "cdsp-inspector");
    inspector.append(
      el("span", "", `Cell #${selectedIdx + 1} (index ${selectedIdx}) · ${desc.id || `cell-${selectedIdx + 1}`}`),
      el("span", "", `${r[2]}×${r[3]} px · ${desc.label || ""}`),
    );
    previewWrap.append(inspector);
  }
  previewWrap.append(el("div", "cdsp-hint", "Click or tab to a preview panel to inspect its cell index and planned pixel dimensions."));
  return previewWrap;
}
function makeDetailPanel(node, type, layout, cells) {
  const wrap = el("div", "cdsp-detail");
  const tabs = el("div", "cdsp-tabs");
  const body = el("div", "cdsp-tabbody");
  const active = node._cdspActiveTab || "layout";
  for (const [id, label] of [["layout", "Layout"], ["style", "Style"], ["prompt", "Prompts"], ["advanced", "Settings"]]) {
    const tab = el("button", `cdsp-tab${active === id ? " active" : ""}`, label);
    tab.type = "button";
    tab.addEventListener("click", () => { node._cdspActiveTab = id; node._cdspRender?.(); });
    tabs.append(tab);
  }
  const controls = el("div", "cdsp-controls");
  if (active === "layout") {
    controls.append(control("Layout", makeSelect([["grid", "Grid"], ["hero-left", "Hero left"], ["turnaround", "Turnaround"]], layout.layout, value => setWidget(node, "layout", value))));
    controls.append(control("Columns", numberInput(layout.columns, 1, 16, 1, value => setWidget(node, "columns", value))));
    controls.append(control("Short edge", numberInput(layout.shortEdge, 512, 4096, 16, value => setWidget(node, "short_edge", value))));
    controls.append(control("Aspect", makeSelect(ASPECTS.map(x => [x, x]), layout.aspect, value => setWidget(node, "aspect", value))));
    controls.append(control("Gap", numberInput(layout.gap, 0, 128, 1, value => setWidget(node, "gap", value))));
    controls.append(control("Padding", numberInput(layout.padding, 0, 256, 1, value => setWidget(node, "padding", value))));
    if (type === "expression") {
      const currentView = widgetValue(node, "view", "face");
      controls.append(control("Framing", makeSelect(VIEWS.filter(x => ["face", "portrait", "portrait-three-quarter", "eyes", "mouth"].includes(x.key)).map(x => [x.key, x.label]), currentView, value => setWidget(node, "view", value)), true));
    }
    body.append(controls, makeLayoutPreview(node, type, layout, cells));
  } else if (active === "style") {
    controls.append(control("Medium / rendering", makeSelect(MEDIUM_OPTIONS, layout.medium, value => setWidget(node, "medium", value)), true));
    controls.append(control("Backdrop", makeSelect([["neutral", "Neutral"], ["tan", "Tan"], ["white", "White"], ["grey", "Grey"], ["black", "Black"], ["green", "Green"], ["blue", "Blue"], ["custom", "Custom"]], layout.background, value => setWidget(node, "background", value))));
    const color = document.createElement("input");
    color.type = "color"; color.value = /^#[0-9a-f]{6}$/i.test(layout.backgroundColor) ? layout.backgroundColor : "#101014";
    color.addEventListener("change", () => setWidget(node, "background_color", color.value));
    controls.append(control("Composer color", color));
    controls.append(control("Fit", makeSelect([["contain", "Contain"], ["cover", "Cover"], ["stretch", "Stretch"]], layout.fit, value => setWidget(node, "fit", value))));
    controls.append(checkboxControl("Captions", layout.captions, value => setWidget(node, "captions", value)));
    body.append(controls, el("div", "cdsp-hint", "Style controls affect prompt/render treatment. Composer color and fit affect local sheet composition."));
  } else if (active === "prompt") {
    const character = textInput(node, "character_description", true, "Identity, body, wardrobe, style, and continuity shared by every cell");
    character.className = "short";
    controls.append(control("Character description", character, true));
    controls.append(control("Negative prompt", textInput(node, "negative_prompt", true, "Things the backend should avoid"), true));
    controls.append(control("Reference roles", textInput(node, "reference_roles", true, "One role per line, optionally: 1: face and hair"), true));
    controls.append(control("Sheet store name", textInput(node, "sheet_name", false, "pose_sheet"), true));
    body.append(controls, el("div", "cdsp-hint", "These fields write the canonical widgets directly; saved workflows and graph execution use the same values."));
  } else {
    controls.append(control("Reference style", makeSelect([["plain_roles", "Plain roles"], ["h3_tags", "H3 picture tags"], ["none", "None"]], widgetValue(node, "reference_style", "plain_roles"), value => setWidget(node, "reference_style", value)), true));
    controls.append(control("Prompt style", makeSelect([["model_agnostic", "Model agnostic"], ["h3_structured", "H3 structured"]], widgetValue(node, "prompt_style", "model_agnostic"), value => setWidget(node, "prompt_style", value)), true));
    controls.append(checkboxControl("Embed negative in positive", widgetValue(node, "embed_negative_in_prompt", false) === true, value => setWidget(node, "embed_negative_in_prompt", value)), true);
    controls.append(control("Batch width", numberInput(numericWidgetValue(node, "batch_width", 768), 256, 4096, 16, value => setWidget(node, "batch_width", value))));
    controls.append(control("Batch height", numberInput(numericWidgetValue(node, "batch_height", 1024), 256, 4096, 16, value => setWidget(node, "batch_height", value))));
    const seedWrap = el("div", "cdsp-seedrow");
    const seedField = numberInput(numericWidgetValue(node, "batch_seed", 0), 0, Number.MAX_SAFE_INTEGER, 1, value => setWidget(node, "batch_seed", value));
    const seedRand = el("button", "cdsp-smallbtn cdsp-seedbtn", "🎲");
    seedRand.type = "button";
    seedRand.title = "Randomize batch seed";
    seedRand.addEventListener("click", () => {
      const nextSeed = Math.floor(Math.random() * 0xffffffff);
      setWidget(node, "batch_seed", nextSeed);
      node._cdspRender?.();
    });
    seedWrap.append(seedField, seedRand);
    controls.append(control("Batch seed", seedWrap));
    controls.append(control("Steps", numberInput(numericWidgetValue(node, "batch_steps", 16), 1, 10000, 1, value => setWidget(node, "batch_steps", value))));
    controls.append(control("CFG", numberInput(numericWidgetValue(node, "batch_cfg", 1), 0, 100, 0.1, value => setWidget(node, "batch_cfg", value))));
    controls.append(control("Sampler", makeSelect(widgetOptions(node, "batch_sampler", [["euler", "euler"]]), widgetValue(node, "batch_sampler", "euler"), value => setWidget(node, "batch_sampler", value))));
    controls.append(control("Scheduler", makeSelect(widgetOptions(node, "batch_scheduler", [["simple", "simple"]]), widgetValue(node, "batch_scheduler", "simple"), value => setWidget(node, "batch_scheduler", value))));
    controls.append(control("Seed behavior", makeSelect([["fixed", "Fixed noise · identity continuity"], ["per_cell", "Per-cell noise · more variation"]], widgetValue(node, "batch_seed_mode", "fixed"), value => setWidget(node, "batch_seed_mode", value)), true));
    controls.append(control("Identity references", makeSelect([["off", "Off"], ["user", "Connected reference images"], ["first_cell", "Reuse first generated cell"], ["user_and_first_cell", "Connected images + first cell"]], widgetValue(node, "batch_reference_mode", "off"), value => setWidget(node, "batch_reference_mode", value)), true));
    controls.append(control("Reference release", numberInput(numericWidgetValue(node, "batch_reference_end_percent", 1), 0.05, 1, 0.05, value => setWidget(node, "batch_reference_end_percent", value)), true));
    controls.append(control("Cell disk cache", makeSelect([["off", "Off · render in memory"], ["save_cells", "Save each finished cell"], ["resume_and_save", "Resume saved + save new cells"]], widgetValue(node, "batch_cache_mode", "off"), value => setWidget(node, "batch_cache_mode", value)), true));
    if (type !== "expression") {
      controls.append(control("Pose control method", makeSelect([["auto", "Auto · ControlNet if connected, otherwise reference"], ["controlnet", "ControlNet only"], ["reference", "Visual reference only"], ["both", "ControlNet + visual reference"], ["off", "Off"]], widgetValue(node, "pose_control_method", "auto"), value => setWidget(node, "pose_control_method", value)), true));
      controls.append(control("Pose control mapping", makeSelect([["auto", "Auto · connected controls in cell order"], ["cell_order", "Cell order"], ["repeat_first", "Repeat first control"], ["canonical_pose_order", "Canonical 13-pose order"], ["off", "Off"]], widgetValue(node, "pose_control_map_mode", "auto"), value => setWidget(node, "pose_control_map_mode", value)), true));
      controls.append(control("Pose control strength", numberInput(numericWidgetValue(node, "pose_control_strength", 1), 0, 2, 0.05, value => setWidget(node, "pose_control_strength", value))));
      controls.append(control("Control start", numberInput(numericWidgetValue(node, "pose_control_start_percent", 0), 0, 1, 0.05, value => setWidget(node, "pose_control_start_percent", value))));
      controls.append(control("Control end", numberInput(numericWidgetValue(node, "pose_control_end_percent", 1), 0, 1, 0.05, value => setWidget(node, "pose_control_end_percent", value))));
      controls.append(control("Pose reference encoder", makeSelect([["auto", "Auto · exact adapter format when detected"], ["text_only", "Text-only references"], ["multimodal", "Generic multimodal references"], ["krea2_edit", "Krea2 edit reference format"]], widgetValue(node, "pose_reference_encoder", "auto"), value => setWidget(node, "pose_reference_encoder", value)), true));
    }
    if (type === "expression") {
      controls.append(control("Expression render", makeSelect([["diffusion", "Independent diffusion cells"], ["transfer", "Transfer from one identity anchor"]], widgetValue(node, "batch_expression_mode", "diffusion"), value => setWidget(node, "batch_expression_mode", value)), true));
      controls.append(control("Transfer source", makeSelect([["generated_neutral", "Generated neutral anchor"], ["connected_reference", "First connected reference image"]], widgetValue(node, "transfer_source", "generated_neutral"), value => setWidget(node, "transfer_source", value)), true));
      controls.append(control("Transfer strength", numberInput(numericWidgetValue(node, "transfer_strength", 1), 0, 2, 0.05, value => setWidget(node, "transfer_strength", value))));
      controls.append(control("Face crop context", numberInput(numericWidgetValue(node, "transfer_crop_factor", 1.7), 1.2, 3, 0.05, value => setWidget(node, "transfer_crop_factor", value))));
      controls.append(control("Expression style", makeSelect([["A", "Style A"], ["B", "Style B"]], widgetValue(node, "transfer_style", "A"), value => setWidget(node, "transfer_style", value))));
      controls.append(control("Detail refinement", makeSelect([["off", "Off · fastest"], ["non_neutral", "Expression cells only"], ["all", "All cells"]], widgetValue(node, "transfer_refine_mode", "off"), value => setWidget(node, "transfer_refine_mode", value)), true));
      controls.append(control("Refine denoise", numberInput(numericWidgetValue(node, "transfer_refine_denoise", 0.50), 0.05, 0.8, 0.05, value => setWidget(node, "transfer_refine_denoise", value))));
    }
    body.append(controls, el("div", "cdsp-hint", "Connect MODEL, CLIP, and VAE to run every selected cell as one internal batch. Leave them disconnected for lightweight planning only. For exact body poses, connect Poser control packs through Character Designer | Pose Control Batch Builder, then connect a backend-appropriate ControlNet or Control LoRA; H3 Studio does not lock that choice to one model. Expression transfer uses one neutral/generated or connected portrait as the identity anchor and warps expressions from it, independent of the diffusion backend. Connect Character Designer | Expression Capture or Expression Preset to captured_expression_json, then use 'captured' or the capture name in Custom expressions. Optional low-denoise refinement can synthesize tears, teeth, pores, and other detail the geometric transfer cannot invent. Flux3 Klein can additionally use native reference latents."));
  }
  wrap.append(tabs, body);
  return wrap;
}
function renderPlanner(root, node, type) {
  const prevShell = root.querySelector(".cdsp");
  const prevShellScroll = prevShell ? prevShell.scrollTop : 0;
  const prevGridScrolls = Array.from(root.querySelectorAll(".cdsp-grid")).map(g => g.scrollTop);
  const active = document.activeElement;
  let focusState = null;
  if (active && root.contains(active) && /^(BUTTON|INPUT|SELECT|TEXTAREA)$/.test(active.tagName)) {
    const focusables = Array.from(root.querySelectorAll("button,input,select,textarea"));
    focusState = {
      index: focusables.indexOf(active),
      tag: active.tagName,
      selectionStart: typeof active.selectionStart === "number" ? active.selectionStart : null,
      selectionEnd: typeof active.selectionEnd === "number" ? active.selectionEnd : null,
    };
  }
  root.textContent = "";
  const shell = el("div", `cdsp${(node.size?.[0] || 0) >= 710 ? " wide" : ""}`);
  const header = el("div", "cdsp-header");
  const titleWrap = el("div");
  titleWrap.append(el("div", "cdsp-title", type === "expression" ? "Expression Sheet Planner" : "Character Sheet Planner"));
  titleWrap.append(el("div", "cdsp-subtitle", type === "expression" ? "Visual expression selection · modular per-cell output" : "Visual pose/view selection · modular per-cell output"));
  const count = selectionCount(node, type);
  header.append(titleWrap, el("div", "cdsp-count", `${count} cell${count === 1 ? "" : "s"} planned`));
  shell.append(header);

  const modeRow = el("div", "cdsp-modes");
  if (type !== "expression") {
    const mode = widgetValue(node, "sheet_mode", "pose_sheet");
    for (const [value, label] of [["pose_sheet", "Poses"], ["view_sheet", "Views"], ["pose_view_matrix", "Matrix"]]) {
      const button = el("button", `cdsp-mode${mode === value ? " active" : ""}`, label);
      button.type = "button";
      button.addEventListener("click", () => { setWidget(node, "sheet_mode", value); node._cdspRender?.(); });
      modeRow.append(button);
    }
  }
  if (type === "expression") modeRow.append(makePresetControl(node, type, "expression"));
  else if (widgetValue(node, "sheet_mode", "pose_sheet") === "view_sheet") modeRow.append(makePresetControl(node, type, "view"));
  else if (widgetValue(node, "sheet_mode", "pose_sheet") === "pose_view_matrix") {
    modeRow.append(makePresetControl(node, type, "pose"), makePresetControl(node, type, "view"));
  } else {
    modeRow.append(makePresetControl(node, type, "pose"));
    const viewConfig = selectionConfig(type, "view");
    const activeView = readSelection(node, viewConfig)[0] || "front";
    const viewSelect = makeSelect(VIEWS.map(v => [v.key, `View: ${v.label}`]), activeView, value => {
      const hadFocus = document.activeElement === viewSelect;
      if (value === "front") setWidget(node, "view_set", "front_only");
      else {
        setWidget(node, "view_set", "custom");
        setWidget(node, "custom_views", value);
      }
      node._cdspRender?.();
      if (hadFocus) node._cdspHost?.querySelector('select[data-cdsp-active-view="true"]')?.focus();
    });
    viewSelect.dataset.cdspActiveView = "true";
    viewSelect.className = "cdsp-preset";
    modeRow.append(viewSelect);
  }
  const clear = el("button", "cdsp-smallbtn", "Clear");
  clear.type = "button";
  clear.addEventListener("click", () => {
    if (type === "expression") writeSelection(node, selectionConfig(type), []);
    else {
      const mode = widgetValue(node, "sheet_mode", "pose_sheet");
      if (mode !== "view_sheet") {
        if (widgetValue(node, "pose_set", "") === "from_control") setWidget(node, "custom_poses", "");
        else writeSelection(node, selectionConfig(type, "pose"), []);
      }
      if (mode !== "pose_sheet") writeSelection(node, selectionConfig(type, "view"), []);
    }
    node._cdspRender?.();
  });
  modeRow.append(clear);
  shell.append(modeRow);

  const selectionWrap = el("div", "cdsp-selection");
  if (type === "expression") {
    selectionWrap.append(makeCardSection(node, type, "expression", "Expressions", false));
  } else {
    const mode = widgetValue(node, "sheet_mode", "pose_sheet");
    if (mode === "pose_view_matrix") {
      const matrix = el("div", "cdsp-matrix");
      matrix.append(makeCardSection(node, type, "pose", "Poses", true), makeCardSection(node, type, "view", "Views", true));
      selectionWrap.append(matrix);
    } else if (mode === "view_sheet") selectionWrap.append(makeCardSection(node, type, "view", "Views", false));
    else selectionWrap.append(makeCardSection(node, type, "pose", "Poses", false));
  }
  shell.append(selectionWrap);

  const layout = readLayout(node);
  const cells = cellDescriptors(node, type);
  shell.append(makeDetailPanel(node, type, layout, cells));
  const foot = el("div", "cdsp-foot");
  foot.append(el("span", "", count > MAX_SHEET_CELLS ? `${MAX_SHEET_CELLS}-cell backend cap exceeded` : "A prompt layout guide. Exact geometry and generation quality are not guaranteed."), el("span", count > MAX_SHEET_CELLS ? "cdsp-warn" : "", count > MAX_SHEET_CELLS ? "Reduce selection" : "Saved immediately"));
  shell.append(foot);
  root.append(shell);
  if (prevShellScroll) shell.scrollTop = prevShellScroll;
  const newGrids = shell.querySelectorAll(".cdsp-grid");
  prevGridScrolls.forEach((scrollTop, idx) => {
    if (newGrids[idx] && scrollTop) newGrids[idx].scrollTop = scrollTop;
  });
  if (focusState && focusState.index >= 0) {
    const focusables = Array.from(shell.querySelectorAll("button,input,select,textarea"));
    const replacement = focusables[focusState.index];
    if (replacement && replacement.tagName === focusState.tag) {
      replacement.focus({ preventScroll: true });
      if (focusState.selectionStart !== null && typeof replacement.setSelectionRange === "function") {
        try { replacement.setSelectionRange(focusState.selectionStart, focusState.selectionEnd); } catch (_) { /* unsupported input type */ }
      }
    }
  }
}
function installPlannerUI(node, type) {
  injectStyle();
  const hiddenNames = type === "expression" ? HIDDEN_EXPRESSION_WIDGETS : HIDDEN_POSE_WIDGETS;
  for (const name of hiddenNames) hideWidget(widget(node, name));
  const host = document.createElement("div");
  const widgetInstance = node.addDOMWidget(`character_designer_sheet_planner_${type}`, "CD_SHEET_PLANNER", host, {
    serialize: false,
    hideOnZoom: false,
    margin: 4,
    getMinHeight: () => type === "expression" ? 680 : 720,
    getHeight: () => type === "expression" ? 760 : 800,
    onDraw: drawn => { drawn.width = undefined; },
  });
  widgetInstance.options ??= {};
  widgetInstance.options.serialize = false;
  widgetInstance.serialize = false;
  node.min_size = [620, type === "expression" ? 760 : 800];
  if ((node.size?.[0] || 0) < 700 || (node.size?.[1] || 0) < (type === "expression" ? 820 : 860)) {
    node.setSize?.([Math.max(760, node.size?.[0] || 0), Math.max(type === "expression" ? 920 : 980, node.size?.[1] || 0)]);
  }
  let lastSignature = "";
  const signature = () => JSON.stringify({
    mode: widgetValue(node, "sheet_mode", ""), poseSet: widgetValue(node, "pose_set", ""), poses: widgetValue(node, "custom_poses", ""),
    viewSet: widgetValue(node, "view_set", ""), views: widgetValue(node, "custom_views", ""), expressionSet: widgetValue(node, "expression_set", ""),
    expressions: widgetValue(node, "custom_expressions", ""), layout: readLayout(node), view: widgetValue(node, "view", ""),
    charDesc: widgetValue(node, "character_description", ""), negPrompt: widgetValue(node, "negative_prompt", ""),
    refRoles: widgetValue(node, "reference_roles", ""), embedNeg: widgetValue(node, "embed_negative_in_prompt", false),
    referenceStyle: widgetValue(node, "reference_style", ""), promptStyle: widgetValue(node, "prompt_style", ""), sheetName: widgetValue(node, "sheet_name", ""),
    batchWidth: widgetValue(node, "batch_width", ""), batchHeight: widgetValue(node, "batch_height", ""), batchSeed: widgetValue(node, "batch_seed", ""),
    batchSteps: widgetValue(node, "batch_steps", ""), batchCfg: widgetValue(node, "batch_cfg", ""), batchSampler: widgetValue(node, "batch_sampler", ""),
    batchScheduler: widgetValue(node, "batch_scheduler", ""), batchSeedMode: widgetValue(node, "batch_seed_mode", ""),
    batchReferenceMode: widgetValue(node, "batch_reference_mode", ""), batchReferenceEnd: widgetValue(node, "batch_reference_end_percent", ""),
    batchCacheMode: widgetValue(node, "batch_cache_mode", ""),
    poseControlMethod: widgetValue(node, "pose_control_method", ""), poseControlMap: widgetValue(node, "pose_control_map_mode", ""), poseControlStrength: widgetValue(node, "pose_control_strength", ""),
    poseControlStart: widgetValue(node, "pose_control_start_percent", ""), poseControlEnd: widgetValue(node, "pose_control_end_percent", ""),
    poseReferenceEncoder: widgetValue(node, "pose_reference_encoder", ""),
    expressionMode: widgetValue(node, "batch_expression_mode", ""), transferSource: widgetValue(node, "transfer_source", ""),
    transferStrength: widgetValue(node, "transfer_strength", ""), transferCrop: widgetValue(node, "transfer_crop_factor", ""),
    transferStyle: widgetValue(node, "transfer_style", ""), transferRefineMode: widgetValue(node, "transfer_refine_mode", ""),
    transferRefineDenoise: widgetValue(node, "transfer_refine_denoise", ""),
    tab: node._cdspActiveTab || "layout", selectedPreviewIndex: node._cdspSelectedPreviewIndex ?? -1, width: node.size?.[0] || 0,
  });
  const renderIfNeeded = force => {
    if (node._cdspTextEditing) return;
    const next = signature();
    if (force || next !== lastSignature) {
      lastSignature = next;
      renderPlanner(host, node, type);
    }
  };
  let pendingRaf = 0;
  let pendingForce = false;
  const scheduleRender = (force = false) => {
    if (force) pendingForce = true;
    if (pendingRaf) return;
    pendingRaf = requestAnimationFrame(() => {
      pendingRaf = 0;
      const runForce = pendingForce;
      pendingForce = false;
      renderIfNeeded(runForce);
    });
  };
  const isPlainTextControl = target => target?.tagName === "TEXTAREA" || (target?.tagName === "INPUT" && target.type === "text");
  host.addEventListener("focusin", event => {
    if (isPlainTextControl(event.target)) node._cdspTextEditing = true;
  });
  host.addEventListener("focusout", event => {
    if (isPlainTextControl(event.target)) node._cdspTextEditing = false;
    scheduleRender(false);
  });
  const wrapWidgetCallbacks = () => {
    for (const item of node.widgets || []) {
      if (!item || item === widgetInstance || item._cdspCallbackWrapped) continue;
      item._cdspCallbackWrapped = true;
      const origCb = item.callback;
      item.callback = function () {
        const res = origCb ? origCb.apply(this, arguments) : undefined;
        scheduleRender(false);
        return res;
      };
    }
  };
  wrapWidgetCallbacks();
  node._cdspHost = host;
  node._cdspRender = () => renderIfNeeded(true);
  renderIfNeeded(true);

  const origResize = node.onResize;
  node.onResize = function () {
    const res = origResize ? origResize.apply(this, arguments) : undefined;
    scheduleRender(false);
    return res;
  };
  const remove = node.onRemoved;
  node.onRemoved = function () {
    if (pendingRaf) {
      cancelAnimationFrame(pendingRaf);
      pendingRaf = 0;
    }
    return remove?.apply(this, arguments);
  };
  const configure = node.onConfigure;
  node.onConfigure = function () {
    const result = configure?.apply(this, arguments);
    for (const name of hiddenNames) hideWidget(widget(node, name));
    wrapWidgetCallbacks();
    setTimeout(() => scheduleRender(true), 50);
    return result;
  };
}

app.registerExtension({
  name: "CharacterDesigner.SheetPlannerUI",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const type = nodeData.name === "CharacterDesignerPoseSheetPlanner" ? "pose" : nodeData.name === "CharacterDesignerExpressionSheetPlanner" ? "expression" : null;
    if (!type) return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
      try { installPlannerUI(this, type); } catch (error) { console.warn("Character Designer sheet planner UI failed", error); }
      return result;
    };
  },
});
