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
  ["hands", "Hands"], ["eyes", "Eyes"], ["legs", "Legs"], ["mouth", "Mouth"], ["feet", "Feet"],
  ["breasts", "Breasts"], ["groin", "Groin"], ["butt", "Butt"],
].map(([key, label]) => ({ key, label }));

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
const HIDDEN_POSE_WIDGETS = [
  "sheet_mode", "pose_set", "custom_poses", "view_set", "custom_views", "medium",
  "layout", "columns", "short_edge", "aspect", "gap", "padding", "captions", "background", "background_color", "fit",
];
const HIDDEN_EXPRESSION_WIDGETS = [
  "expression_set", "custom_expressions", "view", "medium",
  "layout", "columns", "short_edge", "aspect", "gap", "padding", "captions", "background", "background_color", "fit",
];

function injectStyle() {
  if (document.getElementById("cd-sheet-planner-style")) return;
  const style = document.createElement("style");
  style.id = "cd-sheet-planner-style";
  style.textContent = `
.cdsp{box-sizing:border-box;width:100%;height:100%;min-height:560px;padding:10px;border-radius:10px;background:#151b22;color:#dbe5ee;font:12px/1.35 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;overflow:auto;border:1px solid #293746}
.cdsp *{box-sizing:border-box}.cdsp button,.cdsp select,.cdsp input{font:inherit}.cdsp-header{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;margin-bottom:8px}.cdsp-title{font-size:15px;font-weight:700;color:#f1f7fb}.cdsp-subtitle{font-size:11px;color:#8fa4b5;margin-top:2px}.cdsp-count{font-size:11px;color:#7ed7c6;white-space:nowrap;padding-top:2px}.cdsp-modes{display:flex;gap:5px;align-items:center;flex-wrap:wrap;margin:6px 0 8px}.cdsp-mode,.cdsp-smallbtn{border:1px solid #33465a;background:#1c2630;color:#c8d6e2;border-radius:7px;padding:5px 8px;cursor:pointer}.cdsp-mode.active{background:#15483f;border-color:#28b893;color:#cffff1}.cdsp-smallbtn:hover,.cdsp-mode:hover{border-color:#5f839c}.cdsp-preset{flex:1;min-width:130px;background:#101820;color:#dbe5ee;border:1px solid #33465a;border-radius:7px;padding:5px}.cdsp-section{margin:7px 0}.cdsp-section-title{display:flex;justify-content:space-between;color:#91a9bb;font-size:11px;margin:0 1px 5px;text-transform:uppercase;letter-spacing:.04em}.cdsp-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(94px,1fr));gap:6px;max-height:252px;overflow:auto;padding-right:2px}.cdsp-grid.compact{max-height:182px}.cdsp-card{position:relative;min-height:94px;border:1px solid #314356;border-radius:8px;background:#1b2630;color:#d8e5ee;padding:5px 4px 6px;display:flex;flex-direction:column;align-items:center;justify-content:flex-start;gap:3px;cursor:pointer}.cdsp-card:hover{border-color:#63839b;background:#202d38}.cdsp-card.selected{border-color:#26c79e;background:#153d38;box-shadow:inset 0 0 0 1px rgba(38,199,158,.28)}.cdsp-card svg{width:52px;height:52px;color:#b8c9d5;flex:none}.cdsp-card.selected svg{color:#c9fff0}.cdsp-card-label{font-size:10px;line-height:1.15;text-align:center;min-height:22px;display:flex;align-items:center}.cdsp-check{position:absolute;top:4px;right:4px;width:15px;height:15px;border-radius:50%;display:grid;place-items:center;background:#23b78f;color:white;font-size:11px;opacity:0}.cdsp-card.selected .cdsp-check{opacity:1}.cdsp-controls{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-top:8px}.cdsp-control label{display:block;color:#8fa4b5;font-size:10px;margin-bottom:2px}.cdsp-control select,.cdsp-control input{width:100%;background:#101820;color:#dbe5ee;border:1px solid #33465a;border-radius:6px;padding:4px;min-height:26px}.cdsp-control input[type=color]{padding:1px;height:27px}.cdsp-checkrow{display:flex;align-items:end;gap:5px;padding-bottom:4px;color:#c8d6e2}.cdsp-checkrow input{width:auto}.cdsp-previewwrap{margin-top:9px}.cdsp-preview-head{display:flex;justify-content:space-between;color:#8fa4b5;font-size:11px;margin-bottom:4px}.cdsp-preview{position:relative;width:100%;height:154px;margin:auto;background:#202028;border:1px solid #344657;border-radius:6px;overflow:hidden}.cdsp-cell{position:absolute;border:1px solid rgba(210,225,235,.36);background:rgba(93,125,147,.18);overflow:hidden}.cdsp-cell span{position:absolute;left:2px;right:2px;bottom:1px;font-size:7px;color:#dce8f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.cdsp-caption{position:absolute;left:0;right:0;bottom:0;height:8px;background:rgba(0,0,0,.28)}.cdsp-foot{display:flex;justify-content:space-between;gap:8px;color:#8fa4b5;font-size:10px;margin-top:5px}.cdsp-warn{color:#e7bc73}.cdsp-mode-note{padding:4px 0 0;color:#8fa4b5;font-size:10px}.cdsp-matrix{display:grid;grid-template-columns:1fr;gap:4px}.cdsp-selection{min-width:0}.cdsp.wide{display:grid;grid-template-columns:minmax(0,1fr) 270px;column-gap:10px;align-content:start}.cdsp.wide .cdsp-header,.cdsp.wide .cdsp-modes,.cdsp.wide .cdsp-foot{grid-column:1/-1}.cdsp.wide .cdsp-selection{grid-column:1;grid-row:3/span 3}.cdsp.wide .cdsp-controls{grid-column:2;grid-row:3;grid-template-columns:repeat(2,minmax(0,1fr));margin-top:0}.cdsp.wide .cdsp-previewwrap{grid-column:2;grid-row:4;margin-top:0}.cdsp.wide .cdsp-matrix{grid-template-columns:1fr 1fr}.cdsp.wide .cdsp-grid{grid-template-columns:repeat(auto-fill,minmax(102px,1fr));max-height:430px}.cdsp.wide .cdsp-grid.compact{max-height:205px}`;
  document.head.append(style);
}

function splitKeys(value) {
  return String(value || "").replace(/\n/g, ",").replace(/;/g, ",").split(",").map(x => x.trim().toLowerCase()).filter(Boolean);
}
function sameKeys(a, b) {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}
function uniqueCanonical(keys, canonical) {
  const wanted = new Set(keys);
  return canonical.map(x => x.key).filter(key => wanted.has(key));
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
function hideWidget(item) {
  if (!item) return;
  item.hidden = true;
  const element = item.element ?? item.inputEl;
  if (element) element.hidden = true;
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function line(x1, y1, x2, y2) {
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
}
function stickFigure(parts) {
  const body = parts.body || [[32, 18, 32, 38]];
  const arms = parts.arms || [];
  const legs = parts.legs || [];
  const extra = parts.extra || "";
  const head = parts.head || [32, 11, 6];
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"><circle cx="${head[0]}" cy="${head[1]}" r="${head[2]}"/>${[...body, ...arms, ...legs].map(v => line(...v)).join("")}${extra}</g></svg>`;
}
function poseIcon(key) {
  const down = [[32, 22, 24, 35], [32, 22, 40, 35]];
  const straight = [[32, 38, 27, 56], [32, 38, 37, 56]];
  const map = {
    neutral: { arms: down, legs: straight },
    "a-pose": { arms: [[32, 22, 20, 31], [32, 22, 44, 31]], legs: [[32, 38, 25, 56], [32, 38, 39, 56]] },
    "t-pose": { arms: [[32, 22, 15, 22], [32, 22, 49, 22]], legs: straight },
    sitting: { body: [[32, 19, 31, 36]], arms: [[31, 23, 23, 34], [31, 23, 40, 39]], legs: [[31, 36, 22, 43], [22, 43, 37, 49], [31, 36, 44, 45]], extra: line(15, 55, 51, 55) },
    kneeling: { body: [[32, 19, 32, 38]], arms: down, legs: [[32, 38, 25, 45], [25, 45, 25, 55], [32, 38, 39, 45], [39, 45, 39, 55]], extra: line(18, 56, 47, 56) },
    crouching: { body: [[31, 22, 31, 34]], arms: [[31, 25, 23, 35], [31, 25, 39, 35]], legs: [[31, 34, 22, 39], [22, 39, 28, 52], [31, 34, 42, 39], [42, 39, 36, 52]], extra: line(18, 55, 48, 55) },
    lying: { head: [12, 43, 5], body: [[17, 43, 43, 43]], arms: [[24, 43, 20, 52], [31, 43, 39, 51]], legs: [[43, 43, 55, 38], [43, 43, 55, 49]] },
    walking: { arms: [[32, 22, 23, 32], [32, 22, 42, 30]], legs: [[32, 38, 23, 49], [23, 49, 20, 57], [32, 38, 41, 48], [41, 48, 46, 55]] },
    contrapposto: { body: [[31, 18, 34, 38]], arms: [[32, 22, 25, 35], [33, 22, 41, 33]], legs: [[34, 38, 29, 56], [34, 38, 42, 51], [42, 51, 39, 56]] },
    "hands-on-hips": { arms: [[32, 22, 24, 29], [24, 29, 29, 34], [32, 22, 40, 29], [40, 29, 35, 34]], legs: straight },
    "arms-crossed": { arms: [[32, 22, 24, 29], [24, 29, 40, 27], [32, 22, 40, 30], [40, 30, 25, 28]], legs: straight },
    "reach-camera": { arms: [[32, 22, 24, 35], [32, 22, 49, 17]], legs: straight, extra: '<circle cx="53" cy="15" r="3" fill="currentColor" stroke="none"/>' },
    "hair-touch": { arms: [[32, 22, 24, 35], [32, 22, 38, 13], [38, 13, 35, 7]], legs: straight },
  };
  return stickFigure(map[key] || map.neutral);
}
function detailIcon(key) {
  const shapes = {
    hands: '<path d="M22 35V20q0-4 4-4t4 4v10m0-8q0-4 4-4t4 4v13m0-8q0-4 4-4t4 4v17q0 12-12 12t-12-12z"/>',
    eyes: '<path d="M10 32q11-13 22-13t22 13q-11 13-22 13T10 32z"/><circle cx="32" cy="32" r="5"/>',
    legs: '<path d="M25 9v25l-5 20m17-45v25l6 20M20 54h8m9 0h9"/>',
    mouth: '<path d="M17 31q8-8 15-1q7-7 15 1q-7 11-15 11t-15-11z"/><path d="M20 33q12 5 24 0"/>',
    feet: '<path d="M16 42q9-3 15 3v8H13q-4 0-4-4t7-7zm32 0q-9-3-15 3v8h18q4 0 4-4t-7-7z"/>',
    breasts: '<path d="M16 39q0-13 10-13t10 13q0 8-10 8t-10-8zm18 0q0-13 10-13t10 13q0 8-10 8t-10-8z" transform="translate(-3 -4) scale(.9)"/>',
    groin: '<path d="M22 15h20l6 34H16zM25 42q7-8 14 0"/>',
    butt: '<path d="M19 18q13-8 26 0q6 18 0 31q-13 8-26 0q-6-18 0-31zM32 20v31"/>',
  };
  if (shapes[key]) return `<svg viewBox="0 0 64 64" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">${shapes[key]}</g></svg>`;
  return "";
}
function viewIcon(key) {
  const detail = detailIcon(key);
  if (detail) return detail;
  const isHead = key.startsWith("face") || key.startsWith("portrait") || key === "head-back";
  const isBack = key.includes("back") || key === "over-shoulder";
  const direction = key.includes("left") ? -1 : key.includes("right") || key.includes("profile") || key.includes("three-quarter") ? 1 : 0;
  if (isHead) {
    const face = isBack ? "" : direction === 0 ? '<path d="M25 30h4m8 0h4M28 40q4 3 8 0"/>' : direction < 0 ? '<path d="M25 30h5M27 40q5 3 9 0"/><path d="M20 31l-5 3 5 3"/>' : '<path d="M34 30h5M28 40q5 3 9 0"/><path d="M44 31l5 3-5 3"/>';
    const hair = isBack ? '<path d="M22 22q10-11 20 0v19q-10 7-20 0z"/>' : "";
    return `<svg viewBox="0 0 64 64" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"><path d="M32 9c-9 0-15 7-15 17 0 11 7 20 15 20s15-9 15-20c0-10-6-17-15-17z"/><path d="M20 60q2-10 12-13m12 0q10 3 12 13"/>${face}${hair}</g></svg>`;
  }
  const angle = key === "high-angle" ? '<path d="M18 10l10 7M46 10l-10 7"/>' : key === "low-angle" ? '<path d="M18 56l10-7m18 7l-10-7"/>' : "";
  const turn = direction ? `<path d="M${direction < 0 ? 22 : 42} 32h8m${direction < 0 ? "-5-5" : "-3-5"}l5 5-5 5" transform="scale(${direction},1) translate(${direction < 0 ? -64 : 0},0)"/>` : "";
  const backMarks = isBack ? '<path d="M25 21h14M27 28h10"/>' : '<path d="M26 19h4m6 0h4"/>';
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="32" cy="11" r="6"/><path d="M32 18v20M32 22l-8 12m8-12l8 12M32 38l-6 18m6-18l7 18"/>${backMarks}${angle}${turn}</g></svg>`;
}
function expressionIcon(key) {
  const eyes = {
    neutral: 'M24 29h4m8 0h4', smile: 'M23 28q3-4 6 0m6 0q3-4 6 0', smirk: 'M24 29h4m8 0h4', frown: 'M22 26l7 3m6 0l7-3', anger: 'M21 25l8 4m6 0l8-4', fear: 'M23 26q3-3 6 0m6 0q3-3 6 0', surprised: 'M23 26q3-3 6 0m6 0q3-3 6 0', embarrassed: 'M23 29q3 3 6 0m6 0q3 3 6 0', crying: 'M23 29h5m8 0h5', "closed-eyes": 'M23 30q3 3 6 0m6 0q3 3 6 0', "lips-parted": 'M24 29h4m8 0h4', laugh: 'M23 28q3-4 6 0m6 0q3-4 6 0', pout: 'M24 29h4m8 0h4', wink: 'M23 29q3 3 6 0m6-1h5', disgust: 'M22 27l7 2m6 0l7-2', determined: 'M22 27l7 2m6 0l7-2', pain: 'M23 28q3-3 6 0m6 0q3-3 6 0', aroused: 'M23 28q3-4 6 0m6 0q3-4 6 0', pleasure: 'M23 29q3 3 6 0m6 0q3 3 6 0', orgasm: 'M23 28q3-4 6 0m6 0q3-4 6 0', "tongue-out": 'M24 29h4m8 0h4', ahego: 'M23 28l5 4m0-4l-5 4m8-4l5 4m0-4l-5 4',
  }[key] || 'M24 29h4m8 0h4';
  const mouth = {
    neutral: 'M28 40h8', smile: 'M26 38q6 8 12 0', smirk: 'M28 40q6 2 10-3', frown: 'M27 42q5-5 10 0', anger: 'M27 41h10M25 36h14', fear: 'M29 39a3 4 0 1 0 .1 0z', surprised: 'M32 37a3 5 0 1 0 .1 0z', embarrassed: 'M27 40q5 2 10 0M21 35l3 2m16-2l3 2', crying: 'M27 41q5-4 10 0M24 32l-2 7m18-7l2 7', "closed-eyes": 'M27 39q5 5 10 0', "lips-parted": 'M27 38q5 3 10 0q-2 5-5 5t-5-5z', laugh: 'M25 37q7 10 14 0q-7 4-14 0z', pout: 'M29 40q3-2 6 0q-3 3-6 0z', wink: 'M26 38q6 7 12 0', disgust: 'M26 41q6-4 12 0', determined: 'M27 40h10', pain: 'M26 40l3-2 3 2 3-2 3 2', aroused: 'M27 38q5 6 10 0', pleasure: 'M26 38q6 7 12 0', orgasm: 'M25 37q7 10 14 0', "tongue-out": 'M27 38h10q-1 8-5 8t-5-8z', ahego: 'M27 38h10q-1 9-5 9t-5-9z',
  }[key] || 'M28 40h8';
  return `<svg viewBox="0 0 64 64" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M32 9c-9 0-15 7-15 17 0 11 7 20 15 20s15-9 15-20c0-10-6-17-15-17z"/><path d="${eyes}"/><path d="${mouth}"/></g></svg>`;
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
function layoutRects(count, state) {
  const [sheetW, sheetH] = canvasSize(state.shortEdge, state.aspect);
  const pad = Math.max(0, Number(state.padding) || 0);
  const gap = Math.max(0, Number(state.gap) || 0);
  const contentW = Math.max(32, sheetW - 2 * pad);
  const contentH = Math.max(32, sheetH - 2 * pad);
  if (!count) return { canvas: [sheetW, sheetH], rects: [] };
  let columns = Math.max(1, Number(state.columns) || 1);
  let rows;
  if (state.layout === "turnaround") { columns = count; rows = 1; }
  else if (state.layout === "hero-left") rows = Math.max(1, Math.ceil(Math.max(0, count - 1) / columns));
  else rows = Math.max(1, Math.ceil(count / columns));
  const totalColumns = state.layout === "hero-left" ? columns + 1 : columns;
  const colW = (contentW - gap * (totalColumns - 1)) / totalColumns;
  const rowH = (contentH - gap * (rows - 1)) / rows;
  const captionBand = state.captions ? 22 : 0;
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
    const x = pad + Math.round(col * (colW + gap));
    const y = pad + Math.round(row * (rowH + gap));
    const w = Math.round(colW * colSpan + gap * (colSpan - 1));
    let h = Math.round(rowH * rowSpan + gap * (rowSpan - 1));
    if (captionBand) h -= captionBand;
    rects.push([x, y, Math.max(32, w), Math.max(32, h)]);
  }
  return { canvas: [sheetW, sheetH], rects };
}
function readLayout(node) {
  return {
    layout: widgetValue(node, "layout", "grid"), columns: Number(widgetValue(node, "columns", 5)) || 5,
    shortEdge: Number(widgetValue(node, "short_edge", 1536)) || 1536, aspect: widgetValue(node, "aspect", "3:2"),
    gap: Number(widgetValue(node, "gap", 16)) || 0, padding: Number(widgetValue(node, "padding", 24)) || 0,
    captions: widgetValue(node, "captions", true) === true, background: widgetValue(node, "background", "neutral"),
    backgroundColor: widgetValue(node, "background_color", "#101014"), fit: widgetValue(node, "fit", "contain"),
    medium: widgetValue(node, "medium", "photo"),
  };
}
function selectionConfig(type, kind) {
  if (type === "expression") return { items: EXPRESSIONS, presets: EXPRESSION_PRESETS, setWidget: "expression_set", customWidget: "custom_expressions", icon: "expression" };
  if (kind === "view") return { items: VIEWS, presets: VIEW_PRESETS, setWidget: "view_set", customWidget: "custom_views", icon: "view" };
  return { items: POSES, presets: POSE_PRESETS, setWidget: "pose_set", customWidget: "custom_poses", icon: "pose" };
}
function readSelection(node, config) {
  const preset = widgetValue(node, config.setWidget, "custom");
  if (preset !== "custom" && config.presets[preset]) return [...config.presets[preset]];
  return uniqueCanonical(splitKeys(widgetValue(node, config.customWidget, "")), config.items);
}
function writeSelection(node, config, keys) {
  const canonical = uniqueCanonical(keys, config.items);
  const preset = findPreset(canonical, config.presets);
  if (preset !== "custom") setWidget(node, config.setWidget, preset);
  else {
    setWidget(node, config.setWidget, "custom");
    setWidget(node, config.customWidget, canonical.join(","));
  }
}
function selectionCount(node, type) {
  if (type === "expression") return readSelection(node, selectionConfig(type)).length;
  const mode = widgetValue(node, "sheet_mode", "pose_sheet");
  const poses = readSelection(node, selectionConfig(type, "pose")).length;
  const views = readSelection(node, selectionConfig(type, "view")).length;
  if (mode === "pose_sheet") return poses;
  if (mode === "view_sheet") return views;
  return poses * views;
}
function cellLabels(node, type) {
  if (type === "expression") return readSelection(node, selectionConfig(type)).map(key => EXPRESSIONS.find(x => x.key === key)?.label || key);
  const mode = widgetValue(node, "sheet_mode", "pose_sheet");
  const poses = readSelection(node, selectionConfig(type, "pose"));
  const views = readSelection(node, selectionConfig(type, "view"));
  if (mode === "pose_sheet") return poses.map(key => POSES.find(x => x.key === key)?.label || key);
  if (mode === "view_sheet") return views.map(key => VIEWS.find(x => x.key === key)?.label || key);
  const labels = [];
  for (const view of views) for (const pose of poses) labels.push(`${VIEWS.find(x => x.key === view)?.label || view} · ${POSES.find(x => x.key === pose)?.label || pose}`);
  return labels;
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
function control(labelText, input) {
  const wrap = el("div", "cdsp-control");
  const label = el("label", "", labelText);
  wrap.append(label, input);
  return wrap;
}
function numberInput(value, min, max, step, onChange) {
  const input = document.createElement("input");
  input.type = "number"; input.min = min; input.max = max; input.step = step; input.value = value;
  input.addEventListener("change", () => onChange(Math.max(min, Math.min(max, Number(input.value) || min))));
  return input;
}
function makeCardSection(node, type, kind, title, compact) {
  const config = selectionConfig(type, kind);
  const selected = readSelection(node, config);
  const section = el("div", "cdsp-section");
  const head = el("div", "cdsp-section-title");
  head.append(el("span", "", title), el("span", "", `${selected.length} selected`));
  const grid = el("div", `cdsp-grid${compact ? " compact" : ""}`);
  for (const item of config.items) {
    const card = el("button", `cdsp-card${selected.includes(item.key) ? " selected" : ""}`);
    card.type = "button";
    card.title = item.label;
    const icon = el("span");
    icon.innerHTML = iconFor(config.icon, item.key);
    const label = el("span", "cdsp-card-label", item.label);
    const check = el("span", "cdsp-check", "✓");
    card.append(icon, label, check);
    card.addEventListener("click", () => {
      const current = readSelection(node, config);
      const next = current.includes(item.key) ? current.filter(key => key !== item.key) : [...current, item.key];
      writeSelection(node, config, next);
    });
    grid.append(card);
  }
  section.append(head, grid);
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
      : [["all_13", "All · 13 poses"], ["basic_5", "Basic · 5 poses"], ["action_6", "Action · 6 poses"], ["custom", "Custom poses"]];
  for (const [value, label] of presetLabels) {
    const option = document.createElement("option"); option.value = value; option.textContent = label; select.append(option);
  }
  select.value = widgetValue(node, config.setWidget, "custom");
  select.addEventListener("change", () => {
    const value = select.value;
    if (value !== "custom" && config.presets[value]) writeSelection(node, config, config.presets[value]);
    else setWidget(node, config.setWidget, "custom");
  });
  return select;
}
function renderPlanner(root, node, type) {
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
      button.addEventListener("click", () => setWidget(node, "sheet_mode", value));
      modeRow.append(button);
    }
  }
  if (type === "expression") modeRow.append(makePresetControl(node, type, "expression"));
  else if (widgetValue(node, "sheet_mode", "pose_sheet") === "view_sheet") modeRow.append(makePresetControl(node, type, "view"));
  else if (widgetValue(node, "sheet_mode", "pose_sheet") === "pose_view_matrix") {
    modeRow.append(makePresetControl(node, type, "pose"), makePresetControl(node, type, "view"));
  } else modeRow.append(makePresetControl(node, type, "pose"));
  const clear = el("button", "cdsp-smallbtn", "Clear");
  clear.type = "button";
  clear.addEventListener("click", () => {
    if (type === "expression") writeSelection(node, selectionConfig(type), []);
    else {
      const mode = widgetValue(node, "sheet_mode", "pose_sheet");
      if (mode !== "view_sheet") writeSelection(node, selectionConfig(type, "pose"), []);
      if (mode !== "pose_sheet") writeSelection(node, selectionConfig(type, "view"), []);
    }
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
  const controls = el("div", "cdsp-controls");
  controls.append(control("Style", makeSelect(MEDIUM_OPTIONS, layout.medium, value => setWidget(node, "medium", value))));
  controls.append(control("Layout", makeSelect([["grid", "Grid"], ["hero-left", "Hero left"], ["turnaround", "Turnaround"]], layout.layout, value => setWidget(node, "layout", value))));
  controls.append(control("Columns", numberInput(layout.columns, 1, 8, 1, value => setWidget(node, "columns", value))));
  controls.append(control("Short edge", numberInput(layout.shortEdge, 512, 4096, 16, value => setWidget(node, "short_edge", value))));
  controls.append(control("Aspect", makeSelect(ASPECTS.map(x => [x, x]), layout.aspect, value => setWidget(node, "aspect", value))));
  controls.append(control("Gap", numberInput(layout.gap, 0, 128, 1, value => setWidget(node, "gap", value))));
  controls.append(control("Padding", numberInput(layout.padding, 0, 256, 1, value => setWidget(node, "padding", value))));
  const captionBox = el("div", "cdsp-control");
  const captionLabel = el("label", "", "Captions");
  const captionRow = el("label", "cdsp-checkrow");
  const captionInput = document.createElement("input");
  captionInput.type = "checkbox"; captionInput.checked = layout.captions;
  captionInput.addEventListener("change", () => setWidget(node, "captions", captionInput.checked));
  captionRow.append(captionInput, document.createTextNode("show"));
  captionBox.append(captionLabel, captionRow);
  controls.append(captionBox);
  if (type === "expression") {
    const currentView = widgetValue(node, "view", "face");
    controls.append(control("Framing", makeSelect(VIEWS.filter(x => ["face", "portrait", "portrait-three-quarter", "eyes", "mouth"].includes(x.key)).map(x => [x.key, x.label]), currentView, value => setWidget(node, "view", value))));
  }
  controls.append(control("Backdrop", makeSelect([["neutral", "Neutral"], ["tan", "Tan"], ["white", "White"], ["grey", "Grey"], ["black", "Black"], ["green", "Green"], ["blue", "Blue"], ["custom", "Custom"]], layout.background, value => setWidget(node, "background", value))));
  const color = document.createElement("input");
  color.type = "color"; color.value = /^#[0-9a-f]{6}$/i.test(layout.backgroundColor) ? layout.backgroundColor : "#101014";
  color.addEventListener("change", () => setWidget(node, "background_color", color.value));
  controls.append(control("Composer color", color));
  controls.append(control("Fit", makeSelect([["contain", "Contain"], ["cover", "Cover"], ["stretch", "Stretch"]], layout.fit, value => setWidget(node, "fit", value))));
  shell.append(controls);

  const labels = cellLabels(node, type);
  const geometry = layoutRects(labels.length, layout);
  const [sheetW, sheetH] = geometry.canvas;
  const previewWrap = el("div", "cdsp-previewwrap");
  const previewHead = el("div", "cdsp-preview-head");
  const pixels = sheetW * sheetH;
  previewHead.append(el("span", "", "Layout preview"), el("span", "", `${sheetW.toLocaleString()} × ${sheetH.toLocaleString()} · ${(pixels / 1000000).toFixed(2)} MP`));
  const preview = el("div", "cdsp-preview");
  const ratio = sheetW / sheetH;
  preview.style.maxWidth = ratio >= 1 ? "100%" : `${Math.round(154 * ratio)}px`;
  preview.style.aspectRatio = `${sheetW} / ${sheetH}`;
  preview.style.height = ratio >= 1 ? "auto" : "154px";
  if (ratio >= 1) preview.style.maxHeight = "154px";
  geometry.rects.forEach((rect, index) => {
    const cell = el("div", "cdsp-cell");
    Object.assign(cell.style, {
      left: `${rect[0] / sheetW * 100}%`, top: `${rect[1] / sheetH * 100}%`,
      width: `${rect[2] / sheetW * 100}%`, height: `${(rect[3] + (layout.captions ? 22 : 0)) / sheetH * 100}%`,
    });
    if (layout.captions) cell.append(el("i", "cdsp-caption"));
    cell.append(el("span", "", labels[index] || `Cell ${index + 1}`));
    preview.append(cell);
  });
  previewWrap.append(previewHead, preview);
  shell.append(previewWrap);
  const foot = el("div", "cdsp-foot");
  foot.append(el("span", "", count > MAX_SHEET_CELLS ? `${MAX_SHEET_CELLS}-cell backend cap exceeded` : "Planner output stays modular: use selectors and assembler branches."), el("span", count > MAX_SHEET_CELLS ? "cdsp-warn" : "", count > MAX_SHEET_CELLS ? "Reduce selection" : `${count} cell${count === 1 ? "" : "s"}`));
  shell.append(foot);
  root.append(shell);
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
    getMinHeight: () => type === "expression" ? 620 : 650,
  });
  if (!("computeLayoutSize" in widgetInstance)) {
    widgetInstance.computeSize = () => [node.size?.[0] ?? 520, Math.max((node.size?.[1] ?? 900) - (widgetInstance.y || 0) - 8, type === "expression" ? 620 : 650)];
  }
  node.min_size = [560, type === "expression" ? 720 : 760];
  if (!node.graph) node.setSize?.([Math.max(node.size?.[0] || 0, 760), Math.max(node.size?.[1] || 0, type === "expression" ? 980 : 1020)]);
  let lastSignature = "";
  const signature = () => JSON.stringify({
    mode: widgetValue(node, "sheet_mode", ""), poseSet: widgetValue(node, "pose_set", ""), poses: widgetValue(node, "custom_poses", ""),
    viewSet: widgetValue(node, "view_set", ""), views: widgetValue(node, "custom_views", ""), expressionSet: widgetValue(node, "expression_set", ""),
    expressions: widgetValue(node, "custom_expressions", ""), layout: readLayout(node), view: widgetValue(node, "view", ""), width: node.size?.[0] || 0,
  });
  const renderIfNeeded = force => {
    const next = signature();
    if (force || next !== lastSignature) {
      lastSignature = next;
      renderPlanner(host, node, type);
    }
  };
  renderIfNeeded(true);
  const interval = setInterval(() => renderIfNeeded(false), 350);
  interval.unref?.();
  const remove = node.onRemoved;
  node.onRemoved = function () {
    clearInterval(interval);
    return remove?.apply(this, arguments);
  };
  const configure = node.onConfigure;
  node.onConfigure = function () {
    const result = configure?.apply(this, arguments);
    for (const name of hiddenNames) hideWidget(widget(node, name));
    setTimeout(() => renderIfNeeded(true), 50);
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
