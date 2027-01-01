import { app } from "../../scripts/app.js";

// Each node's editor iframe needs to know which graph node it belongs to so it
// can tag its /CharacterDesigner pushes with that id. The iframe can't read this at
// creation (the node id isn't assigned until the node joins the graph), so it
// asks the host when it's ready and we answer here.
const iframeToNode = new Map();

// Floor under which the node must never shrink: the widget's min-height
// feeds litegraph's own min-size math, and the node floor is re-enforced by
// the guards below because the current frontend's Vue-side resize path never
// calls node.onResize and workflow restore bypasses it entirely.
const NODE_MIN_SIZE = [440, 480];
const DEFAULT_NODE_SIZE = [720, 1080];
const PRIOR_OUTPUT_HEAVY_DEFAULT_SIZE = [720, 840];
const EDITOR_MIN_HEIGHT = 340;

window.addEventListener("message", (event) => {
    if (!event.source || !event.data?.type) return;
    for (const [iframe, node] of iframeToNode) {
        if (iframe.contentWindow !== event.source) continue;
        if (event.data.type === "characterDesigner:request_node_id") {
            event.source.postMessage(
                { type: "characterDesigner:node_id", node_id: String(node.id) },
                "*"
            );
            return;
        }
        if (event.data.type === "characterDesigner:scene_state" && event.data.scene) {
            const serialized = JSON.stringify(event.data.scene);
            if (node.properties?.characterDesigner_scene_state !== serialized) {
                node.properties = node.properties || {};
                node.properties.characterDesigner_scene_state = serialized;
                node.setDirtyCanvas?.(true, true);
            }
            return;
        }
    }
});

app.registerExtension({
    name: "CharacterDesigner.3DPoser",
    async beforeRegisterNodeDef(nodeType, nodeData, app) {
        // Find our python class name
        if (nodeData.name === "CharacterDesigner3DPoser") {
            // Keep the original onNodeCreated if any
            if (nodeType.prototype.__charDesignerWrapped) return;
            nodeType.prototype.__charDesignerWrapped = true;
            const onNodeCreated = nodeType.prototype.onNodeCreated;

            nodeType.prototype.onNodeCreated = function () {
                const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
                if (this.__charDesignerUI) return r;
                this.__charDesignerUI = true;

                // Create an iframe to embed our natively hosted frontend
                const iframe = document.createElement("iframe");

                // Point to the native aiohttp static route registered in character_designer/routes.py
                iframe.src = `/character_designer_ui/index.html?v=${Date.now()}`;
                Object.assign(iframe.style, {
                    width: "100%",
                    height: "100%",
                    border: "none",
                    borderRadius: "8px",
                    colorScheme: "inherit",
                });

                function parseHostColor(value) {
                    if (!value) return null;
                    value = value.trim();
                    let r, g, b, a = 1;
                    let m = value.match(/^#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$/i);
                    if (m) {
                        let hex = m[1];
                        if (hex.length === 3) hex = hex.split("").map((c) => c + c).join("");
                        r = parseInt(hex.slice(0, 2), 16);
                        g = parseInt(hex.slice(2, 4), 16);
                        b = parseInt(hex.slice(4, 6), 16);
                        if (hex.length === 8) a = parseInt(hex.slice(6, 8), 16) / 255;
                    } else {
                        m = value.match(/^rgba?\(([^)]+)\)$/i);
                        if (!m) return null;
                        const parts = m[1].split(/[\s,\/]+/).filter(Boolean).map(Number);
                        if (parts.length < 3 || parts.slice(0, 3).some(Number.isNaN)) return null;
                        [r, g, b] = parts;
                        if (parts.length > 3 && !Number.isNaN(parts[3])) a = parts[3];
                    }
                    if (a <= 0.05) return null;
                    return { r, g, b };
                }

                function hostPaletteScheme() {
                    const rootStyle = getComputedStyle(document.documentElement);
                    const bodyStyle = document.body ? getComputedStyle(document.body) : null;
                    const samples = [
                        rootStyle.getPropertyValue("--comfy-menu-bg"),
                        rootStyle.getPropertyValue("--bg-color"),
                        bodyStyle ? bodyStyle.backgroundColor : "",
                        rootStyle.backgroundColor,
                    ];
                    for (const sample of samples) {
                        const color = parseHostColor(sample);
                        if (!color) continue;
                        const luminance = (0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b) / 255;
                        return luminance >= 0.55 ? "light" : "dark";
                    }
                    const hostScheme = rootStyle.colorScheme || (bodyStyle && bodyStyle.colorScheme) || "";
                    if (hostScheme.includes("light") && !hostScheme.includes("dark")) return "light";
                    return "dark";
                }

                let lastScheme = "";
                function syncIframeColorScheme() {
                    const scheme = hostPaletteScheme();
                    if (scheme !== lastScheme) {
                        iframe.style.colorScheme = scheme;
                        lastScheme = scheme;
                    }
                }

                syncIframeColorScheme();
                const schemeObserver = new MutationObserver(syncIframeColorScheme);
                schemeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["style", "class", "data-theme", "data-palette", "data-bv-theme", "data-bv-appearance"] });
                if (document.body) {
                    schemeObserver.observe(document.body, { attributes: true, attributeFilter: ["style", "class", "data-theme", "data-palette", "data-bv-theme", "data-bv-appearance"] });
                }
                let themeSyncCleaned = false;
                const cleanupThemeSync = () => {
                    if (themeSyncCleaned) return;
                    themeSyncCleaned = true;
                    schemeObserver.disconnect();
                };

                // Add the widget as a DOM widget in LiteGraph. The row is
                // growable and uncapped, so the layout hands it every pixel
                // left under the rows above — the editor fills the node's
                // content area at any size instead of clipping or floating.
                //
                // It must NOT carry a computeSize on frontends that read
                // computeLayoutSize: computeSize wins the sizing lookup and
                // pins the row to a fixed height derived from the node height,
                // which feeds back into the node's min-height math and makes
                // the node grow itself taller (the "very tall node" bug).
                const widget = this.addDOMWidget("CharacterDesignerViewer", "iframe", iframe, {
                    serialize: false,
                    hideOnZoom: false,
                    margin: 4,
                    // Floor the editor can degrade to before the node itself
                    // must grow; no maxHeight so the row fills all spare space.
                    getMinHeight: () => EDITOR_MIN_HEIGHT,
                });

                // Store editor state in node properties rather than widgets: it
                // still serializes with the workflow, but does not become a
                // backend prompt input or visible widget row.
                const sendStoredSceneState = () => {
                    let scene = this.properties?.characterDesigner_scene_state;
                    if (!scene || !iframe.contentWindow) return;
                    try {
                        if (typeof scene === "string") scene = JSON.parse(scene);
                        // ComfyUI stores properties in reactive proxies; clone to
                        // plain JSON before posting across the iframe boundary.
                        const scenePayload = JSON.parse(JSON.stringify(scene));
                        iframe.contentWindow.postMessage({ type: "characterDesigner:restore_scene", scene: scenePayload }, "*");
                    } catch (err) {
                        console.warn("Character Designer: ignoring invalid serialized scene state", err);
                    }
                };
                iframe.addEventListener("load", () => setTimeout(sendStoredSceneState, 500));

                // Legacy frontends whose widget object has no
                // computeLayoutSize still size DOM rows from computeSize —
                // give that path the same "fill the space below my y offset"
                // math against the same floor.
                if (!("computeLayoutSize" in widget)) {
                    widget.computeSize = () => [
                        this.size?.[0] ?? 600,
                        Math.max((this.size?.[1] ?? 650) - (widget.y || 0) - (widget.margin ?? 0) - 4, EDITOR_MIN_HEIGHT),
                    ];
                }

                // Register the iframe so its node_id handshake can be answered
                iframeToNode.set(iframe, this);
                const releaseIframe = () => iframeToNode.delete(iframe);

                // Enforce the node size floor from every direction: min_size
                // for frontends that honor it, onResize for canvas-side
                // resizes/setSize calls, onConfigure for workflow restores
                // (which write size without firing onResize), and a
                // ResizeObserver on the iframe for Vue-side resizes that
                // bypass onResize entirely.
                this.min_size = [...NODE_MIN_SIZE];
                this.setSize([...DEFAULT_NODE_SIZE]);

                const enforceMinSize = () => {
                    const w = this.size?.[0] ?? 0;
                    const h = this.size?.[1] ?? 0;
                    if (w === PRIOR_OUTPUT_HEAVY_DEFAULT_SIZE[0] && h === PRIOR_OUTPUT_HEAVY_DEFAULT_SIZE[1]) {
                        this.setSize([...DEFAULT_NODE_SIZE]);
                        return;
                    }
                    if (w < NODE_MIN_SIZE[0] || h < NODE_MIN_SIZE[1]) {
                        this.setSize([
                            Math.max(w, NODE_MIN_SIZE[0]),
                            Math.max(h, NODE_MIN_SIZE[1]),
                        ]);
                    }
                };

                const nodeOnResize = this.onResize;
                this.onResize = function () {
                    const r = nodeOnResize ? nodeOnResize.apply(this, arguments) : undefined;
                    enforceMinSize();
                    return r;
                };

                const nodeOnConfigure = this.onConfigure;
                this.onConfigure = function () {
                    const r = nodeOnConfigure ? nodeOnConfigure.apply(this, arguments) : undefined;
                    enforceMinSize();
                    setTimeout(sendStoredSceneState, 800);
                    return r;
                };

                const minSizeGuard = new ResizeObserver(enforceMinSize);
                minSizeGuard.observe(iframe);

                const widgetOnRemove = widget.onRemove;
                widget.onRemove = function () {
                    minSizeGuard.disconnect();
                    cleanupThemeSync();
                    releaseIframe();
                    return widgetOnRemove ? widgetOnRemove.apply(this, arguments) : undefined;
                };
                const nodeOnRemoved = this.onRemoved;
                this.onRemoved = function () {
                    minSizeGuard.disconnect();
                    cleanupThemeSync();
                    releaseIframe();
                    return nodeOnRemoved ? nodeOnRemoved.apply(this, arguments) : undefined;
                };

                return r;
            };
        }
    }
});
