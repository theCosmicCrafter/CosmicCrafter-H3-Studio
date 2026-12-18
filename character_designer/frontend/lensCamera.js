// ============================================================
// LENS CAMERA v1.0 — Optical lens simulation for Character Designer
// Independent module: no changes to app.js
// ============================================================
(function () {
    "use strict";

    // ============================================================
    // STATE
    // ============================================================
    var focalLength    = 50;      // mm (default: 50mm "nifty fifty")
    var distortionK    = 0.0;     // barrel distortion (0 = none)
    var blurAmount     = 0.0;     // bokeh amount (0–1)
    var vignetteAmount = 0.0;     // vignette (0–1)
    var caAmount       = 0.0;     // chromatic aberration (0–1)
    var lensMode       = "normal";

    var isPostEnabled  = false;
    var renderTarget   = null;
    var postScene      = null;
    var postCamera     = null;
    var postMaterial   = null;
    var _origRender    = null;

    // Focal presets (mm)
    var FOCAL_PRESETS  = [14, 24, 35, 50, 85, 135, 200];

    // Presets by lens mode
    var LENS_MODES = {
        normal:  { focal: 50,  distortion: 0.00 },
        angular: { focal: 24,  distortion: 0.10 },
        fisheye: { focal: 14,  distortion: 0.42 }
    };

    // ============================================================
    // OPTICAL CALCULATIONS
    // ============================================================

    /**
     * Convert focal length (mm) to vertical FOV (degrees)
     * using a full-frame 35mm sensor (36×24mm).
     */
    function fovFromFocal(mm) {
        var sensorH = 24.0; // mm (sensor height)
        return 2.0 * Math.atan(sensorH / (2.0 * mm)) * (180.0 / Math.PI);
    }

    /**
     * Convert the blur slider value (0–1) to an equivalent f-stop.
     * 0 = f/16 (stopped down / sharp), 1 = f/1.2 (open / bokeh).
     */
    function blurToFstop(v) {
        var logMin = Math.log(1.2);
        var logMax = Math.log(16.0);
        var logF   = logMax - v * (logMax - logMin);
        return "f/" + Math.exp(logF).toFixed(1);
    }

    // ============================================================
    // SHADERS GLSL
    // ============================================================

    var VERT = [
        "varying vec2 vUv;",
        "void main() {",
        "    vUv = uv;",
        "    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
        "}"
    ].join("\n");

    var FRAG = [
        "uniform sampler2D tDiffuse;",
        "uniform float uDistortion;",
        "uniform float uBlur;",
        "uniform float uVignette;",
        "uniform float uCA;",
        "varying vec2 vUv;",
        "",
        "// Barrel / fisheye distortion",
        "vec2 barrel(vec2 uv, float k) {",
        "    vec2 c = uv * 2.0 - 1.0;",
        "    float r2 = dot(c, c);",
        "    c *= 1.0 + k * r2 + k * 0.15 * r2 * r2;",
        "    return c * 0.5 + 0.5;",
        "}",
        "",
        "void main() {",
        "    vec2 dUv = (uDistortion > 0.001) ? barrel(vUv, uDistortion) : vUv;",
        "",
        "    // Out of bounds → black (circular fisheye crop)",
        "    if (dUv.x < 0.0 || dUv.x > 1.0 || dUv.y < 0.0 || dUv.y > 1.0) {",
        "        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);",
        "        return;",
        "    }",
        "",
        "    // 12-tap Poisson disk bokeh",
        "    float br = uBlur * 0.065;",
        "    vec4 color;",
        "    if (br > 0.0001) {",
        "        color  = texture2D(tDiffuse, dUv + br * vec2(-0.326,-0.406));",
        "        color += texture2D(tDiffuse, dUv + br * vec2(-0.840,-0.074));",
        "        color += texture2D(tDiffuse, dUv + br * vec2(-0.696, 0.457));",
        "        color += texture2D(tDiffuse, dUv + br * vec2(-0.203, 0.621));",
        "        color += texture2D(tDiffuse, dUv + br * vec2( 0.962,-0.195));",
        "        color += texture2D(tDiffuse, dUv + br * vec2( 0.473,-0.480));",
        "        color += texture2D(tDiffuse, dUv + br * vec2( 0.519, 0.767));",
        "        color += texture2D(tDiffuse, dUv + br * vec2( 0.185,-0.893));",
        "        color += texture2D(tDiffuse, dUv + br * vec2( 0.507, 0.064));",
        "        color += texture2D(tDiffuse, dUv + br * vec2( 0.896, 0.412));",
        "        color += texture2D(tDiffuse, dUv + br * vec2(-0.322,-0.933));",
        "        color += texture2D(tDiffuse, dUv + br * vec2(-0.792, 0.716));",
        "        color /= 12.0;",
        "    } else {",
        "        color = texture2D(tDiffuse, dUv);",
        "    }",
        "",
        "    // Chromatic aberration — radial RGB shift",
        "    if (uCA > 0.001) {",
        "        vec2 toCenter = 0.5 - dUv;",
        "        float ca = uCA * 0.022;",
        "        color.r = texture2D(tDiffuse, dUv - toCenter * ca).r;",
        "        color.b = texture2D(tDiffuse, dUv + toCenter * ca).b;",
        "    }",
        "",
        "    // Vignette",
        "    if (uVignette > 0.001) {",
        "        float d = length(vUv * 2.0 - 1.0);",
        "        color.rgb *= 1.0 - smoothstep(0.25, 1.35, d) * uVignette;",
        "    }",
        "",
        "    gl_FragColor = color;",
        "}"
    ].join("\n");

    // ============================================================
    // POST-PROCESS
    // ============================================================

    function getRTSize() {
        return {
            w: renderer.domElement.width  || window.innerWidth,
            h: renderer.domElement.height || window.innerHeight
        };
    }

    function initPostProcess() {
        if (renderTarget) return;
        var sz = getRTSize();

        renderTarget = new THREE.WebGLRenderTarget(sz.w, sz.h, {
            minFilter: THREE.LinearFilter,
            magFilter: THREE.LinearFilter,
            format:    THREE.RGBAFormat
        });

        postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
        postScene  = new THREE.Scene();

        postMaterial = new THREE.ShaderMaterial({
            vertexShader:   VERT,
            fragmentShader: FRAG,
            uniforms: {
                tDiffuse:    { value: renderTarget.texture },
                uDistortion: { value: 0.0 },
                uBlur:       { value: 0.0 },
                uVignette:   { value: 0.0 },
                uCA:         { value: 0.0 }
            },
            depthTest:  false,
            depthWrite: false
        });

        var PlaneGeo = THREE.PlaneGeometry || THREE.PlaneBufferGeometry;
        postScene.add(new THREE.Mesh(new PlaneGeo(2, 2), postMaterial));

        // Intercept renderer.render — zero-cost when disabled
        _origRender = renderer.render.bind(renderer);
        renderer.render = function (sc, cam) {
            if (isPostEnabled) {
                renderer.setRenderTarget(renderTarget);
                _origRender(sc, cam);
                renderer.setRenderTarget(null);
                _origRender(postScene, postCamera);
            } else {
                _origRender(sc, cam);
            }
        };
        console.log("[LensCamera] Post-process ready: " + sz.w + "×" + sz.h);
    }

    function updateRTSize() {
        if (!renderTarget) return;
        var sz = getRTSize();
        renderTarget.setSize(sz.w, sz.h);
    }

    function syncUniforms() {
        if (!postMaterial) return;
        postMaterial.uniforms.uDistortion.value = distortionK;
        postMaterial.uniforms.uBlur.value       = blurAmount;
        postMaterial.uniforms.uVignette.value   = vignetteAmount;
        postMaterial.uniforms.uCA.value         = caAmount;
    }

    function checkPostProcess() {
        isPostEnabled = distortionK > 0.001 || blurAmount > 0.001 ||
                        vignetteAmount > 0.001 || caAmount > 0.001;
        if (isPostEnabled && !renderTarget) initPostProcess();
        if (renderTarget) syncUniforms();
    }

    function suspendPostprocess() {
        var wasEnabled = isPostEnabled;
        isPostEnabled = false;
        return wasEnabled;
    }

    function restorePostprocess(wasEnabled) {
        if (wasEnabled) checkPostProcess();
    }

    // ============================================================
    // APPLY FOCAL LENGTH / MODE
    // ============================================================

    function applyFocalLength(mm) {
        focalLength = Math.max(14, Math.min(200, mm));
        camera.fov  = fovFromFocal(focalLength);
        camera.updateProjectionMatrix();
        refreshUI();
    }

    function applyLensMode(mode) {
        lensMode       = mode;
        var p          = LENS_MODES[mode];
        distortionK    = p.distortion;
        applyFocalLength(p.focal);

        // Sliders
        setSliderVal("lens-focal-slider",      p.focal);
        setSliderVal("lens-distortion-slider", p.distortion);

        // Distortion row: hide in Normal mode
        var distRow = document.getElementById("lens-distortion-row");
        if (distRow) distRow.style.display = (mode === "normal") ? "none" : "";

        // Type buttons
        ["normal", "angular", "fisheye"].forEach(function (m) {
            toggleClass("lens-type-" + m, "active", m === mode);
        });

        checkPostProcess();
        refreshUI();
    }

    function numericLensValue(value, fallback) {
        var number = Number(value);
        return Number.isFinite(number) ? number : fallback;
    }

    function applyLensState(state) {
        if (!state) return;
        if (LENS_MODES[state.mode]) applyLensMode(state.mode);
        applyFocalLength(numericLensValue(state.focal_length_mm, focalLength));
        distortionK    = numericLensValue(state.distortion, distortionK);
        blurAmount     = numericLensValue(state.blur_amount, blurAmount);
        vignetteAmount = numericLensValue(state.vignette_amount, vignetteAmount);
        caAmount       = numericLensValue(state.chromatic_aberration, caAmount);
        setSliderVal("lens-focal-slider", focalLength);
        setSliderVal("lens-distortion-slider", distortionK);
        setSliderVal("lens-blur-slider", blurAmount);
        setSliderVal("lens-vignette-slider", vignetteAmount);
        setSliderVal("lens-ca-slider", caAmount);
        checkPostProcess();
        refreshUI();
    }

    // ============================================================
    // UPDATE DISPLAY
    // ============================================================

    function refreshUI() {
        var fov = fovFromFocal(focalLength);

        setText("lens-focal-val",      focalLength + "mm  •  " + fov.toFixed(1) + "°");
        setText("lens-distortion-val", distortionK.toFixed(2));
        setText("lens-blur-val",       blurToFstop(blurAmount) + "  (" + blurAmount.toFixed(2) + ")");
        setText("lens-vignette-val",   vignetteAmount.toFixed(2));
        setText("lens-ca-val",         caAmount.toFixed(2));

        var modeLabel = { normal: "Normal", angular: "Wide", fisheye: "Fisheye" };
        setText("lens-header-info",    focalLength + "mm · " + (modeLabel[lensMode] || ""));

        // Focal chips
        FOCAL_PRESETS.forEach(function (mm) {
            toggleClass("lens-preset-" + mm, "active", Math.abs(focalLength - mm) < 1);
        });
        if (typeof window.CharacterDesignerSceneChanged === "function") {
            window.CharacterDesignerSceneChanged();
        }
    }

    // ============================================================
    // RESET
    // ============================================================

    function resetLens() {
        focalLength    = 50;
        distortionK    = 0.0;
        blurAmount     = 0.0;
        vignetteAmount = 0.0;
        caAmount       = 0.0;
        lensMode       = "normal";
        isPostEnabled  = false;

        applyFocalLength(50);

        var sliders = {
            "lens-focal-slider":      50,
            "lens-distortion-slider": 0,
            "lens-blur-slider":       0,
            "lens-vignette-slider":   0,
            "lens-ca-slider":         0
        };
        Object.keys(sliders).forEach(function (id) { setSliderVal(id, sliders[id]); });

        ["normal", "angular", "fisheye"].forEach(function (m) {
            toggleClass("lens-type-" + m, "active", m === "normal");
        });

        var distRow = document.getElementById("lens-distortion-row");
        if (distRow) distRow.style.display = "none";

        if (postMaterial) syncUniforms();
        refreshUI();
        if (typeof showStatus === "function") showStatus("Lens reset to default (50mm)");
    }

    // ============================================================
    // CONTROL PANEL
    // ============================================================

    function buildPresetChips() {
        return FOCAL_PRESETS.map(function (mm) {
            var active = mm === 50 ? " active" : "";
            return '<button class="lens-preset-btn' + active + '" id="lens-preset-' + mm +
                   '" data-focal="' + mm + '">' + mm + '</button>';
        }).join("");
    }

    function createLensPanel() {
        if (document.getElementById("lens-panel")) return;
        var panel = document.createElement("div");
        panel.id = "lens-panel";
        panel.className = "lens-panel";

        panel.innerHTML =
            // ── Header ──────────────────────────────────────────
            '<div class="lens-header">' +
                '<span class="lens-title">🎥 Camera</span>' +
                '<span class="lens-header-info" id="lens-header-info">50mm · Normal</span>' +
            '</div>' +

            // ── Focal length ──────────────────────────────────
            '<div class="lens-section">' +
                '<div class="lens-section-label">Camera framing</div>' +
                '<div class="lens-presets">' + buildPresetChips() + '</div>' +
                '<div class="lens-slider-group">' +
                    '<input type="range" id="lens-focal-slider" class="lens-slider lens-slider-focal"' +
                    '       min="14" max="200" step="1" value="50">' +
                    '<span class="lens-value" id="lens-focal-val">50mm  •  19.0°</span>' +
                '</div>' +
            '</div>' +

            // ── Lens type ─────────────────────────────────────
            '<div class="lens-section">' +
                '<div class="lens-section-label">Lens type</div>' +
                '<div class="lens-type-row">' +
                    '<button class="lens-type-btn active" id="lens-type-normal">📷 Normal</button>' +
                    '<button class="lens-type-btn" id="lens-type-angular">◻ Wide</button>' +
                    '<button class="lens-type-btn" id="lens-type-fisheye">◉ Fisheye</button>' +
                '</div>' +
            '</div>' +

            // ── Reference-only optical effects ─────────────────────
            '<div class="lens-section lens-effects-note">' +
                '<div class="lens-section-label">Reference-only effects — excluded from control passes</div>' +
            '</div>' +

            // ── Distortion (hidden in Normal mode) ────────────────
            '<div class="lens-section" id="lens-distortion-row" style="display:none;">' +
                '<div class="lens-slider-group">' +
                    '<div class="lens-slider-header">' +
                        '<span class="lens-slider-label">Radial distortion</span>' +
                        '<span class="lens-value" id="lens-distortion-val">0.00</span>' +
                    '</div>' +
                    '<input type="range" id="lens-distortion-slider" class="lens-slider lens-slider-blue"' +
                    '       min="0" max="0.8" step="0.01" value="0">' +
                '</div>' +
            '</div>' +

            // ── Bokeh / aperture ──────────────────────────────────
            '<div class="lens-section">' +
                '<div class="lens-slider-group">' +
                    '<div class="lens-slider-header">' +
                        '<span class="lens-slider-label">Aperture (bokeh)</span>' +
                        '<span class="lens-value" id="lens-blur-val">f/16 (0.00)</span>' +
                    '</div>' +
                    '<div class="lens-blur-labels"><span>f/16 Sharp</span><span>f/1.2 Open</span></div>' +
                    '<input type="range" id="lens-blur-slider" class="lens-slider lens-slider-amber"' +
                    '       min="0" max="1" step="0.01" value="0">' +
                '</div>' +
            '</div>' +

            // ── Vignette ───────────────────────────────────────────
            '<div class="lens-section">' +
                '<div class="lens-slider-group">' +
                    '<div class="lens-slider-header">' +
                        '<span class="lens-slider-label">Vignette</span>' +
                        '<span class="lens-value" id="lens-vignette-val">0.00</span>' +
                    '</div>' +
                    '<input type="range" id="lens-vignette-slider" class="lens-slider lens-slider-purple"' +
                    '       min="0" max="1" step="0.01" value="0">' +
                '</div>' +
            '</div>' +

            // ── Chromatic aberration ───────────────────────────────
            '<div class="lens-section">' +
                '<div class="lens-slider-group">' +
                    '<div class="lens-slider-header">' +
                        '<span class="lens-slider-label">Chromatic aberration</span>' +
                        '<span class="lens-value" id="lens-ca-val">0.00</span>' +
                    '</div>' +
                    '<input type="range" id="lens-ca-slider" class="lens-slider lens-slider-ca"' +
                    '       min="0" max="1" step="0.01" value="0">' +
                '</div>' +
            '</div>' +

            // ── Reset ─────────────────────────────────────────────
            '<div class="lens-section lens-section-reset">' +
                '<button class="lens-reset-btn" id="lens-reset-btn">↺ Reset lens</button>' +
            '</div>';

        document.body.appendChild(panel);
        var compactLensMedia = window.matchMedia("(max-width: 760px), (max-height: 560px)");
        function collapseForCompactViewport(event) {
            if (event.matches) panel.classList.add("lens-panel--collapsed");
        }
        if (compactLensMedia.matches) {
            panel.classList.add("lens-panel--collapsed");
        }
        function watchCompactMedia(media) {
            if (media.addEventListener) {
                media.addEventListener("change", collapseForCompactViewport);
            } else if (media.addListener) {
                media.addListener(collapseForCompactViewport);
            }
        }
        watchCompactMedia(compactLensMedia);
        watchCompactMedia(window.matchMedia("(max-width: 560px), (max-height: 480px)"));
        function closeCompactSidePanels() {
            if (!compactLensMedia.matches) return;
            ["bone-control-panel", "pose-library-panel"].forEach(function (id) {
                var sidePanel = document.getElementById(id);
                if (sidePanel) sidePanel.classList.remove("active");
            });
        }
        function restoreCompactSidePanel() {
            if (!compactLensMedia.matches) return;
            var activeTab = document.querySelector("#skel-tab-pose.active, #skel-tab-bone.active");
            if (activeTab) activeTab.click();
        }
        function toggleLensPanel() {
            var willExpand = panel.classList.contains("lens-panel--collapsed");
            panel.classList.toggle("lens-panel--collapsed");
            if (willExpand) closeCompactSidePanels();
            else restoreCompactSidePanel();
        }
        var header = panel.querySelector(".lens-header");
        if (header) {
            header.addEventListener("click", toggleLensPanel);
        }
        window.addEventListener("keydown", function (e) {
            if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
            if (e.key.toLowerCase() === "l") toggleLensPanel();
        });
        wireListeners(panel);
        if (typeof window.updateResolution === "function") window.updateResolution();
    }

    function wireListeners(panel) {
        // Focal presets
        FOCAL_PRESETS.forEach(function (mm) {
            on("lens-preset-" + mm, "click", function () { applyFocalLength(mm); });
        });

        // Focal slider
        on("lens-focal-slider", "input", function () {
            applyFocalLength(parseInt(this.value, 10));
        });

        // Lens type buttons
        ["normal", "angular", "fisheye"].forEach(function (mode) {
            on("lens-type-" + mode, "click", function () { applyLensMode(mode); });
        });

        // Distortion slider
        on("lens-distortion-slider", "input", function () {
            distortionK = parseFloat(this.value);
            setText("lens-distortion-val", distortionK.toFixed(2));
            checkPostProcess();
        });

        // Blur slider
        on("lens-blur-slider", "input", function () {
            blurAmount = parseFloat(this.value);
            checkPostProcess();
            refreshUI();
        });

        // Vignette slider
        on("lens-vignette-slider", "input", function () {
            vignetteAmount = parseFloat(this.value);
            checkPostProcess();
            setText("lens-vignette-val", vignetteAmount.toFixed(2));
        });

        // CA slider
        on("lens-ca-slider", "input", function () {
            caAmount = parseFloat(this.value);
            checkPostProcess();
            setText("lens-ca-val", caAmount.toFixed(2));
        });

        // Reset
        on("lens-reset-btn", "click", resetLens);

        // Block event propagation to dock/orbit controls
        panel.addEventListener("pointerdown", function (e) { e.stopPropagation(); });
        panel.addEventListener("mousedown",   function (e) { e.stopPropagation(); });

        // Update RenderTarget when resolution or window changes
        on("res-selector", "change", function () { setTimeout(updateRTSize, 150); });
        window.addEventListener("resize", function () { setTimeout(updateRTSize, 150); });
    }

    // ============================================================
    // HELPERS DOM
    // ============================================================

    function on(id, evt, fn) {
        var el = document.getElementById(id);
        if (el) el.addEventListener(evt, fn);
    }

    function setText(id, text) {
        var el = document.getElementById(id);
        if (el) el.textContent = text;
    }

    function setSliderVal(id, val) {
        var el = document.getElementById(id);
        if (el) el.value = val;
    }

    function toggleClass(id, cls, state) {
        var el = document.getElementById(id);
        if (el) el.classList.toggle(cls, state);
    }

    // ============================================================
    // API GLOBAL
    // ============================================================
    window.LensCamera = {
        setFocal:  applyFocalLength,
        setMode:   applyLensMode,
        setState:  applyLensState,
        reset:     resetLens,
        isActive:  function () { return isPostEnabled; },
        suspendPostprocess: suspendPostprocess,
        restorePostprocess: restorePostprocess,
        getFocal:  function () { return focalLength; },
        getFOV:    function () { return fovFromFocal(focalLength); },
        getState:  function () {
            return {
                focal_length_mm: focalLength,
                fov: fovFromFocal(focalLength),
                mode: lensMode,
                distortion: distortionK,
                blur_amount: blurAmount,
                vignette_amount: vignetteAmount,
                chromatic_aberration: caAmount,
                postprocess_enabled: isPostEnabled
            };
        }
    };

    // ============================================================
    // INITIALIZATION
    // ============================================================
    function init() {
        createLensPanel();
        applyFocalLength(50); // Default: 50mm
        console.log("[LensCamera] Lens system v1.0 ready.");
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        setTimeout(init, 250); // After app.js + skeletonRig.js
    }
})();
