// ============================================================
// RENDERER + SCENE + CAMERA
// ============================================================
const scene = new THREE.Scene();
const SCENE_BG_SOLID = new THREE.Color(0x131316); // original solid color
scene.background = SCENE_BG_SOLID;

const camera = new THREE.PerspectiveCamera(35, window.innerWidth / window.innerHeight, 0.1, 1000);
camera.position.set(-2, 3, 9);
camera.lookAt(0, 1.5, 0);

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: true });
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputEncoding = THREE.sRGBEncoding;
document.body.appendChild(renderer.domElement);

// ============================================================
// LIGHTING
// ============================================================
const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(ambientLight);

const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
dirLight.position.set(4, 10, 6);
dirLight.castShadow = true;
dirLight.shadow.mapSize.width = 2048;
dirLight.shadow.mapSize.height = 2048;
dirLight.shadow.bias = -0.001;
scene.add(dirLight);

const fillLight = new THREE.DirectionalLight(0x90b0ff, 0.3);
fillLight.position.set(-4, 3, -4);
scene.add(fillLight);

// Apply saved light preference
const savedLight = localStorage.getItem("characterDesigner_light");
if (savedLight !== null) {
    const lv = parseFloat(savedLight);
    dirLight.intensity = lv;
    ambientLight.intensity = lv * 0.5;
}

// ============================================================
// ENVIRONMENT GEOMETRY
// ============================================================
const gridHelper = new THREE.GridHelper(20, 20, 0x333333, 0x1a1a1a);
gridHelper.position.y = -0.01;
gridHelper.userData.characterDesignerEnvironment = true;
scene.add(gridHelper);

const planeGeo = new THREE.PlaneGeometry(20, 20);
const planeMat = new THREE.MeshStandardMaterial({ color: 0x131316, roughness: 1 });
const plane = new THREE.Mesh(planeGeo, planeMat);
plane.rotation.x = -Math.PI / 2;
plane.receiveShadow = true;
plane.userData.characterDesignerEnvironment = true;
scene.add(plane);

// ============================================================
// ORBIT CONTROLS
// ============================================================
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.05;
controls.mouseButtons = {
    LEFT: THREE.MOUSE.ROTATE,
    MIDDLE: THREE.MOUSE.DOLLY,
    RIGHT: THREE.MOUSE.PAN
};

// ============================================================
// GLTF LOADER
// ============================================================
const gltfLoader = new THREE.GLTFLoader();

// ============================================================
// SCENE OBJECT REGISTRY — each entry: { id, name, root }
// ============================================================
const sceneRegistry = [];
let activeItem = null;   // registry object that is selected
let poseEstimateGeneration = 0;

function setActiveItem(item) {
    if (activeItem === item) return;
    activeItem = item;
    poseEstimateGeneration += 1;
    window.dispatchEvent(new CustomEvent("characterDesigner:active-item-changed"));
}

// Portable assets are embedded only in workflow state, never in backend
// scene_json execution outputs. Caps keep ComfyUI workflow files usable.
const PORTABLE_ASSET_FILE_LIMIT = 16 * 1024 * 1024;
const PORTABLE_ASSET_TOTAL_LIMIT = 24 * 1024 * 1024;
const portableAssets = new Map();

// ============================================================
// SCENE GRAPH UI
// ============================================================
const sceneListEl = document.getElementById("scene-list");

function refreshSceneGraph() {
    sceneListEl.innerHTML = "";

    if (sceneRegistry.length === 0) {
        sceneListEl.innerHTML = '<li class="scene-empty">No objects in the scene.</li>';
        return;
    }

    sceneRegistry.forEach((item) => {
        const li = document.createElement("li");
        li.className = "scene-item" + (item === activeItem ? " active" : "");
        li.dataset.id = item.id;

        const icon = document.createElement("span");
        icon.className = "scene-item-icon";
        icon.textContent = "◈";
        const nameEl = document.createElement("span");
        nameEl.className = "scene-item-name";
        nameEl.title = item.name;
        nameEl.textContent = item.name;
        const removeBtn = document.createElement("button");
        removeBtn.className = "scene-item-remove";
        removeBtn.title = "Remove from scene";
        removeBtn.textContent = "✕";
        li.append(icon, nameEl, removeBtn);

        // Select object: clicking an item enables dragging that object
        li.addEventListener("click", (e) => {
            if (e.target.classList.contains("scene-item-remove")) return;
            setActiveItem(item);
            refreshSceneGraph();
            showStatus(`Selected: ${item.name}`);
        });

        // Remove an individual object
        li.querySelector(".scene-item-remove").addEventListener("click", () => {
            removeRegistryItem(item);
            refreshSceneGraph();
            markSceneDirty();
            showStatus(`${item.name} removed from the scene`);
        });

        sceneListEl.appendChild(li);
    });
}

function registerObject(root, name, assetId = null) {
    const item = { id: Date.now() + Math.random(), name, root, assetId };
    sceneRegistry.push(item);
    setActiveItem(item); // auto-select the newly loaded object
    refreshSceneGraph();
    return item;
}

// ============================================================
// MANNEQUIN MATERIAL NORMALIZATION
// ============================================================
function normalizeMannequinMaterials(root) {
    // body_female.glb relies on the glTF default material (metallic under
    // three.js lighting) while body_male.glb ships a shinier explicit material.
    // Pose control needs the two bodies to read as the same neutral clay.
    root.traverse((child) => {
        if (!child.isMesh) return;
        const materials = Array.isArray(child.material) ? child.material : (child.material ? [child.material] : []);
        materials.forEach((material) => {
            if (material.color) material.color.setHex(0xbdbdbd);
            if ("metalness" in material) material.metalness = 0.0;
            if ("roughness" in material) material.roughness = 0.68;
            if ("envMapIntensity" in material) material.envMapIntensity = 0.35;
            material.needsUpdate = true;
        });
    });
}

// ============================================================
// INSERT GLTF INTO SCENE
// ============================================================
function insertGLTFIntoScene(gltf, modelName = "Model", isFallback = false, storageName = modelName, assetId = null) {
    const model = gltf.scene;

    const box = new THREE.Box3().setFromObject(model);
    const center = box.getCenter(new THREE.Vector3());
    model.position.sub(center);

    model.traverse((child) => {
        if (child.isMesh) {
            child.castShadow = true;
            child.receiveShadow = true;
            if (child.material) child.material.side = THREE.DoubleSide;
        }
    });
    if (storageName === "BodyMannequin") normalizeMannequinMaterials(model);

    const rootGroup = new THREE.Group();
    rootGroup.name = storageName;
    rootGroup.add(model);

    const size = box.getSize(new THREE.Vector3());
    rootGroup.position.set(0, size.y / 2, 0);

    scene.add(rootGroup);
    const item = registerObject(rootGroup, modelName, assetId);

    if (!isFallback) showStatus(`${modelName} loaded!`);
    markSceneDirty();
    return item;
}

// ============================================================
// BODY VARIANTS — bundled male/female mannequins sharing one rig
// ============================================================
const BODY_VARIANTS = {
    female: { url: '/character_designer_assets/characters/body_female.glb', label: 'Female' },
    male:   { url: '/character_designer_assets/characters/body_male.glb',   label: 'Male'   },
};
let currentBodyKey = 'female';
let bodyItem = null;
let bodyLoadPending = false;

function captureBoneRotations(root) {
    const pose = {};
    root.traverse((o) => {
        if (o.isBone) pose[o.name] = {
            x: o.rotation.x, y: o.rotation.y, z: o.rotation.z, order: o.rotation.order,
            px: o.position.x, py: o.position.y, pz: o.position.z
        };
    });
    return pose;
}

function applyBoneRotations(root, pose) {
    root.traverse((o) => {
        const p = o.isBone && pose[o.name];
        if (p) {
            o.rotation.set(p.x, p.y, p.z, p.order);
            if (Number.isFinite(p.px)) o.position.set(p.px, p.py, p.pz);
        }
    });
}

function applyPoseAfterSkeletonScan(root, pose) {
    const applyPose = () => {
        if (bodyItem && bodyItem.root === root) {
            applyBoneRotations(root, pose);
        }
    };
    if (!window.SkeletonRig || window.SkeletonRig.hasScannedModel?.(root)) {
        applyPose();
        return;
    }
    const onScanComplete = event => {
        if (event.detail?.model !== root) return;
        window.removeEventListener("characterDesigner:skeleton-scan-complete", onScanComplete);
        applyPose();
    };
    window.addEventListener("characterDesigner:skeleton-scan-complete", onScanComplete);
}

function loadBodyVariant(key, pose, options = {}) {
    const resetCamera = options.resetCamera !== false;
    const variant = BODY_VARIANTS[key];
    if (!variant || bodyLoadPending) return;
    bodyLoadPending = true;
    gltfLoader.load(variant.url, (gltf) => {
        bodyLoadPending = false;
        bodyItem = insertGLTFIntoScene(gltf, variant.label + ' mannequin', true, 'BodyMannequin');
        currentBodyKey = key;
        // Preserve the transferred pose only after the rig scan has snapshotted
        // this model's own rest pose; do not rely on a timeout because inactive
        // tabs can throttle timers and script initialization ordering can vary.
        if (pose) {
            applyPoseAfterSkeletonScan(bodyItem.root, pose);
        }
        if (resetCamera) {
            controls.target.set(0, 0.86, 0);
            camera.position.set(0.70, 1.05, 5.10);
            controls.update();
        }
    }, undefined, () => {
        bodyLoadPending = false;
        showStatus('Failed to load the ' + variant.label.toLowerCase() + ' body.', 'error');
    });
}

function switchBody(key, options = {}) {
    if (key === currentBodyKey || !BODY_VARIANTS[key]) return;
    const pose = bodyItem ? captureBoneRotations(bodyItem.root) : null;
    if (bodyItem) {
        removeRegistryItem(bodyItem);
        bodyItem = null;
        refreshSceneGraph();
    }
    loadBodyVariant(key, pose, options);
}

const bodySelector = document.getElementById('body-selector');
if (bodySelector) {
    bodySelector.addEventListener('change', () => {
        switchBody(bodySelector.value);
        showStatus('Body: ' + BODY_VARIANTS[bodySelector.value].label);
    });
}

// ============================================================
// INITIAL LOAD — tries last_loaded.glb, then the bundled mannequin
// ============================================================
fetch("/CharacterDesigner/GLBStatus", { cache: "no-store" })
    .then((res) => res.ok ? res.json() : { exists: false })
    .catch(() => ({ exists: false }))
    .then((status) => {
        if (!status.exists) {
            loadBodyVariant('female');
            return;
        }
        gltfLoader.load("/character_designer_assets/models/last_loaded.glb?t=" + Date.now(), (gltf) => {
            bodyItem = insertGLTFIntoScene(gltf, "last_loaded", true);
        }, undefined, () => {
            loadBodyVariant('female');
        });
    });

// ============================================================
// USER MODEL UPLOAD
// ============================================================
const modelUploadInput = document.getElementById("model-upload");
const btnLoadModel = document.getElementById("btn-load");

if (btnLoadModel && modelUploadInput) {
    btnLoadModel.addEventListener("click", () => modelUploadInput.click());

    modelUploadInput.addEventListener("change", (e) => {
        const file = e.target.files[0];
        if (!file) return;

        const ext = file.name.split('.').pop().toLowerCase();
        if (ext !== 'glb' && ext !== 'gltf') {
            showStatus("Please upload a .glb or .gltf file", "error");
            return;
        }

        const modelName = file.name.replace(/\.[^/.]+$/, "");
        const asset = registerPortableAsset(file, modelName, "model");
        const url = URL.createObjectURL(file);
        showStatus("Processing 3D model...");

        gltfLoader.load(url, (gltf) => {
            URL.revokeObjectURL(url);
            insertGLTFIntoScene(gltf, modelName, false, modelName, asset.id);

            // Save to the backend so it persists across sessions
            const formData = new FormData();
            formData.append("file", file);
            fetch("/CharacterDesigner/UploadGLB", { method: "POST", body: formData })
                .then(r => r.json())
                .then(d => { if (d.status === "success") showStatus(`${modelName} saved permanently!`); })
                .catch(err => console.error("Error saving GLB:", err));

        }, undefined, (error) => {
            URL.revokeObjectURL(url);
            console.error(error);
            showStatus("Failed to read the GLB/GLTF file", "error");
        });

        // Clear the input so the same file can be loaded again
        e.target.value = "";
    });
}

// ============================================================
// MOUSE DRAG — move the ACTIVE object selected in the scene graph
// Left button: drag the active object across the ground plane
// Hold Shift before dragging to adjust object height instead
// Left button with no active object: Orbit/Rotate (default behavior)
// ============================================================
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
const dragPlane = new THREE.Plane();
const verticalDragPlane = new THREE.Plane();
const planeIntersect = new THREE.Vector3();
const dragOffset = new THREE.Vector3();
const dragStartPosition = new THREE.Vector3();
const worldUp = new THREE.Vector3(0, 1, 0);
const cameraFlatNormal = new THREE.Vector3();

let isDragging = false;
let dragTarget = null;
let dragVertical = false;
let verticalGrabOffsetY = 0;

function setMouseFromEvent(e) {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
}

window.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;

    // Pose editing owns the pointer while the rig is visible. Use the rig badge's
    // Move object button first; it hides the rig and enables whole-object placement.
    if (!activeItem || e.target !== renderer.domElement || (window.SkeletonRig?.isActive() && window.SkeletonRig.isVisible())) return;

    setMouseFromEvent(e);

    raycaster.setFromCamera(mouse, camera);

    // Check whether the click hit the active object
    const intersects = raycaster.intersectObject(activeItem.root, true);

    if (intersects.length > 0) {
        dragTarget = activeItem.root;
        dragVertical = e.shiftKey;
        isDragging = true;
        controls.enabled = false;
        dragStartPosition.copy(dragTarget.position);

        if (dragVertical) {
            // Height adjustment uses a vertical plane facing the camera, but only
            // applies the Y component so lateral character placement stays stable.
            camera.getWorldDirection(cameraFlatNormal);
            cameraFlatNormal.y = 0;
            if (cameraFlatNormal.lengthSq() < 1e-6) cameraFlatNormal.set(0, 0, 1);
            cameraFlatNormal.normalize();
            verticalDragPlane.setFromNormalAndCoplanarPoint(cameraFlatNormal, dragTarget.position);
            verticalGrabOffsetY = 0;
            if (!raycaster.ray.intersectPlane(verticalDragPlane, planeIntersect)) {
                dragTarget = null;
                isDragging = false;
                controls.enabled = true;
                return;
            }
            verticalGrabOffsetY = planeIntersect.y - dragTarget.position.y;
        } else {
            // Normal placement stays on the ground plane through the object root:
            // horizontal mouse movement changes X/Z, including depth, without
            // accidentally lifting the character off the floor.
            dragPlane.setFromNormalAndCoplanarPoint(worldUp, intersects[0].point);
            dragOffset.set(0, 0, 0);
            if (Math.abs(dragPlane.normal.dot(raycaster.ray.direction)) < 1e-6) {
                // A horizontal camera ray lies in the ground plane. three.js
                // intersects that coplanar ray at the camera origin, so use a
                // vertical camera-facing plane instead and continue ignoring Y.
                camera.getWorldDirection(cameraFlatNormal);
                cameraFlatNormal.y = 0;
                if (cameraFlatNormal.lengthSq() < 1e-6) cameraFlatNormal.set(0, 0, 1);
                cameraFlatNormal.normalize();
                dragPlane.setFromNormalAndCoplanarPoint(cameraFlatNormal, intersects[0].point);
            }
            if (!raycaster.ray.intersectPlane(dragPlane, planeIntersect)) {
                dragTarget = null;
                isDragging = false;
                controls.enabled = true;
                return;
            }
            dragOffset.copy(planeIntersect).sub(dragTarget.position);
            dragOffset.y = 0;
        }
    }
});

window.addEventListener("pointerup", () => {
    if (!isDragging) return;
    isDragging = false;
    dragTarget = null;
    dragVertical = false;
    controls.enabled = true;
    markSceneDirty();
});

window.addEventListener("pointermove", (e) => {
    if (!isDragging || !dragTarget) return;

    setMouseFromEvent(e);

    raycaster.setFromCamera(mouse, camera);
    if (dragVertical) {
        if (raycaster.ray.intersectPlane(verticalDragPlane, planeIntersect)) {
            dragTarget.position.x = dragStartPosition.x;
            dragTarget.position.z = dragStartPosition.z;
            dragTarget.position.y = planeIntersect.y - verticalGrabOffsetY;
        }
    } else if (raycaster.ray.intersectPlane(dragPlane, planeIntersect)) {
        dragTarget.position.x = planeIntersect.x - dragOffset.x;
        dragTarget.position.z = planeIntersect.z - dragOffset.z;
        dragTarget.position.y = dragStartPosition.y;
    }
});

// ============================================================
// RESOLUTION + RESIZE
// ============================================================
const resSelector = document.getElementById("res-selector");
let targetWidth = 1024;
let targetHeight = 1024;

function updateResolution() {
    if (resSelector) {
        const [w, h] = resSelector.value.split("x").map(Number);
        targetWidth = w;
        targetHeight = h;
    }

    camera.aspect = targetWidth / targetHeight;
    camera.updateProjectionMatrix();

    // At cramped iframe sizes the floating chrome (scene panel, dock, brand
    // chip) would cover the centered canvas — letterbox the viewport into
    // the space those overlays actually leave free instead.
    const cramped = window.innerWidth < 760 || window.innerHeight < 560;
    const dockEl = document.getElementById("bottom-dock");
    const panelEl = document.getElementById("scene-panel");
    const lensEl = document.getElementById("lens-panel");
    const topReserve   = cramped ? 56 : 0;
    const dockReserve  = cramped && dockEl  ? dockEl.offsetHeight + 20 : 0;
    const panelReserve = cramped && panelEl ? panelEl.offsetWidth + 28 : 0;
    // The floating lens panel is allowed to overlap the scene edge. Reserving
    // its full width would needlessly shrink the embedded preview even while
    // the panel is collapsed.
    const lensReserve  = 0;
    const dockChromeReserve = dockEl ? dockEl.offsetHeight + 18 : 28;
    document.documentElement.style.setProperty("--dock-reserve", `${dockChromeReserve}px`);

    const availW = Math.max(window.innerWidth - panelReserve - lensReserve, 80);
    const availH = Math.max(window.innerHeight - topReserve - dockReserve, 80);

    const scale = Math.min(availW / targetWidth, availH / targetHeight) * 0.95;

    renderer.setSize(targetWidth, targetHeight);

    const shownW = targetWidth  * scale;
    const shownH = targetHeight * scale;
    renderer.domElement.style.position = "absolute";
    renderer.domElement.style.width  = `${shownW}px`;
    renderer.domElement.style.height = `${shownH}px`;
    renderer.domElement.style.left   = `${(availW - shownW) / 2}px`;
    renderer.domElement.style.top    = `${topReserve + (availH - shownH) / 2}px`;
}

if (resSelector) resSelector.addEventListener("change", () => {
    updateResolution();
    markSceneDirty();
});
window.addEventListener("resize", updateResolution);
// The dock wraps to extra rows at narrow widths and the scene panel can
// change width under the small-viewport media queries — refit the viewport
// when their boxes change without a window resize.
if (window.ResizeObserver) {
    for (const el of [document.getElementById("bottom-dock"), document.getElementById("scene-panel")]) {
        if (el) new ResizeObserver(updateResolution).observe(el);
    }
}
updateResolution();


// Compact embedded-node wording: the dock wraps at narrow widths, so long
// action labels are shortened while their tooltips retain the full meaning.
const compactDockMedia = window.matchMedia("(max-width: 760px), (max-height: 560px)");
function updateCompactDockLabels() {
    const compact = compactDockMedia.matches;
    const labels = {
        "autosync-label": compact ? "Auto" : "Auto-sync",
        "send-memory-label": compact ? "Send" : "Send to node",
        "load-label": compact ? "Load" : "Load 3D model",
        "photo-pose-label": compact ? "Photo" : "Photo → Pose",
        "capture-pack-label": compact ? "Pack" : "Capture Pack",
        "clear-label": compact ? "Clear" : "Clear scene",
        "bg-load-label": compact ? "Image" : "+ Image"
    };
    Object.entries(labels).forEach(([id, text]) => {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    });
}
if (compactDockMedia.addEventListener) compactDockMedia.addEventListener("change", updateCompactDockLabels);
updateCompactDockLabels();

const scenePanelToggle = document.getElementById("scene-panel-toggle");
const scenePanel = document.getElementById("scene-panel");
if (scenePanelToggle && scenePanel) {
    scenePanelToggle.addEventListener("click", () => {
        scenePanel.classList.toggle("scene-panel-open");
        updateResolution();
    });
}

// ============================================================
// LIGHT SLIDER
// ============================================================
const lightSlider = document.getElementById("light-intensity");
const lightValEl  = document.getElementById("light-val");

if (lightSlider) {
    if (savedLight !== null) {
        lightSlider.value = savedLight;
        if (lightValEl) lightValEl.innerText = parseFloat(savedLight).toFixed(1);
    }

    lightSlider.addEventListener("input", (e) => {
        const val = parseFloat(e.target.value);
        dirLight.intensity  = val;
        ambientLight.intensity = val * 0.5;
        localStorage.setItem("characterDesigner_light", val);
        if (lightValEl) lightValEl.innerText = val.toFixed(1);
        markSceneDirty();
    });
}

// ============================================================
// STATUS TOAST
// ============================================================
const statusMsg = document.getElementById("status-message");
function showStatus(msg, type = "success") {
    statusMsg.innerText = msg;
    statusMsg.className = `status ${type} show`;
    setTimeout(() => { statusMsg.className = `status ${type}`; }, 3500);
}

// ============================================================
// EXPORT HELPER — respects the background export toggle
// ============================================================
function renderForExport() {
    const draw = () => {
        if (bgExportEnabled) {
            // Include the background in the output
            renderer.render(scene, camera);
        } else {
            // Visual-only background — export with a solid color
            const savedBg = scene.background;
            scene.background = SCENE_BG_SOLID;
            renderer.render(scene, camera);
            scene.background = savedBg;
        }
    };
    if (window.SkeletonRig && typeof window.SkeletonRig.withoutHelpers === "function") {
        window.SkeletonRig.withoutHelpers(draw);
    } else {
        draw();
    }
}


// ============================================================
// SAVE /input
// ============================================================
const btnSaveInput = document.getElementById("btn-save-input");
if (btnSaveInput) {
    btnSaveInput.addEventListener("click", async () => {
        const orig = btnSaveInput.innerHTML;
        btnSaveInput.textContent = "Saving...";
        renderForExport();
        const dataURL = renderer.domElement.toDataURL("image/png");
        try {
            const res = await fetch("/CharacterDesigner/SaveInput", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image_base64: dataURL })
            });
            if (res.ok) showStatus("Saved to /input!");
            else throw Error();
        } catch { showStatus("Error saving to /input", "error"); }
        finally { btnSaveInput.innerHTML = orig; }
    });
}

// ============================================================
// NODE IDENTITY — this iframe belongs to one graph node. The host
// extension answers our handshake with that node's id, and every
// /CharacterDesigner push is tagged with it so multiple 3D Poser nodes
// each keep their own pose instead of sharing one global buffer.
// ============================================================
let CHARACTER_DESIGNER_NODE_ID = "";
let _nodeIdResolve = null;
window.addEventListener("message", (event) => {
    if (event.data?.type === "characterDesigner:node_id") {
        CHARACTER_DESIGNER_NODE_ID = String(event.data.node_id ?? "");
        if (_nodeIdResolve) {
            const r = _nodeIdResolve;
            _nodeIdResolve = null;
            r(CHARACTER_DESIGNER_NODE_ID);
        }
    }
});
function ensureNodeId(timeoutMs = 800) {
    if (CHARACTER_DESIGNER_NODE_ID) return Promise.resolve(CHARACTER_DESIGNER_NODE_ID);
    try {
        window.parent.postMessage({ type: "characterDesigner:request_node_id" }, "*");
    } catch {
        return Promise.resolve("");
    }
    return Promise.race([
        new Promise((res) => { _nodeIdResolve = res; }),
        new Promise((res) => setTimeout(() => res(""), timeoutMs)),
    ]);
}
ensureNodeId(); // warm up as soon as the editor loads

// ============================================================
// PORTABLE WORKFLOW ASSETS — binary data is embedded only in the
// serialized workflow state, never in backend execution outputs.
// ============================================================
function registerPortableAsset(file, name, kind) {
    const asset = {
        id: `${kind}-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`,
        kind,
        name,
        file_name: file.name || name,
        mime_type: file.type || (kind === "model" ? "model/gltf-binary" : "application/octet-stream"),
        size: file.size || 0,
        portable: false,
        omitted_reason: "",
        data_url: ""
    };
    portableAssets.set(asset.id, asset);

    if (asset.size > PORTABLE_ASSET_FILE_LIMIT) {
        asset.omitted_reason = `File exceeds the ${Math.round(PORTABLE_ASSET_FILE_LIMIT / 1024 / 1024)} MiB per-asset workflow embedding limit.`;
    } else {
        const reader = new FileReader();
        reader.onload = (event) => {
            asset.data_url = String(event.target?.result || "");
            asset.portable = Boolean(asset.data_url);
            if (!asset.portable) asset.omitted_reason = "File could not be encoded for workflow embedding.";
            markSceneDirty();
        };
        reader.onerror = () => {
            asset.omitted_reason = "File could not be read for workflow embedding.";
        };
        reader.readAsDataURL(file);
    }
    return asset;
}

function clonePortableAsset(asset, includeData, totalState) {
    const clone = {
        id: asset.id,
        kind: asset.kind,
        name: asset.name,
        file_name: asset.file_name,
        mime_type: asset.mime_type,
        size: asset.size,
        portable: false,
        omitted_reason: asset.omitted_reason || "Asset data is still being encoded."
    };
    if (includeData && asset.data_url && totalState.bytes + asset.size <= PORTABLE_ASSET_TOTAL_LIMIT) {
        clone.portable = true;
        clone.omitted_reason = "";
        clone.data_url = asset.data_url;
        totalState.bytes += asset.size;
    } else if (asset.data_url) {
        clone.omitted_reason = `Workflow embedding total exceeds the ${Math.round(PORTABLE_ASSET_TOTAL_LIMIT / 1024 / 1024)} MiB limit.`;
    }
    return clone;
}

function portableAssetsMetadata() {
    const usedIds = new Set(sceneRegistry.map((item) => item.assetId).filter(Boolean));
    if (currentBgAsset?.id) usedIds.add(currentBgAsset.id);
    const totalState = { bytes: 0 };
    const assets = {};
    for (const id of usedIds) {
        const asset = portableAssets.get(id) || (id === currentBgAsset?.id ? currentBgAsset : null);
        if (asset) assets[id] = clonePortableAsset(asset, true, totalState);
    }
    return assets;
}

// ============================================================
// SCENE METADATA — JSON metadata sent alongside the rendered pose
// ============================================================
function metadataNumber(value, digits = 4) {
    const number = Number(value);
    return Number.isFinite(number) ? +number.toFixed(digits) : 0;
}

function vectorMetadata(vector) {
    return [metadataNumber(vector.x), metadataNumber(vector.y), metadataNumber(vector.z)];
}

function quaternionMetadata(quaternion) {
    return [
        metadataNumber(quaternion.x),
        metadataNumber(quaternion.y),
        metadataNumber(quaternion.z),
        metadataNumber(quaternion.w)
    ];
}

function cameraMetadata() {
    const offset = camera.position.clone().sub(controls.target);
    const distance = Math.max(offset.length(), 0.0001);
    const azimuth = THREE.MathUtils.radToDeg(Math.atan2(offset.x, offset.z));
    const elevation = THREE.MathUtils.radToDeg(Math.asin(offset.y / distance));
    return {
        position: vectorMetadata(camera.position),
        target: vectorMetadata(controls.target),
        azimuth: metadataNumber(azimuth, 2),
        elevation: metadataNumber(elevation, 2),
        distance: metadataNumber(distance, 3),
        fov: metadataNumber(camera.fov, 2)
    };
}

function objectMetadata() {
    return sceneRegistry.map((item) => ({
        name: item.name,
        root_name: item.root.name || item.name,
        asset_id: item.assetId || null,
        visible: item.root.visible !== false,
        position: vectorMetadata(item.root.position),
        quaternion: quaternionMetadata(item.root.quaternion),
        scale: vectorMetadata(item.root.scale)
    }));
}

function buildPromptHint(camera, objects, rig) {
    const parts = [
        "Preserve the exact body pose, body orientation, viewpoint, perspective, framing, scale, grounding, object placement, and occlusions from the visual control references."
    ];
    if (objects.length > 1) {
        parts.push("Keep the posed figure in the same spatial relationship to the other scene objects.");
    }
    return parts.join("\n");
}

function buildSceneMetadata(nodeId, options = {}) {
    const includePortableAssets = options.includePortableAssets === true;
    const camera = cameraMetadata();
    const objects = objectMetadata();
    const rig = window.SkeletonRig?.getPoseMetadata?.() || { active: false, bone_count: 0, bones: [] };
    const metadata = {
        schema: "character-designer-scene/v1",
        node_id: String(nodeId || ""),
        state_revision: sceneEditRevision,
        body: {
            variant: currentBodyKey,
            label: BODY_VARIANTS[currentBodyKey]?.label || currentBodyKey
        },
        render: {
            width: targetWidth,
            height: targetHeight,
            background_included: bgExportEnabled
        },
        camera,
        lighting: {
            key_intensity: metadataNumber(dirLight.intensity, 3),
            ambient_intensity: metadataNumber(ambientLight.intensity, 3)
        },
        lens: window.LensCamera?.getState?.() || {
            focal_length_mm: 50,
            fov: metadataNumber(camera.fov, 2),
            mode: "normal",
            postprocess_enabled: false
        },
        background: {
            present: Boolean(currentBgBase64),
            include_in_export: bgExportEnabled,
            asset_id: currentBgAsset?.id || null,
            file_name: currentBgAsset?.file_name || null
        },
        objects,
        active_object: activeItem ? {
            name: activeItem.name,
            root_name: activeItem.root.name || activeItem.name,
            asset_id: activeItem.assetId || null
        } : null,
        rig
    };
    if (includePortableAssets) metadata.assets = portableAssetsMetadata();
    metadata.prompt_hint = buildPromptHint(camera, objects, rig);
    return metadata;
}

window.CharacterDesignerSceneMetadata = { build: buildSceneMetadata };

// ============================================================
// WORKFLOW STATE RESTORE — rehydrate pose/camera/settings saved
// in the ComfyUI workflow by the host node widget.
// ============================================================
function arrayIsVector(value, length = 3) {
    return Array.isArray(value) && value.length >= length && value.slice(0, length).every(Number.isFinite);
}

const pendingAssetLoads = new Set();
const assetRestoreWarnings = new Set();
let restoredBackgroundKey = "";

function warnAssetRestoreOnce(key, message) {
    if (assetRestoreWarnings.has(key)) return;
    assetRestoreWarnings.add(key);
    console.warn(message);
    if (typeof showStatus === "function") showStatus(message, "error");
}

function objectMatchesState(item, objectState) {
    if (!item || !objectState) return false;
    if (objectState.asset_id) return item.assetId === objectState.asset_id;
    return item.name === objectState.name ||
        item.root.name === objectState.root_name ||
        item.root.name === objectState.name;
}

function disposeMaterial(material) {
    Object.values(material).forEach((value) => {
        if (value?.isTexture) value.dispose();
    });
    material.dispose?.();
}

function disposeObject3D(root) {
    root.traverse((object) => {
        object.geometry?.dispose?.();
        const materials = Array.isArray(object.material) ? object.material : (object.material ? [object.material] : []);
        materials.forEach(disposeMaterial);
    });
}

function removeRegistryItem(item) {
    scene.remove(item.root);
    disposeObject3D(item.root);
    const index = sceneRegistry.indexOf(item);
    if (index !== -1) sceneRegistry.splice(index, 1);
    if (activeItem === item) setActiveItem(null);
    if (bodyItem === item) bodyItem = null;
    if (item.assetId && !sceneRegistry.some((entry) => entry.assetId === item.assetId)) {
        portableAssets.delete(item.assetId);
    }
}

function ensureWorkflowAssets(sceneData) {
    const assets = sceneData.assets || {};
    let waiting = false;
    (sceneData.objects || []).forEach((objectState) => {
        const assetId = objectState.asset_id;
        if (!assetId || sceneRegistry.some((item) => item.assetId === assetId)) return;
        const asset = assets[assetId];
        if (!asset?.data_url) {
            waiting = true;
            warnAssetRestoreOnce(
                `missing-${assetId}`,
                `Workflow asset '${asset?.file_name || objectState.name || assetId}' is not embedded, so it cannot be restored portably.`
            );
            return;
        }
        if (!pendingAssetLoads.has(assetId)) {
            pendingAssetLoads.add(assetId);
            portableAssets.set(assetId, { ...asset });
            gltfLoader.load(asset.data_url, (gltf) => {
                pendingAssetLoads.delete(assetId);
                insertGLTFIntoScene(gltf, asset.name || objectState.name || "Model", false, asset.name || objectState.name || "Model", assetId);
            }, undefined, (error) => {
                pendingAssetLoads.delete(assetId);
                console.warn("Character Designer workflow model restore failed:", error);
            });
        }
        waiting = true;
    });
    return !waiting;
}

function reconcileSceneObjects(sceneData) {
    const objectStates = Array.isArray(sceneData.objects) ? sceneData.objects : [];
    [...sceneRegistry].forEach((item) => {
        if (!objectStates.some((objectState) => objectMatchesState(item, objectState))) {
            removeRegistryItem(item);
        }
    });
    refreshSceneGraph();
}

function ensureBodyForScene(sceneData) {
    const objectStates = Array.isArray(sceneData.objects) ? sceneData.objects : [];
    const wantsBody = objectStates.some((objectState) =>
        objectState.root_name === "BodyMannequin" || /mannequin/i.test(objectState.name || "")
    );
    if (!wantsBody) return true;

    const desiredBody = BODY_VARIANTS[sceneData.body?.variant] ? sceneData.body.variant : "female";
    const existing = sceneRegistry.find((item) => item.root.name === "BodyMannequin");
    if (existing) {
        if (desiredBody !== currentBodyKey) {
            if (bodySelector) bodySelector.value = desiredBody;
            switchBody(desiredBody, { resetCamera: false });
            return false;
        }
        return !bodyLoadPending;
    }

    if (bodyLoadPending) return false;
    if (bodySelector) bodySelector.value = desiredBody;
    loadBodyVariant(desiredBody, null, { resetCamera: false });
    return false;
}

function updateBackgroundControls(hasBackground) {
    if (btnBgRemove) btnBgRemove.style.display = hasBackground ? "" : "none";
    if (btnBgExportToggle) btnBgExportToggle.style.display = hasBackground ? "" : "none";
    if (btnBgLoad) btnBgLoad.style.opacity = hasBackground ? "0.65" : "";
}

function restoreBackgroundState(sceneData) {
    const background = sceneData.background || {};
    if (!background.present) {
        if (currentBgBase64) {
            scene.background = SCENE_BG_SOLID;
            currentBgBase64 = "";
            if (currentBgAsset) portableAssets.delete(currentBgAsset.id);
            currentBgAsset = null;
        }
        bgExportEnabled = false;
        updateBackgroundControls(false);
        return;
    }

    const asset = (sceneData.assets || {})[background.asset_id];
    if (!asset?.data_url) {
        warnAssetRestoreOnce(
            `missing-${background.asset_id || "background"}`,
            `Workflow background '${background.file_name || "image"}' is not embedded, so it cannot be restored portably.`
        );
        return;
    }

    const key = `${asset.id}:${asset.size}:${asset.data_url.length}`;
    if (restoredBackgroundKey !== key || currentBgBase64 !== asset.data_url) {
        restoredBackgroundKey = key;
        currentBgBase64 = asset.data_url;
        currentBgAsset = { ...asset };
        portableAssets.set(asset.id, currentBgAsset);
        new THREE.TextureLoader().load(asset.data_url, (texture) => {
            scene.background = texture;
            markSceneDirty();
        }, undefined, (error) => {
            console.warn("Character Designer workflow background restore failed:", error);
        });
    }

    bgExportEnabled = background.include_in_export === true;
    if (btnBgExportToggle) {
        btnBgExportToggle.classList.toggle("bg-export-toggle--on", bgExportEnabled);
        btnBgExportToggle.title = bgExportEnabled ?
            "Background INCLUDED in export — click to disable" :
            "Include background in export for ComfyUI";
    }
    updateBackgroundControls(true);
}

function restoreSceneState(sceneData) {
    if (!sceneData || sceneData.schema !== "character-designer-scene/v1") return true;
    const restoredRevision = Number(sceneData.state_revision);
    if (Number.isFinite(restoredRevision) && restoredRevision >= 0) {
        sceneEditRevision = Math.max(sceneEditRevision, Math.floor(restoredRevision));
    }

    const render = sceneData.render || {};
    if (resSelector && render.width && render.height) {
        const value = `${render.width}x${render.height}`;
        if ([...resSelector.options].some((option) => option.value === value) && resSelector.value !== value) {
            resSelector.value = value;
        }
        updateResolution();
    }

    const light = sceneData.lighting || {};
    if (Number.isFinite(light.key_intensity) && lightSlider) {
        lightSlider.value = light.key_intensity;
        dirLight.intensity = light.key_intensity;
        ambientLight.intensity = Number.isFinite(light.ambient_intensity) ? light.ambient_intensity : light.key_intensity * 0.5;
        if (lightValEl) lightValEl.innerText = Number(light.key_intensity).toFixed(1);
    }

    if (sceneData.lens && window.LensCamera?.setState) {
        window.LensCamera.setState(sceneData.lens);
    }

    restoreBackgroundState(sceneData);

    if (!ensureWorkflowAssets(sceneData)) return false;
    reconcileSceneObjects(sceneData);
    if (!ensureBodyForScene(sceneData)) return false;

    if (Array.isArray(sceneData.objects)) {
        sceneData.objects.forEach((objectState) => {
            const item = sceneRegistry.find((entry) => objectMatchesState(entry, objectState));
            if (!item) return;
            if (arrayIsVector(objectState.position)) item.root.position.fromArray(objectState.position.slice(0, 3));
            if (arrayIsVector(objectState.quaternion, 4)) item.root.quaternion.fromArray(objectState.quaternion.slice(0, 4));
            if (arrayIsVector(objectState.scale)) item.root.scale.fromArray(objectState.scale.slice(0, 3));
            if (typeof objectState.visible === "boolean") item.root.visible = objectState.visible;
        });
    }

    if (sceneData.active_object) {
        const activeState = sceneData.active_object;
        const item = sceneRegistry.find((entry) => objectMatchesState(entry, activeState));
        if (item) setActiveItem(item);
    }

    const rig = sceneData.rig || {};
    const rigNeeded = rig.active && Array.isArray(rig.bones) && rig.bones.length > 0;
    if (rigNeeded) {
        const applied = window.SkeletonRig?.applyPoseMetadata?.(rig);
        if (!applied) return false;
    }

    const cameraState = sceneData.camera || {};
    if (arrayIsVector(cameraState.position)) camera.position.fromArray(cameraState.position.slice(0, 3));
    if (arrayIsVector(cameraState.target)) controls.target.fromArray(cameraState.target.slice(0, 3));
    controls.update();
    return true;
}

function beginSceneRestore(sceneData) {
    let attempts = 0;
    const tryRestore = () => {
        attempts += 1;
        let done = false;
        try {
            done = restoreSceneState(sceneData);
        } catch (err) {
            console.warn("Character Designer scene restore failed:", err);
        }
        if (done) {
            clearInterval(timer);
            // Initial fallback model loads can finish just after the first
            // successful pass; reconcile once more before settling.
            setTimeout(() => {
                try { restoreSceneState(sceneData); } catch (err) { console.warn("Character Designer final scene reconcile failed:", err); }
            }, 1000);
            markSceneDirty();
            showStatus("Workflow pose restored.");
        } else if (attempts >= 30) {
            clearInterval(timer);
            console.warn("Character Designer scene restore timed out waiting for the model/rig.");
        }
    };
    const timer = setInterval(tryRestore, 400);
    setTimeout(tryRestore, 100);
}

window.addEventListener("message", (event) => {
    if (event.data?.type === "characterDesigner:restore_scene" && event.data.scene) {
        beginSceneRestore(event.data.scene);
    }
});

// ============================================================
// SEND TO NODE MEMORY
// ============================================================
let activeControlMode = "single_pose";
let controlModeTrackingSuspended = false;
let sceneEditRevision = 0;

async function sendMemoryToNode(controlMode = null, retryStale = true) {
    if (controlMode === "single_pose" || controlMode === "sheet_pack") activeControlMode = controlMode;
    const effectiveControlMode = controlMode || activeControlMode;
    const sendRevision = sceneEditRevision;
    renderForExport();
    const dataURL = renderer.domElement.toDataURL("image/png");
    const node_id = await ensureNodeId();
    if (sceneEditRevision !== sendRevision) {
        return sendMemoryToNode(null, retryStale);
    }
    const controlBundle = window.CharacterDesignerControlPasses?.capture({
        scene,
        camera,
        renderer,
        registry: sceneRegistry,
        width: targetWidth,
        height: targetHeight
    }) || null;
    const backendSceneMetadata = buildSceneMetadata(node_id);
    if (controlBundle) {
        backendSceneMetadata.control_pack = {
            schema: controlBundle.schema,
            width: controlBundle.width,
            height: controlBundle.height,
            object_count: controlBundle.objects.length,
            people_count: controlBundle.keypoints.people.length,
            passes: Object.keys(controlBundle.passes),
            depth_range: controlBundle.depth_range
        };
    }
    const workflowSceneMetadata = buildSceneMetadata(node_id, { includePortableAssets: true });
    const res = await fetch("/CharacterDesigner", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            image_base64: dataURL,
            background_base64: currentBgBase64,
            scene: backendSceneMetadata,
            control_bundle: controlBundle,
            control_mode: effectiveControlMode,
            state_revision: sceneEditRevision,
            node_id: node_id
        })
    });
    if (!res.ok) throw new Error("Character Designer POST failed");
    const out = await res.json().catch(() => ({}));
    if (out.status === "stale") {
        const serverRevision = Number(out.state_revision);
        if (retryStale && Number.isFinite(serverRevision) && serverRevision >= 0) {
            const revisionChanged = sceneEditRevision !== sendRevision;
            sceneEditRevision = Math.max(sceneEditRevision, Math.floor(serverRevision) + 1);
            if (controlMode === "sheet_pack" && revisionChanged && activeControlMode === "sheet_pack") {
                throw new Error("Scene changed while the Sheet Pack send was stale; recapture or send the current pose");
            }
            return sendMemoryToNode(null, false);
        }
        throw new Error("Character Designer node has a newer scene state");
    }
    if (out.status && out.status !== "success") throw new Error(out.message || "Character Designer POST failed");
    if (out.control_mode === "single_pose" && effectiveControlMode === "sheet_pack" && sceneEditRevision === sendRevision) {
        activeControlMode = "single_pose";
    }
    window.parent?.postMessage({ type: "characterDesigner:scene_state", scene: workflowSceneMetadata }, "*");
}

// ComfyUI users expect Run to use the node's current state. Sync editor
// changes automatically after interactions settle; the manual Send button
// remains available as an explicit fallback.
let autoSyncEnabled = true;
let autoSyncTimer = null;
let autoSyncInFlight = false;
let autoSyncQueued = false;

function scheduleAutoSync(delay = 800) {
    clearTimeout(autoSyncTimer);
    autoSyncTimer = null;
    if (!autoSyncEnabled) return;
    autoSyncTimer = setTimeout(() => {
        autoSyncTimer = null;
        autoSyncScene();
    }, delay);
}

async function autoSyncScene() {
    if (autoSyncInFlight) {
        autoSyncQueued = true;
        return;
    }
    autoSyncInFlight = true;
    try {
        await sendMemoryToNode();
    } catch (err) {
        console.warn("Character Designer auto-sync failed:", err);
    } finally {
        autoSyncInFlight = false;
        if (autoSyncQueued) {
            autoSyncQueued = false;
            scheduleAutoSync(0);
        }
    }
}

function markSceneDirty() {
    if (!controlModeTrackingSuspended) {
        activeControlMode = "single_pose";
        sceneEditRevision += 1;
        poseEstimateGeneration += 1;
    }
    scheduleAutoSync(800);
}

window.CharacterDesignerSceneChanged = markSceneDirty;

const autoSyncToggle = document.getElementById("autosync-toggle");
if (autoSyncToggle) {
    autoSyncEnabled = autoSyncToggle.checked;
    autoSyncToggle.addEventListener("change", () => {
        autoSyncEnabled = autoSyncToggle.checked;
        if (autoSyncEnabled) scheduleAutoSync(0);
        else {
            clearTimeout(autoSyncTimer);
            autoSyncTimer = null;
        }
    });
}

controls.addEventListener("end", markSceneDirty);
setTimeout(markSceneDirty, 1200);

const btnSendMemory = document.getElementById("btn-send-memory");
if (btnSendMemory) {
    btnSendMemory.addEventListener("click", async () => {
        const orig = btnSendMemory.innerHTML;
        btnSendMemory.textContent = "Sending...";
        try {
            await sendMemoryToNode();
            showStatus("Sent to node!");
        } catch { showStatus("Failed to update node", "error"); }
        finally { btnSendMemory.innerHTML = orig; }
    });
}

/**
 * Quick background-only synchronization
 */
async function syncBgWithBackend() {
    try {
        await sendMemoryToNode();
    } catch (e) {
        console.error("Error synchronizing background:", e);
    }
}

// ============================================================
// GENERATE (Queue)
// ============================================================
const btnGenerate = document.getElementById("btn-generate");
if (btnGenerate) {
    btnGenerate.addEventListener("click", async () => {
        const orig = btnGenerate.innerHTML;
        btnGenerate.textContent = "Sending...";
        btnGenerate.disabled = true;
        try {
            // Wait for the pose to reach the node before queueing, otherwise the
            // prompt can run with the previous frame still in memory.
            await sendMemoryToNode();
            const parentApp = window.parent?.comfyAPI?.app?.app || window.parent?.app;
            if (parentApp?.queuePrompt) {
                parentApp.queuePrompt(0, 1);
                showStatus("Workflow queued!");
            } else {
                showStatus("ComfyUI context not detected.", "error");
            }
        } catch {
            showStatus("Failed to update node", "error");
        } finally {
            btnGenerate.innerHTML = orig;
            btnGenerate.disabled = false;
        }
    });
}

// ============================================================
// DROP-PHOTO-TO-POSE (Offline YOLO-pose -> Mannequin IK)
// ============================================================
function readFileAsDataURL(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ""));
        reader.onerror = () => reject(new Error("Failed to read file"));
        reader.readAsDataURL(file);
    });
}

async function matchPoseFromImageFile(file) {
    if (!file) return;
    if (!window.SkeletonRig?.applyEstimatedPose) {
        showStatus("Skeleton rig is not ready yet.", "error");
        return;
    }
    poseEstimateGeneration += 1;
    const estimateGeneration = poseEstimateGeneration;
    showStatus(`Estimating pose from '${file.name}'...`);
    try {
        const dataUrl = await readFileAsDataURL(file);
        if (estimateGeneration !== poseEstimateGeneration) return;
        const res = await fetch("/CharacterDesigner/EstimatePose", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_base64: dataUrl }),
        });
        const data = await res.json();
        if (estimateGeneration !== poseEstimateGeneration) return;
        if (!res.ok || data.status !== "success") {
            throw new Error(data.message || "Pose estimation failed");
        }
        if (!data.found) {
            showStatus("No person pose detected in that image.", "error");
            return;
        }
        const applied = window.SkeletonRig.applyEstimatedPose(data);
        if (!applied?.ok) {
            showStatus(applied?.reason || "Could not apply estimated pose.", "error");
            return;
        }
        await sendMemoryToNode("single_pose");
        showStatus(`Pose matched (${applied.facing}, ${applied.applied_limbs} limbs)`);
    } catch (err) {
        if (estimateGeneration !== poseEstimateGeneration) return;
        showStatus(err?.message || "Photo-to-pose failed.", "error");
    }
}

const photoPoseInput = document.getElementById("photo-pose-upload");
const btnPhotoPose = document.getElementById("btn-photo-pose");
if (btnPhotoPose && photoPoseInput) {
    btnPhotoPose.addEventListener("click", () => photoPoseInput.click());
    photoPoseInput.addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (file) matchPoseFromImageFile(file);
        e.target.value = "";
    });
}

const dropOverlay = document.getElementById("photo-drop-overlay");
let dragCounter = 0;
document.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    dragCounter++;
    dropOverlay?.classList.add("active");
});
document.addEventListener("dragleave", () => {
    dragCounter = Math.max(0, dragCounter - 1);
    if (dragCounter === 0) dropOverlay?.classList.remove("active");
});
document.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
});
document.addEventListener("drop", (e) => {
    if (!e.dataTransfer?.files?.length) return;
    e.preventDefault();
    dragCounter = 0;
    dropOverlay?.classList.remove("active");
    const file = e.dataTransfer.files[0];
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (ext === "glb" || ext === "gltf") {
        if (modelUploadInput) {
            const dt = new DataTransfer();
            dt.items.add(file);
            modelUploadInput.files = dt.files;
            modelUploadInput.dispatchEvent(new Event("change"));
        }
    } else if (["png", "jpg", "jpeg", "webp"].includes(ext)) {
        matchPoseFromImageFile(file);
    } else {
        showStatus("Drop a PNG/JPG/WEBP photo or .glb/.gltf model.", "error");
    }
});

// ============================================================
// ONE-CLICK MULTI-ANGLE TURNTABLE SHEET CAPTURE
// ============================================================
const TURNTABLE_PRESETS = {
    core_4: [
        { id: "front", label: "Front", yaw: 0 },
        { id: "three_quarter_left", label: "3/4 Left", yaw: -45 },
        { id: "side_left", label: "Side Left", yaw: -90 },
        { id: "back", label: "Back", yaw: 180 },
    ],
    turnaround_6: [
        { id: "front", label: "Front", yaw: 0 },
        { id: "three_quarter_left", label: "3/4 Left", yaw: -45 },
        { id: "side_left", label: "Side Left", yaw: -90 },
        { id: "back", label: "Back", yaw: 180 },
        { id: "side_right", label: "Side Right", yaw: 90 },
        { id: "face_closeup", label: "Face Close-up", yaw: 0, focus: "head" },
    ],
    orbit_8: [
        { id: "angle_0", label: "0° Front", yaw: 0 },
        { id: "angle_45", label: "45°", yaw: 45 },
        { id: "angle_90", label: "90° Right", yaw: 90 },
        { id: "angle_135", label: "135°", yaw: 135 },
        { id: "angle_180", label: "180° Back", yaw: 180 },
        { id: "angle_225", label: "225°", yaw: -135 },
        { id: "angle_270", label: "270° Left", yaw: -90 },
        { id: "angle_315", label: "315°", yaw: -45 },
    ],
};

const SHEET_POSE_PACKS = {
    poses_core_4: [
        { id: "neutral", pose: "Attention" },
        { id: "a-pose", pose: "A-Pose" },
        { id: "walking", pose: "Walking" },
        { id: "contrapposto", pose: "Contrapposto" },
    ],
    poses_sheet_13: [
        { id: "neutral", pose: "Attention" },
        { id: "a-pose", pose: "A-Pose" },
        { id: "t-pose", pose: "T-Pose" },
        { id: "sitting", pose: "Seated" },
        { id: "kneeling", pose: "Kneeling" },
        { id: "crouching", pose: "Crouching" },
        { id: "lying", pose: "Lying" },
        { id: "walking", pose: "Walking" },
        { id: "contrapposto", pose: "Contrapposto" },
        { id: "hands-on-hips", pose: "Hands on Hips" },
        { id: "arms-crossed", pose: "Arms Crossed" },
        { id: "reach-to-camera", pose: "Pointing Forward" },
        { id: "hand-through-hair", pose: "Hand Through Hair" },
    ],
};

async function captureTurntableSheetPack(presetKey) {
    if (!window.CharacterDesignerControlPasses?.capture) {
        showStatus("Control pass renderer is unavailable.", "error");
        return;
    }
    const poseSteps = SHEET_POSE_PACKS[presetKey] || null;
    const angles = TURNTABLE_PRESETS[presetKey] || TURNTABLE_PRESETS.turnaround_6;
    const captureBaseRevision = sceneEditRevision;
    poseEstimateGeneration += 1;
    const savedPos = camera.position.clone();
    const savedTarget = controls.target.clone();
    const savedFov = camera.fov;
    const savedPose = poseSteps ? window.SkeletonRig?.getPoseMetadata?.() : null;

    const targetRoot = bodyItem?.root || sceneRegistry[0]?.root || null;
    const box = new THREE.Box3();
    if (targetRoot) {
        box.setFromObject(targetRoot);
    } else {
        box.setFromCenterAndSize(new THREE.Vector3(0, 0.9, 0), new THREE.Vector3(0.8, 1.8, 0.6));
    }
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const captureAspect = Math.max(0.1, (Number(targetWidth) || 1) / Math.max(1, Number(targetHeight) || 1));
    const fitDistance = (width, height, depth, margin = 1.12) => {
        const halfFov = THREE.MathUtils.degToRad(Math.max(1, camera.fov || 50) * 0.5);
        const vertical = (Math.max(0.01, height) * 0.5) / Math.tan(halfFov);
        const horizontal = (Math.max(0.01, width) * 0.5) / (Math.tan(halfFov) * captureAspect);
        return (Math.max(vertical, horizontal) + Math.max(0, depth) * 0.5) * margin;
    };
    const projectedBoxDimensions = (yawDeg, width, depth) => {
        const rad = THREE.MathUtils.degToRad(yawDeg || 0);
        const sin = Math.abs(Math.sin(rad));
        const cos = Math.abs(Math.cos(rad));
        return {
            width: cos * Math.max(0.01, width) + sin * Math.max(0.01, depth),
            depth: sin * Math.max(0.01, width) + cos * Math.max(0.01, depth),
        };
    };
    const frames = [];
    let packObjects = [];
    let restorePendingAutoSync = false;
    let frameCaptureError = null;

    controlModeTrackingSuspended = true;
    controls.clearDeltas?.();
    try {
        if (poseSteps) {
            if (!window.SkeletonRig?.applyBuiltinPose) {
                showStatus("SkeletonRig pose presets are unavailable.", "error");
                return;
            }
            for (const step of poseSteps) {
                const poseValidation = window.SkeletonRig.applyBuiltinPose(step.pose);
                if (!poseValidation) {
                    throw new Error(`Pose pack capture requires the standard mannequin rig; '${step.pose}' cannot be applied to the loaded model`);
                }
                if (poseValidation.ok === false) {
                    throw new Error(`Pose pack capture could not apply '${step.pose}' accurately to the loaded rig`);
                }
                camera.lookAt(controls.target);
                camera.updateMatrixWorld(true);
                controls.update();

                const bundle = window.CharacterDesignerControlPasses.capture({
                    scene,
                    camera,
                    renderer,
                    registry: sceneRegistry,
                    width: targetWidth,
                    height: targetHeight,
                });
                if (bundle?.passes) {
                    if (!packObjects.length && Array.isArray(bundle.objects)) packObjects = bundle.objects;
                    frames.push({
                        id: step.id,
                        label: step.pose,
                        pose_name: step.pose,
                        angle_deg: 0,
                        passes: {
                            openpose: bundle.passes.openpose,
                            depth: bundle.passes.depth,
                            normal: bundle.passes.normal,
                            shaded_mesh: bundle.passes.shaded_mesh,
                            label_id: bundle.passes.label_id,
                        },
                    });
                }
            }
        } else {
            for (const step of angles) {
                const rad = THREE.MathUtils.degToRad(step.yaw || 0);
                if (step.focus === "head") {
                    const headY = box.min.y + size.y * 0.86;
                    controls.target.set(center.x, headY, center.z);
                    const headProjected = projectedBoxDimensions(step.yaw || 0, size.x * 0.5, size.z * 0.45);
                    const d = Math.max(0.95, fitDistance(headProjected.width, size.y * 0.26, headProjected.depth, 1.08));
                    camera.position.set(center.x + Math.sin(rad) * d, headY + 0.03, center.z + Math.cos(rad) * d);
                } else {
                    controls.target.copy(center);
                    const projected = projectedBoxDimensions(step.yaw || 0, size.x, size.z);
                    const viewDist = Math.max(2.4, fitDistance(projected.width, size.y, projected.depth));
                    camera.position.set(
                        center.x + Math.sin(rad) * viewDist,
                        center.y + size.y * 0.06,
                        center.z + Math.cos(rad) * viewDist
                    );
                }
                camera.lookAt(controls.target);
                camera.updateMatrixWorld(true);
                controls.update();

                const bundle = window.CharacterDesignerControlPasses.capture({
                    scene,
                    camera,
                    renderer,
                    registry: sceneRegistry,
                    width: targetWidth,
                    height: targetHeight,
                });
                if (bundle?.passes) {
                    if (!packObjects.length && Array.isArray(bundle.objects)) packObjects = bundle.objects;
                    frames.push({
                        id: step.id,
                        label: step.label,
                        angle_deg: step.yaw || 0,
                        passes: {
                            openpose: bundle.passes.openpose,
                            depth: bundle.passes.depth,
                            normal: bundle.passes.normal,
                            shaded_mesh: bundle.passes.shaded_mesh,
                            label_id: bundle.passes.label_id,
                        },
                    });
                }
            }
        }
    } catch (err) {
        frameCaptureError = err;
        throw err;
    } finally {
        try {
            if (poseSteps) {
                if (savedPose) {
                    window.SkeletonRig?.applyPoseMetadata?.(savedPose);
                } else {
                    window.SkeletonRig?.resetAll?.();
                }
            }
            camera.position.copy(savedPos);
            controls.target.copy(savedTarget);
            camera.fov = savedFov;
            camera.updateProjectionMatrix();
            controls.clearDeltas?.();
            controls.update();
            renderForExport();
        } finally {
            controlModeTrackingSuspended = false;
        }
        restorePendingAutoSync = autoSyncTimer !== null || autoSyncQueued;
        clearTimeout(autoSyncTimer);
        autoSyncTimer = null;
        for (let i = 0; i < 40 && autoSyncInFlight; i += 1) {
            await new Promise(resolve => setTimeout(resolve, 50));
        }
        if (frameCaptureError && restorePendingAutoSync) scheduleAutoSync(0);
    }

    let captureSucceeded = false;
    try {
        if (autoSyncInFlight) {
            throw new Error("A scene synchronization is still in flight; wait a moment and capture the Sheet Pack again");
        }
        if (sceneEditRevision !== captureBaseRevision) {
            activeControlMode = "single_pose";
            await sendMemoryToNode("single_pose");
            showStatus("Scene changed during Sheet Pack capture; using the current single pose instead.");
            return;
        }
        sceneEditRevision += 1;
        let captureRevision = sceneEditRevision;
        if (!frames.length) {
            showStatus("No frames captured for Sheet Pack.", "error");
            return;
        }
        const node_id = await ensureNodeId();
        const postSheetPack = async revision => {
            const uploadRes = await fetch("/CharacterDesigner/SheetPack", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    node_id,
                    state_revision: revision,
                    sheet_pack: {
                        schema: "character-designer-sheet-pack/v1",
                        preset: presetKey,
                        width: targetWidth,
                        height: targetHeight,
                        objects: packObjects,
                        frames,
                    },
                }),
            });
            return { res: uploadRes, out: await uploadRes.json().catch(() => ({})) };
        };
        let upload = await postSheetPack(captureRevision);
        if (upload.out.status === "stale" && sceneEditRevision === captureRevision) {
            const serverRevision = Number(upload.out.state_revision);
            if (Number.isFinite(serverRevision) && serverRevision >= 0) {
                sceneEditRevision = Math.max(sceneEditRevision, Math.floor(serverRevision) + 1);
                captureRevision = sceneEditRevision;
                upload = await postSheetPack(captureRevision);
            }
        }
        const res = upload.res;
        const out = upload.out;
        if (!res.ok || (out.status !== "success" && out.status !== "stale")) {
            throw new Error(out.message || "Sheet pack upload failed");
        }
        if (out.status === "stale" || sceneEditRevision !== captureRevision) {
            activeControlMode = "single_pose";
            await sendMemoryToNode("single_pose");
            showStatus("Scene changed during Sheet Pack capture; using the current single pose instead.");
            return;
        }
        sceneEditRevision += 1;
        await sendMemoryToNode("sheet_pack");
        captureSucceeded = true;
        showStatus(`Captured ${frames.length}-frame Sheet Pack (${presetKey})!`);
    } finally {
        if (!captureSucceeded && restorePendingAutoSync) scheduleAutoSync(0);
    }
}

const btnCapturePack = document.getElementById("btn-capture-sheet-pack");
const turntablePresetEl = document.getElementById("turntable-preset");
if (btnCapturePack) {
    btnCapturePack.addEventListener("click", async () => {
        const orig = btnCapturePack.innerHTML;
        btnCapturePack.textContent = "Capturing...";
        btnCapturePack.disabled = true;
        try {
            await captureTurntableSheetPack(turntablePresetEl?.value || "turnaround_6");
        } catch (err) {
            showStatus(err?.message || "Turntable capture failed", "error");
        } finally {
            btnCapturePack.innerHTML = orig;
            btnCapturePack.disabled = false;
        }
    });
}

// ============================================================
// CLEAR SCENE MODAL
// ============================================================
const btnClear        = document.getElementById("btn-clear");
const modal           = document.getElementById("clear-modal");
const btnCancel       = document.getElementById("btn-cancel");
const btnConfirmClear = document.getElementById("btn-confirm-clear");

if (btnClear  && modal) btnClear.addEventListener("click",  () => modal.classList.add("active"));
if (btnCancel && modal) btnCancel.addEventListener("click", () => modal.classList.remove("active"));

if (btnConfirmClear && modal) {
    btnConfirmClear.addEventListener("click", () => {
        modal.classList.remove("active");

        [...sceneRegistry].forEach(removeRegistryItem);
        sceneRegistry.length = 0;
        setActiveItem(null);

        isDragging = false;
        dragTarget = null;
        controls.enabled = true;

        for (const [id, asset] of portableAssets) {
            if (asset.kind === "model") portableAssets.delete(id);
        }
        refreshSceneGraph();

        activeControlMode = "single_pose";
        fetch("/CharacterDesigner/ClearGLB", { method: "POST" }).catch(() => {});
        ensureNodeId().then((node_id) => fetch("/CharacterDesigner/ClearSheetPack", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ node_id, state_revision: sceneEditRevision }),
        })).catch(() => {});
        markSceneDirty();
        showStatus("Scene cleared successfully!");
    });
}

// ============================================================
// BACKGROUND PLATE — background image with export option
// ============================================================
const bgUploadInput      = document.getElementById("bg-upload");
const btnBgLoad          = document.getElementById("btn-bg-load");
const btnBgRemove        = document.getElementById("btn-bg-remove");
const btnBgExportToggle  = document.getElementById("btn-bg-export-toggle");

let bgExportEnabled = false; // false = visual only, true = include in export
let currentBgBase64 = "";   // Background base64 for the separate output
let currentBgAsset = null;  // Portable workflow metadata for the background image

if (btnBgLoad && bgUploadInput) {
    btnBgLoad.addEventListener("click", () => bgUploadInput.click());

    bgUploadInput.addEventListener("change", (e) => {
        const file = e.target.files[0];
        if (!file) return;

        // Convert to Base64 to synchronize with the node
        const reader = new FileReader();
        reader.onload = (re) => {
            currentBgBase64 = String(re.target.result || "");
            currentBgAsset = {
                id: "background",
                kind: "background",
                name: file.name.replace(/\.[^/.]+$/, "") || "background",
                file_name: file.name,
                mime_type: file.type || "image/png",
                size: file.size || 0,
                portable: file.size <= PORTABLE_ASSET_FILE_LIMIT,
                omitted_reason: file.size <= PORTABLE_ASSET_FILE_LIMIT ? "" : `File exceeds the ${Math.round(PORTABLE_ASSET_FILE_LIMIT / 1024 / 1024)} MiB per-asset workflow embedding limit.`,
                data_url: currentBgBase64
            };
            portableAssets.set(currentBgAsset.id, currentBgAsset);
            // Immediately synchronize with the server for the node secondary output
            syncBgWithBackend();
            markSceneDirty();
        };
        reader.readAsDataURL(file);

        const url = URL.createObjectURL(file);
        const loader = new THREE.TextureLoader();
        loader.load(url, (texture) => {
            URL.revokeObjectURL(url);
            if (scene.background && scene.background.isTexture) {
                scene.background.dispose();
            }
            scene.background = texture;
            if (btnBgRemove)       btnBgRemove.style.display       = "";
            if (btnBgExportToggle) btnBgExportToggle.style.display = "";
            btnBgLoad.style.opacity = "0.65";
            showStatus(`Background '${file.name}' loaded.`);
        }, undefined, () => {
            URL.revokeObjectURL(url);
            showStatus("Failed to load the background image.", "error");
        });

        e.target.value = "";
    });
}

if (btnBgExportToggle) {
    btnBgExportToggle.addEventListener("click", () => {
        bgExportEnabled = !bgExportEnabled;
        if (bgExportEnabled) {
            btnBgExportToggle.classList.add("bg-export-toggle--on");
            btnBgExportToggle.title = "Background INCLUDED in export — click to disable";
            showStatus("Background will be INCLUDED in exports!");
        } else {
            btnBgExportToggle.classList.remove("bg-export-toggle--on");
            btnBgExportToggle.title = "Include background in export for ComfyUI";
            showStatus("Background is now only a visual guide.");
        }
        markSceneDirty();
    });
}

if (btnBgRemove) {
    btnBgRemove.addEventListener("click", () => {
        scene.background = SCENE_BG_SOLID;
        currentBgBase64 = ""; // Clear the background reference
        if (currentBgAsset) portableAssets.delete(currentBgAsset.id);
        currentBgAsset = null;
        syncBgWithBackend(); // Synchronize the removal (sends an empty string)
        markSceneDirty();
        
        if (btnBgLoad)          btnBgLoad.style.opacity          = "";
        if (btnBgRemove)        btnBgRemove.style.display        = "none";
        if (btnBgExportToggle)  btnBgExportToggle.style.display  = "none";
        // Reset the toggle when removing the background
        bgExportEnabled = false;
        btnBgExportToggle.classList.remove("bg-export-toggle--on");
        showStatus("Background removed.");
    });
}

// ============================================================
// CAMERA DISTANCE HUD
// ============================================================
const hudDistVal = document.getElementById("hud-dist-val");
const hudFill    = document.getElementById("hud-fill");
const HUD_MAX_DIST = 30; // Three.js units (scene meters)

function updateHUD() {
    if (!hudDistVal || !hudFill) return;
    const dist = camera.position.distanceTo(controls.target);
    hudDistVal.textContent = dist.toFixed(2);
    const pct = Math.min((dist / HUD_MAX_DIST) * 100, 100);
    hudFill.style.width = pct + "%";

    // Bar color: green → amber → red with distance
    hudFill.dataset.level = pct < 40 ? "near" : (pct < 75 ? "mid" : "far");
}

// ============================================================
// ANIMATION LOOP
// ============================================================
function animate() {
    requestAnimationFrame(animate);
    if (document.hidden) return;
    controls.update();
    updateHUD();
    renderer.render(scene, camera);
}
animate();
console.log("3D Poser initialized");
