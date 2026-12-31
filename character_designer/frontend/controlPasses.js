// Browser-side aligned control-pass renderer for Character Designer.
// Produces exact camera-aligned control planes from scene state; no pose
// detector or external inference service is involved.
(function () {
    const OPENPOSE_NAMES = [
        "nose", "neck", "right_shoulder", "right_elbow", "right_wrist",
        "left_shoulder", "left_elbow", "left_wrist", "right_hip", "right_knee", "right_ankle",
        "left_hip", "left_knee", "left_ankle", "right_eye", "left_eye", "right_ear", "left_ear"
    ];
    const OPENPOSE_LIMBS = [
        [1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8],
        [8, 9], [9, 10], [1, 11], [11, 12], [12, 13], [1, 0],
        [0, 14], [14, 16], [0, 15], [15, 17]
    ];
    const OPENPOSE_COLORS = [
        [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0],
        [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85],
        [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255],
        [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255],
        [255, 0, 170], [255, 0, 85]
    ];
    const HAND_COLORS = [
        [255, 80, 80], [255, 160, 60], [255, 230, 60], [80, 220, 90], [60, 160, 255]
    ];

    function rgb(color, scale = 1) {
        return `rgb(${Math.round(color[0] * scale)},${Math.round(color[1] * scale)},${Math.round(color[2] * scale)})`;
    }

    function flattenKeypoints(points) {
        const flat = [];
        points.forEach((point) => {
            if (point && Number.isFinite(point[0]) && Number.isFinite(point[1])) flat.push(point[0], point[1], 1);
            else flat.push(0, 0, 0);
        });
        return flat;
    }

    function projectPoint(world, camera, width, height) {
        const ndc = world.clone().project(camera);
        if (![ndc.x, ndc.y, ndc.z].every(Number.isFinite) || ndc.z < -1 || ndc.z > 1) return null;
        return [(ndc.x + 1) * width / 2, (1 - ndc.y) * height / 2];
    }

    function normalizedBoneName(name) {
        return String(name || "").toLowerCase().replace(/^mixamorig\d*:/, "").replace(/[\s_:\-.]/g, "");
    }

    function collectBones(root) {
        const bones = [];
        root.updateWorldMatrix(true, true);
        root.traverse((child) => {
            if (child.isBone) bones.push(child);
        });
        const byNorm = new Map();
        bones.forEach((bone) => {
            const key = normalizedBoneName(bone.name);
            if (!byNorm.has(key)) byNorm.set(key, bone);
        });
        return { bones, byNorm };
    }

    function findBone(rig, names) {
        for (const name of names) {
            const bone = rig.byNorm.get(normalizedBoneName(name));
            if (bone) return bone;
        }
        for (const name of names) {
            const wanted = normalizedBoneName(name);
            for (const [key, bone] of rig.byNorm) {
                if (key.endsWith(wanted)) return bone;
            }
        }
        return null;
    }

    function boneWorld(bone) {
        return bone ? bone.getWorldPosition(new THREE.Vector3()) : null;
    }

    function midpoint(a, b) {
        return a && b ? a.clone().add(b).multiplyScalar(0.5) : null;
    }

    function extrapolateJoint(a, b, amount = 0.75) {
        if (!a || !b) return b ? b.clone() : null;
        return b.clone().add(b.clone().sub(a).multiplyScalar(amount));
    }

    function faceApproximation(head, neck, hips, leftShoulder, rightShoulder) {
        if (!head) return {};
        const up = neck && hips ? neck.clone().sub(hips) : new THREE.Vector3(0, 1, 0);
        if (up.lengthSq() < 1e-8) up.set(0, 1, 0);
        up.normalize();
        let lateral = leftShoulder && rightShoulder ? rightShoulder.clone().sub(leftShoulder) : new THREE.Vector3(1, 0, 0);
        if (lateral.lengthSq() < 1e-8) lateral.set(1, 0, 0);
        lateral.normalize();
        let forward = new THREE.Vector3().crossVectors(up, lateral);
        if (forward.lengthSq() < 1e-8) forward.set(0, 0, 1);
        forward.normalize();
        const headSize = neck ? Math.max(head.distanceTo(neck), 0.08) : 0.16;
        const nose = head.clone().addScaledVector(forward, headSize * 0.55);
        const eyeBase = head.clone().addScaledVector(forward, headSize * 0.42).addScaledVector(up, headSize * 0.12);
        return {
            nose,
            right_eye: eyeBase.clone().addScaledVector(lateral, headSize * 0.20),
            left_eye: eyeBase.clone().addScaledVector(lateral, -headSize * 0.20),
            right_ear: head.clone().addScaledVector(lateral, headSize * 0.48).addScaledVector(up, headSize * 0.02),
            left_ear: head.clone().addScaledVector(lateral, -headSize * 0.48).addScaledVector(up, headSize * 0.02)
        };
    }

    function handPoints(rig, side) {
        const prefix = side === "left" ? "left" : "right";
        const shortSide = side === "left" ? "l" : "r";
        const wrist = boneWorld(findBone(rig, [`hand_${shortSide}`, `${prefix}hand`, `${prefix}wrist`]));
        if (!wrist) return null;
        const fingers = [
            ["thumb", ["thumb1", "thumb2", "thumb3"], ["thumb_01", "thumb_02", "thumb_03"]],
            ["index", ["index1", "index2", "index3"], ["index_01", "index_02", "index_03"]],
            ["middle", ["middle1", "middle2", "middle3"], ["middle_01", "middle_02", "middle_03"]],
            ["ring", ["ring1", "ring2", "ring3"], ["ring_01", "ring_02", "ring_03"]],
            ["pinky", ["pinky1", "pinky2", "pinky3"], ["pinky_01", "pinky_02", "pinky_03"]]
        ];
        const points = [wrist];
        let complete = true;
        fingers.forEach(([, joints, mhJoints]) => {
            const positions = joints.map((joint, idx) => boneWorld(findBone(rig, [
                `${prefix}hand${joint}`,
                `${prefix}hand${joint.replace(/\d$/, "")}${joint.slice(-1)}`,
                `${prefix}${joint}`,
                `${joint}_${shortSide}`,
                `${mhJoints[idx]}_${shortSide}`
            ])));
            if (positions.some((point) => !point)) complete = false;
            const base = positions[0] || wrist;
            positions.forEach((point) => points.push(point || base));
            const tip = positions[1] && positions[2] ? extrapolateJoint(positions[1], positions[2]) : positions[2];
            points.push(tip || positions[2] || base);
        });
        return complete ? points.slice(0, 21) : null;
    }

    function personKeypoints(item, camera, width, height) {
        const rig = collectBones(item.root);
        if (!rig.bones.length) return null;
        const pick = (names) => boneWorld(findBone(rig, names));
        const hips = pick(["hips", "pelvis"]);
        const neckBone = pick(["neck", "neck_01", "neck01"]);
        const head = pick(["head"]);
        const leftShoulder = pick(["shoulder_l", "leftshoulder", "leftarmshoulder", "upperarm_l", "leftarm", "l_uparm"]);
        const rightShoulder = pick(["shoulder_r", "rightshoulder", "rightarmshoulder", "upperarm_r", "rightarm", "r_uparm"]);
        const leftElbow = pick(["forearm_l", "leftforearm", "leftelbow", "lowerarm_l", "l_lowarm"]);
        const rightElbow = pick(["forearm_r", "rightforearm", "rightelbow", "lowerarm_r", "r_lowarm"]);
        const leftWrist = pick(["hand_l", "lefthand", "leftwrist", "l_wrist"]);
        const rightWrist = pick(["hand_r", "righthand", "rightwrist", "r_wrist"]);
        const leftHip = pick(["thigh_l", "leftupleg", "lefthip", "l_upleg"]);
        const rightHip = pick(["thigh_r", "rightupleg", "righthip", "r_upleg"]);
        const leftKnee = pick(["shin_l", "leftleg", "leftknee", "calf_l", "l_lowleg"]);
        const rightKnee = pick(["shin_r", "rightleg", "rightknee", "calf_r", "r_lowleg"]);
        const leftAnkle = pick(["foot_l", "leftfoot", "leftankle", "l_foot"]);
        const rightAnkle = pick(["foot_r", "rightfoot", "rightankle", "r_foot"]);
        if (!leftShoulder || !rightShoulder || !leftHip || !rightHip) return null;
        const face = faceApproximation(head, neckBone, hips, leftShoulder, rightShoulder);
        const worldPoints = {
            nose: face.nose || head,
            neck: midpoint(leftShoulder, rightShoulder) || neckBone,
            right_shoulder: rightShoulder,
            right_elbow: rightElbow,
            right_wrist: rightWrist,
            left_shoulder: leftShoulder,
            left_elbow: leftElbow,
            left_wrist: leftWrist,
            right_hip: rightHip,
            right_knee: rightKnee,
            right_ankle: rightAnkle,
            left_hip: leftHip,
            left_knee: leftKnee,
            left_ankle: leftAnkle,
            right_eye: face.right_eye,
            left_eye: face.left_eye,
            right_ear: face.right_ear,
            left_ear: face.left_ear
        };
        const points = OPENPOSE_NAMES.map((name) => {
            const point = worldPoints[name];
            return point ? projectPoint(point, camera, width, height) : null;
        });
        const leftHandWorld = handPoints(rig, "left");
        const rightHandWorld = handPoints(rig, "right");
        const projectList = (list) => list ? list.map((point) => point ? projectPoint(point, camera, width, height) : null) : null;
        const leftHandProjected = projectList(leftHandWorld);
        const rightHandProjected = projectList(rightHandWorld);
        return {
            object_name: item.name,
            object_id: item.id,
            pose_keypoints_2d: flattenKeypoints(points),
            face_keypoints_2d: null,
            hand_left_keypoints_2d: leftHandProjected ? flattenKeypoints(leftHandProjected) : null,
            hand_right_keypoints_2d: rightHandProjected ? flattenKeypoints(rightHandProjected) : null
        };
    }

    function triples(flat) {
        const points = [];
        for (let i = 0; i + 2 < flat.length; i += 3) points.push(flat[i + 2] >= 1 ? [flat[i], flat[i + 1]] : null);
        return points;
    }

    function drawEllipseLimb(ctx, a, b, radius, color) {
        const dx = b[0] - a[0];
        const dy = b[1] - a[1];
        const length = Math.hypot(dx, dy);
        if (length < 1) return;
        ctx.beginPath();
        ctx.ellipse((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, length / 2, radius, Math.atan2(dy, dx), 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
    }

    function drawOpenPose(keypointFrame, width, height) {
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "black";
        ctx.fillRect(0, 0, width, height);
        const limbRadius = Math.max(1, Math.round(4 * Math.min(width, height) / 512));
        const jointRadius = limbRadius;
        (keypointFrame.people || []).forEach((person) => {
            const points = triples(person.pose_keypoints_2d || []);
            OPENPOSE_LIMBS.forEach(([start, end], index) => {
                const a = points[start];
                const b = points[end];
                if (a && b) drawEllipseLimb(ctx, a, b, limbRadius, rgb(OPENPOSE_COLORS[index], 0.6));
            });
            points.forEach((point, index) => {
                if (!point) return;
                ctx.beginPath();
                ctx.arc(point[0], point[1], jointRadius, 0, Math.PI * 2);
                ctx.fillStyle = rgb(OPENPOSE_COLORS[index] || [255, 255, 255]);
                ctx.fill();
            });
            [["hand_left_keypoints_2d", -1], ["hand_right_keypoints_2d", 1]].forEach(([key]) => {
                const hand = triples(person[key] || []);
                if (!hand.length) return;
                const fingerStarts = [1, 5, 9, 13, 17];
                fingerStarts.forEach((start, fingerIndex) => {
                    const color = rgb(HAND_COLORS[fingerIndex] || [255, 255, 255], 0.8);
                    for (let i = start; i < start + 3; i++) {
                        if (hand[i] && hand[i + 1]) drawEllipseLimb(ctx, hand[i], hand[i + 1], Math.max(1, limbRadius - 1), color);
                    }
                    if (hand[0] && hand[start]) drawEllipseLimb(ctx, hand[0], hand[start], Math.max(1, limbRadius - 1), color);
                });
            });
        });
        return canvas.toDataURL("image/png");
    }

    function colorForIndex(index) {
        const hue = (index * 137.508) % 360;
        const color = new THREE.Color();
        color.setHSL(hue / 360, 0.82, 0.56);
        return `#${color.getHexString()}`;
    }

    function computeDepthRange(registry, camera) {
        camera.updateMatrixWorld(true);
        let near = Infinity;
        let far = -Infinity;
        const viewMatrix = camera.matrixWorldInverse;
        const vertex = new THREE.Vector3();
        registry.forEach((item) => {
            if (!item.root || item.root.visible === false) return;
            item.root.updateWorldMatrix(true, true);
            item.root.traverse((mesh) => {
                if (!mesh.isMesh || mesh.visible === false || !mesh.geometry?.attributes?.position) return;
                const position = mesh.geometry.attributes.position;
                const stride = Math.max(1, Math.floor(position.count / 1500));
                for (let index = 0; index < position.count; index += stride) {
                    if (mesh.isSkinnedMesh && typeof mesh.boneTransform === "function") {
                        mesh.boneTransform(index, vertex);
                    } else {
                        vertex.fromBufferAttribute(position, index);
                    }
                    vertex.applyMatrix4(mesh.matrixWorld).applyMatrix4(viewMatrix);
                    const depth = -vertex.z;
                    if (!Number.isFinite(depth)) continue;
                    near = Math.min(near, depth);
                    far = Math.max(far, depth);
                }
            });
        });
        if (!Number.isFinite(near) || !Number.isFinite(far) || far <= near) return { near: camera.near, far: Math.max(camera.far, camera.near + 1), approximate: true, method: "camera_clip_fallback" };
        const pad = Math.max(0.02, (far - near) * 0.05);
        near = Math.max(0.05, near - pad);
        far = Math.max(near + 0.02, far + pad);
        return { near, far, approximate: true, method: "skinned_mesh_vertex_bounds", space: "view", normalized: "camera_near_far" };
    }

    function makeAnimaShadedMaterial() {
        const material = new THREE.MeshPhongMaterial({
            color: 0xd9b77f,
            specular: 0x666666,
            shininess: 34
        });
        material.skinning = true;
        return material;
    }

    function makeLabelMaterial(label) {
        const material = new THREE.ShaderMaterial({
            uniforms: { labelColor: { value: new THREE.Color(label / 255, 0, 0) } },
            vertexShader: `
                #include <common>
                #include <skinning_pars_vertex>
                void main() {
                    #include <skinbase_vertex>
                    #include <begin_vertex>
                    #include <skinning_vertex>
                    #include <project_vertex>
                }`,
            fragmentShader: `
                uniform vec3 labelColor;
                void main() { gl_FragColor = vec4(labelColor, 1.0); }`
        });
        material.skinning = true;
        return material;
    }

    function makeLinearDepthMaterial(near, far) {
        const material = new THREE.ShaderMaterial({
            uniforms: {
                depthNear: { value: near },
                depthFar: { value: far }
            },
            vertexShader: `
                #include <common>
                #include <skinning_pars_vertex>
                varying float vViewZ;
                void main() {
                    #include <skinbase_vertex>
                    #include <begin_vertex>
                    #include <skinning_vertex>
                    #include <project_vertex>
                    vViewZ = -mvPosition.z;
                }`,
            fragmentShader: `
                uniform float depthNear;
                uniform float depthFar;
                varying float vViewZ;
                void main() {
                    float depth = clamp((vViewZ - depthNear) / max(depthFar - depthNear, 0.0001), 0.0, 1.0);
                    float intensity = 1.0 - depth;
                    gl_FragColor = vec4(vec3(intensity), 1.0);
                }`
        });
        material.skinning = true;
        return material;
    }

    function encodeRenderTarget(renderer, target, width, height) {
        const pixels = new Uint8Array(width * height * 4);
        renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        const image = ctx.createImageData(width, height);
        for (let y = 0; y < height; y++) {
            const source = y * width * 4;
            const targetY = (height - 1 - y) * width * 4;
            image.data.set(pixels.subarray(source, source + width * 4), targetY);
        }
        ctx.putImageData(image, 0, 0);
        return canvas.toDataURL("image/png");
    }

    function hideControlExcludedObjects(scene) {
        const hidden = [];
        scene.traverse((object) => {
            if (!object.visible) return;
            if (object.userData?.characterDesignerEnvironment || object.isGridHelper || object.name === "__SkeletonRigOverlay__") {
                hidden.push(object);
                object.visible = false;
            }
        });
        return hidden;
    }

    function captureLabelPass(renderer, scene, camera, registry, width, height) {
        if (registry.length > 254) throw new Error("Character Designer control passes support at most 254 objects.");
        const replacements = [];
        const materials = [];
        const objects = registry.map((item, index) => ({
            index,
            label: index + 1,
            id: item.id,
            name: item.name,
            root_name: item.root.name || item.name,
            asset_id: item.assetId || null,
            color: colorForIndex(index)
        }));
        registry.forEach((item, index) => {
            const material = makeLabelMaterial(index + 1);
            materials.push(material);
            item.root.traverse((child) => {
                if (!child.isMesh) return;
                replacements.push([child, child.material]);
                child.material = material;
            });
        });
        const target = new THREE.WebGLRenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            format: THREE.RGBAFormat,
            depthBuffer: true,
            stencilBuffer: false
        });
        const oldTarget = renderer.getRenderTarget ? renderer.getRenderTarget() : null;
        try {
            renderer.setRenderTarget(target);
            renderer.clear();
            renderer.render(scene, camera);
            const dataUrl = encodeRenderTarget(renderer, target, width, height);
            return { dataUrl, objects };
        } finally {
            renderer.setRenderTarget(oldTarget);
            replacements.forEach(([mesh, material]) => { mesh.material = material; });
            materials.forEach((material) => material.dispose());
            target.dispose();
        }
    }

    function captureControlPack(options) {
        const { scene, camera, renderer, registry, width, height } = options;
        const hidden = hideControlExcludedObjects(scene);
        const oldBackground = scene.background;
        const oldOverride = scene.overrideMaterial;
        const oldEncoding = renderer.outputEncoding;
        const oldShadows = renderer.shadowMap.enabled;
        const drawCapture = () => {
            try {
                scene.background = new THREE.Color(0x000000);
                renderer.shadowMap.enabled = false;
                renderer.outputEncoding = THREE.LinearEncoding;

                const shadedLights = new THREE.Group();
                shadedLights.name = "__Character DesignerShadedControlLights__";
                const shadedAmbient = new THREE.AmbientLight(0xffffff, 0.72);
                const shadedKey = new THREE.DirectionalLight(0xffffff, 1.35);
                shadedKey.position.set(-2.5, 4.0, 3.0);
                const shadedFill = new THREE.DirectionalLight(0xffffff, 0.55);
                shadedFill.position.set(2.0, 1.5, 4.0);
                shadedLights.add(shadedAmbient, shadedKey, shadedFill);
                const savedLightVisibility = [];
                scene.traverse((obj) => {
                    if (obj.isLight) {
                        savedLightVisibility.push([obj, obj.visible]);
                        obj.visible = false;
                    }
                });
                scene.add(shadedLights);
                scene.overrideMaterial = makeAnimaShadedMaterial();
                try {
                    renderer.render(scene, camera);
                } finally {
                    scene.overrideMaterial.dispose();
                    scene.overrideMaterial = null;
                    scene.remove(shadedLights);
                    savedLightVisibility.forEach(([obj, vis]) => { obj.visible = vis; });
                }
                const shaded = renderer.domElement.toDataURL("image/png");

                const visibleRegistry = registry.filter((item) => item.root && item.root.visible !== false);
                const range = computeDepthRange(visibleRegistry, camera);
                scene.overrideMaterial = makeLinearDepthMaterial(range.near, range.far);
                renderer.render(scene, camera);
                const depth = renderer.domElement.toDataURL("image/png");
                scene.overrideMaterial.dispose();
                scene.overrideMaterial = null;

                scene.overrideMaterial = new THREE.MeshNormalMaterial();
                scene.overrideMaterial.skinning = true;
                renderer.render(scene, camera);
                const normal = renderer.domElement.toDataURL("image/png");
                scene.overrideMaterial.dispose();
                scene.overrideMaterial = null;

                const labelPass = captureLabelPass(renderer, scene, camera, visibleRegistry, width, height);
                const people = visibleRegistry.map((item) => personKeypoints(item, camera, width, height)).filter(Boolean);
                const keypoints = {
                    version: "character-designer-openpose/v1",
                    canvas_width: width,
                    canvas_height: height,
                    people
                };
                const openpose = drawOpenPose(keypoints, width, height);
                return {
                    schema: "character-designer-control-pack/v1",
                    revision: new Date().toISOString(),
                    width,
                    height,
                    passes: {
                        shaded_mesh: shaded,
                        openpose,
                        depth,
                        normal,
                        label_id: labelPass.dataUrl
                    },
                    objects: labelPass.objects,
                    keypoints,
                    depth_range: {
                        near: +range.near.toFixed(4),
                        far: +range.far.toFixed(4),
                        space: range.space,
                        normalized: range.normalized,
                        approximate: range.approximate,
                        method: range.method
                    }
                };
            } finally {
                scene.background = oldBackground;
                scene.overrideMaterial = oldOverride;
                renderer.outputEncoding = oldEncoding;
                renderer.shadowMap.enabled = oldShadows;
                hidden.forEach((object) => { object.visible = true; });
            }
        };
        const lensPostprocessWasEnabled = window.LensCamera && typeof window.LensCamera.suspendPostprocess === "function"
            ? window.LensCamera.suspendPostprocess()
            : false;
        try {
            if (window.SkeletonRig && typeof window.SkeletonRig.withoutHelpers === "function") {
                return window.SkeletonRig.withoutHelpers(drawCapture);
            }
            return drawCapture();
        } finally {
            if (window.LensCamera && typeof window.LensCamera.restorePostprocess === "function") {
                window.LensCamera.restorePostprocess(lensPostprocessWasEnabled);
            }
        }
    }

    window.CharacterDesignerControlPasses = { capture: captureControlPack };
})();
