// ============================================================
// SKELETON RIG v3 — Detection, Visualization, and Pose Control
// Modular extension for Character Designer
// ============================================================

(function () {
    "use strict";

    // ============================================================
    // MODULE STATE
    // ============================================================
    var skeletonBones = [];
    var selectedBone = null;
    var jointHelpers = [];
    var boneLines = [];
    var skeletonGroup = null;
    var transformCtrl = null;
    var isSkeletonActive = false;
    var currentModel = null;
    var scannedModels = new WeakSet();
    var isSkelVisualEnabled = true;
    var currentMode = "rotate";      // "rotate", "translate", "scale"
    var isDraggingGizmo = false;
    var skinnedMeshes = [];          // SkinnedMesh objects found in the model
    var originalTransforms = {};     // Original bone pose {boneName: {pos, rot, scl}}
    var originalTransformsByModel = new Map(); // Stable rest poses keyed by model root uuid
    var isIKEnabled = false;         // Inverse kinematics state
    var jointToBoneMap = new Map();
    var skeletonRaycaster = new THREE.Raycaster();
    var skeletonMouse = new THREE.Vector2();
    var jointSelectionDown = null;

    var selectedBoneB = null;          // Second selected bone (for pair linking)
    var selectedBonesGroup = [];       // Array of ALL currently selected bones (multi-selection)
    var isBoneLinkEnabled = false;       // Synchronize A→B transformations
    var isMirrorEnabled   = false;       // Mirror A→B
    var mirrorAxis        = "YZ";        // Axes negated in mirror mode (Blender L/R default)
    var uniformScale      = false;       // Uniform scale X=Y=Z
    var BONE_B_COLOR      = 0xa78bfa;    // Purple for bone B

    var currentModelName = "default";
    var savedPairs = {};             // {modelName: [{a, b}, ...]}
    var topZIndex = 100;

    // ============================================================
    // IK STATE
    // ============================================================
    var ikSolver      = null;        // THREE.CCDIKSolver instance
    var ikChains      = [];          // Array of detected IK chains
    var ikTargets     = [];          // Visual spheres dragged by the user
    var ikTargetGroup = null;        // Three.js Group containing the targets
    var ikDragTarget  = null;        // Target currently being dragged
    var ikDragPlane   = new THREE.Plane();
    var ikDragOffset  = new THREE.Vector3();
    var ikDragMouse   = new THREE.Vector2();

    var COLORS = {
        joint: 0xff8c00,
        jointSelected: 0x00ff88,
        bone: 0x00e5ff,
        ikTarget: 0x00cfff
    };

    // ============================================================
    // MODULE 1 — SKELETON DETECTION
    // ============================================================

    function detectSkeleton(object3D) {
        var bones = [];
        var meshes = [];

        object3D.traverse(function (child) {
            if (child.isBone) {
                bones.push(child);
            }
            if (child.isSkinnedMesh) {
                meshes.push(child);
            }
        });

        skinnedMeshes = meshes;

        if (bones.length > 0) {
            console.log("[SkeletonRig] " + bones.length + " bones, " + meshes.length + " skinned meshes detected.");
        }
        return bones;
    }

    /**
     * Save the original pose (bind pose) of every bone so it can be reset later.
     * Also save boneInverse to ensure the skinning rest pose is correct.
     */
    function saveOriginalTransforms(bones, modelRoot) {
        var cacheKey = modelRoot && modelRoot.uuid ? modelRoot.uuid : currentModelName;
        var cached = originalTransformsByModel.get(cacheKey);
        if (cached) {
            originalTransforms = cached;
        } else {
            originalTransforms = {};
            bones.forEach(function (bone) {
                originalTransforms[bone.uuid] = {
                    px: bone.position.x, py: bone.position.y, pz: bone.position.z,
                    rx: bone.rotation.x, ry: bone.rotation.y, rz: bone.rotation.z,
                    order: bone.rotation.order || "XYZ",
                    sx: bone.scale.x,    sy: bone.scale.y,    sz: bone.scale.z
                };
            });
            originalTransformsByModel.set(cacheKey, originalTransforms);
        }
        
        // GLB inverse-bind matrices are authoritative; only refresh GPU matrices.
        skinnedMeshes.forEach(function (mesh) {
            if (mesh.skeleton) mesh.skeleton.update();
        });
    }

    function originalTransformMatrix(orig) {
        var order = orig.order || "XYZ";
        var quaternion = new THREE.Quaternion().setFromEuler(new THREE.Euler(orig.rx, orig.ry, orig.rz, order));
        return new THREE.Matrix4().compose(
            new THREE.Vector3(orig.px, orig.py, orig.pz),
            quaternion,
            new THREE.Vector3(orig.sx, orig.sy, orig.sz)
        );
    }

    function convertCachedRootRestTransform(rootBone, oldParent, newParent) {
        var orig = originalTransforms[rootBone.uuid];
        if (!orig || !oldParent || !newParent) return;
        oldParent.updateMatrixWorld(true);
        newParent.updateMatrixWorld(true);
        var restWorld = new THREE.Matrix4().multiplyMatrices(oldParent.matrixWorld, originalTransformMatrix(orig));
        var converted = new THREE.Matrix4().multiplyMatrices(newParent.matrixWorld.clone().invert(), restWorld);
        var position = new THREE.Vector3();
        var quaternion = new THREE.Quaternion();
        var scale = new THREE.Vector3();
        converted.decompose(position, quaternion, scale);
        var order = orig.order || "XYZ";
        var euler = new THREE.Euler().setFromQuaternion(quaternion, order);
        originalTransforms[rootBone.uuid] = {
            px: position.x, py: position.y, pz: position.z,
            rx: euler.x, ry: euler.y, rz: euler.z,
            order: order,
            sx: scale.x, sy: scale.y, sz: scale.z
        };
    }

    // ============================================================
    // MODULE 2 — SKELETON VISUALIZATION
    // ============================================================

    function calculateJointRadius(object3D) {
        var box = new THREE.Box3().setFromObject(object3D);
        var size = box.getSize(new THREE.Vector3());
        var maxDim = Math.max(size.x, size.y, size.z);
        return Math.max(0.015, Math.min(0.08, maxDim * 0.015));
    }

    function createSkeletonVisualization(bones, object3D) {
        skeletonGroup = new THREE.Group();
        skeletonGroup.name = "__SkeletonRigOverlay__";
        skeletonGroup.renderOrder = 999;

        var jointRadius = calculateJointRadius(object3D);
        var jointGeometry = new THREE.SphereGeometry(jointRadius, 12, 12);
        var jointMaterial = new THREE.MeshBasicMaterial({
            color: COLORS.joint, transparent: true, opacity: 0.85, depthTest: false
        });

        bones.forEach(function (bone) {
            var sphere = new THREE.Mesh(jointGeometry.clone(), jointMaterial.clone());
            sphere.name = "__joint_" + bone.name;
            sphere.userData.isSkelJoint = true;
            sphere.userData.boneName = bone.name;

            var worldPos = new THREE.Vector3();
            bone.getWorldPosition(worldPos);
            sphere.position.copy(worldPos);

            skeletonGroup.add(sphere);
            jointHelpers.push(sphere);
            jointToBoneMap.set(sphere, bone);
        });

        var lineMaterial = new THREE.LineBasicMaterial({
            color: COLORS.bone, transparent: true, opacity: 0.6, depthTest: false
        });

        bones.forEach(function (bone) {
            if (bone.parent && bone.parent.isBone) {
                var geometry = new THREE.BufferGeometry();
                var positions = new Float32Array(6);
                geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
                var line = new THREE.Line(geometry, lineMaterial.clone());
                line.userData.childBone = bone;
                line.userData.parentBone = bone.parent;
                line.frustumCulled = false;
                skeletonGroup.add(line);
                boneLines.push(line);
            }
        });

        skeletonGroup.visible = isSkelVisualEnabled;
        scene.add(skeletonGroup);
        isSkeletonActive = true;

        showSkeletonBadge(bones.length);
        createBoneControlPanel();
    }

    function clearSkeletonVisualization() {
        disposeIK();
        if (transformCtrl) transformCtrl.detach();
        if (skeletonGroup) {
            scene.remove(skeletonGroup);
            skeletonGroup.traverse(function (child) {
                if (child.geometry) child.geometry.dispose();
                if (child.material) child.material.dispose();
            });
            skeletonGroup = null;
        }
        jointHelpers = [];
        boneLines = [];
        jointToBoneMap.clear();
        selectedBone       = null;
        selectedBoneB      = null;
        selectedBonesGroup = [];
        skeletonBones      = [];
        currentModel       = null;
        currentModelName   = "default";
        isBoneLinkEnabled  = false;
        isMirrorEnabled    = false;
        uniformScale       = false;
        isSkeletonActive   = false;
        isIKEnabled        = false;
        skinnedMeshes      = [];
        originalTransforms = {};

        hideSkeletonBadge();
        hideBoneLabel();
        hideBoneControlPanel();
    }

    var skelWorldPos = new THREE.Vector3();
    var skelParentPos = new THREE.Vector3();

    function updateSkeletonVisualization() {
        if (!isSkeletonActive || !skeletonGroup || document.hidden) return;

        var worldPos = skelWorldPos;
        var parentPos = skelParentPos;

        // Update helper (sphere) positions to follow the bones
        jointHelpers.forEach(function (sphere) {
            var bone = jointToBoneMap.get(sphere);
            if (bone) {
                bone.getWorldPosition(worldPos);
                sphere.position.copy(worldPos);
            }
        });

        // Update the connection lines between bones
        boneLines.forEach(function (line) {
            var childBone = line.userData.childBone;
            var parentBone = line.userData.parentBone;
            if (childBone && parentBone) {
                childBone.getWorldPosition(worldPos);
                parentBone.getWorldPosition(parentPos);
                var p = line.geometry.attributes.position.array;
                if (p[0] !== parentPos.x || p[1] !== parentPos.y || p[2] !== parentPos.z ||
                    p[3] !== worldPos.x || p[4] !== worldPos.y || p[5] !== worldPos.z) {
                    p[0] = parentPos.x; p[1] = parentPos.y; p[2] = parentPos.z;
                    p[3] = worldPos.x;  p[4] = worldPos.y;  p[5] = worldPos.z;
                    line.geometry.attributes.position.needsUpdate = true;
                }
            }
        });

        // Sync sliders if a bone is selected and the gizmo is being dragged
        if (selectedBone && isDraggingGizmo) {
            updateSlidersFromBone();
        }

        // Synchronize the visual positions of IK targets
        syncIKTargets();

        // Mesh deformation: update the skeleton in the render loop
        // This ensures the GPU receives updated boneMatrices every frame
        forceSkeletonUpdate();
    }

    // ============================================================
    // MODULE — MESH UPDATE (SKINNED MESH)
    // ============================================================

    /**
     * Make the real mesh deformation happen.
     * Must be called in the animation loop and whenever a bone changes.
     * The correct order is:
     *   1. updateMatrixWorld on the skeleton root
     *   2. skeleton.update()  → recompute bone matrices for the GPU
     */
    function forceSkeletonUpdate() {
        skinnedMeshes.forEach(function (mesh) {
            if (!mesh.skeleton) return;
            
            // 1. Propagate world matrices through the mesh scene graph
            //    This ensures parent-bone rotations reach child bones.
            if (mesh.parent) {
                mesh.parent.updateMatrixWorld(true);
            } else {
                mesh.updateMatrixWorld(true);
            }
 
            // 2. Update the boneMatrices sent to the skinning shader
            mesh.skeleton.update();
        });
    }

    /**
     * Called after any manual slider/gizmo/reset change.
     * Propagate transformations through the bone hierarchy and deform the mesh.
     */
    function propagateBoneChange() {
        if (selectedBone) {
            // Propagate downward from the changed bone
            selectedBone.updateMatrixWorld(true);
            
            // Also apply to bone B when Link or Mirror is active
            if (isBoneLinkEnabled && selectedBoneB) {
                selectedBoneB.updateMatrixWorld(true);
            }
        }
        
        // Update all SkinnedMesh objects (mesh deformation)
        forceSkeletonUpdate();
        if (typeof window.CharacterDesignerSceneChanged === "function") {
            window.CharacterDesignerSceneChanged();
        }
    }

    /**
     * Automatic skinning algorithm (auto-rig).
     * Bind a static mesh to a skeleton based on vertex proximity to bone segments.
     */
    function bindStaticMeshToSkeleton(mesh, bones) {
        if (!mesh || !bones || bones.length === 0) return;
        if (mesh.isSkinnedMesh) {
            console.warn("[SkeletonRig] Object is already a SkinnedMesh.");
            return;
        }

        console.log("[SkeletonRig] Starting auto-rig for: " + mesh.name);

        // Ensure the geometry is BufferGeometry
        var geometry = mesh.geometry;
        if (!geometry.isBufferGeometry) {
            console.error("[SkeletonRig] Only BufferGeometry is supported.");
            return;
        }

        var position = geometry.attributes.position;
        var vertexCount = position.count;
        var skinIndices = new Uint16Array(vertexCount * 4);
        var skinWeights = new Float32Array(vertexCount * 4);

        var v = new THREE.Vector3();
        var boneStart = new THREE.Vector3();
        var boneEnd = new THREE.Vector3();
        var line = new THREE.Line3();
        var closestPoint = new THREE.Vector3();

        // 1. Map bones to indices
        var boneToIndex = new Map();
        bones.forEach((b, idx) => boneToIndex.set(b, idx));

        // 2. Precompute bone segments in mesh local space
        var invMeshWorld = mesh.matrixWorld.clone().invert();
        var segments = bones.map(function(bone) {
            bone.getWorldPosition(boneStart);
            // If it has a child, the segment extends to the first child bone; otherwise it is a point.
            var childBone = bone.children.find(c => c.isBone);
            if (childBone) {
                childBone.getWorldPosition(boneEnd);
            } else {
                // If it is a tip, create a small segment in the parent direction
                boneEnd.copy(boneStart).add(new THREE.Vector3(0, 0.05, 0)); 
            }
            
            return {
                index: boneToIndex.get(bone),
                line: new THREE.Line3(boneStart.applyMatrix4(invMeshWorld), boneEnd.applyMatrix4(invMeshWorld))
            };
        });

        // 3. Process vertices (proximity)
        for (var i = 0; i < vertexCount; i++) {
            v.fromBufferAttribute(position, i);
            
            var minDist = Infinity;
            var bestBoneIdx = 0;

            for (var s = 0; s < segments.length; s++) {
                var seg = segments[s];
                seg.line.closestPointToPoint(v, true, closestPoint);
                var d = v.distanceToSquared(closestPoint);
                if (d < minDist) {
                    minDist = d;
                    bestBoneIdx = seg.index;
                }
            }

            // Assign 100% influence to the nearest bone (rigid skinning)
            // We may smooth across the four nearest bones in the future
            var idx4 = i * 4;
            skinIndices[idx4] = bestBoneIdx;
            skinWeights[idx4] = 1.0;
        }

        // 4. Apply attributes
        geometry.setAttribute('skinIndex', new THREE.BufferAttribute(skinIndices, 4));
        geometry.setAttribute('skinWeight', new THREE.BufferAttribute(skinWeights, 4));

        // 5. Create SkinnedMesh
        var skinnedMesh = new THREE.SkinnedMesh(geometry, mesh.material);
        skinnedMesh.name = mesh.name + "_Rigged";
        skinnedMesh.position.copy(mesh.position);
        skinnedMesh.quaternion.copy(mesh.quaternion);
        skinnedMesh.scale.copy(mesh.scale);
        
        var skeleton = new THREE.Skeleton(bones);
        var rootBone = bones[0];
        while (rootBone && rootBone.parent && rootBone.parent.isBone) {
            rootBone = rootBone.parent;
        }
        var reparentRootBone = false;
        var rootBoneOriginalParent = rootBone ? rootBone.parent : null;
        if (rootBone) {
            var rootInsideMesh = false;
            for (var ancestor = rootBone.parent; ancestor; ancestor = ancestor.parent) {
                if (ancestor === mesh) {
                    rootInsideMesh = true;
                    break;
                }
            }
            if (!rootBone.parent) {
                skinnedMesh.add(rootBone);
            } else if (rootInsideMesh) {
                reparentRootBone = true;
            }
        }
        // 6. Replace in the scene, then bind after the mesh and bone hierarchy
        // have their final parents so the bind matrix uses the composed transform.
        var parent = mesh.parent;
        if (parent) {
            parent.add(skinnedMesh);
            if (reparentRootBone) {
                convertCachedRootRestTransform(rootBone, rootBoneOriginalParent, skinnedMesh);
                skinnedMesh.attach(rootBone);
            }
            parent.remove(mesh);
            skinnedMesh.updateMatrixWorld(true);
        }
        skinnedMesh.bind(skeleton);

        // Update module references
        skinnedMeshes.push(skinnedMesh);
        if (typeof showStatus === "function") showStatus("Mesh bound successfully!");
        
        return skinnedMesh;
    }

    // ============================================================
    // MODULE — INVERSE KINEMATICS (IK) WITH CCDIKSolver
    // ============================================================

    /**
     * Name patterns used to detect effectors (chain endpoints).
     * Supports: Blender (.L/.R), Mixamo (LeftHand/RightFoot), etc.
     */
    var IK_EFFECTOR_PATTERNS = [
        // Hands
        { re: /hand[_\.]?l/i,   label: "Left hand",  chainLen: 3 },
        { re: /hand[_\.]?r/i,   label: "Right hand",  chainLen: 3 },
        { re: /hand\.l$/i,      label: "Left hand",  chainLen: 3 },
        { re: /hand\.r$/i,      label: "Right hand",  chainLen: 3 },
        // Feet
        { re: /foot[_\.]?l/i,   label: "Left foot",   chainLen: 3 },
        { re: /foot[_\.]?r/i,   label: "Right foot",   chainLen: 3 },
        { re: /foot\.l$/i,      label: "Left foot",   chainLen: 3 },
        { re: /foot\.r$/i,      label: "Right foot",   chainLen: 3 },
        // Head
        { re: /^head$/i,         label: "Head",    chainLen: 2 },
    ];

    /**
     * Automatically detect IK chains from bone names.
     * Return an array of {effectorBone, links[], label} objects.
     */
    function detectIKChains(bones) {
        var chains = [];
        var usedEffectors = new Set();

        bones.forEach(function(bone) {
            IK_EFFECTOR_PATTERNS.forEach(function(pat) {
                if (pat.re.test(bone.name) && !usedEffectors.has(bone.uuid)) {
                    // Build the chain by walking up the hierarchy
                    var links = [];
                    var curr = bone.parent;
                    for (var i = 0; i < pat.chainLen && curr && curr.isBone; i++) {
                        links.push(curr);
                        curr = curr.parent;
                    }
                    if (links.length > 0) {
                        chains.push({ effector: bone, links: links, label: pat.label });
                        usedEffectors.add(bone.uuid);
                    }
                }
            });
        });
        return chains;
    }

    /**
     * Build the Three.js CCDIKSolver from the detected chains.
     * Create a visual target (blue sphere) for each chain.
     */
    function initIKSolver(bones) {
        // Clear previous IK state if present
        disposeIK();

        if (typeof THREE.CCDIKSolver === "undefined") {
            console.warn("[IK] CCDIKSolver unavailable.");
            return;
        }

        // At least one SkinnedMesh is required for the solver to work
        if (skinnedMeshes.length === 0) {
            console.warn("[IK] No SkinnedMesh found. IK disabled.");
            return;
        }

        var mesh = skinnedMeshes[0];
        var skeleton = mesh.skeleton;
        var boneNameToIdx = {};
        skeleton.bones.forEach(function(b, i) { boneNameToIdx[b.name] = i; });

        ikChains = detectIKChains(bones);
        if (ikChains.length === 0) {
            console.warn("[IK] No IK chain detected in bone names.");
            return;
        }

        ikTargetGroup = new THREE.Group();
        ikTargetGroup.name = "__IKTargets__";
        scene.add(ikTargetGroup);

        var targetGeo = new THREE.SphereGeometry(0.04, 12, 12);

        var iksConfig = [];
        ikChains.forEach(function(chain, ci) {
            var effIdx = boneNameToIdx[chain.effector.name];
            if (effIdx === undefined) return;

            // Create visual target (cyan-blue sphere)
            var targetMat = new THREE.MeshBasicMaterial({
                color: COLORS.ikTarget, transparent: true, opacity: 0.85, depthTest: false
            });
            var targetMesh = new THREE.Mesh(targetGeo.clone(), targetMat);
            targetMesh.name = "__ikTarget_" + ci + "__";
            targetMesh.userData.ikChainIdx = ci;
            targetMesh.renderOrder = 998;

            // Position at the current effector location
            chain.effector.getWorldPosition(targetMesh.position);
            ikTargetGroup.add(targetMesh);
            ikTargets.push(targetMesh);

            // Configure links for CCDIKSolver
            var links = chain.links.map(function(lb) {
                var idx = boneNameToIdx[lb.name];
                return { index: idx };
            }).filter(function(l) { return l.index !== undefined; });

            if (links.length > 0) {
                iksConfig.push({
                    target: ikTargets.length - 1,  // Index of the target bone in the skeleton
                    effector: effIdx,
                    links: links,
                    iteration: 10,
                    minAngle: 0.0,
                    maxAngle: 1.0
                });
            }
        });

        if (iksConfig.length === 0) {
            console.warn("[IK] No IK configuration built.");
            return;
        }

        // The solver works with skeleton bones, but targets must be bones in the skeleton
        // for targets. Since we use scene meshes as targets, we use our solveDynamicIK
        // integrated with the visual-target helper.
        // NOTE: CCDIKSolver requires targets to be bones in the skeleton;
        // because we use external Objects3D targets, we keep solveDynamicIK + visual targets.
        ikSolver = { chains: ikChains, targets: ikTargets, active: true };

        console.log("[IK] " + ikChains.length + " IK chains built: " +
            ikChains.map(function(c){ return c.label; }).join(", "));

        // Configure target dragging
        setupIKTargetDrag();
    }

    var _ikListenersBound = false;
    var _ikOnPointerDown = null;
    var _ikOnPointerMove = null;
    var _ikOnPointerUp = null;
    var _ikReleaseActiveDrag = null;

    function disposeIK() {
        if (_ikReleaseActiveDrag) _ikReleaseActiveDrag();
        if (_ikListenersBound) {
            if (_ikOnPointerDown) renderer.domElement.removeEventListener("pointerdown", _ikOnPointerDown);
            if (_ikOnPointerMove) renderer.domElement.removeEventListener("pointermove", _ikOnPointerMove);
            if (_ikOnPointerUp) window.removeEventListener("pointerup", _ikOnPointerUp);
            _ikOnPointerDown = null;
            _ikOnPointerMove = null;
            _ikOnPointerUp = null;
            _ikReleaseActiveDrag = null;
            _ikListenersBound = false;
        }
        if (ikTargetGroup) {
            scene.remove(ikTargetGroup);
            ikTargetGroup.traverse(function(c) {
                if (c.geometry) c.geometry.dispose();
                if (c.material) c.material.dispose();
            });
            ikTargetGroup = null;
        }
        ikTargets = [];
        ikChains = [];
        ikSolver = null;
        ikDragTarget = null;
    }

    /**
     * Configure IK-target dragging with a dedicated raycaster.
     */
    function setupIKTargetDrag() {
        if (_ikListenersBound) return;
        var raycaster = new THREE.Raycaster();
        var mouse = new THREE.Vector2();
        var isDragging = false;

        _ikOnPointerDown = function(e) {
            if (!isIKEnabled || !isSkelVisualEnabled || !ikTargetGroup || e.button !== 0) return;

            var rect = renderer.domElement.getBoundingClientRect();
            mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

            raycaster.setFromCamera(mouse, camera);
            var hits = raycaster.intersectObjects(ikTargets, false);
            if (hits.length > 0) {
                ikDragTarget = hits[0].object;
                isDragging = true;
                isDraggingGizmo = true; // Disable orbit controls
                controls.enabled = false;

                // Drag plane at the current target depth
                ikDragPlane.setFromNormalAndCoplanarPoint(
                    camera.getWorldDirection(new THREE.Vector3()),
                    ikDragTarget.position
                );
                e.stopPropagation();
            }
        };

        _ikOnPointerMove = function(e) {
            if (!isDragging || !ikDragTarget) return;

            var rect = renderer.domElement.getBoundingClientRect();
            mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
            mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

            raycaster.setFromCamera(mouse, camera);
            var pt = new THREE.Vector3();
            if (raycaster.ray.intersectPlane(ikDragPlane, pt)) {
                ikDragTarget.position.copy(pt);

                // Solve IK for the corresponding chain
                var ci = ikDragTarget.userData.ikChainIdx;
                if (ci !== undefined && ikChains[ci]) {
                    solveDynamicIK(ikChains[ci].effector, pt, ikChains[ci].links.length, 12);
                    propagateBoneChange();
                    updateSlidersFromBone();
                }
            }
        };

        _ikReleaseActiveDrag = function() {
            if (isDragging) {
                isDragging = false;
                ikDragTarget = null;
                controls.enabled = true;
                isDraggingGizmo = false;
            }
        };
        _ikOnPointerUp = _ikReleaseActiveDrag;

        renderer.domElement.addEventListener("pointerdown", _ikOnPointerDown);
        renderer.domElement.addEventListener("pointermove", _ikOnPointerMove);
        window.addEventListener("pointerup", _ikOnPointerUp);
        _ikListenersBound = true;
    }

    /**
     * Update IK-target positions in the loop (follow the bone when not dragging).
     */
    function syncIKTargets() {
        if (!isIKEnabled || !ikTargetGroup) return;
        ikChains.forEach(function(chain, ci) {
            var target = ikTargets[ci];
            if (target && target !== ikDragTarget) {
                // When not being dragged, the target follows the effector
                chain.effector.getWorldPosition(target.position);
            }
        });
    }

    /**
     * Enable or disable IK mode.
     */
    function setIKEnabled(state) {
        isIKEnabled = state;
        if (state) {
            if (ikChains.length === 0 && skeletonBones.length > 0) {
                initIKSolver(skeletonBones);
            }
            if (ikTargetGroup) ikTargetGroup.visible = true;
            if (transformCtrl) transformCtrl.setMode("translate");
            if (typeof showStatus === "function") {
                showStatus("IK active — " + ikChains.length + " target(s) detected");
            }

            // Show instructions to the user
            console.log("[IK] Drag the blue spheres to move the limbs.");
        } else {
            if (ikTargetGroup) ikTargetGroup.visible = false;
            if (transformCtrl && currentMode) transformCtrl.setMode(currentMode);
            if (typeof showStatus === "function") showStatus("IK disabled");
        }
    }

    function solveDynamicIK(effectorBone, targetPosition, chainLength, iterations) {
        if (!effectorBone || !effectorBone.parent) return;
        
        chainLength = chainLength || 2;
        iterations = iterations || 5;

        var chain = [];
        var curr = effectorBone.parent;
        for (var i = 0; i < chainLength; i++) {
            if (!curr || !curr.isBone) break;
            chain.push(curr);
            curr = curr.parent;
        }
        if (chain.length === 0) return;

        var effectorPos = new THREE.Vector3();
        var jointPos = new THREE.Vector3();
        var vEffector = new THREE.Vector3();
        var vTarget = new THREE.Vector3();
        var axis = new THREE.Vector3();
        var q = new THREE.Quaternion();

        for (var itr = 0; itr < iterations; itr++) {
            for (var i = 0; i < chain.length; i++) {
                var joint = chain[i];
                joint.updateMatrixWorld(true);
                effectorBone.updateMatrixWorld(true);

                effectorPos.setFromMatrixPosition(effectorBone.matrixWorld);
                jointPos.setFromMatrixPosition(joint.matrixWorld);

                vEffector.subVectors(effectorPos, jointPos).normalize();
                vTarget.subVectors(targetPosition, jointPos).normalize();

                var angle = vEffector.angleTo(vTarget);
                if (angle > 0.0001) {
                    axis.crossVectors(vEffector, vTarget).normalize();
                    var invRot = joint.parent
                        ? joint.parent.matrixWorld.clone().extractRotation(joint.parent.matrixWorld).invert()
                        : new THREE.Matrix4();
                    axis.transformDirection(invRot);
                    var step = Math.min(angle, 0.5);
                    q.setFromAxisAngle(axis, step);
                    joint.quaternion.multiplyQuaternions(q, joint.quaternion);
                    joint.updateMatrixWorld(true);
                }
            }
        }
    }

    // ============================================================
    // MODULE 3 — BONE SELECTION
    // ============================================================

    function handleJointSelection(event) {
        if (!isSkeletonActive || jointHelpers.length === 0) return false;
        if (!isSkelVisualEnabled) return false;

        var rect = renderer.domElement.getBoundingClientRect();
        skeletonMouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
        skeletonMouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

        skeletonRaycaster.setFromCamera(skeletonMouse, camera);
        var intersects = skeletonRaycaster.intersectObjects(jointHelpers, false);

        if (intersects.length > 0) {
            var hitSphere = intersects[0].object;
            var bone = jointToBoneMap.get(hitSphere);
            if (bone) {
                if (event.shiftKey) {
                    toggleBoneSelection(bone, hitSphere);
                } else {
                    selectBone(bone, hitSphere);
                }
                return true;
            }
        }
        return false;
    }

    // ============================================================
    // SELECTION AND MULTI-SELECTION LOGIC
    // ============================================================

    function selectBone(bone, sphere) {
        // Find the sphere if it was not provided
        if (!sphere) {
            jointHelpers.forEach(function (jh) {
                if (jointToBoneMap.get(jh) === bone) sphere = jh;
            });
        }

        // Clear the previous selection
        deselectBone();

        selectedBone = bone;
        selectedBonesGroup = [bone];

        // Update color
        if (sphere) sphere.material.color.setHex(COLORS.jointSelected);

        // Attach TransformControls — always use the primary bone
        if (transformCtrl) {
            transformCtrl.attach(bone);
            transformCtrl.setMode(currentMode);
        }

        showBoneLabel(bone.name);
        showBoneControlPanel();
        updateSlidersFromBone();
        updateBoneSelector();
        
        // If group UI logic is active, update it too
        if (typeof updatePoseLibraryUI === "function") updatePoseLibraryUI();
    }

    function toggleBoneSelection(bone, sphere) {
        if (!sphere) {
            jointHelpers.forEach(function (jh) {
                if (jointToBoneMap.get(jh) === bone) sphere = jh;
            });
        }

        var idx = selectedBonesGroup.indexOf(bone);
        if (idx !== -1) {
            // Remove from selection
            selectedBonesGroup.splice(idx, 1);
            if (sphere) sphere.material.color.setHex(COLORS.joint);
            
            // If the primary bone was removed...
            if (bone === selectedBone) {
                selectedBone = selectedBonesGroup.length > 0 ? selectedBonesGroup[selectedBonesGroup.length - 1] : null;
                if (!selectedBone) {
                    deselectBone();
                    return;
                } else {
                    // Move the gizmo to the new primary bone
                    if (transformCtrl) transformCtrl.attach(selectedBone);
                    showBoneLabel(selectedBone.name);
                }
            }
        } else {
            // Add to selection
            selectedBonesGroup.push(bone);
            if (sphere) sphere.material.color.setHex(COLORS.jointSelected);
            
            // The newly clicked bone becomes the primary gizmo bone (for ease of use)
            selectedBone = bone;
            if (transformCtrl) transformCtrl.attach(bone);
            showBoneLabel(bone.name);
            showBoneControlPanel();
        }

        // Backward compatibility: pair linking (bone B)
        // Always use the last two selected bones in the array as A and B
        var sLen = selectedBonesGroup.length;
        if (sLen >= 2) {
            selectedBone = selectedBonesGroup[sLen - 1]; // Primary
            selectedBoneB = selectedBonesGroup[sLen - 2];
        } else {
            selectedBoneB = null;
        }

        updateSlidersFromBone();
        updateBoneSelector();
        if (typeof updatePoseLibraryUI === "function") updatePoseLibraryUI();
    }

    function deselectBone() {
        // Dim all selected-bone spheres
        selectedBonesGroup.forEach(function (b) {
            jointHelpers.forEach(function (jh) {
                if (jointToBoneMap.get(jh) === b) jh.material.color.setHex(COLORS.joint);
            });
        });
        
        selectedBonesGroup = [];
        selectedBone = null;
        selectedBoneB = null;

        isBoneLinkEnabled = false;
        isMirrorEnabled   = false;
        if (transformCtrl) transformCtrl.detach();
        hideBoneLabel();
        hideBoneControlPanel();
        if (typeof updatePoseLibraryUI === "function") updatePoseLibraryUI();
    }

    function selectBoneByName(boneName) {
        for (var i = 0; i < skeletonBones.length; i++) {
            if (skeletonBones[i].name === boneName) {
                selectBone(skeletonBones[i], null);
                return;
            }
        }
    }

    // ============================================================
    // MODULE 4 — TransformControls
    // ============================================================

    function initTransformControls() {
        if (typeof THREE.TransformControls === "undefined") {
            console.warn("[SkeletonRig] TransformControls unavailable.");
            return;
        }

        transformCtrl = new THREE.TransformControls(camera, renderer.domElement);
        transformCtrl.setMode("rotate");
        transformCtrl.setSize(0.75);
        transformCtrl.setSpace("local");
        scene.add(transformCtrl);

        transformCtrl.addEventListener("mouseDown", function () {
            isDraggingGizmo = true;
            controls.enabled = false;
        });

        transformCtrl.addEventListener("mouseUp", function () {
            isDraggingGizmo = false;
            controls.enabled = true;
        });

        transformCtrl.addEventListener("change", function () {
            if (selectedBone && isDraggingGizmo) {
                if (isIKEnabled && currentMode === "translate") {
                    // Try to recover the current translation requested by the gizmo
                    var targetPos = new THREE.Vector3();
                    selectedBone.getWorldPosition(targetPos);
                    
                    // IK: the target bone (for example, a hand) must not stretch (move away from its parent origin). 
                    // Revert local translation to the rest pose before solving.
                    var orig = originalTransforms[selectedBone.uuid];
                    if (orig) {
                        selectedBone.position.set(orig.px, orig.py, orig.pz);
                    } else {
                        selectedBone.position.set(0, 0, 0);
                    }
                    selectedBone.updateMatrixWorld(true);
                    
                    // Apply dynamic IK to the parents
                    solveDynamicIK(selectedBone, targetPos, 2, 8);
                }
                
                updateSlidersFromBone();
                propagateBoneChange();
            }
        });

        console.log("[SkeletonRig] TransformControls initialized.");
    }

    function setMode(mode) {
        currentMode = mode;
        if (transformCtrl) transformCtrl.setMode(mode);
        updateModeButtons();
        updateSlidersFromBone();
    }

    // ============================================================
    // MODULE 5 — EVENT SYSTEM
    // ============================================================

    function onSkeletonMouseDown(event) {
        if (event.button !== 0) return;
        
        // Block when UI elements are clicked
        if (event.target.closest(".dock, .scene-panel, .modal-overlay, .skeleton-badge, .bone-label, .bone-control-panel, .camera-hud")) {
            return;
        }
        
        if (!isSkeletonActive || !isSkelVisualEnabled) return;

        // If we get here, either there is no gizmo or the click was outside it
        var handled = handleJointSelection(event);
        if (!handled && !event.shiftKey) {
            // Clicking empty space without Shift deselects bone A (and hides the panel)
            deselectBone();
        }
    }

    function setupEventListeners() {
        renderer.domElement.addEventListener("pointerdown", function (event) {
            if (event.button !== 0) return;
            if (!isSkeletonActive || !isSkelVisualEnabled) {
                jointSelectionDown = null;
                return;
            }
            jointSelectionDown = {
                pointerId: event.pointerId,
                x: event.clientX,
                y: event.clientY
            };
        });

        renderer.domElement.addEventListener("pointerup", function (event) {
            if (event.button !== 0) return;
            var down = jointSelectionDown;
            jointSelectionDown = null;
            if (!down || down.pointerId !== event.pointerId) return;
            if (!isSkeletonActive || !isSkelVisualEnabled) return;
            if (Math.hypot(event.clientX - down.x, event.clientY - down.y) > 4) return;
            if (isDraggingGizmo || ikDragTarget) return;
            onSkeletonMouseDown(event);
        });

        // Reset safeguard so the gizmo does not block selection
        window.addEventListener("pointerup", function() {
            isDraggingGizmo = false;
        });
    }

    // ============================================================
    // MODULE 6 — INTEGRATION
    // ============================================================

    function setupActiveItemTracking() {
        var lastActiveItem = null;

        function syncActiveItem() {
            if (typeof activeItem === "undefined") return;

            if (!activeItem || !activeItem.root) {
                if (lastActiveItem) clearSkeletonVisualization();
                lastActiveItem = null;
                return;
            }

            if (activeItem !== lastActiveItem) {
                lastActiveItem = activeItem;
                processModelForSkeleton(activeItem.root);
            }
        }

        window.addEventListener("characterDesigner:active-item-changed", syncActiveItem);
        syncActiveItem();
    }

    function processModelForSkeleton(object3D) {
        clearSkeletonVisualization();
        var bones = detectSkeleton(object3D);
        scannedModels.add(object3D);
        if (bones.length > 0) {
            skeletonBones = bones;
            currentModel = object3D;
            currentModelName = object3D.name || "UnknownModel";
            saveOriginalTransforms(bones, object3D);
            createSkeletonVisualization(bones, object3D);
            if (!transformCtrl) initTransformControls();

            // Load saved pairs for this model
            loadSavedPairs();

            // Report whether the model supports deformation
            var hasSkinning = skinnedMeshes.length > 0;
            var msg = "Rig detected: " + bones.length + " bones";
            if (hasSkinning) {
                msg += " | " + skinnedMeshes.length + " skinned mesh(es) ✓";
            } else {
                msg += " | No skinning (static mesh)";
            }
            console.log("[SkeletonRig] " + msg);
            if (typeof showStatus === "function") showStatus(msg);
        }
        window.dispatchEvent(new CustomEvent("characterDesigner:skeleton-scan-complete", {
            detail: { model: object3D, boneCount: bones.length }
        }));
    }

    function hookIntoClearScene() {
        var btn = document.getElementById("btn-confirm-clear");
        if (btn) {
            btn.addEventListener("click", function () {
                clearSkeletonVisualization();
                skeletonBones = [];
                currentModel = null;
                if (transformCtrl) transformCtrl.detach();
            });
        }
    }

    function hookIntoObjectRemoval() {
        var list = document.getElementById("scene-list");
        if (list) {
            list.addEventListener("click", function (event) {
                if (event.target.classList.contains("scene-item-remove")) {
                    setTimeout(function () {
                        if (currentModel && !currentModel.parent) {
                            clearSkeletonVisualization();
                            skeletonBones = [];
                            currentModel = null;
                        }
                    }, 100);
                }
            });
        }
    }

    // ============================================================
    // UI — Badge + Label
    // ============================================================

    function showSkeletonBadge(count) {
        var b = document.getElementById("skeleton-badge");
        if (!b) {
            b = document.createElement("div");
            b.id = "skeleton-badge";
            b.className = "skeleton-badge";
            document.body.appendChild(b);
        }
        
        b.innerHTML = 
            '<span class="skeleton-badge-icon">\uD83E\uDDB4</span>' +
            '<span class="skeleton-badge-text" title="Rig detected \u00B7 ' + count + ' bones">' + (isSkelVisualEnabled ? "Select a joint" : "Move object") + '</span>' +
            '<div class="skel-tabs">' +
                '<button class="skel-tab-btn skel-vis-btn" id="skel-tab-vis" data-mode="' + (isSkelVisualEnabled ? "editing" : "preview") + '" title="Switch between bone posing and whole-object placement.">' + (isSkelVisualEnabled ? "Move object" : "Edit pose") + '</button>' +
                '<button class="skel-tab-btn ' + (currentSkeletonTab === "bone" ? "active" : "") + '" id="skel-tab-bone" title="Bone control">\uD83E\uDDB4</button>' +
                '<button class="skel-tab-btn ' + (currentSkeletonTab === "pose" ? "active" : "") + '" id="skel-tab-pose" title="Pose library">\uD83D\uDCDA</button>' +
            '</div>';
            
        b.classList.add("active");

        // Event listeners
        var tVis  = document.getElementById("skel-tab-vis");
        var tBone = document.getElementById("skel-tab-bone");
        var tPose = document.getElementById("skel-tab-pose");
        
        if (tVis)  tVis.onclick  = function(e) { e.stopPropagation(); toggleSkelVisibility(); };
        if (tBone) tBone.onclick = function(e) { e.stopPropagation(); switchSkeletonTab("bone"); };
        if (tPose) tPose.onclick = function(e) { e.stopPropagation(); switchSkeletonTab("pose"); };
    }

    function syncPoseModeControls() {
        var badgeText = document.querySelector("#skeleton-badge .skeleton-badge-text");
        if (badgeText) badgeText.textContent = isSkelVisualEnabled ? "Select a joint" : "Move object";
        var btn = document.getElementById("skel-tab-vis");
        if (btn) {
            btn.innerHTML = isSkelVisualEnabled ? "Move object" : "Edit pose";
            btn.dataset.mode = isSkelVisualEnabled ? "editing" : "preview";
        }
    }

    function toggleSkelVisibility() {
        isSkelVisualEnabled = !isSkelVisualEnabled;
        if (skeletonGroup) skeletonGroup.visible = isSkelVisualEnabled;
        if (transformCtrl) {
            transformCtrl.visible = isSkelVisualEnabled && !!transformCtrl.object;
            transformCtrl.enabled = isSkelVisualEnabled;
        }
        if (ikTargetGroup) ikTargetGroup.visible = isSkelVisualEnabled && isIKEnabled;
        
        syncPoseModeControls();
        
        if (typeof showStatus === "function") 
            showStatus(isSkelVisualEnabled ? "Pose editing mode: select a joint to pose the character." : "Object move mode: drag the selected object on the ground. Hold Shift before dragging to adjust height.");
    }

    function compactEmbeddedChrome() {
        return window.matchMedia && window.matchMedia("(max-width: 760px), (max-height: 560px)").matches;
    }

    function collapseLensForCompactPanels() {
        if (!compactEmbeddedChrome()) return;
        var lensPanel = document.getElementById("lens-panel");
        if (lensPanel) lensPanel.classList.add("lens-panel--collapsed");
    }

    function switchSkeletonTab(tab) {
        currentSkeletonTab = tab;
        
        // Update badge buttons
        var btnBone = document.getElementById("skel-tab-bone");
        var btnPose = document.getElementById("skel-tab-pose");
        if (btnBone) btnBone.classList.toggle("active", tab === "bone");
        if (btnPose) btnPose.classList.toggle("active", tab === "pose");

        // Update panel visibility
        if (tab === "bone") {
            if (selectedBone || selectedBonesGroup.length > 0) showBoneControlPanel();
            var posePanel = document.getElementById("pose-library-panel");
            if (posePanel) posePanel.classList.remove("active");
        } else {
            updatePoseLibraryUI();
            var bonePanel = document.getElementById("bone-control-panel");
            if (bonePanel) bonePanel.classList.remove("active");
        }
    }

    function hideSkeletonBadge() {
        var b = document.getElementById("skeleton-badge");
        if (b) b.classList.remove("active");
    }

    function formatBoneName(name) {
        return name
            .replace(/^mixamorig:?/i, "")
            .replace(/_/g, " ")
            .replace(/([A-Z])/g, " $1")
            .trim();
    }

    function showBoneLabel(name) {
        var l = document.getElementById("bone-label");
        if (!l) {
            l = document.createElement("div");
            l.id = "bone-label";
            l.className = "bone-label";
            document.body.appendChild(l);
        }
        l.textContent = formatBoneName(name) || name;
        l.classList.add("active");
    }

    function hideBoneLabel() {
        var l = document.getElementById("bone-label");
        if (l) l.classList.remove("active");
    }

    // ============================================================
    // BONE CONTROL PANEL
    // ============================================================

    function syncMirrorAxisState() {
        var axisEl = document.getElementById("bcp-mirror-axis");
        if (!axisEl) return;
        axisEl.disabled = !isMirrorEnabled;
        axisEl.classList.toggle("enabled", isMirrorEnabled);
    }

    function createBoneControlPanel() {
        if (document.getElementById("bone-control-panel")) return;

        var panel = document.createElement("div");
        panel.id = "bone-control-panel";
        panel.className = "bone-control-panel";

        panel.innerHTML =
            // Header
            '<div class="bcp-header">' +
                '<span class="bcp-title">Bone control</span>' +
                '<span class="bcp-bone-name" id="bcp-bone-name">\u2014</span>' +
            '</div>' +

            // Bone A selector
            '<div class="bcp-selector-row">' +
                '<span class="bcp-bone-badge bcp-bone-badge-a">A</span>' +
                '<select class="bcp-bone-select" id="bcp-bone-select"></select>' +
                '<button class="bcp-save-pair-btn" id="bcp-save-pair-btn" title="Save the bone A + bone B pair for the current skeleton">\uD83D\uDCBE Save pair</button>' +
            '</div>' +
            
            // Saved-pair list
            '<div class="bcp-pairs-section" id="bcp-pairs-section" style="display:none;">' +
                '<div class="bcp-pairs-header">' +
                    '<span class="bcp-pairs-title">Saved pairs</span>' +
                '</div>' +
                '<div class="bcp-pairs-list" id="bcp-pairs-list"></div>' +
            '</div>' +

            // Bone B selector
            '<div class="bcp-selector-row">' +
                '<span class="bcp-bone-badge bcp-bone-badge-b">B</span>' +
                '<select class="bcp-bone-select bcp-bone-select-b" id="bcp-bone-select-b"><option value="">\u2014 None \u2014</option></select>' +
            '</div>' +

            // Link / Mirror row
            '<div class="bcp-link-row">' +
                '<button class="bcp-link-btn" id="bcp-link-btn">\uD83D\uDD13 Link: OFF</button>' +
                '<button class="bcp-mirror-btn" id="bcp-mirror-btn">\uD83D\uDD00 Mirror: OFF</button>' +
                '<select class="bcp-mirror-axis" id="bcp-mirror-axis" disabled>' +
                    '<option value="YZ">YZ</option>' +
                    '<option value="Y">Y</option>' +
                    '<option value="Z">Z</option>' +
                    '<option value="X">X</option>' +
                    '<option value="XY">XY</option>' +
                    '<option value="XZ">XZ</option>' +
                '</select>' +
            '</div>' +

            // Mode buttons
            '<div class="bcp-mode-row">' +
                '<button class="bcp-mode-btn active" id="bcp-mode-rotate" title="Rotate">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.5 2v6h-6"/><path d="M21.34 13.72A10 10 0 1 1 18.57 4.34L21.5 2"/></svg>' +
                    ' Rotate' +
                '</button>' +
                '<button class="bcp-mode-btn" id="bcp-mode-translate" title="Move">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="5 9 2 12 5 15"/><polyline points="9 5 12 2 15 5"/><polyline points="15 19 12 22 9 19"/><polyline points="19 9 22 12 19 15"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/></svg>' +
                    ' Move' +
                '</button>' +
                '<button class="bcp-mode-btn" id="bcp-mode-scale" title="Scale">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>' +
                    ' Scale' +
                '</button>' +
            '</div>' +

            // Uniform scale (visible only in Scale mode)
            '<div class="bcp-uniform-row" id="bcp-uniform-row">' +
                '<input type="checkbox" class="bcp-uniform-checkbox" id="bcp-uniform-scale">' +
                '<label class="bcp-uniform-label" for="bcp-uniform-scale">Uniform scale (X=Y=Z)</label>' +
            '</div>' +

            // Slider X
            '<div class="bcp-slider-group">' +
                '<div class="bcp-slider-header">' +
                    '<span class="bcp-axis bcp-axis-x">X</span>' +
                    '<span class="bcp-value" id="bcp-val-x">0.0\u00B0</span>' +
                '</div>' +
                '<input type="range" class="bcp-slider bcp-slider-x" id="bcp-slider-x" min="-180" max="180" step="0.5" value="0">' +
            '</div>' +

            // Slider Y
            '<div class="bcp-slider-group">' +
                '<div class="bcp-slider-header">' +
                    '<span class="bcp-axis bcp-axis-y">Y</span>' +
                    '<span class="bcp-value" id="bcp-val-y">0.0\u00B0</span>' +
                '</div>' +
                '<input type="range" class="bcp-slider bcp-slider-y" id="bcp-slider-y" min="-180" max="180" step="0.5" value="0">' +
            '</div>' +

            // Slider Z
            '<div class="bcp-slider-group">' +
                '<div class="bcp-slider-header">' +
                    '<span class="bcp-axis bcp-axis-z">Z</span>' +
                    '<span class="bcp-value" id="bcp-val-z">0.0\u00B0</span>' +
                '</div>' +
                '<input type="range" class="bcp-slider bcp-slider-z" id="bcp-slider-z" min="-180" max="180" step="0.5" value="0">' +
            '</div>' +

            // Action buttons
            '<div class="bcp-action-row">' +
                '<button class="bcp-reset-btn" id="bcp-reset-btn" title="Reset bone A">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>' +
                    ' Reset A' +
                '</button>' +
                '<button class="bcp-reset-btn bcp-reset-b" id="bcp-reset-b-btn" title="Reset bone B">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>' +
                    ' Reset B' +
                '</button>' +
                '<button class="bcp-reset-btn bcp-reset-all" id="bcp-reset-all-btn" title="Reset all bones">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>' +
                    ' Reset all' +
                '</button>' +
                '<button class="bcp-reset-btn bcp-ik-btn" id="bcp-ik-toggle" title="Enable/disable inverse kinematics (IK)">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M12 2v7"/><path d="M12 15v7"/><path d="M2 12h7"/><path d="M15 12h7"/></svg>' +
                    ' IK: OFF' +
                '</button>' +
                '<button class="bcp-reset-btn bcp-bind-btn" id="bcp-bind-mesh" title="Bind selected mesh to the active skeleton (auto-rig)">' +
                    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.2 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.2L12 21l1.9-5.8a2 2 0 0 1 1.2-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.2L12 3Z"/><path d="M5 3v4"/><path d="M3 5h4"/><path d="M19 17v4"/><path d="M17 19h4"/></svg>' +
                    ' Bind' +
                '</button>' +
                '<button class="bcp-random-btn" id="bcp-random-btn" title="Apply a random pose to the selected bone">\uD83C\uDFB2 Random</button>' +
            '</div>';

        document.body.appendChild(panel);

        // --- Event Listeners ---
        var sx = document.getElementById("bcp-slider-x");
        var sy = document.getElementById("bcp-slider-y");
        var sz = document.getElementById("bcp-slider-z");

        // Handler with uniform-scale support — synchronize all three axes to the changed axis
        function makeSliderHandler(triggerId) {
            return function () {
                if (uniformScale && currentMode === "scale") {
                    var val = parseFloat(document.getElementById(triggerId).value);
                    sx.value = val; sy.value = val; sz.value = val;
                }
                applySliderValues();
            };
        }

        sx.addEventListener("input", makeSliderHandler("bcp-slider-x"));
        sy.addEventListener("input", makeSliderHandler("bcp-slider-y"));
        sz.addEventListener("input", makeSliderHandler("bcp-slider-z"));

        // Block orbit/drag while using sliders
        [sx, sy, sz].forEach(function (sl) {
            sl.addEventListener("mousedown", function () { controls.enabled = false; });
            sl.addEventListener("mouseup",   function () { controls.enabled = true; });
            sl.addEventListener("pointerdown", function (e) { e.stopPropagation(); });
        });

        // Mode buttons
        document.getElementById("bcp-mode-rotate").addEventListener("click", function () { setMode("rotate"); });
        document.getElementById("bcp-mode-translate").addEventListener("click", function () { setMode("translate"); });
        document.getElementById("bcp-mode-scale").addEventListener("click", function () { setMode("scale"); });

        // Reset individual bone
        document.getElementById("bcp-reset-btn").addEventListener("click", function () {
            resetSelectedBone();
        });

        // Reset all bones
        document.getElementById("bcp-reset-all-btn").addEventListener("click", function () {
            resetAllBones();
        });

        // Toggle IK Btn
        var ikToggleBtn = document.getElementById("bcp-ik-toggle");
        if (ikToggleBtn) {
            ikToggleBtn.addEventListener("click", function () {
                var newState = !isIKEnabled;
                setIKEnabled(newState);
                ikToggleBtn.classList.toggle("active", isIKEnabled);
                ikToggleBtn.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M12 2v7"/><path d="M12 15v7"/><path d="M2 12h7"/><path d="M15 12h7"/></svg> ' +
                                        (isIKEnabled ? 'IK: ON' : 'IK: OFF');
            });
        }

        // Static mesh binding
        var btnBind = document.getElementById("bcp-bind-mesh");
        if (btnBind) {
            btnBind.addEventListener("click", function () {
                if (typeof activeItem === "undefined" || !activeItem) {
                    if (typeof showStatus === "function") showStatus("Select an object in the list first", "error");
                    return;
                }
                
                // Try to find a static mesh in the selected object
                var targetMesh = null;
                activeItem.root.traverse(function(child) {
                    if (child.isMesh && !child.isSkinnedMesh && !child.userData.isSkelJoint) {
                        targetMesh = child;
                    }
                });

                if (targetMesh && skeletonBones.length > 0) {
                    bindStaticMeshToSkeleton(targetMesh, skeletonBones);
                } else {
                    if (typeof showStatus === "function") 
                        showStatus(skeletonBones.length === 0 ? "No skeleton detected" : "Object is already bound or invalid", "error");
                }
            });
        }

        // Bone A selector
        document.getElementById("bcp-bone-select").addEventListener("change", function (e) {
            if (e.target.value) selectBoneByName(e.target.value);
        });

        // Bone B selector
        document.getElementById("bcp-bone-select-b").addEventListener("change", function (e) {
            selectBoneBByName(e.target.value);
        });

        // Save pair
        var savePairBtn = document.getElementById("bcp-save-pair-btn");
        if (savePairBtn) {
            savePairBtn.addEventListener("click", function () {
                saveCurrentPair();
            });
        }

        // Link toggle
        var linkBtn = document.getElementById("bcp-link-btn");
        linkBtn.addEventListener("click", function () {
            isBoneLinkEnabled = !isBoneLinkEnabled;
            linkBtn.classList.toggle("active", isBoneLinkEnabled);
            linkBtn.innerHTML = (isBoneLinkEnabled ? "\uD83D\uDD17 Link: ON" : "\uD83D\uDD13 Link: OFF");
            if (typeof showStatus === "function") showStatus("Link " + (isBoneLinkEnabled ? "enabled" : "disabled"));
        });

        // Mirror toggle
        var mirrorBtn = document.getElementById("bcp-mirror-btn");
        mirrorBtn.addEventListener("click", function () {
            isMirrorEnabled = !isMirrorEnabled;
            mirrorBtn.classList.toggle("active", isMirrorEnabled);
            mirrorBtn.innerHTML = (isMirrorEnabled ? "\uD83D\uDD00 Mirror: ON" : "\uD83D\uDD00 Mirror: OFF");
            syncMirrorAxisState();
            if (typeof showStatus === "function") showStatus("Mirror " + (isMirrorEnabled ? "enabled (axis: " + mirrorAxis + ")" : "disabled"));
        });

        // Mirror axis selector
        document.getElementById("bcp-mirror-axis").addEventListener("change", function (e) {
            mirrorAxis = e.target.value;
            if (typeof showStatus === "function") showStatus("Mirror axis: " + mirrorAxis);
        });

        // Reset bone B
        document.getElementById("bcp-reset-b-btn").addEventListener("click", function () {
            resetBoneB();
        });

        // Random pose
        document.getElementById("bcp-random-btn").addEventListener("click", function () {
            randomizeBone();
        });

        // Uniform Scale checkbox
        document.getElementById("bcp-uniform-scale").addEventListener("change", function () {
            uniformScale = this.checked;
            if (uniformScale && currentMode === "scale") {
                var val = parseFloat(document.getElementById("bcp-slider-x").value);
                document.getElementById("bcp-slider-y").value = val;
                document.getElementById("bcp-slider-z").value = val;
                applySliderValues();
            }
        });

        // Prevent click propagation in the panel
        panel.addEventListener("pointerdown", function (e) { e.stopPropagation(); });
        panel.addEventListener("mousedown", function (e) { e.stopPropagation(); });

        createLayoutControls();
    }

    /**
     * Populate both dropdowns (A and B) with all available bones.
     */
    function populateBoneSelector() {
        var select  = document.getElementById("bcp-bone-select");
        var selectB = document.getElementById("bcp-bone-select-b");
        if (!select) return;

        select.innerHTML  = "";
        if (selectB) selectB.innerHTML = "<option value=''>\u2014 None \u2014</option>";

        skeletonBones.forEach(function (bone) {
            var label = formatBoneName(bone.name) || bone.name;
            var opt = document.createElement("option");
            opt.value = bone.name;
            opt.textContent = label;
            select.appendChild(opt);
            if (selectB) {
                var optB = document.createElement("option");
                optB.value = bone.name;
                optB.textContent = label;
                selectB.appendChild(optB);
            }
        });
    }

    /**
     * Update both dropdowns to reflect the selected bones.
     */
    function updateBoneSelector() {
        var select  = document.getElementById("bcp-bone-select");
        var selectB = document.getElementById("bcp-bone-select-b");
        if (select && selectedBone)   select.value  = selectedBone.name;
        if (selectB && selectedBoneB) selectB.value = selectedBoneB.name;
        else if (selectB && !selectedBoneB) selectB.value = "";
    }

    function showBoneControlPanel() {
        if (currentSkeletonTab !== "bone") return;
        collapseLensForCompactPanels();

        var panel = document.getElementById("bone-control-panel");
        if (panel) {
            panel.classList.add("active");
            var nameEl = document.getElementById("bcp-bone-name");
            if (nameEl && selectedBone) {
                nameEl.textContent = formatBoneName(selectedBone.name) || selectedBone.name;
            }
            populateBoneSelector();
            updateBoneSelector();
        }
        updateModeButtons();
    }

    function hideBoneControlPanel() {
        var panel = document.getElementById("bone-control-panel");
        if (panel) panel.classList.remove("active");
    }

    function updateModeButtons() {
        var btnR = document.getElementById("bcp-mode-rotate");
        var btnT = document.getElementById("bcp-mode-translate");
        var btnS = document.getElementById("bcp-mode-scale");
        if (!btnR) return;

        if (btnR) btnR.classList.toggle("active", currentMode === "rotate");
        if (btnT) btnT.classList.toggle("active", currentMode === "translate");
        if (btnS) btnS.classList.toggle("active", currentMode === "scale");

        // Show/hide the uniform-scale row
        var uniformRow = document.getElementById("bcp-uniform-row");
        if (uniformRow) uniformRow.classList.toggle("visible", currentMode === "scale");
        
        // Synchronize the visual state of the Link and Mirror buttons
        var linkBtn = document.getElementById("bcp-link-btn");
        if (linkBtn) {
            linkBtn.classList.toggle("active", isBoneLinkEnabled);
            linkBtn.innerHTML = (isBoneLinkEnabled ? "\uD83D\uDD17 Link: ON" : "\uD83D\uDD13 Link: OFF");
        }
        
        var mirrorBtn = document.getElementById("bcp-mirror-btn");
        if (mirrorBtn) {
            mirrorBtn.classList.toggle("active", isMirrorEnabled);
            mirrorBtn.innerHTML = (isMirrorEnabled ? "\uD83D\uDD00 Mirror: ON" : "\uD83D\uDD00 Mirror: OFF");
        }
        
        syncMirrorAxisState();

        updateSlidersFromBone();
    }

    // ============================================================
    // SLIDERS — Read and apply
    // ============================================================

    function applySliderValues() {
        if (!selectedBone) return;

        var sx = document.getElementById("bcp-slider-x");
        var sy = document.getElementById("bcp-slider-y");
        var sz = document.getElementById("bcp-slider-z");
        var lx = document.getElementById("bcp-val-x");
        var ly = document.getElementById("bcp-val-y");
        var lz = document.getElementById("bcp-val-z");
        if (!sx) return;

        var vx = parseFloat(sx.value);
        var vy = parseFloat(sy.value);
        var vz = parseFloat(sz.value);

        if (currentMode === "rotate") {
            var d2r = Math.PI / 180;
            selectedBone.rotation.x = vx * d2r;
            selectedBone.rotation.y = vy * d2r;
            selectedBone.rotation.z = vz * d2r;
            if (lx) lx.textContent = vx.toFixed(1) + "\u00B0";
            if (ly) ly.textContent = vy.toFixed(1) + "\u00B0";
            if (lz) lz.textContent = vz.toFixed(1) + "\u00B0";
        } else if (currentMode === "translate") {
            selectedBone.position.x = vx;
            selectedBone.position.y = vy;
            selectedBone.position.z = vz;
            if (lx) lx.textContent = vx.toFixed(3);
            if (ly) ly.textContent = vy.toFixed(3);
            if (lz) lz.textContent = vz.toFixed(3);
        } else if (currentMode === "scale") {
            selectedBone.scale.x = vx;
            selectedBone.scale.y = vy;
            selectedBone.scale.z = vz;
            if (lx) lx.textContent = vx.toFixed(2);
            if (ly) ly.textContent = vy.toFixed(2);
            if (lz) lz.textContent = vz.toFixed(2);
        }

        // Apply to bone B when Link is active
        if (isBoneLinkEnabled && selectedBoneB) {
            applyToSecondaryBone(vx, vy, vz);
        }

        propagateBoneChange();
    }

    /**
     * Bring the element forward by incrementing z-index.
     */
    function bringToFront(el) {
        if (!el) return;
        topZIndex++;
        el.style.zIndex = topZIndex;
    }

    function initStackingManagement() {
        // Body event delegation to capture clicks on any floating panel
        document.body.addEventListener("pointerdown", function(e) {
            var panel = e.target.closest(".bone-control-panel, .scene-panel, .dock, .camera-hud, .skeleton-badge");
            if (panel) {
                bringToFront(panel);
            }
        }, { capture: true });
    }

    // ============================================================
    // MODULE — DUAL BONE: Selection, mirror, saved pairs
    // ============================================================

    function loadSavedPairs() {
        var raw = localStorage.getItem("characterDesigner_saved_pairs");
        if (raw) {
            try {
                savedPairs = JSON.parse(raw);
            } catch(e) {
                savedPairs = {};
            }
        }
        renderSavedPairs();
    }

    function saveCurrentPair() {
        if (!selectedBone || !selectedBoneB) {
            if (typeof showStatus === "function") showStatus("Select both bones (A and B) first", "error");
            return;
        }

        if (!savedPairs[currentModelName]) savedPairs[currentModelName] = [];
        
        // Avoid duplicates
        var exists = savedPairs[currentModelName].some(p => p.a === selectedBone.name && p.b === selectedBoneB.name);
        if (exists) {
            if (typeof showStatus === "function") showStatus("This pair is already saved");
            return;
        }

        savedPairs[currentModelName].push({
            a: selectedBone.name,
            b: selectedBoneB.name
        });

        localStorage.setItem("characterDesigner_saved_pairs", JSON.stringify(savedPairs));
        renderSavedPairs();
        if (typeof showStatus === "function") showStatus("Pair saved successfully!");
    }

    function deleteSavedPair(index) {
        if (savedPairs[currentModelName]) {
            savedPairs[currentModelName].splice(index, 1);
            localStorage.setItem("characterDesigner_saved_pairs", JSON.stringify(savedPairs));
            renderSavedPairs();
        }
    }

    function renderSavedPairs() {
        var section = document.getElementById("bcp-pairs-section");
        var list = document.getElementById("bcp-pairs-list");
        if (!list || !section) return;

        var modelPairs = savedPairs[currentModelName] || [];
        if (modelPairs.length === 0) {
            section.style.display = "none";
            return;
        }

        section.style.display = "block";
        list.innerHTML = "";

        modelPairs.forEach((pair, idx) => {
            var item = document.createElement("div");
            item.className = "bcp-pair-item";
            
            var label = document.createElement("span");
            label.className = "bcp-pair-label";
            label.textContent = formatBoneName(pair.a) + " \u2194 " + formatBoneName(pair.b);
            label.title = pair.a + " + " + pair.b;
            label.onclick = function() {
                selectBoneByName(pair.a);
                selectBoneBByName(pair.b);
                // Automatically enable Link/Mirror when selecting a saved pair
                isMirrorEnabled = true;
                var mirrorBtn = document.getElementById("bcp-mirror-btn");
                if (mirrorBtn) {
                    mirrorBtn.classList.add("active");
                    mirrorBtn.innerHTML = "\uD83D\uDD00 Mirror: ON";
                    syncMirrorAxisState();
                }
            };

            var delBtn = document.createElement("button");
            delBtn.className = "bcp-pair-del";
            delBtn.innerHTML = "\u2715";
            delBtn.title = "Delete pair";
            delBtn.onclick = function(e) {
                e.stopPropagation();
                deleteSavedPair(idx);
            };

            item.appendChild(label);
            item.appendChild(delBtn);
            list.appendChild(item);
        });
    }

    /**
     * Select bone B (the pair) — color it purple without affecting the gizmo.
     */
    function selectBoneB(bone) {
        // Reset the color of the previous bone B
        if (selectedBoneB) {
            jointHelpers.forEach(function (jh) {
                if (jointToBoneMap.get(jh) === selectedBoneB && selectedBoneB !== selectedBone) {
                    jh.material.color.setHex(COLORS.joint);
                }
            });
        }
        selectedBoneB = bone;
        if (bone) {
            jointHelpers.forEach(function (jh) {
                if (jointToBoneMap.get(jh) === bone && bone !== selectedBone) {
                    jh.material.color.setHex(BONE_B_COLOR);
                }
            });
        }
        updateBoneSelector();
    }

    /**
     * Select bone B by name (used by the B dropdown).
     */
    function selectBoneBByName(boneName) {
        if (!boneName) { selectBoneB(null); return; }
        for (var i = 0; i < skeletonBones.length; i++) {
            if (skeletonBones[i].name === boneName) { selectBoneB(skeletonBones[i]); return; }
        }
        selectBoneB(null);
    }

    /**
     * Auto-detect the symmetric L↔R pair for the selected bone A.
     * Supports patterns: .L/.R  _L/_R  Left/Right  l_/r_
     */
    function autoDetectPair() {
        if (!selectedBone) {
            if (typeof showStatus === "function") showStatus("Select bone A first", "error");
            return;
        }
        var name = selectedBone.name;
        var pairName = null;

        if      (name.endsWith(".L"))         pairName = name.slice(0, -2) + ".R";
        else if (name.endsWith(".R"))         pairName = name.slice(0, -2) + ".L";
        else if (/_[Ll]$/.test(name))         pairName = name.slice(0, -2) + "_R";
        else if (/_[Rr]$/.test(name))         pairName = name.slice(0, -2) + "_L";
        else if (/[Ll]eft/.test(name))        pairName = name.replace(/[Ll]eft/,  function (m) { return m[0] === "L" ? "Right" : "right"; });
        else if (/[Rr]ight/.test(name))       pairName = name.replace(/[Rr]ight/, function (m) { return m[0] === "R" ? "Left"  : "left"; });
        else if (/^[Ll]_/.test(name))         pairName = "R_" + name.slice(2);
        else if (/^[Rr]_/.test(name))         pairName = "L_" + name.slice(2);

        if (pairName) {
            var found = skeletonBones.find(function (b) { return b.name === pairName; });
            if (found) {
                selectBoneB(found);
                if (typeof showStatus === "function") showStatus("Pair detected: " + pairName);
                return;
            }
        }
        if (typeof showStatus === "function") showStatus("Pair not found for: " + (formatBoneName(name) || name), "error");
    }

    /**
     * Apply slider transformations to bone B,
     * with Mirror support (configurable axis negation).
     */
    function applyToSecondaryBone(vx, vy, vz) {
        if (!selectedBoneB || !selectedBone) return;

        var mx = 1, my = 1, mz = 1;
        if (isMirrorEnabled) {
            if (mirrorAxis.indexOf("X") !== -1) mx = -1;
            if (mirrorAxis.indexOf("Y") !== -1) my = -1;
            if (mirrorAxis.indexOf("Z") !== -1) mz = -1;
        }

        if (currentMode === "rotate") {
            var d2r = Math.PI / 180;
            selectedBoneB.rotation.x = vx * d2r * mx;
            selectedBoneB.rotation.y = vy * d2r * my;
            selectedBoneB.rotation.z = vz * d2r * mz;
        } else if (currentMode === "translate") {
            selectedBoneB.position.x = vx * mx;
            selectedBoneB.position.y = vy * my;
            selectedBoneB.position.z = vz * mz;
        } else if (currentMode === "scale") {
            selectedBoneB.scale.x = vx;
            selectedBoneB.scale.y = vy;
            selectedBoneB.scale.z = vz;
        }
        selectedBoneB.updateMatrixWorld(true);
    }

    /**
     * Generate a random pose for bone A (and B when linked).
     * Rotate mode: rotations in [-45°, +45°] per axis.
     * Scale mode: uniform scale in [0.5, 2.0].
     */
    function randomizeBone() {
        if (!selectedBone) {
            if (typeof showStatus === "function") showStatus("Select bone A first", "error");
            return;
        }
        var genRand = function (range) { return (Math.random() * 2 - 1) * range; };

        if (currentMode === "rotate") {
            var rx = genRand(45), ry = genRand(45), rz = genRand(45);
            var d2r = Math.PI / 180;
            selectedBone.rotation.x = rx * d2r;
            selectedBone.rotation.y = ry * d2r;
            selectedBone.rotation.z = rz * d2r;
            if (isBoneLinkEnabled && selectedBoneB) {
                applyToSecondaryBone(rx, ry, rz);
            }
        } else if (currentMode === "translate") {
            var tx = genRand(0.3), ty = genRand(0.3), tz = genRand(0.3);
            selectedBone.position.x = tx;
            selectedBone.position.y = ty;
            selectedBone.position.z = tz;
            if (isBoneLinkEnabled && selectedBoneB) {
                applyToSecondaryBone(tx, ty, tz);
            }
        } else if (currentMode === "scale") {
            var s = 0.5 + Math.random() * 1.5;
            selectedBone.scale.setScalar(s);
            if (isBoneLinkEnabled && selectedBoneB) selectedBoneB.scale.setScalar(s);
        }

        propagateBoneChange();
        updateSlidersFromBone();
        if (typeof showStatus === "function") showStatus("Random pose applied");
    }

    /**
     * Reset bone B to the saved original pose.
     */
    function resetBoneB() {
        if (!selectedBoneB) {
            if (typeof showStatus === "function") showStatus("No bone B selected", "error");
            return;
        }
        var orig = originalTransforms[selectedBoneB.uuid];
        if (orig) {
            selectedBoneB.position.set(orig.px, orig.py, orig.pz);
            selectedBoneB.rotation.set(orig.rx, orig.ry, orig.rz, orig.order || "XYZ");
            selectedBoneB.scale.set(orig.sx, orig.sy, orig.sz);
        } else {
            selectedBoneB.position.set(0, 0, 0);
            selectedBoneB.rotation.set(0, 0, 0);
            selectedBoneB.scale.set(1, 1, 1);
        }
        selectedBoneB.updateMatrixWorld(true);
        propagateBoneChange();
        if (typeof showStatus === "function") showStatus("Bone B reset");
    }

    function updateSlidersFromBone() {
        if (!selectedBone) return;

        var sx = document.getElementById("bcp-slider-x");
        var sy = document.getElementById("bcp-slider-y");
        var sz = document.getElementById("bcp-slider-z");
        var lx = document.getElementById("bcp-val-x");
        var ly = document.getElementById("bcp-val-y");
        var lz = document.getElementById("bcp-val-z");
        if (!sx) return;

        if (currentMode === "rotate") {
            var r2d = 180 / Math.PI;
            var rx = selectedBone.rotation.x * r2d;
            var ry = selectedBone.rotation.y * r2d;
            var rz = selectedBone.rotation.z * r2d;
            sx.min = -180; sx.max = 180; sx.step = 0.5;
            sy.min = -180; sy.max = 180; sy.step = 0.5;
            sz.min = -180; sz.max = 180; sz.step = 0.5;
            sx.value = rx; sy.value = ry; sz.value = rz;
            if (lx) lx.textContent = rx.toFixed(1) + "\u00B0";
            if (ly) ly.textContent = ry.toFixed(1) + "\u00B0";
            if (lz) lz.textContent = rz.toFixed(1) + "\u00B0";
        } else if (currentMode === "translate") {
            sx.min = -2; sx.max = 2; sx.step = 0.005;
            sy.min = -2; sy.max = 2; sy.step = 0.005;
            sz.min = -2; sz.max = 2; sz.step = 0.005;
            sx.value = selectedBone.position.x;
            sy.value = selectedBone.position.y;
            sz.value = selectedBone.position.z;
            if (lx) lx.textContent = selectedBone.position.x.toFixed(3);
            if (ly) ly.textContent = selectedBone.position.y.toFixed(3);
            if (lz) lz.textContent = selectedBone.position.z.toFixed(3);
        } else if (currentMode === "scale") {
            sx.min = 0.01; sx.max = 3; sx.step = 0.01;
            sy.min = 0.01; sy.max = 3; sy.step = 0.01;
            sz.min = 0.01; sz.max = 3; sz.step = 0.01;
            sx.value = selectedBone.scale.x;
            sy.value = selectedBone.scale.y;
            sz.value = selectedBone.scale.z;
            if (lx) lx.textContent = selectedBone.scale.x.toFixed(2);
            if (ly) ly.textContent = selectedBone.scale.y.toFixed(2);
            if (lz) lz.textContent = selectedBone.scale.z.toFixed(2);
        }
    }

    // ============================================================
    // RESET — Restore original pose
    // ============================================================

    function resetSelectedBone() {
        if (!selectedBone) return;
        var orig = originalTransforms[selectedBone.uuid];
        if (orig) {
            selectedBone.position.set(orig.px, orig.py, orig.pz);
            selectedBone.rotation.set(orig.rx, orig.ry, orig.rz, orig.order || "XYZ");
            selectedBone.scale.set(orig.sx, orig.sy, orig.sz);
        } else {
            selectedBone.position.set(0, 0, 0);
            selectedBone.rotation.set(0, 0, 0);
            selectedBone.scale.set(1, 1, 1);
        }
        propagateBoneChange();
        updateSlidersFromBone();
        if (typeof showStatus === "function") showStatus("Bone reset");
    }

    function resetAllBones(silent) {
        skeletonBones.forEach(function (bone) {
            var orig = originalTransforms[bone.uuid];
            if (orig) {
                bone.position.set(orig.px, orig.py, orig.pz);
                bone.rotation.set(orig.rx, orig.ry, orig.rz, orig.order || "XYZ");
                bone.scale.set(orig.sx, orig.sy, orig.sz);
            }
        });
        if (silent) {
            forceSkeletonUpdate();
            updateSlidersFromBone();
            return;
        }
        propagateBoneChange();
        updateSlidersFromBone();
        if (typeof showStatus === "function") showStatus("All bones reset");
    }

    // ============================================================
    // OVERLAY VISIBILITY
    // ============================================================

    function showOverlay() {
        isSkelVisualEnabled = true;
        if (skeletonGroup) skeletonGroup.visible = true;
        if (transformCtrl) {
            transformCtrl.visible = !!transformCtrl.object;
            transformCtrl.enabled = true;
        }
        syncPoseModeControls();
    }

    function hideOverlay() {
        isSkelVisualEnabled = false;
        if (skeletonGroup) skeletonGroup.visible = false;
        if (transformCtrl) {
            transformCtrl.visible = false;
            transformCtrl.enabled = false;
        }
        syncPoseModeControls();
    }

    function toggleOverlay() {
        toggleSkelVisibility();
    }

    // ============================================================
    // AUTO-HIDE IN EXPORTS
    // ============================================================

    // ============================================================
    // LAYOUT ADJUSTMENT (VERTICAL SPACING)
    // ============================================================

    var currentSpacingMode = 0; // 0: Normal, 1: Spacious
    
    function createLayoutControls() {
        var panel = document.getElementById("bone-control-panel");
        var header = panel ? panel.querySelector(".bcp-header") : null;
        if (!header || document.getElementById("layout-adjuster")) return;

        var btnV = document.createElement("button");
        btnV.id = "layout-adjuster";
        btnV.className = "layout-adjust-btn bcp-layout-btn";
        btnV.innerHTML = '<span class="layout-adjust-icon">\u2195</span>';
        btnV.title = "Adjust bone panel spacing";

        btnV.addEventListener("click", function() {
            currentSpacingMode = (currentSpacingMode + 1) % 2;
            applyLayoutSpacing();
        });

        header.appendChild(btnV);
    }

    function applyLayoutSpacing() {
        var root = document.documentElement;
        if (currentSpacingMode === 1) {
            root.style.setProperty("--bcp-vertical-spacing", "18px");
            if (typeof showStatus === "function") showStatus("Vertical spacing: spacious");
        } else {
            root.style.setProperty("--bcp-vertical-spacing", "12px");
            if (typeof showStatus === "function") showStatus("Vertical spacing: normal");
        }
    }

    var isGlobalMoveEnabled  = false;
    var globalMoveMode       = "translate";
    var isUIVisible          = true;
    var currentSkeletonTab   = "bone";     // "bone" or "pose"
    // ============================================================
    // MODULE 6 — POSE LIBRARY & BONE GROUPS
    // ============================================================

    var savedPoses = {}; // { modelName: { poseName: { boneName: { px, py, pz, rx, ry, rz, sx, sy, sz } } } }
    var savedGroups = {}; // { modelName: { groupName: ["bone1", "bone2"] } }
    var lastBuiltinPoseValidation = null;

    // Built-in full-body presets. Modern presets are procedural: they reset to
    // the bind pose, measure the active skeleton in world space, move IK
    // effectors to anatomically-scaled target positions, and only then apply
    // small manual corrections. This makes them portable across models that
    // share the same rig naming instead of depending on one set of local
    // Euler angles. Positions are approximate metres in the character's rest
    // space: x positive toward the character's left, y upward from the floor,
    // z positive forward.
    var POSE_SOLVER_ORDER = ["foot_l", "foot_r", "hand_l", "hand_r"];
    var BUILTIN_POSES = {
        "T-Pose / Neutral": {
            description: "Bind-pose reference with arms horizontal",
            targets: {}
        },
        "T-Pose": {
            description: "Horizontal outstretched arms at shoulder height",
            targets: {}
        },
        "A-Pose / Relaxed": {
            description: "Natural relaxed standing pose",
            targets: {
                hand_l: { p: [0.33, 0.88, 0.03] },
                hand_r: { p: [-0.33, 0.88, 0.03] }
            }
        },
        "A-Pose": {
            description: "Relaxed standing A-pose with arms angled outward",
            targets: {
                hand_l: { p: [0.34, 0.86, 0.03] },
                hand_r: { p: [-0.34, 0.86, 0.03] }
            }
        },
        "Attention": {
            description: "Feet together, arms straight at the sides",
            targets: {
                foot_l: { p: [0.07, 0.00, -0.02] },
                foot_r: { p: [-0.07, 0.00, -0.02] },
                hand_l: { p: [0.27, 0.86, 0.00] },
                hand_r: { p: [-0.27, 0.86, 0.00] }
            }
        },
        "Walking": {
            description: "Mid-stride with counter-swinging arms",
            hipsOffset: [0, 0, 0.03],
            targets: {
                foot_l: { p: [0.13, 0.01, 0.25] },
                foot_r: { p: [-0.13, 0.035, -0.17] },
                hand_l: { p: [0.24, 0.88, -0.15], pole: [0.15, -0.35, -0.95] },
                hand_r: { p: [-0.24, 0.88, 0.15], pole: [-0.15, -0.35, -0.95] }
            }
        },
        "Running": {
            description: "Compact airborne running stride",
            hipsY: 0.93,
            hipsOffset: [0, 0, 0.06],
            bones: {
                hips:{rx:0.16,ry:0,rz:0}, spine:{rx:0.08,ry:0,rz:-0.1207}, neck:{rx:-0.05,ry:0,rz:0}
            },
            targets: {
                foot_l: { p: [0.13, 0.15, 0.34] },
                foot_r: { p: [-0.13, 0.02, -0.31] },
                hand_l: { p: [0.26, 1.08, -0.15] },
                hand_r: { p: [-0.26, 1.12, 0.17] }
            }
        },
        "Lunge": {
            description: "Deep forward lunge",
            hipsY: 0.78,
            hipsOffset: [0, 0, 0.10],
            targets: {
                foot_l: { p: [0.13, 0.00, 0.39] },
                foot_r: { p: [-0.13, 0.00, -0.29] },
                hand_l: { p: [0.28, 0.72, 0.04] },
                hand_r: { p: [-0.28, 0.72, 0.04] }
            }
        },
        "Crouching": {
            description: "Low balanced crouch with hands forward",
            hipsY: 0.56,
            hipsOffset: [0, 0, -0.12],
            bones: {
                hips:{rx:0.24,ry:0,rz:0}, spine:{rx:0.10,ry:0,rz:-0.1207}, neck:{rx:-0.10,ry:0,rz:0}
            },
            targets: {
                foot_l: { p: [0.15, 0.00, 0.03] },
                foot_r: { p: [-0.15, 0.00, 0.03] },
                hand_l: { p: [0.18, 0.55, 0.30] },
                hand_r: { p: [-0.18, 0.55, 0.30] }
            }
        },
        "Seated": {
            description: "Upright seated pose with feet forward",
            hipsY: 0.64,
            hipsOffset: [0, 0, -0.08],
            targets: {
                foot_l: { p: [0.13, 0.00, 0.40] },
                foot_r: { p: [-0.13, 0.00, 0.40] },
                hand_l: { p: [0.22, 0.60, 0.23] },
                hand_r: { p: [-0.22, 0.60, 0.23] }
            }
        },
        "Kneeling": {
            description: "Low kneel with lower legs folded behind",
            hipsY: 0.45,
            targets: {
                foot_l: { p: [0.13, 0.00, -0.20], foot: [0, 0, -1] },
                foot_r: { p: [-0.13, 0.00, -0.20], foot: [0, 0, -1] },
                hand_l: { p: [0.24, 0.44, 0.06] },
                hand_r: { p: [-0.24, 0.44, 0.06] }
            }
        },
        "Waving": {
            description: "Right hand raised in a wave",
            targets: {
                hand_l: { p: [0.30, 1.00, 0.03] },
                hand_r: { p: [-0.31, 1.58, 0.05] }
            }
        },
        "Pointing Forward": {
            description: "Right arm extended toward the camera/front",
            targets: {
                hand_l: { p: [0.30, 1.00, 0.03] },
                hand_r: { p: [-0.16, 1.25, 0.42] }
            }
        },
        "Arms Raised": {
            description: "Both hands lifted in a celebratory V",
            targets: {
                hand_l: { p: [0.33, 1.62, 0.03] },
                hand_r: { p: [-0.33, 1.62, 0.03] }
            }
        },
        "Hands on Hips": {
            description: "Confident akimbo stance",
            targets: {
                foot_l: { p: [0.18, 0.00, 0.00] },
                foot_r: { p: [-0.18, 0.00, 0.00] },
                hand_l: { p: [0.25, 0.96, 0.06] },
                hand_r: { p: [-0.25, 0.96, 0.06] }
            }
        },
        "Guard / Boxing": {
            description: "Hands up protecting the face",
            targets: {
                foot_l: { p: [0.15, 0.00, 0.15] },
                foot_r: { p: [-0.15, 0.00, -0.10] },
                hand_l: { p: [0.15, 1.30, 0.25] },
                hand_r: { p: [-0.15, 1.30, 0.25] }
            }
        },
        "Dance / Contrapposto": {
            description: "Asymmetric expressive dance pose",
            hipsY: 0.97,
            targets: {
                foot_l: { p: [0.23, 0.00, 0.09] },
                foot_r: { p: [-0.08, 0.00, -0.03] },
                hand_l: { p: [0.28, 1.55, 0.05] },
                hand_r: { p: [-0.42, 1.15, 0.05] }
            }
        },
        "Contrapposto": {
            description: "Classic weight-shifted contrapposto stance",
            hipsY: 0.97,
            hipsOffset: [-0.03, 0, 0],
            bones: {
                hips: { rx: 0.0, ry: 0.04, rz: -0.06 },
                spine: { rx: 0.02, ry: -0.04, rz: 0.05 }
            },
            targets: {
                foot_l: { p: [0.16, 0.00, 0.10] },
                foot_r: { p: [-0.09, 0.00, -0.02] },
                hand_l: { p: [0.28, 0.86, 0.04] },
                hand_r: { p: [-0.26, 0.92, 0.08] }
            }
        },
        "Arms Crossed": {
            description: "Standing with arms folded across the chest",
            targets: {
                foot_l: { p: [0.11, 0.00, 0.00] },
                foot_r: { p: [-0.11, 0.00, 0.00] },
                hand_l: { p: [-0.11, 1.13, 0.22], pole: [0.55, -0.25, -0.35] },
                hand_r: { p: [0.11, 1.16, 0.24], pole: [-0.55, -0.25, -0.35] }
            }
        },
        "Hand Through Hair": {
            description: "One hand raised through the hair, relaxed stance",
            targets: {
                foot_l: { p: [0.12, 0.00, 0.02] },
                foot_r: { p: [-0.10, 0.00, -0.02] },
                hand_l: { p: [0.28, 0.88, 0.03] },
                hand_r: { p: [-0.09, 1.67, 0.04], pole: [-0.65, 0.35, -0.35] }
            }
        },
        "Lying": {
            description: "Reclining horizontal pose along the ground plane",
            hipsY: 0.18,
            bones: {
                hips: { rx: 0.08, ry: 0, rz: 1.48 },
                spine: { rx: 0, ry: 0, rz: -0.08 }
            },
            targets: {
                foot_l: { p: [0.82, 0.24, 0.06], pole: [0, 0.4, 1], foot: [0, 1, 0] },
                foot_r: { p: [0.86, 0.12, -0.02], pole: [0, 0.2, 1], foot: [0, 1, 0] },
                hand_l: { p: [0.05, 0.28, 0.12], pole: [-0.2, 1, 0.2] },
                hand_r: { p: [-0.62, 0.24, 0.12], pole: [-0.4, 0.2, 0.8] }
            }
        },
        "Swimming": {
            description: "Horizontal freestyle stroke with alternating flutter legs",
            hipsY: 0.78,
            bones: {
                hips:{rx:1.45,ry:0,rz:0}
            },
            targets: {
                foot_l: { p: [0.10, 0.77, -0.84], pole: [0, -1, 0], foot: [0, 0, -1] },
                foot_r: { p: [-0.11, 0.69, -0.84], pole: [0, -1, 0], foot: [0, 0, -1] },
                hand_l: { p: [0.16, 0.78, 0.96], pole: [0.15, -1, 0] },
                hand_r: { p: [-0.12, 0.55, 0.25], pole: [-0.55, -0.75, 0] }
            }
        }
    };

    var BUILTIN_POSE_CATEGORIES = {
        "T-Pose / Neutral": "Reference",
        "T-Pose": "Reference",
        "A-Pose / Relaxed": "Reference",
        "A-Pose": "Reference",
        "Attention": "Reference",
        "Walking": "Locomotion",
        "Running": "Locomotion",
        "Lunge": "Locomotion",
        "Crouching": "Floor and seated",
        "Seated": "Floor and seated",
        "Kneeling": "Floor and seated",
        "Lying": "Floor and seated",
        "Swimming": "Floor and seated",
        "Waving": "Gestures and action",
        "Pointing Forward": "Gestures and action",
        "Arms Raised": "Gestures and action",
        "Hands on Hips": "Gestures and action",
        "Arms Crossed": "Gestures and action",
        "Hand Through Hair": "Gestures and action",
        "Guard / Boxing": "Gestures and action",
        "Contrapposto": "Gestures and action",
        "Dance / Contrapposto": "Gestures and action"
    };

    function findSkeletonBone(name) {
        return skeletonBones.find(function (bone) { return bone.name === name; }) || null;
    }

    function boneWorldPosition(bone) {
        return bone ? bone.getWorldPosition(new THREE.Vector3()) : null;
    }

    function measurePoseSkeleton() {
        skeletonBones.forEach(function (bone) { bone.updateMatrixWorld(true); });
        var hips = boneWorldPosition(findSkeletonBone("hips"));
        var neck = boneWorldPosition(findSkeletonBone("neck"));
        var shoulderL = boneWorldPosition(findSkeletonBone("shoulder_l"));
        var shoulderR = boneWorldPosition(findSkeletonBone("shoulder_r"));
        var footL = boneWorldPosition(findSkeletonBone("foot_l"));
        var footR = boneWorldPosition(findSkeletonBone("foot_r"));
        if (!hips || !neck || !shoulderL || !shoulderR || !footL || !footR) return null;

        // Pose targets are scene/anatomical coordinates: height above the
        // floor, lateral across the body, and horizontal forward/back. The
        // cervical spine naturally leans backward in the bind pose, so using
        // hips→neck directly as "up" contaminates forward targets with a
        // backward z component. Use world up for height and project the
        // shoulder axis onto the ground plane instead.
        var up = new THREE.Vector3(0, 1, 0);
        var left = shoulderL.clone().sub(shoulderR);
        left.addScaledVector(up, -left.dot(up));
        if (left.lengthSq() < 1e-8) left.set(1, 0, 0);
        left.normalize();
        var forward = new THREE.Vector3().crossVectors(left, up);
        if (forward.lengthSq() < 1e-8) forward.set(0, 0, 1);
        forward.normalize();
        var ground = footL.clone().add(footR).multiplyScalar(0.5);
        var hipHeight = Math.max(0.35, hips.clone().sub(ground).dot(up));
        return { ground, up, left, forward, scale: hipHeight / 0.9 };
    }

    function poseTargetPoint(ctx, xyz) {
        return ctx.ground.clone()
            .addScaledVector(ctx.left, xyz[0] * ctx.scale)
            .addScaledVector(ctx.up, xyz[1] * ctx.scale)
            .addScaledVector(ctx.forward, xyz[2] * ctx.scale);
    }

    function poseDirection(ctx, xyz) {
        return new THREE.Vector3()
            .addScaledVector(ctx.left, xyz[0])
            .addScaledVector(ctx.up, xyz[1])
            .addScaledVector(ctx.forward, xyz[2])
            .normalize();
    }

    function applyWorldRotationDelta(bone, worldDelta) {
        if (!bone || !bone.parent) return;
        bone.parent.updateMatrixWorld(true);
        var parentWorld = bone.parent.getWorldQuaternion(new THREE.Quaternion());
        var invParent = parentWorld.clone().invert();
        var localDelta = invParent.clone().multiply(worldDelta).multiply(parentWorld);
        bone.quaternion.multiplyQuaternions(localDelta, bone.quaternion);
        bone.updateMatrixWorld(true);
    }

    function rotateBoneSegment(bone, jointPosition, currentEnd, targetEnd) {
        var current = currentEnd.clone().sub(jointPosition);
        var desired = targetEnd.clone().sub(jointPosition);
        if (current.lengthSq() < 1e-8 || desired.lengthSq() < 1e-8) return;
        current.normalize();
        desired.normalize();
        var angle = current.angleTo(desired);
        if (angle < 1e-5) return;
        var axis = new THREE.Vector3().crossVectors(current, desired);
        if (axis.lengthSq() < 1e-8) return;
        axis.normalize();
        if (bone.parent) {
            var invRot = bone.parent.matrixWorld.clone().extractRotation(bone.parent.matrixWorld).invert();
            axis.transformDirection(invRot);
        }
        var delta = new THREE.Quaternion().setFromAxisAngle(axis.normalize(), angle);
        bone.quaternion.multiplyQuaternions(delta, bone.quaternion);
        bone.updateMatrixWorld(true);
    }

    function perpendicularVector(axis) {
        var seed = Math.abs(axis.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
        return new THREE.Vector3().crossVectors(axis, seed).normalize();
    }

    function solveTwoBoneIK(upperBone, lowerBone, effectorBone, targetPosition, poleDirection) {
        if (!upperBone || !lowerBone || !effectorBone) return false;
        upperBone.updateMatrixWorld(true);
        lowerBone.updateMatrixWorld(true);
        effectorBone.updateMatrixWorld(true);

        var rootPos = boneWorldPosition(upperBone);
        var midPos = boneWorldPosition(lowerBone);
        var endPos = boneWorldPosition(effectorBone);
        if (!rootPos || !midPos || !endPos) return false;

        var upperLen = rootPos.distanceTo(midPos);
        var lowerLen = midPos.distanceTo(endPos);
        if (upperLen < 1e-6 || lowerLen < 1e-6) return false;

        var toTarget = targetPosition.clone().sub(rootPos);
        var rawDistance = toTarget.length();
        if (rawDistance < 1e-6) return false;
        var axis = toTarget.clone().normalize();
        var maxReach = upperLen + lowerLen;
        var minReach = Math.abs(upperLen - lowerLen) + 1e-4;
        var distance = Math.max(minReach, Math.min(maxReach - 1e-4, rawDistance));
        var clampedTarget = rootPos.clone().addScaledVector(axis, distance);

        var projected = (upperLen * upperLen - lowerLen * lowerLen + distance * distance) / (2 * distance);
        var bendRadius = Math.sqrt(Math.max(0, upperLen * upperLen - projected * projected));
        var pole = poleDirection && poleDirection.lengthSq() > 1e-8
            ? poleDirection.clone().normalize()
            : perpendicularVector(axis);
        var poleProjected = pole.clone().addScaledVector(axis, -pole.dot(axis));
        if (poleProjected.lengthSq() < 1e-8) poleProjected = perpendicularVector(axis);
        poleProjected.normalize();

        var midTarget = rootPos.clone()
            .addScaledVector(axis, projected)
            .addScaledVector(poleProjected, bendRadius);

        rotateBoneSegment(upperBone, rootPos, midPos, midTarget);
        lowerBone.updateMatrixWorld(true);
        effectorBone.updateMatrixWorld(true);
        midPos = boneWorldPosition(lowerBone);
        endPos = boneWorldPosition(effectorBone);
        rotateBoneSegment(lowerBone, midPos, endPos, clampedTarget);
        effectorBone.updateMatrixWorld(true);
        return true;
    }

    function defaultPosePole(boneName, ctx) {
        var leftSide = /_l$/i.test(boneName);
        var outward = leftSide ? 1 : -1;
        if (/^hand_/i.test(boneName)) {
            return poseDirection(ctx, [outward * 0.65, -0.35, -0.65]);
        }
        return poseDirection(ctx, [outward * 0.12, 0.0, 1.0]);
    }

    function rotateBoneDirection(bone, currentDirection, desiredDirection) {
        var current = currentDirection.clone().normalize();
        var desired = desiredDirection.clone().normalize();
        var angle = current.angleTo(desired);
        if (angle < 1e-5) return;
        var axis = new THREE.Vector3().crossVectors(current, desired);
        if (axis.lengthSq() < 1e-8) axis = perpendicularVector(current);
        axis.normalize();
        applyWorldRotationDelta(bone, new THREE.Quaternion().setFromAxisAngle(axis, angle));
    }

    function orientPoseEffector(effector, referenceLocalDirection, desiredWorldDirection) {
        if (!effector || !referenceLocalDirection || !desiredWorldDirection) return;
        effector.updateMatrixWorld(true);
        var worldRotation = effector.getWorldQuaternion(new THREE.Quaternion());
        var current = referenceLocalDirection.clone().applyQuaternion(worldRotation).normalize();
        rotateBoneDirection(effector, current, desiredWorldDirection);
        effector.updateMatrixWorld(true);
    }

    function captureFootReferenceDirections(ctx) {
        var references = {};
        ["foot_l", "foot_r"].forEach(function (boneName) {
            var foot = findSkeletonBone(boneName);
            if (!foot) return;
            foot.updateMatrixWorld(true);
            var worldRotation = foot.getWorldQuaternion(new THREE.Quaternion());
            // There are no toe bones in the bundled rigs. Treat the rest-pose
            // forward direction as the foot's forward axis and convert it into
            // foot-local space so orientation can be restored after leg IK.
            references[boneName] = ctx.forward.clone()
                .applyQuaternion(worldRotation.clone().invert())
                .normalize();
        });
        return references;
    }

    function orientPoseFeet(preset, ctx, footReferences) {
        ["foot_l", "foot_r"].forEach(function (boneName) {
            var spec = preset.targets && preset.targets[boneName];
            var foot = spec && findSkeletonBone(boneName);
            if (!foot || !footReferences[boneName]) return;
            var desired = poseDirection(ctx, spec.foot || [0, 0, 1]);
            orientPoseEffector(foot, footReferences[boneName], desired);
        });
    }

    function validateBuiltinPoseTargets(name, ctx, preset) {
        var validation = {
            pose: name,
            target_count: 0,
            max_error: 0,
            max_error_units: 0,
            targets: {}
        };
        Object.keys((preset && preset.targets) || {}).forEach(function (boneName) {
            var spec = preset.targets[boneName];
            var effector = findSkeletonBone(boneName);
            if (!effector) {
                validation.targets[boneName] = { ok: false, missing: true };
                return;
            }
            var expected = poseTargetPoint(ctx, spec.p);
            var actual = boneWorldPosition(effector);
            var error = actual ? actual.distanceTo(expected) : Infinity;
            var units = error / ctx.scale;
            validation.target_count++;
            validation.max_error = Math.max(validation.max_error, error);
            validation.max_error_units = Math.max(validation.max_error_units, units);
            validation.targets[boneName] = {
                ok: units < 0.025,
                error: +error.toFixed(5),
                error_units: +units.toFixed(5),
                expected: expected.toArray().map(function (v) { return +v.toFixed(4); }),
                actual: actual ? actual.toArray().map(function (v) { return +v.toFixed(4); }) : null
            };
        });
        validation.ok = validation.target_count === 0 || validation.max_error_units < 0.025;
        return validation;
    }

    function solvePoseEffector(boneName, effector, target, spec, ctx) {
        var side = /_l$/i.test(boneName) ? "l" : "r";
        var upperName = /^hand_/i.test(boneName) ? "upperarm_" + side : "thigh_" + side;
        var lowerName = /^hand_/i.test(boneName) ? "forearm_" + side : "shin_" + side;
        var upper = findSkeletonBone(upperName);
        var lower = findSkeletonBone(lowerName);
        var pole = spec.pole ? poseDirection(ctx, spec.pole) : defaultPosePole(boneName, ctx);
        if (solveTwoBoneIK(upper, lower, effector, target, pole)) return;
        solveDynamicIK(effector, target, spec.chain || 2, spec.iterations || 24);
    }

    function applyManualPoseBones(preset) {
        if (!preset.bones) return;
        skeletonBones.forEach(function (bone) {
            var data = preset.bones[bone.name];
            if (data) {
                bone.rotation.set(data.rx, data.ry, data.rz);
                bone.updateMatrixWorld(true);
            }
        });
    }

    function applyBuiltinPose(name) {
        var preset = BUILTIN_POSES[name];
        if (!preset || skeletonBones.length === 0) return;

        // Presets are complete poses, not deltas layered over whatever pose is
        // currently loaded. Reset first so repeated application is deterministic.
        resetAllBones();
        var ctx = measurePoseSkeleton();
        if (!ctx) {
            if (typeof showStatus === "function") showStatus("Pose preset requires the standard body rig", "error");
            return;
        }

        var hips = findSkeletonBone("hips");
        var orig = hips && originalTransforms[hips.uuid];
        if (orig && preset.hipsY) {
            hips.position.y = orig.py * preset.hipsY;
            hips.updateMatrixWorld(true);
        }
        if (orig && preset.hipsOffset) {
            hips.position.x = orig.px + preset.hipsOffset[0] * ctx.scale;
            hips.position.z = orig.pz + preset.hipsOffset[2] * ctx.scale;
            if (!preset.hipsY) hips.position.y = orig.py + preset.hipsOffset[1] * ctx.scale;
            hips.updateMatrixWorld(true);
        }

        var footReferences = captureFootReferenceDirections(ctx);
        applyManualPoseBones(preset);

        POSE_SOLVER_ORDER.forEach(function (boneName) {
            var spec = preset.targets && preset.targets[boneName];
            var effector = spec && findSkeletonBone(boneName);
            if (!effector) return;
            var target = poseTargetPoint(ctx, spec.p);
            solvePoseEffector(boneName, effector, target, spec, ctx);
        });

        orientPoseFeet(preset, ctx, footReferences);
        propagateBoneChange();
        syncIKTargets();
        updateSlidersFromBone();
        lastBuiltinPoseValidation = validateBuiltinPoseTargets(name, ctx, preset);
        if (typeof showStatus === "function") showStatus("Pose '" + name + "' applied!");
        return lastBuiltinPoseValidation;
    }

    function persistData() {
        try {
            localStorage.setItem("CharacterDesigner_SavedPoses_v1", JSON.stringify(savedPoses));
            localStorage.setItem("CharacterDesigner_SavedGroups_v1", JSON.stringify(savedGroups));
        } catch (e) {
            console.error("[SkeletonRig] Failed to save to localStorage:", e);
        }
    }

    function loadPersistedData() {
        try {
            var p = localStorage.getItem("CharacterDesigner_SavedPoses_v1");
            var g = localStorage.getItem("CharacterDesigner_SavedGroups_v1");
            if (p) savedPoses = JSON.parse(p);
            if (g) savedGroups = JSON.parse(g);
            console.log("[SkeletonRig] Data loaded successfully.");
        } catch (e) {
            console.warn("[SkeletonRig] Error loading saved data:", e);
        }
    }

    function saveCurrentPose(poseName) {
        if (!currentModelName || skeletonBones.length === 0) return;
        if (!savedPoses[currentModelName]) savedPoses[currentModelName] = {};

        var poseData = {};
        // Poses save the entire skeleton state for easier reuse.
        skeletonBones.forEach(function (bone) {
            poseData[bone.name] = {
                px: bone.position.x, py: bone.position.y, pz: bone.position.z,
                rx: bone.rotation.x, ry: bone.rotation.y, rz: bone.rotation.z,
                order: bone.rotation.order || "XYZ",
                sx: bone.scale.x,    sy: bone.scale.y,    sz: bone.scale.z
            };
        });

        savedPoses[currentModelName][poseName] = poseData;
        persistData();
        if (typeof showStatus === "function") showStatus("Pose '" + poseName + "' saved!");
        updatePoseLibraryUI();
    }

    function applyPose(poseName) {
        if (!currentModelName || !savedPoses[currentModelName]) return;
        var poseData = savedPoses[currentModelName][poseName];
        if (!poseData) return;

        skeletonBones.forEach(function (bone) {
            var data = poseData[bone.name];
            if (data) {
                bone.position.set(data.px, data.py, data.pz);
                bone.rotation.set(data.rx, data.ry, data.rz);
                bone.scale.set(data.sx, data.sy, data.sz);
                bone.updateMatrixWorld(true);
            }
        });

        propagateBoneChange();
        syncIKTargets();
        updateSlidersFromBone();
        if (typeof showStatus === "function") showStatus("Pose '" + poseName + "' applied!");
    }

    function saveBoneGroup(groupName) {
        if (!currentModelName || selectedBonesGroup.length === 0) {
            if (typeof showStatus === "function") showStatus("Select bones using Shift+Click first!", "error");
            return;
        }
        if (!savedGroups[currentModelName]) savedGroups[currentModelName] = {};

        var names = selectedBonesGroup.map(function(b) { return b.name; });
        savedGroups[currentModelName][groupName] = names;
        persistData();
        if (typeof showStatus === "function") showStatus("Group '" + groupName + "' saved!");
        updatePoseLibraryUI();
    }

    function selectBoneGroup(groupName) {
        if (!currentModelName || !savedGroups[currentModelName]) return;
        var names = savedGroups[currentModelName][groupName];
        if (!names) return;

        deselectBone();

        skeletonBones.forEach(function(bone) {
            if (names.includes(bone.name)) {
                selectedBonesGroup.push(bone);
                jointHelpers.forEach(function(jh) {
                    if (jointToBoneMap.get(jh) === bone) jh.material.color.setHex(COLORS.jointSelected);
                });
            }
        });

        if (selectedBonesGroup.length > 0) {
            selectedBone = selectedBonesGroup[selectedBonesGroup.length - 1]; // Primary bone for the gizmo
            if (transformCtrl) transformCtrl.attach(selectedBone);
            showBoneLabel("Group: " + groupName);
            showBoneControlPanel();
            updateBoneSelector();
        }
    }

    function createPoseLibraryPanel() {
        if (document.getElementById("pose-library-panel")) return;

        var panel = document.createElement("div");
        panel.id = "pose-library-panel";
        panel.className = "pose-library-panel";
        panel.innerHTML = 
            '<div class="plp-header">Pose library</div>' +
            '<div class="plp-section">' +
                '<div class="plp-title">Bone groups (Shift+Click)</div>' +
                '<div class="plp-input-row">' +
                    '<input type="text" id="plp-group-input" placeholder="e.g. Right arm" autocomplete="off" />' +
                    '<button id="plp-save-group-btn" title="Save selected bones">Save</button>' +
                '</div>' +
                '<ul id="plp-group-list" class="plp-list"></ul>' +
            '</div>' +
            '<div class="plp-section" style="border-bottom:none;">' +
                '<div class="plp-title">Poses (full body)</div>' +
                '<div class="plp-input-row">' +
                    '<input type="text" id="plp-pose-input" placeholder="e.g. Closed fist" autocomplete="off" />' +
                    '<button id="plp-save-pose-btn" title="Save current pose">Save</button>' +
                '</div>' +
                '<div class="plp-input-row plp-filter-row">' +
                    '<input type="text" id="plp-pose-filter" placeholder="Filter poses…" autocomplete="off" />' +
                '</div>' +
                '<ul id="plp-pose-list" class="plp-list plp-pose-list"></ul>' +
            '</div>' +
            '<div class="bcp-global-row">' +
                '<div class="plp-title">GLOBAL POSITIONING</div>' +
                '<div class="plp-input-row">' +
                    '<button class="bcp-global-btn" id="plp-global-move-btn" style="flex:1;">\u2726 Move</button>' +
                    '<button class="bcp-global-btn" id="plp-global-rotate-btn" style="flex:1;">\u21BB Rotate</button>' +
                '</div>' +
            '</div>';

        document.body.appendChild(panel);

        panel.addEventListener("pointerdown", function (e) { e.stopPropagation(); });
        panel.addEventListener("mousedown", function (e) { e.stopPropagation(); });

        document.getElementById("plp-save-group-btn").addEventListener("click", function() {
            var input = document.getElementById("plp-group-input");
            var name = input.value.trim() || ("Group " + Math.floor(Math.random() * 1000));
            saveBoneGroup(name);
            input.value = "";
        });

        document.getElementById("plp-save-pose-btn").addEventListener("click", function() {
            var input = document.getElementById("plp-pose-input");
            var name = input.value.trim() || ("Pose " + Math.floor(Math.random() * 1000));
            saveCurrentPose(name);
            input.value = "";
        });

        document.getElementById("plp-pose-filter").addEventListener("input", function() {
            updatePoseLibraryUI();
        });

        document.getElementById("plp-global-move-btn").addEventListener("click", function() {
            toggleGlobalMove("translate");
        });
        document.getElementById("plp-global-rotate-btn").addEventListener("click", function() {
            toggleGlobalMove("rotate");
        });

        // Populate built-ins immediately. Model activation can finish before
        // the panel exists, and the pose tab previously stayed empty until the
        // user typed in the filter or changed another library control.
        updatePoseLibraryUI();
    }

    function toggleGlobalMove(mode) {
        if (isGlobalMoveEnabled && globalMoveMode === mode) {
            // Disable if already in the same mode
            isGlobalMoveEnabled = false;
        } else {
            isGlobalMoveEnabled = true;
            globalMoveMode = mode;
        }
        
        var btnMove = document.getElementById("plp-global-move-btn");
        var btnRot  = document.getElementById("plp-global-rotate-btn");
        
        if (btnMove) btnMove.classList.toggle("active", isGlobalMoveEnabled && globalMoveMode === "translate");
        if (btnRot)  btnRot.classList.toggle("active",  isGlobalMoveEnabled && globalMoveMode === "rotate");

        if (isGlobalMoveEnabled) {
            if (activeItem && activeItem.root && transformCtrl) {
                transformCtrl.attach(activeItem.root);
                transformCtrl.setMode(globalMoveMode);
                if (typeof showStatus === "function") 
                    showStatus("Whole-character " + (mode === "translate" ? "Move" : "Rotate") + " mode");
            }
        } else {
            if (selectedBone && transformCtrl) {
                transformCtrl.attach(selectedBone);
                transformCtrl.setMode(currentMode);
            } else if (transformCtrl) {
                transformCtrl.detach();
            }
            if (typeof showStatus === "function") showStatus("Returning to bone mode");
        }
    }

    function toggleUIVisibility() {
        isUIVisible = !isUIVisible;
        var ids = ["bone-control-panel", "pose-library-panel", "skeleton-badge", "bone-label", "layout-adjuster"];
        ids.forEach(function(id) {
            var el = document.getElementById(id);
            if (el) el.classList.toggle("ui-hidden", !isUIVisible);
        });
        if (typeof showStatus === "function") showStatus("Interface " + (isUIVisible ? "visible" : "hidden (press H to restore)"));
    }

    function updatePoseLibraryUI() {
        var panel = document.getElementById("pose-library-panel");
        if (!panel) return;

        // Reveal the panel only when the POSE tab is active
        if (isSkeletonActive && currentSkeletonTab === "pose") {
            collapseLensForCompactPanels();
            panel.classList.add("active");
        } else {
            panel.classList.remove("active");
        }

        var gList = document.getElementById("plp-group-list");
        var pList = document.getElementById("plp-pose-list");
        if (!gList || !pList) return;

        gList.innerHTML = "";
        pList.innerHTML = "";

        if (currentModelName) {
            var groups = savedGroups[currentModelName] || {};
            Object.keys(groups).forEach(function(gName) {
                var li = document.createElement("li");
                var nameSpan = document.createElement("span");
                nameSpan.className = "plp-item-name";
                nameSpan.title = gName;
                nameSpan.textContent = gName;
                var applyBtn = document.createElement("button");
                applyBtn.className = "plp-btn plp-apply";
                applyBtn.textContent = "Select";
                applyBtn.addEventListener("click", function() { selectBoneGroup(gName); });
                var delBtn = document.createElement("button");
                delBtn.className = "plp-btn plp-del";
                delBtn.textContent = "X";
                delBtn.addEventListener("click", function() {
                    delete savedGroups[currentModelName][gName];
                    persistData();
                    updatePoseLibraryUI();
                });
                li.appendChild(nameSpan);
                li.appendChild(applyBtn);
                li.appendChild(delBtn);
                gList.appendChild(li);
            });

            var poseFilter = (document.getElementById("plp-pose-filter")?.value || "").trim().toLowerCase();
            var grouped = {};
            Object.keys(BUILTIN_POSES).forEach(function(pName) {
                var preset = BUILTIN_POSES[pName];
                var haystack = (pName + " " + (preset.description || "") + " " + (BUILTIN_POSE_CATEGORIES[pName] || "")).toLowerCase();
                if (poseFilter && haystack.indexOf(poseFilter) === -1) return;
                var category = BUILTIN_POSE_CATEGORIES[pName] || "Built-in";
                if (!grouped[category]) grouped[category] = [];
                grouped[category].push(pName);
            });
            Object.keys(grouped).forEach(function(category) {
                var heading = document.createElement("li");
                heading.className = "plp-category";
                heading.textContent = category;
                pList.appendChild(heading);
                grouped[category].forEach(function(pName) {
                    var preset = BUILTIN_POSES[pName];
                    var li = document.createElement("li");
                    li.className = "plp-builtin-pose";
                    var nameSpan = document.createElement("span");
                    nameSpan.className = "plp-item-name";
                    nameSpan.title = preset.description || "Built-in pose";
                    nameSpan.textContent = pName;
                    var applyBtn = document.createElement("button");
                    applyBtn.className = "plp-btn plp-apply";
                    applyBtn.textContent = "Apply";
                    applyBtn.addEventListener("click", function() { applyBuiltinPose(pName); });
                    li.appendChild(nameSpan);
                    li.appendChild(applyBtn);
                    pList.appendChild(li);
                });
            });

            var poses = savedPoses[currentModelName] || {};
            if (Object.keys(poses).length > 0) {
                var savedHeading = document.createElement("li");
                savedHeading.className = "plp-category";
                savedHeading.textContent = "Saved poses";
                pList.appendChild(savedHeading);
            }
            Object.keys(poses).forEach(function(pName) {
                var li = document.createElement("li");
                var nameSpan = document.createElement("span");
                nameSpan.className = "plp-item-name";
                nameSpan.title = pName;
                nameSpan.textContent = pName;
                var applyBtn = document.createElement("button");
                applyBtn.className = "plp-btn plp-apply";
                applyBtn.textContent = "Apply";
                applyBtn.addEventListener("click", function() { applyPose(pName); });
                var delBtn = document.createElement("button");
                delBtn.className = "plp-btn plp-del";
                delBtn.textContent = "X";
                delBtn.addEventListener("click", function() {
                    delete savedPoses[currentModelName][pName];
                    persistData();
                    updatePoseLibraryUI();
                });
                li.appendChild(nameSpan);
                li.appendChild(applyBtn);
                li.appendChild(delBtn);
                pList.appendChild(li);
            });
        }
    }

    function metadataNumber(value) {
        return +value.toFixed(5);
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

    function getPoseMetadata() {
        if (!isSkeletonActive || skeletonBones.length === 0) {
            return { active: false, bone_count: 0, bones: [] };
        }
        return {
            active: true,
            model: currentModelName,
            bone_count: skeletonBones.length,
            ik_enabled: isIKEnabled,
            bones: skeletonBones.map(function (bone) {
                return {
                    name: bone.name || bone.uuid,
                    parent: bone.parent && bone.parent.isBone ? (bone.parent.name || bone.parent.uuid) : null,
                    position: vectorMetadata(bone.position),
                    quaternion: quaternionMetadata(bone.quaternion),
                    scale: vectorMetadata(bone.scale)
                };
            })
        };
    }

    function applyPoseMetadata(rig) {
        if (!rig || !Array.isArray(rig.bones) || skeletonBones.length === 0) return false;
        var byName = new Map(skeletonBones.map(function (bone) { return [bone.name || bone.uuid, bone]; }));
        var applied = 0;
        rig.bones.forEach(function (data) {
            var bone = byName.get(data.name);
            if (!bone) return;
            if (Array.isArray(data.position) && data.position.length >= 3) bone.position.fromArray(data.position.slice(0, 3));
            if (Array.isArray(data.quaternion) && data.quaternion.length >= 4) bone.quaternion.fromArray(data.quaternion.slice(0, 4));
            if (Array.isArray(data.scale) && data.scale.length >= 3) bone.scale.fromArray(data.scale.slice(0, 3));
            applied++;
        });
        if (!applied) return false;
        if (currentModel) currentModel.updateMatrixWorld(true);
        skeletonBones.forEach(function (bone) { bone.updateMatrixWorld(true); });
        forceSkeletonUpdate();
        if (selectedBone) updateSlidersFromBone();
        return true;
    }

    function withoutHelpers(draw) {
        var objects = [];
        [transformCtrl, skeletonGroup, ikTargetGroup].forEach(function(obj) {
            if (obj && objects.indexOf(obj) === -1) objects.push(obj);
        });
        var states = objects.map(function(obj) { return obj.visible; });
        objects.forEach(function(obj) { obj.visible = false; });
        try {
            return draw();
        } finally {
            objects.forEach(function(obj, i) { obj.visible = states[i]; });
        }
    }

    function applyEstimatedPose(estimate) {
        if (!estimate || !estimate.keypoints || skeletonBones.length === 0) {
            return { ok: false, reason: "No skeleton or keypoints available" };
        }
        var evidenceNames = [
            "nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip",
            "left_elbow", "right_elbow", "left_wrist", "right_wrist",
            "left_knee", "right_knee", "left_ankle", "right_ankle"
        ];
        var usableEvidence = evidenceNames.filter(function (name) {
            var pt = estimate.keypoints[name];
            return Array.isArray(pt) && pt.length >= 3 && Number(pt[2]) >= 0.25;
        }).length;
        if (usableEvidence < 2) {
            return { ok: false, reason: "No usable pose keypoints detected" };
        }
        var ctx = measurePoseSkeleton();
        if (!ctx) {
            return { ok: false, reason: "Pose matching requires the standard mannequin rig" };
        }
        var previousBoneStates = skeletonBones.map(function (bone) {
            return {
                bone: bone,
                position: bone.position.clone(),
                quaternion: bone.quaternion.clone(),
                scale: bone.scale.clone()
            };
        });
        var restorePreviousPose = function () {
            previousBoneStates.forEach(function (state) {
                state.bone.position.copy(state.position);
                state.bone.quaternion.copy(state.quaternion);
                state.bone.scale.copy(state.scale);
            });
            forceSkeletonUpdate();
            updateSkeletonVisualization();
            updateSlidersFromBone();
        };
        resetAllBones(true);
        ctx = measurePoseSkeleton() || ctx;
        var imageWidth = Number(estimate.width) || 0;
        var imageHeight = Number(estimate.height) || 0;
        var imageAspect = imageWidth > 0 && imageHeight > 0 ? imageWidth / imageHeight : 1;
        var kps = {};
        Object.keys(estimate.keypoints).forEach(function (name) {
            var pt = estimate.keypoints[name];
            kps[name] = Array.isArray(pt) ? [pt[0] * imageAspect, pt[1], pt[2]] : pt;
        });
        var hasKp = function (name, minConf) {
            var pt = kps[name];
            return !!(pt && pt.length >= 3 && pt[2] >= (minConf || 0.3));
        };
        var ls = hasKp("left_shoulder", 0.25) ? kps.left_shoulder : null;
        var rs = hasKp("right_shoulder", 0.25) ? kps.right_shoulder : null;
        var lh = hasKp("left_hip", 0.25) ? kps.left_hip : null;
        var rh = hasKp("right_hip", 0.25) ? kps.right_hip : null;

        var sMidX = ls && rs ? 0.5 * (ls[0] + rs[0]) : (ls ? ls[0] : (rs ? rs[0] : 0.5 * imageAspect));
        var sMidY = ls && rs ? 0.5 * (ls[1] + rs[1]) : (ls ? ls[1] : (rs ? rs[1] : 0.3));
        var hMidX = lh && rh ? 0.5 * (lh[0] + rh[0]) : (lh ? lh[0] : (rh ? rh[0] : sMidX));
        var hMidY = lh && rh ? 0.5 * (lh[1] + rh[1]) : (lh ? lh[1] : (rh ? rh[1] : sMidY + 0.28));

        var torsoPx = Math.max(0.08, Math.hypot(hMidX - sMidX, hMidY - sMidY));
        var pxToWorld = (0.52 * ctx.scale) / torsoPx;
        var hipWorld = boneWorldPosition(findSkeletonBone("hips")) || poseTargetPoint(ctx, [0, 0.9, 0]);

        // COCO keypoint names are anatomical. Image-x and camera depth project
        // differently onto body axes as the person turns. Split both by estimated
        // yaw; widely separated reversed shoulders indicate a rear three-quarter
        // view, while nearly overlapping shoulders in profiles are left as noise.
        var projectionYawDeg = Math.max(-180, Math.min(180, Number(estimate.yaw_deg) || 0));
        var shoulderSpanRatio = ls && rs ? (ls[0] - rs[0]) / torsoPx : 0;
        if (Math.abs(shoulderSpanRatio) >= 0.2 && shoulderSpanRatio < 0 && Math.abs(projectionYawDeg) < 90) {
            var rearSign = projectionYawDeg < 0 ? -1 : 1;
            projectionYawDeg = rearSign * (180 - Math.abs(projectionYawDeg));
        }
        var projectionYawRad = THREE.MathUtils.degToRad(projectionYawDeg);
        var lateralWeight = Math.cos(projectionYawRad);
        var forwardWeight = Math.sin(projectionYawRad);
        var depthLateralWeight = -Math.sin(projectionYawRad);
        var depthForwardWeight = Math.cos(projectionYawRad);
        var toWorldTarget = function (pt, zValue, isCameraDepth) {
            var dx = (pt[0] - hMidX) * pxToWorld;
            var dy = (hMidY - pt[1]) * pxToWorld;
            var zWorld = (zValue || 0) * ctx.scale;
            var zLeft = isCameraDepth ? zWorld * depthLateralWeight : 0;
            var zForward = isCameraDepth ? zWorld * depthForwardWeight : zWorld;
            return hipWorld.clone()
                .addScaledVector(ctx.left, dx * lateralWeight + zLeft)
                .addScaledVector(ctx.up, dy)
                .addScaledVector(ctx.forward, dx * forwardWeight + zForward);
        };

        var hipsBone = findSkeletonBone("hips");
        var yawRad = projectionYawRad;
        var torsoAdjusted = false;
        if (hipsBone && Math.abs(yawRad) > 0.03) {
            applyWorldRotationDelta(hipsBone, new THREE.Quaternion().setFromAxisAngle(ctx.up, yawRad));
            torsoAdjusted = true;
        }
        var spineBone = findSkeletonBone("spine") || findSkeletonBone("chest");
        var leanRad = THREE.MathUtils.degToRad(Math.max(-30, Math.min(30, Number(estimate.torso_lean_deg) || 0)));
        if (spineBone && Math.abs(leanRad) > 0.02) {
            applyWorldRotationDelta(spineBone, new THREE.Quaternion().setFromAxisAngle(ctx.forward, -leanRad * 0.6));
            torsoAdjusted = true;
        }
        ctx = measurePoseSkeleton() || ctx;

        var kpZ = (estimate && estimate.keypoints_z) || {};
        var appliedLimbs = 0;
        var solveLimb = function (upperName, lowerName, effName, midKpName, endKpName, defaultPole, forwardBias) {
            if (!hasKp(midKpName, 0.25) || !hasKp(endKpName, 0.25)) return;
            var upper = findSkeletonBone(upperName);
            var lower = findSkeletonBone(lowerName);
            var eff = findSkeletonBone(effName);
            if (!upper || !lower || !eff) return;
            var endHasCameraDepth = Number.isFinite(kpZ[endKpName]);
            var midHasCameraDepth = Number.isFinite(kpZ[midKpName]);
            var endZ = endHasCameraDepth ? kpZ[endKpName] : forwardBias;
            var midZ = midHasCameraDepth ? kpZ[midKpName] : forwardBias * 0.5;
            var endTarget = toWorldTarget(kps[endKpName], endZ, endHasCameraDepth);
            var midPt = toWorldTarget(kps[midKpName], midZ, midHasCameraDepth);
            var rootPos = boneWorldPosition(upper);
            var pole = rootPos ? midPt.clone().sub(rootPos).add(defaultPole.clone().multiplyScalar(0.35)) : defaultPole;
            if (pole.lengthSq() < 1e-6) pole = defaultPole;
            if (solveTwoBoneIK(upper, lower, eff, endTarget, pole.normalize())) {
                appliedLimbs++;
            }
        };

        solveLimb("upperarm_l", "forearm_l", "hand_l", "left_elbow", "left_wrist", poseDirection(ctx, [0.5, -0.2, -0.6]), 0.12);
        solveLimb("upperarm_r", "forearm_r", "hand_r", "right_elbow", "right_wrist", poseDirection(ctx, [-0.5, -0.2, -0.6]), 0.12);
        solveLimb("thigh_l", "shin_l", "foot_l", "left_knee", "left_ankle", poseDirection(ctx, [0.1, 0.0, 1.0]), 0.04);
        solveLimb("thigh_r", "shin_r", "foot_r", "right_knee", "right_ankle", poseDirection(ctx, [-0.1, 0.0, 1.0]), 0.04);

        var headBone = findSkeletonBone("head");
        var headAdjusted = false;
        if (headBone && hasKp("nose", 0.35)) {
            var noseOffset = (kps.nose[0] - sMidX) * 2.2;
            var headYaw = Math.max(-0.55, Math.min(0.55, -noseOffset));
            if (Math.abs(headYaw) > 0.03) {
                applyWorldRotationDelta(headBone, new THREE.Quaternion().setFromAxisAngle(ctx.up, headYaw));
                headAdjusted = true;
            }
        }

        if (appliedLimbs === 0 && !torsoAdjusted && !headAdjusted) {
            restorePreviousPose();
            return { ok: false, reason: "The detected pose did not contain enough usable body keypoints" };
        }
        forceSkeletonUpdate();
        updateSkeletonVisualization();
        updateSlidersFromBone();
        if (typeof window.CharacterDesignerSceneChanged === "function") {
            window.CharacterDesignerSceneChanged();
        }
        return {
            ok: true,
            applied_limbs: appliedLimbs,
            yaw_deg: estimate.yaw_deg || 0,
            facing: estimate.facing || "front"
        };
    }

    // ============================================================
    // API GLOBAL
    // ============================================================
    window.SkeletonRig = {
        withoutHelpers: withoutHelpers,
        hide: hideOverlay,
        show: showOverlay,
        toggle: toggleSkelVisibility,
        setMode: setMode,
        resetAll: resetAllBones,
        getBuiltinPoseNames: function () { return Object.keys(BUILTIN_POSES); },
        applyBuiltinPose: applyBuiltinPose,
        applyEstimatedPose: applyEstimatedPose,
        getLastBuiltinPoseValidation: function () { return lastBuiltinPoseValidation; },
        isVisible: function () { return isSkelVisualEnabled; },
        isActive: function () { return isSkeletonActive; },
        hasScannedModel: function (object3D) { return scannedModels.has(object3D); },
        getPoseMetadata: getPoseMetadata,
        applyPoseMetadata: applyPoseMetadata
    };

    // ============================================================
    // ANIMATION LOOP
    // ============================================================

    function injectIntoRenderLoop() {
        // Instead of replacing the global requestAnimationFrame,
        // use a dedicated loop running alongside the Three.js loop.
        // This avoids race conditions with the main renderer.
        (function skelLoop() {
            window.requestAnimationFrame(skelLoop);
            updateSkeletonVisualization();
        })();
    }

    // ============================================================
    // INITIALIZATION
    // ============================================================

    function init() {
        console.log("[SkeletonRig] Module v3 initialized.");
        loadPersistedData();
        injectIntoRenderLoop();
        setupActiveItemTracking();
        hookIntoClearScene();
        hookIntoObjectRemoval();
        setupEventListeners();
        initStackingManagement();
        createLayoutControls();
        createPoseLibraryPanel();

        // Keyboard Shortcuts
        window.addEventListener("keydown", function(e) {
            if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
            
            var key = e.key.toLowerCase();
            if (key === "h") {
                toggleUIVisibility();
            } else if (key === "escape") {
                deselectBone();
            }
        });

    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        setTimeout(init, 100);
    }

})();
