# AinForge

Model, sculpt, and animate in 3D on an Android phone.

AinForge is a 3D creation app built for phones first. It will be online: Discord sign-in, cloud projects, and a gallery where finished work can be published for other creators to see and download. Discord sign-in, cloud projects (Phase 1B), and the public gallery (Phase 3B) are built in code. The auth/projects backend is deployed; the gallery backend is built local and not deployed yet, so gallery browsing/publishing will not work in a build until it is deployed and the admin Discord ID is set on the server.

the reference editor is the reference for what tools creators expect. AinForge uses the same kinds of systems, written from scratch in Rust and sized for a phone GPU. It is not a the reference editor port and it does not copy the reference editor code.

## Status

Phase 0 passed its phone test on the OPPO A3x. Phase 1A code is in: add primitives, move/rotate/scale gizmo, outliner with rename/duplicate/delete/hide/parent, undo/redo, save and open `.aforge` projects with autosave, viewport quality tiers (High / Balanced 75% / Performance 60% render resolution, UI always native), and export OBJ, glTF (.glb), and Roblox (.rbxmx). It has not passed its phone test yet, and there is no official APK to download. Phase 1B code is in (Discord sign-in, cloud projects, Worker backend in `server/`), backend deployed, sign-in passed on the phone. Phase 2 code is in: edit mode with vertex/edge/face tap and box selection, extrude, inset, bevel, loop cut, merge, fill, delete, a redo panel for operator numbers, and a mirror/array/subdivide/solidify modifier stack with apply. It has not passed its phone test yet. Phase 3A code is in: material library with per-object slots and face assignment, presets, embedded PNG/JPEG textures (picked from the `Download/AinForge/textures` folder; the app has no Java activity code, so there is no system photo picker yet), box-projected UVs, sun/point/spot lights with up to two shadow maps, and a Render button that saves a PNG (720p/1080p/1440p) to Downloads. Point lights do not cast shadows, glass blends without refraction, and render uses the camera object when one is present (Phase 4), else the viewport camera. Phase 3B gallery code is also in (browse, publish, like, follow, report, block, moderation queue in the app; gallery endpoints in `server/`), deployed with the admin account set; publish test pending on the phone. Neither Phase 3A nor 3B has passed its phone test. Phase 4 code is in: sculpt brushes (Draw, Smooth, Inflate, Flatten, Pinch with X/Y/Z symmetry, size/strength sliders, brush cursor, 50,000-vertex cap), keyframe animation on a timeline (play/pause, scrub, frame range, 24/30 fps, easing per key, autokey), camera objects with FOV/near/far, frustum gizmo and look-through, render/thumbnail from the camera, and animated glTF export. None of Phase 4 has passed its phone test yet. Phase 5 code is in: armature objects with Bones/Pose rig mode, vertex groups with weight assign and overlay, CPU skinning, shape keys with 0–1 sliders edited in Edit/Sculpt, bone and shape keyframes, glTF skin + morph export, and `.aforge` v5 (v1–v4 still load). It has not passed its phone test yet. Phase 6 code is in: curve objects (Curve/Circle/Spiral presets, Bezier points with Auto/Aligned/Free handles edited in Edit mode, bevel tube or extruded ribbon, taper), text objects in AinForge's own stroke font (lowercase shows as uppercase, unsupported characters are spaces, 128-character cap), Convert to Mesh, and material nodes (full-screen canvas, 11 node kinds, Marble/Checker/Gradient presets, real WGSL shading with per-graph cached pipelines and derivative bump), saved in `.aforge` v6 (v1–v5 still load). Node graphs are AinForge-native: OBJ/GLB/RBXMX bake one sample of the graph at UV center, so procedural patterns do not survive export; RBXMX curve/text exports as a Block placeholder sized to the shape. It has not passed its phone test yet.

The build order is in [ROADMAP.md](ROADMAP.md). How the app is put together is in [ARCHITECTURE.md](ARCHITECTURE.md). How to build it is in [BUILDING.md](BUILDING.md). Each phase ends with a test on a real phone (OPPO A3x, Adreno 610) before the next phase starts.

## What it will do

- Object mode: add primitives, move, rotate, and scale them with a gizmo, organize them in an outliner, undo and redo.
- Edit mode: select vertices, edges, and faces by tap or box. Extrude, inset, bevel, loop cut (through quad faces), merge, fill, delete, and move/rotate/scale the selection with the gizmo.
- Modifiers: mirror, array, subdivide, solidify. The base mesh stays untouched until you apply the stack.
- Materials and lights: base color, metallic, roughness, emissive, image textures, sun, point, and spot lights with shadow maps. Built in Phase 3A, phone test pending.
- Render: save a still image as PNG, with quality settings for low-end phones. Built in Phase 3A, phone test pending.
- Sculpt: Draw, Smooth, Inflate, Flatten, and Pinch brushes with symmetry and a vertex cap, built in Phase 4 (phone test pending). Sculpting moves existing vertices only; Make Sculptable (or Add > Sculpt Sphere) bakes a level-2 subdivision in one tap for denser clay; there is no remesh yet.
- Animation: keyframes for location/rotation/scale on a timeline with play, scrub, easing, and autokey on by default, Insert Key always available, stepper frame controls (no keyboard); camera objects with look-through and render-from-camera. Built in Phase 4, phone test pending.
- Curves, text, and material nodes: Bezier curve objects with point/handle editing, stroke-font text, and a node canvas whose graphs shade in real WGSL (caps: 256 curve points, 128 text characters, 64 nodes / 128 connections per material, 16 compiled node graphs at once). Built in Phase 6, phone test pending.
- Rigging and shape keys: armature bones (Bones/Pose sub-modes), weight assign-lite with color overlay, CPU skinning, shape keys edited in Edit/Sculpt, bone/shape keyframes. Built in Phase 5, phone test pending. Caps: 128 bones per armature, 32 shape keys, 4 bones per vertex, 50,000 deform vertices; shape sliders run 0–1 and there is no weight brush.
- Export: OBJ and glTF (.glb) carry the real edited shape, and GLB carries keyframe animation (sampled per frame), cameras, skins, and morph targets (with active modifiers on a deformed mesh, GLB bakes the deformed shape instead of skin/morph; unweighted vertices follow joint 0 in GLB); OBJ and Roblox (.rbxmx) export the pose at the current frame, and Roblox exports native Parts, so an edited mesh arrives there as its primitive Part placeholder for now.
- Online: Discord sign-in, cloud projects, public gallery (browse/publish/like/follow/report/block, moderation queue; code built local, gallery server not deployed yet, no direct messages), downloadable community assets.

## Later, with honest caps

Path tracing, fluid/smoke simulation, full Geometry Nodes, direct messages are planned for later phases, in an order picked after Phase 6 — not in the current build. Each comes with phone-sized limits: path tracing as an offline render tier with sample caps (never the live viewport), fluid/smoke on small capped grids, Geometry Nodes built incrementally after material nodes, direct messages only with report/block/moderation and young-user safety in place. Until then, viewport lighting is the real-time PBR path with shadow maps, the same trade mobile games make.

## Tech

Rust core, wgpu for Vulkan and GLES rendering, winit and android-activity for window and touch input, egui for the editor interface. C++ only if a library has no Rust equivalent or a measured bottleneck needs it.

Package name: `com.ainsoft.forge`. Target: arm64 and armv7 Android phones, landscape editor layout.

## License

Ainsoft custom license. You may use the app and distribute unmodified copies with the license, name, and logo unchanged. Modification is not allowed in this repo: no changed source, no derivative versions, no modified builds. Official releases come from kaizen only. See [LICENSE](LICENSE).
