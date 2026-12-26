# Roadmap

Build order for AinForge. Each phase ends with a test on a real phone (OPPO A3x, Adreno 610). The next phase starts after that test passes, not before.

Dates are not promised. Order is the commitment.

## Phase 0: Viewport

- [x] App opens in landscape, default cube on a grid, FPS counter
- [x] Touch orbit, two-finger pan, pinch zoom, tap to select
- [x] Axis gizmo, solid and wireframe shading
- [x] Phone test: smooth orbit, correct proportions, no stretch on rotate (passed on the OPPO A3x, 2026-12-25)

## Phase 1: Object mode and cloud projects

Phase 1A (local object mode) is built and awaiting its phone test.
Phase 1B (Discord sign-in and cloud sync) code is built local; backend deploy and phone test are still open.

- [x] Add cube, sphere, cylinder, cone, plane, torus
- [x] Move, rotate, scale gizmo that stays glued to the object while dragging
- [x] Outliner: rename, duplicate, delete, hide, parent
- [x] Viewport quality tiers (render resolution; Balanced default on Android, phone test pending)
- [x] Undo and redo for scene actions (add, delete, transform, rename, hide, parent)
- [x] Save and open `.aforge` projects, autosave
- [x] Export OBJ and glTF (.glb)
- [x] Export Roblox model (.rbxmx) as native Parts
- [x] Sign in with Discord and cloud project sync code (app + Worker backend in `server/`)
- [ ] Deploy backend, set Discord secret, phone test sign-in and cloud open on another phone (Phase 1B)
- [ ] Phone test: build a table and chair from primitives, save, reopen, export, open the .glb in another tool, import the .rbxmx in Roblox Studio

## Phase 2: Edit mode

Phase 2 code is built local and awaiting its phone test.

- [x] Vertex, edge, and face selection, tap and box select
- [x] Extrude, inset, bevel, loop cut, merge, fill, delete
- [x] Redo panel: change the numbers of the last extrude, inset, bevel, or loop cut after doing it
- [x] Modifiers: mirror, array, subdivide, solidify, with apply and remove
- [ ] Phone test: model a low-poly house with extrude and mirror, export it clean

## Phase 3: Materials, lights, render, gallery

Phase 3A (materials, lights, render) and Phase 3B (gallery) code are built local and awaiting phone tests. The gallery server endpoints are built local and not deployed yet; deploying them and setting the admin Discord ID come before a real gallery test.

- [x] Material slots: base color, metallic, roughness, emissive, image texture (Mat panel, presets, assign slot to selected faces in Edit mode)
- [x] Basic UV unwrap: box projection from the dominant face axis, OBJ `vt` and glTF `TEXCOORD_0`
- [x] Sun, point, and spot lights (first 8 visible shade; first 2 sun/spot cast shadow maps, point lights never cast)
- [x] Render a still image to PNG (720p/1080p/1440p, viewport camera), quality tiers scale resolution and shadow map size (512/1024/2048)
- [x] Publish models to the public gallery (app panel + server endpoints built local, not deployed; 512px thumbnail, .aforge payload, 20 items/account, 5 publishes/day, 512 KiB payload / 256 KiB thumbnail caps)
- [x] Browse and download community models, likes, follow creators (built local, not deployed; browse/download work signed out, .aforge opens as a copy; Phase 7 adds GLB import/append and `.aforge` append)
- [x] Report, block, and moderation queue (built local, not deployed; admin section shows only when the server confirms the account is admin; no direct messages)
- [ ] Phone test: render a lit, textured model and publish it to the gallery

## Phase 4: Sculpt and animation

Sculpt, animation, and camera-object code are built local and awaiting their phone test.

- [x] Sculpt brushes: draw, smooth, inflate, flatten, pinch, symmetry toggle (X/Y/Z, local axes), size/strength sliders, brush cursor with projected radius, one finger sculpts and two fingers orbit/pan/pinch, one undo entry per stroke
- [x] Vertex count shown in the UI, cap enforced for phone GPUs (50,000 base-mesh vertices, warning from 40,000, strokes refused past the cap; coarse meshes hint at Subdivide + Apply first)
- [ ] Remesh (voxel) — not built; sculpting moves existing vertices only, density comes from Subdivide + Apply or edit-mode work
- [x] Keyframes for location, rotation, scale; timeline with play/pause, scrub, frame range, 24/30 fps, linear/ease in/out per key, autokey, key list (Insert Key keys the whole pose)
- [x] Camera object (add, FOV/near/far, frustum gizmo, look-through), render PNG and gallery thumbnail from the selected/first visible camera at the current frame
- [x] Animated glTF export (TRS channels sampled per frame at the project fps, easing baked into samples; OBJ/RBXMX export the current-frame pose)
- [ ] Phone test: sculpt a simple character, animate a bounce, export with animation

## Phase 5: Rigging and shape keys

Rigging, shape keys, and the Phase 3/UI fix round (shadow-map
throttling during drags, lighter selected-face tint, shadow
edge fade) are built local and awaiting their phone test.

- [x] Armature object with bones: add/edit head and tail, parent, rename, delete, octahedral bone display, Bones vs Pose sub-modes in Rig mode
- [x] Pose mode: select and rotate bones with the gizmo, reset pose, bone keyframes in the timeline with easing and autokey, playback deforms bound meshes
- [x] Vertex groups and weight paint-lite: one group per bone on bind, assign Edit-mode selection or all vertices at a 0–1 slider value, normalize, weight color overlay
- [x] CPU linear-blend skinning in viewport, render, and export (4 bones per vertex, 50,000 deform-vertex cap, modifier-like armature binding)
- [x] Shape keys: Basis plus named keys, 0–1 slider, edit/sculpt the key shape, add/remove/rename, keyframed values, evaluated as basis + sum(value × delta) before skinning and modifiers
- [x] Animated glTF skin export (joints, inverse bind matrices, JOINTS_0/WEIGHTS_0, bone channels) and morph targets (POSITION deltas, weights, weights animation channel), Khronos-validator clean sample
- [x] `.aforge` v5: armatures, bones, pose, weights, bindings, shape keys, bone/shape keyframes; v1–v4 files still load
- [ ] Phone test: rig a simple character, assign weights, pose and key it, add a shape key, export the GLB and open it in another tool; check drag FPS, face tint, and shadow edges

## Phase 6: Curves, text, and material nodes

Curve, text, and material-node code is built local and awaiting its phone test.

- [x] Curve objects (Curve, Circle Curve, Spiral presets): Bezier control points with Auto/Aligned/Free handles, cyclic toggle, resolution, bevel depth (tube radius; 0 = ribbon with extrude depth), bevel resolution, taper; Edit mode shows points and handles, tap selects, Move gizmo drags points/handles, Add/Delete Point, handle-type cycle
- [x] Text objects: own stroke font (lowercase shows as uppercase, unsupported characters are spaces), body edit dialog, size/extrude/bevel/align/line spacing, 128-character cap
- [x] Curve/text behave like meshes everywhere else: material slots, modifiers, parenting, duplicate/delete, picking, render/thumbnail, undo snapshots; Convert to Mesh (Props and menu) bakes the evaluated shape, undoable
- [x] Material nodes: full-screen canvas (pan, pinch/button zoom, drag node headers, tap output then input socket to connect, tap wire or × to delete), Add Node menu (Color, Value, Mix Color, Noise, Gradient, Checker, Image Texture, Bump, Math, Fresnel), inline sliders/color swatches, Marble/Checker Floor/Gradient presets, Reset to flat, one undo entry per editor session, caps 64 nodes / 128 connections
- [x] Real WGSL node shading: graph compiles to a shader snippet spliced into the viewport shader, Naga-validated, pipelines cached per graph hash (16 graph sets, LRU), invalid graph draws flat with a status message, bump height perturbs the normal from screen-space derivatives, Image Texture samples the material texture
- [x] `.aforge` v6: curve/text objects and material node graphs; v1–v5 files still load (flat materials), Phase 6 data in an older file is rejected
- [x] Export: OBJ/GLB carry the evaluated curve/text shape; node graphs are AinForge-native, so OBJ/GLB/RBXMX bake one CPU sample at UV center (base color/metallic/roughness/emissive/alpha) and keep the texture only when an Image Texture node reads it; RBXMX curve/text is a Block placeholder sized to the evaluated bounds
- [ ] Phone test: add a curve, drag points and handles, add text and type in the dialog, build a node material on the canvas (pan/pinch/connect), check FPS with node materials, save/reopen, export GLB and open it in another tool

## Phase 7: Import, assets, geometry nodes, UV, paint, constraints, IK, TTF text

- [x] GLB/OBJ import and append into the current scene as one undo entry: hierarchy/Empty groups, materials/base-color textures, skins to armature+binding+weights, morphs to shape keys, first animation sampled at scene FPS, warnings for dropped data; gallery GLB can import directly or save to Downloads, gallery `.aforge` can open or append
- [x] Local Asset Library panel: save/search/insert character, prop, and material assets, persisted in app storage; material assets are flat fields only
- [x] Geometry Nodes editor reusing the node-canvas interaction pattern: add/connect/delete/parameters, Scatter Trees and Array presets, caps and invalid-graph status
- [x] UV panel: smart unwrap, seam mark/unmark from Edit edge selection, unwrap with seams, UV view overlay
- [x] Paint mode: raycast vertex, texture, and weight brushes with size/strength/falloff/symmetry; vertex colors in viewport, GLB `COLOR_0`, and OBJ vertex lines
- [x] Object constraints in Properties and two-bone IK controls in Rig, evaluated in scene world/bone pose and carried into export sampling
- [x] Text font toggle: own stroke font or bundled DejaVu Sans TrueType extrude (license in `crates/forge-core/assets/LICENSE-DejaVu.txt`)
- [x] `.aforge` v7 for all Phase 7 fields with v1-v6 migration and validation caps
- [ ] Phone test: import/append GLB+OBJ+`.aforge`, gallery GLB import, asset save/search/insert, geometry presets, UV unwrap/seams, vertex/texture/weight paint strokes, constraints/IK, DejaVu text, save/reopen, export GLB/OBJ, check 48dp targets and FPS on the OPPO A3x

## Later, in an order picked after Phase 7

- Project share links with comments
- Realtime collaboration
- Send model directly to AinsoftStudio-Engine
- Open/share `.aforge` projects (native format only, no `.blend`)
- Path tracing as an offline render tier on the phone GPU (compute shader), with sample caps and progressive accumulation; never the live viewport
- Fluid and smoke simulation on small capped grids, sized for a phone GPU/CPU budget
- Larger Geometry Nodes library, built incrementally after the Phase 7 node set
- `.aforge` as the native project format (no `.blend` writing; own format only)
- Direct messages between users, only with report, block, and moderation plus young-user safety in place first

Nothing is ruled out forever; these wait for their phase because each needs hardware budget or moderation capacity a phone-first free app has to earn first.
