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
- [x] Browse and download community models, likes, follow creators (built local, not deployed; browse/download work signed out, .aforge opens as a copy, GLB downloads to file — editor GLB import not built)
- [x] Report, block, and moderation queue (built local, not deployed; admin section shows only when the server confirms the account is admin; no direct messages)
- [ ] Phone test: render a lit, textured model and publish it to the gallery

## Phase 4: Sculpt and animation

- [ ] Sculpt brushes: draw, smooth, inflate, flatten, pinch, symmetry toggle
- [ ] Vertex count shown in the UI, cap enforced for phone GPUs
- [ ] Keyframes for location, rotation, scale; timeline with play
- [ ] Camera object, render from camera
- [ ] Animated glTF export
- [ ] Phone test: sculpt a simple character, animate a bounce, export with animation

## Later, in an order picked after Phase 4

- Rigging and bones, shape keys
- Curves and text objects
- Small fixed set of material nodes
- Project share links with comments
- Realtime collaboration
- Send model directly to AinsoftStudio-Engine
- Open/share `.aforge` projects (native format only, no `.blend`)
- Path tracing as an offline render tier on the phone GPU (compute shader), with sample caps and progressive accumulation; never the live viewport
- Fluid and smoke simulation on small capped grids, sized for a phone GPU/CPU budget
- Full Geometry Nodes, built incrementally after material nodes
- `.aforge` as the native project format (no `.blend` writing; own format only)
- Direct messages between users, only with report, block, and moderation plus young-user safety in place first

Nothing is ruled out forever; these wait for their phase because each needs hardware budget or moderation capacity a phone-first free app has to earn first.
