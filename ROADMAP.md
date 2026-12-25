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

- [ ] Material slots: base color, metallic, roughness, emissive, image texture
- [ ] Basic UV unwrap: cube projection first
- [ ] Sun, point, and spot lights, two shadow lights by default
- [ ] Render a still image to PNG, quality tiers for low-end phones
- [ ] Publish models and renders to the public gallery
- [ ] Browse and download community assets and materials, likes, follow creators
- [ ] Report, block, and moderation queue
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
- Basic `.blend` import for meshes

## Not planned

- Path tracing (Cycles-style rendering)
- Fluid, smoke, and volume simulation
- Full Geometry Nodes
- Writing `.blend` files
- Direct messages between users

These need hardware or moderation capacity a phone-first free app does not have. If that changes, this file changes first.
