# Roadmap

Build order for AinoForge 3D. Each phase ends with a test on a real phone (OPPO A3x, Adreno 610). The next phase starts after that test passes, not before.

Dates are not promised. Order is the commitment.

## Phase 0: Viewport

- [ ] App opens in landscape, default cube on a grid, FPS counter
- [ ] Touch orbit, two-finger pan, pinch zoom, tap to select
- [ ] Axis gizmo, solid and wireframe shading
- [ ] Phone test: smooth orbit, correct proportions, no stretch on rotate

## Phase 1: Object mode and cloud projects

- [ ] Add cube, sphere, cylinder, cone, plane, torus
- [ ] Move, rotate, scale gizmo that stays glued to the object while dragging
- [ ] Outliner: rename, duplicate, delete, hide, parent
- [ ] Undo and redo for every action
- [ ] Save and open `.aforge` projects, autosave
- [ ] Export OBJ and glTF (.glb)
- [ ] Sign in with Discord, projects sync to the cloud, open on another phone
- [ ] Phone test: build a table and chair from primitives, save, reopen, export, open the .glb in another tool

## Phase 2: Edit mode

- [ ] Vertex, edge, and face selection, tap and box select
- [ ] Extrude, inset, bevel, loop cut, merge, fill, delete
- [ ] Redo panel: change the numbers of the last extrude or bevel after doing it
- [ ] Modifiers: mirror, array, subdivide, solidify, with apply and remove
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
