# AinForge

Model, sculpt, and animate in 3D on an Android phone.

AinForge is a 3D creation app built for phones first. It will be online: Discord sign-in, cloud projects, and a gallery where finished work can be published for other creators to see and download. Discord sign-in, cloud projects (Phase 1B), and the public gallery (Phase 3B) are built in code. The auth/projects backend is deployed; the gallery backend is built local and not deployed yet, so gallery browsing/publishing will not work in a build until it is deployed and the admin Discord ID is set on the server.

the reference editor is the reference for what tools creators expect. AinForge uses the same kinds of systems, written from scratch in Rust and sized for a phone GPU. It is not a the reference editor port and it does not copy the reference editor code.

## Status

Phase 0 passed its phone test on the OPPO A3x. Phase 1A code is in: add primitives, move/rotate/scale gizmo, outliner with rename/duplicate/delete/hide/parent, undo/redo, save and open `.aforge` projects with autosave, viewport quality tiers (High / Balanced 75% / Performance 60% render resolution, UI always native), and export OBJ, glTF (.glb), and Roblox (.rbxmx). It has not passed its phone test yet, and there is no official APK to download. Phase 1B code is in (Discord sign-in, cloud projects, Worker backend in `server/`), waiting on backend deploy and its phone test. Phase 2 code is in: edit mode with vertex/edge/face tap and box selection, extrude, inset, bevel, loop cut, merge, fill, delete, a redo panel for operator numbers, and a mirror/array/subdivide/solidify modifier stack with apply. It has not passed its phone test yet. Phase 3A code is in: material library with per-object slots and face assignment, presets, embedded PNG/JPEG textures (picked from the `Download/AinForge/textures` folder; the app has no Java activity code, so there is no system photo picker yet), box-projected UVs, sun/point/spot lights with up to two shadow maps, and a Render button that saves a PNG (720p/1080p/1440p) to Downloads. Point lights do not cast shadows, glass blends without refraction, and render uses the viewport camera (camera-object render is Phase 4). Phase 3B gallery code is also in (browse, publish, like, follow, report, block, moderation queue in the app; gallery endpoints in `server/`), built local and not deployed — it needs the server deploy plus the admin Discord ID set before a real test. Neither Phase 3A nor 3B has passed its phone test.

The build order is in [ROADMAP.md](ROADMAP.md). How the app is put together is in [ARCHITECTURE.md](ARCHITECTURE.md). How to build it is in [BUILDING.md](BUILDING.md). Each phase ends with a test on a real phone (OPPO A3x, Adreno 610) before the next phase starts.

## What it will do

- Object mode: add primitives, move, rotate, and scale them with a gizmo, organize them in an outliner, undo and redo.
- Edit mode: select vertices, edges, and faces by tap or box. Extrude, inset, bevel, loop cut (through quad faces), merge, fill, delete, and move/rotate/scale the selection with the gizmo.
- Modifiers: mirror, array, subdivide, solidify. The base mesh stays untouched until you apply the stack.
- Materials and lights: base color, metallic, roughness, emissive, image textures, sun, point, and spot lights with shadow maps. Built in Phase 3A, phone test pending.
- Render: save a still image as PNG, with quality settings for low-end phones. Built in Phase 3A, phone test pending.
- Sculpt and animation: brushes with symmetry, keyframes on a timeline, animated glTF export.
- Export: OBJ and glTF (.glb) carry the real edited shape; Roblox (.rbxmx) exports native Parts, so an edited mesh arrives there as its primitive Part placeholder for now.
- Online: Discord sign-in, cloud projects, public gallery (browse/publish/like/follow/report/block, moderation queue; code built local, gallery server not deployed yet, no direct messages), downloadable community assets.

## Later, with honest caps

Path tracing, fluid/smoke simulation, full Geometry Nodes, direct messages are planned for later phases, in an order picked after Phase 4 — not in the current build. Each comes with phone-sized limits: path tracing as an offline render tier with sample caps (never the live viewport), fluid/smoke on small capped grids, Geometry Nodes built incrementally after material nodes, direct messages only with report/block/moderation and young-user safety in place. Until then, viewport lighting is the real-time PBR path with shadow maps, the same trade mobile games make.

## Tech

Rust core, wgpu for Vulkan and GLES rendering, winit and android-activity for window and touch input, egui for the editor interface. C++ only if a library has no Rust equivalent or a measured bottleneck needs it.

Package name: `com.ainsoft.forge`. Target: arm64 and armv7 Android phones, landscape editor layout.

## License

Ainsoft custom license. You may use the app and distribute unmodified copies with the license, name, and logo unchanged. Modification is not allowed in this repo: no changed source, no derivative versions, no modified builds. Official releases come from kaizen only. See [LICENSE](LICENSE).
