# AinForge

Model, sculpt, and animate in 3D on an Android phone.

AinForge is a 3D creation app built for phones first. It is online: you sign in with Discord, your projects save to the cloud, and finished work can be published to a gallery for other creators to see and download.

Blender is the reference for what tools creators expect. AinForge uses the same kinds of systems, written from scratch in Rust and sized for a phone GPU. It is not a Blender port and it does not copy Blender code.

## Status

Phase 0 code is in: landscape editor shell, default cube on a grid, touch orbit, two-finger pan, pinch zoom, tap to select, solid and wireframe shading, FPS counter. It has not passed its phone test yet, and there is no official APK to download.

The build order is in [ROADMAP.md](ROADMAP.md). How the app is put together is in [ARCHITECTURE.md](ARCHITECTURE.md). How to build it is in [BUILDING.md](BUILDING.md). Each phase ends with a test on a real phone (OPPO A3x, Adreno 610) before the next phase starts.

## What it will do

- Object mode: add primitives, move, rotate, and scale them with a gizmo, organize them in an outliner, undo and redo.
- Edit mode: select vertices, edges, and faces. Extrude, inset, bevel, loop cut.
- Modifiers: mirror, array, subdivide, solidify. The base mesh stays untouched until you apply one.
- Materials and lights: base color, metallic, roughness, emissive, image textures, sun, point, and spot lights.
- Render: save a still image as PNG, with quality settings for low-end phones.
- Sculpt and animation: brushes with symmetry, keyframes on a timeline, animated glTF export.
- Export: OBJ and glTF (.glb), so models work in game engines and other 3D tools.
- Online: Discord sign-in, cloud projects, public gallery, downloadable community assets.

## What it will not do

Path tracing, fluid and volume simulation, and full Geometry Nodes are out. A phone GPU cannot run them well, and pretending otherwise would make the app slow for everyone. Lighting is faked and baked where needed, the same trade mobile games make.

## Tech

Rust core, wgpu for Vulkan and GLES rendering, winit and android-activity for window and touch input, egui for the editor interface. C++ only if a library has no Rust equivalent or a measured bottleneck needs it.

Package name: `com.ainsoft.forge`. Target: arm64 and armv7 Android phones, landscape editor layout.

## License

Ainsoft custom license. You may use the app and distribute unmodified copies with the license, name, and logo unchanged. Modification is not allowed in this repo: no changed source, no derivative versions, no modified builds. Official releases come from kaizen only. See [LICENSE](LICENSE).
