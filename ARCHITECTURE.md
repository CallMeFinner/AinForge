# Architecture

AinoForge 3D is a Rust app with a small online backend. This file describes the planned structure. It gets updated in the same commit as any change it describes.

## Crates

- `forge-core`: scene data, mesh kernel, operators, undo, property registry. No rendering, no Android code. Unit tests run on any machine.
- `forge-render`: wgpu renderer. Viewport shading, materials, lights, shadows, PNG render output.
- `forge-io`: `.aforge` project files, OBJ and glTF import and export, image textures.
- `forge-net`: Discord sign-in, cloud project sync, gallery and asset downloads.
- `app`: Android shell and egui editor. Touch gestures, panels, outliner, inspector, timeline.

One job per crate. Editor logic does not live in the Android shell, and scene logic does not live in the renderer.

## Systems

Blender is the reference. Each system below does the same job as its Blender counterpart, written our way for a phone.

| Job | AinoForge design |
|---|---|
| Window and input | winit plus android-activity, own touch gesture layer |
| Every action a command | Operator registry. Each operator has execute, undo data, and redo settings |
| Scene data and properties | Scene structs plus a property registry the inspector and save format both read |
| Recompute only what changed | Dirty flags per object: transform, mesh, material. Parents evaluate before children |
| Edit-mode mesh | Own mesh kernel. Faces keep their real shape (n-gons), triangles are made only for rendering |
| Non-destructive edits | Modifier stack evaluated on a copy: mirror, array, subdivide, solidify, bevel |
| Viewport and render | wgpu, Vulkan first, GLES fallback. Quality tiers scale shadows and resolution |
| Sculpting | Brushes over a spatial grid, with a vertex count cap shown in the UI |
| Animation | Keyframes evaluated through the same dirty-flag path as everything else |
| Project file | `.aforge`, versioned, with field names in the file so old projects keep opening |

Mesh data uses index-based IDs instead of pointers. That fits Rust's ownership rules, and it makes undo snapshots and save files simpler: an ID stays valid when other data moves.

## Undo

Operators snapshot only the objects they change. Adding a cube snapshots nothing. Extruding a face snapshots that mesh. Undo never copies the whole scene, so it stays fast on large projects and the history can hold more steps.

## Rendering rules for low-end phones

The test phone is an OPPO A3x with an Adreno 610. Rules that come from measuring render cost:

- Two shadow-casting lights by default. Each extra shadow light costs far more than a plain light, so extra lights are fill lights without shadows.
- Quality tiers (low, medium, high) scale shadow map size, render resolution, and effects. Features are scaled, not removed.
- Mesh buffers upload only when the mesh is dirty. Orbiting the camera uploads nothing.
- Viewport target is 60 FPS on simple scenes. The FPS counter stays visible in development builds.

## Online backend

The app is online. Sign-in is Discord OAuth2 with the `identify` scope: user ID, username, avatar. No email is requested and no password is stored. The Discord client secret lives on the server only. Login uses state and PKCE, then deep-links back into the app.

Backend runs on Cloudflare Workers with its storage services, on the free tier. That sets real limits, so the app shows storage and file-size quotas instead of failing silently. Projects are private unless the user publishes them to the gallery. Gallery posts have report and block tools and a moderation queue. There are no direct messages.

A local cache keeps the current project on the phone. If the connection drops mid-edit, work is not lost; sync resumes when the connection returns.

## Project file format

`.aforge` carries a format version and field names. The reader fills missing fields with defaults and ignores fields it does not know. A project saved by an old version opens in a new version, and the reverse degrades instead of crashing.

## Testing

- Unit tests in `forge-core` for mesh operations, operators, and undo. Tool behavior is checked against real Blender where the expected result is unclear, then written as our own test.
- Every phase ends with a phone test on the A3x. A phase is not done because code exists; it is done when it runs well on the phone.
- Changes stay small and revertible. One variable at a time when fixing performance or rendering bugs.
