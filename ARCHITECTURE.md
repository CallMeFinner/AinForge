# Architecture

AinForge is a Rust app. The Phase 1B online backend exists in `server/` but is not deployed yet. This file describes the structure as built, and the parts still planned. It gets updated in the same commit as any change it describes.

## Crates

Built so far (Phase 1A):

- `forge-core`: scene data with index-based object IDs, primitive mesh generation, orbit camera math, tap picking, undo history, `.aforge` project format, OBJ/glTF/Roblox export. No rendering, no Android code. Unit tests run on any machine. The edit-mode mesh kernel and property registry land here in later phases.
- `forge-render`: wgpu viewport renderer. Grid floor with distance fade, axis lines, primitives in solid or wireframe shading, feature-edge selection outline (no triangulation diagonals, depth-tested with a shader depth pull so visible edges stay solid), soft blob contact shadows sized from the world AABB footprint, one buffer per primitive kind. Materials, lights, shadow maps, and PNG render output land here in Phase 3.
- `app` (crate `ainforge`): Android shell and egui editor. Thumb Forge layout, touch gestures, transform gizmo, outliner, properties, project files, Downloads export. Builds as a cdylib for Android and a desktop binary for development.

Planned:

- `forge-net`: Discord sign-in, cloud project sync, gallery and asset downloads (Phase 1B onward).

One job per crate. Editor logic does not live in the Android shell, and scene logic does not live in the renderer.

## Systems

Blender is the reference. Each system below does the same job as its Blender counterpart, written our way for a phone.

| Job | AinForge design | State |
|---|---|---|
| Window and input | winit plus android-activity, own touch gesture layer | Built |
| Every action a command | Snapshot history with labels; redo panel amends the last entry. A full operator registry comes with edit mode | Built (snapshots) |
| Scene data and properties | Scene structs the inspector and save format both read; property registry later | Built (structs) |
| Recompute only what changed | Dirty flags per object: transform, mesh, material | Planned |
| Edit-mode mesh | Own mesh kernel. Faces keep their real shape (n-gons), triangles are made only for rendering | Planned, Phase 2 |
| Non-destructive edits | Modifier stack evaluated on a copy: mirror, array, subdivide, solidify, bevel | Planned, Phase 2 |
| Viewport and render | wgpu, Vulkan first, GLES fallback. Quality tiers scale viewport resolution now, shadows with lights later | Viewport + resolution tiers built; shadow tiers Phase 3 |
| Sculpting | Brushes over a spatial grid, with a vertex count cap shown in the UI | Planned, Phase 4 |
| Animation | Keyframes evaluated through the same dirty-flag path as everything else | Planned, Phase 4 |
| Project file | `.aforge`, versioned JSON, validated on load | Built |

Mesh data uses index-based IDs instead of pointers. That fits Rust's ownership rules, and it makes undo snapshots and save files simpler: an ID stays valid when other data moves. IDs are never reused within a project session, even across undo.

## Undo

Scene actions record a history entry with a label and the scene state before and after. A scene snapshot is only small object records (names, transforms, parents); mesh geometry is shared by primitive kind and never copied, so snapshots stay cheap. History holds 100 entries. One entry per drag, not per frame; the redo panel amends the last entry instead of stacking new ones. Camera moves and selection changes are not history entries.

## Rendering rules for low-end phones

The renderer holds 4094 renderable objects (one uniform slot each, plus grid and outline). The editor warns near the cap and refuses adds past it, so an object is never invisible in the viewport but present in an export.

The test phone is an OPPO A3x with an Adreno 610. Rules that come from measuring render cost:

- Two shadow-casting lights by default. Each extra shadow light costs far more than a plain light, so extra lights are fill lights without shadows.
- Viewport quality tiers are built: High renders the 3D viewport at native resolution, Balanced at 0.75x per axis, Performance at 0.6x, into an offscreen target that is blitted up into the viewport rect. The egui shell always renders native, so text stays sharp. Default is Balanced on Android, High on desktop; the choice is in the menu (Quality) and persists in `settings.json` in app storage. Shadow-map tiers arrive with lights in Phase 3. Features are scaled, not removed.
- Mesh buffers are built once per primitive kind. Each frame stages all uniform blocks (grid, objects, outlines, contact shadows) and uploads them in one batched write; visibility and world matrices come from one scene tree walk, so frame CPU cost stays small for table-and-chair scenes.
- Viewport target is 60 FPS on simple scenes. Present mode is Mailbox when the surface offers it, Fifo otherwise: on the 90 Hz A3x, Fifo quantizes a 12-16 ms frame to every other refresh (~45 FPS, as measured on the phone), while Mailbox presents the newest frame each refresh so 60 FPS displays as 60. Mailbox does not tear; its cost is frames rendered but replaced before display, held in check by a 60 FPS pacing cap in the app loop and the reduced viewport resolution. The FPS counter stays visible in development builds. Whether this holds 60 on the A3x is phone-unverified until kaizen's next build.

## Editor layout

Thumb Forge: one fixed landscape layout where only the tools change with the mode. Top bar with menu, mode label, shading toggle, and FPS. Left rail holds the mode's tools. The viewport is clipped to the center rect and never draws under panels. Right-side panels (outliner, properties) collapse to an icon rail so the viewport keeps most of the screen. The bottom strip carries context actions for the current mode.

Theme is black and light gray: `#16181D` background, `#22262E` panels, light gray text, forge orange `#FF8A3D` for the active tool and selection only. Red, green, and blue stay reserved for the XYZ axes. Flat fills, no blur or glass effects, so the UI stays cheap on low-end GPUs and simple in egui. Touch targets are at least 48 design points with icon and label (48dp at the design density; the zoom-fit scales them with the surface). The layout is designed in a 1604 x 720 point space and zoom-fitted to the surface, so sizes mean the same on every screen density. Every visible button works; panels for later phases appear when their phase lands, not before.

## Online backend (Phase 1B, built, not deployed)

The app will be online. Sign-in is Discord OAuth2 with the `identify` scope: user ID, username, avatar. No email is requested and no password is stored. The Discord client secret lives on the server only. Login uses a device-style code flow, no deep link: the app requests a short-lived code from the Worker, opens the system browser to the Worker, the Worker redirects to Discord and exchanges the code server-side (state checked; the client is confidential, so no PKCE), and the app polls until its session token is issued. Sessions are random tokens stored hashed server-side with a 30-day expiry.

The backend is a Cloudflare Worker with D1 storage on the free tier (KV's 1,000 writes/day cap is too tight; D1 allows 100,000 rows written/day). Quotas: 50 cloud projects per user, 1 MiB per project, last 5 versions kept. The app shows these quotas instead of failing silently. Projects are private unless the user publishes them to the gallery (Phase 3). Gallery posts will have report and block tools and a moderation queue. There will be no direct messages.

Local projects and autosave keep working signed out, so a dropped connection never loses work; cloud save/open is explicit in the Projects panel.

## Project file format

`.aforge` is versioned JSON with field names (format version 1). The reader requires the format tag and a supported version, and validates the scene (exactly one Camera and one Sun fixture, finite numbers, positive scale, unique IDs, acyclic parents) before touching the current project. An invalid file is an error, never a guess. Projects live in app storage (`projects/` under the app data directory). Autosave writes `projects/autosave.aforge` about a second after a scene change (camera moves and selection changes alone do not trigger it), through a temp file plus rename so a kill mid-write cannot damage the previous autosave, and restores on launch. Exports go to public `Downloads/AinForge` through MediaStore on Android 10 and up, so other tools and Roblox Studio can open them; Android 9 falls back to the app-specific external folder and the status line says so. Desktop exports write to `./exports/`. Export names are uniquified, never silently overwritten.

## Export

OBJ and glTF (.glb) bake world transforms into the geometry and convert Z-up to Y-up. Mirrored (negative-determinant) transforms flip triangle winding so faces stay outward. Roblox export (.rbxmx, XML model format version 4) maps primitives to native Part instances so the model stays editable in Roblox Studio without uploaded mesh assets: cube to Block, sphere to Ball, cylinder to Cylinder (rotated, since the Roblox cylinder axis is X), plane to a thin Block. Cone has no native Part shape and exports as a Cylinder approximation; torus exports as a Block placeholder. Both limits are stated in the export menu. Parts are anchored, collidable, SmoothPlastic, light stone grey. A Roblox Part CFrame must be orthonormal, so shear from a non-uniformly scaled parent with a rotated child is approximated in .rbxmx (position and size stay exact); OBJ and glTF keep the shear.

## Testing

- Unit tests in `forge-core` for mesh, camera, history, project validation, and export. Tool behavior is checked against real Blender where the expected result is unclear, then written as our own test.
- Every phase ends with a phone test on the A3x. A phase is not done because code exists; it is done when it runs well on the phone.
- Changes stay small and revertible. One variable at a time when fixing performance or rendering bugs.
