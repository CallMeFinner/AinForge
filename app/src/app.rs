//! Application state and frame loop.
//!
//! winit owns the window and lifecycle; each redraw renders one
//! frame (3D viewport + egui shell) and asks for the next, paced
//! by vsync. Touch gestures are handled here because they must
//! agree with the viewport rect the UI laid out last frame.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::window::{Window, WindowId};

use forge_core::camera::CameraMotion;

use crate::gpu::Gpu;
use crate::ui::{self, Editor, Mode, Tool};

/// Mouse uses this id in the touch map so one gesture path serves
/// both. Real touch ids never reach u64::MAX.
const MOUSE: u64 = u64::MAX;
/// A press whose farthest excursion stays under this and ends
/// quickly is a tap. Excursion, not end displacement: an orbit
/// drag that returns near its start point is still a drag and
/// must never end as a tap-deselect.
const TAP_SLOP_PX: f64 = 18.0;
const TAP_MAX_MS: u128 = 350;
/// Per-event drag delta cap. A real finger at 90 Hz moves far
/// less than this per event; a larger step is a touch centroid
/// jump and applying it raw snapped the camera.
const MAX_DRAG_DELTA_PX: f64 = 160.0;
/// Below this finger separation the pinch ratio is mostly
/// noise (a 2 px wobble at 8 px apart reads as 25% zoom), so
/// only the centroid pan applies until fingers spread out.
const MIN_PINCH_DISTANCE_PX: f64 = 16.0;
/// Release inertia only when the finger was still moving this
/// recently before lift. A drag that stopped, then lifted,
/// must stay stopped — no drift after lift.
const INERTIA_RECENCY_MS: u128 = 80;
/// Frame pacing caps. While the user is touching, the camera
/// is gliding, or animation/import work is on screen, frames
/// pace to a 144 FPS cap; the panel is the real limit (the
/// A3x test phone tops out at 90 Hz, so it paces to 90 there,
/// and MainActivity asks Android for the fastest mode up to
/// 144 Hz). An idle editor stays at the old 60 FPS cap: the
/// redraw loop is continuous, so fast idle would render many
/// more frames for no visible gain and only heat the phone.
/// Slightly under 1/144 and 1/60 to absorb sleep overshoot.
const ACTIVE_FRAME_INTERVAL: std::time::Duration = std::time::Duration::from_micros(6_800);
const IDLE_FRAME_INTERVAL: std::time::Duration = std::time::Duration::from_micros(16_200);

fn frame_interval(active: bool) -> std::time::Duration {
    if active {
        ACTIVE_FRAME_INTERVAL
    } else {
        IDLE_FRAME_INTERVAL
    }
}

/// Clean-tap classification for tap-to-select/deselect: small
/// maximum excursion from the press point and short duration.
/// Factored out so the orbit-drag-ending case is unit-tested.
fn is_clean_tap(max_moved_px: f64, duration_ms: u128) -> bool {
    max_moved_px <= TAP_SLOP_PX && duration_ms < TAP_MAX_MS
}

#[derive(Clone, Copy)]
struct Press {
    start: (f64, f64),
    last: (f64, f64),
    /// Farthest distance from `start` reached during the press.
    max_moved: f64,
    started: Instant,
    /// Press began inside the viewport; panel touches never orbit.
    in_viewport: bool,
    /// Right mouse button pans regardless of the active tool.
    force_pan: bool,
    /// A second finger joined this gesture at some point. Such a
    /// press must never end as a tap-pick.
    multi_touch: bool,
    /// This press grabbed a gizmo axis; moves drag the gizmo.
    gizmo: bool,
    /// This press is drawing a box-select rectangle (edit mode
    /// with the Box toggle on); moves resize it, release picks.
    box_select: bool,
    /// This press is a sculpt stroke (sculpt mode, one
    /// finger); moves lay dabs, release commits one undo
    /// entry. It never orbits, even off the mesh.
    sculpt: bool,
    /// This press is a paint stroke (paint mode, one finger);
    /// moves lay dabs, release commits one undo entry.
    paint: bool,
    /// Leftover finger after its pinch partner lifted. It must
    /// not orbit/pan until it lifts and presses again (or a
    /// new finger joins and pinch resumes from fresh
    /// positions), otherwise the camera jumps the moment the
    /// pinch ends.
    dead: bool,
    /// Last move event, for drag velocity and for telling a
    /// moving lift (inertia) from a stopped lift (no drift).
    last_move: Instant,
    /// This press orbited/panned the camera (not gizmo, box,
    /// or pinch), so its release may glide.
    camera_drag: bool,
}

pub struct App {
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    editor: Editor,
    presses: HashMap<u64, Press>,
    /// Damped zoom goal + drag velocity/inertia. Stepped once
    /// per frame in `render`; gestures only queue into it.
    motion: CameraMotion,
    /// The two presses forming the current pinch, by id. A
    /// fixed pair (not "any two presses") so a third finger
    /// cannot swap the measured pair mid-pinch and jump zoom.
    pinch_pair: Option<(u64, u64)>,
    pinch_distance: Option<f64>,
    pinch_centroid: Option<(f64, f64)>,
    /// Selected-object zoom minimum, refreshed once per frame
    /// in `render` so pinch events never walk the scene.
    cached_min_distance: f32,
    /// Last frame's mode/tool: a switch cancels inertia so the
    /// camera cannot glide under a freshly swapped tool.
    prev_mode_tool: (Mode, Tool),
    cursor: (f64, f64),
    fps: f32,
    last_frame: Instant,
}

impl App {
    pub fn new(data_dir: Option<PathBuf>) -> Self {
        Self {
            window: None,
            gpu: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            editor: Editor::new(data_dir),
            presses: HashMap::new(),
            motion: CameraMotion::default(),
            pinch_pair: None,
            pinch_distance: None,
            pinch_centroid: None,
            cached_min_distance: 1.2,
            prev_mode_tool: (Mode::Object, Tool::Select),
            cursor: (0.0, 0.0),
            fps: 0.0,
            last_frame: Instant::now(),
        }
    }

    /// Viewport rect in physical pixels, from last frame's layout.
    fn viewport_px(&self) -> (f32, f32, f32, f32) {
        viewport_px(self.editor.viewport_rect, self.egui_ctx.pixels_per_point())
    }

    fn in_viewport(&self, pos: (f64, f64)) -> bool {
        let (x, y, w, h) = self.viewport_px();
        pos.0 >= x as f64 && pos.1 >= y as f64 && pos.0 <= (x + w) as f64 && pos.1 <= (y + h) as f64
    }

    /// True when a press at `pos` belongs to the viewport
    /// gesture path: inside the viewport rect and not over a
    /// floating egui panel/menu/overlay. Positional rects from
    /// last frame's layout are the gate — deliberately not
    /// `egui_ctx.is_pointer_over_egui()`, which answers for
    /// last frame's pointer position: after a touch ends on a
    /// panel, the next viewport touch read as "over egui" and
    /// the viewport went dead for one press (and the reverse
    /// let a menu press orbit). Any overlay the UI draws over
    /// the viewport must register its rect in
    /// `editor.floating_rects` (or shrink the viewport rect)
    /// and this gate covers it without hardcoded areas.
    fn viewport_gesture_at(&self, pos: (f64, f64)) -> bool {
        self.in_viewport(pos) && !self.editor.over_floating_panel(self.to_points(pos))
    }

    /// Viewport position to NDC (-1..1, Y up), for zoom
    /// anchoring and picking.
    fn ndc_of(&self, pos: (f64, f64)) -> (f32, f32) {
        let (x, y, w, h) = self.viewport_px();
        (
            ((pos.0 - x as f64) / w as f64) as f32 * 2.0 - 1.0,
            1.0 - ((pos.1 - y as f64) / h as f64) as f32 * 2.0,
        )
    }

    /// Physical pixels to egui points (gizmo math lives in points).
    fn to_points(&self, pos: (f64, f64)) -> egui::Pos2 {
        let ppp = self.egui_ctx.pixels_per_point() as f64;
        egui::pos2((pos.0 / ppp) as f32, (pos.1 / ppp) as f32)
    }

    fn press_started(&mut self, id: u64, pos: (f64, f64), force_pan: bool) {
        // A press over floating egui UI (menu, add panel, redo
        // panel, About) belongs to egui, even though it sits
        // inside the viewport rect. See `viewport_gesture_at`.
        let in_viewport = self.viewport_gesture_at(pos);
        if in_viewport {
            // Grabbing the viewport stops any release glide
            // immediately; the camera is under the finger now.
            self.motion.cancel_inertia();
            // A fresh finger joining a leftover dead finger
            // resumes pinch from current positions instead of
            // leaving the dead finger stuck until it re-presses.
            for press in self.presses.values_mut() {
                if press.dead && press.in_viewport {
                    press.dead = false;
                    press.multi_touch = true;
                    press.start = press.last;
                    press.max_moved = 0.0;
                    press.camera_drag = false;
                }
            }
        }
        let multi_touch = !self.presses.is_empty();
        if multi_touch {
            // A second finger turns the gesture into pan/pinch; a
            // gizmo drag in progress is abandoned, not committed.
            // A sculpt stroke commits instead: the user added a
            // finger to orbit the work they just made, and the
            // stroke becomes its one undo entry.
            if self.editor.gizmo_active() {
                self.editor.gizmo_cancel();
            }
            self.editor.box_cancel();
            self.editor.sculpt_release();
            self.editor.paint_release();
            for press in self.presses.values_mut() {
                press.multi_touch = true;
                press.gizmo = false;
                press.box_select = false;
                press.sculpt = false;
                press.paint = false;
            }
        }
        // Box select owns the drag while its toggle is on.
        let box_select =
            in_viewport && !multi_touch && !force_pan && self.editor.box_select_active();
        if box_select {
            self.editor.box_begin(self.to_points(pos));
        }
        // Sculpt mode: one finger always sculpts (the editor
        // owns the press even on a miss, so a stroke can never
        // turn into an orbit). Two fingers orbit/pan/pinch.
        let sculpt = in_viewport
            && !multi_touch
            && !force_pan
            && !box_select
            && self.editor.sculpt_press(self.to_points(pos));
        let paint = in_viewport
            && !multi_touch
            && !force_pan
            && !box_select
            && !sculpt
            && self.editor.paint_press(self.to_points(pos));
        // Transform tools grab a gizmo axis first; a press that
        // misses every axis falls through to orbiting, so the
        // viewport never feels dead.
        let gizmo = in_viewport
            && !multi_touch
            && !force_pan
            && !box_select
            && !sculpt
            && !paint
            && self.editor.gizmo_press(self.to_points(pos));
        let now = Instant::now();
        self.presses.insert(
            id,
            Press {
                start: pos,
                last: pos,
                max_moved: 0.0,
                started: now,
                in_viewport,
                force_pan,
                multi_touch,
                gizmo,
                box_select,
                sculpt,
                paint,
                dead: false,
                last_move: now,
                camera_drag: false,
            },
        );
        // Form the pinch pair from this press and one live
        // viewport press, with the baseline taken from where
        // the fingers actually are now — joining a pinch never
        // zooms by itself. Extra fingers never replace the pair.
        if in_viewport && self.pinch_pair.is_none() {
            let partner = self
                .presses
                .iter()
                .find(|(other_id, press)| **other_id != id && press.in_viewport && !press.dead)
                .map(|(other_id, _)| *other_id);
            if let Some(partner) = partner {
                self.pinch_pair = Some((partner, id));
                self.reset_pinch_baseline();
            }
        }
    }

    /// Pinch baseline (finger distance + centroid) from the
    /// pair's current positions.
    fn reset_pinch_baseline(&mut self) {
        match self.pinch_positions() {
            Some((a, b)) => {
                self.pinch_distance = Some(((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt());
                self.pinch_centroid = Some(((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5));
            }
            None => {
                self.pinch_distance = None;
                self.pinch_centroid = None;
            }
        }
    }

    fn pinch_positions(&self) -> Option<((f64, f64), (f64, f64))> {
        let (a_id, b_id) = self.pinch_pair?;
        let a = self.presses.get(&a_id)?;
        let b = self.presses.get(&b_id)?;
        if a.dead || b.dead {
            return None;
        }
        Some((a.last, b.last))
    }

    fn press_moved(&mut self, id: u64, pos: (f64, f64)) {
        let Some(press) = self.presses.get_mut(&id) else {
            return;
        };
        let now = Instant::now();
        let event_dt = now.duration_since(press.last_move).as_secs_f32();
        press.last_move = now;
        // Clamp only the camera's copy of the delta; excursion
        // (tap classification) and gizmo/box positions use the
        // true finger position.
        let delta = (
            (pos.0 - press.last.0).clamp(-MAX_DRAG_DELTA_PX, MAX_DRAG_DELTA_PX),
            (pos.1 - press.last.1).clamp(-MAX_DRAG_DELTA_PX, MAX_DRAG_DELTA_PX),
        );
        let excursion = ((pos.0 - press.start.0).powi(2) + (pos.1 - press.start.1).powi(2)).sqrt();
        press.max_moved = press.max_moved.max(excursion);
        let was_in_viewport = press.in_viewport;
        let force_pan = press.force_pan;
        let gizmo = press.gizmo;
        let box_select = press.box_select;
        let sculpt = press.sculpt;
        let paint = press.paint;
        let dead = press.dead;
        press.last = pos;
        if !was_in_viewport || dead {
            // Dead leftover finger: track its position (so a
            // resumed pinch starts from truth) but move nothing.
            return;
        }
        if gizmo {
            self.editor.gizmo_drag_to(self.to_points(pos));
            return;
        }
        if box_select {
            self.editor.box_drag_to(self.to_points(pos));
            return;
        }
        if sculpt {
            self.editor.sculpt_drag_to(self.to_points(pos));
            return;
        }
        if paint {
            self.editor.paint_drag_to(self.to_points(pos));
            return;
        }

        if let Some((a_id, b_id)) = self.pinch_pair {
            if id == a_id || id == b_id {
                self.pinch_moved();
                return;
            }
            // Extra finger while a pinch is running: it moves
            // nothing (and its lift will not end the pinch).
            return;
        }
        // Another live viewport finger exists but no pair
        // formed (should not happen; pair forms on the second
        // press). Never orbit under a second finger.
        if self
            .presses
            .iter()
            .any(|(other_id, press)| *other_id != id && press.in_viewport && !press.dead)
        {
            return;
        }

        // Single finger: apply 1:1 so the scene tracks the
        // finger, and record the smoothed velocity for the
        // release glide.
        // Orbiting/panning exits look-through-camera first,
        // like Blender camera view, then moves the orbit cam.
        self.editor.exit_look_through();
        let pan_drag =
            force_pan || (self.editor.tool == Tool::Pan && self.editor.mode == Mode::Object);
        if pan_drag {
            let height = self.viewport_px().3;
            self.editor
                .camera
                .pan(delta.0 as f32, delta.1 as f32, height);
            self.motion
                .note_pan(delta.0 as f32, delta.1 as f32, event_dt);
        } else {
            // Select, Orbit, and transform-tool drags that
            // missed the gizmo all orbit. (Pan is Object-mode
            // only; edit drags orbit, sculpt drags never reach
            // here — the sculpt press owns them above.)
            self.editor.camera.orbit(delta.0 as f32, delta.1 as f32);
            self.motion
                .note_orbit(delta.0 as f32, delta.1 as f32, event_dt);
        }
        if let Some(press) = self.presses.get_mut(&id) {
            press.camera_drag = true;
        }
    }

    /// One pinch-pair move event: queue a damped zoom toward
    /// the finger midpoint and pan by the centroid movement,
    /// so the point under the midpoint follows the fingers.
    /// Zoom is queued, not applied — `render` steps it toward
    /// the goal each frame, absorbing per-event noise.
    fn pinch_moved(&mut self) {
        self.editor.exit_look_through();
        let Some((a, b)) = self.pinch_positions() else {
            return;
        };
        let distance = ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
        let centroid = ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
        if let (Some(before), Some(prev_centroid)) = (self.pinch_distance, self.pinch_centroid) {
            if before >= MIN_PINCH_DISTANCE_PX {
                let (_, _, w, h) = self.viewport_px();
                self.motion.queue_zoom(
                    &self.editor.camera,
                    (distance / before) as f32,
                    self.cached_min_distance,
                    self.ndc_of(centroid),
                    w / h,
                );
            }
            let pan = (
                (centroid.0 - prev_centroid.0).clamp(-MAX_DRAG_DELTA_PX, MAX_DRAG_DELTA_PX),
                (centroid.1 - prev_centroid.1).clamp(-MAX_DRAG_DELTA_PX, MAX_DRAG_DELTA_PX),
            );
            if pan != (0.0, 0.0) {
                let height = self.viewport_px().3;
                self.editor.camera.pan(pan.0 as f32, pan.1 as f32, height);
            }
        }
        self.pinch_distance = Some(distance);
        self.pinch_centroid = Some(centroid);
    }

    fn press_ended(&mut self, id: u64, pos: (f64, f64), cancelled: bool) {
        let Some(press) = self.presses.remove(&id) else {
            return;
        };
        let was_pinch_member = matches!(self.pinch_pair, Some((a, b)) if id == a || id == b);
        if was_pinch_member {
            self.pinch_pair = None;
            self.pinch_distance = None;
            self.pinch_centroid = None;
        }
        // Pinch partner lifted: the remaining viewport fingers
        // go dead until they re-press (or a new finger joins),
        // so ending a pinch never turns into an orbit jump —
        // and they are multi_touch, so the lift can never end
        // as a tap-deselect either. An extra finger lifting
        // while the pair is intact ends nothing.
        if was_pinch_member || (press.in_viewport && self.pinch_pair.is_none()) {
            for remaining in self.presses.values_mut() {
                if remaining.in_viewport {
                    remaining.dead = true;
                    remaining.multi_touch = true;
                    remaining.gizmo = false;
                    remaining.box_select = false;
                    remaining.sculpt = false;
                    remaining.paint = false;
                    remaining.camera_drag = false;
                }
            }
        }
        // Camera drag released: glide only if it was a real
        // single-finger drag still moving at lift. Pinch,
        // gizmo, box, tap, cancelled, and stopped-then-lifted
        // drags all stop exactly here. A queued pinch zoom
        // still settles to its goal in `render`.
        if press.camera_drag {
            let allow_inertia = !cancelled
                && id != MOUSE
                && !press.multi_touch
                && !press.dead
                && press.max_moved > TAP_SLOP_PX
                && press.last_move.elapsed().as_millis() <= INERTIA_RECENCY_MS;
            self.motion.release(allow_inertia);
        }
        if press.sculpt {
            // Lift commits the stroke as one undo entry; a
            // cancelled touch abandons it and restores the
            // pre-stroke mesh.
            if cancelled {
                self.editor.sculpt_cancel();
            } else {
                self.editor.sculpt_release();
            }
            return;
        }
        if press.paint {
            if cancelled {
                self.editor.paint_cancel();
            } else {
                self.editor.paint_release();
            }
            return;
        }
        if press.gizmo {
            if cancelled {
                self.editor.gizmo_cancel();
            } else {
                self.editor.gizmo_release();
            }
            return;
        }
        if press.box_select {
            // A clean tap with Box on is still a tap: toggle
            // the element instead of replacing the selection
            // with a pin-sized rectangle.
            let end_moved =
                ((pos.0 - press.start.0).powi(2) + (pos.1 - press.start.1).powi(2)).sqrt();
            let max_moved = press.max_moved.max(end_moved);
            if cancelled {
                self.editor.box_cancel();
            } else if is_clean_tap(max_moved, press.started.elapsed().as_millis()) {
                self.editor.box_cancel();
                self.editor.edit_tap(self.to_points(pos));
            } else {
                self.editor.box_end(self.to_points(pos));
            }
            return;
        }
        if cancelled || !press.in_viewport || press.force_pan || press.multi_touch {
            return;
        }
        let end_moved = ((pos.0 - press.start.0).powi(2) + (pos.1 - press.start.1).powi(2)).sqrt();
        let max_moved = press.max_moved.max(end_moved);
        // Tap picks in Select and in transform tools (so the next
        // object can be grabbed without switching tools), and
        // always in edit mode. Orbit and Pan taps do nothing.
        if is_clean_tap(max_moved, press.started.elapsed().as_millis()) && self.editor.tap_picks() {
            self.pick(pos);
        }
    }

    /// Tap select: ray from the camera through the tap point.
    /// Empty space deselects in Object mode; in Edit mode the
    /// tap toggles the nearest mesh element instead.
    fn pick(&mut self, pos: (f64, f64)) {
        if self.editor.mode == Mode::Edit {
            self.editor.edit_tap(self.to_points(pos));
            return;
        }
        if self.editor.mode == Mode::Rig {
            self.editor.rig_tap(self.to_points(pos));
            return;
        }
        let (_, _, w, h) = self.viewport_px();
        let (ndc_x, ndc_y) = self.ndc_of(pos);
        // Light icons first: they are small screen-space
        // targets and a mesh behind one should not steal the tap.
        if let Some(light) = self.editor.pick_light_icon(self.to_points(pos)) {
            self.editor.scene.selected = Some(light);
            return;
        }
        if let Some(camera) = self.editor.pick_camera_icon(self.to_points(pos)) {
            self.editor.scene.selected = Some(camera);
            return;
        }
        if let Some((armature, bone)) = self.editor.pick_bone(self.to_points(pos)) {
            self.editor.scene.selected = Some(armature);
            self.editor.set_selected_bone(Some(bone));
            return;
        }
        let ray = self.editor.view_camera().ray(ndc_x, ndc_y, w / h);
        let frame = self.editor.preview_frame();
        self.editor.scene.selected = self.editor.scene.pick_at(ray, frame);
    }

    fn render(&mut self) {
        // Pace to the 144 FPS cap while active, 60 idle (see
        // frame_interval). Sleeping here, at the top of the
        // redraw, keeps input handling between frames
        // responsive; the wait is at most one interval.
        let active = !self.presses.is_empty()
            || self.motion.is_animating()
            || self.editor.wants_fast_frames();
        let interval = frame_interval(active);
        let elapsed = self.last_frame.elapsed();
        if elapsed < interval {
            std::thread::sleep(interval - elapsed);
        }
        // Before the mutable gpu borrow below.
        let viewport_height = self.viewport_px().3;
        let (Some(window), Some(gpu), Some(egui_state)) = (
            self.window.clone(),
            self.gpu.as_mut(),
            self.egui_state.as_mut(),
        ) else {
            return;
        };

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 0.0 {
            let instant = 1.0 / dt;
            // Smooth so the counter reads as a number, not noise.
            self.fps = if self.fps == 0.0 {
                instant
            } else {
                self.fps * 0.92 + instant * 0.08
            };
        }

        // Normalize UI scale to the design space before layout, so
        // panel sizes mean the same on every density. Recomputed
        // per frame, so resize and rotation re-fit on their own.
        let size = window.inner_size();
        crate::zoom::fit(
            &self.egui_ctx,
            [size.width, size.height],
            window.scale_factor() as f32,
        );

        // Mode/tool swap: cancel any release glide so the
        // camera cannot drift under a freshly swapped tool.
        // The camera itself is never touched by a swap; panel
        // and quality swaps likewise only change layout/render
        // scale, and aspect comes from the viewport rect each
        // frame with a fixed FOV, so framing cannot jump.
        let mode_tool = (self.editor.mode, self.editor.tool);
        if mode_tool != self.prev_mode_tool {
            self.prev_mode_tool = mode_tool;
            self.motion.cancel_inertia();
        }
        // Zoom minimum once per frame (selection bound), not
        // per pinch event.
        self.cached_min_distance = self.editor.min_camera_distance();
        // Damped zoom + inertia, before layout so gizmo and
        // overlays draw against this frame's settled camera.
        // dt is clamped inside `step`: a stall or resume
        // cannot teleport the camera.
        self.motion.step(
            &mut self.editor.camera,
            dt,
            self.cached_min_distance,
            viewport_height,
        );

        self.editor.tick_autosave();

        let raw_input = egui_state.take_egui_input(&window);
        let camera_before_ui = self.editor.camera;
        let editor = &mut self.editor;
        let fps = self.fps;
        // Real screen size in density-independent points, for
        // the studio-chrome breakpoint. The egui content rect
        // cannot answer this: zoom fitting pins it to the
        // 1604x720 design space on every device.
        let scale = (window.scale_factor() as f32).max(0.01);
        let logical_size = egui::vec2(size.width as f32 / scale, size.height as f32 / scale);
        let full_output = self.egui_ctx.run_pass(raw_input, |ctx| {
            ui::show(ctx, editor, fps, logical_size);
        });
        // The UI swapped the camera itself (project load, Reset
        // View): drop all queued motion so a stale zoom goal
        // or glide cannot pull the new framing back.
        let camera = self.editor.camera;
        if camera.target != camera_before_ui.target
            || camera.yaw != camera_before_ui.yaw
            || camera.pitch != camera_before_ui.pitch
            || camera.distance != camera_before_ui.distance
        {
            self.motion.cancel();
        }
        egui_state.handle_platform_output(&window, full_output.platform_output);
        // Capture after layout: opening or closing a panel moves
        // the viewport this frame, not one frame late.
        let viewport_px = viewport_px(self.editor.viewport_rect, full_output.pixels_per_point);

        // Only effectively-visible meshes draw: hiding a parent
        // hides its children too. The editor builds the list so
        // edited/modified objects come from its revision-keyed
        // evaluated-mesh cache.
        // Render-button job: one offscreen frame on the GPU,
        // then the editor saves the PNG. Runs before the normal
        // frame so the status lands in the same redraw.
        if let Some(request) = self.editor.take_render_request() {
            let render_scene = self.editor.render_frame_scene(request.quality);
            let (render_camera, _) = self.editor.render_view_camera();
            let result =
                gpu.render_png(&render_camera, &render_scene, request.width, request.height);
            self.editor.finish_render(result);
        }
        // Publish job: 512px thumbnail render, then the editor
        // checks caps and uploads on a background thread.
        if self.editor.take_publish_thumbnail_request() {
            let quality = self.editor.quality;
            let render_scene = self.editor.render_frame_scene(quality);
            let (render_camera, _) = self.editor.render_view_camera();
            let result = gpu.render_thumbnail_png(&render_camera, &render_scene);
            self.editor.finish_publish_thumbnail(result);
        }

        let frame_scene = self.editor.frame_scene();
        gpu.draw(
            &window,
            &self.egui_ctx,
            full_output.shapes,
            full_output.textures_delta,
            full_output.pixels_per_point,
            viewport_px,
            self.editor.quality.scale(),
            &self.editor.view_camera(),
            frame_scene,
        );
        if let Some(error) = gpu.take_node_error() {
            self.editor.set_status(error);
        }
    }
}

/// Layout rect (egui points, zoom included) to physical pixels.
fn viewport_px(rect: egui::Rect, ppp: f32) -> (f32, f32, f32, f32) {
    (
        rect.min.x * ppp,
        rect.min.y * ppp,
        (rect.width() * ppp).max(1.0),
        (rect.height() * ppp).max(1.0),
    )
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attributes = Window::default_attributes().with_title("AinForge");
            match event_loop.create_window(attributes) {
                Ok(window) => self.window = Some(Arc::new(window)),
                Err(error) => {
                    log::error!("window creation failed: {error}");
                    event_loop.exit();
                    return;
                }
            }
        }
        if let Some(window) = self.window.clone() {
            if self.egui_state.is_none() {
                self.egui_state = Some(egui_winit::State::new(
                    self.egui_ctx.clone(),
                    egui::ViewportId::ROOT,
                    &window,
                    Some(window.scale_factor() as f32),
                    None,
                    None,
                ));
            }
            if self.gpu.is_none() {
                self.gpu = Gpu::new(window.clone());
                if self.gpu.is_none() {
                    log::error!("GPU initialization failed");
                }
                // Suspended time must not count as one huge frame.
                self.last_frame = Instant::now();
                self.fps = 0.0;
            }
            window.request_redraw();
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android is taking the window; save work first, then drop
        // the GPU surface so the next resume recreates it cleanly
        // instead of crashing. A gizmo drag interrupted here is
        // cancelled BEFORE the autosave flush, so the file holds
        // the pre-drag scene the editor also returns to — never
        // a half-dragged transform.
        self.editor.gizmo_cancel();
        self.editor.flush_autosave();
        self.gpu = None;
        // egui uploads its font atlas once and never resends it. A
        // fresh GPU has no textures, so the context starts over too
        // or the UI renders blank.
        self.egui_ctx = egui::Context::default();
        self.egui_state = None;
        // Fingers lifted while suspended never send Ended; stale
        // presses would make one finger look like a pinch.
        self.presses.clear();
        self.pinch_pair = None;
        self.pinch_distance = None;
        self.pinch_centroid = None;
        // The camera itself is kept exactly as-is across
        // suspend/resume; only queued motion is dropped so
        // nothing glides or zooms on the first resumed frame.
        self.motion.cancel();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let (Some(window), Some(state)) = (self.window.clone(), self.egui_state.as_mut()) {
            let _ = state.on_window_event(&window, &event);
        }
        match event {
            WindowEvent::CloseRequested => {
                self.editor.gizmo_cancel();
                self.editor.flush_autosave();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                // Surface only: camera target/distance/FOV are
                // untouched, and aspect is re-derived from the
                // new viewport rect next frame, so a resize or
                // rotation keeps the same framing.
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize(size.width, size.height);
                }
            }
            WindowEvent::Touch(touch) => {
                let pos = (touch.location.x, touch.location.y);
                match touch.phase {
                    TouchPhase::Started => self.press_started(touch.id, pos, false),
                    TouchPhase::Moved => self.press_moved(touch.id, pos),
                    TouchPhase::Ended => self.press_ended(touch.id, pos, false),
                    TouchPhase::Cancelled => self.press_ended(touch.id, pos, true),
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (position.x, position.y);
                if self.presses.contains_key(&MOUSE) {
                    self.press_moved(MOUSE, self.cursor);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let force_pan = button == MouseButton::Right || button == MouseButton::Middle;
                if button == MouseButton::Left || force_pan {
                    match state {
                        ElementState::Pressed => self.press_started(MOUSE, self.cursor, force_pan),
                        ElementState::Released => self.press_ended(MOUSE, self.cursor, false),
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                // Same gate as touch: wheel over a panel/menu
                // scrolls that UI, never zooms the viewport.
                // Queued damped zoom toward the cursor, like
                // pinch toward the midpoint.
                if self.viewport_gesture_at(self.cursor) {
                    self.editor.exit_look_through();
                    let lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                    let (_, _, w, h) = self.viewport_px();
                    self.motion.queue_zoom(
                        &self.editor.camera,
                        1.0 + lines * 0.12,
                        self.cached_min_distance,
                        self.ndc_of(self.cursor),
                        w / h,
                    );
                }
            }
            WindowEvent::RedrawRequested if self.gpu.is_some() => {
                self.render();
                // Continuous redraw is the frame loop; vsync in
                // present() paces it to the display refresh.
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{frame_interval, is_clean_tap, ACTIVE_FRAME_INTERVAL, IDLE_FRAME_INTERVAL};

    #[test]
    fn active_frames_pace_to_144_idle_stays_60() {
        assert_eq!(frame_interval(true), ACTIVE_FRAME_INTERVAL);
        assert_eq!(frame_interval(false), IDLE_FRAME_INTERVAL);
        // 6.8 ms is just under the 144 Hz refresh (6.94 ms);
        // 16.2 ms is just under 60 Hz (16.67 ms). On the 90 Hz
        // A3x the panel itself caps active frames at 90.
        assert!(ACTIVE_FRAME_INTERVAL.as_micros() < 6_944);
        assert!(IDLE_FRAME_INTERVAL.as_micros() < 16_667);
    }

    #[test]
    fn clean_tap_selects() {
        assert!(is_clean_tap(0.0, 80));
        assert!(is_clean_tap(12.0, 200));
        assert!(is_clean_tap(18.0, 349));
    }

    #[test]
    fn orbit_drag_ending_never_taps() {
        // Dragged 120px away and back to near the start: end
        // displacement is tiny, max excursion is not. This is
        // the accidental-deselect case from the phone video.
        assert!(!is_clean_tap(120.0, 250));
        // Quick flick orbit: short duration, real movement.
        assert!(!is_clean_tap(40.0, 120));
        // Long press without moving is not a tap either.
        assert!(!is_clean_tap(2.0, 600));
        assert!(!is_clean_tap(18.5, 100));
    }
}
