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
/// Frame pacing cap. The viewport target is 60 FPS; rendering
/// faster only heats the phone (Mailbox would happily present
/// every frame it gets), so frames are paced to this interval.
/// Slightly under 1/60 to absorb sleep overshoot on Android.
const FRAME_INTERVAL: std::time::Duration = std::time::Duration::from_micros(16_200);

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
    /// Leftover finger after its pinch partner lifted. It must
    /// not orbit/pan until it lifts and presses again (or a
    /// new finger joins and pinch resumes from fresh
    /// positions), otherwise the camera jumps the moment the
    /// pinch ends.
    dead: bool,
}

pub struct App {
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    editor: Editor,
    presses: HashMap<u64, Press>,
    pinch_distance: Option<f64>,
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
            pinch_distance: None,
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

    /// Physical pixels to egui points (gizmo math lives in points).
    fn to_points(&self, pos: (f64, f64)) -> egui::Pos2 {
        let ppp = self.egui_ctx.pixels_per_point() as f64;
        egui::pos2((pos.0 / ppp) as f32, (pos.1 / ppp) as f32)
    }

    fn press_started(&mut self, id: u64, pos: (f64, f64), force_pan: bool) {
        // A press over floating egui UI (menu, add panel, redo
        // panel, About) belongs to egui, even though it sits inside
        // the viewport rect. The rects are from last frame, when
        // the panels were drawn.
        let in_viewport = self.in_viewport(pos)
            && !self.egui_ctx.is_pointer_over_egui()
            && !self.editor.over_floating_panel(self.to_points(pos));
        // A fresh finger joining a leftover dead finger resumes
        // pinch from current positions instead of leaving the
        // dead finger stuck until it re-presses.
        if in_viewport {
            for press in self.presses.values_mut() {
                if press.dead && press.in_viewport {
                    press.dead = false;
                    press.multi_touch = true;
                    press.start = press.last;
                    press.max_moved = 0.0;
                }
            }
        }
        let multi_touch = !self.presses.is_empty();
        if multi_touch {
            // A second finger turns the gesture into pan/pinch; a
            // gizmo drag in progress is abandoned, not committed.
            if self.editor.gizmo_active() {
                self.editor.gizmo_cancel();
            }
            self.editor.box_cancel();
            for press in self.presses.values_mut() {
                press.multi_touch = true;
                press.gizmo = false;
                press.box_select = false;
            }
        }
        // Box select owns the drag while its toggle is on.
        let box_select =
            in_viewport && !multi_touch && !force_pan && self.editor.box_select_active();
        if box_select {
            self.editor.box_begin(self.to_points(pos));
        }
        // Transform tools grab a gizmo axis first; a press that
        // misses every axis falls through to orbiting, so the
        // viewport never feels dead.
        let gizmo = in_viewport
            && !multi_touch
            && !force_pan
            && !box_select
            && self.editor.gizmo_press(self.to_points(pos));
        self.presses.insert(
            id,
            Press {
                start: pos,
                last: pos,
                max_moved: 0.0,
                started: Instant::now(),
                in_viewport,
                force_pan,
                multi_touch,
                gizmo,
                box_select,
                dead: false,
            },
        );
        if self.presses.len() >= 2 {
            self.pinch_distance = self.two_press_distance();
        }
    }

    fn press_moved(&mut self, id: u64, pos: (f64, f64)) {
        let Some(press) = self.presses.get_mut(&id) else {
            return;
        };
        let delta = (pos.0 - press.last.0, pos.1 - press.last.1);
        let excursion = ((pos.0 - press.start.0).powi(2) + (pos.1 - press.start.1).powi(2)).sqrt();
        press.max_moved = press.max_moved.max(excursion);
        let was_in_viewport = press.in_viewport;
        let force_pan = press.force_pan;
        let gizmo = press.gizmo;
        let box_select = press.box_select;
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

        let viewport_presses = self
            .presses
            .values()
            .filter(|p| p.in_viewport && !p.dead)
            .count();
        if viewport_presses >= 2 {
            // Two fingers: pinch zooms, centroid movement pans.
            // Each finger reports half the centroid delta, so the
            // pan below uses this finger's delta scaled by 1/2.
            if let (Some(before), Some(after)) = (self.pinch_distance, self.two_press_distance()) {
                if before > 1.0 {
                    let min = self.editor.min_camera_distance();
                    self.editor
                        .camera
                        .zoom_with_min((after / before) as f32, min);
                }
            }
            self.pinch_distance = self.two_press_distance();
            let height = self.viewport_px().3;
            self.editor
                .camera
                .pan(delta.0 as f32 * 0.5, delta.1 as f32 * 0.5, height);
            return;
        }

        match self.editor.tool {
            // Pan is an Object-mode tool; edit drags orbit
            // (box select and the gizmo already returned above).
            Tool::Pan if self.editor.mode == Mode::Object => {
                let height = self.viewport_px().3;
                self.editor
                    .camera
                    .pan(delta.0 as f32, delta.1 as f32, height);
            }
            _ if force_pan => {
                let height = self.viewport_px().3;
                self.editor
                    .camera
                    .pan(delta.0 as f32, delta.1 as f32, height);
            }
            // Select, Orbit, and transform-tool drags that missed
            // the gizmo all orbit.
            _ => {
                self.editor.camera.orbit(delta.0 as f32, delta.1 as f32);
            }
        }
    }

    fn press_ended(&mut self, id: u64, pos: (f64, f64), cancelled: bool) {
        let Some(press) = self.presses.remove(&id) else {
            return;
        };
        if self.presses.len() < 2 {
            self.pinch_distance = None;
        }
        // Pinch partner lifted: the remaining viewport finger
        // goes dead until it re-presses (or a new finger joins),
        // so ending a pinch never turns into an orbit jump.
        if press.in_viewport {
            for remaining in self.presses.values_mut() {
                if remaining.in_viewport {
                    remaining.dead = true;
                    remaining.multi_touch = true;
                    remaining.gizmo = false;
                    remaining.box_select = false;
                }
            }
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

    fn two_press_distance(&self) -> Option<f64> {
        let mut points = self
            .presses
            .values()
            .filter(|p| p.in_viewport && !p.dead)
            .map(|p| p.last);
        let a = points.next()?;
        let b = points.next()?;
        Some(((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt())
    }

    /// Tap select: ray from the camera through the tap point.
    /// Empty space deselects in Object mode; in Edit mode the
    /// tap toggles the nearest mesh element instead.
    fn pick(&mut self, pos: (f64, f64)) {
        if self.editor.mode == Mode::Edit {
            self.editor.edit_tap(self.to_points(pos));
            return;
        }
        let (x, y, w, h) = self.viewport_px();
        let ndc_x = ((pos.0 - x as f64) / w as f64) as f32 * 2.0 - 1.0;
        let ndc_y = 1.0 - ((pos.1 - y as f64) / h as f64) as f32 * 2.0;
        // Light icons first: they are small screen-space
        // targets and a mesh behind one should not steal the tap.
        if let Some(light) = self.editor.pick_light_icon(self.to_points(pos)) {
            self.editor.scene.selected = Some(light);
            return;
        }
        let ray = self.editor.camera.ray(ndc_x, ndc_y, w / h);
        self.editor.scene.selected = self.editor.scene.pick(ray);
    }

    fn render(&mut self) {
        // Pace to 60 FPS (see FRAME_INTERVAL). Sleeping here, at
        // the top of the redraw, keeps input handling between
        // frames responsive; the wait is at most one interval.
        let elapsed = self.last_frame.elapsed();
        if elapsed < FRAME_INTERVAL {
            std::thread::sleep(FRAME_INTERVAL - elapsed);
        }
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

        self.editor.tick_autosave();

        let raw_input = egui_state.take_egui_input(&window);
        let editor = &mut self.editor;
        let fps = self.fps;
        let full_output = self.egui_ctx.run_pass(raw_input, |ctx| {
            ui::show(ctx, editor, fps);
        });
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
            let result = gpu.render_png(
                &self.editor.camera,
                &render_scene,
                request.width,
                request.height,
            );
            self.editor.finish_render(result);
        }
        // Publish job: 512px thumbnail render, then the editor
        // checks caps and uploads on a background thread.
        if self.editor.take_publish_thumbnail_request() {
            let quality = self.editor.quality;
            let render_scene = self.editor.render_frame_scene(quality);
            let result = gpu.render_thumbnail_png(&self.editor.camera, &render_scene);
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
            &self.editor.camera,
            frame_scene,
        );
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
        self.pinch_distance = None;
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
                if self.in_viewport(self.cursor) {
                    let lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                    let min = self.editor.min_camera_distance();
                    self.editor.camera.zoom_with_min(1.0 + lines * 0.12, min);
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
    use super::is_clean_tap;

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
