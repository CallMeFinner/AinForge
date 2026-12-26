//! Orbit camera and tap picking.
//!
//! Z is up, matching the grid floor and the inspector's Z field.
//! Yaw/pitch/distance around a target is the simplest camera that
//! feels right with one finger, and it cannot roll or flip.

use glam::{Mat4, Vec3};

/// Closest the eye may get to the orbit target with nothing
/// selected. A selected object raises this (see
/// [`OrbitCamera::zoom_with_min`]) so pinch zoom cannot enter it.
pub(crate) const MIN_DISTANCE: f32 = 1.2;
pub(crate) const MAX_DISTANCE: f32 = 60.0;
/// Pitch stops just short of the poles so the view never flips.
pub(crate) const MAX_PITCH: f32 = 1.45;
/// Vertical field of view in radians. Fixed: panel/resize swaps
/// change aspect only, never the FOV, so framing cannot jump.
pub(crate) const FOV_Y: f32 = 0.8;
/// Largest zoom factor one touch/wheel event may queue. Real
/// pinch events at 90 Hz change finger distance by a few
/// percent; anything larger is touch noise (a finger centroid
/// jump) and applying it raw made zoom step instead of glide.
pub(crate) const MAX_ZOOM_FACTOR_PER_EVENT: f32 = 1.22;
/// Zoom settle rate (1/s) for the damped approach to the goal
/// distance: ~95% settled in 170 ms, fast enough to track a
/// pinch, slow enough to absorb per-event noise.
const ZOOM_DAMP_RATE: f32 = 18.0;
/// Release-inertia decay time constant. Short on purpose:
/// inertia-lite is a glide-stop, not a spin.
const INERTIA_TAU: f32 = 0.085;
/// Fraction of release velocity kept as inertia, and the speed
/// window it applies in (px/s). Below the floor the finger was
/// basically stopped; the cap stops a flick from throwing the
/// camera across the scene.
const INERTIA_SCALE: f32 = 0.35;
const INERTIA_MIN_SPEED: f32 = 140.0;
const INERTIA_MAX_SPEED: f32 = 850.0;
const INERTIA_CUTOFF_SPEED: f32 = 25.0;

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self::starter()
    }
}

impl OrbitCamera {
    pub fn starter() -> Self {
        Self {
            target: Vec3::new(0.0, 0.0, 1.0),
            yaw: -0.785,
            pitch: 0.55,
            distance: 11.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::starter();
    }

    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + Vec3::new(cp * sy, -cp * cy, sp) * self.distance
    }

    /// Camera right/up in world space, for panning and the viewcube.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::Z).normalize();
        let up = right.cross(forward);
        (right, up, forward)
    }

    /// Near plane for the current distance. A fixed 0.1 near with
    /// a 200 far wastes depth precision and made coplanar edges
    /// z-fight; scaling near with distance keeps the ratio sane
    /// at both the 1.2 minimum and full zoom-out.
    pub fn near_plane(&self) -> f32 {
        near_plane_for(self.distance)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        // glam's directx projection is Y-up with depth 0..1, which is
        // what wgpu expects on every backend. The vulkan variant is
        // Y-down and renders the scene upside down.
        let proj = glam::camera::rh::proj::directx::perspective(
            FOV_Y,
            aspect.max(0.1),
            self.near_plane(),
            200.0,
        );
        let view = glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Z);
        proj * view
    }

    /// Drag in pixels. Sign chosen so dragging right swings the
    /// scene right, like grabbing it.
    pub fn orbit(&mut self, dx_px: f32, dy_px: f32) {
        self.yaw -= dx_px * 0.007;
        self.pitch = (self.pitch + dy_px * 0.007).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Drag in pixels; speed scales with distance so the scene
    /// tracks the finger at any zoom.
    pub fn pan(&mut self, dx_px: f32, dy_px: f32, viewport_height_px: f32) {
        let (right, up, _) = self.basis();
        let world_per_px = 2.0 * self.distance * (FOV_Y / 2.0).tan() / viewport_height_px.max(1.0);
        self.target += (-right * dx_px + up * dy_px) * world_per_px;
    }

    /// Multiplicative zoom: factor > 1 moves closer (pinch out,
    /// wheel up). Clamped so the camera never enters the cube or
    /// loses the scene.
    pub fn zoom(&mut self, factor: f32) {
        self.zoom_with_min(factor, MIN_DISTANCE);
    }

    /// Zoom with a caller-raised minimum distance, e.g. the
    /// selected object's bounding sphere plus a margin, so pinch
    /// zoom stops outside the object instead of entering it.
    /// Zooming back out from inside that minimum (possible after
    /// a pan) moves smoothly instead of jumping to the minimum.
    pub fn zoom_with_min(&mut self, factor: f32, min_distance: f32) {
        if factor > 0.0 && factor.is_finite() {
            let min = sanitize_min_distance(min_distance);
            let desired = self.distance / factor;
            self.distance = if desired < self.distance {
                // Already inside the minimum (pan, or a bigger
                // object got selected): zooming in must hold
                // position, never jump back out to the minimum.
                desired.max(min.min(self.distance))
            } else {
                desired
            }
            .min(MAX_DISTANCE);
        }
    }

    /// Zoom keeping the world point under a screen position
    /// fixed on screen: `ndc` is the pinch midpoint (or cursor)
    /// in -1..1, Y up. The target shifts by the anchor offset
    /// scaled with the distance change, so the scene grows
    /// around the fingers instead of around the screen center.
    /// When the distance clamp stops the zoom, the target does
    /// not move either — no drift while pinching against the
    /// minimum.
    pub fn zoom_toward(
        &mut self,
        factor: f32,
        min_distance: f32,
        ndc_x: f32,
        ndc_y: f32,
        aspect: f32,
    ) {
        if !(factor > 0.0 && factor.is_finite()) {
            return;
        }
        let (right, up, _) = self.basis();
        let tan_half = (FOV_Y / 2.0).tan();
        // Offset of the anchor ray from the target, per unit of
        // distance. The anchor point on the target plane is
        // target + offset * distance; after zooming it must
        // still sit at the same NDC, i.e. at
        // new_target + offset * new_distance.
        let offset = right * (ndc_x.clamp(-1.0, 1.0) * tan_half * aspect.max(0.1))
            + up * (ndc_y.clamp(-1.0, 1.0) * tan_half);
        let anchor = self.target + offset * self.distance;
        let before = self.distance;
        self.zoom_with_min(factor, min_distance);
        if self.distance != before {
            self.target = anchor - offset * self.distance;
        }
    }

    /// Project a world point to NDC. Returns `(ndc_x, ndc_y,
    /// view_depth)` where depth is the distance along the camera
    /// forward axis (smaller is nearer, for sorting overlays), or
    /// `None` when the point is behind the camera. NDC outside
    /// -1..1 simply means off-screen; that is the caller's call.
    pub fn project(&self, point: Vec3, aspect: f32) -> Option<(f32, f32, f32)> {
        let (_, _, forward) = self.basis();
        let view_depth = (point - self.eye()).dot(forward);
        if view_depth <= 0.0 {
            return None;
        }
        let clip = self.view_proj(aspect) * point.extend(1.0);
        if clip.w <= 1e-6 {
            return None;
        }
        Some((clip.x / clip.w, clip.y / clip.w, view_depth))
    }

    /// How much of a world axis's length survives projection, as a
    /// factor in 0..=1: 1 when the axis is parallel to the screen,
    /// near 0 when it points at the camera. See
    /// [`projected_axis_factor`].
    pub fn projected_axis_factor(&self, axis_world: Vec3) -> f32 {
        let (right, up, _) = self.basis();
        projected_axis_factor(axis_world, right, up)
    }

    /// Ray through a viewport point in NDC (-1..1, Y up).
    pub fn ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> Ray {
        let (right, up, forward) = self.basis();
        let tan_half = (FOV_Y / 2.0).tan();
        let dir = (forward + right * ndc_x * tan_half * aspect.max(0.1) + up * ndc_y * tan_half)
            .normalize();
        Ray {
            origin: self.eye(),
            dir,
        }
    }
}

/// A resolved camera for one frame: where the eye is, which
/// way it looks, and its lens. The orbit camera and a camera
/// object both resolve to this, so the renderer, picking, and
/// overlays share one projection path and look-through-camera
/// is the same code as the normal viewport, not a second one.
///
/// Convention matches desktop editors: a camera object looks
/// along its local -Z, with local +X right and +Y up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCamera {
    pub eye: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub forward: Vec3,
    /// Vertical field of view, radians.
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

impl ViewCamera {
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        (self.right, self.up, self.forward)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        // Same projection flavor as the orbit camera: glam's
        // directx perspective is Y-up with depth 0..1 for wgpu.
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fov_y.clamp(0.05, 3.0),
            aspect.max(0.1),
            self.near.max(0.001),
            self.far.max(self.near + 0.01),
        );
        let view = glam::camera::rh::view::look_at_mat4(self.eye, self.eye + self.forward, self.up);
        proj * view
    }

    /// Project a world point to NDC plus view depth, or `None`
    /// behind the eye. Same contract as [`OrbitCamera::project`].
    pub fn project(&self, point: Vec3, aspect: f32) -> Option<(f32, f32, f32)> {
        let view_depth = (point - self.eye).dot(self.forward);
        if view_depth <= 0.0 {
            return None;
        }
        let clip = self.view_proj(aspect) * point.extend(1.0);
        if clip.w <= 1e-6 {
            return None;
        }
        Some((clip.x / clip.w, clip.y / clip.w, view_depth))
    }

    /// Ray through a viewport point in NDC (-1..1, Y up).
    pub fn ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> Ray {
        let tan_half = (self.fov_y / 2.0).tan();
        let dir = (self.forward
            + self.right * ndc_x * tan_half * aspect.max(0.1)
            + self.up * ndc_y * tan_half)
            .normalize();
        Ray {
            origin: self.eye,
            dir,
        }
    }
}

impl OrbitCamera {
    /// This orbit camera as a resolved frame camera.
    pub fn view_camera(&self) -> ViewCamera {
        let (right, up, forward) = self.basis();
        ViewCamera {
            eye: self.eye(),
            right,
            up,
            forward,
            fov_y: FOV_Y,
            near: self.near_plane(),
            far: 200.0,
        }
    }
}

/// Lens settings of a camera object (Phase 4). The object's
/// transform says where it sits and aims; this says how it
/// sees. Ranges keep the projection matrix sane on any file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSettings {
    /// Vertical field of view, degrees.
    pub fov_deg: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for CameraSettings {
    fn default() -> Self {
        Self {
            fov_deg: 50.0,
            near: 0.1,
            far: 100.0,
        }
    }
}

impl CameraSettings {
    pub fn validate(&self) -> Result<(), String> {
        if !self.fov_deg.is_finite() || !(10.0..=120.0).contains(&self.fov_deg) {
            return Err(format!(
                "camera fov {} is outside 10 to 120 degrees",
                self.fov_deg
            ));
        }
        if !self.near.is_finite() || !(0.01..=10.0).contains(&self.near) {
            return Err(format!("camera near {} is outside 0.01 to 10", self.near));
        }
        if !self.far.is_finite() || self.far <= self.near || self.far > 1000.0 {
            return Err(format!(
                "camera far {} must be past near and at most 1000",
                self.far
            ));
        }
        Ok(())
    }

    /// Resolve against the camera object's world matrix. Scale
    /// in the chain is ignored for direction (a camera parented
    /// under a scaled mesh still aims where its rotation says,
    /// like lights); the eye is the world origin.
    pub fn view_camera(&self, world: Mat4) -> ViewCamera {
        let axis = |column: glam::Vec4, fallback: Vec3| {
            let dir = column.truncate();
            if dir.is_finite() && dir.length_squared() > 1e-12 {
                dir.normalize()
            } else {
                fallback
            }
        };
        let right = axis(world.x_axis, Vec3::X);
        let up = axis(world.y_axis, Vec3::Y);
        let forward = -axis(world.z_axis, Vec3::Z);
        ViewCamera {
            eye: world.transform_point3(Vec3::ZERO),
            right,
            up,
            forward,
            fov_y: self.fov_deg.to_radians(),
            near: self.near,
            far: self.far,
        }
    }

    /// World-space frustum corners for the viewport gizmo:
    /// near rectangle then far rectangle, each ordered
    /// top-left, top-right, bottom-right, bottom-left as seen
    /// through the camera. The far rectangle sits at
    /// `display_depth` (the caller caps it, so a 100-unit far
    /// plane does not draw lines across the whole scene); the
    /// shape still follows the real FOV and aspect.
    pub fn frustum_corners(&self, world: Mat4, aspect: f32, display_depth: f32) -> [Vec3; 8] {
        let view = self.view_camera(world);
        let tan_half = (view.fov_y / 2.0).tan();
        let rectangle = |depth: f32| {
            let half_h = tan_half * depth;
            let half_w = half_h * aspect.max(0.1);
            let center = view.eye + view.forward * depth;
            [
                center - view.right * half_w + view.up * half_h,
                center + view.right * half_w + view.up * half_h,
                center + view.right * half_w - view.up * half_h,
                center - view.right * half_w - view.up * half_h,
            ]
        };
        let near = rectangle(self.near.max(0.01));
        let far = rectangle(display_depth.max(self.near + 0.01));
        [
            near[0], near[1], near[2], near[3], far[0], far[1], far[2], far[3],
        ]
    }
}

/// One event's zoom factor, clamped so a noisy touch sample
/// cannot step the camera. Invalid factors are a no-op (1.0).
pub fn clamp_zoom_factor(factor: f32) -> f32 {
    if factor > 0.0 && factor.is_finite() {
        factor.clamp(1.0 / MAX_ZOOM_FACTOR_PER_EVENT, MAX_ZOOM_FACTOR_PER_EVENT)
    } else {
        1.0
    }
}

/// Gesture motion state kept outside [`OrbitCamera`] so the
/// camera itself stays plain serializable data: a damped zoom
/// goal plus smoothed drag velocity for release inertia.
///
/// Pinch/wheel events only move the goal; [`CameraMotion::step`]
/// eases the real distance toward it once per frame (log-space
/// exponential approach — critically damped, no overshoot),
/// zooming around the latest pinch midpoint. Orbit/pan drags
/// apply 1:1 while the finger is down and only record a
/// smoothed velocity; on release a scaled-down, fast-decaying
/// inertia glides to an exact stop. Any new press cancels it.
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraMotion {
    zoom_goal: Option<f32>,
    zoom_anchor_ndc: (f32, f32),
    zoom_aspect: f32,
    orbit_velocity: (f32, f32),
    pan_velocity: (f32, f32),
    inertia_orbit: (f32, f32),
    inertia_pan: (f32, f32),
}

impl CameraMotion {
    /// Queue one pinch/wheel event. The goal accumulates from
    /// the previous goal (not the still-settling distance), so
    /// a fast pinch is not eaten by the damping lag.
    pub fn queue_zoom(
        &mut self,
        camera: &OrbitCamera,
        factor: f32,
        min_distance: f32,
        anchor_ndc: (f32, f32),
        aspect: f32,
    ) {
        let factor = clamp_zoom_factor(factor);
        let base = self.zoom_goal.unwrap_or(camera.distance);
        let min = sanitize_min_distance(min_distance);
        let desired = base / factor;
        let goal = if desired < base {
            // Same inside-the-minimum guard as zoom_with_min:
            // pinching in never queues a jump back out.
            desired.max(min.min(base))
        } else {
            desired
        }
        .min(MAX_DISTANCE);
        self.zoom_goal = Some(goal);
        self.zoom_anchor_ndc = (anchor_ndc.0.clamp(-1.0, 1.0), anchor_ndc.1.clamp(-1.0, 1.0));
        self.zoom_aspect = aspect.max(0.1);
    }

    /// Record one orbit drag delta for the velocity estimate.
    /// Exponential smoothing over ~45 ms rejects single-sample
    /// touch jitter without lagging the drag itself.
    pub fn note_orbit(&mut self, dx_px: f32, dy_px: f32, dt: f32) {
        self.orbit_velocity = smoothed_velocity(self.orbit_velocity, dx_px, dy_px, dt);
    }

    pub fn note_pan(&mut self, dx_px: f32, dy_px: f32, dt: f32) {
        self.pan_velocity = smoothed_velocity(self.pan_velocity, dx_px, dy_px, dt);
    }

    /// Finger lifted. With `allow_inertia` (a real drag that
    /// was still moving at lift) the smoothed velocity becomes
    /// a scaled-down glide; otherwise everything stops here.
    pub fn release(&mut self, allow_inertia: bool) {
        self.inertia_orbit = if allow_inertia {
            inertia_from(self.orbit_velocity)
        } else {
            (0.0, 0.0)
        };
        self.inertia_pan = if allow_inertia {
            inertia_from(self.pan_velocity)
        } else {
            (0.0, 0.0)
        };
        self.orbit_velocity = (0.0, 0.0);
        self.pan_velocity = (0.0, 0.0);
    }

    /// Stop inertia and forget drag velocity (new press, tool
    /// or mode switch). A queued zoom goal still settles: it
    /// is where the fingers already asked to go.
    pub fn cancel_inertia(&mut self) {
        self.orbit_velocity = (0.0, 0.0);
        self.pan_velocity = (0.0, 0.0);
        self.inertia_orbit = (0.0, 0.0);
        self.inertia_pan = (0.0, 0.0);
    }

    /// Stop everything (suspend, project load, view reset):
    /// stale motion must never pull a swapped-in camera back.
    pub fn cancel(&mut self) {
        *self = Self::default();
    }

    pub fn is_animating(&self) -> bool {
        self.zoom_goal.is_some()
            || self.inertia_orbit != (0.0, 0.0)
            || self.inertia_pan != (0.0, 0.0)
    }

    /// Advance one frame. `dt` is clamped so a stall or resume
    /// cannot teleport the camera; `min_distance` is the
    /// current selection bound, re-checked here because the
    /// selection may change while a zoom is still settling.
    pub fn step(
        &mut self,
        camera: &mut OrbitCamera,
        dt: f32,
        min_distance: f32,
        viewport_height_px: f32,
    ) {
        let dt = dt.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        if let Some(goal) = self.zoom_goal {
            let min = sanitize_min_distance(min_distance);
            // Zooming in stops at the minimum even if the goal
            // was queued against a smaller one; zooming out
            // from inside the minimum stays smooth.
            let goal = if goal < camera.distance {
                goal.max(min.min(camera.distance))
            } else {
                goal
            };
            let log_ratio = (goal / camera.distance).ln();
            if log_ratio.abs() < 0.0008 {
                // Snap the last fraction so the zoom ends
                // exactly instead of creeping forever.
                let factor = camera.distance / goal;
                camera.zoom_toward(
                    factor,
                    min,
                    self.zoom_anchor_ndc.0,
                    self.zoom_anchor_ndc.1,
                    self.zoom_aspect,
                );
                self.zoom_goal = None;
            } else {
                let approach = 1.0 - (-ZOOM_DAMP_RATE * dt).exp();
                let next = camera.distance * (log_ratio * approach).exp();
                let factor = camera.distance / next;
                camera.zoom_toward(
                    factor,
                    min,
                    self.zoom_anchor_ndc.0,
                    self.zoom_anchor_ndc.1,
                    self.zoom_aspect,
                );
            }
        }
        if self.inertia_orbit != (0.0, 0.0) {
            camera.orbit(self.inertia_orbit.0 * dt, self.inertia_orbit.1 * dt);
            self.inertia_orbit = decayed(self.inertia_orbit, dt);
        }
        if self.inertia_pan != (0.0, 0.0) {
            camera.pan(
                self.inertia_pan.0 * dt,
                self.inertia_pan.1 * dt,
                viewport_height_px,
            );
            self.inertia_pan = decayed(self.inertia_pan, dt);
        }
    }
}

fn smoothed_velocity(current: (f32, f32), dx_px: f32, dy_px: f32, dt: f32) -> (f32, f32) {
    let dt = dt.clamp(0.001, 0.1);
    // Cap the instantaneous estimate: a centroid jump is not
    // finger speed and must not become release inertia.
    let instant = (
        (dx_px / dt).clamp(-3000.0, 3000.0),
        (dy_px / dt).clamp(-3000.0, 3000.0),
    );
    let alpha = 1.0 - (-dt / 0.045).exp();
    (
        current.0 + (instant.0 - current.0) * alpha,
        current.1 + (instant.1 - current.1) * alpha,
    )
}

fn inertia_from(velocity: (f32, f32)) -> (f32, f32) {
    let speed = velocity.0.hypot(velocity.1);
    if speed < INERTIA_MIN_SPEED {
        return (0.0, 0.0);
    }
    let scale = (INERTIA_SCALE).min(INERTIA_MAX_SPEED / speed);
    (velocity.0 * scale, velocity.1 * scale)
}

fn decayed(velocity: (f32, f32), dt: f32) -> (f32, f32) {
    let next = (
        velocity.0 * (-dt / INERTIA_TAU).exp(),
        velocity.1 * (-dt / INERTIA_TAU).exp(),
    );
    // Exact stop below the cutoff: no endless sub-pixel drift.
    if next.0.hypot(next.1) < INERTIA_CUTOFF_SPEED {
        (0.0, 0.0)
    } else {
        next
    }
}

/// Near plane for an orbit distance: distance/20, floored so
/// close-ups do not clip the selected face, capped so zoomed-out
/// depth precision stays usable.
pub fn near_plane_for(distance: f32) -> f32 {
    (distance / 20.0).clamp(0.05, 1.0)
}

/// A caller-supplied zoom minimum, made safe to clamp against:
/// NaN (a bounds computation gone wrong) falls back to the
/// global floor instead of poisoning every comparison, and
/// +infinity clamps to the maximum like any huge bound.
fn sanitize_min_distance(min_distance: f32) -> f32 {
    if min_distance.is_nan() {
        MIN_DISTANCE
    } else {
        min_distance.clamp(MIN_DISTANCE, MAX_DISTANCE)
    }
}

/// Minimum orbit distance that keeps the eye outside a bounding
/// sphere (`center`, `radius`) around a possibly different orbit
/// `target`, with a margin. Never below the global minimum.
///
/// The margin is at least 0.35, and grows for large spheres so
/// it always clears the near plane at the resulting distance:
/// near is distance/20 (capped at 1.0), so a flat 0.35 margin
/// on a radius-15 object put the eye 0.35 from the surface
/// with a 0.77 near plane — the front faces clipped away as
/// if the camera had entered the object. Margin > needed/19
/// guarantees margin > near at the final distance; the 1.15
/// cap covers the near-plane cap of 1.0 with room to spare.
///
/// Non-finite input never yields NaN: a NaN center/radius (no
/// usable bound) returns the global floor, an infinite radius
/// returns the maximum distance.
pub fn min_distance_outside(target: Vec3, center: Vec3, radius: f32) -> f32 {
    let offset = (center - target).length();
    if offset.is_nan() || radius.is_nan() {
        return MIN_DISTANCE;
    }
    let needed = offset + radius.max(0.0);
    if !needed.is_finite() {
        return MAX_DISTANCE;
    }
    let margin = (needed / 19.0 + 0.05).clamp(0.35, 1.15);
    (needed + margin).clamp(MIN_DISTANCE, MAX_DISTANCE)
}

/// Projected length factor for a gizmo axis: the screen length of
/// a unit world axis, relative to an axis parallel to the screen
/// (which projects at full length). `right`/`up` are the camera
/// basis from [`OrbitCamera::basis`]; the axis need not be unit.
///
/// Derivation: at the gizmo's depth, a world offset `v` moves on
/// screen by `base * (v·right, -v·up)` points, where `base` is the
/// points-per-world-unit scale. The viewport aspect cancels —
/// NDC x is divided by aspect but multiplied back by the viewport
/// width — so the factor needs no viewport size and is simply
/// `sqrt((a·right)^2 + (a·up)^2)` for a unit axis, i.e.
/// `sqrt(1 - (a·forward)^2)`. This is the orthographic-at-center
/// approximation; exact endpoints still come from
/// [`OrbitCamera::project`]. The gizmo uses the factor to skip
/// axes pointing at the camera and to correct drag sensitivity
/// (`world_per_point / factor`) on foreshortened axes. A zero or
/// non-finite axis yields 0.
pub fn projected_axis_factor(axis_world: Vec3, right: Vec3, up: Vec3) -> f32 {
    if !axis_world.is_finite() || axis_world.length_squared() <= 1e-12 {
        return 0.0;
    }
    let axis = axis_world.normalize();
    let (x, y) = (axis.dot(right), axis.dot(up));
    (x * x + y * y).sqrt().clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

/// Slab test against an axis-aligned box. Returns the hit distance
/// along the ray, or None on a miss. Used for tap-to-select.
pub fn ray_aabb(ray: Ray, center: Vec3, half_extents: Vec3) -> Option<f32> {
    let min = center - half_extents;
    let max = center + half_extents;
    let mut t_min = 0.0_f32;
    let mut t_max = f32::INFINITY;
    for axis in 0..3 {
        let (o, d) = (ray.origin[axis], ray.dir[axis]);
        if d.abs() < 1e-8 {
            if o < min[axis] || o > max[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let (mut t0, mut t1) = ((min[axis] - o) * inv, (max[axis] - o) * inv);
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            t_min = t_min.max(t0);
            t_max = t_max.min(t1);
            if t_max < t_min {
                return None;
            }
        }
    }
    Some(t_min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }

    #[test]
    fn orbit_moves_eye_but_keeps_distance() {
        let mut cam = OrbitCamera::starter();
        let before = cam.eye();
        cam.orbit(120.0, 40.0);
        assert!(!close(before, cam.eye()));
        assert!((cam.eye() - cam.target).length() - cam.distance < 1e-4);
    }

    #[test]
    fn pitch_clamps_before_the_pole() {
        let mut cam = OrbitCamera::starter();
        cam.orbit(0.0, 100_000.0);
        assert!(cam.pitch <= MAX_PITCH);
        cam.orbit(0.0, -200_000.0);
        assert!(cam.pitch >= -MAX_PITCH);
    }

    #[test]
    fn pan_moves_target_sideways() {
        let mut cam = OrbitCamera::starter();
        let before = cam.target;
        cam.pan(100.0, 0.0, 720.0);
        assert!(!close(before, cam.target));
        // Panning must not change zoom.
        assert_eq!(cam.distance, OrbitCamera::starter().distance);
    }

    #[test]
    fn zoom_clamps_both_ends() {
        let mut cam = OrbitCamera::starter();
        cam.zoom(1000.0);
        assert_eq!(cam.distance, MIN_DISTANCE);
        cam.zoom(0.0001);
        assert_eq!(cam.distance, MAX_DISTANCE);
        cam.zoom(0.0);
        assert_eq!(cam.distance, MAX_DISTANCE);
    }

    #[test]
    fn center_ray_hits_the_cube() {
        let cam = OrbitCamera::starter();
        let ray = cam.ray(0.0, 0.0, 16.0 / 9.0);
        let hit = ray_aabb(ray, Vec3::new(0.0, 0.0, 1.0), Vec3::ONE);
        assert!(hit.is_some_and(|t| t > 0.0));
    }

    #[test]
    fn corner_ray_misses_the_cube() {
        let cam = OrbitCamera::starter();
        let ray = cam.ray(0.95, 0.95, 16.0 / 9.0);
        assert_eq!(ray_aabb(ray, Vec3::new(0.0, 0.0, 1.0), Vec3::ONE), None);
    }

    #[test]
    fn project_target_is_screen_center() {
        let cam = OrbitCamera::starter();
        let (x, y, depth) = cam.project(cam.target, 16.0 / 9.0).expect("in front");
        assert!(x.abs() < 1e-4 && y.abs() < 1e-4);
        assert!((depth - cam.distance).abs() < 1e-3);
    }

    #[test]
    fn project_behind_camera_is_none() {
        let cam = OrbitCamera::starter();
        let (_, _, forward) = cam.basis();
        assert_eq!(cam.project(cam.eye() - forward * 5.0, 1.0), None);
    }

    #[test]
    fn project_right_and_up_are_positive() {
        let cam = OrbitCamera::starter();
        let (right, up, _) = cam.basis();
        let (x, _, _) = cam.project(cam.target + right, 1.0).expect("in front");
        let (_, y, _) = cam.project(cam.target + up, 1.0).expect("in front");
        assert!(x > 0.0 && y > 0.0);
    }

    #[test]
    fn reset_restores_starter_view() {
        let mut cam = OrbitCamera::starter();
        cam.orbit(200.0, 90.0);
        cam.pan(50.0, 50.0, 720.0);
        cam.zoom(2.0);
        cam.reset();
        let fresh = OrbitCamera::starter();
        assert!(close(cam.eye(), fresh.eye()));
        assert!(close(cam.target, fresh.target));
    }

    #[test]
    fn zoom_with_min_stops_outside_selected_object() {
        // A unit cube at the target: bounding radius sqrt(3).
        let min = min_distance_outside(
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            3.0_f32.sqrt(),
        );
        assert!((min - (3.0_f32.sqrt() + 0.35)).abs() < 1e-6);
        let mut cam = OrbitCamera::starter();
        cam.zoom_with_min(1000.0, min);
        assert_eq!(cam.distance, min);
        // Eye stays outside the bounding sphere.
        assert!((cam.eye() - cam.target).length() > 3.0_f32.sqrt());
        // Nothing selected: the global floor is 1.2, not inside.
        let mut cam = OrbitCamera::starter();
        cam.zoom(1000.0);
        assert_eq!(cam.distance, 1.2);
        // Zooming out from inside the minimum is smooth, no jump.
        let mut cam = OrbitCamera::starter();
        cam.distance = 1.5;
        cam.zoom_with_min(0.9, min);
        assert!(cam.distance > 1.5 && cam.distance < min);
        // A huge selected object cannot push the minimum past max.
        assert_eq!(
            min_distance_outside(Vec3::ZERO, Vec3::ZERO, 10_000.0),
            MAX_DISTANCE
        );
    }

    #[test]
    fn min_distance_margin_clears_near_plane_for_large_objects() {
        // Radius 15: the old flat 0.35 margin sat inside the
        // near plane (15.35/20 = 0.77), clipping the front
        // faces at full zoom-in. The margin must clear it.
        for radius in [3.0, 8.0, 15.0, 30.0, 55.0] {
            let min = min_distance_outside(Vec3::ZERO, Vec3::ZERO, radius);
            assert!(min > radius, "radius {radius}: min {min} inside sphere");
            assert!(
                min - radius > near_plane_for(min),
                "radius {radius}: margin {} vs near {}",
                min - radius,
                near_plane_for(min)
            );
            let mut cam = OrbitCamera::starter();
            cam.distance = MAX_DISTANCE;
            cam.zoom_with_min(1000.0, min);
            assert_eq!(cam.distance, min);
            assert!((cam.eye() - cam.target).length() > radius);
        }
        // Offset center: target away from the sphere center,
        // eye still stops outside the sphere.
        let center = Vec3::new(4.0, 0.0, 1.0);
        let min = min_distance_outside(Vec3::new(0.0, 0.0, 1.0), center, 2.0);
        // needed 6.0, margin 6/19 + 0.05 (above the 0.35 floor).
        assert!((min - (6.0 + 6.0 / 19.0 + 0.05)).abs() < 1e-6, "min {min}");
        assert!(min - 6.0 > near_plane_for(min));
        // Degenerate bounds never produce NaN.
        assert_eq!(
            min_distance_outside(Vec3::ZERO, Vec3::splat(f32::NAN), 2.0),
            MIN_DISTANCE
        );
        assert_eq!(
            min_distance_outside(Vec3::ZERO, Vec3::ZERO, f32::NAN),
            MIN_DISTANCE
        );
        assert_eq!(
            min_distance_outside(Vec3::ZERO, Vec3::ZERO, f32::INFINITY),
            MAX_DISTANCE
        );
        assert_eq!(
            min_distance_outside(Vec3::ZERO, Vec3::ZERO, -5.0),
            MIN_DISTANCE
        );
        // A NaN minimum handed to zoom falls back to the floor,
        // on both the instant and queued paths.
        let mut cam = OrbitCamera::starter();
        cam.zoom_with_min(1000.0, f32::NAN);
        assert_eq!(cam.distance, MIN_DISTANCE);
        let mut cam = OrbitCamera::starter();
        let mut motion = CameraMotion::default();
        motion.queue_zoom(&cam, 1.22, f32::NAN, (0.0, 0.0), 1.8);
        for _ in 0..60 {
            motion.step(&mut cam, 1.0 / 60.0, f32::NAN, 720.0);
        }
        assert!(cam.distance.is_finite() && cam.distance < 11.0);
    }

    #[test]
    fn near_plane_scales_with_distance() {
        assert!((near_plane_for(1.2) - 0.06).abs() < 1e-6);
        assert!((near_plane_for(11.0) - 0.55).abs() < 1e-6);
        assert_eq!(near_plane_for(60.0), 1.0);
        assert_eq!(near_plane_for(0.0), 0.05);
    }

    #[test]
    fn projected_axis_factor_at_starter_camera() {
        // Starter yaw -0.785, pitch 0.55: X and Y sit
        // near-symmetrically at yaw ~-45 degrees, so their
        // factors nearly match; Z's factor is cos(pitch).
        let cam = OrbitCamera::starter();
        let x = cam.projected_axis_factor(Vec3::X);
        let y = cam.projected_axis_factor(Vec3::Y);
        let z = cam.projected_axis_factor(Vec3::Z);
        assert!((x - 0.798).abs() < 1e-3, "x factor {x}");
        assert!((y - x).abs() < 1e-3, "x {x} vs y {y}");
        assert!((z - 0.55_f32.cos()).abs() < 1e-4, "z factor {z}");

        // Cross-check against exact projection: the screen length
        // of a short axis segment at the target, relative to the
        // camera-right segment, matches the factor.
        let aspect = 16.0 / 9.0;
        let screen_len = |point: Vec3| {
            let (cx, cy, _) = cam.project(cam.target, aspect).unwrap();
            let (px, py, _) = cam.project(point, aspect).unwrap();
            // NDC to points on a 1600x900 viewport.
            Vec3::new((px - cx) * 800.0, (py - cy) * 450.0, 0.0).length()
        };
        let (right, _, _) = cam.basis();
        let base = screen_len(cam.target + right * 0.01);
        for (axis, factor) in [(Vec3::X, x), (Vec3::Y, y), (Vec3::Z, z)] {
            let ratio = screen_len(cam.target + axis * 0.01) / base;
            assert!(
                (ratio - factor).abs() < 1e-3,
                "axis {axis} projected ratio {ratio} vs factor {factor}"
            );
        }
    }

    #[test]
    fn projected_axis_factor_near_camera_axis() {
        let cam = OrbitCamera::starter();
        let (right, up, forward) = cam.basis();
        // Screen-parallel axes project at full length; the view
        // axis itself collapses to a point.
        assert!((projected_axis_factor(right, right, up) - 1.0).abs() < 1e-6);
        assert!((projected_axis_factor(up, right, up) - 1.0).abs() < 1e-6);
        assert!(projected_axis_factor(forward, right, up) < 1e-6);
        assert!(projected_axis_factor(-forward, right, up) < 1e-6);
        // 10 degrees off the view axis: factor is sin(10 degrees).
        let tilted = forward * 10.0_f32.to_radians().cos() + right * 10.0_f32.to_radians().sin();
        let factor = projected_axis_factor(tilted, right, up);
        assert!(
            (factor - 10.0_f32.to_radians().sin()).abs() < 1e-5,
            "near-axis factor {factor}"
        );
        // Non-unit axes normalize; degenerate axes yield 0.
        assert!((projected_axis_factor(right * 5.0, right, up) - 1.0).abs() < 1e-6);
        assert_eq!(projected_axis_factor(Vec3::ZERO, right, up), 0.0);
        assert_eq!(projected_axis_factor(Vec3::splat(f32::NAN), right, up), 0.0);
    }

    #[test]
    fn zoom_factor_clamps_per_event() {
        assert_eq!(clamp_zoom_factor(1.05), 1.05);
        assert_eq!(clamp_zoom_factor(4.0), MAX_ZOOM_FACTOR_PER_EVENT);
        assert_eq!(clamp_zoom_factor(0.1), 1.0 / MAX_ZOOM_FACTOR_PER_EVENT);
        // Invalid factors are a no-op, never a jump.
        assert_eq!(clamp_zoom_factor(0.0), 1.0);
        assert_eq!(clamp_zoom_factor(-2.0), 1.0);
        assert_eq!(clamp_zoom_factor(f32::NAN), 1.0);
        assert_eq!(clamp_zoom_factor(f32::INFINITY), 1.0);
    }

    #[test]
    fn zoom_toward_keeps_midpoint_point_fixed() {
        let aspect = 16.0 / 9.0;
        let (ndc_x, ndc_y) = (0.5, -0.3);
        let mut cam = OrbitCamera::starter();
        // World point on the target plane under the midpoint.
        let (right, up, _) = cam.basis();
        let tan_half = (FOV_Y / 2.0).tan();
        let anchor = cam.target
            + (right * (ndc_x * tan_half * aspect) + up * (ndc_y * tan_half)) * cam.distance;
        let (x0, y0, _) = cam.project(anchor, aspect).expect("in front");
        assert!((x0 - ndc_x).abs() < 1e-4 && (y0 - ndc_y).abs() < 1e-4);

        cam.zoom_toward(2.0, MIN_DISTANCE, ndc_x, ndc_y, aspect);
        assert!((cam.distance - 5.5).abs() < 1e-5);
        let (x1, y1, _) = cam.project(anchor, aspect).expect("in front");
        assert!(
            (x1 - ndc_x).abs() < 1e-4 && (y1 - ndc_y).abs() < 1e-4,
            "anchor drifted to ({x1}, {y1})"
        );

        // Zooming back out around the same midpoint restores
        // the original framing.
        cam.zoom_toward(0.5, MIN_DISTANCE, ndc_x, ndc_y, aspect);
        assert!(close(cam.target, OrbitCamera::starter().target));
        assert!((cam.distance - 11.0).abs() < 1e-4);

        // Center zoom is plain zoom: target untouched.
        let mut cam = OrbitCamera::starter();
        cam.zoom_toward(2.0, MIN_DISTANCE, 0.0, 0.0, aspect);
        assert!(close(cam.target, OrbitCamera::starter().target));
    }

    #[test]
    fn zoom_in_from_inside_minimum_never_jumps_out() {
        // Selected-object minimum 2.08, camera already at 1.5
        // after a pan: pinching in holds, pinching out leaves
        // smoothly. Both the instant and queued paths.
        let min = 2.08;
        let mut cam = OrbitCamera::starter();
        cam.distance = 1.5;
        cam.zoom_with_min(1.1, min);
        assert_eq!(cam.distance, 1.5);
        cam.zoom_toward(1.1, min, 0.4, 0.2, 1.8);
        assert_eq!(cam.distance, 1.5);
        assert!(close(cam.target, OrbitCamera::starter().target));

        let mut motion = CameraMotion::default();
        motion.queue_zoom(&cam, 1.1, min, (0.0, 0.0), 1.8);
        for _ in 0..60 {
            motion.step(&mut cam, 1.0 / 60.0, min, 720.0);
        }
        assert_eq!(cam.distance, 1.5);
        assert!(!motion.is_animating());
    }

    #[test]
    fn damped_zoom_converges_without_overshoot() {
        let aspect = 16.0 / 9.0;
        let mut cam = OrbitCamera::starter();
        let mut motion = CameraMotion::default();
        // Four pinch events of 1.2x: goal is 11 / 1.2^4.
        for _ in 0..4 {
            motion.queue_zoom(&cam, 1.2, MIN_DISTANCE, (0.5, -0.3), aspect);
        }
        let goal = 11.0 / 1.2_f32.powi(4);
        let mut previous = cam.distance;
        let mut frames = 0;
        while motion.is_animating() && frames < 120 {
            motion.step(&mut cam, 1.0 / 60.0, MIN_DISTANCE, 720.0);
            // Monotonic approach, never past the goal.
            assert!(cam.distance < previous, "distance rose mid-settle");
            assert!(cam.distance >= goal - 1e-4, "overshot the goal");
            previous = cam.distance;
            frames += 1;
        }
        assert!(!motion.is_animating(), "zoom never settled");
        assert!(frames <= 36, "settled in {frames} frames, want < 0.6 s");
        assert!((cam.distance - goal).abs() / goal < 0.001);
        // Settled means settled: further steps change nothing.
        let settled = cam;
        motion.step(&mut cam, 1.0 / 60.0, MIN_DISTANCE, 720.0);
        assert_eq!(cam.distance, settled.distance);
        assert!(close(cam.target, settled.target));
    }

    #[test]
    fn damped_zoom_stops_at_selection_minimum() {
        let mut cam = OrbitCamera::starter();
        let mut motion = CameraMotion::default();
        // Pinch in hard against a selected object's minimum.
        for _ in 0..40 {
            motion.queue_zoom(&cam, 1.22, 3.0, (0.3, 0.1), 1.8);
        }
        for _ in 0..120 {
            motion.step(&mut cam, 1.0 / 60.0, 3.0, 720.0);
            assert!(cam.distance >= 3.0 - 1e-5, "entered the object");
        }
        assert!((cam.distance - 3.0).abs() < 1e-3);
        assert!(!motion.is_animating());
    }

    #[test]
    fn zoom_step_dt_clamp_prevents_teleport() {
        let mut cam = OrbitCamera::starter();
        let mut motion = CameraMotion::default();
        motion.queue_zoom(&cam, 1.22, MIN_DISTANCE, (0.0, 0.0), 1.8);
        // A 10 s stall (resume) moves at most one clamped step.
        motion.step(&mut cam, 10.0, MIN_DISTANCE, 720.0);
        assert!(cam.distance > 11.0 / 1.22, "teleported to the goal");
        assert!(cam.distance < 11.0);
    }

    #[test]
    fn release_inertia_glides_then_stops_exactly() {
        let mut cam = OrbitCamera::starter();
        let mut motion = CameraMotion::default();
        // Fast drag: 12 px per 90 Hz event for a while.
        for _ in 0..20 {
            cam.orbit(12.0, 0.0);
            motion.note_orbit(12.0, 0.0, 1.0 / 90.0);
        }
        let yaw_at_release = cam.yaw;
        motion.release(true);
        assert!(motion.is_animating());
        let mut frames = 0;
        while motion.is_animating() && frames < 120 {
            motion.step(&mut cam, 1.0 / 60.0, MIN_DISTANCE, 720.0);
            frames += 1;
        }
        assert!(!motion.is_animating(), "inertia never stopped");
        assert!(frames <= 30, "glide lasted {frames} frames");
        // Same direction as the drag, but a glide-stop: well
        // under the drag's own 240 px of travel.
        let glide_px = (yaw_at_release - cam.yaw).abs() / 0.007;
        assert!(glide_px > 1.0 && glide_px < 60.0, "glide {glide_px} px");
        let stopped = cam.yaw;
        motion.step(&mut cam, 1.0 / 60.0, MIN_DISTANCE, 720.0);
        assert_eq!(cam.yaw, stopped, "drift after stop");
    }

    #[test]
    fn camera_object_projection_matrix_centers_its_target() {
        // Camera at (0,-10,1) with identity rotation looks
        // along -Z (down); rotate +90 about X so -Z aims +Y,
        // at the cube spot (0,0,1).
        let settings = CameraSettings::default();
        let world = Mat4::from_rotation_translation(
            glam::Quat::from_axis_angle(Vec3::X, std::f32::consts::FRAC_PI_2),
            Vec3::new(0.0, -10.0, 1.0),
        );
        let view = settings.view_camera(world);
        assert!(
            (view.forward - Vec3::Y).length() < 1e-5,
            "fwd {}",
            view.forward
        );
        assert!((view.up - Vec3::Z).length() < 1e-5, "up {}", view.up);
        let (ndc_x, ndc_y, depth) = view
            .project(Vec3::new(0.0, 0.0, 1.0), 16.0 / 9.0)
            .expect("target in front");
        assert!(
            ndc_x.abs() < 1e-5 && ndc_y.abs() < 1e-5,
            "ndc {ndc_x} {ndc_y}"
        );
        assert!((depth - 10.0).abs() < 1e-4);
        // A point above the target projects up (positive NDC y),
        // and a point behind the eye does not project at all.
        let (_, above_y, _) = view.project(Vec3::new(0.0, 0.0, 3.0), 1.0).unwrap();
        assert!(above_y > 0.0);
        assert!(view.project(Vec3::new(0.0, -20.0, 1.0), 1.0).is_none());
        // FOV: at depth 10 with 50-degree vertical FOV, the top
        // edge sits at 10*tan(25deg) above center.
        let edge = 10.0 * (25.0_f32.to_radians()).tan();
        let (_, edge_y, _) = view.project(Vec3::new(0.0, 0.0, 1.0 + edge), 1.0).unwrap();
        assert!((edge_y - 1.0).abs() < 1e-4, "fov edge ndc {edge_y}");
        // Frustum corners: far rectangle is wider and ahead.
        let corners = settings.frustum_corners(world, 16.0 / 9.0, 8.0);
        assert!(corners[4].y > corners[0].y);
        assert!((corners[5] - corners[4]).length() > (corners[1] - corners[0]).length());
        // Validation ranges.
        assert!(settings.validate().is_ok());
        assert!(CameraSettings {
            fov_deg: 200.0,
            ..settings
        }
        .validate()
        .is_err());
        assert!(CameraSettings {
            near: 5.0,
            far: 1.0,
            ..settings
        }
        .validate()
        .is_err());
    }

    #[test]
    fn orbit_view_camera_matches_orbit_projection() {
        let orbit = OrbitCamera::starter();
        let view = orbit.view_camera();
        let point = Vec3::new(1.0, 2.0, 3.0);
        let a = orbit.project(point, 1.8).unwrap();
        let b = view.project(point, 1.8).unwrap();
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
        let ray = view.ray(0.0, 0.0, 1.8);
        assert!((ray.dir - view.forward).length() < 1e-6);
    }

    #[test]
    fn slow_or_cancelled_release_has_no_inertia() {
        let mut cam = OrbitCamera::starter();
        let mut motion = CameraMotion::default();
        // Slow drag, then lift: no glide.
        for _ in 0..20 {
            motion.note_orbit(0.5, 0.0, 1.0 / 90.0);
        }
        motion.release(true);
        assert!(!motion.is_animating());
        // Fast drag cancelled by a new press: no glide either.
        for _ in 0..20 {
            motion.note_orbit(12.0, 0.0, 1.0 / 90.0);
        }
        motion.cancel_inertia();
        motion.release(true);
        assert!(!motion.is_animating());
        let yaw = cam.yaw;
        motion.step(&mut cam, 1.0 / 60.0, MIN_DISTANCE, 720.0);
        assert_eq!(cam.yaw, yaw);
    }
}
