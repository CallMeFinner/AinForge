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
            0.8,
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
        let world_per_px =
            2.0 * self.distance * (0.8_f32 / 2.0).tan() / viewport_height_px.max(1.0);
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
            let min = min_distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
            let desired = self.distance / factor;
            self.distance = if desired < self.distance {
                desired.max(min)
            } else {
                desired
            }
            .min(MAX_DISTANCE);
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
        let tan_half = (0.8_f32 / 2.0).tan();
        let dir = (forward + right * ndc_x * tan_half * aspect.max(0.1) + up * ndc_y * tan_half)
            .normalize();
        Ray {
            origin: self.eye(),
            dir,
        }
    }
}

/// Near plane for an orbit distance: distance/20, floored so
/// close-ups do not clip the selected face, capped so zoomed-out
/// depth precision stays usable.
pub fn near_plane_for(distance: f32) -> f32 {
    (distance / 20.0).clamp(0.05, 1.0)
}

/// Minimum orbit distance that keeps the eye outside a bounding
/// sphere (`center`, `radius`) around a possibly different orbit
/// `target`, with a small margin. Never below the global minimum.
pub fn min_distance_outside(target: Vec3, center: Vec3, radius: f32) -> f32 {
    let needed = (center - target).length() + radius.max(0.0) + 0.35;
    needed.clamp(MIN_DISTANCE, MAX_DISTANCE)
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
}
