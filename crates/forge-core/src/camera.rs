//! Orbit camera and tap picking.
//!
//! Z is up, matching the grid floor and the inspector's Z field.
//! Yaw/pitch/distance around a target is the simplest camera that
//! feels right with one finger, and it cannot roll or flip.

use glam::{Mat4, Vec3};

const MIN_DISTANCE: f32 = 2.5;
const MAX_DISTANCE: f32 = 60.0;
/// Pitch stops just short of the poles so the view never flips.
const MAX_PITCH: f32 = 1.45;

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

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        // glam's directx projection is Y-up with depth 0..1, which is
        // what wgpu expects on every backend. The vulkan variant is
        // Y-down and renders the scene upside down.
        let proj = glam::camera::rh::proj::directx::perspective(0.8, aspect.max(0.1), 0.1, 200.0);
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
        if factor > 0.0 {
            self.distance = (self.distance / factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
        }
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
}
