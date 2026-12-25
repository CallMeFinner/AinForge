//! UI scale normalization.
//!
//! The Thumb Forge layout is designed in a 1604 x 720 point space
//! (landscape phone). winit reports a native pixels-per-point that
//! varies by device density, so without this fit the same layout
//! would render tiny on one phone and overflow on another. The fit
//! sets egui's zoom so one design point maps to the same fraction
//! of the screen everywhere.
//!
//! Gesture and viewport math stays in physical pixels: the app
//! converts the layout's viewport rect with
//! `Context::pixels_per_point`, which already includes this zoom.

/// Design space the layout sizes in `ui.rs` are written against.
const DESIGN_W: f32 = 1604.0;
const DESIGN_H: f32 = 720.0;
/// Clamp so a strange surface (desktop window, split screen) can
/// never zoom the UI into unreadability either way.
const MIN_PPP: f32 = 0.5;
const MAX_PPP: f32 = 4.0;

/// Zoom factor that fits the design space into the surface, or
/// `None` when the surface is not a usable landscape size yet
/// (first frame, rotation in progress). Returning `None` leaves
/// the current zoom untouched instead of locking a bad fit.
pub fn zoom_factor(surface_px: [u32; 2], native_ppp: f32) -> Option<f32> {
    let [w, h] = surface_px;
    if w <= h || h == 0 || native_ppp <= 0.0 {
        return None;
    }
    let target_ppp = (w as f32 / DESIGN_W)
        .min(h as f32 / DESIGN_H)
        .clamp(MIN_PPP, MAX_PPP);
    Some(target_ppp / native_ppp)
}

/// Call once per frame before the egui pass. Recomputed from the
/// live surface size, so resize and rotation re-fit automatically;
/// the epsilon check avoids touching egui state when nothing moved.
pub fn fit(ctx: &egui::Context, surface_px: [u32; 2], native_ppp: f32) {
    if let Some(zoom) = zoom_factor(surface_px, native_ppp) {
        if (ctx.zoom_factor() - zoom).abs() > 0.001 {
            ctx.set_zoom_factor(zoom);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn design_size_at_native_one_is_unzoomed() {
        // A3x landscape surface, density reported as 1: layout
        // points already equal physical pixels.
        assert!(close(zoom_factor([1604, 720], 1.0).unwrap(), 1.0));
    }

    #[test]
    fn high_density_report_zooms_down_to_same_layout() {
        // Same surface, density 2.625: zoom compensates so the
        // effective pixels-per-point is still the design fit.
        let zoom = zoom_factor([1604, 720], 2.625).unwrap();
        assert!(close(zoom * 2.625, 1.0));
    }

    #[test]
    fn smaller_surface_scales_proportionally() {
        // Half-size surface: half the pixels per point.
        assert!(close(zoom_factor([802, 360], 1.0).unwrap(), 0.5));
    }

    #[test]
    fn clamp_bounds_the_fit() {
        // Huge surface clamps at MAX_PPP, tiny at MIN_PPP.
        assert!(close(zoom_factor([16040, 7200], 1.0).unwrap(), MAX_PPP));
        assert!(close(zoom_factor([320, 144], 1.0).unwrap(), MIN_PPP));
    }

    #[test]
    fn unusable_surfaces_leave_zoom_alone() {
        assert_eq!(zoom_factor([720, 1604], 2.0), None); // portrait
        assert_eq!(zoom_factor([1604, 0], 2.0), None);
        assert_eq!(zoom_factor([1604, 720], 0.0), None);
    }
}
