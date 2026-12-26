//! Painting (Phase 7 core): vertex colors, texture paint,
//! and weight paint brushes.
//!
//! Three paint targets, one brush model — a dab at a center
//! with a radius, a strength and a falloff, mirrored by the
//! same [`SculptSymmetry`] toggles sculpt mode uses:
//!
//! - [`vertex_paint_dab`] blends [`VertexColors`] (one RGBA
//!   per base vertex, parallel to [`EditMesh::vertices`])
//!   toward the brush color. Resolution is the mesh's
//!   vertex density, like the reference editor's vertex
//!   paint: a coarse cube paints whole corners.
//! - [`TextureCanvas::dab_uv`] paints into an RGBA8 canvas
//!   in UV space (the map from [`crate::uv`]), source-over
//!   alpha blending. This is the fine-detail path; the
//!   canvas converts to the material texture at integration
//!   time (its dimensions respect the same 1024 cap as
//!   [`crate::material::TextureData`]).
//! - [`weight_paint_dab`] adds, subtracts or smooths one
//!   weight slice — a [`crate::rig::VertexGroup`]'s
//!   `weights`, parallel to base vertices — for armature
//!   skinning. Smooth relaxes toward the edge-neighbour
//!   average, the weight-paint counterpart of the sculpt
//!   Smooth brush.
//!
//! Distances for vertex/weight dabs are mesh-local units
//! (the dab center is a local-space surface point, e.g.
//! from [`crate::sculpt::raycast_mesh`]); texture dabs work
//! in UV units, where the brush is a circle in UV space —
//! on a non-square canvas that is an ellipse in pixels,
//! which is correct for texture space. A mirrored dab
//! applies the strongest single falloff per vertex, never
//! stacked, matching sculpt symmetry.
//!
//! Undo is the editor's job, as with sculpt: snapshot at
//! stroke start, record one history entry at stroke end.
//! Every dab validates first and changes nothing on error.

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::edit_mesh::EditMesh;
use crate::sculpt::{falloff as sculpt_falloff, SculptSymmetry};

/// Most pixels one paint canvas may hold (1024×1024, the
/// material texture cap). A bigger canvas could not become
/// a texture without a downscale the user did not ask for.
pub const MAX_PAINT_PIXELS: usize = 1024 * 1024;
/// Longest canvas side, same reasoning as
/// [`MAX_PAINT_PIXELS`].
pub const MAX_PAINT_DIMENSION: u32 = 1024;

/// How a dab's strength fades from center to rim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PaintFalloff {
    /// Smoothstep: full at the center, zero slope at both
    /// ends (the sculpt falloff). Strokes blend without a
    /// hard rim.
    #[default]
    Smooth,
    /// Straight ramp from 1 at the center to 0 at the rim.
    Linear,
    /// Full strength everywhere inside the radius, hard
    /// edge at the rim.
    Constant,
}

impl PaintFalloff {
    pub const ALL: [Self; 3] = [Self::Smooth, Self::Linear, Self::Constant];

    pub fn label(self) -> &'static str {
        match self {
            Self::Smooth => "Smooth",
            Self::Linear => "Linear",
            Self::Constant => "Constant",
        }
    }
}

/// Falloff weight for a point `distance` from the dab
/// center: 1 at the center, 0 at and past `radius` (for
/// [`PaintFalloff::Constant`], 1 strictly inside).
pub fn paint_falloff(distance: f32, radius: f32, falloff: PaintFalloff) -> f32 {
    if radius <= 0.0 || distance >= radius || !distance.is_finite() {
        return 0.0;
    }
    match falloff {
        PaintFalloff::Smooth => sculpt_falloff(distance, radius),
        PaintFalloff::Linear => (1.0 - distance / radius).clamp(0.0, 1.0),
        PaintFalloff::Constant => 1.0,
    }
}

/// Color brush shared by vertex paint (radius in mesh-local
/// units) and texture paint (radius in UV units). `color`
/// is linear RGBA like [`crate::material::Material`]
/// colors; components are clamped to `0..=1` when applied,
/// so an HDR pick cannot push vertex colors out of range.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PaintBrush {
    pub radius: f32,
    /// Blend amount at the dab center, `0 < strength <= 1`.
    pub strength: f32,
    pub color: [f32; 4],
    pub falloff: PaintFalloff,
}

impl Default for PaintBrush {
    fn default() -> Self {
        Self {
            radius: 0.5,
            strength: 1.0,
            color: [1.0, 0.0, 0.0, 1.0],
            falloff: PaintFalloff::Smooth,
        }
    }
}

impl PaintBrush {
    pub fn new(radius: f32, strength: f32, color: [f32; 4]) -> Self {
        Self {
            radius,
            strength,
            color,
            falloff: PaintFalloff::Smooth,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        check_radius_strength(self.radius, self.strength)?;
        if self.color.iter().any(|v| !v.is_finite()) {
            return Err("brush color must be finite".to_string());
        }
        Ok(())
    }

    fn clamped_color(&self) -> [f32; 4] {
        self.color.map(|v| v.clamp(0.0, 1.0))
    }
}

fn check_radius_strength(radius: f32, strength: f32) -> Result<(), String> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err("brush radius must be above 0".to_string());
    }
    if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
        return Err("brush strength must be between 0 and 1".to_string());
    }
    Ok(())
}

/// Mirrored dab centers for a symmetry setting, original
/// first — the same local-axis planes sculpt uses.
fn mirrored_centers(center: Vec3, symmetry: SculptSymmetry) -> Vec<Vec3> {
    let mut centers = vec![center];
    for (enabled, axis) in [(symmetry.x, 0), (symmetry.y, 1), (symmetry.z, 2)] {
        if !enabled {
            continue;
        }
        let reflected: Vec<Vec3> = centers
            .iter()
            .map(|c| match axis {
                0 => Vec3::new(-c.x, c.y, c.z),
                1 => Vec3::new(c.x, -c.y, c.z),
                _ => Vec3::new(c.x, c.y, -c.z),
            })
            .collect();
        centers.extend(reflected);
    }
    centers
}

/// Strongest falloff weight over all mirrored centers for
/// one vertex position: a vertex reached by two mirrored
/// dabs paints once, by the stronger weight.
fn dab_weight(position: Vec3, centers: &[Vec3], radius: f32, falloff: PaintFalloff) -> f32 {
    centers
        .iter()
        .map(|center| paint_falloff(position.distance(*center), radius, falloff))
        .fold(0.0f32, f32::max)
}

/// Per-vertex RGBA colors, parallel to base vertices.
/// Linear, `0..=1` per component (dabs clamp; hand-written
/// values are checked by [`VertexColors::validate`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VertexColors {
    pub colors: Vec<[f32; 4]>,
}

impl VertexColors {
    /// `vertex_count` vertices filled with one color
    /// (white is the neutral start: it multiplies a
    /// material color unchanged).
    pub fn new(vertex_count: usize, fill: [f32; 4]) -> Self {
        Self {
            colors: vec![fill; vertex_count],
        }
    }

    /// Resize to a new base vertex count (topology edit):
    /// new vertices start at `fill`, removed ones drop —
    /// the same rule as vertex groups and shape keys.
    pub fn resize(&mut self, vertex_count: usize, fill: [f32; 4]) {
        self.colors.resize(vertex_count, fill);
    }

    /// Color of one vertex, white when out of range (the
    /// neutral multiplier, so missing data shades as
    /// unpainted).
    pub fn get(&self, vertex: usize) -> [f32; 4] {
        self.colors.get(vertex).copied().unwrap_or([1.0; 4])
    }

    pub fn set(&mut self, vertex: usize, color: [f32; 4]) -> Result<(), String> {
        let slot = self
            .colors
            .get_mut(vertex)
            .ok_or_else(|| format!("vertex {vertex} is out of range"))?;
        if color.iter().any(|v| !v.is_finite()) {
            return Err("vertex color must be finite".to_string());
        }
        *slot = color.map(|v| v.clamp(0.0, 1.0));
        Ok(())
    }

    /// Shape and range check against a mesh.
    pub fn validate(&self, mesh: &EditMesh) -> Result<(), String> {
        if self.colors.len() != mesh.vertices.len() {
            return Err(format!(
                "vertex colors hold {} entries, mesh has {} vertices",
                self.colors.len(),
                mesh.vertices.len()
            ));
        }
        if self
            .colors
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err("vertex colors must be within 0..=1".to_string());
        }
        Ok(())
    }
}

/// One vertex-paint dab: blend every vertex within
/// `brush.radius` of `center` (and its symmetry mirrors)
/// toward the brush color by `strength * falloff`. Returns
/// how many vertices the dab reached. Nothing changes on
/// error.
pub fn vertex_paint_dab(
    mesh: &EditMesh,
    colors: &mut VertexColors,
    center: Vec3,
    brush: &PaintBrush,
    symmetry: SculptSymmetry,
) -> Result<usize, String> {
    brush.validate()?;
    if !center.is_finite() {
        return Err("dab center must be finite".to_string());
    }
    colors.validate(mesh)?;
    let target = brush.clamped_color();
    let centers = mirrored_centers(center, symmetry);
    let mut affected = 0;
    for (vertex, color) in colors.colors.iter_mut().enumerate() {
        let weight = dab_weight(mesh.vertices[vertex], &centers, brush.radius, brush.falloff);
        if weight <= 0.0 {
            continue;
        }
        affected += 1;
        let blend = brush.strength * weight;
        for component in 0..4 {
            color[component] += (target[component] - color[component]) * blend;
        }
    }
    Ok(affected)
}

/// What a weight-paint dab does to the weights it reaches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightPaintMode {
    /// Raise weights toward 1.
    #[default]
    Add,
    /// Lower weights toward 0.
    Subtract,
    /// Relax each weight toward the average of its
    /// edge neighbours (snapshot-based, so the result does
    /// not depend on vertex order).
    Smooth,
}

impl WeightPaintMode {
    pub const ALL: [Self; 3] = [Self::Add, Self::Subtract, Self::Smooth];

    pub fn label(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Subtract => "Subtract",
            Self::Smooth => "Smooth",
        }
    }
}

/// Weight-paint brush: radius in mesh-local units, strength
/// the amount added/removed (or the smooth blend) at the
/// dab center.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeightPaintBrush {
    pub radius: f32,
    pub strength: f32,
    pub mode: WeightPaintMode,
    pub falloff: PaintFalloff,
}

impl Default for WeightPaintBrush {
    fn default() -> Self {
        Self {
            radius: 0.5,
            strength: 0.5,
            mode: WeightPaintMode::Add,
            falloff: PaintFalloff::Smooth,
        }
    }
}

impl WeightPaintBrush {
    pub fn validate(&self) -> Result<(), String> {
        check_radius_strength(self.radius, self.strength)
    }
}

/// One weight-paint dab over a weight slice parallel to
/// `mesh.vertices` (a vertex group's `weights`). Weights
/// stay clamped to `0..=1`. Returns how many vertices the
/// dab reached (for Smooth, reached vertices with at least
/// one neighbour). Nothing changes on error — including a
/// non-finite weight anywhere in the slice, which would
/// otherwise spread through Smooth.
pub fn weight_paint_dab(
    mesh: &EditMesh,
    weights: &mut [f32],
    center: Vec3,
    brush: &WeightPaintBrush,
    symmetry: SculptSymmetry,
) -> Result<usize, String> {
    brush.validate()?;
    if !center.is_finite() {
        return Err("dab center must be finite".to_string());
    }
    if weights.len() != mesh.vertices.len() {
        return Err(format!(
            "weights hold {} entries, mesh has {} vertices",
            weights.len(),
            mesh.vertices.len()
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("weights must be finite".to_string());
    }
    let centers = mirrored_centers(center, symmetry);
    let reach: Vec<f32> = mesh
        .vertices
        .iter()
        .map(|position| dab_weight(*position, &centers, brush.radius, brush.falloff))
        .collect();
    let mut affected = 0;
    match brush.mode {
        WeightPaintMode::Add | WeightPaintMode::Subtract => {
            let sign = if brush.mode == WeightPaintMode::Add {
                1.0
            } else {
                -1.0
            };
            for (weight, reach) in weights.iter_mut().zip(&reach) {
                if *reach <= 0.0 {
                    continue;
                }
                affected += 1;
                *weight = (*weight + sign * brush.strength * reach).clamp(0.0, 1.0);
            }
        }
        WeightPaintMode::Smooth => {
            // Edge adjacency from faces; a vertex in no face
            // has nothing to relax toward and is skipped.
            let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); mesh.vertices.len()];
            for face in &mesh.faces {
                for i in 0..face.len() {
                    let a = face[i] as usize;
                    let b = face[(i + 1) % face.len()] as usize;
                    if a < neighbours.len() && b < neighbours.len() {
                        neighbours[a].push(b);
                        neighbours[b].push(a);
                    }
                }
            }
            let snapshot: Vec<f32> = weights.to_vec();
            for (vertex, weight) in weights.iter_mut().enumerate() {
                if reach[vertex] <= 0.0 || neighbours[vertex].is_empty() {
                    continue;
                }
                affected += 1;
                // Neighbours may repeat across faces; the
                // average weights shared edges more, which
                // is the usual Laplacian behaviour.
                let average = neighbours[vertex].iter().map(|&n| snapshot[n]).sum::<f32>()
                    / neighbours[vertex].len() as f32;
                let blend = brush.strength * reach[vertex];
                *weight = (*weight + (average - *weight) * blend).clamp(0.0, 1.0);
            }
        }
    }
    Ok(affected)
}

/// An RGBA8 texture-paint canvas, row-major from the
/// top-left, matching UV space (`u` right, `v` down) and
/// [`crate::material::TextureData::rgba`]'s layout, so
/// integration can hand `rgba` to the texture path as-is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureCanvas {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes, RGBA per pixel.
    pub rgba: Vec<u8>,
}

impl TextureCanvas {
    /// A canvas filled with one RGBA8 color. Dimensions
    /// must be `1..=MAX_PAINT_DIMENSION` per side and
    /// within [`MAX_PAINT_PIXELS`] overall.
    pub fn new(width: u32, height: u32, fill: [u8; 4]) -> Result<Self, String> {
        let pixels = check_canvas_dimensions(width, height)?;
        let mut rgba = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            rgba.extend_from_slice(&fill);
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Wrap existing RGBA8 bytes (e.g. decoded from the
    /// material's texture), checking the length matches
    /// the dimensions and caps.
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, String> {
        let pixels = check_canvas_dimensions(width, height)?;
        if rgba.len() != pixels * 4 {
            return Err(format!(
                "canvas bytes hold {} entries, {width}x{height} RGBA needs {}",
                rgba.len(),
                pixels * 4
            ));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    /// Pixel at `(x, y)` from the top-left, `None` outside.
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = (y as usize * self.width as usize + x as usize) * 4;
        self.rgba
            .get(index..index + 4)
            .map(|bytes| [bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// Write one pixel; false when outside the canvas.
    pub fn set_pixel(&mut self, x: u32, y: u32, color: [u8; 4]) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let index = (y as usize * self.width as usize + x as usize) * 4;
        match self.rgba.get_mut(index..index + 4) {
            Some(bytes) => {
                bytes.copy_from_slice(&color);
                true
            }
            None => false,
        }
    }

    /// Shape check for a canvas assembled through the
    /// public fields (project load).
    pub fn validate(&self) -> Result<(), String> {
        let pixels = check_canvas_dimensions(self.width, self.height)?;
        if self.rgba.len() != pixels * 4 {
            return Err(format!(
                "canvas bytes hold {} entries, {}x{} RGBA needs {}",
                self.rgba.len(),
                self.width,
                self.height,
                pixels * 4
            ));
        }
        Ok(())
    }

    /// One texture-paint dab in UV space: source-over blend
    /// of the brush color over every pixel whose center is
    /// within `brush.radius` (UV units) of `center_uv`.
    /// Effective alpha per pixel is
    /// `color.a * strength * falloff`; compositing is
    /// straight-alpha source-over, so painting over a
    /// transparent canvas builds opacity without darkening
    /// the color. The dab
    /// clips at the canvas edge — it does not wrap around
    /// UV seams (painting across a seam needs the mesh and
    /// its UV map, which is integration's stroke logic).
    /// Returns how many pixels the dab reached; a center
    /// far outside the canvas reaches none and is not an
    /// error.
    pub fn dab_uv(&mut self, center_uv: [f32; 2], brush: &PaintBrush) -> Result<usize, String> {
        brush.validate()?;
        if center_uv.iter().any(|v| !v.is_finite()) {
            return Err("dab center uv must be finite".to_string());
        }
        self.validate()?;
        let color = brush.clamped_color();
        let (width, height) = (self.width as f32, self.height as f32);
        // Pixel bounding box of the dab, clipped. Pixel
        // centers sit at (x + 0.5) / width in UV space.
        let x_min = ((center_uv[0] - brush.radius) * width).floor() as i64;
        let x_max = ((center_uv[0] + brush.radius) * width).ceil() as i64;
        let y_min = ((center_uv[1] - brush.radius) * height).floor() as i64;
        let y_max = ((center_uv[1] + brush.radius) * height).ceil() as i64;
        let mut affected = 0;
        for y in y_min.max(0)..y_max.min(self.height as i64) {
            for x in x_min.max(0)..x_max.min(self.width as i64) {
                let uv = [(x as f32 + 0.5) / width, (y as f32 + 0.5) / height];
                let distance =
                    ((uv[0] - center_uv[0]).powi(2) + (uv[1] - center_uv[1]).powi(2)).sqrt();
                let weight = paint_falloff(distance, brush.radius, brush.falloff);
                if weight <= 0.0 {
                    continue;
                }
                affected += 1;
                let alpha = color[3] * brush.strength * weight;
                let index = (y as usize * self.width as usize + x as usize) * 4;
                // Straight-alpha source-over: premultiply,
                // composite, un-premultiply by the out alpha.
                let existing_alpha = self.rgba[index + 3] as f32 / 255.0;
                let out_alpha = alpha + existing_alpha * (1.0 - alpha);
                for component in 0..3 {
                    let existing = self.rgba[index + component] as f32 / 255.0;
                    let blended = if out_alpha > 0.0 {
                        (color[component] * alpha + existing * existing_alpha * (1.0 - alpha))
                            / out_alpha
                    } else {
                        0.0
                    };
                    self.rgba[index + component] = (blended.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
                self.rgba[index + 3] = (out_alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Ok(affected)
    }
}

fn check_canvas_dimensions(width: u32, height: u32) -> Result<usize, String> {
    if width == 0 || height == 0 {
        return Err("paint canvas must be at least 1x1".to_string());
    }
    if width > MAX_PAINT_DIMENSION || height > MAX_PAINT_DIMENSION {
        return Err(format!(
            "paint canvas {width}x{height} is over the \
             {MAX_PAINT_DIMENSION} per-side cap"
        ));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "paint canvas size overflows".to_string())?;
    if pixels > MAX_PAINT_PIXELS {
        return Err(format!(
            "paint canvas holds {pixels} pixels, over the \
             {MAX_PAINT_PIXELS} cap"
        ));
    }
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::PrimitiveKind;

    fn cube() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Cube)
    }

    fn no_symmetry() -> SculptSymmetry {
        SculptSymmetry::default()
    }

    #[test]
    fn vertex_paint_dab_blends_near_vertices_only() {
        let mesh = cube();
        let mut colors = VertexColors::new(mesh.vertices.len(), [1.0; 4]);
        // Dab on the (+1, +1, +1) corner (vertex 7), radius
        // too small to reach any other corner (edge = 2).
        let brush = PaintBrush::new(0.5, 1.0, [1.0, 0.0, 0.0, 1.0]);
        let affected =
            vertex_paint_dab(&mesh, &mut colors, Vec3::ONE, &brush, no_symmetry()).unwrap();
        assert_eq!(affected, 1);
        assert_eq!(colors.get(7), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(colors.get(0), [1.0; 4]);

        // Half strength at the center blends halfway.
        let mut colors = VertexColors::new(mesh.vertices.len(), [1.0; 4]);
        let brush = PaintBrush::new(0.5, 0.5, [0.0, 0.0, 0.0, 1.0]);
        vertex_paint_dab(&mesh, &mut colors, Vec3::ONE, &brush, no_symmetry()).unwrap();
        assert_eq!(colors.get(7), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn vertex_paint_symmetry_mirrors_the_dab() {
        let mesh = cube();
        let mut colors = VertexColors::new(mesh.vertices.len(), [1.0; 4]);
        let brush = PaintBrush::new(0.5, 1.0, [0.0, 1.0, 0.0, 1.0]);
        let symmetry = SculptSymmetry {
            x: true,
            y: false,
            z: false,
        };
        let affected = vertex_paint_dab(&mesh, &mut colors, Vec3::ONE, &brush, symmetry).unwrap();
        // Vertex 7 (+,+,+) and its X mirror vertex 6 (-,+,+).
        assert_eq!(affected, 2);
        assert_eq!(colors.get(7), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(colors.get(6), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(colors.get(0), [1.0; 4]);
    }

    #[test]
    fn texture_canvas_dab_paints_center_not_corners() {
        let mut canvas = TextureCanvas::new(64, 64, [255, 255, 255, 255]).unwrap();
        let mut brush = PaintBrush::new(0.1, 1.0, [1.0, 0.0, 0.0, 1.0]);
        brush.falloff = PaintFalloff::Constant;
        let affected = canvas.dab_uv([0.5, 0.5], &brush).unwrap();
        assert!(affected > 0);
        // Center pixels are red, corners untouched white.
        assert_eq!(canvas.pixel(32, 32), Some([255, 0, 0, 255]));
        assert_eq!(canvas.pixel(0, 0), Some([255, 255, 255, 255]));
        assert_eq!(canvas.pixel(63, 63), Some([255, 255, 255, 255]));
        // A dab fully outside reaches nothing, no error.
        assert_eq!(canvas.dab_uv([2.0, 2.0], &brush).unwrap(), 0);
    }

    #[test]
    fn texture_canvas_alpha_accumulates() {
        let mut canvas = TextureCanvas::new(16, 16, [0, 0, 0, 0]).unwrap();
        // Half-alpha blue, constant falloff, covering the
        // whole canvas.
        let mut brush = PaintBrush::new(1.0, 1.0, [0.0, 0.0, 1.0, 0.5]);
        brush.falloff = PaintFalloff::Constant;
        canvas.dab_uv([0.5, 0.5], &brush).unwrap();
        let once = canvas.pixel(8, 8).unwrap();
        assert_eq!(once[3], 128);
        canvas.dab_uv([0.5, 0.5], &brush).unwrap();
        let twice = canvas.pixel(8, 8).unwrap();
        // 0.5 + 0.5 * 0.5 = 0.75 alpha (192 after the
        // first dab's 127.5 rounds up to 128).
        assert_eq!(twice[3], 192);
        assert_eq!(twice[2], 255);
    }

    #[test]
    fn weight_paint_add_subtract_smooth() {
        let mesh = cube();
        let brush = |mode| WeightPaintBrush {
            radius: 0.5,
            strength: 0.4,
            mode,
            falloff: PaintFalloff::Smooth,
        };
        // Add at vertex 7's corner.
        let mut weights = vec![0.0; mesh.vertices.len()];
        let affected = weight_paint_dab(
            &mesh,
            &mut weights,
            Vec3::ONE,
            &brush(WeightPaintMode::Add),
            no_symmetry(),
        )
        .unwrap();
        assert_eq!(affected, 1);
        assert!((weights[7] - 0.4).abs() < 1e-6);
        assert_eq!(weights[0], 0.0);
        // Subtract brings it back down, clamped at 0.
        weight_paint_dab(
            &mesh,
            &mut weights,
            Vec3::ONE,
            &brush(WeightPaintMode::Subtract),
            no_symmetry(),
        )
        .unwrap();
        assert!(weights[7].abs() < 1e-6);
        weight_paint_dab(
            &mesh,
            &mut weights,
            Vec3::ONE,
            &brush(WeightPaintMode::Subtract),
            no_symmetry(),
        )
        .unwrap();
        assert_eq!(weights[7], 0.0);

        // Smooth: a lone 1.0 at vertex 7 relaxes toward its
        // neighbours' 0 under a wide dab.
        let mut weights = vec![0.0; mesh.vertices.len()];
        weights[7] = 1.0;
        let wide = WeightPaintBrush {
            radius: 10.0,
            strength: 1.0,
            mode: WeightPaintMode::Smooth,
            falloff: PaintFalloff::Constant,
        };
        weight_paint_dab(&mesh, &mut weights, Vec3::ZERO, &wide, no_symmetry()).unwrap();
        assert!(weights[7] < 0.1, "{}", weights[7]);
        // Neighbours of 7 picked some weight up.
        assert!(weights[6] > 0.0);
        assert!(weights.iter().all(|w| (0.0..=1.0).contains(w)));
    }

    #[test]
    fn paint_validation_rejects_bad_input() {
        let mesh = cube();
        let mut colors = VertexColors::new(3, [1.0; 4]);
        let brush = PaintBrush::default();
        // Length mismatch.
        assert!(vertex_paint_dab(&mesh, &mut colors, Vec3::ZERO, &brush, no_symmetry()).is_err());
        // Bad brush.
        let mut colors = VertexColors::new(mesh.vertices.len(), [1.0; 4]);
        let bad = PaintBrush::new(0.0, 1.0, [1.0; 4]);
        assert!(vertex_paint_dab(&mesh, &mut colors, Vec3::ZERO, &bad, no_symmetry()).is_err());
        let bad = PaintBrush::new(0.5, 1.5, [1.0; 4]);
        assert!(bad.validate().is_err());
        // Non-finite weight refused, slice unchanged.
        let mut weights = vec![0.0; mesh.vertices.len()];
        weights[0] = f32::NAN;
        assert!(weight_paint_dab(
            &mesh,
            &mut weights,
            Vec3::ZERO,
            &WeightPaintBrush::default(),
            no_symmetry()
        )
        .is_err());
        // Canvas caps and shape.
        assert!(TextureCanvas::new(0, 16, [0; 4]).is_err());
        assert!(TextureCanvas::new(MAX_PAINT_DIMENSION + 1, 16, [0; 4]).is_err());
        assert!(TextureCanvas::from_rgba(4, 4, vec![0; 10]).is_err());
        assert!(TextureCanvas::from_rgba(4, 4, vec![0; 64]).is_ok());
    }

    #[test]
    fn falloff_shapes() {
        assert_eq!(paint_falloff(0.0, 1.0, PaintFalloff::Smooth), 1.0);
        assert_eq!(paint_falloff(1.0, 1.0, PaintFalloff::Smooth), 0.0);
        assert_eq!(paint_falloff(0.5, 1.0, PaintFalloff::Linear), 0.5);
        assert_eq!(paint_falloff(0.99, 1.0, PaintFalloff::Constant), 1.0);
        assert_eq!(paint_falloff(1.0, 1.0, PaintFalloff::Constant), 0.0);
        assert_eq!(paint_falloff(2.0, 1.0, PaintFalloff::Linear), 0.0);
    }
}
