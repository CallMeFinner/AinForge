//! Bezier curve objects (Phase 6 core).
//!
//! A [`CurveData`] is a list of control points with cubic Bezier
//! handles, in the same shape desktop editors expose: each point
//! has a left and a right handle, and a [`HandleType`] deciding
//! how the two handles relate. Evaluation samples every segment
//! into a polyline ([`CurveData::evaluate_points`]) and sweeps a
//! closed cross-section along it ([`CurveData::evaluate_mesh`]),
//! so a curve is always renderable and exportable as an
//! [`EditMesh`] even before the user gives it any thickness:
//!
//! - `bevel_depth > 0`: a round tube of that radius, with
//!   `4 + bevel_resolution * 2` radial segments. Open ends are
//!   capped; a cyclic curve wraps with no caps.
//! - `bevel_depth == 0 && extrude > 0`: a thin ribbon
//!   ([`RIBBON_WIDTH`] across) extruded `extrude` deep. For a
//!   curve drawn in the XY plane the depth runs along Z.
//! - both zero: the same ribbon at [`RIBBON_WIDTH`] depth, so
//!   the result is still a closed solid instead of a flat line.
//!
//! `taper` is the cross-section scale at the far end (`1.0`
//! keeps the section constant, `0.0` closes it to a near point).
//! A cyclic curve has no ends, so taper is ignored there.
//!
//! Frames along the sweep are parallel-transported (each frame
//! is the previous one projected onto the new tangent plane),
//! which avoids the twist flips a fixed up-vector produces when
//! the tangent passes near that vector. On a cyclic curve the
//! small frame mismatch after one loop is spread evenly over
//! all stations so the seam does not twist in one step.
//!
//! These are plain structs with no serialization: the project
//! format decides how curves are stored when scene integration
//! lands. [`CurveData::validate`] reports out-of-range values;
//! evaluation additionally clamps defensively so a damaged or
//! hand-edited value can never allocate an unbounded mesh.

use glam::Vec3;

use crate::edit_mesh::EditMesh;

/// Most control points one curve may hold. With the resolution
/// cap this bounds a tube at 256 * 32 stations * 20 radial
/// segments, which a phone scene can still carry.
pub const MAX_CURVE_POINTS: usize = 256;
/// Samples per Bezier segment, `1..=MAX_CURVE_RESOLUTION`.
pub const MAX_CURVE_RESOLUTION: u32 = 32;
/// Tube smoothness knob, `0..=MAX_BEVEL_RESOLUTION`; the radial
/// segment count is `4 + bevel_resolution * 2` (4..=20).
pub const MAX_BEVEL_RESOLUTION: u32 = 8;
/// Largest tube radius [`CurveData::validate`] accepts.
pub const MAX_CURVE_BEVEL_DEPTH: f32 = 2.0;
/// Largest ribbon depth [`CurveData::validate`] accepts.
pub const MAX_CURVE_EXTRUDE: f32 = 2.0;
/// Across-width of the ribbon cross-section, and its depth when
/// neither bevel nor extrude is set.
pub const RIBBON_WIDTH: f32 = 0.02;
/// Smallest tube radius evaluation will build. A taper of `0.0`
/// (or a hair-thin bevel) still ends in a tiny capped ring
/// instead of a degenerate point.
const MIN_TUBE_RADIUS: f32 = 0.001;
/// Smallest ribbon half-extent evaluation will build.
const MIN_RIBBON_HALF: f32 = 0.001;

/// How a point's two handles relate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HandleType {
    /// Handles are computed from the neighbouring points
    /// (Catmull-Rom style: the handle direction follows the
    /// line from the previous point to the next, scaled by
    /// 1/6). Stored handle positions are refreshed to match,
    /// but evaluation always recomputes them, so an auto point
    /// can never go stale.
    #[default]
    Auto,
    /// Handles stay on one straight line through the point.
    /// Moving one handle rotates the other to the opposite
    /// direction, keeping the other handle's length.
    Aligned,
    /// Handles move independently; the curve can kink here.
    Free,
}

impl HandleType {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Aligned, Self::Free];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Aligned => "Aligned",
            Self::Free => "Free",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }

    /// Next type in Auto -> Aligned -> Free -> Auto (the
    /// editor's cycle button).
    pub fn next(&self) -> Self {
        match self {
            Self::Auto => Self::Aligned,
            Self::Aligned => Self::Free,
            Self::Free => Self::Auto,
        }
    }
}

/// One control point and its Bezier handles, in object space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    pub co: Vec3,
    /// Handle toward the previous point.
    pub handle_left: Vec3,
    /// Handle toward the next point.
    pub handle_right: Vec3,
    pub handle_type: HandleType,
}

impl CurvePoint {
    /// An auto-handled point; handles start on the point and
    /// are refreshed once the point joins a curve.
    pub fn new(co: Vec3) -> Self {
        Self {
            co,
            handle_left: co,
            handle_right: co,
            handle_type: HandleType::Auto,
        }
    }

    pub fn with_handles(
        co: Vec3,
        handle_left: Vec3,
        handle_right: Vec3,
        handle_type: HandleType,
    ) -> Self {
        Self {
            co,
            handle_left,
            handle_right,
            handle_type,
        }
    }
}

/// A whole curve object: control points plus sweep settings.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveData {
    pub points: Vec<CurvePoint>,
    /// Join the last point back to the first.
    pub cyclic: bool,
    /// Samples per segment, `1..=32`.
    pub resolution: u32,
    /// Tube radius; `0.0` selects the ribbon cross-section.
    pub bevel_depth: f32,
    /// Tube smoothness, `0..=8` (radial segments `4 + 2 * n`).
    pub bevel_resolution: u32,
    /// Ribbon depth when `bevel_depth` is `0.0`.
    pub extrude: f32,
    /// Cross-section scale at the far end, `0.0..=1.0`.
    /// Ignored on cyclic curves, which have no ends.
    pub taper: f32,
}

impl Default for CurveData {
    fn default() -> Self {
        Self::preset_curve()
    }
}

impl CurveData {
    /// Open S-curve in the XY plane with a slim tube: the
    /// shape a fresh curve object starts as.
    pub fn preset_curve() -> Self {
        let mut curve = Self {
            points: vec![
                CurvePoint::new(Vec3::new(-1.5, 0.0, 0.0)),
                CurvePoint::new(Vec3::new(-0.5, 0.9, 0.0)),
                CurvePoint::new(Vec3::new(0.5, -0.9, 0.0)),
                CurvePoint::new(Vec3::new(1.5, 0.0, 0.0)),
            ],
            cyclic: false,
            resolution: 12,
            bevel_depth: 0.06,
            bevel_resolution: 2,
            extrude: 0.0,
            taper: 1.0,
        };
        curve.refresh_auto_handles();
        curve
    }

    /// Closed unit circle in the XY plane. Four aligned points
    /// with the standard cubic circle constant
    /// (`4/3 * (sqrt(2) - 1)`) approximate a true circle to
    /// well under a tenth of a percent of the radius.
    pub fn preset_circle() -> Self {
        const K: f32 = 4.0 / 3.0 * (std::f32::consts::SQRT_2 - 1.0);
        let point = |co: Vec3, left: Vec3, right: Vec3| {
            CurvePoint::with_handles(co, left, right, HandleType::Aligned)
        };
        Self {
            points: vec![
                point(
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(1.0, -K, 0.0),
                    Vec3::new(1.0, K, 0.0),
                ),
                point(
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(K, 1.0, 0.0),
                    Vec3::new(-K, 1.0, 0.0),
                ),
                point(
                    Vec3::new(-1.0, 0.0, 0.0),
                    Vec3::new(-1.0, K, 0.0),
                    Vec3::new(-1.0, -K, 0.0),
                ),
                point(
                    Vec3::new(0.0, -1.0, 0.0),
                    Vec3::new(-K, -1.0, 0.0),
                    Vec3::new(K, -1.0, 0.0),
                ),
            ],
            cyclic: true,
            resolution: 8,
            bevel_depth: 0.08,
            bevel_resolution: 2,
            extrude: 0.0,
            taper: 1.0,
        }
    }

    /// Two-turn helix climbing the Z axis, radius easing in
    /// as it rises. Nine auto points, one per quarter turn.
    pub fn preset_spiral() -> Self {
        let points = (0..=8)
            .map(|step| {
                let theta = step as f32 * std::f32::consts::FRAC_PI_2;
                let radius = 1.0 - 0.06 * step as f32;
                let (sin, cos) = theta.sin_cos();
                CurvePoint::new(Vec3::new(
                    radius * cos,
                    radius * sin,
                    -0.8 + 0.2 * step as f32,
                ))
            })
            .collect();
        let mut curve = Self {
            points,
            cyclic: false,
            resolution: 8,
            bevel_depth: 0.05,
            bevel_resolution: 2,
            extrude: 0.0,
            taper: 1.0,
        };
        curve.refresh_auto_handles();
        curve
    }

    /// Bezier segments: one per point pair, plus the closing
    /// segment on a cyclic curve. Zero below two points.
    pub fn segment_count(&self) -> usize {
        let count = self.points.len().min(MAX_CURVE_POINTS);
        if count < 2 {
            0
        } else if self.cyclic {
            count
        } else {
            count - 1
        }
    }

    /// Radial segments of the tube cross-section, from
    /// `bevel_resolution` clamped to its valid range.
    pub fn radial_segments(&self) -> usize {
        4 + self.bevel_resolution.min(MAX_BEVEL_RESOLUTION) as usize * 2
    }

    /// Check every cap and range. Evaluation clamps instead of
    /// failing, so this is for editors and file loading to
    /// reject bad data before it is stored.
    pub fn validate(&self) -> Result<(), String> {
        if self.points.len() < 2 {
            return Err("curve needs at least 2 points".to_string());
        }
        if self.points.len() > MAX_CURVE_POINTS {
            return Err(format!(
                "curve has {} points, over the {MAX_CURVE_POINTS} point cap",
                self.points.len()
            ));
        }
        for point in &self.points {
            if !point.co.is_finite()
                || !point.handle_left.is_finite()
                || !point.handle_right.is_finite()
            {
                return Err("curve point has a non-finite coordinate".to_string());
            }
        }
        if !(1..=MAX_CURVE_RESOLUTION).contains(&self.resolution) {
            return Err(format!(
                "curve resolution {} is outside 1..={MAX_CURVE_RESOLUTION}",
                self.resolution
            ));
        }
        if self.bevel_resolution > MAX_BEVEL_RESOLUTION {
            return Err(format!(
                "curve bevel resolution {} is over {MAX_BEVEL_RESOLUTION}",
                self.bevel_resolution
            ));
        }
        if !self.bevel_depth.is_finite()
            || !(0.0..=MAX_CURVE_BEVEL_DEPTH).contains(&self.bevel_depth)
        {
            return Err(format!(
                "curve bevel depth {} is outside 0..={MAX_CURVE_BEVEL_DEPTH}",
                self.bevel_depth
            ));
        }
        if !self.extrude.is_finite() || !(0.0..=MAX_CURVE_EXTRUDE).contains(&self.extrude) {
            return Err(format!(
                "curve extrude {} is outside 0..={MAX_CURVE_EXTRUDE}",
                self.extrude
            ));
        }
        if !self.taper.is_finite() || !(0.0..=1.0).contains(&self.taper) {
            return Err(format!("curve taper {} is outside 0..=1", self.taper));
        }
        Ok(())
    }

    /// Rewrite the stored handles of every auto point from its
    /// neighbours, so what an editor draws matches what
    /// evaluation uses. Aligned and free handles are untouched.
    pub fn refresh_auto_handles(&mut self) {
        for index in 0..self.points.len() {
            if self.points[index].handle_type == HandleType::Auto {
                let (left, right) = effective_handles(&self.points, self.cyclic, index);
                self.points[index].handle_left = left;
                self.points[index].handle_right = right;
            }
        }
    }

    /// Append an auto point at the end (on a cyclic curve it
    /// joins before the closing segment). Returns its index.
    pub fn add_point(&mut self, co: Vec3) -> Result<usize, String> {
        if !co.is_finite() {
            return Err("curve point has a non-finite coordinate".to_string());
        }
        if self.points.len() >= MAX_CURVE_POINTS {
            return Err(format!(
                "curve already has the maximum {MAX_CURVE_POINTS} points"
            ));
        }
        self.points.push(CurvePoint::new(co));
        self.refresh_auto_handles();
        Ok(self.points.len() - 1)
    }

    /// Remove one point. A curve keeps at least two points, so
    /// deleting from a two-point curve is an error.
    pub fn delete_point(&mut self, index: usize) -> Result<CurvePoint, String> {
        if index >= self.points.len() {
            return Err(format!("curve point index {index} is out of range"));
        }
        if self.points.len() <= 2 {
            return Err("curve needs at least 2 points".to_string());
        }
        let removed = self.points.remove(index);
        self.refresh_auto_handles();
        Ok(removed)
    }

    /// Move a point; its handles travel with it so aligned and
    /// free shapes survive the move, then auto handles (this
    /// point's and its neighbours') are recomputed.
    pub fn move_point(&mut self, index: usize, co: Vec3) -> Result<(), String> {
        if !co.is_finite() {
            return Err("curve point has a non-finite coordinate".to_string());
        }
        let point = self
            .points
            .get_mut(index)
            .ok_or_else(|| format!("curve point index {index} is out of range"))?;
        let delta = co - point.co;
        point.co = co;
        point.handle_left += delta;
        point.handle_right += delta;
        self.refresh_auto_handles();
        Ok(())
    }

    /// Move one handle (`right` picks the side). On an aligned
    /// point the opposite handle rotates to stay on the same
    /// line through the point, keeping its own length. Dragging
    /// an auto handle turns the point aligned first, so the
    /// drag has something stable to hold on to; a free handle
    /// moves alone.
    pub fn move_handle(&mut self, index: usize, right: bool, co: Vec3) -> Result<(), String> {
        if !co.is_finite() {
            return Err("curve handle has a non-finite coordinate".to_string());
        }
        if index >= self.points.len() {
            return Err(format!("curve point index {index} is out of range"));
        }
        if self.points[index].handle_type == HandleType::Auto {
            // Materialize the computed handles before switching,
            // so the opposite handle keeps its current length.
            let (left, right_handle) = effective_handles(&self.points, self.cyclic, index);
            self.points[index].handle_left = left;
            self.points[index].handle_right = right_handle;
            self.points[index].handle_type = HandleType::Aligned;
        }
        let point = &mut self.points[index];
        if right {
            point.handle_right = co;
        } else {
            point.handle_left = co;
        }
        if point.handle_type == HandleType::Aligned {
            let direction = (co - point.co).normalize_or_zero();
            if direction != Vec3::ZERO {
                let opposite = if right {
                    &mut point.handle_left
                } else {
                    &mut point.handle_right
                };
                let length = (*opposite - point.co).length();
                // A collapsed opposite handle mirrors at the
                // dragged handle's length instead of staying put.
                let length = if length > 1e-6 {
                    length
                } else {
                    (co - point.co).length()
                };
                *opposite = point.co - direction * length;
            }
        }
        Ok(())
    }

    /// Change how a point's handles relate. Switching to
    /// aligned straightens the handles onto one line (the
    /// direction from left handle to right, keeping each
    /// length); switching to auto recomputes them; free keeps
    /// the current positions.
    pub fn set_handle_type(&mut self, index: usize, handle_type: HandleType) -> Result<(), String> {
        if index >= self.points.len() {
            return Err(format!("curve point index {index} is out of range"));
        }
        let point = &mut self.points[index];
        point.handle_type = handle_type;
        if handle_type == HandleType::Aligned {
            let direction = (point.handle_right - point.handle_left).normalize_or_zero();
            let direction = if direction != Vec3::ZERO {
                direction
            } else {
                (point.handle_right - point.co).normalize_or_zero()
            };
            let direction = if direction != Vec3::ZERO {
                direction
            } else {
                Vec3::X
            };
            let left_length = (point.handle_left - point.co).length();
            let right_length = (point.handle_right - point.co).length();
            let left_length = if left_length > 1e-6 {
                left_length
            } else {
                0.25
            };
            let right_length = if right_length > 1e-6 {
                right_length
            } else {
                0.25
            };
            point.handle_left = point.co - direction * left_length;
            point.handle_right = point.co + direction * right_length;
        }
        self.refresh_auto_handles();
        Ok(())
    }

    /// Point on one segment at `t` in `0..=1` (clamped), or
    /// `None` when the segment does not exist.
    pub fn evaluate_point(&self, segment: usize, t: f32) -> Option<Vec3> {
        let (p0, p1, p2, p3) = self.segment_controls(segment)?;
        Some(cubic(p0, p1, p2, p3, clamp01(t)))
    }

    /// Unit tangent on one segment at `t` in `0..=1` (clamped).
    /// Zero when the segment does not exist or is fully
    /// degenerate (all four control points coincident).
    pub fn evaluate_tangent(&self, segment: usize, t: f32) -> Vec3 {
        let Some((p0, p1, p2, p3)) = self.segment_controls(segment) else {
            return Vec3::ZERO;
        };
        let tangent = cubic_derivative(p0, p1, p2, p3, clamp01(t)).normalize_or_zero();
        if tangent != Vec3::ZERO {
            tangent
        } else {
            (p3 - p0).normalize_or_zero()
        }
    }

    /// The sampled polyline: `resolution` samples per segment
    /// plus the final point on an open curve, so an open curve
    /// yields `segments * resolution + 1` points and a cyclic
    /// curve `segments * resolution` (the closing sample would
    /// duplicate the first). Below two control points this is
    /// just the points themselves.
    pub fn evaluate_points(&self) -> Vec<Vec3> {
        self.stations()
            .into_iter()
            .map(|station| station.0)
            .collect()
    }

    /// Sweep the cross-section described in the module docs
    /// along the sampled curve. The result is a closed manifold
    /// (capped ends, or wrapped when cyclic) with all faces in
    /// material slot 0, ready to render or convert to an edited
    /// mesh. Fewer than two control points yields an empty mesh.
    pub fn evaluate_mesh(&self) -> EditMesh {
        let mut stations = self.stations();
        if stations.len() < 2 {
            return EditMesh::default();
        }
        // Drop samples that land on the previous one (duplicate
        // control points): a zero-length step would make a ring
        // of degenerate faces. Normal curves are unaffected, so
        // the documented counts hold.
        stations.dedup_by(|next, kept| (next.0 - kept.0).length() < 1e-7);
        if self.cyclic
            && stations.len() > 2
            && (stations.last().unwrap().0 - stations.first().unwrap().0).length() < 1e-7
        {
            stations.pop();
        }
        if stations.len() < 2 {
            return EditMesh::default();
        }

        let frames = transport_frames(&stations, self.cyclic);
        let bevel_depth = finite_or(self.bevel_depth, 0.0).clamp(0.0, MAX_CURVE_BEVEL_DEPTH);
        let extrude = finite_or(self.extrude, 0.0).clamp(0.0, MAX_CURVE_EXTRUDE);

        // Cross-section corners in (side, up) coordinates,
        // counter-clockwise seen from the direction of travel,
        // which is what makes the sweep winding outward.
        let section: Vec<(f32, f32)> = if bevel_depth > 0.0 {
            let radial = self.radial_segments();
            (0..radial)
                .map(|step| {
                    let theta = std::f32::consts::TAU * step as f32 / radial as f32;
                    let (sin, cos) = theta.sin_cos();
                    (cos, sin)
                })
                .collect()
        } else {
            vec![(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        };
        let corners = section.len();

        let mut vertices = Vec::with_capacity(stations.len() * corners);
        for (index, (center, _, taper_factor)) in stations.iter().enumerate() {
            let (side, up) = frames[index];
            let (half_side, half_up) = if bevel_depth > 0.0 {
                let radius = (bevel_depth * taper_factor).max(MIN_TUBE_RADIUS);
                (radius, radius)
            } else {
                let depth = if extrude > 0.0 { extrude } else { RIBBON_WIDTH };
                (
                    (RIBBON_WIDTH * 0.5 * taper_factor).max(MIN_RIBBON_HALF),
                    (depth * 0.5 * taper_factor).max(MIN_RIBBON_HALF),
                )
            };
            for &(s, u) in &section {
                vertices.push(*center + side * (s * half_side) + up * (u * half_up));
            }
        }

        let ring = |station: usize, corner: usize| (station * corners + corner) as u32;
        let mut faces = Vec::new();
        let steps = if self.cyclic {
            stations.len()
        } else {
            stations.len() - 1
        };
        for step in 0..steps {
            let next = (step + 1) % stations.len();
            for corner in 0..corners {
                let following = (corner + 1) % corners;
                faces.push(vec![
                    ring(step, corner),
                    ring(step, following),
                    ring(next, following),
                    ring(next, corner),
                ]);
            }
        }
        if !self.cyclic {
            // Start cap faces backward, end cap forward.
            faces.push((0..corners).rev().map(|corner| ring(0, corner)).collect());
            let last = stations.len() - 1;
            faces.push((0..corners).map(|corner| ring(last, corner)).collect());
        }
        EditMesh::new(vertices, faces)
    }

    /// The four Bezier control points of one segment, with auto
    /// handles computed. `None` past the last segment.
    fn segment_controls(&self, segment: usize) -> Option<(Vec3, Vec3, Vec3, Vec3)> {
        let count = self.points.len().min(MAX_CURVE_POINTS);
        if segment >= self.segment_count() {
            return None;
        }
        let points = &self.points[..count];
        let start = segment;
        let end = (segment + 1) % count;
        let (_, right) = effective_handles(points, self.cyclic, start);
        let (left, _) = effective_handles(points, self.cyclic, end);
        Some((points[start].co, right, left, points[end].co))
    }

    /// Sampled `(position, tangent, taper factor)` per station.
    /// The taper factor runs `1.0` at the first station to
    /// `taper` at the last; cyclic curves keep `1.0`.
    fn stations(&self) -> Vec<(Vec3, Vec3, f32)> {
        let count = self.points.len().min(MAX_CURVE_POINTS);
        if count < 2 {
            return self.points[..count]
                .iter()
                .map(|point| (point.co, Vec3::X, 1.0))
                .collect();
        }
        let resolution = self.resolution.clamp(1, MAX_CURVE_RESOLUTION) as usize;
        let segments = self.segment_count();
        let taper = finite_or(self.taper, 1.0).clamp(0.0, 1.0);
        let total = segments * resolution + usize::from(!self.cyclic);
        let mut stations = Vec::with_capacity(total);
        for segment in 0..segments {
            let (p0, p1, p2, p3) = self
                .segment_controls(segment)
                .expect("segment within segment_count");
            for step in 0..resolution {
                let t = step as f32 / resolution as f32;
                stations.push((
                    cubic(p0, p1, p2, p3, t),
                    station_tangent(p0, p1, p2, p3, t),
                    1.0,
                ));
            }
        }
        if !self.cyclic {
            let (p0, p1, p2, p3) = self
                .segment_controls(segments - 1)
                .expect("segment within segment_count");
            stations.push((p3, station_tangent(p0, p1, p2, p3, 1.0), 1.0));
        }
        if !self.cyclic && stations.len() > 1 {
            let last = (stations.len() - 1) as f32;
            for (index, station) in stations.iter_mut().enumerate() {
                station.2 = 1.0 + (taper - 1.0) * (index as f32 / last);
            }
        }
        stations
    }
}

/// Effective `(left, right)` handles of one point: computed for
/// auto points, stored otherwise. Auto direction follows the
/// previous-to-next line (wrapping when cyclic, clamped to the
/// point itself at open ends), scaled by 1/6 — the Catmull-Rom
/// to Bezier conversion, so the curve passes through every
/// point with a smooth tangent.
fn effective_handles(points: &[CurvePoint], cyclic: bool, index: usize) -> (Vec3, Vec3) {
    let point = &points[index];
    if point.handle_type != HandleType::Auto {
        return (point.handle_left, point.handle_right);
    }
    let count = points.len();
    let previous = if index > 0 {
        points[index - 1].co
    } else if cyclic && count > 1 {
        points[count - 1].co
    } else {
        point.co
    };
    let next = if index + 1 < count {
        points[index + 1].co
    } else if cyclic && count > 1 {
        points[0].co
    } else {
        point.co
    };
    let offset = (next - previous) / 6.0;
    (point.co - offset, point.co + offset)
}

fn cubic(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let u = 1.0 - t;
    p0 * (u * u * u) + p1 * (3.0 * u * u * t) + p2 * (3.0 * u * t * t) + p3 * (t * t * t)
}

fn cubic_derivative(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let u = 1.0 - t;
    (p1 - p0) * (3.0 * u * u) + (p2 - p1) * (6.0 * u * t) + (p3 - p2) * (3.0 * t * t)
}

/// Unit tangent for a sweep station, with fallbacks so a frame
/// can always be built: derivative, then segment direction,
/// then +X for a fully degenerate segment.
fn station_tangent(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let tangent = cubic_derivative(p0, p1, p2, p3, t).normalize_or_zero();
    if tangent != Vec3::ZERO {
        return tangent;
    }
    let direction = (p3 - p0).normalize_or_zero();
    if direction != Vec3::ZERO {
        direction
    } else {
        Vec3::X
    }
}

/// A side vector perpendicular to `tangent`, seeded so a curve
/// in the XY plane gets its side in-plane and its up along +Z
/// (which is what makes ribbon extrude run along Z there).
fn seed_side(tangent: Vec3) -> Vec3 {
    let seed = if tangent.z.abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    seed.cross(tangent).normalize_or_zero()
}

/// Parallel-transport `(side, up)` frames along the stations:
/// each side is the previous side projected onto the plane
/// perpendicular to the new tangent. `up = tangent x side`, so
/// `(side, up, tangent)` is right-handed and a counter-clockwise
/// section seen from ahead sweeps outward-facing faces.
fn transport_frames(stations: &[(Vec3, Vec3, f32)], cyclic: bool) -> Vec<(Vec3, Vec3)> {
    let mut sides = Vec::with_capacity(stations.len());
    let mut side = seed_side(stations[0].1);
    if side == Vec3::ZERO {
        side = Vec3::Y;
    }
    sides.push(side);
    for station in &stations[1..] {
        side = transport_side(side, station.1);
        sides.push(side);
    }
    if cyclic && stations.len() > 2 {
        // Transport once more, back to the first tangent, and
        // measure how far the frame drifted over the loop.
        // Spreading that correction evenly keeps the seam from
        // taking the whole twist in a single step.
        let wrapped = transport_side(side, stations[0].1);
        let tangent = stations[0].1;
        let angle = wrapped
            .cross(sides[0])
            .dot(tangent)
            .atan2(wrapped.dot(sides[0]));
        if angle.abs() > 1e-6 {
            let count = stations.len() as f32;
            for (index, (station, side)) in stations.iter().zip(sides.iter_mut()).enumerate() {
                let twist = angle * index as f32 / count;
                let (sin, cos) = twist.sin_cos();
                let up = station.1.cross(*side);
                *side = *side * cos + up * sin;
            }
        }
    }
    stations
        .iter()
        .zip(sides)
        .map(|(station, side)| (side, station.1.cross(side)))
        .collect()
}

fn transport_side(previous: Vec3, tangent: Vec3) -> Vec3 {
    let projected = previous - tangent * previous.dot(tangent);
    let side = projected.normalize_or_zero();
    if side != Vec3::ZERO {
        side
    } else {
        // The tangent flipped onto the previous side; reseed.
        let seeded = seed_side(tangent);
        if seeded != Vec3::ZERO {
            seeded
        } else {
            Vec3::Y
        }
    }
}

fn clamp01(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed_volume(mesh: &EditMesh) -> f32 {
        mesh.triangulate()
            .iter()
            .map(|&[a, b, c]| {
                let (a, b, c) = (
                    mesh.vertices[a as usize],
                    mesh.vertices[b as usize],
                    mesh.vertices[c as usize],
                );
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    #[test]
    fn bezier_midpoint_matches_known_value() {
        // Handles chosen so the midpoint is exact by hand:
        // 1/8(0,0) + 3/8(0,1) + 3/8(1,0) + 1/8(1,1) = (0.5, 0.5).
        let curve = CurveData {
            points: vec![
                CurvePoint::with_handles(
                    Vec3::ZERO,
                    Vec3::new(-1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    HandleType::Free,
                ),
                CurvePoint::with_handles(
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(2.0, 1.0, 0.0),
                    HandleType::Free,
                ),
            ],
            cyclic: false,
            resolution: 2,
            bevel_depth: 0.0,
            bevel_resolution: 0,
            extrude: 0.0,
            taper: 1.0,
        };
        let points = curve.evaluate_points();
        assert_eq!(points.len(), 3);
        assert!((points[1] - Vec3::new(0.5, 0.5, 0.0)).length() < 1e-6);
        assert!((curve.evaluate_point(0, 0.5).unwrap() - points[1]).length() < 1e-6);
        assert_eq!(curve.evaluate_point(1, 0.5), None);
        // Derivative at the midpoint points along +X by symmetry.
        let tangent = curve.evaluate_tangent(0, 0.5);
        assert!((tangent - Vec3::X).length() < 1e-6, "tangent {tangent}");
        assert_eq!(curve.evaluate_tangent(9, 0.5), Vec3::ZERO);
    }

    #[test]
    fn circle_tube_counts_closed_and_volume() {
        let circle = CurveData::preset_circle();
        assert!(circle.validate().is_ok());
        // 4 segments * 8 resolution, cyclic: no duplicated start.
        let points = circle.evaluate_points();
        assert_eq!(points.len(), 32);
        assert!((points[0] - Vec3::X).length() < 1e-6);
        assert!((points[8] - Vec3::Y).length() < 1e-6);
        // Samples stay on the unit circle to the approximation
        // error of the cubic constant.
        for point in &points {
            assert!((point.length() - 1.0).abs() < 0.001, "point {point}");
        }
        // 32 stations * 8 radial (bevel_resolution 2), wrapped:
        // one quad per station per radial step, no caps.
        let mesh = circle.evaluate_mesh();
        assert_eq!(mesh.vertices.len(), 256);
        assert_eq!(mesh.faces.len(), 256);
        assert!(mesh.face_materials.is_empty());
        assert!(mesh.is_closed_manifold());
        // Torus volume 2 pi^2 R r^2 with R = 1, r = 0.08 is
        // about 0.126; the polygonal sweep lands just under it.
        let volume = signed_volume(&mesh);
        assert!(volume > 0.08 && volume < 0.16, "volume {volume}");
    }

    #[test]
    fn spiral_counts() {
        let spiral = CurveData::preset_spiral();
        assert_eq!(spiral.points.len(), 9);
        assert_eq!(spiral.segment_count(), 8);
        // 8 segments * 8 resolution + final point.
        assert_eq!(spiral.evaluate_points().len(), 65);
        let mesh = spiral.evaluate_mesh();
        assert_eq!(mesh.vertices.len(), 65 * 8);
        assert_eq!(mesh.faces.len(), 64 * 8 + 2);
        assert!(mesh.is_closed_manifold());
        assert!(signed_volume(&mesh) > 0.0);
    }

    #[test]
    fn taper_shrinks_end_radius() {
        let mut curve = CurveData::preset_curve();
        curve.points = vec![
            CurvePoint::new(Vec3::ZERO),
            CurvePoint::new(Vec3::new(2.0, 0.0, 0.0)),
        ];
        curve.resolution = 4;
        curve.bevel_depth = 0.2;
        curve.bevel_resolution = 0; // 4 radial segments
        curve.taper = 0.25;
        curve.refresh_auto_handles();
        let mesh = curve.evaluate_mesh();
        assert_eq!(mesh.vertices.len(), 5 * 4);
        assert_eq!(mesh.faces.len(), 4 * 4 + 2);
        assert!(mesh.is_closed_manifold());
        let ring_radius = |station: usize, center: Vec3| {
            mesh.vertices[station * 4..station * 4 + 4]
                .iter()
                .map(|vertex| (*vertex - center).length())
                .sum::<f32>()
                / 4.0
        };
        let start = ring_radius(0, Vec3::ZERO);
        let end = ring_radius(4, Vec3::new(2.0, 0.0, 0.0));
        assert!((start - 0.2).abs() < 1e-6, "start radius {start}");
        assert!((end - 0.05).abs() < 1e-6, "end radius {end}");
        assert!(end < start);
    }

    #[test]
    fn ribbon_extrude_and_thin_ribbon_are_closed() {
        let mut curve = CurveData::preset_curve();
        curve.bevel_depth = 0.0;
        curve.extrude = 0.3;
        // 3 segments * 12 resolution + 1 = 37 stations, 4 corners.
        let mesh = curve.evaluate_mesh();
        assert_eq!(mesh.vertices.len(), 37 * 4);
        assert_eq!(mesh.faces.len(), 36 * 4 + 2);
        assert!(mesh.is_closed_manifold());
        let (min, max) = mesh.bounds().unwrap();
        assert!((max.z - min.z - 0.3).abs() < 1e-5, "z {min}..{max}");

        curve.extrude = 0.0;
        let thin = curve.evaluate_mesh();
        assert!(thin.is_closed_manifold());
        let (min, max) = thin.bounds().unwrap();
        assert!((max.z - min.z - RIBBON_WIDTH).abs() < 1e-5);
        assert!(signed_volume(&thin) > 0.0);
    }

    #[test]
    fn validation_caps() {
        assert!(CurveData::preset_curve().validate().is_ok());

        let mut curve = CurveData::preset_curve();
        curve.points = (0..=MAX_CURVE_POINTS)
            .map(|i| CurvePoint::new(Vec3::new(i as f32, 0.0, 0.0)))
            .collect();
        assert!(curve.validate().is_err(), "point cap");

        let mut curve = CurveData::preset_curve();
        curve.resolution = 0;
        assert!(curve.validate().is_err(), "resolution low");
        curve.resolution = MAX_CURVE_RESOLUTION + 1;
        assert!(curve.validate().is_err(), "resolution high");

        let mut curve = CurveData::preset_curve();
        curve.bevel_resolution = MAX_BEVEL_RESOLUTION + 1;
        assert!(curve.validate().is_err(), "bevel resolution");

        let mut curve = CurveData::preset_curve();
        curve.taper = 1.5;
        assert!(curve.validate().is_err(), "taper");
        curve.taper = f32::NAN;
        assert!(curve.validate().is_err(), "taper NaN");

        let mut curve = CurveData::preset_curve();
        curve.bevel_depth = -0.1;
        assert!(curve.validate().is_err(), "bevel depth");
        curve.bevel_depth = 0.1;
        curve.extrude = -1.0;
        assert!(curve.validate().is_err(), "extrude");

        let mut curve = CurveData::preset_curve();
        curve.points[1].co = Vec3::new(f32::INFINITY, 0.0, 0.0);
        assert!(curve.validate().is_err(), "non-finite point");

        let mut curve = CurveData::preset_curve();
        curve.points.truncate(1);
        assert!(curve.validate().is_err(), "too few points");
        // Evaluation of the invalid curve stays bounded and safe.
        assert!(curve.evaluate_mesh().faces.is_empty());
    }

    #[test]
    fn aligned_handle_mirroring() {
        let mut curve = CurveData::preset_curve();
        curve.points[1] = CurvePoint::with_handles(
            Vec3::ZERO,
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            HandleType::Aligned,
        );
        curve
            .move_handle(1, true, Vec3::new(0.0, 1.0, 0.0))
            .unwrap();
        let point = curve.points[1];
        assert_eq!(point.handle_right, Vec3::new(0.0, 1.0, 0.0));
        // Opposite handle: mirrored direction, its own length kept.
        assert!((point.handle_left - Vec3::new(0.0, -0.5, 0.0)).length() < 1e-6);

        // Free handles do not mirror.
        curve.set_handle_type(1, HandleType::Free).unwrap();
        curve
            .move_handle(1, true, Vec3::new(1.0, 1.0, 0.0))
            .unwrap();
        assert!((curve.points[1].handle_left - Vec3::new(0.0, -0.5, 0.0)).length() < 1e-6);

        // Dragging an auto handle makes the point aligned.
        assert_eq!(curve.points[2].handle_type, HandleType::Auto);
        curve
            .move_handle(2, false, Vec3::new(0.5, -2.0, 0.0))
            .unwrap();
        assert_eq!(curve.points[2].handle_type, HandleType::Aligned);
        let point = curve.points[2];
        let left = (point.handle_left - point.co).normalize();
        let right = (point.handle_right - point.co).normalize();
        assert!((left + right).length() < 1e-5, "handles collinear");
    }

    #[test]
    fn add_delete_move_maintain_handles() {
        let mut curve = CurveData::preset_curve();
        let index = curve.add_point(Vec3::new(2.5, 0.5, 0.0)).unwrap();
        assert_eq!(index, 4);
        assert_eq!(curve.points.len(), 5);
        // The new auto point's handles follow its neighbours.
        let point = curve.points[4];
        let expected = point.co + (point.co - curve.points[3].co) / 6.0;
        assert!((point.handle_right - expected).length() < 1e-6);

        let removed = curve.delete_point(4).unwrap();
        assert_eq!(removed.co, Vec3::new(2.5, 0.5, 0.0));
        assert!(curve.delete_point(99).is_err());

        // Moving a point carries free handles by the same delta.
        curve.points[0] = CurvePoint::with_handles(
            Vec3::new(-1.5, 0.0, 0.0),
            Vec3::new(-2.0, 0.25, 0.0),
            Vec3::new(-1.0, -0.25, 0.0),
            HandleType::Free,
        );
        curve.move_point(0, Vec3::new(-1.5, 1.0, 0.0)).unwrap();
        assert_eq!(curve.points[0].handle_left, Vec3::new(-2.0, 1.25, 0.0));
        assert_eq!(curve.points[0].handle_right, Vec3::new(-1.0, 0.75, 0.0));
        // The neighbouring auto point recomputed around the move.
        let neighbour = curve.points[1];
        let offset = (curve.points[2].co - curve.points[0].co) / 6.0;
        assert!((neighbour.handle_right - (neighbour.co + offset)).length() < 1e-6);
        assert!(curve.move_point(99, Vec3::ZERO).is_err());

        // A two-point curve refuses to shrink further.
        let mut two = CurveData::preset_curve();
        two.points.truncate(2);
        assert!(two.delete_point(0).is_err());
    }
}
