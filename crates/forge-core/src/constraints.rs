//! Object/bone constraints and a two-bone IK solver (Phase 7 core).
//!
//! Pure math only: nothing here reads the scene. Integration
//! fills each constraint's target snapshot from the target
//! object's (or bone's) evaluated world transform, then calls
//! [`evaluate`] on the owner's world transform. Keeping targets
//! as plain values is what lets this module stay testable and
//! lets the caller decide evaluation order and cycle handling.
//!
//! Conventions match the rest of the core: Z is up, rotations
//! are Euler XYZ degrees ([`Transform::rotation_deg`]), and a
//! bone's axis is +Y from head to tail (see `rig`). Quaternions
//! returned here are world orientations whose +Y column points
//! along the bone segment, so they compose with
//! `Bone::rest_matrix` frames through [`pose_degrees_for`].
//!
//! Constraints apply in list order, each on the result of the
//! previous one, like a desktop editor's constraint stack.
//! `influence` is clamped to `0..=1` during evaluation;
//! [`Constraint::validate`] reports out-of-range authored data.

use glam::{Quat, Vec3};

use crate::rig::{euler_deg_quat, quat_euler_deg};
use crate::scene::{ObjectId, Transform};

/// Which axes a constraint touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisMask {
    pub x: bool,
    pub y: bool,
    pub z: bool,
}

impl AxisMask {
    pub const ALL: Self = Self {
        x: true,
        y: true,
        z: true,
    };
    pub const NONE: Self = Self {
        x: false,
        y: false,
        z: false,
    };

    pub fn get(&self, axis: usize) -> bool {
        [self.x, self.y, self.z][axis.min(2)]
    }

    /// Keep masked components of `value`, the rest from `base`.
    pub fn select(&self, base: Vec3, value: Vec3) -> Vec3 {
        Vec3::new(
            if self.x { value.x } else { base.x },
            if self.y { value.y } else { base.y },
            if self.z { value.z } else { base.z },
        )
    }
}

impl Default for AxisMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// One signed axis, for Track To.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackAxis {
    X,
    Y,
    Z,
    NegX,
    NegY,
    NegZ,
}

impl TrackAxis {
    pub const ALL: [Self; 6] = [
        Self::X,
        Self::Y,
        Self::Z,
        Self::NegX,
        Self::NegY,
        Self::NegZ,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::NegX => "-X",
            Self::NegY => "-Y",
            Self::NegZ => "-Z",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|axis| axis.label() == label)
    }

    /// Column index (0, 1 or 2) this axis occupies in a basis.
    pub fn index(&self) -> usize {
        match self {
            Self::X | Self::NegX => 0,
            Self::Y | Self::NegY => 1,
            Self::Z | Self::NegZ => 2,
        }
    }

    /// Unit vector of the axis in its own frame.
    pub fn unit(&self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
            Self::NegX => Vec3::NEG_X,
            Self::NegY => Vec3::NEG_Y,
            Self::NegZ => Vec3::NEG_Z,
        }
    }
}

/// One constraint. Target fields are snapshots the caller fills
/// from the target's evaluated world transform each frame; they
/// are not object references, so this type never dangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Constraint {
    /// Move toward `target + offset` on the masked axes.
    CopyLocation {
        target: Vec3,
        offset: Vec3,
        axes: AxisMask,
        influence: f32,
    },
    /// Rotate toward the target's Euler XYZ degrees. Masked-out
    /// axes keep the owner's angle; blending is quaternion slerp
    /// between the owner's rotation and the masked target, so a
    /// half influence never takes the long way around.
    CopyRotation {
        target_deg: Vec3,
        axes: AxisMask,
        influence: f32,
    },
    /// Clamp location into the `min..=max` box on masked axes.
    LimitLocation {
        min: Vec3,
        max: Vec3,
        axes: AxisMask,
        influence: f32,
    },
    /// Clamp each masked Euler angle (normalized to -180..180
    /// first) into `min_deg..=max_deg`. Angles are per-axis
    /// Euler, so this limits the inspector values, not a swing
    /// cone; that matches what a phone slider can show.
    LimitRotation {
        min_deg: Vec3,
        max_deg: Vec3,
        axes: AxisMask,
        influence: f32,
    },
    /// Point `track` at `target`, keeping `up` as upright as
    /// the geometry allows. The owner position is the location
    /// of the transform being evaluated. Track and up must be
    /// different columns: bones pair Y track with Z up,
    /// cameras pair -Z track with Y up.
    TrackTo {
        target: Vec3,
        track: TrackAxis,
        up: TrackAxis,
        influence: f32,
    },
}

impl Constraint {
    pub fn label(&self) -> &'static str {
        match self {
            Self::CopyLocation { .. } => "Copy Location",
            Self::CopyRotation { .. } => "Copy Rotation",
            Self::LimitLocation { .. } => "Limit Location",
            Self::LimitRotation { .. } => "Limit Rotation",
            Self::TrackTo { .. } => "Track To",
        }
    }

    pub fn influence(&self) -> f32 {
        match self {
            Self::CopyLocation { influence, .. }
            | Self::CopyRotation { influence, .. }
            | Self::LimitLocation { influence, .. }
            | Self::LimitRotation { influence, .. }
            | Self::TrackTo { influence, .. } => *influence,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let influence = self.influence();
        if !influence.is_finite() || !(0.0..=1.0).contains(&influence) {
            return Err(format!(
                "{} influence must be 0..=1, got {influence}",
                self.label()
            ));
        }
        match self {
            Self::CopyLocation { target, offset, .. } => {
                finite(*target, "copy location target")?;
                finite(*offset, "copy location offset")?;
            }
            Self::CopyRotation { target_deg, .. } => {
                finite(*target_deg, "copy rotation target")?;
            }
            Self::LimitLocation { min, max, axes, .. } => {
                finite(*min, "limit location min")?;
                finite(*max, "limit location max")?;
                check_min_max(*min, *max, *axes, "limit location")?;
            }
            Self::LimitRotation {
                min_deg,
                max_deg,
                axes,
                ..
            } => {
                finite(*min_deg, "limit rotation min")?;
                finite(*max_deg, "limit rotation max")?;
                check_min_max(*min_deg, *max_deg, *axes, "limit rotation")?;
                for axis in 0..3 {
                    if axes.get(axis) && (min_deg[axis] < -180.0 || max_deg[axis] > 180.0) {
                        return Err(
                            "limit rotation bounds must stay within -180..=180 degrees".to_string()
                        );
                    }
                }
            }
            Self::TrackTo {
                target, track, up, ..
            } => {
                finite(*target, "track to target")?;
                if track.index() == up.index() {
                    return Err("track to axis and up axis must be different axes".to_string());
                }
            }
        }
        Ok(())
    }

    /// Apply this one constraint to `transform` in place.
    /// Damaged values (NaN, influence outside 0..=1) are clamped
    /// or ignored rather than propagated, so a bad constraint
    /// can never poison the evaluated scene.
    pub fn apply(&self, transform: &mut Transform) {
        let influence = self.influence().clamp(0.0, 1.0);
        if !influence.is_finite() || influence <= 0.0 {
            return;
        }
        match self {
            Self::CopyLocation {
                target,
                offset,
                axes,
                ..
            } => {
                if !target.is_finite() || !offset.is_finite() {
                    return;
                }
                let goal = axes.select(transform.location, *target + *offset);
                transform.location = transform.location.lerp(goal, influence);
            }
            Self::CopyRotation {
                target_deg, axes, ..
            } => {
                if !target_deg.is_finite() {
                    return;
                }
                let goal_deg = axes.select(transform.rotation_deg, *target_deg);
                blend_rotation(transform, euler_deg_quat(goal_deg), influence);
            }
            Self::LimitLocation { min, max, axes, .. } => {
                if !min.is_finite() || !max.is_finite() {
                    return;
                }
                let clamped = Vec3::new(
                    clamp_axis(transform.location.x, min.x, max.x, axes.x),
                    clamp_axis(transform.location.y, min.y, max.y, axes.y),
                    clamp_axis(transform.location.z, min.z, max.z, axes.z),
                );
                transform.location = transform.location.lerp(clamped, influence);
            }
            Self::LimitRotation {
                min_deg,
                max_deg,
                axes,
                ..
            } => {
                if !min_deg.is_finite() || !max_deg.is_finite() {
                    return;
                }
                let current = transform.rotation_deg;
                let clamped = Vec3::new(
                    clamp_angle(current.x, min_deg.x, max_deg.x, axes.x),
                    clamp_angle(current.y, min_deg.y, max_deg.y, axes.y),
                    clamp_angle(current.z, min_deg.z, max_deg.z, axes.z),
                );
                transform.rotation_deg = current.lerp(clamped, influence);
            }
            Self::TrackTo {
                target, track, up, ..
            } => {
                if let Some(goal) = track_to_quat(transform.location, *target, *track, *up) {
                    blend_rotation(transform, goal, influence);
                }
            }
        }
    }
}

/// Most constraints one object may carry (phone budget).
pub const MAX_CONSTRAINTS: usize = 16;

/// A constraint as stored on a scene object: the pure-math
/// [`Constraint`] plus the object its target snapshot is
/// filled from at evaluation. `target` is `None` for limit
/// constraints (no target) or an unassigned copy/track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjectConstraint {
    pub target: Option<ObjectId>,
    pub constraint: Constraint,
}

impl ObjectConstraint {
    pub fn new(target: Option<ObjectId>, constraint: Constraint) -> Self {
        Self { target, constraint }
    }

    pub fn label(&self) -> &'static str {
        self.constraint.label()
    }

    /// True when evaluation needs a target object.
    pub fn needs_target(&self) -> bool {
        matches!(
            self.constraint,
            Constraint::CopyLocation { .. }
                | Constraint::CopyRotation { .. }
                | Constraint::TrackTo { .. }
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        self.constraint.validate()
    }

    /// Fill the target snapshot from the target's evaluated
    /// world transform (location + Euler rotation).
    pub fn with_target_snapshot(&self, world: Transform) -> Constraint {
        match self.constraint {
            Constraint::CopyLocation {
                offset,
                axes,
                influence,
                ..
            } => Constraint::CopyLocation {
                target: world.location,
                offset,
                axes,
                influence,
            },
            Constraint::CopyRotation {
                axes, influence, ..
            } => Constraint::CopyRotation {
                target_deg: world.rotation_deg,
                axes,
                influence,
            },
            Constraint::TrackTo {
                track,
                up,
                influence,
                ..
            } => Constraint::TrackTo {
                target: world.location,
                track,
                up,
                influence,
            },
            other => other,
        }
    }
}

/// Apply a whole stack in order to a copy of `base`.
pub fn evaluate(constraints: &[Constraint], base: Transform) -> Transform {
    let mut result = base;
    for constraint in constraints {
        constraint.apply(&mut result);
    }
    result
}

/// World orientation pointing `track` from `owner` toward
/// `target`, with `up` kept as close to its world direction as
/// orthogonality allows. `None` when owner and target coincide
/// or the axes share a column: the caller keeps the old
/// rotation instead of snapping to an arbitrary one.
pub fn track_to_quat(owner: Vec3, target: Vec3, track: TrackAxis, up: TrackAxis) -> Option<Quat> {
    if !owner.is_finite() || !target.is_finite() || track.index() == up.index() {
        return None;
    }
    let to_target = target - owner;
    if to_target.length_squared() < 1e-12 {
        return None;
    }
    let direction = to_target.normalize();
    // The tracked column points along (or against) the target
    // direction; the up column is the world up-axis direction
    // with the tracked component removed.
    // Sign of a signed axis: NegZ tracking means the +Z column
    // points away from the target.
    let sign = |axis: TrackAxis| {
        if axis.unit().dot(Vec3::ONE) < 0.0 {
            -1.0
        } else {
            1.0
        }
    };
    let mut columns = [Vec3::ZERO; 3];
    columns[track.index()] = direction * sign(track);
    let up_hint = up.unit();
    let up_column = up_hint - direction * up_hint.dot(direction);
    let up_column = if up_column.length_squared() < 1e-8 {
        // Looking straight along the up axis: fall back to any
        // perpendicular so the basis stays orthonormal.
        any_perpendicular(direction) * sign(up)
    } else {
        up_column.normalize()
    };
    columns[up.index()] = up_column;
    // Third column from the cyclic cross product keeps the
    // basis right-handed (determinant +1) for every axis pair.
    let third = 3 - track.index() - up.index();
    columns[third] = columns[(third + 1) % 3].cross(columns[(third + 2) % 3]);
    Some(Quat::from_mat3(&glam::Mat3::from_cols(
        columns[0], columns[1], columns[2],
    )))
}

fn blend_rotation(transform: &mut Transform, goal: Quat, influence: f32) {
    let current = transform.rotation_quat();
    let blended = current.slerp(goal, influence).normalize();
    transform.rotation_deg = quat_euler_deg(blended);
}

fn clamp_axis(value: f32, min: f32, max: f32, enabled: bool) -> f32 {
    if enabled {
        value.clamp(min.min(max), min.max(max))
    } else {
        value
    }
}

fn clamp_angle(value: f32, min: f32, max: f32, enabled: bool) -> f32 {
    if !enabled {
        return value;
    }
    // Normalize first so 350 degrees limits like -10, then clamp.
    let normalized = (value + 180.0).rem_euclid(360.0) - 180.0;
    normalized.clamp(min.min(max), min.max(max))
}

fn finite(value: Vec3, what: &str) -> Result<(), String> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("{what} must be finite, got {value}"))
    }
}

fn check_min_max(min: Vec3, max: Vec3, axes: AxisMask, what: &str) -> Result<(), String> {
    for axis in 0..3 {
        if axes.get(axis) && min[axis] > max[axis] {
            return Err(format!("{what} min must not exceed max on axis {axis}"));
        }
    }
    Ok(())
}

fn any_perpendicular(direction: Vec3) -> Vec3 {
    let candidate = [Vec3::X, Vec3::Y, Vec3::Z]
        .into_iter()
        .min_by(|a, b| a.dot(direction).abs().total_cmp(&b.dot(direction).abs()))
        .expect("three candidates");
    (candidate - direction * candidate.dot(direction)).normalize_or_zero()
}

// ----------------------------------------------------------------
// Two-bone IK
// ----------------------------------------------------------------

/// Inputs for [`solve_two_bone_ik`]. All positions are in one
/// space (armature-local or world; the solver does not care as
/// long as they agree). Segment lengths come from the bones'
/// rest head/tail distances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBoneIk {
    /// Root joint position (first bone's head).
    pub root: Vec3,
    /// First segment length (root to joint).
    pub length_a: f32,
    /// Second segment length (joint to end).
    pub length_b: f32,
    /// Where the end joint should go.
    pub target: Vec3,
    /// Optional pole position: the middle joint bends toward
    /// this side of the root-target line. `None` bends toward
    /// +Z projected off the line (knees/elbows default).
    pub pole: Option<Vec3>,
    /// Allow both segments to scale up proportionally when the
    /// target is out of reach, instead of stopping short.
    pub stretch: bool,
}

/// Solved chain. `root_quat`/`joint_quat` are world (input
/// space) orientations with +Y along each segment and the bend
/// plane normal as +Z, matching the bone rest-frame convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkSolution {
    pub joint: Vec3,
    pub end: Vec3,
    pub root_quat: Quat,
    pub joint_quat: Quat,
    /// Interior angle at the middle joint, degrees (180 =
    /// straight). Useful for limit checks in the UI.
    pub bend_angle_deg: f32,
    /// True when the end lands on the target (within reach, or
    /// stretched to it).
    pub reached: bool,
    /// Segment lengths actually used (scaled when stretched).
    pub length_a: f32,
    pub length_b: f32,
}

/// Solve a two-bone chain analytically (law of cosines).
/// Returns `None` for degenerate input: non-finite values or a
/// non-positive segment length. An unreachable target without
/// stretch clamps the end onto the root-target line at full
/// extension (or folded back when closer than
/// `|length_a - length_b|`), with `reached == false`.
pub fn solve_two_bone_ik(input: TwoBoneIk) -> Option<IkSolution> {
    let TwoBoneIk {
        root,
        length_a,
        length_b,
        target,
        pole,
        stretch,
    } = input;
    if !root.is_finite()
        || !target.is_finite()
        || !length_a.is_finite()
        || !length_b.is_finite()
        || length_a <= 0.0
        || length_b <= 0.0
        || pole.is_some_and(|pole| !pole.is_finite())
    {
        return None;
    }
    let to_target = target - root;
    let distance = to_target.length();
    // Target on the root: fold toward the pole side so the
    // chain still has a defined bend plane.
    let direction = if distance < 1e-6 {
        pole.map(|pole| (pole - root).normalize_or_zero())
            .filter(|dir| *dir != Vec3::ZERO)
            .unwrap_or(Vec3::Z)
    } else {
        to_target / distance
    };

    let (mut a, mut b) = (length_a, length_b);
    let reach = a + b;
    let mut reached = distance <= reach + 1e-6 && distance >= (a - b).abs() - 1e-6;
    if stretch && distance > reach {
        let scale = distance / reach;
        a *= scale;
        b *= scale;
        reached = true;
    }
    // Clamp the working distance into the triangle's range so
    // the law of cosines stays real; a hair inside keeps the
    // joint off the line numerically when fully extended.
    let working = distance.clamp((a - b).abs(), a + b);
    let cos_root =
        ((a * a + working * working - b * b) / (2.0 * a * working.max(1e-6))).clamp(-1.0, 1.0);
    let along = a * cos_root;
    let height = (a * a - along * along).max(0.0).sqrt();

    // Bend direction: pole projected perpendicular to the line.
    let bend_hint = pole.map(|pole| pole - root).unwrap_or(Vec3::Z);
    let bend = bend_hint - direction * bend_hint.dot(direction);
    let bend = if bend.length_squared() < 1e-8 {
        any_perpendicular(direction)
    } else {
        bend.normalize()
    };

    let joint = root + direction * along + bend * height;
    let end = root + direction * working;
    let seg_a = (joint - root).normalize_or_zero();
    let seg_b = (end - joint).normalize_or_zero();
    // Bend plane normal; straight chains keep the pole side.
    let normal = seg_a.cross(seg_b);
    let normal = if normal.length_squared() < 1e-8 {
        direction.cross(bend).normalize_or_zero()
    } else {
        normal.normalize()
    };
    let bend_angle_deg = {
        let to_root = (root - joint).normalize_or_zero();
        let to_end = (end - joint).normalize_or_zero();
        to_root.dot(to_end).clamp(-1.0, 1.0).acos().to_degrees()
    };
    Some(IkSolution {
        joint,
        end,
        root_quat: segment_quat(seg_a, normal),
        joint_quat: segment_quat(seg_b, normal),
        bend_angle_deg,
        reached,
        length_a: a,
        length_b: b,
    })
}

/// Orientation with +Y along `segment` and +Z along the bend
/// normal, the same frame shape as `Bone::rest_matrix`.
fn segment_quat(segment: Vec3, normal: Vec3) -> Quat {
    let y = if segment == Vec3::ZERO {
        Vec3::Z
    } else {
        segment
    };
    let z = normal - y * normal.dot(y);
    let z = if z.length_squared() < 1e-8 {
        any_perpendicular(y)
    } else {
        z.normalize()
    };
    let x = y.cross(z);
    Quat::from_mat3(&glam::Mat3::from_cols(x, y, z))
}

/// Convert a solved world orientation into the Euler pose
/// degrees a bone stores: pose applies in the rest frame, so
/// `world = parent_world * rest * pose`. Pass the parent's
/// evaluated world quaternion (identity for a root bone whose
/// armature transform is already accounted for) and the bone's
/// rest-frame quaternion (`Quat::from_mat4(&bone.rest_matrix())`
/// rotation part).
pub fn pose_degrees_for(world_quat: Quat, rest_quat: Quat, parent_world_quat: Quat) -> Vec3 {
    let pose = rest_quat.inverse() * parent_world_quat.inverse() * world_quat;
    quat_euler_deg(pose.normalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ik(target: Vec3, pole: Option<Vec3>) -> TwoBoneIk {
        TwoBoneIk {
            root: Vec3::ZERO,
            length_a: 1.0,
            length_b: 1.0,
            target,
            pole,
            stretch: false,
        }
    }

    #[test]
    fn ik_reaches_target_and_keeps_lengths() {
        let solution =
            solve_two_bone_ik(ik(Vec3::new(1.0, 0.0, 1.0), Some(Vec3::new(0.0, 1.0, 0.0))))
                .expect("solvable");
        assert!(solution.reached);
        assert!((solution.end - Vec3::new(1.0, 0.0, 1.0)).length() < 1e-5);
        assert!((solution.joint.length() - 1.0).abs() < 1e-5);
        assert!((solution.end - solution.joint).length() - 1.0 < 1e-5);
        // Segment quats point +Y along each segment.
        let seg_a = solution.joint.normalize();
        assert!((solution.root_quat * Vec3::Y - seg_a).length() < 1e-5);
        let seg_b = (solution.end - solution.joint).normalize();
        assert!((solution.joint_quat * Vec3::Y - seg_b).length() < 1e-5);
        // Right angle at the joint for this symmetric target.
        assert!((solution.bend_angle_deg - 90.0).abs() < 0.01);
    }

    #[test]
    fn ik_joint_bends_toward_pole() {
        let solution = solve_two_bone_ik(ik(
            Vec3::new(0.0, 0.0, 1.4),
            Some(Vec3::new(0.0, -5.0, 0.7)),
        ))
        .expect("solvable");
        assert!(
            solution.joint.y < -0.1,
            "joint {:?} should bend to -Y",
            solution.joint
        );
        let flipped =
            solve_two_bone_ik(ik(Vec3::new(0.0, 0.0, 1.4), Some(Vec3::new(0.0, 5.0, 0.7))))
                .expect("solvable");
        assert!(flipped.joint.y > 0.1);
    }

    #[test]
    fn ik_unreachable_clamps_and_stretch_reaches() {
        let far = Vec3::new(0.0, 0.0, 5.0);
        let solution = solve_two_bone_ik(ik(far, None)).expect("solvable");
        assert!(!solution.reached);
        assert!((solution.end - Vec3::new(0.0, 0.0, 2.0)).length() < 1e-5);
        assert!((solution.bend_angle_deg - 180.0).abs() < 0.01);

        let mut stretched = ik(far, None);
        stretched.stretch = true;
        let solution = solve_two_bone_ik(stretched).expect("solvable");
        assert!(solution.reached);
        assert!((solution.end - far).length() < 1e-5);
        assert!((solution.length_a - 2.5).abs() < 1e-5);
    }

    #[test]
    fn ik_too_close_folds_back() {
        // |a-b| = 0.6: a target 0.2 away cannot be reached.
        let mut input = ik(Vec3::new(0.0, 0.0, 0.2), Some(Vec3::Y));
        input.length_a = 1.0;
        input.length_b = 0.4;
        let solution = solve_two_bone_ik(input).expect("solvable");
        assert!(!solution.reached);
        assert!((solution.end.length() - 0.6).abs() < 1e-4);
        assert!((solution.joint.length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn ik_rejects_degenerate_input() {
        let mut input = ik(Vec3::Z, None);
        input.length_a = 0.0;
        assert!(solve_two_bone_ik(input).is_none());
        input.length_a = f32::NAN;
        assert!(solve_two_bone_ik(input).is_none());
        // Target exactly on the root still solves (folded).
        let folded = solve_two_bone_ik(ik(Vec3::ZERO, Some(Vec3::Y))).expect("folded");
        assert!((folded.joint.length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn pose_degrees_round_trip_through_rest_frame() {
        // Bone rest frame: +Y along +Z world (vertical bone).
        let rest = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let world = Quat::from_rotation_y(0.7) * rest;
        let pose_deg = pose_degrees_for(world, rest, Quat::IDENTITY);
        let rebuilt = rest * euler_deg_quat(pose_deg);
        // angle_between loses precision near zero in f32.
        assert!(rebuilt.angle_between(world) < 2e-3);
    }

    #[test]
    fn copy_location_axes_and_influence() {
        let base = Transform::at(Vec3::new(1.0, 2.0, 3.0));
        let constraint = Constraint::CopyLocation {
            target: Vec3::new(10.0, 20.0, 30.0),
            offset: Vec3::new(0.0, 0.0, 1.0),
            axes: AxisMask {
                x: true,
                y: false,
                z: true,
            },
            influence: 0.5,
        };
        let result = evaluate(&[constraint], base);
        assert_eq!(result.location, Vec3::new(5.5, 2.0, 17.0));
    }

    #[test]
    fn limit_location_and_rotation_clamp() {
        let base = Transform {
            location: Vec3::new(5.0, -5.0, 0.5),
            rotation_deg: Vec3::new(350.0, 90.0, -90.0),
            scale: Vec3::ONE,
        };
        let result = evaluate(
            &[
                Constraint::LimitLocation {
                    min: Vec3::new(-1.0, -1.0, 0.0),
                    max: Vec3::new(1.0, 1.0, 1.0),
                    axes: AxisMask::ALL,
                    influence: 1.0,
                },
                Constraint::LimitRotation {
                    min_deg: Vec3::new(-45.0, -45.0, -45.0),
                    max_deg: Vec3::new(45.0, 45.0, 45.0),
                    axes: AxisMask::ALL,
                    influence: 1.0,
                },
            ],
            base,
        );
        assert_eq!(result.location, Vec3::new(1.0, -1.0, 0.5));
        // 350 normalizes to -10 (inside), 90/-90 clamp to 45/-45.
        assert_eq!(result.rotation_deg, Vec3::new(-10.0, 45.0, -45.0));
    }

    #[test]
    fn copy_rotation_blends_short_way() {
        let base = Transform {
            rotation_deg: Vec3::new(0.0, 0.0, 170.0),
            ..Transform::default()
        };
        let result = evaluate(
            &[Constraint::CopyRotation {
                target_deg: Vec3::new(0.0, 0.0, -170.0),
                axes: AxisMask::ALL,
                influence: 0.5,
            }],
            base,
        );
        // Halfway between 170 and -170 is 180, not 0.
        assert!(
            result.rotation_deg.z.abs() > 179.0,
            "got {:?}",
            result.rotation_deg
        );
    }

    #[test]
    fn track_to_points_axis_at_target() {
        let owner = Vec3::new(1.0, 2.0, 3.0);
        let target = Vec3::new(4.0, 6.0, 3.0);
        let quat = track_to_quat(owner, target, TrackAxis::NegZ, TrackAxis::Y).expect("trackable");
        let direction = (target - owner).normalize();
        assert!((quat * Vec3::NEG_Z - direction).length() < 1e-5);
        // Up stays as upright as possible: local +Y has no
        // component along the view direction and points up-ish.
        let up = quat * Vec3::Y;
        assert!(up.dot(direction).abs() < 1e-5);
        assert!(up.y > 0.0);

        let quat_y = track_to_quat(owner, target, TrackAxis::Y, TrackAxis::Z).expect("trackable");
        assert!((quat_y * Vec3::Y - direction).length() < 1e-5);

        // Coincident target and same-axis up are refused.
        assert!(track_to_quat(owner, owner, TrackAxis::NegZ, TrackAxis::Y).is_none());
        assert!(track_to_quat(owner, target, TrackAxis::Z, TrackAxis::NegZ).is_none());
    }

    #[test]
    fn track_to_constraint_applies_with_influence() {
        let base = Transform::at(Vec3::ZERO);
        let result = evaluate(
            &[Constraint::TrackTo {
                target: Vec3::new(0.0, 5.0, 0.0),
                track: TrackAxis::NegZ,
                up: TrackAxis::Y,
                influence: 1.0,
            }],
            base,
        );
        let forward = result.rotation_quat() * Vec3::NEG_Z;
        assert!((forward - Vec3::Y).length() < 1e-4, "forward {forward}");
    }

    #[test]
    fn validate_reports_bad_authored_data() {
        assert!(Constraint::LimitLocation {
            min: Vec3::ONE,
            max: Vec3::ZERO,
            axes: AxisMask::ALL,
            influence: 1.0,
        }
        .validate()
        .is_err());
        assert!(Constraint::CopyLocation {
            target: Vec3::ZERO,
            offset: Vec3::ZERO,
            axes: AxisMask::ALL,
            influence: 1.5,
        }
        .validate()
        .is_err());
        assert!(Constraint::TrackTo {
            target: Vec3::ZERO,
            track: TrackAxis::Z,
            up: TrackAxis::NegZ,
            influence: 1.0,
        }
        .validate()
        .is_err());
        assert!(Constraint::LimitRotation {
            min_deg: Vec3::new(-200.0, 0.0, 0.0),
            max_deg: Vec3::ZERO,
            axes: AxisMask::ALL,
            influence: 1.0,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn stack_order_matters() {
        // Copy then limit lands on the limit; limit then copy
        // lands on the copied value.
        let copy = Constraint::CopyLocation {
            target: Vec3::new(10.0, 0.0, 0.0),
            offset: Vec3::ZERO,
            axes: AxisMask::ALL,
            influence: 1.0,
        };
        let limit = Constraint::LimitLocation {
            min: Vec3::ZERO,
            max: Vec3::new(2.0, 2.0, 2.0),
            axes: AxisMask::ALL,
            influence: 1.0,
        };
        let base = Transform::default();
        assert_eq!(evaluate(&[copy, limit], base).location.x, 2.0);
        assert_eq!(evaluate(&[limit, copy], base).location.x, 10.0);
    }
}
