//! Geometry node graph (Phase 7 core): scatter, instance and
//! array nodes over an [`EditMesh`], evaluated on the CPU into
//! one realized mesh.
//!
//! A graph is plain data — nodes on a canvas plus connections
//! between named sockets — with exactly one
//! [`GeometryNodeKind::Output`] node and at most one
//! [`GeometryNodeKind::Input`] node, mirroring the material
//! node graph in [`crate::material_nodes`]. The editor feeds
//! the object's base mesh to [`GeometryNodeGraph::evaluate`];
//! the `Input` node emits that mesh, and the `Output` node's
//! input is the evaluated result. Nothing here renders or
//! touches the scene: integration decides where the result
//! mesh lives (modifier-style ghost, apply, export).
//!
//! Socket types are strict — there is no implicit conversion:
//!
//! - [`GeometrySocketType::Geometry`]: an [`EditMesh`].
//! - [`GeometrySocketType::Points`]: scatter points
//!   ([`ScatterPoint`]: position, surface normal, orientation,
//!   uniform scale) from `ScatterSurface`.
//! - [`GeometrySocketType::Instances`]: one source mesh plus
//!   a list of [`InstanceTransform`]s ([`InstanceSet`]), from
//!   `InstanceOnPoints` or `ArrayTransform`.
//!
//! `Realize` turns instances into real geometry (transformed
//! copies of the source, material slots carried, winding
//! flipped under a negative-determinant scale). Wiring
//! instances straight into `Output` is a type error on
//! purpose: realizing is the expensive step, so the graph
//! shows where it happens. Nested instancing (instances of
//! instances) is likewise impossible by construction —
//! realize first, then instance the result.
//!
//! Unconnected inputs read as empty (empty mesh, no points,
//! no instances), with one exception: `InstanceOnPoints`
//! with its `instance` input unwired instances the graph's
//! input mesh, so the common scatter-on-self setup needs no
//! extra wire. An unwired `Output` evaluates to an empty
//! mesh.
//!
//! Randomness is deterministic: scatter and randomize draw
//! from [`DeterministicRng`] (SplitMix64, integer math only),
//! seeded from node parameters, so the same graph and input
//! always evaluate to the same mesh on every device. That
//! keeps undo snapshots, save files and phone tests stable.
//!
//! Caps are phone-sized and checked before allocating:
//! [`MAX_GEOMETRY_NODES`], [`MAX_GEOMETRY_CONNECTIONS`],
//! [`MAX_SCATTER_POINTS`], [`MAX_INSTANCES`] and
//! [`MAX_GEOMETRY_VERTICES`] (the modifier stack's evaluated
//! cap, reused so a geometry graph cannot produce a mesh the
//! viewport already refuses). Instance/vertex totals use
//! checked arithmetic; a graph that would pass a cap fails
//! evaluation with a message instead of allocating.
//!
//! Parameters are plain arrays (`[f32; 3]`, quaternion
//! `[f32; 4]` in x/y/z/w order) rather than glam types, so
//! the graph derives serde like the project-file DTOs and can
//! be stored without a conversion layer. Colors and canvas
//! positions follow the material graph's conventions.

use std::collections::{HashMap, HashSet};

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::edit_mesh::EditMesh;
use crate::modifiers::MAX_EVALUATED_VERTICES;

/// Node cap, same reasoning as the material graph's.
pub const MAX_GEOMETRY_NODES: usize = 64;
/// Connection cap, same reasoning as the material graph's.
pub const MAX_GEOMETRY_CONNECTIONS: usize = 128;
/// Most points one `ScatterSurface` node may emit. 10,000
/// instances of a small prop is already a heavy phone scene;
/// the vertex cap below is the real bound for big sources.
pub const MAX_SCATTER_POINTS: usize = 10_000;
/// Most instances one `InstanceOnPoints` / `ArrayTransform`
/// node may produce (and the most [`realize_instances`]
/// accepts), checked before any copy is made.
pub const MAX_INSTANCES: usize = 10_000;
/// Vertex cap for any geometry value in the graph, including
/// the final result. Reuses the modifier stack's evaluated
/// cap so both systems agree on what the viewport can draw.
pub const MAX_GEOMETRY_VERTICES: usize = MAX_EVALUATED_VERTICES;
/// Face cap for any geometry value, same bound as vertices:
/// a realized forest of quads hits faces first.
pub const MAX_GEOMETRY_FACES: usize = MAX_EVALUATED_VERTICES;
/// Longest node name kept (editor label only).
const MAX_NAME_CHARS: usize = 128;
/// Parameter magnitude cap for offsets and jitters. Nothing
/// in a phone scene needs a kilometre of array offset, and
/// the cap keeps transform math finite through long chains.
const MAX_PARAM_MAGNITUDE: f32 = 1_000.0;

/// Stable handle to a node in one graph. IDs are never reused
/// within a graph, like material and object IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GeometryNodeId(pub u32);

/// What flows through a socket. Pairings must match exactly;
/// see the module docs for why there is no conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GeometrySocketType {
    Geometry,
    Points,
    Instances,
}

impl GeometrySocketType {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Geometry => "Geometry",
            Self::Points => "Points",
            Self::Instances => "Instances",
        }
    }
}

/// One socket of a node kind: its fixed name and type. Names
/// come from this file only, never from user text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometrySocketSpec {
    pub name: &'static str,
    pub socket_type: GeometrySocketType,
}

fn socket(name: &'static str, socket_type: GeometrySocketType) -> GeometrySocketSpec {
    GeometrySocketSpec { name, socket_type }
}

/// What a node does, with its editor parameters.
///
/// Rotations in parameters are Euler degrees (XYZ order, the
/// rig module's convention); evaluated transforms store
/// quaternions. Scales are per-axis multipliers; a negative
/// component mirrors, and `Realize` flips face winding when
/// the overall determinant is negative so normals stay
/// outward.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum GeometryNodeKind {
    /// The graph input: emits the mesh handed to
    /// [`GeometryNodeGraph::evaluate`]. Output: `geometry`.
    Input,
    /// Scatter `count` points over the input surface,
    /// area-weighted, oriented with local +Z along the face
    /// normal (Z is up in AinForge, so an upright prop stays
    /// upright on a floor and tilts on a slope). Inputs:
    /// `geometry`. Output: `points`. A mesh with no surface
    /// area scatters zero points rather than failing.
    ScatterSurface { count: u32, seed: u64, scale: f32 },
    /// Place one copy of the `instance` geometry at every
    /// point. Inputs: `points`, `instance` (unwired means
    /// the graph input mesh). Output: `instances`.
    InstanceOnPoints,
    /// `count` copies of the input geometry in a row,
    /// including the original at identity (the Array
    /// modifier's count convention): copy `i` sits at
    /// `offset * i`, rotated by `rotation_deg * i`, scaled
    /// by `scale` raised to the `i`-th power per axis.
    /// Input: `geometry`. Output: `instances`.
    ArrayTransform {
        count: u32,
        offset: [f32; 3],
        rotation_deg: [f32; 3],
        scale: [f32; 3],
    },
    /// Jitter every instance transform deterministically:
    /// position uniform in a box of half-extent
    /// `position_jitter`, rotation by up to
    /// `rotation_jitter_deg` per axis, uniform scale factor
    /// drawn from `scale_min..=scale_max`. The draw for
    /// instance `i` depends only on `seed` and `i`, so
    /// raising the count does not reshuffle earlier copies.
    /// Input/output: `instances`.
    Randomize {
        seed: u64,
        position_jitter: f32,
        rotation_jitter_deg: f32,
        scale_min: f32,
        scale_max: f32,
    },
    /// Concatenate two geometries into one mesh (vertices
    /// appended, face indices offset, material slots
    /// carried). Inputs: `a`, `b`. Output: `geometry`.
    Join,
    /// Bake instances into real geometry: transformed copies
    /// of the source mesh. Input: `instances`. Output:
    /// `geometry`.
    Realize,
    /// The one graph output. Input: `geometry`.
    Output,
}

impl GeometryNodeKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Input => "Input",
            Self::ScatterSurface { .. } => "Scatter Surface",
            Self::InstanceOnPoints => "Instance on Points",
            Self::ArrayTransform { .. } => "Array Transform",
            Self::Randomize { .. } => "Randomize",
            Self::Join => "Join",
            Self::Realize => "Realize",
            Self::Output => "Output",
        }
    }

    /// Input socket specs for this kind, in editor order.
    pub fn inputs(&self) -> Vec<GeometrySocketSpec> {
        socket_specs(self).0
    }

    /// Output socket specs for this kind, in editor order.
    pub fn outputs(&self) -> Vec<GeometrySocketSpec> {
        socket_specs(self).1
    }

    pub fn input_spec(&self, name: &str) -> Option<GeometrySocketSpec> {
        self.inputs().into_iter().find(|spec| spec.name == name)
    }

    pub fn output_spec(&self, name: &str) -> Option<GeometrySocketSpec> {
        self.outputs().into_iter().find(|spec| spec.name == name)
    }

    /// Parameter sanity: finite, and inside the range where
    /// evaluation stays meaningful and inside the caps.
    /// Called by graph validation; also useful to the editor
    /// before accepting an edit.
    pub fn validate_params(&self) -> Result<(), String> {
        fn finite(value: f32, what: &str) -> Result<(), String> {
            if value.is_finite() && value.abs() <= MAX_PARAM_MAGNITUDE {
                Ok(())
            } else {
                Err(format!(
                    "{what} must be finite and within ±{MAX_PARAM_MAGNITUDE}"
                ))
            }
        }
        fn vec3(value: [f32; 3], what: &str) -> Result<(), String> {
            for component in value {
                finite(component, what)?;
            }
            Ok(())
        }
        match *self {
            Self::Input | Self::InstanceOnPoints | Self::Join | Self::Realize | Self::Output => {
                Ok(())
            }
            Self::ScatterSurface { count, scale, .. } => {
                if count as usize > MAX_SCATTER_POINTS {
                    return Err(format!(
                        "scatter count {count} is over the {MAX_SCATTER_POINTS} point cap"
                    ));
                }
                if scale.is_finite() && scale > 0.0 && scale <= MAX_PARAM_MAGNITUDE {
                    Ok(())
                } else {
                    Err("scatter scale must be above 0".to_string())
                }
            }
            Self::ArrayTransform {
                count,
                offset,
                rotation_deg,
                scale,
            } => {
                if count == 0 || count as usize > MAX_INSTANCES {
                    return Err(format!("array count must be between 1 and {MAX_INSTANCES}"));
                }
                vec3(offset, "array offset")?;
                // A full turn per step is already a spiral;
                // allow a few turns, refuse nonsense magnitudes.
                for component in rotation_deg {
                    if !component.is_finite() || component.abs() > 3_600.0 {
                        return Err("array rotation must be within ±3600 degrees".to_string());
                    }
                }
                for component in scale {
                    if !component.is_finite() || component == 0.0 || component.abs() > 100.0 {
                        return Err(
                            "array scale components must be non-zero and within ±100".to_string()
                        );
                    }
                }
                Ok(())
            }
            Self::Randomize {
                position_jitter,
                rotation_jitter_deg,
                scale_min,
                scale_max,
                ..
            } => {
                if !position_jitter.is_finite()
                    || !(0.0..=MAX_PARAM_MAGNITUDE).contains(&position_jitter)
                {
                    return Err("position jitter must be 0 or above".to_string());
                }
                if !rotation_jitter_deg.is_finite() || !(0.0..=360.0).contains(&rotation_jitter_deg)
                {
                    return Err("rotation jitter must be between 0 and 360 degrees".to_string());
                }
                if !scale_min.is_finite()
                    || !scale_max.is_finite()
                    || scale_min <= 0.0
                    || scale_max < scale_min
                    || scale_max > MAX_PARAM_MAGNITUDE
                {
                    return Err("randomize scale range must satisfy 0 < min <= max".to_string());
                }
                Ok(())
            }
        }
    }
}

/// Input and output socket specs for a kind.
pub fn socket_specs(kind: &GeometryNodeKind) -> (Vec<GeometrySocketSpec>, Vec<GeometrySocketSpec>) {
    use GeometrySocketType::{Geometry, Instances, Points};
    match kind {
        GeometryNodeKind::Input => (Vec::new(), vec![socket("geometry", Geometry)]),
        GeometryNodeKind::ScatterSurface { .. } => (
            vec![socket("geometry", Geometry)],
            vec![socket("points", Points)],
        ),
        GeometryNodeKind::InstanceOnPoints => (
            vec![socket("points", Points), socket("instance", Geometry)],
            vec![socket("instances", Instances)],
        ),
        GeometryNodeKind::ArrayTransform { .. } => (
            vec![socket("geometry", Geometry)],
            vec![socket("instances", Instances)],
        ),
        GeometryNodeKind::Randomize { .. } => (
            vec![socket("instances", Instances)],
            vec![socket("instances", Instances)],
        ),
        GeometryNodeKind::Join => (
            vec![socket("a", Geometry), socket("b", Geometry)],
            vec![socket("geometry", Geometry)],
        ),
        GeometryNodeKind::Realize => (
            vec![socket("instances", Instances)],
            vec![socket("geometry", Geometry)],
        ),
        GeometryNodeKind::Output => (vec![socket("geometry", Geometry)], Vec::new()),
    }
}

/// One node on the canvas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryNode {
    pub id: GeometryNodeId,
    pub kind: GeometryNodeKind,
    /// Canvas position in editor units. Layout only; never
    /// affects evaluation.
    pub pos: [f32; 2],
    /// Editor label. Never affects evaluation.
    pub name: String,
}

impl GeometryNode {
    pub fn new(id: GeometryNodeId, kind: GeometryNodeKind, pos: [f32; 2]) -> Self {
        Self {
            id,
            name: kind.label().to_string(),
            kind,
            pos,
        }
    }
}

/// One wire: an output socket of `from_node` feeding an input
/// socket of `to_node`. Socket names must match the specs in
/// [`socket_specs`] for the two kinds, and their types must
/// match exactly.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometryConnection {
    pub from_node: GeometryNodeId,
    pub from_socket: String,
    pub to_node: GeometryNodeId,
    pub to_socket: String,
}

impl GeometryConnection {
    pub fn new(
        from_node: GeometryNodeId,
        from_socket: &str,
        to_node: GeometryNodeId,
        to_socket: &str,
    ) -> Self {
        Self {
            from_node,
            from_socket: from_socket.to_string(),
            to_node,
            to_socket: to_socket.to_string(),
        }
    }
}

/// One scatter point: where an instance goes, which way is
/// out of the surface there, and how it is oriented/scaled.
/// `rotation` is a quaternion in x/y/z/w order aligning
/// local +Z to `normal`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScatterPoint {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: f32,
}

/// Placement of one instance copy. `rotation` is a
/// quaternion in x/y/z/w order; build one from editor Euler
/// degrees with [`InstanceTransform::from_euler_deg`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstanceTransform {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for InstanceTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl InstanceTransform {
    pub const IDENTITY: Self = Self {
        position: [0.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
    };

    pub fn from_euler_deg(position: [f32; 3], rotation_deg: [f32; 3], scale: [f32; 3]) -> Self {
        let quat = euler_deg_quat(Vec3::from_array(rotation_deg));
        Self {
            position,
            rotation: quat.to_array(),
            scale,
        }
    }

    /// The placement as a matrix. A zero or non-finite
    /// quaternion reads as identity rotation here;
    /// [`realize_instances`] rejects it instead, so bad data
    /// fails loudly at bake time.
    pub fn matrix(&self) -> Mat4 {
        let quat = Quat::from_array(self.rotation);
        let quat = if quat.is_finite() && quat.length_squared() > 0.0 {
            quat.normalize()
        } else {
            Quat::IDENTITY
        };
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            quat,
            Vec3::from_array(self.position),
        )
    }
}

/// Instances of one source mesh: the value on an `Instances`
/// wire. Not serde — the source is an [`EditMesh`], which
/// the project format stores through its own DTOs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstanceSet {
    pub source: EditMesh,
    pub transforms: Vec<InstanceTransform>,
}

/// Deterministic RNG (SplitMix64): integer math only, so a
/// seed produces the identical stream on every platform and
/// Rust version. Used by scatter/randomize; also handy for
/// any editor feature that must replay exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0.0..1.0` (top 24 bits, exact in f32).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform in `0.0..1.0` (top 53 bits, exact in f64).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Uniform in `min..max` (or `max..min` when reversed;
    /// equal bounds return the bound).
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

/// Euler degrees (XYZ) to quaternion, matching the rig
/// module's convention without depending on its helpers.
fn euler_deg_quat(deg: Vec3) -> Quat {
    let rad = deg * (std::f32::consts::PI / 180.0);
    Quat::from_euler(glam::EulerRot::XYZ, rad.x, rad.y, rad.z)
}

/// A geometry node graph. Build one with
/// [`GeometryNodeGraph::new`] (input wired straight to
/// output); edit through `add_node` / `add_connection` /
/// `remove_node`, which keep the graph valid, or assemble
/// the public fields directly and call
/// [`GeometryNodeGraph::validate`] (the project-load path).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryNodeGraph {
    pub nodes: Vec<GeometryNode>,
    pub connections: Vec<GeometryConnection>,
    /// Next ID handed out by `add_node`. May point at a taken
    /// ID in a hand-assembled graph; `add_node` skips taken
    /// IDs.
    pub next_id: u32,
}

impl Default for GeometryNodeGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl GeometryNodeGraph {
    /// Input wired straight to output: evaluates to the
    /// input mesh unchanged.
    pub fn new() -> Self {
        Self {
            nodes: vec![
                GeometryNode::new(GeometryNodeId(1), GeometryNodeKind::Input, [0.0, 0.0]),
                GeometryNode::new(GeometryNodeId(2), GeometryNodeKind::Output, [320.0, 0.0]),
            ],
            connections: vec![GeometryConnection::new(
                GeometryNodeId(1),
                "geometry",
                GeometryNodeId(2),
                "geometry",
            )],
            next_id: 3,
        }
    }

    pub fn node(&self, id: GeometryNodeId) -> Option<&GeometryNode> {
        self.nodes.iter().find(|node| node.id == id)
    }

    pub fn node_mut(&mut self, id: GeometryNodeId) -> Option<&mut GeometryNode> {
        self.nodes.iter_mut().find(|node| node.id == id)
    }

    /// The output node, if the graph has exactly one.
    pub fn output_node(&self) -> Option<&GeometryNode> {
        let mut outputs = self
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, GeometryNodeKind::Output));
        match (outputs.next(), outputs.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        }
    }

    /// The wire feeding one input socket, if any.
    pub fn connection_to(
        &self,
        to_node: GeometryNodeId,
        to_socket: &str,
    ) -> Option<&GeometryConnection> {
        self.connections
            .iter()
            .find(|c| c.to_node == to_node && c.to_socket == to_socket)
    }

    /// Add a node at a canvas position and return its ID.
    /// Refuses past [`MAX_GEOMETRY_NODES`], a second output
    /// and a second input, so an edited graph stays valid.
    pub fn add_node(
        &mut self,
        kind: GeometryNodeKind,
        pos: [f32; 2],
    ) -> Result<GeometryNodeId, String> {
        if self.nodes.len() >= MAX_GEOMETRY_NODES {
            return Err(format!(
                "geometry graph is capped at {MAX_GEOMETRY_NODES} nodes"
            ));
        }
        if matches!(kind, GeometryNodeKind::Output)
            && self
                .nodes
                .iter()
                .any(|node| matches!(node.kind, GeometryNodeKind::Output))
        {
            return Err("geometry graph already has an output".to_string());
        }
        if matches!(kind, GeometryNodeKind::Input)
            && self
                .nodes
                .iter()
                .any(|node| matches!(node.kind, GeometryNodeKind::Input))
        {
            return Err("geometry graph already has an input".to_string());
        }
        kind.validate_params()?;
        if !pos.iter().all(|v| v.is_finite()) {
            return Err("node position must be finite".to_string());
        }
        let mut candidate = self.next_id.max(1);
        while self.node(GeometryNodeId(candidate)).is_some() {
            candidate = candidate
                .checked_add(1)
                .ok_or_else(|| "geometry graph has no node IDs left".to_string())?;
        }
        let id = GeometryNodeId(candidate);
        self.next_id = candidate.saturating_add(1);
        self.nodes.push(GeometryNode::new(id, kind, pos));
        Ok(id)
    }

    /// Wire an output socket into an input socket. The wire
    /// is kept only if the whole graph still validates
    /// (existing sockets, matching types, one wire per
    /// input, no cycle, caps); on error the graph is
    /// unchanged.
    pub fn add_connection(
        &mut self,
        from_node: GeometryNodeId,
        from_socket: &str,
        to_node: GeometryNodeId,
        to_socket: &str,
    ) -> Result<(), String> {
        self.connections.push(GeometryConnection::new(
            from_node,
            from_socket,
            to_node,
            to_socket,
        ));
        if let Err(error) = self.validate() {
            self.connections.pop();
            return Err(error);
        }
        Ok(())
    }

    /// Remove a node and every wire touching it. The output
    /// node cannot be removed: a graph without one evaluates
    /// to nothing and the editor always shows it.
    pub fn remove_node(&mut self, id: GeometryNodeId) -> Result<(), String> {
        let node = self
            .node(id)
            .ok_or_else(|| format!("node {} does not exist", id.0))?;
        if matches!(node.kind, GeometryNodeKind::Output) {
            return Err("the geometry output node cannot be removed".to_string());
        }
        self.nodes.retain(|node| node.id != id);
        self.connections
            .retain(|c| c.from_node != id && c.to_node != id);
        Ok(())
    }

    /// Full graph check: caps, unique IDs, exactly one
    /// output, at most one input, finite parameters and
    /// positions, wires naming real sockets on the right
    /// sides with matching types, one wire per input, and
    /// no cycles.
    pub fn validate(&self) -> Result<(), String> {
        if self.nodes.len() > MAX_GEOMETRY_NODES {
            return Err(format!(
                "geometry graph has {} nodes, over the {MAX_GEOMETRY_NODES} cap",
                self.nodes.len()
            ));
        }
        if self.connections.len() > MAX_GEOMETRY_CONNECTIONS {
            return Err(format!(
                "geometry graph has {} connections, over the \
                 {MAX_GEOMETRY_CONNECTIONS} cap",
                self.connections.len()
            ));
        }
        let mut ids = HashSet::new();
        let (mut output_count, mut input_count) = (0, 0);
        for node in &self.nodes {
            if !ids.insert(node.id) {
                return Err(format!("duplicate node id {}", node.id.0));
            }
            match node.kind {
                GeometryNodeKind::Output => output_count += 1,
                GeometryNodeKind::Input => input_count += 1,
                _ => {}
            }
            if node.name.chars().count() > MAX_NAME_CHARS {
                return Err(format!(
                    "node {} name is over {MAX_NAME_CHARS} characters",
                    node.id.0
                ));
            }
            if !node.pos.iter().all(|v| v.is_finite()) {
                return Err(format!("node {} position must be finite", node.id.0));
            }
            node.kind
                .validate_params()
                .map_err(|error| format!("node {}: {error}", node.id.0))?;
        }
        if output_count != 1 {
            return Err(format!(
                "geometry graph must have exactly one output, found {output_count}"
            ));
        }
        if input_count > 1 {
            return Err(format!(
                "geometry graph must have at most one input, found {input_count}"
            ));
        }
        let mut fed_inputs: HashSet<(GeometryNodeId, &str)> = HashSet::new();
        for connection in &self.connections {
            let from = self.node(connection.from_node).ok_or_else(|| {
                format!(
                    "connection starts at missing node {}",
                    connection.from_node.0
                )
            })?;
            let to = self.node(connection.to_node).ok_or_else(|| {
                format!("connection ends at missing node {}", connection.to_node.0)
            })?;
            let from_spec = from
                .kind
                .output_spec(&connection.from_socket)
                .ok_or_else(|| {
                    format!(
                        "node {} ({}) has no output socket {:?}",
                        from.id.0,
                        from.kind.label(),
                        connection.from_socket
                    )
                })?;
            let to_spec = to.kind.input_spec(&connection.to_socket).ok_or_else(|| {
                format!(
                    "node {} ({}) has no input socket {:?}",
                    to.id.0,
                    to.kind.label(),
                    connection.to_socket
                )
            })?;
            if from_spec.socket_type != to_spec.socket_type {
                return Err(format!(
                    "cannot wire {} output {:?} of node {} into {} input {:?} \
                     of node {}",
                    from_spec.socket_type.label(),
                    connection.from_socket,
                    from.id.0,
                    to_spec.socket_type.label(),
                    connection.to_socket,
                    to.id.0
                ));
            }
            if !fed_inputs.insert((connection.to_node, connection.to_socket.as_str())) {
                return Err(format!(
                    "node {} input {:?} already has a connection",
                    connection.to_node.0, connection.to_socket
                ));
            }
        }
        self.check_acyclic()
    }

    /// Depth-first cycle check over the wire direction
    /// (source node -> fed node). At most
    /// [`MAX_GEOMETRY_NODES`] deep, so plain recursion is
    /// bounded.
    fn check_acyclic(&self) -> Result<(), String> {
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            Visiting,
            Done,
        }
        fn visit(
            graph: &GeometryNodeGraph,
            id: GeometryNodeId,
            marks: &mut HashMap<GeometryNodeId, Mark>,
        ) -> Result<(), String> {
            match marks.get(&id) {
                Some(Mark::Done) => return Ok(()),
                Some(Mark::Visiting) => {
                    return Err(format!("geometry graph has a cycle through node {}", id.0));
                }
                None => {}
            }
            marks.insert(id, Mark::Visiting);
            for connection in graph.connections.iter().filter(|c| c.from_node == id) {
                visit(graph, connection.to_node, marks)?;
            }
            marks.insert(id, Mark::Done);
            Ok(())
        }
        let mut marks = HashMap::new();
        for node in &self.nodes {
            visit(self, node.id, &mut marks)?;
        }
        Ok(())
    }

    /// Evaluate the graph over `input`, returning the mesh
    /// wired into `Output` (empty when unwired). The graph
    /// and the input mesh are validated first; every
    /// intermediate geometry is held to
    /// [`MAX_GEOMETRY_VERTICES`] / [`MAX_GEOMETRY_FACES`],
    /// so a runaway graph fails with a message instead of
    /// allocating past the phone budget. The input mesh is
    /// never modified.
    pub fn evaluate(&self, input: &EditMesh) -> Result<EditMesh, String> {
        self.validate()?;
        input
            .validate()
            .map_err(|error| format!("input mesh is invalid: {error}"))?;
        check_geometry_caps(input, "input mesh")?;
        let output = self
            .output_node()
            .ok_or_else(|| "geometry graph has no output".to_string())?;
        let mut evaluator = Evaluator {
            graph: self,
            input,
            memo: HashMap::new(),
            visiting: Vec::new(),
        };
        match evaluator.input_value(output, "geometry")? {
            Some(Value::Geometry(mesh)) => Ok(mesh),
            // Unwired output, or a value validation already
            // proved cannot arrive here.
            _ => Ok(EditMesh::default()),
        }
    }
}

/// A value on a wire during evaluation.
#[derive(Clone, Debug)]
enum Value {
    Geometry(EditMesh),
    Points(Vec<ScatterPoint>),
    Instances(InstanceSet),
}

struct Evaluator<'a> {
    graph: &'a GeometryNodeGraph,
    input: &'a EditMesh,
    /// Memoized node outputs: a shared source (input feeding
    /// both scatter and instance) evaluates once. Values are
    /// cloned on read; caps bound the copy cost.
    memo: HashMap<GeometryNodeId, Value>,
    /// Nodes on the current recursion path. Validation
    /// already rejects cycles; this is the belt to that
    /// suspenders so evaluation can never recurse forever.
    visiting: Vec<GeometryNodeId>,
}

impl Evaluator<'_> {
    /// The value wired into one input socket, or `None`
    /// when unwired (callers apply the documented empty
    /// defaults).
    fn input_value(&mut self, node: &GeometryNode, socket: &str) -> Result<Option<Value>, String> {
        match self.graph.connection_to(node.id, socket) {
            Some(connection) => {
                let source = self
                    .graph
                    .node(connection.from_node)
                    .ok_or_else(|| format!("missing node {}", connection.from_node.0))?;
                Ok(Some(self.node_value(source)?))
            }
            None => Ok(None),
        }
    }

    fn input_geometry(&mut self, node: &GeometryNode, socket: &str) -> Result<EditMesh, String> {
        match self.input_value(node, socket)? {
            Some(Value::Geometry(mesh)) => Ok(mesh),
            Some(_) => Err(format!(
                "node {} input {socket:?} is not geometry",
                node.id.0
            )),
            None => Ok(EditMesh::default()),
        }
    }

    fn input_points(
        &mut self,
        node: &GeometryNode,
        socket: &str,
    ) -> Result<Vec<ScatterPoint>, String> {
        match self.input_value(node, socket)? {
            Some(Value::Points(points)) => Ok(points),
            Some(_) => Err(format!("node {} input {socket:?} is not points", node.id.0)),
            None => Ok(Vec::new()),
        }
    }

    fn input_instances(
        &mut self,
        node: &GeometryNode,
        socket: &str,
    ) -> Result<InstanceSet, String> {
        match self.input_value(node, socket)? {
            Some(Value::Instances(set)) => Ok(set),
            Some(_) => Err(format!(
                "node {} input {socket:?} is not instances",
                node.id.0
            )),
            None => Ok(InstanceSet::default()),
        }
    }

    fn node_value(&mut self, node: &GeometryNode) -> Result<Value, String> {
        if let Some(value) = self.memo.get(&node.id) {
            return Ok(value.clone());
        }
        if self.visiting.contains(&node.id) {
            return Err(format!(
                "geometry graph has a cycle through node {}",
                node.id.0
            ));
        }
        self.visiting.push(node.id);
        let value = self.evaluate_node(node);
        self.visiting.pop();
        let value = value?;
        self.memo.insert(node.id, value.clone());
        Ok(value)
    }

    fn evaluate_node(&mut self, node: &GeometryNode) -> Result<Value, String> {
        let value = match node.kind {
            GeometryNodeKind::Input => Value::Geometry(self.input.clone()),
            GeometryNodeKind::ScatterSurface { count, seed, scale } => {
                let mesh = self.input_geometry(node, "geometry")?;
                Value::Points(scatter_surface(&mesh, count, seed, scale)?)
            }
            GeometryNodeKind::InstanceOnPoints => {
                let points = self.input_points(node, "points")?;
                // Unwired instance input means "instance the
                // graph input" (module docs).
                let source = match self.input_value(node, "instance")? {
                    Some(Value::Geometry(mesh)) => mesh,
                    Some(_) => {
                        return Err(format!(
                            "node {} input \"instance\" is not geometry",
                            node.id.0
                        ))
                    }
                    None => self.input.clone(),
                };
                if points.len() > MAX_INSTANCES {
                    return Err(format!(
                        "{} points is over the {MAX_INSTANCES} instance cap",
                        points.len()
                    ));
                }
                let transforms = points
                    .iter()
                    .map(|point| InstanceTransform {
                        position: point.position,
                        rotation: point.rotation,
                        scale: [point.scale; 3],
                    })
                    .collect();
                Value::Instances(InstanceSet { source, transforms })
            }
            GeometryNodeKind::ArrayTransform {
                count,
                offset,
                rotation_deg,
                scale,
            } => {
                let source = self.input_geometry(node, "geometry")?;
                let mut transforms = Vec::with_capacity(count as usize);
                for i in 0..count {
                    let step = i as f32;
                    let transform = InstanceTransform::from_euler_deg(
                        [offset[0] * step, offset[1] * step, offset[2] * step],
                        [
                            rotation_deg[0] * step,
                            rotation_deg[1] * step,
                            rotation_deg[2] * step,
                        ],
                        [
                            scale[0].powi(i as i32),
                            scale[1].powi(i as i32),
                            scale[2].powi(i as i32),
                        ],
                    );
                    check_transform_finite(&transform)
                        .map_err(|error| format!("node {} array copy {i}: {error}", node.id.0))?;
                    transforms.push(transform);
                }
                Value::Instances(InstanceSet { source, transforms })
            }
            GeometryNodeKind::Randomize {
                seed,
                position_jitter,
                rotation_jitter_deg,
                scale_min,
                scale_max,
            } => {
                let mut set = self.input_instances(node, "instances")?;
                for (index, transform) in set.transforms.iter_mut().enumerate() {
                    // Per-instance stream: stable when the
                    // instance count changes.
                    let mut rng = DeterministicRng::new(
                        seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    );
                    for component in &mut transform.position {
                        *component += rng.range_f32(-position_jitter, position_jitter);
                    }
                    let jitter = euler_deg_quat(Vec3::new(
                        rng.range_f32(-rotation_jitter_deg, rotation_jitter_deg),
                        rng.range_f32(-rotation_jitter_deg, rotation_jitter_deg),
                        rng.range_f32(-rotation_jitter_deg, rotation_jitter_deg),
                    ));
                    let rotation = Quat::from_array(transform.rotation);
                    let rotation = if rotation.is_finite() && rotation.length_squared() > 0.0 {
                        rotation.normalize() * jitter
                    } else {
                        jitter
                    };
                    transform.rotation = rotation.to_array();
                    let factor = rng.range_f32(scale_min, scale_max);
                    for component in &mut transform.scale {
                        *component *= factor;
                    }
                    check_transform_finite(transform)
                        .map_err(|error| format!("node {} instance {index}: {error}", node.id.0))?;
                }
                Value::Instances(set)
            }
            GeometryNodeKind::Join => {
                let a = self.input_geometry(node, "a")?;
                let b = self.input_geometry(node, "b")?;
                Value::Geometry(join_geometry(&a, &b)?)
            }
            GeometryNodeKind::Realize => {
                let set = self.input_instances(node, "instances")?;
                Value::Geometry(realize_instances(&set)?)
            }
            // The output node produces no wire value;
            // `evaluate` reads its input directly.
            GeometryNodeKind::Output => Value::Geometry(EditMesh::default()),
        };
        if let Value::Geometry(mesh) = &value {
            check_geometry_caps(mesh, &format!("node {} ({})", node.id.0, node.kind.label()))?;
        }
        Ok(value)
    }
}

fn check_geometry_caps(mesh: &EditMesh, what: &str) -> Result<(), String> {
    if mesh.vertices.len() > MAX_GEOMETRY_VERTICES {
        return Err(format!(
            "{what} has {} vertices, over the {MAX_GEOMETRY_VERTICES} cap",
            mesh.vertices.len()
        ));
    }
    if mesh.faces.len() > MAX_GEOMETRY_FACES {
        return Err(format!(
            "{what} has {} faces, over the {MAX_GEOMETRY_FACES} cap",
            mesh.faces.len()
        ));
    }
    Ok(())
}

fn check_transform_finite(transform: &InstanceTransform) -> Result<(), String> {
    let finite = transform.position.iter().all(|v| v.is_finite())
        && transform.rotation.iter().all(|v| v.is_finite())
        && transform.scale.iter().all(|v| v.is_finite());
    if finite {
        Ok(())
    } else {
        Err("transform is not finite (scale or offset overflowed)".to_string())
    }
}

/// Checked `count * per` against a cap, with a message
/// naming both numbers. The multiplication is checked so a
/// hostile count cannot wrap past the cap.
fn checked_total(count: usize, per: usize, cap: usize, what: &str) -> Result<usize, String> {
    let total = count
        .checked_mul(per)
        .ok_or_else(|| format!("{what} count overflows"))?;
    if total > cap {
        return Err(format!("{what} would make {total}, over the {cap} cap"));
    }
    Ok(total)
}

/// Scatter `count` points over `mesh`'s surface,
/// area-weighted over fan triangles, deterministic in
/// `seed`. Each point is oriented with local +Z along its
/// face normal and carries the uniform `scale`. A mesh with
/// no surface area (empty, or all faces degenerate) returns
/// zero points. This is the `ScatterSurface` node's core,
/// exposed for previews and tests.
pub fn scatter_surface(
    mesh: &EditMesh,
    count: u32,
    seed: u64,
    scale: f32,
) -> Result<Vec<ScatterPoint>, String> {
    if count as usize > MAX_SCATTER_POINTS {
        return Err(format!(
            "scatter count {count} is over the {MAX_SCATTER_POINTS} point cap"
        ));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err("scatter scale must be above 0".to_string());
    }
    mesh.validate()
        .map_err(|error| format!("scatter mesh is invalid: {error}"))?;
    if count == 0 {
        return Ok(Vec::new());
    }
    // Fan triangles with cumulative area (f64: a 200k-face
    // mesh's total area loses the small faces in f32).
    let mut triangles: Vec<(usize, [u32; 3], f64)> = Vec::new();
    let mut total_area = 0.0f64;
    for (face_index, face) in mesh.faces.iter().enumerate() {
        for i in 1..face.len() - 1 {
            let tri = [face[0], face[i], face[i + 1]];
            let a = mesh.vertices[tri[0] as usize];
            let b = mesh.vertices[tri[1] as usize];
            let c = mesh.vertices[tri[2] as usize];
            let area = (b - a).cross(c - a).length() as f64 * 0.5;
            if area > 0.0 {
                total_area += area;
                triangles.push((face_index, tri, total_area));
            }
        }
    }
    if total_area <= 0.0 || triangles.is_empty() {
        return Ok(Vec::new());
    }
    let mut rng = DeterministicRng::new(seed);
    let mut points = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let pick = rng.next_f64() * total_area;
        // First triangle whose cumulative area passes the
        // pick; area weighting falls out of the intervals.
        let index = triangles
            .partition_point(|&(_, _, cumulative)| cumulative <= pick)
            .min(triangles.len() - 1);
        let (face_index, tri, _) = triangles[index];
        let a = mesh.vertices[tri[0] as usize];
        let b = mesh.vertices[tri[1] as usize];
        let c = mesh.vertices[tri[2] as usize];
        // Barycentric sample, sqrt-corrected so points do
        // not bunch at corner a.
        let r1 = rng.next_f32();
        let r2 = rng.next_f32();
        let sqrt_r1 = r1.sqrt();
        let position = a * (1.0 - sqrt_r1) + b * (sqrt_r1 * (1.0 - r2)) + c * (sqrt_r1 * r2);
        let normal = mesh.face_normal(face_index);
        let rotation = if normal.length_squared() > 0.0 {
            Quat::from_rotation_arc(Vec3::Z, normal)
        } else {
            Quat::IDENTITY
        };
        points.push(ScatterPoint {
            position: position.to_array(),
            normal: normal.to_array(),
            rotation: rotation.to_array(),
            scale,
        });
    }
    Ok(points)
}

/// Concatenate two meshes into one: `b`'s vertices appended
/// after `a`'s, face indices offset, material slots carried
/// (materialized when either side records them). This is
/// the `Join` node's core.
pub fn join_geometry(a: &EditMesh, b: &EditMesh) -> Result<EditMesh, String> {
    a.validate()
        .map_err(|error| format!("join input a is invalid: {error}"))?;
    b.validate()
        .map_err(|error| format!("join input b is invalid: {error}"))?;
    let vertices = a
        .vertices
        .len()
        .checked_add(b.vertices.len())
        .ok_or_else(|| "join vertex count overflows".to_string())?;
    if vertices > MAX_GEOMETRY_VERTICES {
        return Err(format!(
            "join would make {vertices} vertices, over the \
             {MAX_GEOMETRY_VERTICES} cap"
        ));
    }
    let faces = a
        .faces
        .len()
        .checked_add(b.faces.len())
        .ok_or_else(|| "join face count overflows".to_string())?;
    if faces > MAX_GEOMETRY_FACES {
        return Err(format!(
            "join would make {faces} faces, over the {MAX_GEOMETRY_FACES} cap"
        ));
    }
    let offset = a.vertices.len() as u32;
    let mut out = EditMesh {
        vertices: a.vertices.clone(),
        faces: a.faces.clone(),
        face_materials: Vec::new(),
        vertex_colors: Vec::new(),
        uv_corners: Vec::new(),
    };
    out.vertices.extend_from_slice(&b.vertices);
    out.faces.extend(
        b.faces
            .iter()
            .map(|face| face.iter().map(|index| index + offset).collect()),
    );
    if !a.face_materials.is_empty() || !b.face_materials.is_empty() {
        out.face_materials = (0..a.faces.len())
            .map(|face| a.face_material(face))
            .chain((0..b.faces.len()).map(|face| b.face_material(face)))
            .collect();
        out.normalize_face_materials();
    }
    if !a.vertex_colors.is_empty() || !b.vertex_colors.is_empty() {
        out.vertex_colors = (0..a.vertices.len())
            .map(|v| a.vertex_color(v))
            .chain((0..b.vertices.len()).map(|v| b.vertex_color(v)))
            .collect();
    }
    if !a.uv_corners.is_empty() && !b.uv_corners.is_empty() {
        out.uv_corners = a
            .uv_corners
            .iter()
            .cloned()
            .chain(b.uv_corners.iter().cloned())
            .collect();
    }
    Ok(out)
}

/// Bake an [`InstanceSet`] into real geometry: one
/// transformed copy of the source per transform, material
/// slots carried, face winding flipped when a transform's
/// determinant is negative (mirrored copies keep outward
/// normals). Instance, vertex and face totals are checked
/// against the caps before allocating. This is the
/// `Realize` node's core.
pub fn realize_instances(set: &InstanceSet) -> Result<EditMesh, String> {
    if set.transforms.len() > MAX_INSTANCES {
        return Err(format!(
            "{} instances is over the {MAX_INSTANCES} instance cap",
            set.transforms.len()
        ));
    }
    set.source
        .validate()
        .map_err(|error| format!("instance source is invalid: {error}"))?;
    let vertex_total = checked_total(
        set.transforms.len(),
        set.source.vertices.len(),
        MAX_GEOMETRY_VERTICES,
        "realizing instances (vertices)",
    )?;
    let face_total = checked_total(
        set.transforms.len(),
        set.source.faces.len(),
        MAX_GEOMETRY_FACES,
        "realizing instances (faces)",
    )?;
    let mut out = EditMesh {
        vertices: Vec::with_capacity(vertex_total),
        faces: Vec::with_capacity(face_total),
        face_materials: Vec::new(),
        vertex_colors: Vec::new(),
        uv_corners: Vec::new(),
    };
    let materialized = !set.source.face_materials.is_empty();
    if materialized {
        out.face_materials = Vec::with_capacity(face_total);
    }
    for (index, transform) in set.transforms.iter().enumerate() {
        check_transform_finite(transform).map_err(|error| format!("instance {index}: {error}"))?;
        let quat = Quat::from_array(transform.rotation);
        if quat.length_squared() <= 0.0 {
            return Err(format!("instance {index} has a zero rotation"));
        }
        let matrix = transform.matrix();
        let flip = matrix.determinant() < 0.0;
        let base = out.vertices.len() as u32;
        for vertex in &set.source.vertices {
            let placed = matrix.transform_point3(*vertex);
            if !placed.is_finite() {
                return Err(format!(
                    "instance {index} places a vertex at a non-finite position"
                ));
            }
            out.vertices.push(placed);
        }
        for (face_index, face) in set.source.faces.iter().enumerate() {
            let mut placed: Vec<u32> = face.iter().map(|vertex| vertex + base).collect();
            if flip {
                placed.reverse();
            }
            out.faces.push(placed);
            if materialized {
                out.face_materials
                    .push(set.source.face_material(face_index));
            }
            if !set.source.uv_corners.is_empty() {
                let mut corners = set.source.uv_corners[face_index].clone();
                if flip {
                    corners.reverse();
                }
                out.uv_corners.push(corners);
            }
        }
        if !set.source.vertex_colors.is_empty() {
            out.vertex_colors
                .extend_from_slice(&set.source.vertex_colors);
        }
    }
    out.normalize_face_materials();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::PrimitiveKind;

    fn cube() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Cube)
    }

    fn plane() -> EditMesh {
        EditMesh::from_primitive(PrimitiveKind::Plane)
    }

    /// Input -> Scatter -> InstanceOnPoints (instance
    /// unwired) -> Realize -> Output.
    fn scatter_graph(count: u32, seed: u64) -> GeometryNodeGraph {
        let mut graph = GeometryNodeGraph::new();
        graph.connections.clear();
        let scatter = graph
            .add_node(
                GeometryNodeKind::ScatterSurface {
                    count,
                    seed,
                    scale: 0.25,
                },
                [160.0, 0.0],
            )
            .unwrap();
        let instance = graph
            .add_node(GeometryNodeKind::InstanceOnPoints, [320.0, 0.0])
            .unwrap();
        let realize = graph
            .add_node(GeometryNodeKind::Realize, [480.0, 0.0])
            .unwrap();
        let input = GeometryNodeId(1);
        let output = GeometryNodeId(2);
        graph
            .add_connection(input, "geometry", scatter, "geometry")
            .unwrap();
        graph
            .add_connection(scatter, "points", instance, "points")
            .unwrap();
        graph
            .add_connection(instance, "instances", realize, "instances")
            .unwrap();
        graph
            .add_connection(realize, "geometry", output, "geometry")
            .unwrap();
        graph
    }

    #[test]
    fn default_graph_passes_input_through() {
        let graph = GeometryNodeGraph::new();
        graph.validate().unwrap();
        assert_eq!(graph.evaluate(&cube()).unwrap(), cube());
    }

    #[test]
    fn scatter_count_and_determinism() {
        let points = scatter_surface(&plane(), 50, 7, 1.0).unwrap();
        assert_eq!(points.len(), 50);
        // On the plane (z = 0, normal +Z), inside its bounds.
        for point in &points {
            assert!(point.position[2].abs() < 1e-6);
            assert!(point.position[0].abs() <= 1.0);
            assert!(point.position[1].abs() <= 1.0);
            assert_eq!(point.normal, [0.0, 0.0, 1.0]);
        }
        // Same seed, same points; different seed, different.
        assert_eq!(points, scatter_surface(&plane(), 50, 7, 1.0).unwrap());
        assert_ne!(points, scatter_surface(&plane(), 50, 8, 1.0).unwrap());
        // Through the graph: 12 instances of the 8-vertex
        // cube, realized.
        let graph = scatter_graph(12, 3);
        let mesh = graph.evaluate(&cube()).unwrap();
        assert_eq!(mesh.vertices.len(), 12 * 8);
        assert_eq!(mesh.faces.len(), 12 * 6);
        mesh.validate().unwrap();
        assert_eq!(mesh, graph.evaluate(&cube()).unwrap());
    }

    #[test]
    fn scatter_of_empty_or_degenerate_mesh_is_empty() {
        assert!(scatter_surface(&EditMesh::default(), 10, 1, 1.0)
            .unwrap()
            .is_empty());
        let flat = EditMesh::new(
            vec![Vec3::ZERO, Vec3::X, Vec3::X * 2.0],
            vec![vec![0, 1, 2]],
        );
        assert!(scatter_surface(&flat, 10, 1, 1.0).unwrap().is_empty());
    }

    #[test]
    fn array_transform_copies_step_and_scale() {
        let mut graph = GeometryNodeGraph::new();
        graph.connections.clear();
        let array = graph
            .add_node(
                GeometryNodeKind::ArrayTransform {
                    count: 3,
                    offset: [3.0, 0.0, 0.0],
                    rotation_deg: [0.0, 0.0, 0.0],
                    scale: [1.0, 1.0, 1.0],
                },
                [160.0, 0.0],
            )
            .unwrap();
        let realize = graph
            .add_node(GeometryNodeKind::Realize, [320.0, 0.0])
            .unwrap();
        graph
            .add_connection(GeometryNodeId(1), "geometry", array, "geometry")
            .unwrap();
        graph
            .add_connection(array, "instances", realize, "instances")
            .unwrap();
        graph
            .add_connection(realize, "geometry", GeometryNodeId(2), "geometry")
            .unwrap();
        let mesh = graph.evaluate(&cube()).unwrap();
        assert_eq!(mesh.vertices.len(), 3 * 8);
        let (min, max) = mesh.bounds().unwrap();
        // Original at x -1..1, copies shifted by 3 and 6.
        assert_eq!(min.x, -1.0);
        assert_eq!(max.x, 7.0);
    }

    #[test]
    fn join_concatenates_and_carries_materials() {
        let mut a = cube();
        a.assign_face_material(&[0], 2).unwrap();
        let joined = join_geometry(&a, &plane()).unwrap();
        assert_eq!(joined.vertices.len(), 8 + 4);
        assert_eq!(joined.faces.len(), 6 + 1);
        assert_eq!(joined.face_material(0), 2);
        assert_eq!(joined.face_material(6), 0);
        joined.validate().unwrap();

        // Through the graph: Join(Input, Array->Realize).
        let mut graph = GeometryNodeGraph::new();
        graph.connections.clear();
        let array = graph
            .add_node(
                GeometryNodeKind::ArrayTransform {
                    count: 2,
                    offset: [0.0, 4.0, 0.0],
                    rotation_deg: [0.0; 3],
                    scale: [1.0; 3],
                },
                [160.0, 80.0],
            )
            .unwrap();
        let realize = graph
            .add_node(GeometryNodeKind::Realize, [320.0, 80.0])
            .unwrap();
        let join = graph
            .add_node(GeometryNodeKind::Join, [480.0, 0.0])
            .unwrap();
        graph
            .add_connection(GeometryNodeId(1), "geometry", array, "geometry")
            .unwrap();
        graph
            .add_connection(array, "instances", realize, "instances")
            .unwrap();
        graph
            .add_connection(GeometryNodeId(1), "geometry", join, "a")
            .unwrap();
        graph
            .add_connection(realize, "geometry", join, "b")
            .unwrap();
        graph
            .add_connection(join, "geometry", GeometryNodeId(2), "geometry")
            .unwrap();
        let mesh = graph.evaluate(&cube()).unwrap();
        assert_eq!(mesh.vertices.len(), 8 + 2 * 8);
    }

    #[test]
    fn randomize_is_deterministic_and_bounded() {
        let build = |seed: u64| {
            let mut graph = scatter_graph(20, 5);
            // Splice Randomize between InstanceOnPoints and
            // Realize by rewiring the instances connection.
            let randomize = graph
                .add_node(
                    GeometryNodeKind::Randomize {
                        seed,
                        position_jitter: 0.1,
                        rotation_jitter_deg: 30.0,
                        scale_min: 0.8,
                        scale_max: 1.2,
                    },
                    [400.0, 80.0],
                )
                .unwrap();
            let realize = graph
                .nodes
                .iter()
                .find(|node| matches!(node.kind, GeometryNodeKind::Realize))
                .unwrap()
                .id;
            let instance = graph
                .nodes
                .iter()
                .find(|node| matches!(node.kind, GeometryNodeKind::InstanceOnPoints))
                .unwrap()
                .id;
            graph
                .connections
                .retain(|c| !(c.from_node == instance && c.to_node == realize));
            graph
                .add_connection(instance, "instances", randomize, "instances")
                .unwrap();
            graph
                .add_connection(randomize, "instances", realize, "instances")
                .unwrap();
            graph
        };
        let plain = scatter_graph(20, 5).evaluate(&cube()).unwrap();
        let jittered = build(9).evaluate(&cube()).unwrap();
        assert_eq!(jittered.vertices.len(), plain.vertices.len());
        assert_ne!(jittered.vertices, plain.vertices);
        assert_eq!(jittered, build(9).evaluate(&cube()).unwrap());
        assert_ne!(
            jittered.vertices,
            build(10).evaluate(&cube()).unwrap().vertices
        );
    }

    #[test]
    fn caps_are_checked_before_allocating() {
        // Scatter count past the cap is a parameter error.
        let kind = GeometryNodeKind::ScatterSurface {
            count: MAX_SCATTER_POINTS as u32 + 1,
            seed: 0,
            scale: 1.0,
        };
        assert!(kind.validate_params().is_err());
        assert!(scatter_surface(&cube(), MAX_SCATTER_POINTS as u32 + 1, 0, 1.0).is_err());
        // Instance count past the cap.
        let set = InstanceSet {
            source: cube(),
            transforms: vec![InstanceTransform::IDENTITY; MAX_INSTANCES + 1],
        };
        assert!(realize_instances(&set).is_err());
        // Vertex total past the cap with instances in range:
        // 300 copies of a 1,000-vertex source.
        let big = EditMesh::new(vec![Vec3::ZERO; 1_000], Vec::new());
        let set = InstanceSet {
            source: big,
            transforms: vec![InstanceTransform::IDENTITY; 300],
        };
        let error = realize_instances(&set).unwrap_err();
        assert!(error.contains("cap"), "{error}");
        // Join past the vertex cap.
        let half = EditMesh::new(vec![Vec3::ZERO; MAX_GEOMETRY_VERTICES / 2 + 1], Vec::new());
        assert!(join_geometry(&half, &half).is_err());
    }

    #[test]
    fn validation_rejects_cycles_types_and_second_output() {
        // Type mismatch: points into a geometry input.
        let mut graph = GeometryNodeGraph::new();
        let scatter = graph
            .add_node(
                GeometryNodeKind::ScatterSurface {
                    count: 1,
                    seed: 0,
                    scale: 1.0,
                },
                [160.0, 0.0],
            )
            .unwrap();
        let error = graph
            .add_connection(scatter, "points", GeometryNodeId(2), "geometry")
            .unwrap_err();
        assert!(error.contains("Points"), "{error}");
        // The rejected wire was rolled back.
        graph.validate().unwrap();

        // Cycle: two joins feeding each other.
        let mut graph = GeometryNodeGraph::new();
        graph.connections.clear();
        let a = graph
            .add_node(GeometryNodeKind::Join, [160.0, 0.0])
            .unwrap();
        let b = graph
            .add_node(GeometryNodeKind::Join, [320.0, 0.0])
            .unwrap();
        graph.add_connection(a, "geometry", b, "a").unwrap();
        let error = graph.add_connection(b, "geometry", a, "a").unwrap_err();
        assert!(error.contains("cycle"), "{error}");
        graph.validate().unwrap();

        // Second output / input refused at add time.
        let mut graph = GeometryNodeGraph::new();
        assert!(graph
            .add_node(GeometryNodeKind::Output, [0.0, 0.0])
            .is_err());
        assert!(graph.add_node(GeometryNodeKind::Input, [0.0, 0.0]).is_err());
        // Output cannot be removed; other nodes can.
        assert!(graph.remove_node(GeometryNodeId(2)).is_err());
        graph.remove_node(GeometryNodeId(1)).unwrap();
        assert!(graph.connections.is_empty());
        // Unwired output evaluates empty, not an error.
        assert_eq!(graph.evaluate(&cube()).unwrap(), EditMesh::default());
    }

    #[test]
    fn mirrored_instance_keeps_outward_winding() {
        let set = InstanceSet {
            source: cube(),
            transforms: vec![InstanceTransform::from_euler_deg(
                [0.0; 3],
                [0.0; 3],
                [-1.0, 1.0, 1.0],
            )],
        };
        let mesh = realize_instances(&set).unwrap();
        assert!(mesh.is_closed_manifold());
        // Face normals still point away from the center.
        for face in 0..mesh.faces.len() {
            let normal = mesh.face_normal(face);
            let centroid = mesh.face_centroid(face);
            assert!(normal.dot(centroid) > 0.0, "face {face}");
        }
    }

    #[test]
    fn graph_round_trips_through_json() {
        let graph = scatter_graph(4, 42);
        let text = serde_json::to_string(&graph).unwrap();
        let back: GeometryNodeGraph = serde_json::from_str(&text).unwrap();
        assert_eq!(graph, back);
        back.validate().unwrap();
    }

    #[test]
    fn rng_stream_is_stable() {
        let mut rng = DeterministicRng::new(0);
        // SplitMix64 reference outputs for seed 0; if these
        // change, every saved scatter reshuffles.
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        let mut rng = DeterministicRng::new(123);
        for _ in 0..100 {
            let value = rng.next_f32();
            assert!((0.0..1.0).contains(&value));
        }
    }
}
