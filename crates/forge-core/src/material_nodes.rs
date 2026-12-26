//! Material node graph (Phase 6 core): a small shader-node
//! system over the Phase 3 [`Material`] parameters.
//!
//! A graph is plain data — nodes on a canvas plus connections
//! between named sockets — with exactly one [`NodeKind::Output`]
//! node. The output is "Principled-lite": base color, metallic,
//! roughness, emissive, alpha and a bump *height* value. Bump
//! is a height, not a normal: the renderer perturbs the shading
//! normal from its screen-space gradient, so this module never
//! needs tangent frames.
//!
//! The same graph evaluates two ways that are kept in lockstep:
//!
//! - [`NodeGraph::evaluate_cpu`] for previews, tests and any
//!   place that needs one sample without a GPU.
//! - [`NodeGraph::to_wgsl`] generating one self-contained WGSL
//!   function the renderer splices into its material shader.
//!
//! Socket types are [`SocketType::Color`] (RGBA) and
//! [`SocketType::Value`] (one float). The two convert freely:
//! a value wired into a color socket broadcasts to gray
//! (`vec4(v, v, v, 1)`), and a color wired into a value socket
//! contributes its Rec. 709 luminance
//! (`0.2126 r + 0.7152 g + 0.0722 b`, alpha ignored). There is
//! therefore no color/value pairing to reject; validation
//! rejects connections that name a socket which does not exist
//! on that side of the node (an output used as an input, say),
//! a second wire into one input, cycles, and out-of-range
//! parameters.
//!
//! [`NodeKind::ImageTexture`] reads the material's existing
//! texture. The CPU evaluator cannot sample it (it has no
//! texture handle), so it returns white with alpha 1 — a
//! documented placeholder. The generated WGSL takes the
//! renderer's already-sampled `tex_color`, so the GPU path
//! shows the real texture.
//!
//! Colors are linear, like [`Material`]. Node names and canvas
//! positions are editor data only: they never reach the WGSL
//! (variables are named from numeric node IDs and the fixed
//! socket names in this file), so a hostile or odd name cannot
//! inject shader code.

use std::collections::{HashMap, HashSet};

use crate::material::Material;

/// Node cap. 64 nodes is far past a hand-built phone material
/// and bounds validation, CPU evaluation and WGSL size.
pub const MAX_NODES: usize = 64;
/// Connection cap, same reasoning as [`MAX_NODES`].
pub const MAX_CONNECTIONS: usize = 128;
/// Longest node name kept. Names are editor labels; the cap
/// keeps a damaged project file from carrying megabytes of
/// label text.
const MAX_NAME_CHARS: usize = 128;
/// Parameter magnitude cap. Colors may exceed 1 (emissive
/// strength is baked into the default graph), but nothing in a
/// material needs a million; the cap keeps CPU and WGSL math
/// finite through long multiply chains.
const MAX_PARAM_MAGNITUDE: f32 = 1_000.0;
/// Socket values are clamped to this magnitude during
/// evaluation (both paths), so a multiply chain saturates
/// instead of producing infinities.
const MAX_SOCKET_MAGNITUDE: f32 = 1_000_000.0;

/// Stable handle to a node in one graph. IDs are never reused
/// within a graph, like material and object IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// What flows through a socket. See the module docs for the
/// color/value conversions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SocketType {
    Color,
    Value,
}

impl SocketType {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Color => "Color",
            Self::Value => "Value",
        }
    }
}

/// The unconnected value of a socket: what an input reads when
/// nothing is wired into it, and the editor's starting value
/// when a wire is removed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SocketDefault {
    Color([f32; 4]),
    Value(f32),
}

impl SocketDefault {
    /// This default read as a color (value broadcasts to gray).
    pub fn as_color(&self) -> [f32; 4] {
        match *self {
            Self::Color(rgba) => rgba,
            Self::Value(v) => [v, v, v, 1.0],
        }
    }

    /// This default read as a value (color gives luminance).
    pub fn as_value(&self) -> f32 {
        match *self {
            Self::Color(rgba) => luminance(rgba),
            Self::Value(v) => v,
        }
    }
}

/// One socket of a node kind: its fixed name, type and
/// unconnected default. Names come from this file only, which
/// is what makes them safe to embed in generated WGSL.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocketSpec {
    pub name: &'static str,
    pub socket_type: SocketType,
    pub default: SocketDefault,
}

fn color_socket(name: &'static str, default: [f32; 4]) -> SocketSpec {
    SocketSpec {
        name,
        socket_type: SocketType::Color,
        default: SocketDefault::Color(default),
    }
}

fn value_socket(name: &'static str, default: f32) -> SocketSpec {
    SocketSpec {
        name,
        socket_type: SocketType::Value,
        default: SocketDefault::Value(default),
    }
}

/// Operation of a [`NodeKind::Math`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MathOp {
    Add,
    Multiply,
}

impl MathOp {
    pub const ALL: [Self; 2] = [Self::Add, Self::Multiply];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Multiply => "Multiply",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.label() == label)
    }
}

/// What a node does, with its editor parameters.
///
/// Several parameters double as the default of a same-named
/// input socket (mix factor, noise/checker scale, bump
/// strength, fresnel power): wiring that socket overrides the
/// parameter, leaving it unwired uses the parameter. That way
/// the common case needs no extra value node, and the advanced
/// case is one wire.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeKind {
    /// The one material output. Inputs: `base_color` (color),
    /// `metallic`, `roughness`, `emissive` (color), `alpha`,
    /// `bump` (height value). Final alpha is the base color's
    /// alpha multiplied by the `alpha` input, so a color node's
    /// alpha works as expected and the alpha socket acts as a
    /// multiplier on top.
    Output,
    /// Constant color. Output: `color`.
    Color { rgba: [f32; 4] },
    /// Constant value. Output: `value`.
    Value { value: f32 },
    /// Blend input `a` toward input `b` by `factor`
    /// (clamped to 0..=1). Output: `color`.
    MixColor { factor: f32 },
    /// Deterministic value-noise fbm over UV. Inputs: `scale`.
    /// Outputs: `color` (gray) and `value`, both 0..=1.
    /// `detail` is the octave count, rounded and clamped to
    /// 1..=8 at evaluation.
    Noise { scale: f32, detail: f32 },
    /// Left-to-right ramp over `uv.x` (clamped to 0..=1).
    /// Outputs: `color` (black to white) and `value`.
    Gradient,
    /// Two-color checkerboard over UV. Input: `scale` (cells
    /// per UV unit). Outputs: `color` and `value` (0 on
    /// `color_a` cells, 1 on `color_b` cells).
    Checker {
        scale: f32,
        color_a: [f32; 4],
        color_b: [f32; 4],
    },
    /// The material's existing texture. Outputs: `color` and
    /// `alpha`. CPU evaluation returns white / 1 (see module
    /// docs); WGSL uses the renderer's sampled texture color.
    ImageTexture,
    /// Scale a height value: output `height` is input `height`
    /// times input `strength`. Wire the output into the output
    /// node's `bump` input; the renderer turns height into a
    /// normal perturbation.
    Bump { strength: f32 },
    /// `a + b` or `a * b` over value inputs `a` and `b`.
    /// Output: `value`, clamped to a large finite magnitude.
    Math { op: MathOp },
    /// View-angle falloff `(1 - view_dot)^power`, where
    /// `view_dot` is `dot(normal, view direction)` clamped to
    /// 0..=1: 0 facing the camera, 1 at grazing angles.
    /// Input: `power`. Output: `value`.
    Fresnel { power: f32 },
}

impl NodeKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Output => "Material Output",
            Self::Color { .. } => "Color",
            Self::Value { .. } => "Value",
            Self::MixColor { .. } => "Mix Color",
            Self::Noise { .. } => "Noise",
            Self::Gradient => "Gradient",
            Self::Checker { .. } => "Checker",
            Self::ImageTexture => "Image Texture",
            Self::Bump { .. } => "Bump",
            Self::Math { .. } => "Math",
            Self::Fresnel { .. } => "Fresnel",
        }
    }

    /// Input socket specs for this kind, in editor order.
    pub fn inputs(&self) -> Vec<SocketSpec> {
        socket_specs(self).0
    }

    /// Output socket specs for this kind, in editor order.
    pub fn outputs(&self) -> Vec<SocketSpec> {
        socket_specs(self).1
    }

    pub fn input_spec(&self, name: &str) -> Option<SocketSpec> {
        self.inputs().into_iter().find(|spec| spec.name == name)
    }

    pub fn output_spec(&self, name: &str) -> Option<SocketSpec> {
        self.outputs().into_iter().find(|spec| spec.name == name)
    }

    /// Parameter sanity: finite, and inside the range where
    /// evaluation stays meaningful. Called by graph validation;
    /// also useful to the editor before accepting an edit.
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
        fn color(rgba: [f32; 4], what: &str) -> Result<(), String> {
            for component in rgba {
                finite(component, what)?;
            }
            Ok(())
        }
        fn scale(value: f32, what: &str) -> Result<(), String> {
            // Zero is allowed: it freezes the pattern to one
            // cell / one noise sample instead of dividing by it.
            if value.is_finite() && (0.0..=256.0).contains(&value) {
                Ok(())
            } else {
                Err(format!("{what} scale must be between 0 and 256"))
            }
        }
        match *self {
            Self::Output | Self::Gradient | Self::ImageTexture | Self::Math { .. } => Ok(()),
            Self::Color { rgba } => color(rgba, "color"),
            Self::Value { value } => finite(value, "value"),
            Self::MixColor { factor } => finite(factor, "mix factor"),
            Self::Noise {
                scale: noise_scale,
                detail,
            } => {
                scale(noise_scale, "noise")?;
                if detail.is_finite() && (0.0..=8.0).contains(&detail) {
                    Ok(())
                } else {
                    Err("noise detail must be between 0 and 8".to_string())
                }
            }
            Self::Checker {
                scale: checker_scale,
                color_a,
                color_b,
            } => {
                scale(checker_scale, "checker")?;
                color(color_a, "checker color A")?;
                color(color_b, "checker color B")
            }
            Self::Bump { strength } => finite(strength, "bump strength"),
            Self::Fresnel { power } => {
                if power.is_finite() && (0.0..=64.0).contains(&power) {
                    Ok(())
                } else {
                    Err("fresnel power must be between 0 and 64".to_string())
                }
            }
        }
    }
}

/// Input and output socket specs for a kind. Parameter-backed
/// inputs (mix factor, scales, bump strength, fresnel power)
/// carry the parameter as their unconnected default.
pub fn socket_specs(kind: &NodeKind) -> (Vec<SocketSpec>, Vec<SocketSpec>) {
    match *kind {
        NodeKind::Output => (
            vec![
                // Defaults match Material::default_gray, so an
                // unwired output node shades like a new material.
                color_socket("base_color", [0.55, 0.57, 0.60, 1.0]),
                value_socket("metallic", 0.0),
                value_socket("roughness", 0.55),
                color_socket("emissive", [0.0, 0.0, 0.0, 1.0]),
                value_socket("alpha", 1.0),
                value_socket("bump", 0.0),
            ],
            Vec::new(),
        ),
        NodeKind::Color { .. } => (Vec::new(), vec![color_socket("color", [0.0; 4])]),
        NodeKind::Value { .. } => (Vec::new(), vec![value_socket("value", 0.0)]),
        NodeKind::MixColor { factor } => (
            vec![
                color_socket("a", [0.0, 0.0, 0.0, 1.0]),
                color_socket("b", [1.0, 1.0, 1.0, 1.0]),
                value_socket("factor", factor),
            ],
            vec![color_socket("color", [0.0; 4])],
        ),
        NodeKind::Noise { scale, .. } => (
            vec![value_socket("scale", scale)],
            vec![color_socket("color", [0.0; 4]), value_socket("value", 0.0)],
        ),
        NodeKind::Gradient => (
            Vec::new(),
            vec![color_socket("color", [0.0; 4]), value_socket("value", 0.0)],
        ),
        NodeKind::Checker { scale, .. } => (
            vec![value_socket("scale", scale)],
            vec![color_socket("color", [0.0; 4]), value_socket("value", 0.0)],
        ),
        NodeKind::ImageTexture => (
            Vec::new(),
            vec![color_socket("color", [1.0; 4]), value_socket("alpha", 1.0)],
        ),
        NodeKind::Bump { strength } => (
            vec![
                value_socket("height", 0.0),
                value_socket("strength", strength),
            ],
            vec![value_socket("height", 0.0)],
        ),
        NodeKind::Math { op } => (
            vec![
                value_socket("a", 0.0),
                // Identity element, so wiring only `a` passes
                // it through for both operations.
                value_socket(
                    "b",
                    match op {
                        MathOp::Add => 0.0,
                        MathOp::Multiply => 1.0,
                    },
                ),
            ],
            vec![value_socket("value", 0.0)],
        ),
        NodeKind::Fresnel { power } => (
            vec![value_socket("power", power)],
            vec![value_socket("value", 0.0)],
        ),
    }
}

/// Rec. 709 luminance, the color-to-value conversion.
fn luminance(rgba: [f32; 4]) -> f32 {
    0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
}

/// One node on the canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub kind: NodeKind,
    /// Canvas position in editor units. Layout only; never
    /// affects evaluation.
    pub pos: [f32; 2],
    /// Editor label. Never reaches generated WGSL.
    pub name: String,
}

impl Node {
    pub fn new(id: NodeId, kind: NodeKind, pos: [f32; 2]) -> Self {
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
/// [`socket_specs`] for the two kinds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connection {
    pub from_node: NodeId,
    pub from_socket: String,
    pub to_node: NodeId,
    pub to_socket: String,
}

impl Connection {
    pub fn new(from_node: NodeId, from_socket: &str, to_node: NodeId, to_socket: &str) -> Self {
        Self {
            from_node,
            from_socket: from_socket.to_string(),
            to_node,
            to_socket: to_socket.to_string(),
        }
    }
}

/// A material node graph. Build one with [`NodeGraph::new`]
/// (output node only), a preset, or
/// [`default_graph_for_material`]; edit through `add_node` /
/// `add_connection` / `remove_node`, which keep the graph
/// valid, or assemble the public fields directly and call
/// [`NodeGraph::validate`] (the project-load path).
#[derive(Clone, Debug, PartialEq)]
pub struct NodeGraph {
    pub nodes: Vec<Node>,
    pub connections: Vec<Connection>,
    /// Next ID handed out by `add_node`. May point at a taken
    /// ID in a hand-assembled graph; `add_node` skips taken IDs.
    pub next_id: u32,
}

impl Default for NodeGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeGraph {
    /// A graph with only the output node (unwired, so it shades
    /// like the default gray material).
    pub fn new() -> Self {
        Self {
            nodes: vec![Node::new(NodeId(1), NodeKind::Output, [320.0, 0.0])],
            connections: Vec::new(),
            next_id: 2,
        }
    }

    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|node| node.id == id)
    }

    /// The output node, if the graph has exactly one.
    pub fn output_node(&self) -> Option<&Node> {
        let mut outputs = self
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, NodeKind::Output));
        match (outputs.next(), outputs.next()) {
            (Some(only), None) => Some(only),
            _ => None,
        }
    }

    /// The wire feeding one input socket, if any.
    pub fn connection_to(&self, to_node: NodeId, to_socket: &str) -> Option<&Connection> {
        self.connections
            .iter()
            .find(|c| c.to_node == to_node && c.to_socket == to_socket)
    }

    /// Add a node at a canvas position and return its ID.
    /// Refuses past [`MAX_NODES`] and refuses a second output
    /// node, so an edited graph stays valid throughout.
    pub fn add_node(&mut self, kind: NodeKind, pos: [f32; 2]) -> Result<NodeId, String> {
        if self.nodes.len() >= MAX_NODES {
            return Err(format!("node graph is capped at {MAX_NODES} nodes"));
        }
        if matches!(kind, NodeKind::Output)
            && self
                .nodes
                .iter()
                .any(|node| matches!(node.kind, NodeKind::Output))
        {
            return Err("node graph already has a material output".to_string());
        }
        kind.validate_params()?;
        if !pos.iter().all(|v| v.is_finite()) {
            return Err("node position must be finite".to_string());
        }
        let mut candidate = self.next_id.max(1);
        while self.node(NodeId(candidate)).is_some() {
            candidate = candidate
                .checked_add(1)
                .ok_or_else(|| "node graph has no node IDs left".to_string())?;
        }
        let id = NodeId(candidate);
        self.next_id = candidate.saturating_add(1);
        self.nodes.push(Node::new(id, kind, pos));
        Ok(id)
    }

    /// Wire an output socket into an input socket. The wire is
    /// kept only if the whole graph still validates (existing
    /// sockets, one wire per input, no cycle, caps); on error
    /// the graph is unchanged.
    pub fn add_connection(
        &mut self,
        from_node: NodeId,
        from_socket: &str,
        to_node: NodeId,
        to_socket: &str,
    ) -> Result<(), String> {
        self.connections
            .push(Connection::new(from_node, from_socket, to_node, to_socket));
        if let Err(error) = self.validate() {
            self.connections.pop();
            return Err(error);
        }
        Ok(())
    }

    /// Remove a node and every wire touching it. The output
    /// node cannot be removed: a graph without one shades
    /// nothing, and the editor always shows it.
    pub fn remove_node(&mut self, id: NodeId) -> Result<(), String> {
        let node = self
            .node(id)
            .ok_or_else(|| format!("node {} does not exist", id.0))?;
        if matches!(node.kind, NodeKind::Output) {
            return Err("the material output node cannot be removed".to_string());
        }
        self.nodes.retain(|node| node.id != id);
        self.connections
            .retain(|c| c.from_node != id && c.to_node != id);
        Ok(())
    }

    /// Full graph check: caps, unique IDs, exactly one output,
    /// finite parameters and positions, wires naming real
    /// sockets on the right sides, one wire per input, and no
    /// cycles. Color/value pairings always convert (module
    /// docs), so they are never the reason a wire is refused.
    pub fn validate(&self) -> Result<(), String> {
        if self.nodes.len() > MAX_NODES {
            return Err(format!(
                "node graph has {} nodes, over the {MAX_NODES} cap",
                self.nodes.len()
            ));
        }
        if self.connections.len() > MAX_CONNECTIONS {
            return Err(format!(
                "node graph has {} connections, over the {MAX_CONNECTIONS} cap",
                self.connections.len()
            ));
        }
        let mut ids = HashSet::new();
        let mut output_count = 0;
        for node in &self.nodes {
            if !ids.insert(node.id) {
                return Err(format!("duplicate node id {}", node.id.0));
            }
            if matches!(node.kind, NodeKind::Output) {
                output_count += 1;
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
                "node graph must have exactly one material output, found {output_count}"
            ));
        }
        let mut fed_inputs: HashSet<(NodeId, &str)> = HashSet::new();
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
            if from.kind.output_spec(&connection.from_socket).is_none() {
                return Err(format!(
                    "node {} ({}) has no output socket {:?}",
                    from.id.0,
                    from.kind.label(),
                    connection.from_socket
                ));
            }
            if to.kind.input_spec(&connection.to_socket).is_none() {
                return Err(format!(
                    "node {} ({}) has no input socket {:?}",
                    to.id.0,
                    to.kind.label(),
                    connection.to_socket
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
    /// (source node -> fed node). At most [`MAX_NODES`] deep,
    /// so plain recursion is bounded.
    fn check_acyclic(&self) -> Result<(), String> {
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            Visiting,
            Done,
        }
        fn visit(
            graph: &NodeGraph,
            id: NodeId,
            marks: &mut HashMap<NodeId, Mark>,
        ) -> Result<(), String> {
            match marks.get(&id) {
                Some(Mark::Done) => return Ok(()),
                Some(Mark::Visiting) => {
                    return Err(format!("node graph has a cycle through node {}", id.0));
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
}

/// One evaluated material sample: the output node's inputs
/// after clamping to shading ranges. `emissive` may exceed 1
/// (HDR glow); `bump_height` is a height for the renderer to
/// turn into a normal perturbation, not a normal itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluatedMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha: f32,
    pub bump_height: f32,
}

/// A value on a wire during CPU evaluation.
#[derive(Clone, Copy, Debug)]
enum SocketValue {
    Color([f32; 4]),
    Value(f32),
}

impl SocketValue {
    fn as_color(&self) -> [f32; 4] {
        match *self {
            Self::Color(rgba) => rgba,
            // Value into color broadcasts to gray, opaque.
            Self::Value(v) => [v, v, v, 1.0],
        }
    }

    fn as_value(&self) -> f32 {
        match *self {
            Self::Color(rgba) => luminance(rgba),
            Self::Value(v) => v,
        }
    }
}

fn clamp_socket(value: f32) -> f32 {
    value.clamp(-MAX_SOCKET_MAGNITUDE, MAX_SOCKET_MAGNITUDE)
}

/// Integer lattice hash for value noise. The WGSL helper uses
/// the identical constants and shifts, so CPU previews and the
/// GPU shader produce the same pattern.
fn noise_hash(cell_x: i32, cell_y: i32) -> f32 {
    let mut h = (cell_x as u32)
        .wrapping_mul(374_761_393)
        .wrapping_add((cell_y as u32).wrapping_mul(668_265_263));
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Smooth value noise at one frequency, 0..1.
fn value_noise(p: [f32; 2]) -> f32 {
    let cell = [p[0].floor(), p[1].floor()];
    let frac = [p[0] - cell[0], p[1] - cell[1]];
    // Smoothstep weights so cell borders have no crease.
    let u = [
        frac[0] * frac[0] * (3.0 - 2.0 * frac[0]),
        frac[1] * frac[1] * (3.0 - 2.0 * frac[1]),
    ];
    let (cx, cy) = (cell[0] as i32, cell[1] as i32);
    let a = noise_hash(cx, cy);
    let b = noise_hash(cx.wrapping_add(1), cy);
    let c = noise_hash(cx, cy.wrapping_add(1));
    let d = noise_hash(cx.wrapping_add(1), cy.wrapping_add(1));
    let top = a + (b - a) * u[0];
    let bottom = c + (d - c) * u[0];
    top + (bottom - top) * u[1]
}

/// Fractal value noise: `detail` octaves (rounded, 1..=8),
/// amplitude halving each octave, normalized back to 0..1.
/// Deterministic: same input, same output, on CPU and GPU.
fn noise_fbm(p: [f32; 2], detail: f32) -> f32 {
    let octaves = ((detail + 0.5).floor() as i32).clamp(1, 8);
    // Clamp before the octaves double the coordinates, so the
    // lattice casts stay well inside i32 (WGSL mirrors this).
    let mut p = [
        p[0].clamp(-100_000.0, 100_000.0),
        p[1].clamp(-100_000.0, 100_000.0),
    ];
    let (mut total, mut amplitude, mut norm) = (0.0, 0.5, 0.0);
    for _ in 0..octaves {
        total += amplitude * value_noise(p);
        norm += amplitude;
        p = [p[0] * 2.0, p[1] * 2.0];
        amplitude *= 0.5;
    }
    total / norm
}

/// Checker parity: 0 on `color_a` cells, 1 on `color_b` cells.
/// Coordinates are clamped before flooring so huge scales or
/// UVs cannot overflow the cell cast (WGSL mirrors this).
fn checker_parity(uv: [f32; 2], scale: f32) -> i32 {
    let cell_x = (uv[0] * scale).clamp(-500_000.0, 500_000.0).floor() as i32;
    let cell_y = (uv[1] * scale).clamp(-500_000.0, 500_000.0).floor() as i32;
    (cell_x + cell_y).rem_euclid(2)
}

struct Evaluator<'a> {
    graph: &'a NodeGraph,
    uv: [f32; 2],
    view_dot: f32,
    /// Memoized node outputs by (node, socket name). Socket
    /// names are the `'static` spec names, never user strings.
    memo: HashMap<(NodeId, &'static str), SocketValue>,
    /// Nodes on the current recursion path. Validation already
    /// rejects cycles; this is the belt to that suspenders so
    /// evaluation can never recurse forever.
    visiting: Vec<NodeId>,
}

impl Evaluator<'_> {
    /// Read one input socket of a node: the wired source
    /// converted to the socket's type, or the socket default
    /// (the parameter, for parameter-backed inputs).
    fn input(&mut self, node: &Node, socket: &str) -> Result<SocketValue, String> {
        let spec = node
            .kind
            .input_spec(socket)
            .ok_or_else(|| format!("node {} has no input socket {socket:?}", node.id.0))?;
        let raw = match self.graph.connection_to(node.id, socket) {
            Some(connection) => {
                let source = self
                    .graph
                    .node(connection.from_node)
                    .ok_or_else(|| format!("missing node {}", connection.from_node.0))?;
                self.output(source, &connection.from_socket)?
            }
            None => match spec.default {
                SocketDefault::Color(rgba) => SocketValue::Color(rgba),
                SocketDefault::Value(v) => SocketValue::Value(v),
            },
        };
        Ok(match spec.socket_type {
            SocketType::Color => SocketValue::Color(raw.as_color()),
            SocketType::Value => SocketValue::Value(raw.as_value()),
        })
    }

    fn input_color(&mut self, node: &Node, socket: &str) -> Result<[f32; 4], String> {
        Ok(self.input(node, socket)?.as_color())
    }

    fn input_value(&mut self, node: &Node, socket: &str) -> Result<f32, String> {
        Ok(self.input(node, socket)?.as_value())
    }

    /// Evaluate one output socket of a node, memoized per node
    /// so a shared source (noise feeding mix and bump) computes
    /// once per sample.
    fn output(&mut self, node: &Node, socket: &str) -> Result<SocketValue, String> {
        let spec = node
            .kind
            .output_spec(socket)
            .ok_or_else(|| format!("node {} has no output socket {socket:?}", node.id.0))?;
        if let Some(value) = self.memo.get(&(node.id, spec.name)) {
            return Ok(*value);
        }
        if self.visiting.contains(&node.id) {
            return Err(format!("node graph has a cycle through node {}", node.id.0));
        }
        self.visiting.push(node.id);
        let outputs = self.evaluate_node(node);
        self.visiting.pop();
        let outputs = outputs?;
        for (name, value) in outputs {
            self.memo.insert((node.id, name), value);
        }
        self.memo
            .get(&(node.id, spec.name))
            .copied()
            .ok_or_else(|| format!("node {} did not produce socket {socket:?}", node.id.0))
    }

    fn evaluate_node(&mut self, node: &Node) -> Result<Vec<(&'static str, SocketValue)>, String> {
        let outputs = match node.kind {
            NodeKind::Output => Vec::new(),
            NodeKind::Color { rgba } => vec![("color", SocketValue::Color(rgba))],
            NodeKind::Value { value } => vec![("value", SocketValue::Value(value))],
            NodeKind::MixColor { .. } => {
                let a = self.input_color(node, "a")?;
                let b = self.input_color(node, "b")?;
                let factor = self.input_value(node, "factor")?.clamp(0.0, 1.0);
                let mut mixed = [0.0; 4];
                for i in 0..4 {
                    mixed[i] = a[i] + (b[i] - a[i]) * factor;
                }
                vec![("color", SocketValue::Color(mixed))]
            }
            NodeKind::Noise { detail, .. } => {
                let scale = self.input_value(node, "scale")?;
                let v = noise_fbm([self.uv[0] * scale, self.uv[1] * scale], detail);
                vec![
                    ("color", SocketValue::Color([v, v, v, 1.0])),
                    ("value", SocketValue::Value(v)),
                ]
            }
            NodeKind::Gradient => {
                let t = self.uv[0].clamp(0.0, 1.0);
                vec![
                    ("color", SocketValue::Color([t, t, t, 1.0])),
                    ("value", SocketValue::Value(t)),
                ]
            }
            NodeKind::Checker {
                color_a, color_b, ..
            } => {
                let scale = self.input_value(node, "scale")?;
                let parity = checker_parity(self.uv, scale);
                vec![
                    (
                        "color",
                        SocketValue::Color(if parity == 1 { color_b } else { color_a }),
                    ),
                    ("value", SocketValue::Value(parity as f32)),
                ]
            }
            // CPU placeholder: white, opaque. The GPU path uses
            // the renderer's sampled texture color instead.
            NodeKind::ImageTexture => vec![
                ("color", SocketValue::Color([1.0, 1.0, 1.0, 1.0])),
                ("alpha", SocketValue::Value(1.0)),
            ],
            NodeKind::Bump { .. } => {
                let height = self.input_value(node, "height")?;
                let strength = self.input_value(node, "strength")?;
                vec![(
                    "height",
                    SocketValue::Value(clamp_socket(height * strength)),
                )]
            }
            NodeKind::Math { op } => {
                let a = self.input_value(node, "a")?;
                let b = self.input_value(node, "b")?;
                let v = match op {
                    MathOp::Add => a + b,
                    MathOp::Multiply => a * b,
                };
                vec![("value", SocketValue::Value(clamp_socket(v)))]
            }
            NodeKind::Fresnel { .. } => {
                let power = self.input_value(node, "power")?.clamp(0.0, 64.0);
                let facing = 1.0 - self.view_dot.clamp(0.0, 1.0);
                vec![("value", SocketValue::Value(facing.powf(power)))]
            }
        };
        Ok(outputs)
    }
}

impl NodeGraph {
    /// Evaluate the graph for one surface sample on the CPU.
    ///
    /// `uv` is the texture coordinate (patterns tile outside
    /// 0..=1; the gradient clamps). `view_dot` is
    /// `dot(normal, view direction)`, clamped to 0..=1 for the
    /// fresnel node. The graph is validated first, so an
    /// invalid graph errors instead of shading wrong.
    pub fn evaluate_cpu(&self, uv: [f32; 2], view_dot: f32) -> Result<EvaluatedMaterial, String> {
        self.validate()?;
        if !uv.iter().all(|v| v.is_finite()) || !view_dot.is_finite() {
            return Err("uv and view_dot must be finite".to_string());
        }
        let output = self
            .output_node()
            .ok_or_else(|| "node graph has no material output".to_string())?
            .clone();
        let mut evaluator = Evaluator {
            graph: self,
            uv,
            view_dot,
            memo: HashMap::new(),
            visiting: Vec::new(),
        };
        let base = evaluator.input_color(&output, "base_color")?;
        let base_color = [
            base[0].clamp(0.0, 1.0),
            base[1].clamp(0.0, 1.0),
            base[2].clamp(0.0, 1.0),
            base[3].clamp(0.0, 1.0),
        ];
        let emissive = evaluator.input_color(&output, "emissive")?;
        Ok(EvaluatedMaterial {
            base_color,
            metallic: evaluator.input_value(&output, "metallic")?.clamp(0.0, 1.0),
            roughness: evaluator.input_value(&output, "roughness")?.clamp(0.0, 1.0),
            emissive: [
                emissive[0].max(0.0),
                emissive[1].max(0.0),
                emissive[2].max(0.0),
            ],
            // Alpha socket multiplies the base color's alpha.
            alpha: (base_color[3] * evaluator.input_value(&output, "alpha")?).clamp(0.0, 1.0),
            bump_height: evaluator.input_value(&output, "bump")?,
        })
    }
}

/// WGSL float literal for a validated finite parameter.
/// `{:?}` on f32 always yields a decimal or exponent form;
/// the guard keeps a bare integer form from ever slipping in.
fn wgsl_f32(value: f32) -> String {
    let text = format!("{value:?}");
    if text.contains('.') || text.contains('e') || text.contains("inf") || text.contains("NaN") {
        text
    } else {
        format!("{text}.0")
    }
}

fn wgsl_color(rgba: [f32; 4]) -> String {
    format!(
        "vec4<f32>({}, {}, {}, {})",
        wgsl_f32(rgba[0]),
        wgsl_f32(rgba[1]),
        wgsl_f32(rgba[2]),
        wgsl_f32(rgba[3])
    )
}

/// Variable name for one node's output socket. Built only
/// from the numeric ID and the fixed spec socket name — node
/// names and user strings never reach the shader.
fn wgsl_var(node_id: NodeId, socket: &'static str) -> String {
    format!("n{}_{}", node_id.0, socket)
}

impl NodeGraph {
    /// WGSL expression reading one input socket, converted to
    /// the socket's type, mirroring the CPU conversions.
    fn wgsl_input(&self, node: &Node, socket: &str) -> Result<String, String> {
        let spec = node
            .kind
            .input_spec(socket)
            .ok_or_else(|| format!("node {} has no input socket {socket:?}", node.id.0))?;
        let (expr, source_type) = match self.connection_to(node.id, socket) {
            Some(connection) => {
                let source = self
                    .node(connection.from_node)
                    .ok_or_else(|| format!("missing node {}", connection.from_node.0))?;
                let source_spec = source
                    .kind
                    .output_spec(&connection.from_socket)
                    .ok_or_else(|| {
                        format!(
                            "node {} has no output socket {:?}",
                            source.id.0, connection.from_socket
                        )
                    })?;
                (
                    wgsl_var(source.id, source_spec.name),
                    source_spec.socket_type,
                )
            }
            None => match spec.default {
                SocketDefault::Color(rgba) => (wgsl_color(rgba), SocketType::Color),
                SocketDefault::Value(v) => (format!("({})", wgsl_f32(v)), SocketType::Value),
            },
        };
        Ok(match (source_type, spec.socket_type) {
            (SocketType::Color, SocketType::Color) | (SocketType::Value, SocketType::Value) => expr,
            // Value broadcasts to gray, opaque.
            (SocketType::Value, SocketType::Color) => {
                format!("vec4<f32>({expr}, {expr}, {expr}, 1.0)")
            }
            // Color contributes Rec. 709 luminance.
            (SocketType::Color, SocketType::Value) => {
                format!("dot(({expr}).rgb, vec3<f32>(0.2126, 0.7152, 0.0722))")
            }
        })
    }

    /// Nodes feeding the output, in dependency (topological)
    /// order: every node appears after the nodes it reads.
    /// Nodes not wired toward the output are omitted — they
    /// cost nothing in the shader until connected.
    fn wgsl_order(&self, output: &Node) -> Result<Vec<Node>, String> {
        fn visit(
            graph: &NodeGraph,
            node: &Node,
            seen: &mut HashSet<NodeId>,
            order: &mut Vec<Node>,
        ) -> Result<(), String> {
            if !seen.insert(node.id) {
                return Ok(());
            }
            for spec in node.kind.inputs() {
                if let Some(connection) = graph.connection_to(node.id, spec.name) {
                    let source = graph
                        .node(connection.from_node)
                        .ok_or_else(|| format!("missing node {}", connection.from_node.0))?;
                    visit(graph, source, seen, order)?;
                }
            }
            if !matches!(node.kind, NodeKind::Output) {
                order.push(node.clone());
            }
            Ok(())
        }
        let mut seen = HashSet::new();
        let mut order = Vec::new();
        visit(self, output, &mut seen, &mut order)?;
        Ok(order)
    }

    /// Generate the WGSL for this graph: the `NodeMaterial`
    /// struct, prefixed noise helpers, and
    /// `ainforge_node_material(uv, view_dot, tex_color)`.
    ///
    /// `tex_color` is the renderer's sampled material texture
    /// (white when the material has none), used by image
    /// texture nodes. `bump` in the result is a height; the
    /// renderer perturbs the normal from it. The graph is
    /// validated first. Only nodes wired toward the output are
    /// emitted, in topological order, with variables named from
    /// node IDs — no user text reaches the shader.
    pub fn to_wgsl(&self) -> Result<String, String> {
        self.validate()?;
        let output = self
            .output_node()
            .ok_or_else(|| "node graph has no material output".to_string())?
            .clone();
        let mut wgsl = String::new();
        wgsl.push_str(
            "// Generated by AinForge material nodes. Do not edit by hand.\n\
             struct NodeMaterial {\n    \
                 base_color: vec4<f32>,\n    \
                 metallic: f32,\n    \
                 roughness: f32,\n    \
                 emissive: vec3<f32>,\n    \
                 alpha: f32,\n    \
                 bump: f32,\n\
             }\n\n\
             fn ainforge_node_hash(cell: vec2<i32>) -> f32 {\n    \
                 var h: u32 = bitcast<u32>(cell.x) * 374761393u\n        \
                     + bitcast<u32>(cell.y) * 668265263u;\n    \
                 h = (h ^ (h >> 13u)) * 1274126177u;\n    \
                 return f32(h >> 8u) * (1.0 / 16777216.0);\n\
             }\n\n\
             fn ainforge_node_value_noise(p: vec2<f32>) -> f32 {\n    \
                 let cell = vec2<i32>(floor(p));\n    \
                 let f = p - floor(p);\n    \
                 let u = f * f * (3.0 - 2.0 * f);\n    \
                 let a = ainforge_node_hash(cell);\n    \
                 let b = ainforge_node_hash(cell + vec2<i32>(1, 0));\n    \
                 let c = ainforge_node_hash(cell + vec2<i32>(0, 1));\n    \
                 let d = ainforge_node_hash(cell + vec2<i32>(1, 1));\n    \
                 return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);\n\
             }\n\n\
             fn ainforge_node_fbm(p_in: vec2<f32>, detail: f32) -> f32 {\n    \
                 let octaves: i32 = clamp(i32(detail + 0.5), 1, 8);\n    \
                 var p = clamp(p_in, vec2<f32>(-100000.0), vec2<f32>(100000.0));\n    \
                 var total = 0.0;\n    \
                 var amplitude = 0.5;\n    \
                 var norm = 0.0;\n    \
                 for (var i: i32 = 0; i < 8; i = i + 1) {\n        \
                     if (i >= octaves) { break; }\n        \
                     total = total + amplitude * ainforge_node_value_noise(p);\n        \
                     norm = norm + amplitude;\n        \
                     p = p * 2.0;\n        \
                     amplitude = amplitude * 0.5;\n    \
                 }\n    \
                 return total / norm;\n\
             }\n\n\
             fn ainforge_node_material(uv: vec2<f32>, view_dot: f32, tex_color: vec4<f32>) -> NodeMaterial {\n",
        );
        for node in self.wgsl_order(&output)? {
            self.wgsl_node(&mut wgsl, &node)?;
        }
        // Output assignments mirror evaluate_cpu's clamping.
        wgsl.push_str("    var result: NodeMaterial;\n");
        wgsl.push_str(&format!(
            "    result.base_color = clamp({}, vec4<f32>(0.0), vec4<f32>(1.0));\n",
            self.wgsl_input(&output, "base_color")?
        ));
        wgsl.push_str(&format!(
            "    result.metallic = clamp({}, 0.0, 1.0);\n",
            self.wgsl_input(&output, "metallic")?
        ));
        wgsl.push_str(&format!(
            "    result.roughness = clamp({}, 0.0, 1.0);\n",
            self.wgsl_input(&output, "roughness")?
        ));
        wgsl.push_str(&format!(
            "    result.emissive = max(({}).rgb, vec3<f32>(0.0));\n",
            self.wgsl_input(&output, "emissive")?
        ));
        wgsl.push_str(&format!(
            "    result.alpha = clamp(result.base_color.a * {}, 0.0, 1.0);\n",
            self.wgsl_input(&output, "alpha")?
        ));
        wgsl.push_str(&format!(
            "    result.bump = {};\n    return result;\n}}\n",
            self.wgsl_input(&output, "bump")?
        ));
        Ok(wgsl)
    }

    /// Emit one node's output variables. Input expressions are
    /// variables or literals, so re-reading an input in two
    /// expressions costs nothing.
    fn wgsl_node(&self, wgsl: &mut String, node: &Node) -> Result<(), String> {
        let id = node.id;
        match node.kind {
            NodeKind::Output => {}
            NodeKind::Color { rgba } => {
                wgsl.push_str(&format!(
                    "    let {} = {};\n",
                    wgsl_var(id, "color"),
                    wgsl_color(rgba)
                ));
            }
            NodeKind::Value { value } => {
                wgsl.push_str(&format!(
                    "    let {} = {};\n",
                    wgsl_var(id, "value"),
                    wgsl_f32(value)
                ));
            }
            NodeKind::MixColor { .. } => {
                wgsl.push_str(&format!(
                    "    let {} = mix({}, {}, clamp({}, 0.0, 1.0));\n",
                    wgsl_var(id, "color"),
                    self.wgsl_input(node, "a")?,
                    self.wgsl_input(node, "b")?,
                    self.wgsl_input(node, "factor")?
                ));
            }
            NodeKind::Noise { detail, .. } => {
                wgsl.push_str(&format!(
                    "    let {value} = ainforge_node_fbm(uv * {scale}, {detail});\n    \
                     let {color} = vec4<f32>({value}, {value}, {value}, 1.0);\n",
                    value = wgsl_var(id, "value"),
                    color = wgsl_var(id, "color"),
                    scale = self.wgsl_input(node, "scale")?,
                    detail = wgsl_f32(detail),
                ));
            }
            NodeKind::Gradient => {
                wgsl.push_str(&format!(
                    "    let {value} = clamp(uv.x, 0.0, 1.0);\n    \
                     let {color} = vec4<f32>({value}, {value}, {value}, 1.0);\n",
                    value = wgsl_var(id, "value"),
                    color = wgsl_var(id, "color"),
                ));
            }
            NodeKind::Checker {
                color_a, color_b, ..
            } => {
                wgsl.push_str(&format!(
                    "    let n{id}_cell = vec2<i32>(floor(clamp(uv * {scale}, \
                     vec2<f32>(-500000.0), vec2<f32>(500000.0))));\n    \
                     let n{id}_parity = (n{id}_cell.x + n{id}_cell.y) & 1;\n    \
                     let {color} = select({a}, {b}, n{id}_parity == 1);\n    \
                     let {value} = f32(n{id}_parity);\n",
                    id = id.0,
                    scale = self.wgsl_input(node, "scale")?,
                    color = wgsl_var(id, "color"),
                    value = wgsl_var(id, "value"),
                    a = wgsl_color(color_a),
                    b = wgsl_color(color_b),
                ));
            }
            NodeKind::ImageTexture => {
                wgsl.push_str(&format!(
                    "    let {} = tex_color;\n    let {} = tex_color.a;\n",
                    wgsl_var(id, "color"),
                    wgsl_var(id, "alpha")
                ));
            }
            NodeKind::Bump { .. } => {
                wgsl.push_str(&format!(
                    "    let {} = clamp({} * {}, -1000000.0, 1000000.0);\n",
                    wgsl_var(id, "height"),
                    self.wgsl_input(node, "height")?,
                    self.wgsl_input(node, "strength")?
                ));
            }
            NodeKind::Math { op } => {
                let operator = match op {
                    MathOp::Add => "+",
                    MathOp::Multiply => "*",
                };
                wgsl.push_str(&format!(
                    "    let {} = clamp({} {} {}, -1000000.0, 1000000.0);\n",
                    wgsl_var(id, "value"),
                    self.wgsl_input(node, "a")?,
                    operator,
                    self.wgsl_input(node, "b")?
                ));
            }
            NodeKind::Fresnel { .. } => {
                // select guards pow(0, 0), which WGSL leaves
                // undefined; the CPU path returns 1 there.
                wgsl.push_str(&format!(
                    "    let n{id}_power = clamp({power}, 0.0, 64.0);\n    \
                     let {value} = select(\n        \
                         pow(1.0 - clamp(view_dot, 0.0, 1.0), n{id}_power),\n        \
                         1.0, n{id}_power <= 0.0);\n",
                    id = id.0,
                    power = self.wgsl_input(node, "power")?,
                    value = wgsl_var(id, "value"),
                ));
            }
        }
        Ok(())
    }
}

impl NodeGraph {
    /// Move the output node to a canvas position. Presets lay
    /// their sources left of it; the editor may move it after.
    fn place_output(&mut self, pos: [f32; 2]) {
        if let Some(node) = self
            .nodes
            .iter_mut()
            .find(|node| matches!(node.kind, NodeKind::Output))
        {
            node.pos = pos;
        }
    }

    fn output_id(&self) -> NodeId {
        self.output_node()
            .expect("preset graphs start from NodeGraph::new")
            .id
    }

    /// Cloudy marble: noise blends a pale stone color toward a
    /// blue-gray, the same noise gives a whisper of bump, and
    /// roughness stays polished-stone low.
    pub fn preset_marble() -> Self {
        let mut graph = Self::new();
        let output = graph.output_id();
        let noise = graph
            .add_node(
                NodeKind::Noise {
                    scale: 3.0,
                    detail: 5.0,
                },
                [0.0, 0.0],
            )
            .expect("preset node fits the cap");
        let mix = graph
            .add_node(NodeKind::MixColor { factor: 0.5 }, [220.0, 0.0])
            .expect("preset node fits the cap");
        let pale = graph
            .add_node(
                NodeKind::Color {
                    rgba: [0.92, 0.93, 0.95, 1.0],
                },
                [0.0, -140.0],
            )
            .expect("preset node fits the cap");
        let vein = graph
            .add_node(
                NodeKind::Color {
                    rgba: [0.35, 0.38, 0.45, 1.0],
                },
                [0.0, 140.0],
            )
            .expect("preset node fits the cap");
        let bump = graph
            .add_node(NodeKind::Bump { strength: 0.15 }, [220.0, 160.0])
            .expect("preset node fits the cap");
        let roughness = graph
            .add_node(NodeKind::Value { value: 0.25 }, [220.0, -160.0])
            .expect("preset node fits the cap");
        for (from, from_socket, to, to_socket) in [
            (pale, "color", mix, "a"),
            (vein, "color", mix, "b"),
            (noise, "value", mix, "factor"),
            (mix, "color", output, "base_color"),
            (noise, "value", bump, "height"),
            (bump, "height", output, "bump"),
            (roughness, "value", output, "roughness"),
        ] {
            graph
                .add_connection(from, from_socket, to, to_socket)
                .expect("preset wiring is valid by construction");
        }
        graph.place_output([460.0, 0.0]);
        graph
    }

    /// Checkerboard floor: light/dark tiles, mid roughness, and
    /// a small height step between tiles so the grout line
    /// catches light.
    pub fn preset_checker_floor() -> Self {
        let mut graph = Self::new();
        let output = graph.output_id();
        let checker = graph
            .add_node(
                NodeKind::Checker {
                    scale: 8.0,
                    color_a: [0.85, 0.84, 0.80, 1.0],
                    color_b: [0.08, 0.08, 0.09, 1.0],
                },
                [0.0, 0.0],
            )
            .expect("preset node fits the cap");
        let bump = graph
            .add_node(NodeKind::Bump { strength: 0.05 }, [220.0, 120.0])
            .expect("preset node fits the cap");
        let roughness = graph
            .add_node(NodeKind::Value { value: 0.35 }, [220.0, -120.0])
            .expect("preset node fits the cap");
        for (from, from_socket, to, to_socket) in [
            (checker, "color", output, "base_color"),
            (checker, "value", bump, "height"),
            (bump, "height", output, "bump"),
            (roughness, "value", output, "roughness"),
        ] {
            graph
                .add_connection(from, from_socket, to, to_socket)
                .expect("preset wiring is valid by construction");
        }
        graph.place_output([460.0, 0.0]);
        graph
    }

    /// Gradient ramp: base color runs black to white across U
    /// while roughness runs polished to matte with it, over a
    /// slight metallic base.
    pub fn preset_gradient() -> Self {
        let mut graph = Self::new();
        let output = graph.output_id();
        let gradient = graph
            .add_node(NodeKind::Gradient, [0.0, 0.0])
            .expect("preset node fits the cap");
        let metallic = graph
            .add_node(NodeKind::Value { value: 0.1 }, [0.0, 140.0])
            .expect("preset node fits the cap");
        for (from, from_socket, to, to_socket) in [
            (gradient, "color", output, "base_color"),
            (gradient, "value", output, "roughness"),
            (metallic, "value", output, "metallic"),
        ] {
            graph
                .add_connection(from, from_socket, to, to_socket)
                .expect("preset wiring is valid by construction");
        }
        graph.place_output([320.0, 0.0]);
        graph
    }
}

/// The starting graph for an existing material: its base color,
/// metallic, roughness and emissive as constant nodes wired
/// into the output, so switching a material to nodes changes
/// nothing on screen.
///
/// Emissive strength is baked into the emissive color node
/// (the node output has no separate strength), so the
/// evaluated emissive is `material.emissive * strength`, the
/// same value the flat material path shades with. Alpha rides
/// in the base color, as in [`Material`]. The texture is not
/// wired: add an [`NodeKind::ImageTexture`] node to use it,
/// which keeps this graph's CPU evaluation exact.
///
/// Out-of-range material fields are clamped into valid node
/// parameters (a validated material is unaffected), so the
/// returned graph always validates.
pub fn default_graph_for_material(material: &Material) -> NodeGraph {
    fn unit(value: f32, fallback: f32) -> f32 {
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            fallback
        }
    }
    let base_color = [
        unit(material.base_color[0], 0.55),
        unit(material.base_color[1], 0.57),
        unit(material.base_color[2], 0.60),
        unit(material.base_color[3], 1.0),
    ];
    let strength = if material.emissive_strength.is_finite() {
        material.emissive_strength.clamp(0.0, 100.0)
    } else {
        1.0
    };
    let emissive = [
        unit(material.emissive[0], 0.0) * strength,
        unit(material.emissive[1], 0.0) * strength,
        unit(material.emissive[2], 0.0) * strength,
        1.0,
    ];
    let mut graph = NodeGraph::new();
    let output = graph.output_id();
    let color = graph
        .add_node(NodeKind::Color { rgba: base_color }, [0.0, -160.0])
        .expect("default graph node fits the cap");
    let metallic = graph
        .add_node(
            NodeKind::Value {
                value: unit(material.metallic, 0.0),
            },
            [0.0, -60.0],
        )
        .expect("default graph node fits the cap");
    let roughness = graph
        .add_node(
            NodeKind::Value {
                value: unit(material.roughness, 0.55),
            },
            [0.0, 40.0],
        )
        .expect("default graph node fits the cap");
    let emissive_node = graph
        .add_node(NodeKind::Color { rgba: emissive }, [0.0, 140.0])
        .expect("default graph node fits the cap");
    for (from, from_socket, to_socket) in [
        (color, "color", "base_color"),
        (metallic, "value", "metallic"),
        (roughness, "value", "roughness"),
        (emissive_node, "color", "emissive"),
    ] {
        graph
            .add_connection(from, from_socket, output, to_socket)
            .expect("default graph wiring is valid by construction");
    }
    graph.place_output([320.0, 0.0]);
    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::MaterialId;

    fn approx(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    fn approx_color(actual: [f32; 4], expected: [f32; 4]) {
        for i in 0..4 {
            approx(actual[i], expected[i]);
        }
    }

    /// Graph with one source node wired into one output socket.
    fn wired(kind: NodeKind, from_socket: &str, to_socket: &str) -> NodeGraph {
        let mut graph = NodeGraph::new();
        let output = graph.output_id();
        let source = graph.add_node(kind, [0.0, 0.0]).expect("add source");
        graph
            .add_connection(source, from_socket, output, to_socket)
            .expect("wire source");
        graph
    }

    #[test]
    fn socket_specs_cover_every_kind() {
        let output_inputs = NodeKind::Output.inputs();
        let names: Vec<&str> = output_inputs.iter().map(|spec| spec.name).collect();
        assert_eq!(
            names,
            [
                "base_color",
                "metallic",
                "roughness",
                "emissive",
                "alpha",
                "bump"
            ]
        );
        assert_eq!(output_inputs[0].socket_type, SocketType::Color);
        assert_eq!(output_inputs[1].socket_type, SocketType::Value);
        assert!(NodeKind::Output.outputs().is_empty());
        for kind in [
            NodeKind::Color { rgba: [0.0; 4] },
            NodeKind::Value { value: 0.0 },
            NodeKind::MixColor { factor: 0.5 },
            NodeKind::Noise {
                scale: 1.0,
                detail: 1.0,
            },
            NodeKind::Gradient,
            NodeKind::Checker {
                scale: 1.0,
                color_a: [0.0; 4],
                color_b: [1.0; 4],
            },
            NodeKind::ImageTexture,
            NodeKind::Bump { strength: 1.0 },
            NodeKind::Math { op: MathOp::Add },
            NodeKind::Fresnel { power: 1.0 },
        ] {
            assert!(!kind.outputs().is_empty(), "{} has an output", kind.label());
            kind.validate_params().expect("zero-ish params valid");
        }
        // Parameter-backed input defaults carry the parameter.
        let mix_factor = NodeKind::MixColor { factor: 0.25 }
            .input_spec("factor")
            .expect("factor socket");
        assert_eq!(mix_factor.default, SocketDefault::Value(0.25));
    }

    #[test]
    fn cycle_is_rejected() {
        let mut graph = NodeGraph::new();
        let a = graph
            .add_node(NodeKind::Math { op: MathOp::Add }, [0.0, 0.0])
            .expect("add a");
        let b = graph
            .add_node(NodeKind::Math { op: MathOp::Add }, [200.0, 0.0])
            .expect("add b");
        graph
            .add_connection(a, "value", b, "a")
            .expect("first wire is acyclic");
        // The editing path refuses the closing wire and keeps
        // the graph unchanged.
        let error = graph
            .add_connection(b, "value", a, "a")
            .expect_err("cycle refused");
        assert!(error.contains("cycle"), "{error}");
        assert_eq!(graph.connections.len(), 1);
        // A hand-assembled (project-loaded) cycle fails
        // validation too, including a self-loop.
        graph.connections.push(Connection::new(b, "value", a, "a"));
        assert!(graph.validate().unwrap_err().contains("cycle"));
        graph.connections.clear();
        graph.connections.push(Connection::new(a, "value", a, "a"));
        assert!(graph.validate().unwrap_err().contains("cycle"));
        assert!(graph.evaluate_cpu([0.0, 0.0], 1.0).is_err());
        assert!(graph.to_wgsl().is_err());
    }

    #[test]
    fn socket_mismatch_is_rejected_but_conversions_work() {
        // Wiring into a socket that is an output, not an input,
        // is the mismatch validation rejects.
        let mut graph = NodeGraph::new();
        let color = graph
            .add_node(
                NodeKind::Color {
                    rgba: [1.0, 0.0, 0.0, 1.0],
                },
                [0.0, 0.0],
            )
            .expect("add color");
        let mix = graph
            .add_node(NodeKind::MixColor { factor: 0.5 }, [200.0, 0.0])
            .expect("add mix");
        let error = graph
            .add_connection(color, "color", mix, "color")
            .expect_err("output socket is not an input");
        assert!(error.contains("no input socket"), "{error}");
        let error = graph
            .add_connection(color, "nope", mix, "a")
            .expect_err("unknown socket");
        assert!(error.contains("no output socket"), "{error}");
        // One wire per input.
        graph
            .add_connection(color, "color", mix, "a")
            .expect("first wire");
        let error = graph
            .add_connection(color, "color", mix, "a")
            .expect_err("second wire into one input");
        assert!(error.contains("already has a connection"), "{error}");

        // Value into color broadcasts to gray.
        let graph = wired(NodeKind::Value { value: 0.25 }, "value", "base_color");
        let evaluated = graph.evaluate_cpu([0.0, 0.0], 1.0).expect("broadcast");
        approx_color(evaluated.base_color, [0.25, 0.25, 0.25, 1.0]);
        // Color into value contributes luminance.
        let graph = wired(
            NodeKind::Color {
                rgba: [1.0, 0.0, 0.0, 1.0],
            },
            "color",
            "metallic",
        );
        let evaluated = graph.evaluate_cpu([0.0, 0.0], 1.0).expect("luminance");
        approx(evaluated.metallic, 0.2126);
    }

    #[test]
    fn caps_and_output_count_are_enforced() {
        // Exactly one output.
        let empty = NodeGraph {
            nodes: Vec::new(),
            connections: Vec::new(),
            next_id: 1,
        };
        assert!(empty.validate().unwrap_err().contains("exactly one"));
        let mut two_outputs = NodeGraph::new();
        two_outputs
            .nodes
            .push(Node::new(NodeId(99), NodeKind::Output, [0.0, 0.0]));
        assert!(two_outputs.validate().unwrap_err().contains("exactly one"));
        assert!(two_outputs.add_node(NodeKind::Output, [0.0, 0.0]).is_err());
        assert!(two_outputs.remove_node(NodeId(1)).is_err(), "output stays");

        // Node cap, both through the editor path and validation.
        let mut graph = NodeGraph::new();
        for _ in 1..MAX_NODES {
            graph
                .add_node(NodeKind::Value { value: 0.0 }, [0.0, 0.0])
                .expect("under cap");
        }
        assert_eq!(graph.nodes.len(), MAX_NODES);
        assert!(graph
            .add_node(NodeKind::Value { value: 0.0 }, [0.0, 0.0])
            .unwrap_err()
            .contains("capped"));
        graph.nodes.push(Node::new(
            NodeId(10_000),
            NodeKind::Value { value: 0.0 },
            [0.0, 0.0],
        ));
        assert!(graph.validate().unwrap_err().contains("cap"));

        // Connection cap is checked before socket sanity.
        let mut graph = NodeGraph::new();
        let output = graph.output_id();
        for _ in 0..=MAX_CONNECTIONS {
            graph
                .connections
                .push(Connection::new(output, "x", output, "y"));
        }
        assert!(graph.validate().unwrap_err().contains("cap"));
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        for kind in [
            NodeKind::Value { value: f32::NAN },
            NodeKind::Color {
                rgba: [f32::INFINITY, 0.0, 0.0, 1.0],
            },
            NodeKind::Noise {
                scale: -1.0,
                detail: 4.0,
            },
            NodeKind::Noise {
                scale: 1.0,
                detail: 99.0,
            },
            NodeKind::Fresnel { power: -1.0 },
            NodeKind::Checker {
                scale: 1.0,
                color_a: [0.0; 4],
                color_b: [f32::NAN; 4],
            },
        ] {
            assert!(kind.validate_params().is_err(), "{kind:?} refused");
            let mut graph = NodeGraph::new();
            assert!(graph.add_node(kind, [0.0, 0.0]).is_err());
        }
        let mut graph = NodeGraph::new();
        let node = graph
            .add_node(NodeKind::Value { value: 0.0 }, [0.0, 0.0])
            .expect("add");
        graph.node_mut(node).expect("node").pos = [f32::NAN, 0.0];
        assert!(graph.validate().is_err(), "non-finite position refused");
        assert!(NodeGraph::new().evaluate_cpu([f32::NAN, 0.0], 1.0).is_err());
    }

    #[test]
    fn cpu_mix_math_and_bump() {
        // Mix: black toward white at factor 0.25.
        let mut graph = NodeGraph::new();
        let output = graph.output_id();
        let mix = graph
            .add_node(NodeKind::MixColor { factor: 0.25 }, [200.0, 0.0])
            .expect("mix");
        graph
            .add_connection(mix, "color", output, "base_color")
            .expect("wire mix");
        let evaluated = graph.evaluate_cpu([0.0, 0.0], 1.0).expect("mix");
        approx_color(evaluated.base_color, [0.25, 0.25, 0.25, 1.0]);
        // A wired factor overrides the parameter.
        let factor = graph
            .add_node(NodeKind::Value { value: 1.0 }, [0.0, 100.0])
            .expect("factor");
        graph
            .add_connection(factor, "value", mix, "factor")
            .expect("wire factor");
        let evaluated = graph.evaluate_cpu([0.0, 0.0], 1.0).expect("mix wired");
        approx_color(evaluated.base_color, [1.0, 1.0, 1.0, 1.0]);

        // Math chain: (2 + 3) * 4 = 20 into bump height, then
        // a bump node scales it by 0.5.
        let mut graph = NodeGraph::new();
        let output = graph.output_id();
        let two = graph
            .add_node(NodeKind::Value { value: 2.0 }, [0.0, 0.0])
            .expect("two");
        let three = graph
            .add_node(NodeKind::Value { value: 3.0 }, [0.0, 80.0])
            .expect("three");
        let add = graph
            .add_node(NodeKind::Math { op: MathOp::Add }, [160.0, 0.0])
            .expect("add");
        let multiply = graph
            .add_node(
                NodeKind::Math {
                    op: MathOp::Multiply,
                },
                [320.0, 0.0],
            )
            .expect("multiply");
        let bump = graph
            .add_node(NodeKind::Bump { strength: 0.5 }, [480.0, 0.0])
            .expect("bump");
        graph.add_connection(two, "value", add, "a").expect("2");
        graph.add_connection(three, "value", add, "b").expect("3");
        graph
            .add_connection(add, "value", multiply, "a")
            .expect("sum");
        let four = graph
            .add_node(NodeKind::Value { value: 4.0 }, [160.0, 120.0])
            .expect("four");
        graph
            .add_connection(four, "value", multiply, "b")
            .expect("4");
        graph
            .add_connection(multiply, "value", bump, "height")
            .expect("height");
        graph
            .add_connection(bump, "height", output, "bump")
            .expect("bump out");
        let evaluated = graph.evaluate_cpu([0.0, 0.0], 1.0).expect("math");
        approx(evaluated.bump_height, 10.0);
    }

    #[test]
    fn cpu_fresnel_checker_gradient_and_texture() {
        let graph = wired(NodeKind::Fresnel { power: 2.0 }, "value", "metallic");
        approx(
            graph
                .evaluate_cpu([0.0, 0.0], 0.5)
                .expect("fresnel")
                .metallic,
            0.25,
        );
        approx(
            graph
                .evaluate_cpu([0.0, 0.0], 1.0)
                .expect("facing")
                .metallic,
            0.0,
        );
        approx(
            graph
                .evaluate_cpu([0.0, 0.0], 0.0)
                .expect("grazing")
                .metallic,
            1.0,
        );

        let graph = wired(
            NodeKind::Checker {
                scale: 2.0,
                color_a: [1.0, 0.0, 0.0, 1.0],
                color_b: [0.0, 0.0, 1.0, 1.0],
            },
            "color",
            "base_color",
        );
        let at = |uv| graph.evaluate_cpu(uv, 1.0).expect("checker").base_color;
        approx_color(at([0.1, 0.1]), [1.0, 0.0, 0.0, 1.0]);
        approx_color(at([0.6, 0.1]), [0.0, 0.0, 1.0, 1.0]);
        approx_color(at([0.6, 0.6]), [1.0, 0.0, 0.0, 1.0]);
        // Negative UV tiles instead of breaking parity.
        approx_color(at([-0.1, 0.1]), [0.0, 0.0, 1.0, 1.0]);

        let graph = wired(NodeKind::Gradient, "color", "base_color");
        approx_color(
            graph
                .evaluate_cpu([0.25, 0.9], 1.0)
                .expect("gradient")
                .base_color,
            [0.25, 0.25, 0.25, 1.0],
        );
        approx_color(
            graph
                .evaluate_cpu([2.0, 0.0], 1.0)
                .expect("clamped")
                .base_color,
            [1.0, 1.0, 1.0, 1.0],
        );

        // Image texture CPU placeholder is white and opaque.
        let graph = wired(NodeKind::ImageTexture, "color", "base_color");
        let evaluated = graph.evaluate_cpu([0.3, 0.7], 1.0).expect("texture");
        approx_color(evaluated.base_color, [1.0, 1.0, 1.0, 1.0]);
        approx(evaluated.alpha, 1.0);
    }

    #[test]
    fn cpu_noise_is_deterministic_and_in_range() {
        let graph = wired(
            NodeKind::Noise {
                scale: 4.0,
                detail: 5.0,
            },
            "value",
            "roughness",
        );
        let first = graph.evaluate_cpu([0.37, 0.73], 1.0).expect("noise");
        let second = graph.evaluate_cpu([0.37, 0.73], 1.0).expect("noise again");
        assert_eq!(first, second, "same sample, same noise");
        let mut seen = Vec::new();
        for i in 0..16 {
            for j in 0..16 {
                let uv = [i as f32 / 16.0, j as f32 / 16.0];
                let value = graph.evaluate_cpu(uv, 1.0).expect("grid").roughness;
                assert!((0.0..=1.0).contains(&value), "noise {value} in range");
                seen.push(value);
            }
        }
        let spread = seen.iter().copied().fold(f32::MIN, f32::max)
            - seen.iter().copied().fold(f32::MAX, f32::min);
        assert!(spread > 0.2, "noise actually varies, spread {spread}");
    }

    #[test]
    fn wgsl_has_output_assignments_helpers_and_no_user_text() {
        let mut graph = NodeGraph::preset_marble();
        // A hostile editor name must not reach the shader.
        let noise_id = graph
            .nodes
            .iter()
            .find(|node| matches!(node.kind, NodeKind::Noise { .. }))
            .expect("marble noise")
            .id;
        graph.node_mut(noise_id).expect("noise").name = "x\"; evil_injection() //".to_string();
        let wgsl = graph.to_wgsl().expect("marble wgsl");
        assert!(wgsl.contains("struct NodeMaterial {"), "{wgsl}");
        assert!(wgsl.contains(
            "fn ainforge_node_material(uv: vec2<f32>, view_dot: f32, \
             tex_color: vec4<f32>) -> NodeMaterial"
        ));
        assert!(wgsl.contains("result.base_color ="), "{wgsl}");
        assert!(wgsl.contains("result.bump ="), "{wgsl}");
        assert!(wgsl.contains("fn ainforge_node_hash("), "{wgsl}");
        assert!(wgsl.contains("fn ainforge_node_fbm("), "{wgsl}");
        assert!(!wgsl.contains("evil_injection"), "no user text in WGSL");
        // Topological order: noise is defined before the mix
        // that reads it, and both before the output assignment.
        let noise_at = wgsl
            .find(&format!("let n{}_value", noise_id.0))
            .expect("noise var");
        let mix_at = wgsl.find("= mix(").expect("mix var");
        let result_at = wgsl.find("result.base_color =").expect("assignment");
        assert!(noise_at < mix_at && mix_at < result_at, "{wgsl}");
        // Balanced braces, a cheap whole-file sanity check.
        assert_eq!(wgsl.matches('{').count(), wgsl.matches('}').count());
    }

    #[test]
    fn wgsl_covers_texture_fresnel_and_conversions() {
        let mut graph = NodeGraph::new();
        let output = graph.output_id();
        let texture = graph
            .add_node(NodeKind::ImageTexture, [0.0, 0.0])
            .expect("tex");
        let fresnel = graph
            .add_node(NodeKind::Fresnel { power: 3.0 }, [0.0, 120.0])
            .expect("fresnel");
        let glow = graph
            .add_node(NodeKind::Value { value: 0.5 }, [0.0, 240.0])
            .expect("glow");
        graph
            .add_connection(texture, "color", output, "base_color")
            .expect("tex wire");
        // Color into a value socket: luminance in WGSL too.
        graph
            .add_connection(texture, "color", output, "metallic")
            .expect("luminance wire");
        graph
            .add_connection(fresnel, "value", output, "roughness")
            .expect("fresnel wire");
        // Value into a color socket: broadcast in WGSL too.
        graph
            .add_connection(glow, "value", output, "emissive")
            .expect("broadcast wire");
        let wgsl = graph.to_wgsl().expect("wgsl");
        assert!(wgsl.contains("= tex_color;"), "{wgsl}");
        assert!(wgsl.contains("dot(("), "{wgsl}");
        assert!(wgsl.contains("0.2126"), "{wgsl}");
        assert!(wgsl.contains("pow(1.0 - clamp(view_dot"), "{wgsl}");
        assert!(wgsl.contains("vec4<f32>(n"), "{wgsl}");
    }

    #[test]
    fn presets_validate_evaluate_and_generate_wgsl() {
        for graph in [
            NodeGraph::preset_marble(),
            NodeGraph::preset_checker_floor(),
            NodeGraph::preset_gradient(),
        ] {
            graph.validate().expect("preset valid");
            let output = graph.output_node().expect("preset output").id;
            assert!(
                graph.connection_to(output, "base_color").is_some(),
                "preset output is connected"
            );
            for uv in [[0.0, 0.0], [0.37, 0.73], [1.0, 1.0]] {
                let evaluated = graph.evaluate_cpu(uv, 0.5).expect("preset evaluates");
                assert!(evaluated.base_color.iter().all(|v| v.is_finite()));
                assert!((0.0..=1.0).contains(&evaluated.alpha));
                assert!(evaluated.bump_height.is_finite());
            }
            let wgsl = graph.to_wgsl().expect("preset wgsl");
            assert!(wgsl.contains("result.base_color ="), "{wgsl}");
        }
        // Checker floor actually alternates on the CPU path.
        let floor = NodeGraph::preset_checker_floor();
        let light = floor.evaluate_cpu([0.01, 0.01], 1.0).expect("light tile");
        let dark = floor.evaluate_cpu([0.14, 0.01], 1.0).expect("dark tile");
        assert!(light.base_color[0] > 0.8, "{light:?}");
        assert!(dark.base_color[0] < 0.1, "{dark:?}");
        approx(light.roughness, 0.35);
    }

    #[test]
    fn default_graph_matches_material_parameters() {
        let mut material = Material::default_gray(MaterialId(7));
        material.base_color = [0.2, 0.4, 0.6, 0.5];
        material.metallic = 0.3;
        material.roughness = 0.7;
        material.emissive = [0.1, 0.2, 0.3];
        material.emissive_strength = 2.0;
        let graph = default_graph_for_material(&material);
        graph.validate().expect("default graph valid");
        let evaluated = graph.evaluate_cpu([0.4, 0.6], 0.8).expect("evaluate");
        approx_color(evaluated.base_color, material.base_color);
        approx(evaluated.metallic, material.metallic);
        approx(evaluated.roughness, material.roughness);
        // Strength is baked into the emissive node.
        approx(evaluated.emissive[0], 0.2);
        approx(evaluated.emissive[1], 0.4);
        approx(evaluated.emissive[2], 0.6);
        approx(evaluated.alpha, 0.5);
        approx(evaluated.bump_height, 0.0);
        assert!(graph.to_wgsl().expect("wgsl").contains("result.emissive ="));

        // The untouched default material round-trips too.
        let gray = Material::default_gray(MaterialId(0));
        let evaluated = default_graph_for_material(&gray)
            .evaluate_cpu([0.0, 0.0], 1.0)
            .expect("gray");
        approx_color(evaluated.base_color, gray.base_color);
        approx(evaluated.roughness, gray.roughness);
        approx(evaluated.alpha, 1.0);
    }

    #[test]
    fn remove_node_drops_its_wires() {
        let mut graph = wired(NodeKind::Gradient, "color", "base_color");
        let gradient = graph
            .nodes
            .iter()
            .find(|node| matches!(node.kind, NodeKind::Gradient))
            .expect("gradient")
            .id;
        graph.remove_node(gradient).expect("remove");
        assert!(graph.connections.is_empty());
        graph.validate().expect("still valid");
        assert!(graph.remove_node(gradient).is_err(), "already gone");
        // Unwired output shades like the default gray.
        let evaluated = graph.evaluate_cpu([0.0, 0.0], 1.0).expect("unwired");
        approx_color(evaluated.base_color, [0.55, 0.57, 0.60, 1.0]);
        approx(evaluated.roughness, 0.55);
    }
}
