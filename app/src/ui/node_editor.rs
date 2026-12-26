//! Material node editor (Phase 6): full-screen canvas over
//! the editor, opened from the Mat panel's Nodes button.
//!
//! Interaction, sized for thumbs: drag the background to
//! pan, buttons (and pinch) to zoom, drag a node header to
//! move it, tap an output socket then an input socket to
//! connect (pending socket highlights orange), tap a wire
//! to delete it, tap a node's × to delete the node. Every
//! socket row is a 48-point target. Add Node and Presets
//! menus live in the fixed top bar.
//!
//! Undo: one history entry per editor session. The scene
//! snapshot from open is recorded on Close when the graph
//! changed, so slider drags never flood history; live edits
//! still bump the revision so the viewport behind updates
//! and autosave sees the work. Validation runs after every
//! edit; an invalid graph stays editable, shows the error
//! in the top bar, and the renderer draws the material flat
//! until it validates again.

use super::*;
use forge_core::{default_graph_for_material, MathOp, NodeGraph, NodeId, NodeKind, SocketType};

/// Canvas node card width (points, before zoom).
const NODE_W: f32 = 232.0;
/// Header row height; also the drag handle.
const NODE_HEADER_H: f32 = 48.0;
/// Socket / parameter row height — the 48-point rule.
const NODE_ROW_H: f32 = 48.0;
const ZOOM_MIN: f32 = 0.4;
const ZOOM_MAX: f32 = 2.0;

pub(crate) struct NodeEditorState {
    pub material: MaterialId,
    /// Scene at open; recorded on Close if the graph changed.
    snapshot: Scene,
    pan: egui::Vec2,
    zoom: f32,
    /// Output socket waiting for an input tap.
    pending: Option<(NodeId, String)>,
    /// Node being dragged by its header: id + grab offset in
    /// canvas space.
    drag_node: Option<(NodeId, egui::Vec2)>,
    /// Background pan drag: last pointer position.
    drag_pan: Option<Pos2>,
    show_add: bool,
    show_presets: bool,
    /// Last validation/edit error, shown in the top bar.
    error: Option<String>,
}

impl Editor {
    /// Open the node editor for a material. A flat material
    /// gets a default graph matching its flat values, so the
    /// first open changes nothing visually; closing without
    /// edits keeps that graph (one undo entry, "Add node
    /// graph") because the user explicitly opened Nodes.
    pub(crate) fn open_node_editor(&mut self, material_id: MaterialId) {
        self.close_geometry_editor();
        self.phase7.import_open = false;
        self.commit_pending_edits();
        let Some(material) = self.scene.material(material_id).cloned() else {
            return;
        };
        let snapshot = self.scene.clone();
        let had_graph = material.node_graph.is_some();
        if !had_graph {
            let graph = default_graph_for_material(&material);
            if let Some(material) = self.scene.material_mut(material_id) {
                material.node_graph = Some(graph);
            }
            self.revision += 1;
            self.mark_dirty();
        }
        self.node_editor = Some(NodeEditorState {
            material: material_id,
            snapshot,
            pan: vec2(40.0, 40.0),
            zoom: 1.0,
            pending: None,
            drag_node: None,
            drag_pan: None,
            show_add: false,
            show_presets: false,
            error: None,
        });
        self.show_add = false;
        self.status = format!(
            "Material nodes · {} — tap an output socket, then an input socket",
            material.name
        );
    }

    /// Close and record the session as one undo entry when
    /// the graph changed since open (including creation and
    /// Reset to flat).
    pub(crate) fn close_node_editor(&mut self) {
        let Some(state) = self.node_editor.take() else {
            return;
        };
        let current = self
            .scene
            .material(state.material)
            .and_then(|m| m.node_graph.clone());
        // Creation counts as a change: compare against the
        // snapshot's graph (None for a flat material).
        let snapshot_graph = state
            .snapshot
            .material(state.material)
            .and_then(|m| m.node_graph.clone());
        if current != snapshot_graph {
            let name = self
                .scene
                .material(state.material)
                .map(|m| m.name.clone())
                .unwrap_or_default();
            let label = if current.is_none() {
                format!("Reset {name} to flat")
            } else if snapshot_graph.is_none() {
                format!("Add node graph to {name}")
            } else {
                format!("Edit nodes on {name}")
            };
            self.record(&label, state.snapshot);
            self.status = match &current {
                Some(graph) => match graph.validate() {
                    Ok(()) => format!("Nodes saved on {name}"),
                    Err(error) => {
                        format!("Nodes saved on {name} but invalid — draws flat: {error}")
                    }
                },
                None => format!("{name} is flat again"),
            };
        } else {
            self.status = "Node editor closed — no changes".to_string();
        }
    }

    /// Live graph edit inside the session: revision + dirty,
    /// validation into the top-bar error. No history entry
    /// until Close.
    pub(crate) fn node_graph_changed(&mut self) {
        self.revision += 1;
        self.unsaved = true;
        self.mark_dirty();
        if let Some(state) = &mut self.node_editor {
            let material = state.material;
            state.error = self
                .scene
                .material(material)
                .and_then(|m| m.node_graph.as_ref())
                .and_then(|graph| graph.validate().err());
        }
    }

    pub(crate) fn node_graph_mut(&mut self) -> Option<&mut NodeGraph> {
        let material = self.node_editor.as_ref()?.material;
        self.scene
            .material_mut(material)
            .and_then(|m| m.node_graph.as_mut())
    }
}

/// Node card height from its socket + parameter rows.
fn node_height(kind: &NodeKind) -> f32 {
    let rows = kind.inputs().len().max(kind.outputs().len());
    let params = match kind {
        NodeKind::Color { .. } | NodeKind::Value { .. } | NodeKind::MixColor { .. } => 1,
        NodeKind::Noise { .. } => 2,
        NodeKind::Checker { .. } => 3,
        NodeKind::Bump { .. } | NodeKind::Fresnel { .. } | NodeKind::Math { .. } => 1,
        NodeKind::Output | NodeKind::Gradient | NodeKind::ImageTexture => 0,
    };
    NODE_HEADER_H + (rows + params) as f32 * NODE_ROW_H + 8.0
}

fn node_rect(pan: egui::Vec2, zoom: f32, canvas: Rect, pos: [f32; 2], kind: &NodeKind) -> Rect {
    let min = canvas.min + pan + vec2(pos[0], pos[1]) * zoom;
    Rect::from_min_size(min, vec2(NODE_W * zoom, node_height(kind) * zoom))
}

/// Screen position of one socket dot.
fn socket_pos(
    pan: egui::Vec2,
    zoom: f32,
    canvas: Rect,
    node_pos: [f32; 2],
    kind: &NodeKind,
    input: bool,
    index: usize,
) -> Pos2 {
    let rect = node_rect(pan, zoom, canvas, node_pos, kind);
    let y = rect.top() + (NODE_HEADER_H + index as f32 * NODE_ROW_H + NODE_ROW_H * 0.5) * zoom;
    pos2(if input { rect.left() } else { rect.right() }, y)
}

/// Cubic wire curve points between two sockets.
fn wire_points(from: Pos2, to: Pos2) -> Vec<Pos2> {
    let bend = ((to.x - from.x).abs() * 0.5).max(40.0);
    let c1 = pos2(from.x + bend, from.y);
    let c2 = pos2(to.x - bend, to.y);
    (0..=24)
        .map(|i| {
            let t = i as f32 / 24.0;
            let a = from.lerp(c1, t);
            let b = c1.lerp(c2, t);
            let c = c2.lerp(to, t);
            a.lerp(b, t).lerp(b.lerp(c, t), t)
        })
        .collect()
}

fn point_segment_distance(point: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 0.01 {
        return (point - a).length();
    }
    let t = ((point - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (point - (a + ab * t)).length()
}

/// Full-screen node editor. Drawn last in `show`, above
/// every panel; the full-screen floating rect blocks app
/// viewport gestures (orbit/gizmo/tap) behind it.
pub(crate) fn node_editor_overlay(ctx: &egui::Context, editor: &mut Editor) {
    if editor.node_editor.is_none() {
        return;
    }
    let screen = ctx.content_rect();
    editor.floating_rects.push(screen);
    let mut close = false;
    egui::Area::new(egui::Id::unique("ainforge_node_editor"))
        .fixed_pos(screen.min)
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            let (full, _) = ui.allocate_exact_size(screen.size(), Sense::hover());
            let painter = ui.painter().with_clip_rect(full);
            painter.rect_filled(full, egui::CornerRadius::ZERO, BG);

            // -- fixed top bar --------------------------------
            let top = Rect::from_min_size(full.min, vec2(full.width(), 64.0));
            painter.rect_filled(top, egui::CornerRadius::ZERO, PANEL);
            painter.hline(top.x_range(), top.bottom(), Stroke::new(1.0, LINE));
            let material_name = editor
                .node_editor
                .as_ref()
                .and_then(|state| editor.scene.material(state.material))
                .map(|m| m.name.clone())
                .unwrap_or_default();
            painter.text(
                pos2(top.left() + 16.0, top.center().y),
                Align2::LEFT_CENTER,
                format!("Material Nodes · {}", truncate(&material_name, 24)),
                FontId::proportional(17.0),
                TEXT,
            );
            // Top-bar buttons in fixed slots from the right:
            // Close, zoom, Presets, Add Node.
            let slot = |ui: &mut egui::Ui, label: &str, width: f32, active: bool| {
                let rect = Rect::from_min_size(
                    pos2(top.right() - width - 12.0, top.center().y - 24.0),
                    vec2(width, 48.0),
                );
                let response = ui.interact(
                    rect,
                    ui.scope_id().with(("node_top", label)),
                    Sense::click(),
                );
                let fill = if response.is_pointer_button_down_on() {
                    ACTIVE_BG
                } else if response.hovered() {
                    HOVER
                } else {
                    PANEL_2
                };
                ui.painter()
                    .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), fill);
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    Stroke::new(1.0, if active { ORANGE } else { LINE }),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(14.5),
                    TEXT,
                );
                (rect, response)
            };
            let (close_rect, close_response) = slot(ui, "Close", 96.0, false);
            let _ = close_rect;
            if close_response.clicked() {
                close = true;
            }
            // Zoom slot left of Close: [-] 100% [+]
            let zoom = editor.node_editor.as_ref().map(|s| s.zoom).unwrap_or(1.0);
            let zoom_label = format!("{}%", (zoom * 100.0).round() as i32);
            let zoom_rect = Rect::from_min_size(
                pos2(top.right() - 96.0 - 12.0 - 168.0, top.center().y - 24.0),
                vec2(168.0, 48.0),
            );
            for (index, label) in ["−", zoom_label.as_str(), "+"].into_iter().enumerate() {
                let rect = Rect::from_min_size(
                    pos2(zoom_rect.left() + index as f32 * 56.0, zoom_rect.top()),
                    vec2(52.0, 48.0),
                );
                let response = ui.interact(
                    rect,
                    ui.scope_id().with(("node_zoom", index)),
                    Sense::click(),
                );
                ui.painter().rect_filled(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    if response.is_pointer_button_down_on() {
                        ACTIVE_BG
                    } else {
                        PANEL_2
                    },
                );
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    Stroke::new(1.0, LINE),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(15.0),
                    TEXT,
                );
                if response.clicked() && index != 1 {
                    if let Some(state) = &mut editor.node_editor {
                        let factor = if index == 0 { 0.8 } else { 1.25 };
                        state.zoom = (state.zoom * factor).clamp(ZOOM_MIN, ZOOM_MAX);
                    }
                }
            }
            // Add / Presets toggles left of the zoom slot.
            let (show_add, show_presets) = editor
                .node_editor
                .as_ref()
                .map(|s| (s.show_add, s.show_presets))
                .unwrap_or((false, false));
            let toggle_rect = |ui: &mut egui::Ui, label: &str, right: f32, active: bool| {
                let rect = Rect::from_min_size(
                    pos2(right - 128.0, top.center().y - 24.0),
                    vec2(128.0, 48.0),
                );
                let response = ui.interact(
                    rect,
                    ui.scope_id().with(("node_menu", label)),
                    Sense::click(),
                );
                ui.painter().rect_filled(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    if response.is_pointer_button_down_on() {
                        ACTIVE_BG
                    } else {
                        PANEL_2
                    },
                );
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    Stroke::new(1.0, if active { ORANGE } else { LINE }),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(14.5),
                    TEXT,
                );
                (rect, response)
            };
            let presets_right = zoom_rect.left() - 8.0;
            let (presets_rect, presets_response) =
                toggle_rect(ui, "Presets", presets_right, show_presets);
            if presets_response.clicked() {
                if let Some(state) = &mut editor.node_editor {
                    state.show_presets = !state.show_presets;
                    state.show_add = false;
                }
            }
            let add_right = presets_rect.left() - 8.0;
            let (add_rect, add_response) = toggle_rect(ui, "+ Add Node", add_right, show_add);
            if add_response.clicked() {
                if let Some(state) = &mut editor.node_editor {
                    state.show_add = !state.show_add;
                    state.show_presets = false;
                }
            }

            // Error / hint line under the top bar.
            let canvas = Rect::from_min_max(pos2(full.left(), top.bottom()), full.max);
            let error = editor.node_editor.as_ref().and_then(|s| s.error.clone());
            let pending = editor.node_editor.as_ref().and_then(|s| s.pending.clone());
            let hint = match (&error, &pending) {
                (Some(error), _) => format!("Invalid graph — material draws flat: {error}"),
                (None, Some((_, socket))) => {
                    format!("Connecting from {socket} — tap an input socket (tap canvas to cancel)")
                }
                (None, None) => {
                    "Drag background to pan · drag node header to move · tap wire to delete it"
                        .to_string()
                }
            };
            painter.text(
                pos2(canvas.left() + 16.0, canvas.top() + 18.0),
                Align2::LEFT_CENTER,
                truncate(&hint, 110),
                FontId::proportional(13.5),
                if error.is_some() { ORANGE } else { MUTED },
            );

            let graph = node_canvas_draw(ui, editor, canvas);
            let menu_was_open = editor
                .node_editor
                .as_ref()
                .is_some_and(|s| s.show_add || s.show_presets);

            // Menus under their top-bar buttons, above canvas.
            // Input runs last so menu rows win their presses.
            if editor.node_editor.as_ref().is_some_and(|s| s.show_add) {
                add_node_menu(ui, editor, canvas, add_rect);
            }
            if editor.node_editor.as_ref().is_some_and(|s| s.show_presets) {
                presets_menu(ui, editor, canvas, presets_rect);
            }
            if let Some(graph) = graph {
                node_canvas_input(ui, editor, canvas, &graph, menu_was_open);
            }
        });
    if close {
        editor.close_node_editor();
    }
}

fn menu_card(ui: &mut egui::Ui, anchor: Rect, canvas: Rect, rows: usize) -> Rect {
    let width = 248.0;
    let height = rows as f32 * 48.0 + 16.0;
    let rect = Rect::from_min_size(
        pos2(
            (anchor.right() - width).clamp(canvas.left() + 8.0, canvas.right() - width - 8.0),
            canvas.top() + 8.0,
        ),
        vec2(width, height),
    );
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(RADIUS_PANEL), PANEL);
    ui.painter().rect_stroke(
        rect,
        egui::CornerRadius::same(RADIUS_PANEL),
        Stroke::new(1.0, LINE),
        StrokeKind::Inside,
    );
    rect
}

fn menu_row(ui: &mut egui::Ui, card: Rect, index: usize, label: &str) -> bool {
    let rect = Rect::from_min_size(
        pos2(card.left() + 8.0, card.top() + 8.0 + index as f32 * 48.0),
        vec2(card.width() - 16.0, 48.0),
    );
    let response = ui.interact(
        rect,
        ui.scope_id().with(("node_menu_row", label)),
        Sense::click(),
    );
    if response.hovered() || response.is_pointer_button_down_on() {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            if response.is_pointer_button_down_on() {
                ACTIVE_BG
            } else {
                HOVER
            },
        );
    }
    ui.painter().text(
        pos2(rect.left() + 14.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(15.0),
        TEXT,
    );
    response.clicked()
}

fn add_node_menu(ui: &mut egui::Ui, editor: &mut Editor, canvas: Rect, anchor: Rect) {
    let kinds: [(&str, NodeKind); 10] = [
        (
            "Color",
            NodeKind::Color {
                rgba: [0.8, 0.3, 0.2, 1.0],
            },
        ),
        ("Value", NodeKind::Value { value: 0.5 }),
        ("Mix Color", NodeKind::MixColor { factor: 0.5 }),
        (
            "Noise",
            NodeKind::Noise {
                scale: 4.0,
                detail: 4.0,
            },
        ),
        ("Gradient", NodeKind::Gradient),
        (
            "Checker",
            NodeKind::Checker {
                scale: 4.0,
                color_a: [0.85, 0.85, 0.85, 1.0],
                color_b: [0.1, 0.1, 0.1, 1.0],
            },
        ),
        ("Image Texture", NodeKind::ImageTexture),
        ("Bump", NodeKind::Bump { strength: 0.5 }),
        ("Math", NodeKind::Math { op: MathOp::Add }),
        ("Fresnel", NodeKind::Fresnel { power: 2.0 }),
    ];
    let card = menu_card(ui, anchor, canvas, kinds.len());
    for (index, (label, kind)) in kinds.into_iter().enumerate() {
        if menu_row(ui, card, index, label) {
            // Place at the canvas center in graph space, with
            // a small cascade so repeated adds do not stack.
            let (pan, zoom, count) = editor
                .node_editor
                .as_ref()
                .map(|s| (s.pan, s.zoom, 0usize))
                .unwrap_or((vec2(0.0, 0.0), 1.0, 0));
            let _ = count;
            let center = (canvas.center() - canvas.min - pan) / zoom;
            let cascade = editor
                .node_graph_mut()
                .map(|graph| (graph.nodes.len() % 5) as f32 * 28.0)
                .unwrap_or(0.0);
            let pos = [center.x - NODE_W * 0.5 + cascade, center.y - 80.0 + cascade];
            let result = editor
                .node_graph_mut()
                .map(|graph| graph.add_node(kind, pos));
            if let Some(state) = &mut editor.node_editor {
                state.show_add = false;
                state.error = match result {
                    Some(Ok(_)) => None,
                    Some(Err(error)) => Some(error),
                    None => Some("material has no node graph".to_string()),
                };
            }
            editor.node_graph_changed();
        }
    }
}

fn presets_menu(ui: &mut egui::Ui, editor: &mut Editor, canvas: Rect, anchor: Rect) {
    let card = menu_card(ui, anchor, canvas, 5);
    let labels = [
        "Marble",
        "Checker Floor",
        "Gradient",
        "From flat material",
        "Reset to flat",
    ];
    for (index, label) in labels.into_iter().enumerate() {
        if !menu_row(ui, card, index, label) {
            continue;
        }
        let material_id = editor.node_editor.as_ref().map(|s| s.material);
        if let Some(material_id) = material_id {
            match index {
                0..=2 => {
                    let graph = match index {
                        0 => NodeGraph::preset_marble(),
                        1 => NodeGraph::preset_checker_floor(),
                        _ => NodeGraph::preset_gradient(),
                    };
                    if let Some(material) = editor.scene.material_mut(material_id) {
                        material.node_graph = Some(graph);
                    }
                }
                3 => {
                    if let Some(material) = editor.scene.material(material_id).cloned() {
                        let graph = default_graph_for_material(&material);
                        if let Some(material) = editor.scene.material_mut(material_id) {
                            material.node_graph = Some(graph);
                        }
                    }
                }
                _ => {
                    if let Some(material) = editor.scene.material_mut(material_id) {
                        material.node_graph = None;
                    }
                    // Reset closes: there is no graph to edit.
                    editor.close_node_editor();
                    return;
                }
            }
        }
        if let Some(state) = &mut editor.node_editor {
            state.show_presets = false;
            state.pending = None;
        }
        editor.node_graph_changed();
    }
}

/// The canvas itself: grid, wires, node cards, and all
/// pointer handling. Widgets (sliders/color buttons) are
/// placed with `ui.put` inside node cards; everything else
/// is painter + manual hit tests, so touch targets stay
/// exactly where they are drawn.
fn node_canvas_draw(ui: &mut egui::Ui, editor: &mut Editor, canvas: Rect) -> Option<NodeGraph> {
    let material_id = editor.node_editor.as_ref().map(|s| s.material)?;
    let graph = editor
        .scene
        .material(material_id)
        .and_then(|m| m.node_graph.clone())?;
    let (pan, zoom) = editor
        .node_editor
        .as_ref()
        .map(|s| (s.pan, s.zoom))
        .unwrap_or((vec2(0.0, 0.0), 1.0));
    let painter = ui.painter().with_clip_rect(canvas);

    // Dotted grid in graph space.
    let step = 48.0 * zoom;
    if step > 12.0 {
        let start_x = canvas.left() + pan.x.rem_euclid(step);
        let start_y = canvas.top() + pan.y.rem_euclid(step);
        let mut x = start_x;
        while x < canvas.right() {
            let mut y = start_y;
            while y < canvas.bottom() {
                painter.circle_filled(pos2(x, y), 1.6, LINE);
                y += step;
            }
            x += step;
        }
    }

    // Wires under nodes.
    let node_by_id = |id: NodeId| graph.nodes.iter().find(|node| node.id == id);
    for connection in &graph.connections {
        let (Some(from), Some(to)) = (
            node_by_id(connection.from_node),
            node_by_id(connection.to_node),
        ) else {
            continue;
        };
        let from_index = from
            .kind
            .outputs()
            .iter()
            .position(|spec| spec.name == connection.from_socket);
        let to_index = to
            .kind
            .inputs()
            .iter()
            .position(|spec| spec.name == connection.to_socket);
        let (Some(from_index), Some(to_index)) = (from_index, to_index) else {
            continue;
        };
        let a = socket_pos(pan, zoom, canvas, from.pos, &from.kind, false, from_index);
        let b = socket_pos(pan, zoom, canvas, to.pos, &to.kind, true, to_index);
        let points = wire_points(a, b);
        for pair in points.windows(2) {
            painter.line_segment([pair[0], pair[1]], Stroke::new(2.5, MUTED));
        }
    }

    // Node cards.
    let mut param_changed = false;
    for node in &graph.nodes {
        let rect = node_rect(pan, zoom, canvas, node.pos, &node.kind);
        if !rect.intersects(canvas) {
            continue;
        }
        painter.rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), PANEL);
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same(RADIUS_CONTROL),
            Stroke::new(1.0, LINE),
            StrokeKind::Inside,
        );
        let header = Rect::from_min_size(rect.min, vec2(rect.width(), NODE_HEADER_H * zoom));
        painter.rect_filled(
            header,
            egui::CornerRadius {
                nw: RADIUS_CONTROL,
                ne: RADIUS_CONTROL,
                sw: 0,
                se: 0,
            },
            PANEL_2,
        );
        painter.text(
            pos2(header.left() + 14.0 * zoom, header.center().y),
            Align2::LEFT_CENTER,
            truncate(&node.name, 20),
            FontId::proportional(15.0 * zoom.max(0.75)),
            TEXT,
        );
        if !matches!(node.kind, NodeKind::Output) {
            // Delete button: 48-point target at header right.
            let delete = Rect::from_min_size(
                pos2(rect.right() - 48.0, rect.top()),
                vec2(48.0, NODE_HEADER_H * zoom),
            );
            painter.text(
                delete.center(),
                Align2::CENTER_CENTER,
                "×",
                FontId::proportional(22.0),
                MUTED,
            );
        }
        // Socket rows: inputs left, outputs right.
        for (index, spec) in node.kind.inputs().iter().enumerate() {
            let pos = socket_pos(pan, zoom, canvas, node.pos, &node.kind, true, index);
            let connected = graph
                .connections
                .iter()
                .any(|c| c.to_node == node.id && c.to_socket == spec.name);
            painter.circle_filled(
                pos,
                8.0,
                match spec.socket_type {
                    SocketType::Color => Color32::from_rgb(0xE8, 0xC8, 0x6A),
                    SocketType::Value => Color32::from_rgb(0x8A, 0xC8, 0xE8),
                },
            );
            painter.circle_stroke(
                pos,
                8.0,
                Stroke::new(2.0, if connected { ORANGE } else { BG }),
            );
            painter.text(
                pos2(pos.x + 16.0, pos.y),
                Align2::LEFT_CENTER,
                spec.name,
                FontId::proportional(13.5 * zoom.max(0.75)),
                MUTED,
            );
        }
        for (index, spec) in node.kind.outputs().iter().enumerate() {
            let pos = socket_pos(pan, zoom, canvas, node.pos, &node.kind, false, index);
            let pending = editor
                .node_editor
                .as_ref()
                .and_then(|s| s.pending.clone())
                .is_some_and(|(id, socket)| id == node.id && socket == spec.name);
            painter.circle_filled(
                pos,
                if pending { 11.0 } else { 8.0 },
                if pending {
                    ORANGE
                } else {
                    match spec.socket_type {
                        SocketType::Color => Color32::from_rgb(0xE8, 0xC8, 0x6A),
                        SocketType::Value => Color32::from_rgb(0x8A, 0xC8, 0xE8),
                    }
                },
            );
            painter.circle_stroke(pos, if pending { 11.0 } else { 8.0 }, Stroke::new(2.0, BG));
            painter.text(
                pos2(pos.x - 16.0, pos.y),
                Align2::RIGHT_CENTER,
                spec.name,
                FontId::proportional(13.5 * zoom.max(0.75)),
                if pending { ORANGE } else { MUTED },
            );
        }
        // Parameter widgets under the socket rows.
        let rows = node.kind.inputs().len().max(node.kind.outputs().len());
        let param_top = rect.top() + (NODE_HEADER_H + rows as f32 * NODE_ROW_H) * zoom;
        param_changed |= node_params(ui, editor, node.id, node.kind, rect, param_top, zoom);
    }
    if param_changed {
        editor.node_graph_changed();
    }
    Some(graph)
}

/// 48-point color swatch button at an exact rect (the Ui
/// method allocates its own size, so scope a child Ui).
fn color_button(ui: &mut egui::Ui, rect: Rect, rgba: &mut [f32; 4]) -> bool {
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect));
    child.color_edit_button_rgba_unmultiplied(rgba).changed()
}

/// Inline parameter widgets for one node. Returns changed.
/// Widgets write straight into the scene graph (session undo
/// covers the whole edit).
fn node_params(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    node_id: NodeId,
    kind: NodeKind,
    rect: Rect,
    top: f32,
    zoom: f32,
) -> bool {
    let row = |index: usize| {
        Rect::from_min_size(
            pos2(rect.left() + 12.0, top + index as f32 * NODE_ROW_H * zoom),
            vec2(rect.width() - 24.0, NODE_ROW_H * zoom),
        )
    };
    let mut changed = false;
    let mut slider = |ui: &mut egui::Ui,
                      index: usize,
                      label: &str,
                      value: &mut f32,
                      range: std::ops::RangeInclusive<f32>| {
        let area = row(index);
        ui.painter().text(
            pos2(area.left(), area.top() + 10.0),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.5),
            MUTED,
        );
        let slider_rect = Rect::from_min_size(
            pos2(area.left(), area.top() + 18.0),
            vec2(area.width(), 30.0),
        );
        changed |= ui
            .put(
                slider_rect,
                egui::Slider::new(value, range).show_value(true),
            )
            .changed();
    };
    match kind {
        NodeKind::Color { mut rgba } => {
            let area = row(0);
            ui.painter().text(
                pos2(area.left(), area.center().y),
                Align2::LEFT_CENTER,
                "Color",
                FontId::proportional(13.5),
                MUTED,
            );
            let button_rect = Rect::from_min_size(
                pos2(area.right() - 64.0, area.center().y - 24.0),
                vec2(64.0, 48.0),
            );
            if color_button(ui, button_rect, &mut rgba) {
                if let Some(graph) = editor.node_graph_mut() {
                    if let Some(node) = graph.nodes.iter_mut().find(|n| n.id == node_id) {
                        node.kind = NodeKind::Color { rgba };
                    }
                }
                changed = true;
            }
        }
        NodeKind::Value { mut value } => {
            slider(ui, 0, "Value", &mut value, -2.0..=2.0);
            if changed {
                set_node_kind(editor, node_id, NodeKind::Value { value });
            }
        }
        NodeKind::MixColor { mut factor } => {
            slider(ui, 0, "Factor", &mut factor, 0.0..=1.0);
            if changed {
                set_node_kind(editor, node_id, NodeKind::MixColor { factor });
            }
        }
        NodeKind::Noise {
            mut scale,
            mut detail,
        } => {
            slider(ui, 0, "Scale", &mut scale, 0.0..=32.0);
            let detail_changed;
            {
                let area = row(1);
                ui.painter().text(
                    pos2(area.left(), area.top() + 10.0),
                    Align2::LEFT_CENTER,
                    "Detail",
                    FontId::proportional(12.5),
                    MUTED,
                );
                let slider_rect = Rect::from_min_size(
                    pos2(area.left(), area.top() + 18.0),
                    vec2(area.width(), 30.0),
                );
                detail_changed = ui
                    .put(
                        slider_rect,
                        egui::Slider::new(&mut detail, 1.0..=8.0).show_value(true),
                    )
                    .changed();
            }
            if changed || detail_changed {
                set_node_kind(
                    editor,
                    node_id,
                    NodeKind::Noise {
                        scale: scale.clamp(0.0, 256.0),
                        detail: detail.clamp(0.0, 8.0),
                    },
                );
                changed = true;
            }
        }
        NodeKind::Checker {
            mut scale,
            mut color_a,
            mut color_b,
        } => {
            slider(ui, 0, "Scale", &mut scale, 0.0..=32.0);
            let mut colors_changed = false;
            for (index, (label, color)) in [("Color A", &mut color_a), ("Color B", &mut color_b)]
                .into_iter()
                .enumerate()
            {
                let area = row(index + 1);
                ui.painter().text(
                    pos2(area.left(), area.center().y),
                    Align2::LEFT_CENTER,
                    label,
                    FontId::proportional(13.5),
                    MUTED,
                );
                let button_rect = Rect::from_min_size(
                    pos2(area.right() - 64.0, area.center().y - 24.0),
                    vec2(64.0, 48.0),
                );
                colors_changed |= color_button(ui, button_rect, color);
            }
            if changed || colors_changed {
                set_node_kind(
                    editor,
                    node_id,
                    NodeKind::Checker {
                        scale: scale.clamp(0.0, 256.0),
                        color_a,
                        color_b,
                    },
                );
                changed = true;
            }
        }
        NodeKind::Bump { mut strength } => {
            slider(ui, 0, "Strength", &mut strength, -2.0..=2.0);
            if changed {
                set_node_kind(editor, node_id, NodeKind::Bump { strength });
            }
        }
        NodeKind::Fresnel { mut power } => {
            slider(ui, 0, "Power", &mut power, 0.0..=16.0);
            if changed {
                set_node_kind(
                    editor,
                    node_id,
                    NodeKind::Fresnel {
                        power: power.clamp(0.0, 64.0),
                    },
                );
            }
        }
        NodeKind::Math { op } => {
            let area = row(0);
            for (index, candidate) in MathOp::ALL.into_iter().enumerate() {
                let rect = Rect::from_min_size(
                    pos2(
                        area.left() + index as f32 * (area.width() * 0.5 + 4.0),
                        area.top(),
                    ),
                    vec2(area.width() * 0.5 - 4.0, 48.0),
                );
                let response = ui.interact(
                    rect,
                    ui.scope_id().with(("node_math", node_id.0, index)),
                    Sense::click(),
                );
                ui.painter()
                    .rect_filled(rect, egui::CornerRadius::same(RADIUS_CONTROL), PANEL_2);
                ui.painter().rect_stroke(
                    rect,
                    egui::CornerRadius::same(RADIUS_CONTROL),
                    Stroke::new(1.0, if op == candidate { ORANGE } else { LINE }),
                    StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    candidate.label(),
                    FontId::proportional(14.0),
                    TEXT,
                );
                if response.clicked() && op != candidate {
                    set_node_kind(editor, node_id, NodeKind::Math { op: candidate });
                    changed = true;
                }
            }
        }
        NodeKind::Output | NodeKind::Gradient | NodeKind::ImageTexture => {}
    }
    changed
}

fn set_node_kind(editor: &mut Editor, node_id: NodeId, kind: NodeKind) {
    if let Some(graph) = editor.node_graph_mut() {
        if let Some(node) = graph.nodes.iter_mut().find(|n| n.id == node_id) {
            node.kind = kind;
        }
    }
}

/// Pointer handling: pinch zoom, background pan, header
/// drag, socket taps, wire tap delete, node delete. Runs
/// after drawing so hit tests use this frame's geometry;
/// egui widgets in cards (sliders/colors) already consumed
/// their own presses — a press that started on a widget
/// must not also pan/drag, checked via `is_pointer_over_area`
/// alternatives: we only start canvas drags when the press
/// is not on a node card body below the header.
fn node_canvas_input(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    canvas: Rect,
    graph: &NodeGraph,
    menu_was_open: bool,
) {
    let (pointer_pos, pressed, released, down) = ui.input(|input| {
        (
            input.pointer.latest_pos(),
            input.pointer.primary_pressed(),
            input.pointer.primary_released(),
            input.pointer.primary_down(),
        )
    });
    // Pinch zoom (touch) / ctrl-wheel equivalent via zoom_delta.
    let zoom_delta = ui.input(|input| input.zoom_delta());
    if (zoom_delta - 1.0).abs() > f32::EPSILON {
        if let Some(state) = &mut editor.node_editor {
            state.zoom = (state.zoom * zoom_delta).clamp(ZOOM_MIN, ZOOM_MAX);
        }
    }
    let Some(pos) = pointer_pos else {
        return;
    };
    if !canvas.contains(pos)
        && editor
            .node_editor
            .as_ref()
            .is_some_and(|s| s.drag_node.is_none() && s.drag_pan.is_none())
    {
        return;
    }
    let state = editor.node_editor.as_ref().expect("checked");
    let (pan, zoom) = (state.pan, state.zoom);

    // Dragging: move node or pan.
    if down && !pressed {
        if let Some((node_id, grab_offset)) = editor.node_editor.as_ref().and_then(|s| s.drag_node)
        {
            let graph_pos = (pos - canvas.min - pan) / zoom - grab_offset;
            if let Some(graph) = editor.node_graph_mut() {
                if let Some(node) = graph.nodes.iter_mut().find(|n| n.id == node_id) {
                    node.pos = [graph_pos.x, graph_pos.y];
                }
            }
            editor.revision += 1;
            editor.mark_dirty();
            return;
        }
        if let Some(last) = editor.node_editor.as_ref().and_then(|s| s.drag_pan) {
            if let Some(state) = &mut editor.node_editor {
                state.pan += pos - last;
                state.drag_pan = Some(pos);
            }
            return;
        }
    }
    if released {
        if let Some(state) = &mut editor.node_editor {
            state.drag_node = None;
            state.drag_pan = None;
        }
        return;
    }
    if !pressed {
        return;
    }
    // Menus eat presses while open (rows interact before
    // this runs); a press that missed the card closes it.
    if menu_was_open {
        // Menu rows are interacted before this runs; if the
        // press was on a row it already acted and closed.
        // Any other press just closes.
        if let Some(state) = &mut editor.node_editor {
            // Only close when the press was not consumed by a
            // row this frame: rows set show_* false, so still
            // open here means the press missed the card.
            state.show_add = false;
            state.show_presets = false;
        }
        return;
    }

    // Socket taps first (48-point rows: hit radius 24).
    for node in graph.nodes.iter().rev() {
        for (index, spec) in node.kind.outputs().iter().enumerate() {
            let socket = socket_pos(pan, zoom, canvas, node.pos, &node.kind, false, index);
            if (pos - socket).length() <= 24.0 {
                if let Some(state) = &mut editor.node_editor {
                    let same = state
                        .pending
                        .as_ref()
                        .is_some_and(|(id, name)| *id == node.id && name == spec.name);
                    state.pending = if same {
                        None
                    } else {
                        Some((node.id, spec.name.to_string()))
                    };
                    state.error = None;
                }
                return;
            }
        }
        for (index, spec) in node.kind.inputs().iter().enumerate() {
            let socket = socket_pos(pan, zoom, canvas, node.pos, &node.kind, true, index);
            if (pos - socket).length() <= 24.0 {
                let pending = editor.node_editor.as_ref().and_then(|s| s.pending.clone());
                if let Some((from_node, from_socket)) = pending {
                    let result = editor.node_graph_mut().map(|graph| {
                        graph.add_connection(from_node, &from_socket, node.id, spec.name)
                    });
                    if let Some(state) = &mut editor.node_editor {
                        state.pending = None;
                        state.error = match result {
                            Some(Ok(())) => None,
                            Some(Err(error)) => Some(error),
                            None => Some("material has no node graph".to_string()),
                        };
                    }
                    editor.node_graph_changed();
                } else {
                    // No pending wire: tapping a connected
                    // input disconnects it.
                    let connected = graph
                        .connections
                        .iter()
                        .any(|c| c.to_node == node.id && c.to_socket == spec.name);
                    if connected {
                        if let Some(graph) = editor.node_graph_mut() {
                            graph
                                .connections
                                .retain(|c| !(c.to_node == node.id && c.to_socket == spec.name));
                        }
                        editor.node_graph_changed();
                    }
                }
                return;
            }
        }
    }
    // Node delete buttons and headers.
    for node in graph.nodes.iter().rev() {
        let rect = node_rect(pan, zoom, canvas, node.pos, &node.kind);
        if !rect.contains(pos) {
            continue;
        }
        let header = Rect::from_min_size(rect.min, vec2(rect.width(), NODE_HEADER_H * zoom));
        if header.contains(pos) {
            let delete = Rect::from_min_size(
                pos2(rect.right() - 48.0, rect.top()),
                vec2(48.0, NODE_HEADER_H * zoom),
            );
            if delete.contains(pos) && !matches!(node.kind, NodeKind::Output) {
                let result = editor
                    .node_graph_mut()
                    .map(|graph| graph.remove_node(node.id));
                if let Some(state) = &mut editor.node_editor {
                    state.pending = None;
                    state.error = match result {
                        Some(Ok(())) => None,
                        Some(Err(error)) => Some(error),
                        None => Some("material has no node graph".to_string()),
                    };
                }
                editor.node_graph_changed();
                return;
            }
            let graph_pos = (pos - canvas.min - pan) / zoom;
            if let Some(state) = &mut editor.node_editor {
                state.drag_node = Some((node.id, graph_pos - vec2(node.pos[0], node.pos[1])));
            }
            return;
        }
        // Card body: widgets own it; do not pan.
        return;
    }
    // Wire tap delete.
    for connection in &graph.connections {
        let (Some(from), Some(to)) = (
            graph.nodes.iter().find(|n| n.id == connection.from_node),
            graph.nodes.iter().find(|n| n.id == connection.to_node),
        ) else {
            continue;
        };
        let from_index = from
            .kind
            .outputs()
            .iter()
            .position(|spec| spec.name == connection.from_socket);
        let to_index = to
            .kind
            .inputs()
            .iter()
            .position(|spec| spec.name == connection.to_socket);
        let (Some(from_index), Some(to_index)) = (from_index, to_index) else {
            continue;
        };
        let a = socket_pos(pan, zoom, canvas, from.pos, &from.kind, false, from_index);
        let b = socket_pos(pan, zoom, canvas, to.pos, &to.kind, true, to_index);
        let points = wire_points(a, b);
        let near = points
            .windows(2)
            .any(|pair| point_segment_distance(pos, pair[0], pair[1]) <= 20.0);
        if near {
            let connection = connection.clone();
            if let Some(graph) = editor.node_graph_mut() {
                graph.connections.retain(|c| c != &connection);
            }
            editor.node_graph_changed();
            return;
        }
    }
    // Background: cancel pending wire, start pan.
    if let Some(state) = &mut editor.node_editor {
        state.pending = None;
        state.drag_pan = Some(pos);
    }
}
