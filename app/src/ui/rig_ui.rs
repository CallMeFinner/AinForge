//! Rigging + shape keys UI (Phase 5).
//!
//! Mode model, kept to the fixed Thumb Forge slots: the top
//! pill gains a fourth segment, Rig. Inside Rig mode the
//! bottom strip (and the Rig panel) toggles Bones (edit rest
//! head/tail/parent) vs Pose (rotate + key bones). The Rig
//! right-panel works in every mode: armature/bone editing when
//! an armature is selected, binding/weights/shape keys when a
//! mesh is selected, so weight assignment can happen from
//! Edit mode where the vertex selection lives.

use super::*;
use glam::Mat4;

impl Editor {
    /// Enter Rig mode on the selected armature. A bound mesh
    /// redirects to its armature; anything else explains and
    /// opens the Rig panel (Add Armature lives there).
    pub fn enter_rig(&mut self) {
        if self.mode == Mode::Rig {
            return;
        }
        self.commit_pending_edits();
        self.gizmo_cancel();
        self.sculpt_release();
        self.sculpt_cursor = None;
        self.commit_shape_edit();
        let target = self.selected_armature().or_else(|| {
            self.selected_mesh()
                .and_then(|id| self.scene.get(id))
                .and_then(|object| object.armature_binding)
                .map(|binding| binding.armature)
                .filter(|id| self.scene.get(*id).is_some_and(|o| o.is_armature()))
        });
        let Some(id) = target else {
            self.set_panel(Some(RightPanel::Rig));
            self.status =
                "Rig needs an armature — Add Armature in the Rig panel, or select one".to_string();
            return;
        };
        self.scene.selected = Some(id);
        self.show_add = false;
        self.mode = Mode::Rig;
        self.panel = Some(RightPanel::Rig);
        self.ensure_selected_bone(id);
        self.rig_tool = match self.rig_submode {
            RigSubMode::Bones => Tool::Move,
            RigSubMode::Pose => Tool::Rotate,
        };
        self.revision += 1;
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        self.status = match self.rig_submode {
            RigSubMode::Bones => format!(
                "Rig {name} · Bones — tap a bone, drag Move/Rotate, Add Bone extends the chain"
            ),
            RigSubMode::Pose => {
                format!("Rig {name} · Pose — tap a bone, drag Rotate rings, Insert Key keys it")
            }
        };
    }

    fn ensure_selected_bone(&mut self, armature_id: ObjectId) {
        let valid = self
            .scene
            .get(armature_id)
            .and_then(|o| o.armature.as_ref())
            .is_some_and(|armature| {
                self.selected_bone
                    .is_some_and(|bone| armature.bone(bone).is_some())
            });
        if !valid {
            self.selected_bone = self
                .scene
                .get(armature_id)
                .and_then(|o| o.armature.as_ref())
                .and_then(|armature| armature.bones.first().map(|bone| bone.id));
        }
    }

    pub fn add_armature_action(&mut self) {
        if self.mode != Mode::Object {
            self.exit_edit();
        }
        self.commit_pending_edits();
        if self.scene.armatures().count() >= 64 {
            self.status = "Armature limit reached (64) — delete one first".to_string();
            return;
        }
        let mut id = None;
        self.mutate("Add Armature", |scene| {
            let new_id = scene.add_armature();
            scene.selected = Some(new_id);
            id = Some(new_id);
        });
        self.show_add = false;
        self.selected_bone = None;
        if let Some(id) = id {
            self.ensure_selected_bone(id);
        }
        self.enter_rig();
    }

    pub fn add_bone_action(&mut self) {
        let Some(id) = self.selected_armature() else {
            self.status = "Select an armature to add a bone".to_string();
            return;
        };
        self.commit_pending_edits();
        let parent = self.selected_bone;
        let (head, tail) = self
            .scene
            .get(id)
            .and_then(|o| o.armature.as_ref())
            .and_then(|armature| parent.and_then(|bone| armature.bone(bone)))
            .map(|bone| {
                let dir = (bone.tail - bone.head).normalize_or_zero();
                let dir = if dir == Vec3::ZERO { Vec3::Z } else { dir };
                (bone.tail, bone.tail + dir * bone.length().max(0.25))
            })
            .unwrap_or((Vec3::ZERO, Vec3::Z));
        let mut new_bone = None;
        self.mutate("Add Bone", |scene| {
            if let Some(armature) = scene.get_mut(id).and_then(|o| o.armature.as_mut()) {
                new_bone = armature.add_bone("Bone", head, tail, parent);
            }
        });
        match new_bone {
            Some(bone) => {
                self.selected_bone = Some(bone);
                self.status = "Bone added at the selected bone's tail".to_string();
            }
            None => {
                self.status = format!("Bone limit reached ({MAX_BONES} per armature)");
            }
        }
    }

    pub fn delete_bone_action(&mut self) {
        let (Some(id), Some(bone)) = (self.selected_armature(), self.selected_bone) else {
            self.status = "Select a bone to delete".to_string();
            return;
        };
        self.commit_pending_edits();
        let name = self.bone_name(id, bone);
        self.mutate(&format!("Delete bone {name}"), |scene| {
            if let Some(armature) = scene.get_mut(id).and_then(|o| o.armature.as_mut()) {
                armature.delete_bone(bone);
            }
            // Groups/keyframes for the bone go with it; weights
            // in other groups keep deforming.
            scene
                .animation
                .bone_tracks
                .retain(|track| !(track.armature == id && track.bone == bone));
            for object in scene.objects_mut() {
                object
                    .vertex_groups
                    .retain(|group| group.bone != Some(bone));
            }
        });
        self.selected_bone = None;
        self.ensure_selected_bone(id);
        self.status = format!("Deleted {name} — children reparented, its weights removed");
    }

    fn bone_name(&self, armature_id: ObjectId, bone: BoneId) -> String {
        self.scene
            .get(armature_id)
            .and_then(|o| o.armature.as_ref())
            .and_then(|armature| armature.bone(bone))
            .map(|bone| bone.name.clone())
            .unwrap_or_else(|| "Bone".to_string())
    }

    pub fn reset_pose_action(&mut self) {
        let Some(id) = self.selected_armature() else {
            return;
        };
        self.commit_pending_edits();
        self.mutate("Reset Pose", |scene| {
            if let Some(armature) = scene.get_mut(id).and_then(|o| o.armature.as_mut()) {
                armature.reset_pose();
            }
        });
        self.status = "Pose reset to rest bones (keyframes unchanged)".to_string();
    }

    /// Key the selected bone (or every bone) at the current
    /// frame from the pose on screen.
    pub fn key_bone_action(&mut self, all: bool) {
        let Some(id) = self.selected_armature() else {
            self.status = "Select an armature to key bones".to_string();
            return;
        };
        self.commit_pending_edits();
        let frame = self.key_frame();
        let interpolation = self.key_interpolation;
        let bones: Vec<(BoneId, Vec3)> = self
            .scene
            .get(id)
            .and_then(|o| o.armature.as_ref())
            .map(|armature| {
                armature
                    .bones
                    .iter()
                    .filter(|bone| all || Some(bone.id) == self.selected_bone)
                    .map(|bone| {
                        (
                            bone.id,
                            self.scene.bone_pose_deg(id, bone.id, self.preview_frame()),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        if bones.is_empty() {
            self.status = "Select a bone to key".to_string();
            return;
        }
        // Authored pose follows the keyed pose so leaving the
        // timeline does not snap the bone back.
        self.mutate(if all { "Key all bones" } else { "Key bone" }, |scene| {
            for (bone, rotation) in &bones {
                if let Some(bone_mut) = scene
                    .get_mut(id)
                    .and_then(|o| o.armature.as_mut())
                    .and_then(|armature| armature.bone_mut(*bone))
                {
                    bone_mut.pose_rotation_deg = *rotation;
                }
                scene
                    .animation
                    .insert_bone_key(id, *bone, frame, *rotation, interpolation);
            }
        });
        self.status = if all {
            format!("Keyed all bones at frame {frame}")
        } else {
            format!("Keyed bone at frame {frame}")
        };
    }

    /// Bind the selected mesh to `armature_id`, then give every
    /// still-unweighted vertex to the first root bone at weight
    /// 1 so the whole mesh follows the rig immediately (the
    /// user reassigns from there). Documented in the panel.
    pub fn bind_mesh_action(&mut self, mesh: ObjectId, armature_id: ObjectId) {
        self.commit_pending_edits();
        let mesh_name = self
            .scene
            .get(mesh)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        let armature_name = self
            .scene
            .get(armature_id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        let mut bound = false;
        self.mutate(&format!("Bind {mesh_name} to {armature_name}"), |scene| {
            bound = scene.bind_mesh_to_armature(mesh, armature_id);
            if !bound {
                return;
            }
            let root = scene
                .get(armature_id)
                .and_then(|o| o.armature.as_ref())
                .and_then(|armature| {
                    armature
                        .bones
                        .iter()
                        .find(|bone| bone.parent.is_none())
                        .or_else(|| armature.bones.first())
                        .map(|bone| bone.id)
                });
            if let (Some(root), Some(object)) = (root, scene.get_mut(mesh)) {
                let count = object
                    .vertex_groups
                    .first()
                    .map(|group| group.weights.len())
                    .unwrap_or(0);
                let mut unweighted: Vec<u32> = Vec::new();
                for vertex in 0..count {
                    let total: f32 = object
                        .vertex_groups
                        .iter()
                        .map(|group| group.weights.get(vertex).copied().unwrap_or(0.0))
                        .sum();
                    if total <= 0.0 {
                        unweighted.push(vertex as u32);
                    }
                }
                if let Some(group) = object
                    .vertex_groups
                    .iter_mut()
                    .find(|group| group.bone == Some(root))
                {
                    for vertex in unweighted {
                        if let Some(slot) = group.weights.get_mut(vertex as usize) {
                            *slot = 1.0;
                        }
                    }
                }
            }
        });
        self.status = if bound {
            format!(
                "{mesh_name} bound to {armature_name} — unweighted verts follow the root bone; \
                 assign weights per bone below"
            )
        } else {
            "Bind failed — select a mesh and an armature".to_string()
        };
    }

    // -- shape-key edit session ------------------------------------

    /// Start editing shape key `index` on `mesh`: the edited
    /// mesh swaps to basis+delta so Edit/Sculpt tools sculpt
    /// the key shape directly. `commit_shape_edit` (mode exit,
    /// key switch, undo landing past the session) writes
    /// delta = edited - basis and restores the basis mesh.
    pub fn begin_shape_edit(&mut self, mesh: ObjectId, index: usize, sculpt: bool) {
        self.commit_pending_edits();
        self.commit_shape_edit();
        let Some(object) = self.scene.get(mesh) else {
            return;
        };
        let Some(key) = object.shape_keys.get(index) else {
            return;
        };
        let key_name = key.name.clone();
        let deltas = key.deltas.clone();
        self.scene.selected = Some(mesh);
        self.active_shape_key = Some(index);
        let Some(edited) = self.scene.ensure_editable(mesh) else {
            self.status = "Shape keys need a mesh object".to_string();
            return;
        };
        let basis = edited.vertices.clone();
        for (vertex, delta) in edited.vertices.iter_mut().zip(&deltas) {
            *vertex += *delta;
        }
        self.shape_editing = Some((mesh, index, basis));
        self.revision += 1;
        if sculpt {
            self.enter_sculpt();
        } else {
            self.enter_edit();
        }
        // enter_edit/sculpt may refuse (hidden etc.); do not
        // leave a swapped mesh behind without a session mode.
        if !matches!(self.mode, Mode::Edit | Mode::Sculpt) {
            self.commit_shape_edit();
            return;
        }
        self.status = format!(
            "Editing shape key {key_name} — sculpt/move vertices; leaving the mode saves the key"
        );
    }

    pub fn commit_shape_edit(&mut self) {
        let Some((mesh, index, basis)) = self.shape_editing.take() else {
            return;
        };
        let Some(object) = self.scene.get_mut(mesh) else {
            return;
        };
        let Some(edited) = object.edited_mesh.as_mut() else {
            return;
        };
        if edited.vertices.len() == basis.len() {
            let deltas: Vec<Vec3> = edited
                .vertices
                .iter()
                .zip(&basis)
                .map(|(vertex, base)| *vertex - *base)
                .collect();
            edited.vertices = basis;
            if let Some(key) = object.shape_keys.get_mut(index) {
                key.deltas = deltas;
            }
        } else {
            // Topology changed mid-session: the edited mesh
            // becomes the new basis and the key restarts from
            // zero deltas rather than applying stale deltas to
            // the wrong vertices. Said out loud, never silent.
            let count = edited.vertices.len();
            if let Some(key) = object.shape_keys.get_mut(index) {
                key.deltas = vec![Vec3::ZERO; count];
            }
            self.status =
                "Topology changed while editing the key — shape baked into basis, key reset"
                    .to_string();
        }
        self.revision += 1;
        self.unsaved = true;
        self.mark_dirty();
    }

    // -- bone display / picking / gizmo ----------------------------

    /// World head/tail + frame matrix per bone of an armature.
    /// Bones sub-mode shows rest bones for the selected
    /// armature; Pose/Object show the evaluated pose.
    pub fn bone_segments(&self, armature_id: ObjectId) -> Vec<(BoneId, String, Vec3, Vec3, Mat4)> {
        let Some(object) = self.scene.get(armature_id) else {
            return Vec::new();
        };
        let Some(armature) = &object.armature else {
            return Vec::new();
        };
        let frame = self.preview_frame();
        let world = self.scene.world_matrix_at(armature_id, frame);
        let rest = armature.rest_matrices();
        let show_rest = self.mode == Mode::Rig
            && self.rig_submode == RigSubMode::Bones
            && self.scene.selected == Some(armature_id);
        if show_rest {
            return armature
                .bones
                .iter()
                .zip(&rest)
                .map(|(bone, rest_matrix)| {
                    (
                        bone.id,
                        bone.name.clone(),
                        world.transform_point3(bone.head),
                        world.transform_point3(bone.tail),
                        world * *rest_matrix,
                    )
                })
                .collect();
        }
        let pose =
            armature.pose_matrices(&|bone| self.scene.bone_pose_deg(armature_id, bone, frame));
        armature
            .bones
            .iter()
            .zip(&pose)
            .zip(&rest)
            .map(|((bone, pose_matrix), rest_matrix)| {
                let tail_local = rest_matrix.inverse().transform_point3(bone.tail);
                (
                    bone.id,
                    bone.name.clone(),
                    world.transform_point3(pose_matrix.transform_point3(Vec3::ZERO)),
                    world.transform_point3(pose_matrix.transform_point3(tail_local)),
                    world * *pose_matrix,
                )
            })
            .collect()
    }

    pub fn bone_gizmo_origin(&self, armature_id: ObjectId, bone: BoneId) -> Option<Vec3> {
        self.bone_segments(armature_id)
            .into_iter()
            .find(|(id, ..)| *id == bone)
            .map(|(_, _, head, _, _)| head)
    }

    pub fn bone_gizmo_axes(&self, armature_id: ObjectId, bone: BoneId) -> [Vec3; 3] {
        let frame = self
            .bone_segments(armature_id)
            .into_iter()
            .find(|(id, ..)| *id == bone)
            .map(|(_, _, _, _, frame)| frame)
            .unwrap_or(Mat4::IDENTITY);
        [
            frame.x_axis.truncate(),
            frame.y_axis.truncate(),
            frame.z_axis.truncate(),
        ]
        .map(|axis| {
            if axis.length() > 1e-6 {
                axis.normalize()
            } else {
                Vec3::X
            }
        })
    }

    /// Nearest bone segment within a thumb threshold.
    pub fn pick_bone(&self, pos: Pos2) -> Option<(ObjectId, BoneId)> {
        if !matches!(self.mode, Mode::Object | Mode::Rig) {
            return None;
        }
        let mut best: Option<(ObjectId, BoneId, f32)> = None;
        for object in self.scene.objects() {
            if !object.is_armature() || !self.scene.effectively_visible(object.id) {
                continue;
            }
            if self.mode == Mode::Rig && self.scene.selected != Some(object.id) {
                continue;
            }
            for (bone, _, head, tail, _) in self.bone_segments(object.id) {
                let (Some(head_screen), Some(tail_screen)) =
                    (self.project_to_screen(head), self.project_to_screen(tail))
                else {
                    continue;
                };
                if !self.viewport_rect.contains(head_screen)
                    && !self.viewport_rect.contains(tail_screen)
                {
                    continue;
                }
                let distance = segment_distance(head_screen, tail_screen, pos);
                if distance <= 36.0 && best.is_none_or(|(_, _, d)| distance < d) {
                    best = Some((object.id, bone, distance));
                }
            }
        }
        best.map(|(armature, bone, _)| (armature, bone))
    }

    pub fn set_selected_bone(&mut self, bone: Option<BoneId>) {
        self.selected_bone = bone;
    }

    pub fn rig_tap(&mut self, pos: Pos2) {
        match self.pick_bone(pos) {
            Some((armature, bone)) => {
                self.scene.selected = Some(armature);
                self.selected_bone = Some(bone);
                self.status = format!("Bone {}", self.bone_name(armature, bone));
            }
            None => {
                self.status = "Tap a bone to select it".to_string();
            }
        }
    }
}

/// Apply one bone gizmo value, recomputed from the drag-start
/// snapshot. Pose/Rotate increments the Euler component in the
/// bone rest frame; Bones/Move translates head+tail (children
/// keep their rest positions — there is no connected flag);
/// Bones/Rotate swings the tail about the head.
pub(super) fn apply_bone_drag(
    editor: &mut Editor,
    (start, start_pose): (&forge_core::Bone, Vec3),
    armature_id: ObjectId,
    bone_id: BoneId,
    tool: Tool,
    axis: usize,
    value: f32,
) {
    match (editor.rig_submode, tool) {
        (RigSubMode::Pose, Tool::Rotate) => {
            let mut rotation = start_pose;
            rotation[axis] += value;
            if let Some(bone) = editor
                .scene
                .get_mut(armature_id)
                .and_then(|o| o.armature.as_mut())
                .and_then(|armature| armature.bone_mut(bone_id))
            {
                bone.pose_rotation_deg = rotation;
            }
            if editor.show_timeline && editor.autokey {
                let key_frame = editor.key_frame();
                let interpolation = editor.key_interpolation;
                editor.scene.animation.insert_bone_key(
                    armature_id,
                    bone_id,
                    key_frame,
                    rotation,
                    interpolation,
                );
            }
        }
        (RigSubMode::Bones, Tool::Move) => {
            let axis_world = editor.bone_gizmo_axes(armature_id, bone_id)[axis];
            let world = editor.scene.world_matrix(armature_id);
            let local_delta = world.inverse().transform_vector3(axis_world * value);
            if !local_delta.is_finite() {
                return;
            }
            if let Some(bone) = editor
                .scene
                .get_mut(armature_id)
                .and_then(|o| o.armature.as_mut())
                .and_then(|armature| armature.bone_mut(bone_id))
            {
                bone.head = start.head + local_delta;
                bone.tail = start.tail + local_delta;
            }
        }
        (RigSubMode::Bones, Tool::Rotate) => {
            let rest = start.rest_matrix();
            let axis_local = [rest.x_axis, rest.y_axis, rest.z_axis][axis]
                .truncate()
                .normalize_or_zero();
            if axis_local == Vec3::ZERO {
                return;
            }
            let quat =
                glam::Quat::from_axis_angle(axis_local, value * std::f32::consts::PI / 180.0);
            if let Some(bone) = editor
                .scene
                .get_mut(armature_id)
                .and_then(|o| o.armature.as_mut())
                .and_then(|armature| armature.bone_mut(bone_id))
            {
                bone.tail = start.head + quat * (start.tail - start.head);
            }
        }
        _ => {}
    }
    editor.revision += 1;
}

/// Octahedral-ish bone display over the viewport: head to a
/// four-point ring near the head to the tail, gray bones,
/// orange selected, name label on the selected bone.
pub fn draw_bones(ui: &egui::Ui, editor: &Editor) {
    let painter = ui.painter().with_clip_rect(editor.viewport_rect);
    for object in editor.scene.objects() {
        if !object.is_armature() || !editor.scene.effectively_visible(object.id) {
            continue;
        }
        let armature_selected = editor.scene.selected == Some(object.id);
        for (bone_id, name, head, tail, frame) in editor.bone_segments(object.id) {
            let selected = armature_selected && editor.selected_bone == Some(bone_id);
            let color = if selected {
                ORANGE
            } else if armature_selected {
                TEXT
            } else {
                MUTED
            };
            let stroke = Stroke::new(if selected { 2.5 } else { 1.5 }, color);
            let length = (tail - head).length();
            let center = head + (tail - head) * 0.22;
            let radius = (length * 0.11).max(0.02);
            let x = frame.x_axis.truncate().normalize_or_zero() * radius;
            let z = frame.z_axis.truncate().normalize_or_zero() * radius;
            let ring_world = [center + x, center + z, center - x, center - z];
            let Some(head_screen) = editor.project_to_screen(head) else {
                continue;
            };
            let Some(tail_screen) = editor.project_to_screen(tail) else {
                continue;
            };
            let ring: Vec<Pos2> = ring_world
                .iter()
                .filter_map(|point| editor.project_to_screen(*point))
                .collect();
            if ring.len() == 4 {
                for point in &ring {
                    painter.line_segment([head_screen, *point], stroke);
                    painter.line_segment([tail_screen, *point], stroke);
                }
                for i in 0..4 {
                    painter.line_segment([ring[i], ring[(i + 1) % 4]], stroke);
                }
            } else {
                painter.line_segment([head_screen, tail_screen], stroke);
            }
            painter.circle_filled(head_screen, if selected { 5.0 } else { 3.5 }, color);
            if selected {
                painter.text(
                    head_screen + vec2(10.0, -10.0),
                    Align2::LEFT_BOTTOM,
                    &name,
                    FontId::proportional(13.5),
                    ORANGE,
                );
            }
        }
    }
}

fn note(editor: &mut Editor, label: &str, frame_before: &Option<Scene>) {
    let before = frame_before.clone().or_else(|| Some(editor.scene.clone()));
    editor.note_pending_change(label, &before);
}

fn vec3_row(ui: &mut egui::Ui, label: &str, value: &mut Vec3, speed: f32) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [32.0, 48.0],
            egui::Label::new(egui::RichText::new(label).size(14.0).color(MUTED)),
        );
        for component in [&mut value.x, &mut value.y, &mut value.z] {
            let response = ui.add_sized(
                [48.0, 48.0],
                egui::DragValue::new(component)
                    .speed(speed)
                    .fixed_decimals(2),
            );
            changed |= response.changed();
        }
    });
    changed
}

pub fn rig_panel(ui: &mut egui::Ui, editor: &mut Editor) {
    right_panel_slot(ui, "ainforge_rig", |ui| {
        panel_title(ui, "Rigging");
        let interacting = ui.input(|input| input.pointer.any_down())
            || ui.ctx().memory(|memory| memory.focused().is_some());
        editor.commit_pending_when_idle(interacting);
        let frame_before = if interacting || editor.pending_edit.is_some() {
            Some(editor.scene.clone())
        } else {
            None
        };
        egui::ScrollArea::vertical()
            .max_height(ui.available_height())
            .auto_shrink([false, false])
            .scroll_source(egui::scroll_area::ScrollSource::ALL)
            .show(ui, |ui| {
                // Sub-mode toggle: same control in the panel and
                // the bottom strip, so either thumb finds it.
                ui.horizontal(|ui| {
                    for (label, submode) in
                        [("Bones", RigSubMode::Bones), ("Pose", RigSubMode::Pose)]
                    {
                        if button(ui, label, 94.0, true, editor.rig_submode == submode).clicked() {
                            editor.rig_submode = submode;
                            editor.rig_tool = match submode {
                                RigSubMode::Bones => Tool::Move,
                                RigSubMode::Pose => Tool::Rotate,
                            };
                            editor.status = match submode {
                                RigSubMode::Bones => {
                                    "Bones — edit rest head/tail/parent".to_string()
                                }
                                RigSubMode::Pose => {
                                    "Pose — rotate bones, Insert Key keys them".to_string()
                                }
                            };
                        }
                    }
                });
                ui.add_space(8.0);
                if button(ui, "+ Add Armature", 196.0, true, false).clicked() {
                    editor.add_armature_action();
                    return;
                }
                ui.add_space(10.0);

                if editor.rig_submode == RigSubMode::Pose
                    && editor.selected_armature().is_none()
                    && editor.scene.objects().iter().all(|o| o.armature.is_none())
                {
                    ui.label(
                        egui::RichText::new("Add Armature first, then pose its bones.")
                            .size(15.0)
                            .strong()
                            .color(ORANGE),
                    );
                    ui.add_space(6.0);
                    if button(ui, "Add Armature first", 196.0, true, true).clicked() {
                        editor.add_armature_action();
                        return;
                    }
                    ui.add_space(10.0);
                }
                if let Some(armature_id) = editor.selected_armature() {
                    egui::CollapsingHeader::new("Bones / Pose")
                        .default_open(true)
                        .show_unindented(ui, |ui| {
                            armature_section(ui, editor, armature_id, &frame_before)
                        });
                } else if let Some(mesh) = editor.selected_mesh() {
                    egui::CollapsingHeader::new("Weights / Shape Keys")
                        .default_open(true)
                        .show_unindented(ui, |ui| mesh_section(ui, editor, mesh, &frame_before));
                } else {
                    ui.label(
                        egui::RichText::new(
                            "Select an armature to edit bones, or a mesh to bind it, \
                             assign weights, and add shape keys.",
                        )
                        .size(14.0)
                        .color(MUTED),
                    );
                }
                ui.add_space(10.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Caps: {MAX_BONES} bones · {MAX_SHAPE_KEYS} shape keys. GLB carries skin + morphs."
                    ))
                    .size(14.0)
                    .color(MUTED),
                );
            });
    });
}

fn armature_section(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    armature_id: ObjectId,
    frame_before: &Option<Scene>,
) {
    editor.ensure_selected_bone(armature_id);
    let bones: Vec<(BoneId, String, Option<BoneId>)> = editor
        .scene
        .get(armature_id)
        .and_then(|o| o.armature.as_ref())
        .map(|armature| {
            armature
                .bones
                .iter()
                .map(|bone| (bone.id, bone.name.clone(), bone.parent))
                .collect()
        })
        .unwrap_or_default();
    let depth_of = |bone: BoneId| -> usize {
        let mut depth = 0;
        let mut current = bones.iter().find(|(id, ..)| *id == bone).and_then(|b| b.2);
        while let Some(parent) = current {
            depth += 1;
            if depth > bones.len() {
                break;
            }
            current = bones
                .iter()
                .find(|(id, ..)| *id == parent)
                .and_then(|b| b.2);
        }
        depth
    };
    panel_title(ui, &format!("Bones · {}/{}", bones.len(), MAX_BONES));
    for (bone_id, name, _) in &bones {
        let indent = "  ".repeat(depth_of(*bone_id).min(6));
        if button(
            ui,
            &format!("{indent}{}", truncate(name, 20)),
            196.0,
            true,
            editor.selected_bone == Some(*bone_id),
        )
        .clicked()
        {
            editor.selected_bone = Some(*bone_id);
            editor.status = format!("Bone {name}");
        }
        ui.add_space(4.0);
    }
    ui.horizontal(|ui| {
        if button(ui, "+ Bone", 94.0, bones.len() < MAX_BONES, false).clicked() {
            editor.add_bone_action();
        }
        if button(ui, "Delete", 94.0, editor.selected_bone.is_some(), false).clicked() {
            editor.delete_bone_action();
        }
    });
    ui.add_space(10.0);

    let Some(bone_id) = editor.selected_bone else {
        return;
    };
    let Some(bone) = editor
        .scene
        .get(armature_id)
        .and_then(|o| o.armature.as_ref())
        .and_then(|armature| armature.bone(bone_id))
        .cloned()
    else {
        return;
    };
    panel_title(ui, "Selected Bone");
    if editor.bone_name_for != Some(bone_id) {
        editor.bone_name_edit = bone.name.clone();
        editor.bone_name_for = Some(bone_id);
    }
    ui.add_sized(
        [196.0, 48.0],
        egui::TextEdit::singleline(&mut editor.bone_name_edit).hint_text("Bone name"),
    );
    ui.add_space(4.0);
    if button(ui, "Rename Bone", 196.0, true, false).clicked() {
        let new_name = editor.bone_name_edit.clone();
        editor.commit_pending_edits();
        editor.mutate("Rename bone", |scene| {
            if let Some(armature) = scene.get_mut(armature_id).and_then(|o| o.armature.as_mut()) {
                armature.rename_bone(bone_id, &new_name);
            }
            // Group names follow the bone name.
            let renamed = scene
                .get(armature_id)
                .and_then(|o| o.armature.as_ref())
                .and_then(|armature| armature.bone(bone_id))
                .map(|bone| bone.name.clone());
            if let Some(renamed) = renamed {
                for object in scene.objects_mut() {
                    for group in &mut object.vertex_groups {
                        if group.bone == Some(bone_id) {
                            group.name = renamed.clone();
                        }
                    }
                }
            }
        });
        editor.bone_name_for = None;
        editor.status = "Bone renamed (weights and keys follow the bone)".to_string();
    }
    ui.add_space(8.0);
    // Parent cycle: None -> each other bone -> None. Cycles
    // are rejected by the core and reported.
    let parent_name = bone
        .parent
        .map(|parent| editor.bone_name(armature_id, parent))
        .unwrap_or_else(|| "None".to_string());
    if button(
        ui,
        &format!("Parent: {}", truncate(&parent_name, 16)),
        196.0,
        true,
        false,
    )
    .clicked()
    {
        let candidates: Vec<Option<BoneId>> = std::iter::once(None)
            .chain(
                bones
                    .iter()
                    .map(|(id, ..)| *id)
                    .filter(|id| *id != bone_id)
                    .map(Some),
            )
            .collect();
        let index = candidates
            .iter()
            .position(|candidate| *candidate == bone.parent)
            .unwrap_or(0);
        let next = candidates[(index + 1) % candidates.len()];
        editor.commit_pending_edits();
        let mut applied = false;
        editor.mutate("Bone parent", |scene| {
            if let Some(armature) = scene.get_mut(armature_id).and_then(|o| o.armature.as_mut()) {
                applied = armature.set_bone_parent(bone_id, next);
            }
        });
        editor.status = if applied {
            format!(
                "Parent: {}",
                next.map(|parent| editor.bone_name(armature_id, parent))
                    .unwrap_or_else(|| "None".to_string())
            )
        } else {
            "That parent would loop the chain — not applied".to_string()
        };
    }
    ui.add_space(8.0);
    if editor.rig_submode == RigSubMode::Bones {
        let (mut head, mut tail) = (bone.head, bone.tail);
        let changed = vec3_row(ui, "Head", &mut head, 0.02) | vec3_row(ui, "Tail", &mut tail, 0.02);
        if changed {
            if (tail - head).length() < 0.01 {
                editor.status = "Bone needs length — head and tail apart".to_string();
            } else {
                note(editor, "Edit bone", frame_before);
                if let Some(bone_mut) = editor
                    .scene
                    .get_mut(armature_id)
                    .and_then(|o| o.armature.as_mut())
                    .and_then(|armature| armature.bone_mut(bone_id))
                {
                    bone_mut.head = head;
                    bone_mut.tail = tail;
                }
            }
        }
        ui.label(
            egui::RichText::new(
                "Moving a bone does not drag its children (no connected flag). \
                 Rebinding a mesh recaptures the bind pose.",
            )
            .size(14.0)
            .color(MUTED),
        );
    } else {
        let mut rotation = editor
            .scene
            .bone_pose_deg(armature_id, bone_id, editor.preview_frame());
        if vec3_row(ui, "Rot°", &mut rotation, 0.5) {
            note(editor, "Pose bone", frame_before);
            if let Some(bone_mut) = editor
                .scene
                .get_mut(armature_id)
                .and_then(|o| o.armature.as_mut())
                .and_then(|armature| armature.bone_mut(bone_id))
            {
                bone_mut.pose_rotation_deg = rotation;
            }
            if editor.show_timeline && editor.autokey {
                let frame = editor.key_frame();
                let interpolation = editor.key_interpolation;
                editor.scene.animation.insert_bone_key(
                    armature_id,
                    bone_id,
                    frame,
                    rotation,
                    interpolation,
                );
            }
        }
        ui.horizontal(|ui| {
            if button(ui, "Key Bone", 94.0, true, false).clicked() {
                editor.key_bone_action(false);
            }
            if button(ui, "Key All", 94.0, true, false).clicked() {
                editor.key_bone_action(true);
            }
        });
        ui.add_space(4.0);
        if button(ui, "Reset Pose", 196.0, true, false).clicked() {
            editor.reset_pose_action();
        }
    }
    // Bound meshes, tap to jump to weights/shape keys.
    let bound: Vec<(ObjectId, String)> = editor
        .scene
        .objects()
        .iter()
        .filter(|object| {
            object
                .armature_binding
                .is_some_and(|binding| binding.armature == armature_id)
        })
        .map(|object| (object.id, object.name.clone()))
        .collect();
    if !bound.is_empty() {
        ui.add_space(10.0);
        panel_title(ui, "Bound Meshes");
        for (mesh, name) in bound {
            if button(ui, &truncate(&name, 22), 196.0, true, false).clicked() {
                if editor.mode == Mode::Rig {
                    editor.exit_edit();
                }
                editor.scene.selected = Some(mesh);
                editor.set_panel(Some(RightPanel::Rig));
            }
            ui.add_space(4.0);
        }
    }
}

fn mesh_section(
    ui: &mut egui::Ui,
    editor: &mut Editor,
    mesh: ObjectId,
    frame_before: &Option<Scene>,
) {
    let (binding, groups, shape_keys, has_modifiers, vertex_count) = {
        let Some(object) = editor.scene.get(mesh) else {
            return;
        };
        (
            object.armature_binding.map(|binding| binding.armature),
            object
                .vertex_groups
                .iter()
                .map(|group| (group.name.clone(), group.bone))
                .collect::<Vec<_>>(),
            object
                .shape_keys
                .iter()
                .map(|key| (key.name.clone(), key.value))
                .collect::<Vec<_>>(),
            object.has_active_modifiers(),
            object
                .base_mesh()
                .map(|base| base.vertices.len())
                .unwrap_or(0),
        )
    };
    panel_title(ui, "Armature Binding");
    let armatures: Vec<(ObjectId, String)> = editor
        .scene
        .armatures()
        .map(|object| (object.id, object.name.clone()))
        .collect();
    if armatures.is_empty() {
        ui.label(
            egui::RichText::new("No armature yet — Add Armature above, pose its bones, then bind.")
                .size(14.0)
                .color(MUTED),
        );
    }
    for (armature_id, name) in &armatures {
        let is_bound = binding == Some(*armature_id);
        if button(
            ui,
            &format!(
                "{} {}",
                if is_bound { "Bound:" } else { "Bind:" },
                truncate(name, 18)
            ),
            196.0,
            true,
            is_bound,
        )
        .clicked()
            && !is_bound
        {
            editor.bind_mesh_action(mesh, *armature_id);
            return;
        }
        ui.add_space(4.0);
    }
    if binding.is_some() {
        if button(ui, "Unbind", 196.0, true, false).clicked() {
            editor.commit_pending_edits();
            editor.mutate("Unbind mesh", |scene| {
                scene.unbind_mesh(mesh);
            });
            editor.status = "Unbound — weights are kept for a later bind".to_string();
            return;
        }
        ui.add_space(4.0);
    }
    if vertex_count > MAX_DEFORM_VERTICES {
        ui.label(
            egui::RichText::new(format!(
                "{vertex_count} verts is past the {MAX_DEFORM_VERTICES} deform cap — \
                 shape/skin preview is skipped on this mesh."
            ))
            .size(14.0)
            .color(ORANGE),
        );
        ui.add_space(6.0);
    }

    // Weights (paint-lite: exact selection, exact value).
    ui.add_space(6.0);
    panel_title(ui, "Weights");
    if groups.is_empty() {
        ui.label(
            egui::RichText::new("Bind to an armature to create one group per bone.")
                .size(14.0)
                .color(MUTED),
        );
    }
    for (name, bone) in &groups {
        if button(
            ui,
            &truncate(name, 22),
            196.0,
            true,
            bone.is_some() && editor.selected_bone == *bone,
        )
        .clicked()
        {
            editor.selected_bone = *bone;
            editor.weight_overlay = true;
            editor.revision += 1;
            editor.status = format!("Weights for {name} — blue 0, red 1");
        }
        ui.add_space(4.0);
    }
    ui.horizontal(|ui| {
        ui.add_sized(
            [64.0, 48.0],
            egui::Label::new(egui::RichText::new("Weight").size(14.0).color(MUTED)),
        );
        ui.add_sized(
            [88.0, 48.0],
            egui::Slider::new(&mut editor.weight_value, 0.0..=1.0).show_value(false),
        );
        ui.label(
            egui::RichText::new(format!("{:.2}", editor.weight_value))
                .size(14.0)
                .color(TEXT),
        );
    });
    ui.horizontal(|ui| {
        if button(
            ui,
            "Assign Sel.",
            94.0,
            editor.selected_bone.is_some(),
            false,
        )
        .clicked()
        {
            assign_weights(editor, mesh, false);
        }
        if button(
            ui,
            "Assign All",
            94.0,
            editor.selected_bone.is_some(),
            false,
        )
        .clicked()
        {
            assign_weights(editor, mesh, true);
        }
    });
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if button(ui, "Normalize", 94.0, !groups.is_empty(), false).clicked() {
            editor.commit_pending_edits();
            editor.mutate("Normalize weights", |scene| {
                scene.normalize_vertex_weights(mesh);
            });
            editor.status = "Weights normalized (top 4 bones per vertex)".to_string();
        }
        if button(ui, "Overlay", 94.0, true, editor.weight_overlay).clicked() {
            editor.weight_overlay = !editor.weight_overlay;
            editor.revision += 1;
            editor.status = if editor.weight_overlay {
                if has_modifiers {
                    "Overlay needs modifiers off — weights map to base vertices".to_string()
                } else {
                    "Weight overlay on — blue 0, green, yellow, red 1".to_string()
                }
            } else {
                "Weight overlay off".to_string()
            };
        }
    });
    ui.label(
        egui::RichText::new(
            "Assign Sel. uses the Edit-mode vertex selection. No brush: exact value, \
             exact vertices. Unweighted verts stay put in the viewport and follow \
             joint 0 in GLB.",
        )
        .size(14.0)
        .color(MUTED),
    );

    // Shape keys.
    ui.add_space(10.0);
    panel_title(
        ui,
        &format!("Shape Keys · {}/{}", shape_keys.len(), MAX_SHAPE_KEYS),
    );
    if button(ui, "Basis", 196.0, true, editor.active_shape_key.is_none()).clicked() {
        editor.commit_shape_edit();
        editor.active_shape_key = None;
    }
    ui.add_space(4.0);
    for (index, (name, value)) in shape_keys.iter().enumerate() {
        if button(
            ui,
            &format!("{}  {:.2}", truncate(name, 18), value),
            196.0,
            true,
            editor.active_shape_key == Some(index),
        )
        .clicked()
        {
            if editor.shape_editing.is_some() {
                editor.commit_shape_edit();
            }
            editor.active_shape_key = Some(index);
            editor.shape_name_for = None;
        }
        ui.add_space(4.0);
    }
    if button(
        ui,
        "+ Add Key",
        196.0,
        shape_keys.len() < MAX_SHAPE_KEYS,
        false,
    )
    .clicked()
    {
        editor.commit_pending_edits();
        editor.commit_shape_edit();
        let mut added = None;
        editor.mutate("Add shape key", |scene| {
            added = scene.add_shape_key(mesh, "Key");
        });
        editor.active_shape_key = added;
        editor.shape_name_for = None;
        editor.status = "Shape key added — Edit Key, sculpt the shape, leave the mode".to_string();
        return;
    }
    let Some(index) = editor
        .active_shape_key
        .filter(|index| *index < shape_keys.len())
    else {
        return;
    };
    let (key_name, key_value) = shape_keys[index].clone();
    ui.add_space(6.0);
    let mut value = editor
        .scene
        .shape_value_at(mesh, index, editor.preview_frame());
    ui.horizontal(|ui| {
        ui.add_sized(
            [64.0, 48.0],
            egui::Label::new(egui::RichText::new("Value").size(14.0).color(MUTED)),
        );
        let response = ui.add_sized(
            [88.0, 48.0],
            egui::Slider::new(&mut value, 0.0..=1.0).show_value(false),
        );
        ui.label(
            egui::RichText::new(format!("{value:.2}"))
                .size(14.0)
                .color(TEXT),
        );
        if response.changed() {
            note(editor, "Shape value", frame_before);
            if let Some(key) = editor
                .scene
                .get_mut(mesh)
                .and_then(|object| object.shape_keys.get_mut(index))
            {
                key.value = value.clamp(0.0, 1.0);
            }
            if editor.show_timeline && editor.autokey {
                let frame = editor.key_frame();
                let interpolation = editor.key_interpolation;
                editor.scene.animation.insert_shape_key(
                    mesh,
                    &key_name,
                    frame,
                    value,
                    interpolation,
                );
            }
        }
    });
    let editing_this = editor
        .shape_editing
        .as_ref()
        .is_some_and(|(edit_mesh, edit_index, _)| *edit_mesh == mesh && *edit_index == index);
    ui.horizontal(|ui| {
        if button(
            ui,
            if editing_this {
                "Editing…"
            } else {
                "Edit Key"
            },
            94.0,
            !editing_this,
            editing_this,
        )
        .clicked()
            && !editing_this
        {
            editor.begin_shape_edit(mesh, index, false);
            return;
        }
        if button(ui, "Sculpt Key", 94.0, !editing_this, false).clicked() && !editing_this {
            editor.begin_shape_edit(mesh, index, true);
        }
    });
    ui.add_space(4.0);
    if editor.shape_name_for != Some(index) {
        editor.shape_name_edit = key_name.clone();
        editor.shape_name_for = Some(index);
    }
    ui.add_sized(
        [196.0, 48.0],
        egui::TextEdit::singleline(&mut editor.shape_name_edit).hint_text("Key name"),
    );
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if button(ui, "Rename", 62.0, true, false).clicked() {
            let new_name = editor.shape_name_edit.clone();
            editor.commit_pending_edits();
            let mut renamed = false;
            editor.mutate("Rename shape key", |scene| {
                renamed = scene.rename_shape_key(mesh, index, &new_name);
            });
            editor.shape_name_for = None;
            editor.status = if renamed {
                "Shape key renamed (its keys follow)".to_string()
            } else {
                "Name empty or already used — not renamed".to_string()
            };
        }
        if button(ui, "Key Value", 68.0, true, false).clicked() {
            editor.commit_pending_edits();
            let frame = editor.key_frame();
            let interpolation = editor.key_interpolation;
            let value = key_value;
            let name = key_name.clone();
            editor.mutate("Key shape value", |scene| {
                scene
                    .animation
                    .insert_shape_key(mesh, &name, frame, value, interpolation);
            });
            editor.status = format!("Keyed {key_name} = {value:.2} at frame {frame}");
        }
        if button(ui, "Remove", 62.0, true, false).clicked() {
            editor.commit_pending_edits();
            if editing_this {
                editor.shape_editing = None;
            }
            editor.mutate("Remove shape key", |scene| {
                scene.remove_shape_key(mesh, index);
            });
            editor.active_shape_key = None;
            editor.shape_name_for = None;
            editor.status = format!("Removed shape key {key_name}");
        }
    });
    if has_modifiers {
        ui.label(
            egui::RichText::new(
                "Modifiers evaluate after shape + skin. GLB bakes the deformed \
                 result while modifiers are active (no skin/morph then).",
            )
            .size(14.0)
            .color(MUTED),
        );
    }
}

fn assign_weights(editor: &mut Editor, mesh: ObjectId, all: bool) {
    let Some(bone) = editor.selected_bone else {
        editor.status = "Pick a bone group first".to_string();
        return;
    };
    let vertices: Vec<u32> = if all {
        let count = editor
            .scene
            .get(mesh)
            .and_then(|object| object.base_mesh())
            .map(|base| base.vertices.len())
            .unwrap_or(0);
        (0..count as u32).collect()
    } else {
        if editor.mode != Mode::Edit || editor.scene.selected != Some(mesh) {
            editor.status =
                "Assign Sel. needs Edit mode with vertices selected on this mesh".to_string();
            return;
        }
        match editor.edit_mesh() {
            Some((_, edit_mesh)) => {
                derived_vertices(&edit_mesh, &editor.edit_selection, editor.select_mode)
                    .into_iter()
                    .collect()
            }
            None => Vec::new(),
        }
    };
    if vertices.is_empty() {
        editor.status = "No vertices selected — tap vertices in Edit mode first".to_string();
        return;
    }
    let bone_name = editor
        .scene
        .get(mesh)
        .and_then(|object| object.armature_binding)
        .map(|binding| editor.bone_name(binding.armature, bone))
        .unwrap_or_else(|| "Bone".to_string());
    let weight = editor.weight_value;
    let count = vertices.len();
    editor.commit_pending_edits();
    editor.mutate("Assign weights", |scene| {
        scene.assign_vertex_weights(mesh, bone, &bone_name, &vertices, weight);
    });
    editor.weight_overlay = true;
    editor.revision += 1;
    editor.status = format!("Weight {weight:.2} on {count} verts for {bone_name}");
}
