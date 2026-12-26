//! Undo/redo history.
//!
//! Snapshot-based on purpose: a [`Scene`] clone is small object
//! records (name, kind, transform) plus, for objects edited in
//! edit mode, their edited mesh and modifier stack. Pristine
//! primitives store no geometry (it is shared per kind), so
//! snapshots stay cheap until the user actually edits a mesh —
//! and then the snapshot is exactly what makes undo restore the
//! precise pre-edit mesh. Whole-scene before/after snapshots are
//! far less error-prone than inverse commands for every edit
//! type.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use crate::scene::Scene;

/// Oldest entries drop off past this many undo steps.
const MAX_ENTRIES: usize = 100;
/// Estimated snapshot memory budget across the undo stack.
/// Sculpting a near-cap mesh (50,000 vertices) makes each
/// entry hold two full mesh copies; 100 of those would be
/// hundreds of megabytes on a phone. Past the budget the
/// oldest entries drop first, so a big-mesh session keeps
/// fewer, still-exact undo steps instead of running the
/// phone out of memory. Small scenes never reach it and keep
/// all [`MAX_ENTRIES`] steps.
const MAX_SNAPSHOT_BYTES: usize = 96 * 1024 * 1024;

/// Rough heap size of a scene snapshot: edited meshes dominate
/// (vertices plus per-face vectors). Pristine primitives and
/// Arc-shared textures clone cheap and are not counted.
fn estimated_bytes(scene: &Scene, counted: &mut HashSet<usize>) -> usize {
    // Snapshots share mesh and UV data until one of them edits it,
    // so each shared block counts once across the whole stack.
    // Keyframes are small (frame + Vec3 + easing) but a dense
    // track set still counts against the budget.
    let mut bytes = scene.animation.key_count() * 24;
    for object in scene.objects() {
        if let Some(mesh) = &object.edited_mesh {
            if counted.insert(Arc::as_ptr(mesh) as usize) {
                bytes += mesh.vertices.len() * 12
                    + mesh
                        .faces
                        .iter()
                        .map(|face| 24 + face.len() * 4)
                        .sum::<usize>()
                    + mesh.face_materials.len() * 2;
            }
        }
        if let Some(uv) = &object.uv_map {
            if counted.insert(Arc::as_ptr(uv) as usize) {
                bytes += uv
                    .corners
                    .iter()
                    .map(|face| 24 + face.len() * 8)
                    .sum::<usize>();
            }
        }
        if let Some(colors) = &object.vertex_colors {
            bytes += colors.colors.len() * 16;
        }
    }
    bytes
}

struct Entry {
    label: String,
    before: Scene,
    after: Scene,
}

#[derive(Default)]
pub struct History {
    undo_stack: VecDeque<Entry>,
    redo_stack: Vec<Entry>,
}

impl History {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one finished edit. Always records — the caller
    /// decides whether an edit actually changed anything. A new
    /// edit clears the redo stack, as in every editor.
    pub fn record(&mut self, label: &str, before: Scene, after: Scene) {
        self.undo_stack.push_back(Entry {
            label: label.to_string(),
            before,
            after,
        });
        while self.undo_stack.len() > MAX_ENTRIES {
            self.undo_stack.pop_front();
        }
        self.trim_to_budget();
        self.redo_stack.clear();
    }

    /// Restore the scene to before the last edit. Returns the
    /// edit's label for UI feedback ("Undid Add Cube").
    pub fn undo(&mut self, scene: &mut Scene) -> Option<String> {
        let entry = self.undo_stack.pop_back()?;
        // restore_snapshot, not plain assignment: the ID counter
        // must not rewind, or the next add would reuse the undone
        // object's ID.
        scene.restore_snapshot(entry.before.clone());
        let label = entry.label.clone();
        self.redo_stack.push(entry);
        Some(label)
    }

    pub fn redo(&mut self, scene: &mut Scene) -> Option<String> {
        let entry = self.redo_stack.pop()?;
        scene.restore_snapshot(entry.after.clone());
        let label = entry.label.clone();
        self.undo_stack.push_back(entry);
        Some(label)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Replace the newest undo entry's `after` snapshot. The redo
    /// panel uses this while a slider drags: the entry keeps its
    /// original `before`, so one undo still leaves the whole drag.
    pub fn amend_last_after(&mut self, after: Scene) {
        if let Some(entry) = self.undo_stack.back_mut() {
            entry.after = after;
        }
        self.trim_to_budget();
    }

    /// Drop oldest entries until the estimated snapshot size
    /// fits the budget. The newest entry always stays, even
    /// if it alone is over budget: one exact undo beats none.
    fn trim_to_budget(&mut self) {
        // Newest first, so shared data is charged to the entries
        // that survive longest.
        let mut counted = HashSet::new();
        let mut total = 0;
        let mut keep = 0;
        for entry in self.undo_stack.iter().rev() {
            total += estimated_bytes(&entry.before, &mut counted)
                + estimated_bytes(&entry.after, &mut counted);
            if keep > 0 && total > MAX_SNAPSHOT_BYTES {
                break;
            }
            keep += 1;
        }
        while self.undo_stack.len() > keep {
            self.undo_stack.pop_front();
        }
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{ObjectId, PrimitiveKind};

    #[test]
    fn undo_redo_round_trip_add() {
        let mut scene = Scene::starter();
        let mut history = History::new();
        assert!(!history.can_undo() && !history.can_redo());
        assert_eq!(history.undo(&mut scene), None);

        let before = scene.clone();
        let added = scene.add_primitive(PrimitiveKind::Sphere);
        history.record("Add Sphere", before, scene.clone());
        assert!(history.can_undo());

        assert_eq!(history.undo(&mut scene).as_deref(), Some("Add Sphere"));
        assert!(scene.get(added).is_none());
        assert!(history.can_redo());

        assert_eq!(history.redo(&mut scene).as_deref(), Some("Add Sphere"));
        assert!(scene.get(added).is_some());
        assert!(!history.can_redo());
    }

    #[test]
    fn new_record_clears_redo() {
        let mut scene = Scene::starter();
        let mut history = History::new();
        let before = scene.clone();
        scene.add_primitive(PrimitiveKind::Cube);
        history.record("Add Cube", before, scene.clone());
        history.undo(&mut scene);
        assert!(history.can_redo());

        let before = scene.clone();
        scene.add_primitive(PrimitiveKind::Cone);
        history.record("Add Cone", before, scene.clone());
        assert!(!history.can_redo());
        assert_eq!(history.redo(&mut scene), None);
    }

    #[test]
    fn cap_drops_oldest_entries() {
        let mut scene = Scene::starter();
        let mut history = History::new();
        for n in 0..(MAX_ENTRIES + 5) {
            let before = scene.clone();
            scene.add_primitive(PrimitiveKind::Cube);
            history.record(&format!("Add {n}"), before, scene.clone());
        }
        let mut undos = 0;
        while history.undo(&mut scene).is_some() {
            undos += 1;
        }
        assert_eq!(undos, MAX_ENTRIES);
        // The 5 oldest adds survive because their entries dropped.
        assert_eq!(scene.objects().len(), 3 + 5);
    }

    #[test]
    fn byte_budget_drops_oldest_big_mesh_entries() {
        // A sculpt-sized mesh in every snapshot: the entry cap
        // alone would keep 100 copies, the byte budget must
        // trim oldest-first while the newest undo stays exact.
        use crate::edit_mesh::EditMesh;
        let mut scene = Scene::starter();
        let big = EditMesh::new(
            vec![glam::Vec3::ZERO; 50_000],
            (0..49_998).map(|i| vec![i, i + 1, i + 2]).collect(),
        );
        scene.get_mut(ObjectId(0)).unwrap().edited_mesh = Some(big.into());
        let mut history = History::new();
        for n in 0..80 {
            let before = scene.clone();
            let object = scene.get_mut(ObjectId(0)).unwrap();
            Arc::make_mut(object.edited_mesh.as_mut().unwrap()).vertices[0].x = n as f32;
            history.record(&format!("Sculpt {n}"), before, scene.clone());
        }
        let mut undos = 0;
        while history.undo(&mut scene).is_some() {
            undos += 1;
        }
        assert!(undos >= 1, "newest entry always kept");
        // Consecutive snapshots share a mesh, so about 40 distinct
        // ones fit in the budget.
        assert!(
            (30..=42).contains(&undos),
            "budget trimmed old entries, kept {undos}"
        );
    }

    #[test]
    fn amend_last_after_updates_redo_target() {
        let mut scene = Scene::starter();
        let mut history = History::new();
        let before = scene.clone();
        let added = scene.add_primitive(PrimitiveKind::Cube);
        history.record("Add Cube", before, scene.clone());

        // Slider drag in the redo panel moves the cube further.
        scene.set_world_location(added, glam::Vec3::new(9.0, 0.0, 1.0));
        history.amend_last_after(scene.clone());

        history.undo(&mut scene);
        assert!(scene.get(added).is_none());
        history.redo(&mut scene);
        assert_eq!(scene.world_location(added).x, 9.0);

        history.clear();
        assert!(!history.can_undo() && !history.can_redo());
        history.amend_last_after(scene.clone()); // no-op, must not panic
    }

    #[test]
    fn undo_then_add_gets_fresh_id() {
        let mut scene = Scene::starter();
        let mut history = History::new();

        let before = scene.clone();
        let added = scene.add_primitive(PrimitiveKind::Sphere);
        history.record("Add Sphere", before, scene.clone());

        history.undo(&mut scene);
        assert!(scene.get(added).is_none());
        let readded = scene.add_primitive(PrimitiveKind::Cone);
        assert_ne!(readded, added, "undo must not recycle the ID");
        assert_eq!(readded.0, added.0 + 1);

        // Redo/undo cycles keep the counter monotonic too.
        let before = scene.clone();
        let third = scene.add_primitive(PrimitiveKind::Cube);
        history.record("Add Cube", before, scene.clone());
        history.undo(&mut scene);
        history.redo(&mut scene);
        assert!(scene.get(third).is_some());
        history.undo(&mut scene);
        let fourth = scene.add_primitive(PrimitiveKind::Torus);
        assert!(fourth.0 > third.0, "fresh ID after redo+undo+add");
        let mut ids: Vec<u32> = scene.objects().iter().map(|o| o.id.0).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), scene.objects().len(), "IDs stay unique");
    }
    #[test]
    fn undo_restores_exact_edited_mesh_and_modifiers() {
        use crate::modifiers::Modifier;
        let mut scene = Scene::starter();
        let mut history = History::new();

        let before = scene.clone();
        scene
            .ensure_editable(ObjectId(0))
            .expect("editable")
            .extrude_faces(&[0], 1.5)
            .expect("extrude");
        scene
            .get_mut(ObjectId(0))
            .unwrap()
            .modifiers
            .push(Modifier::array(2, glam::Vec3::new(3.0, 0.0, 0.0)));
        let edited = scene
            .get(ObjectId(0))
            .unwrap()
            .edited_mesh
            .clone()
            .expect("edited");
        history.record("Extrude", before, scene.clone());

        history.undo(&mut scene);
        let object = scene.get(ObjectId(0)).unwrap();
        assert!(!object.is_edited(), "undo back to pristine");
        assert!(object.modifiers.is_empty());

        history.redo(&mut scene);
        let object = scene.get(ObjectId(0)).unwrap();
        assert_eq!(object.edited_mesh.as_ref(), Some(&edited), "exact mesh");
        assert_eq!(object.modifiers.len(), 1);
    }
}
