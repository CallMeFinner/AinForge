//! Left studio column: object tools, folded quick-add assets,
//! and the scene tree.
use super::*;
use forge_core::PrimitiveKind as P;

const ASSETS: [(&str, P); 6] = [
    ("Cube", P::Cube),
    ("Sphere", P::Sphere),
    ("Cylinder", P::Cylinder),
    ("Cone", P::Cone),
    ("Plane", P::Plane),
    ("Torus", P::Torus),
];

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor) {
    // Caller gates this on the real logical screen size; the
    // egui content rect is design-space on every device.
    egui::Panel::left("ainforge_scene_left")
        .exact_size(236.0)
        .resizable(false)
        .frame(Frame::new().fill(PANEL).inner_margin(8.0))
        .show(ui, |ui| {
            heading(ui, "SCENE");
            object_tools(ui, editor);
            egui::CollapsingHeader::new("Assets").show(ui, |ui| assets(ui, editor));
            ui.separator();
            scene_tree(ui, editor);
        });
}

/// Add, Duplicate and Delete for the scene tree below.
fn object_tools(ui: &mut egui::Ui, editor: &mut Editor) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.spacing_mut().button_padding.x = 2.0;
        let usable = editor.scene.selected.is_some();
        let size = vec2(70.0, 48.0);
        let text = |s: &str| egui::RichText::new(s.to_owned()).size(13.0).strong();
        let add = egui::Button::new(text("Add").color(BG)).fill(ORANGE);
        if ui.add(add.min_size(size)).clicked() {
            editor.show_add = !editor.show_add;
        }
        let duplicate = egui::Button::new(text("Duplicate")).min_size(size);
        if ui.add_enabled(usable, duplicate).clicked() {
            editor.duplicate_selected();
        }
        let delete = egui::Button::new(text("Delete")).min_size(size);
        if ui.add_enabled(usable, delete).clicked() {
            editor.delete_selected();
        }
    });
}

fn assets(ui: &mut egui::Ui, editor: &mut Editor) {
    let library = egui::Button::new("Library").min_size(vec2(216.0, 48.0));
    if ui.add(library).clicked() {
        editor.set_panel(Some(RightPanel::Assets));
    }
    egui::Grid::new("ainforge_quick_assets").show(ui, |ui| {
        for (index, (name, kind)) in ASSETS.into_iter().enumerate() {
            let button = egui::Button::new(name)
                .fill(BG)
                .stroke(egui::Stroke::new(1.0, LINE))
                .corner_radius(10.0)
                .min_size(vec2(104.0, 48.0));
            if ui.add(button).clicked() {
                editor.add_primitive(kind);
            }
            if index % 2 == 1 {
                ui.end_row();
            }
        }
    });
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.label(egui::RichText::new(text).size(12.0).strong().color(MUTED));
}

/// One visible tree row.
struct Row {
    id: ObjectId,
    depth: usize,
    has_children: bool,
    open: bool,
}

/// Parents first, each followed by its children unless folded.
/// An object whose parent is missing from the scene shows at
/// the top level, and so does anything unreachable from a root
/// (a parent cycle or self-parent in a damaged file), so no
/// object can vanish from the tree.
fn tree_rows(objects: &[SceneObject], folded: &BTreeSet<ObjectId>) -> Vec<Row> {
    let ids: BTreeSet<ObjectId> = objects.iter().map(|o| o.id).collect();
    let mut children: HashMap<Option<ObjectId>, Vec<ObjectId>> = HashMap::new();
    for object in objects {
        let parent = object.parent.filter(|p| ids.contains(p) && *p != object.id);
        children.entry(parent).or_default().push(object.id);
    }
    let mut rows = Vec::with_capacity(objects.len());
    // Every object the walk reaches, folded-away children
    // included, so the fallback below only seeds objects no
    // root can reach — never a child hidden by a fold.
    let mut reached: BTreeSet<ObjectId> = BTreeSet::new();
    // Roots first, then every object as a fallback seed.
    let roots = children.get(&None).cloned().unwrap_or_default();
    for seed in roots.iter().chain(objects.iter().map(|o| &o.id)) {
        if reached.contains(seed) {
            continue;
        }
        // (id, depth, shown): children of a folded parent are
        // walked but not shown.
        let mut stack = vec![(*seed, 0usize, true)];
        while let Some((id, depth, shown)) = stack.pop() {
            if !reached.insert(id) {
                continue;
            }
            let kids = children.get(&Some(id));
            let open = !folded.contains(&id);
            if shown {
                rows.push(Row {
                    id,
                    depth,
                    has_children: kids.is_some(),
                    open,
                });
            }
            if let Some(kids) = kids {
                stack.extend(
                    kids.iter()
                        .rev()
                        .map(|&kid| (kid, depth + 1, shown && open)),
                );
            }
        }
    }
    rows
}

fn scene_tree(ui: &mut egui::Ui, editor: &mut Editor) {
    // Taken out so rows can mutate the editor and the fold set
    // in the same call; put back before returning.
    let mut folded = std::mem::take(&mut editor.scene_folded);
    let rows = tree_rows(editor.scene.objects(), &folded);
    // show_rows does its own row math: no item spacing, or the
    // virtualized range drifts from the allocated rows and the
    // guide lines break between rows.
    ui.spacing_mut().item_spacing.y = 0.0;
    egui::ScrollArea::vertical()
        .auto_shrink(false)
        .show_rows(ui, 48.0, rows.len(), |ui, range| {
            for row in &rows[range] {
                tree_row(ui, editor, row, &mut folded);
            }
        });
    editor.scene_folded = folded;
}

fn tree_row(ui: &mut egui::Ui, editor: &mut Editor, row: &Row, folded: &mut BTreeSet<ObjectId>) {
    let Some((name, visible)) = editor
        .scene
        .get(row.id)
        .map(|o| (o.name.clone(), o.visible))
    else {
        return;
    };
    let size = vec2(ui.available_width(), 48.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    // Cap the indent so deep names stay readable. Fold and eye
    // are full 48-point touch targets like every other control.
    let x = rect.left() + row.depth.min(5) as f32 * 16.0;
    let fold_rect = Rect::from_min_size(pos2(x, rect.top()), vec2(48.0, 48.0));
    let eye_rect =
        Rect::from_center_size(pos2(rect.right() - 24.0, rect.center().y), vec2(48.0, 48.0));
    let eye = ui.interact(
        eye_rect,
        ui.scope_id().with(("scene_eye", row.id)),
        Sense::click(),
    );
    let fold = row.has_children.then(|| {
        ui.interact(
            fold_rect,
            ui.scope_id().with(("scene_fold", row.id)),
            Sense::click(),
        )
    });
    let selected = editor.scene.selected == Some(row.id);
    if selected || response.is_pointer_button_down_on() {
        ui.painter().rect_filled(rect, 8.0, ACTIVE_BG);
    } else if response.hovered() {
        ui.painter().rect_filled(rect, 8.0, HOVER);
    }
    // Guide lines show which parent a row belongs to.
    for level in 0..row.depth.min(5) {
        // Under the parent row's fold arrow center.
        let line_x = rect.left() + level as f32 * 16.0 + 24.0;
        ui.painter()
            .vline(line_x, rect.y_range(), Stroke::new(1.0, LINE));
    }
    if row.has_children {
        let c = fold_rect.center();
        let points = if row.open {
            vec![
                c + vec2(-6.0, -3.0),
                c + vec2(6.0, -3.0),
                c + vec2(0.0, 5.0),
            ]
        } else {
            vec![
                c + vec2(-3.0, -6.0),
                c + vec2(5.0, 0.0),
                c + vec2(-3.0, 6.0),
            ]
        };
        ui.painter()
            .add(egui::Shape::convex_polygon(points, MUTED, Stroke::NONE));
    }
    let text_clip = Rect::from_min_max(
        pos2(fold_rect.right(), rect.top()),
        pos2(eye_rect.left(), rect.bottom()),
    );
    // Truncate to the space actually left, so deep rows do not
    // hard-clip mid-glyph against the eye.
    let name_chars = ((text_clip.width() / 7.0) as usize).clamp(4, 22);
    ui.painter().with_clip_rect(text_clip).text(
        pos2(fold_rect.right(), rect.center().y),
        Align2::LEFT_CENTER,
        truncate(&name, name_chars),
        FontId::proportional(14.0),
        if selected { ORANGE } else { TEXT },
    );
    // Filled dot = visible, ring = hidden.
    if visible {
        ui.painter().circle_filled(eye_rect.center(), 5.0, MUTED);
    } else {
        let ring = egui::Stroke::new(1.5, MUTED);
        ui.painter().circle_stroke(eye_rect.center(), 5.0, ring);
    }
    if eye.clicked() {
        editor.toggle_visible(row.id);
    } else if fold.is_some_and(|f| f.clicked()) {
        if !folded.remove(&row.id) {
            folded.insert(row.id);
        }
    } else if response.clicked() {
        editor.commit_pending_edits();
        editor.scene.selected = Some(row.id);
        editor.revision += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(rows: &[Row]) -> Vec<(ObjectId, usize)> {
        rows.iter().map(|r| (r.id, r.depth)).collect()
    }

    #[test]
    fn tree_nests_children_and_fold_hides_them() {
        let mut scene = Scene::starter();
        let parent = scene.add_primitive(PrimitiveKind::Cube);
        let child = scene.add_primitive(PrimitiveKind::Sphere);
        let grandchild = scene.add_primitive(PrimitiveKind::Cone);
        scene.get_mut(child).unwrap().parent = Some(parent);
        scene.get_mut(grandchild).unwrap().parent = Some(child);

        let rows = tree_rows(scene.objects(), &BTreeSet::new());
        let pos = |id| rows.iter().position(|r| r.id == id).unwrap();
        assert_eq!(rows[pos(parent)].depth, 0);
        assert_eq!(rows[pos(child)].depth, 1);
        assert_eq!(rows[pos(grandchild)].depth, 2);
        assert!(pos(parent) < pos(child) && pos(child) < pos(grandchild));
        assert!(rows[pos(parent)].has_children);
        assert!(!rows[pos(grandchild)].has_children);

        let folded: BTreeSet<_> = [parent].into_iter().collect();
        let rows = tree_rows(scene.objects(), &folded);
        assert!(rows.iter().any(|r| r.id == parent && !r.open));
        assert!(!rows.iter().any(|r| r.id == child));
        assert!(!rows.iter().any(|r| r.id == grandchild));
    }

    #[test]
    fn tree_orphan_cycle_and_self_parent_stay_visible() {
        let mut scene = Scene::starter();
        let orphan = scene.add_primitive(PrimitiveKind::Cube);
        scene.get_mut(orphan).unwrap().parent = Some(ObjectId(9999));
        let a = scene.add_primitive(PrimitiveKind::Sphere);
        let b = scene.add_primitive(PrimitiveKind::Cone);
        scene.get_mut(a).unwrap().parent = Some(b);
        scene.get_mut(b).unwrap().parent = Some(a);
        let selfish = scene.add_primitive(PrimitiveKind::Torus);
        scene.get_mut(selfish).unwrap().parent = Some(selfish);

        let rows = tree_rows(scene.objects(), &BTreeSet::new());
        // Every object appears exactly once.
        assert_eq!(rows.len(), scene.objects().len());
        let seen: BTreeSet<_> = rows.iter().map(|r| r.id).collect();
        assert_eq!(seen.len(), rows.len());
        let depth = |id| rows.iter().find(|r| r.id == id).unwrap().depth;
        assert_eq!(depth(orphan), 0);
        assert_eq!(depth(selfish), 0);
        assert!(ids(&rows).contains(&(a, 0)) || ids(&rows).contains(&(b, 0)));

        // Folding one side of the cycle hides the other instead
        // of resurrecting it as a top-level row.
        let folded: BTreeSet<_> = [a, b].into_iter().collect();
        let rows = tree_rows(scene.objects(), &folded);
        let cycle_rows = rows.iter().filter(|r| r.id == a || r.id == b).count();
        assert_eq!(cycle_rows, 1);
    }
}
