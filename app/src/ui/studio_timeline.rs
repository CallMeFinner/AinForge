//! Compact always-visible timeline from the studio mockup:
//! transport, ruler, and key rows for the selection and camera.
use super::*;
use forge_core::animation::KeyGroup;

pub(super) fn show(ui: &mut egui::Ui, editor: &mut Editor) {
    egui::Panel::bottom("ainforge_studio_timeline")
        .exact_size(84.0)
        .resizable(false)
        .frame(Frame::new().fill(BG).inner_margin(8.0))
        .show(ui, |ui| {
            ui.horizontal_centered(|ui| {
                controls(ui, editor);
                tracks(ui, editor);
            });
        });
}

fn controls(ui: &mut egui::Ui, editor: &mut Editor) {
    let size = vec2(48.0, 48.0);
    if ui.add(egui::Button::new("|<").min_size(size)).clicked() {
        editor.jump_key(false);
    }
    let play = if editor.playing { "Pause" } else { "Play" };
    let button = egui::Button::new(egui::RichText::new(play).strong().color(BG));
    if ui
        .add(button.fill(ORANGE).min_size(vec2(60.0, 48.0)))
        .clicked()
    {
        editor.set_playing(!editor.playing);
    }
    if ui.add(egui::Button::new(">|").min_size(size)).clicked() {
        editor.jump_key(true);
    }
    let end = editor.scene.animation.frame_end;
    ui.label(egui::RichText::new(format!("Frame {} / {end}", editor.key_frame())).color(TEXT));
    let auto = egui::Button::new("Auto Key").min_size(vec2(72.0, 48.0));
    if ui.add(auto.selected(editor.autokey)).clicked() {
        editor.autokey = !editor.autokey;
    }
}

fn tracks(ui: &mut egui::Ui, editor: &mut Editor) {
    let size = vec2(ui.available_width(), 68.0);
    let (area, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let start = editor.scene.animation.frame_start;
    let end = editor.scene.animation.frame_end;
    let span = (end - start).max(1) as f32;
    let left = area.left() + 110.0;
    let width = (area.right() - 8.0 - left).max(1.0);
    let x_of = |frame: f32| left + (frame - start as f32) / span * width;

    let painter = ui.painter().with_clip_rect(area);
    let small = FontId::proportional(12.0);
    for step in 0..=6 {
        let frame = start as f32 + span * step as f32 / 6.0;
        painter.text(
            pos2(x_of(frame), area.top() + 7.0),
            Align2::CENTER_CENTER,
            format!("{frame:.0}"),
            small.clone(),
            MUTED,
        );
    }
    let camera = editor
        .scene
        .objects()
        .iter()
        .find(|o| matches!(o.kind, ObjectKind::Camera))
        .map(|o| o.id);
    let selected = editor.scene.selected.filter(|id| Some(*id) != camera);
    let blue = AXIS_COLORS[2];
    for (row, (id, color)) in [(selected, ORANGE), (camera, blue)].into_iter().enumerate() {
        let y = area.top() + 28.0 + row as f32 * 26.0;
        let track = Rect::from_min_max(pos2(left, y - 11.0), pos2(left + width, y + 11.0));
        painter.rect_filled(track, 5.0, PANEL);
        let Some(id) = id else {
            continue;
        };
        let name = editor.scene.get(id).map(|o| truncate(&o.name, 12));
        painter.text(
            pos2(left - 10.0, y),
            Align2::RIGHT_CENTER,
            name.unwrap_or_default(),
            small.clone(),
            MUTED,
        );
        for frame in editor.scene.animation.group_frames(id, KeyGroup::All) {
            let c = pos2(x_of(frame as f32), y);
            let points = vec![
                c + vec2(0.0, -7.0),
                c + vec2(7.0, 0.0),
                c + vec2(0.0, 7.0),
                c + vec2(-7.0, 0.0),
            ];
            painter.add(egui::Shape::convex_polygon(points, color, Stroke::NONE));
        }
    }
    painter.vline(
        x_of(editor.current_frame),
        area.y_range(),
        Stroke::new(2.0, AXIS_COLORS[0]),
    );
    // Tap or drag to scrub.
    if response.clicked() || response.dragged() {
        if let Some(pointer) = response.interact_pointer_pos() {
            let frame = start as f32 + (pointer.x - left) / width * span;
            editor.go_to_frame(frame.round() as i32);
        }
    }
}
