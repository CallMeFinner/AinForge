//! Animation editor in the bottom slot: transport and key tools,
//! a dope sheet with draggable keys, and a read-only graph view.

use super::*;
use forge_core::animation::{KeyGroup, MAX_ANIMATION_FRAMES};

const LABEL_W: f32 = 104.0;
const RULER_H: f32 = 22.0;
const ZOOMS: [i32; 4] = [1, 2, 4, 8];
const ROWS: [(&str, KeyGroup); 6] = [
    ("Summary", KeyGroup::All),
    ("Location", KeyGroup::Channel(Channel::Location)),
    ("Rotation", KeyGroup::Channel(Channel::Rotation)),
    ("Scale", KeyGroup::Channel(Channel::Scale)),
    ("Bones", KeyGroup::Bones),
    ("Shape Keys", KeyGroup::Shapes),
];

/// Editor-only view state; none of it is saved in the project.
#[derive(Default)]
pub(super) struct TimelineState {
    /// Stop at the last frame instead of looping.
    pub(super) play_once: bool,
    graph: bool,
    /// Index into [`ZOOMS`].
    zoom: usize,
    view_start: i32,
    /// Selected row in [`ROWS`]; Delete and Paste act on it.
    row: usize,
    /// Key being dragged: (object, row, from, to).
    drag: Option<(ObjectId, usize, i32, i32)>,
    /// Frame whose keys Paste duplicates: (object, row, frame).
    clipboard: Option<(ObjectId, usize, i32)>,
}

impl Editor {
    pub(super) fn go_to_frame(&mut self, frame: i32) {
        let animation = &self.scene.animation;
        self.playing = false;
        self.posed_unkeyed = None;
        self.current_frame = frame.clamp(animation.frame_start, animation.frame_end) as f32;
    }

    /// Previous (`forward == false`) or next key of the row.
    pub(super) fn jump_key(&mut self, forward: bool) {
        let Some(id) = self.scene.selected else {
            return;
        };
        let frames = self
            .scene
            .animation
            .group_frames(id, ROWS[self.timeline.row].1);
        let now = self.key_frame();
        let target = if forward {
            frames.into_iter().find(|frame| *frame > now)
        } else {
            frames.into_iter().rev().find(|frame| *frame < now)
        };
        match target {
            Some(frame) => self.go_to_frame(frame),
            None => self.status = "No more keys that way".to_string(),
        }
    }

    fn move_key(&mut self, id: ObjectId, row: usize, from: i32, to: i32) {
        if from == to {
            return;
        }
        self.commit_pending_edits();
        let mut moved = 0;
        self.mutate("Move key", |scene| {
            moved = scene
                .animation
                .transfer_keys(id, ROWS[row].1, from, to, false);
        });
        self.go_to_frame(to);
        self.status = if moved > 0 {
            format!("Moved key {from} → {to}")
        } else {
            "No key was moved".to_string()
        };
    }

    fn copy_keys(&mut self) {
        let frame = self.key_frame();
        let row = self.timeline.row;
        match self.scene.selected {
            Some(id)
                if self
                    .scene
                    .animation
                    .group_frames(id, ROWS[row].1)
                    .contains(&frame) =>
            {
                self.timeline.clipboard = Some((id, row, frame));
                self.status = format!("Copied {} key at {frame}", ROWS[row].0);
            }
            _ => self.status = "No key here to copy".to_string(),
        }
    }

    /// Duplicate the copied key onto the current frame of the
    /// same object. Reads the key as it is now, not as copied.
    fn paste_keys(&mut self) {
        let Some((id, row, from)) = self.timeline.clipboard else {
            self.status = "Copy a key first".to_string();
            return;
        };
        let to = self.key_frame();
        let group = ROWS[row].1;
        if self.scene.selected != Some(id) {
            self.status = "Paste works on the object you copied from".to_string();
        } else if from == to || !self.scene.animation.group_frames(id, group).contains(&from) {
            self.status = "Move to another frame, then Paste".to_string();
        } else {
            self.commit_pending_edits();
            let mut pasted = 0;
            self.mutate("Paste key", |scene| {
                pasted = scene.animation.transfer_keys(id, group, from, to, true);
            });
            self.status = if pasted > 0 {
                format!("Pasted key {from} → {to}")
            } else {
                "Key limit reached — nothing pasted".to_string()
            };
        }
    }

    /// Delete the current frame's keys on the selected row.
    fn delete_row_key(&mut self) {
        let row = self.timeline.row;
        if row == 0 {
            self.delete_key();
            return;
        }
        let Some(id) = self.scene.selected else {
            return;
        };
        let frame = self.key_frame();
        self.commit_pending_edits();
        self.mutate("Delete key", |scene| {
            scene.animation.delete_group_at(id, ROWS[row].1, frame);
        });
        self.status = format!("Deleted {} key at {frame}", ROWS[row].0);
    }
}

pub(super) fn timeline_strip(ui: &mut egui::Ui, editor: &mut Editor) {
    // Undo/redo of the range can leave the playhead outside it.
    let (start, end) = (
        editor.scene.animation.frame_start,
        editor.scene.animation.frame_end,
    );
    editor.current_frame = editor.current_frame.clamp(start as f32, end as f32);
    ui.spacing_mut().item_spacing = vec2(6.0, 4.0);
    ui.add_space(4.0);
    toolbar(ui, "ainforge_tl_transport", |ui| transport(ui, editor));
    toolbar(ui, "ainforge_tl_settings", |ui| settings(ui, editor));
    sheet(ui, editor);
}

/// One toolbar row; scrolls sideways on narrow screens.
fn toolbar(ui: &mut egui::Ui, salt: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::ScrollArea::horizontal().id_salt(salt).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            add(ui);
        });
    });
}

fn transport(ui: &mut egui::Ui, editor: &mut Editor) {
    let animation = &editor.scene.animation;
    let (start, end) = (animation.frame_start, animation.frame_end);
    if button(ui, "|<", 48.0, true, false).clicked() {
        editor.go_to_frame(start);
    }
    if button(ui, "< Key", 56.0, true, false).clicked() {
        editor.jump_key(false);
    }
    let play = if editor.playing { "Pause" } else { "Play" };
    if button(ui, play, 76.0, true, editor.playing).clicked() {
        editor.set_playing(!editor.playing);
    }
    if button(ui, "Key >", 56.0, true, false).clicked() {
        editor.jump_key(true);
    }
    if button(ui, ">|", 48.0, true, false).clicked() {
        editor.go_to_frame(end);
    }
    ui.separator();
    if button(ui, "−", 48.0, true, false).clicked() {
        editor.go_to_frame(editor.key_frame() - 1);
    }
    ui.add_sized(
        [64.0, 48.0],
        egui::Label::new(
            egui::RichText::new(format!("F {}", editor.key_frame()))
                .size(16.0)
                .strong()
                .color(ORANGE),
        ),
    );
    if button(ui, "+", 48.0, true, false).clicked() {
        editor.go_to_frame(editor.key_frame() + 1);
    }
    ui.separator();
    let record = button(ui, "   Auto Key", 100.0, true, editor.autokey);
    ui.painter().circle_filled(
        record.rect.left_center() + vec2(14.0, 0.0),
        5.0,
        if editor.autokey {
            AXIS_COLORS[0]
        } else {
            MUTED
        },
    );
    if record.clicked() {
        editor.autokey = !editor.autokey;
        editor.status = if editor.autokey {
            "Auto Key on — dragging keys this frame".to_string()
        } else {
            "Auto Key off — pose, then Insert Key".to_string()
        };
    }
    if button(ui, "Insert Key", 96.0, true, false).clicked() {
        editor.insert_key();
    }
    let has_key = editor.scene.selected.is_some_and(|id| {
        editor
            .scene
            .animation
            .group_frames(id, ROWS[editor.timeline.row].1)
            .contains(&editor.key_frame())
    });
    if button(ui, "Delete", 70.0, has_key, false).clicked() && has_key {
        editor.delete_row_key();
    }
    if button(ui, "Copy", 60.0, has_key, false).clicked() {
        editor.copy_keys();
    }
    let can_paste = editor.timeline.clipboard.is_some();
    if button(ui, "Paste", 60.0, can_paste, false).clicked() {
        editor.paste_keys();
    }
    ui.separator();
    for (label, graph) in [("Dope", false), ("Graph", true)] {
        if button(ui, label, 64.0, true, editor.timeline.graph == graph).clicked() {
            editor.timeline.graph = graph;
        }
    }
}

fn settings(ui: &mut egui::Ui, editor: &mut Editor) {
    let frame = editor.key_frame();
    let active = editor
        .scene
        .selected
        .and_then(|id| editor.scene.animation.interpolation_at(id, frame))
        .unwrap_or(editor.key_interpolation);
    for kind in Interpolation::ALL {
        if button(ui, kind.short_label(), 72.0, true, active == kind).clicked() {
            editor.set_key_interpolation(kind);
        }
    }
    ui.separator();
    let animation = &editor.scene.animation;
    let (start, end, fps) = (animation.frame_start, animation.frame_end, animation.fps);
    for (label, value, is_start) in [("Start", start, true), ("End", end, false)] {
        ui.label(
            egui::RichText::new(format!("{label} {value}"))
                .size(13.5)
                .color(MUTED),
        );
        for (text, delta) in [("−", -10), ("+", 10)] {
            if button(ui, text, 48.0, true, false).clicked() {
                let (s, e) = if is_start {
                    (start + delta, end)
                } else {
                    (start, end + delta)
                };
                let s = s.clamp(-3600, 3600).min(e);
                let e = e.clamp(-3600, 3600).max(s).min(s + MAX_ANIMATION_FRAMES);
                editor.set_frame_range(s, e);
            }
        }
    }
    ui.separator();
    for choice in ANIMATION_FPS_CHOICES {
        if button(ui, &format!("{choice} fps"), 64.0, true, fps == choice).clicked() {
            editor.set_animation_fps(choice);
        }
    }
    let zoom = format!("Zoom {}x", ZOOMS[editor.timeline.zoom]);
    if button(ui, &zoom, 80.0, true, editor.timeline.zoom > 0).clicked() {
        editor.timeline.zoom = (editor.timeline.zoom + 1) % ZOOMS.len();
    }
    let looping = !editor.timeline.play_once;
    if button(ui, "Loop", 60.0, true, looping).clicked() {
        editor.timeline.play_once = looping;
    }
    ui.label(
        egui::RichText::new(truncate(&editor.status, 52))
            .size(13.0)
            .color(TEXT),
    );
}

/// Ruler, rows (or curves) and playhead, painted as one widget.
fn sheet(ui: &mut egui::Ui, editor: &mut Editor) {
    let size = vec2(
        ui.available_width(),
        (ui.available_height() - 4.0).max(100.0),
    );
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let animation = &editor.scene.animation;
    let (start, end) = (animation.frame_start, animation.frame_end);

    // Visible window: pages along to keep the playhead in view.
    let span = (end - start).max(1);
    let shown = (span / ZOOMS[editor.timeline.zoom]).max(8).min(span);
    let now = editor.key_frame();
    let mut first = editor.timeline.view_start;
    if now < first || now > first + shown {
        first = now - shown / 2;
    }
    let first = first.clamp(start, (end - shown).max(start));
    editor.timeline.view_start = first;

    let track = Rect::from_min_max(
        pos2(rect.left() + LABEL_W, rect.top()),
        pos2(rect.right() - 12.0, rect.bottom()),
    );
    let step = track.width() / shown as f32;
    let x_of = |frame: f32| track.left() + (frame - first as f32) * step;
    let frame_at =
        |x: f32| (first + ((x - track.left()) / step).round() as i32).clamp(first, first + shown);
    let rows_top = rect.top() + RULER_H;
    let row_h = (rect.bottom() - rows_top) / ROWS.len() as f32;

    painter.rect_filled(rect, egui::CornerRadius::ZERO, PANEL);
    // Gridlines, spaced so their numbers never collide.
    let every = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
        .into_iter()
        .find(|n| *n as f32 * step >= 44.0)
        .unwrap_or(5000);
    for frame in (first..=first + shown).filter(|f| f.rem_euclid(every) == 0) {
        let x = x_of(frame as f32);
        painter.vline(x, rows_top..=rect.bottom(), Stroke::new(1.0, LINE));
        painter.text(
            pos2(x, rect.top() + RULER_H * 0.5),
            Align2::CENTER_CENTER,
            frame.to_string(),
            FontId::proportional(12.0),
            MUTED,
        );
    }

    let id = editor
        .scene
        .selected
        .filter(|id| editor.scene.get(*id).is_some());

    // Input: tap a label to pick a row, drag a key to move it,
    // tap or drag anywhere else on the track to scrub.
    let origin = ui.input(|i| i.pointer.press_origin());
    let pointer = response.interact_pointer_pos();
    let graph = editor.timeline.graph;
    let row_at = |p: Pos2| {
        (p.y >= rows_top).then(|| (((p.y - rows_top) / row_h) as usize).min(ROWS.len() - 1))
    };
    let key_near = |editor: &Editor, id: ObjectId, row: usize, x: f32| {
        editor
            .scene
            .animation
            .group_frames(id, ROWS[row].1)
            .into_iter()
            .map(|f| (f, (x_of(f as f32) - x).abs()))
            .filter(|(_, d)| *d <= 16.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(f, _)| f)
    };
    if response.drag_started() || response.clicked() {
        editor.timeline.drag = None;
        if let Some(p) = origin.or(pointer) {
            let row = row_at(p);
            if let Some(row) = row.filter(|_| !graph || p.x < track.left()) {
                editor.timeline.row = row;
            }
            if p.x >= track.left() {
                let hit = id
                    .zip(row.filter(|_| !graph))
                    .and_then(|(id, row)| Some((id, row, key_near(editor, id, row, p.x)?)));
                match hit {
                    Some((id, row, from)) => {
                        editor.go_to_frame(from);
                        if response.drag_started() {
                            editor.timeline.drag = Some((id, row, from, from));
                        }
                    }
                    None => editor.go_to_frame(frame_at(p.x)),
                }
            }
        }
    }
    if response.dragged() {
        if let Some(p) = pointer {
            if let Some(drag) = editor.timeline.drag.as_mut() {
                drag.3 = frame_at(p.x);
            } else if origin.is_some_and(|o| o.x >= track.left()) {
                editor.go_to_frame(frame_at(p.x));
            }
        }
    }
    if response.drag_stopped() {
        if let Some((id, row, from, to)) = editor.timeline.drag.take() {
            editor.move_key(id, row, from, to);
        }
    }

    if graph {
        curves(&painter, editor, id, track, rows_top, first, shown);
    }
    let now = editor.key_frame();
    for (row, (label, group)) in ROWS.into_iter().enumerate() {
        let top = rows_top + row as f32 * row_h;
        let selected = editor.timeline.row == row;
        painter.hline(rect.x_range(), top, Stroke::new(1.0, LINE));
        painter.text(
            pos2(rect.left() + 10.0, top + row_h * 0.5),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(12.5),
            if selected { ORANGE } else { TEXT },
        );
        let Some(id) = id.filter(|_| !graph) else {
            continue;
        };
        for frame in editor.scene.animation.group_frames(id, group) {
            let shown_at = match editor.timeline.drag {
                Some((d_id, d_row, from, to)) if (d_id, d_row, from) == (id, row, frame) => to,
                _ => frame,
            };
            if shown_at < first || shown_at > first + shown {
                continue;
            }
            let c = pos2(x_of(shown_at as f32), top + row_h * 0.5);
            let r = (row_h * 0.4).min(7.0);
            painter.add(egui::Shape::convex_polygon(
                vec![
                    c + vec2(0.0, -r),
                    c + vec2(r, 0.0),
                    c + vec2(0.0, r),
                    c + vec2(-r, 0.0),
                ],
                if selected && shown_at == now {
                    TEXT
                } else {
                    ORANGE
                },
                Stroke::new(1.0, BG),
            ));
        }
    }
    painter.vline(
        x_of(editor.current_frame),
        rect.y_range(),
        Stroke::new(2.0, AXIS_COLORS[0]),
    );
    if id.is_some_and(|id| {
        editor
            .scene
            .animation
            .group_frames(id, KeyGroup::All)
            .is_empty()
    }) {
        painter.text(
            track.center(),
            Align2::CENTER_CENTER,
            "1 Pose · 2 Insert Key · 3 Move frame · 4 Pose again",
            FontId::proportional(14.0),
            ORANGE,
        );
    }
    if id.is_none() {
        painter.text(
            track.center(),
            Align2::CENTER_CENTER,
            "Select an object, then tap Insert Key",
            FontId::proportional(14.0),
            MUTED,
        );
    }
}

/// X/Y/Z curves of the selected transform row (Location when a
/// non-transform row is selected). Read only.
fn curves(
    painter: &egui::Painter,
    editor: &Editor,
    id: Option<ObjectId>,
    track: Rect,
    top: f32,
    first: i32,
    shown: i32,
) {
    let Some((id, object)) = id.and_then(|id| Some((id, editor.scene.get(id)?))) else {
        return;
    };
    let channel = match ROWS[editor.timeline.row].1 {
        KeyGroup::Channel(channel) => channel,
        _ => Channel::Location,
    };
    let samples: Vec<Vec3> = (0..=240)
        .map(|i| {
            let frame = first as f32 + shown as f32 * i as f32 / 240.0;
            let pose = editor.scene.animation.evaluate(id, frame, object.transform);
            match channel {
                Channel::Location => pose.location,
                Channel::Rotation => pose.rotation_deg,
                Channel::Scale => pose.scale,
            }
        })
        .collect();
    let low = samples.iter().fold(f32::MAX, |m, v| m.min(v.min_element()));
    let high = samples.iter().fold(f32::MIN, |m, v| m.max(v.max_element()));
    let range = (high - low).max(0.001);
    let (y_top, y_bottom) = (top + 14.0, track.bottom() - 10.0);
    for axis in 0..3 {
        let points = samples
            .iter()
            .enumerate()
            .map(|(i, v)| {
                pos2(
                    track.left() + track.width() * i as f32 / 240.0,
                    y_bottom - (v[axis] - low) / range * (y_bottom - y_top),
                )
            })
            .collect();
        painter.add(egui::Shape::line(
            points,
            Stroke::new(1.8, AXIS_COLORS[axis]),
        ));
    }
    painter.text(
        pos2(track.right(), top + 2.0),
        Align2::RIGHT_TOP,
        format!("{}  {low:.2} … {high:.2}", channel.label()),
        FontId::proportional(12.0),
        MUTED,
    );
}
