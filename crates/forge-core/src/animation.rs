//! Keyframe animation for object transforms (Phase 4).
//!
//! One track per object, three channels (location, rotation in
//! Euler degrees, scale), each a sorted list of keyframes. A
//! keyframe's interpolation shapes the segment that *starts* at
//! that key, the way desktop editors attach easing to the key
//! you set it on. Evaluation clamps outside the keyed range
//! (the first/last key holds), and a channel with no keys keeps
//! the object's authored (base) value, so keying only location
//! never fights a hand-set rotation.
//!
//! The evaluated transform is a view of the scene at a frame;
//! it never writes back into the object's base transform. The
//! editor shows the evaluated pose while the timeline is open
//! (play, scrub, and pause all stay at the current frame, like
//! Blender), and Edit/Sculpt always work on the base transform.

use glam::Vec3;

use crate::rig::BoneId;
use crate::scene::{ObjectId, Transform};

/// Frame rates the timeline offers. Stored in the project so a
/// bounce timed at 24 fps plays back at 24 fps everywhere.
pub const ANIMATION_FPS_CHOICES: [u32; 2] = [24, 30];
/// Longest timeline range, in frames. 3600 frames is 2.5
/// minutes at 24 fps — past that a phone project file and the
/// baked glTF sample stream both stop being reasonable.
pub const MAX_ANIMATION_FRAMES: i32 = 3600;
/// Keyframe cap per channel; the project validator enforces it
/// so a damaged file cannot make evaluation crawl.
pub const MAX_KEYS_PER_CHANNEL: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl Interpolation {
    pub const ALL: [Self; 4] = [Self::Linear, Self::EaseIn, Self::EaseOut, Self::EaseInOut];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::EaseIn => "Ease In",
            Self::EaseOut => "Ease Out",
            Self::EaseInOut => "Ease In/Out",
        }
    }

    /// Short label for the timeline's fixed-width toggle.
    pub fn short_label(&self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::EaseIn => "Ease In",
            Self::EaseOut => "Ease Out",
            Self::EaseInOut => "In/Out",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }

    /// Map segment progress `t` (0..=1) through the easing
    /// curve. Cubic curves: slow starts/ends read clearly even
    /// on a short bounce, where quadratic feels almost linear.
    pub fn ease(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::EaseIn => t * t * t,
            Self::EaseOut => 1.0 - (1.0 - t).powi(3),
            Self::EaseInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
                }
            }
        }
    }
}

/// Which transform component a keyframe writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Location,
    Rotation,
    Scale,
}

impl Channel {
    pub const ALL: [Self; 3] = [Self::Location, Self::Rotation, Self::Scale];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Location => "Location",
            Self::Rotation => "Rotation",
            Self::Scale => "Scale",
        }
    }

    fn value_of(&self, transform: &Transform) -> Vec3 {
        match self {
            Self::Location => transform.location,
            Self::Rotation => transform.rotation_deg,
            Self::Scale => transform.scale,
        }
    }

    fn apply_to(&self, transform: &mut Transform, value: Vec3) {
        match self {
            Self::Location => transform.location = value,
            Self::Rotation => transform.rotation_deg = value,
            Self::Scale => transform.scale = value,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe {
    pub frame: i32,
    pub value: Vec3,
    /// Easing of the segment starting at this key.
    pub interpolation: Interpolation,
}

/// All keyframes for one object. Channels stay sorted by frame
/// with at most one key per frame; insert replaces in place.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectAnimation {
    pub object: ObjectId,
    pub location: Vec<Keyframe>,
    pub rotation: Vec<Keyframe>,
    pub scale: Vec<Keyframe>,
}

impl ObjectAnimation {
    fn new(object: ObjectId) -> Self {
        Self {
            object,
            location: Vec::new(),
            rotation: Vec::new(),
            scale: Vec::new(),
        }
    }

    pub fn channel(&self, channel: Channel) -> &[Keyframe] {
        match channel {
            Channel::Location => &self.location,
            Channel::Rotation => &self.rotation,
            Channel::Scale => &self.scale,
        }
    }

    fn channel_mut(&mut self, channel: Channel) -> &mut Vec<Keyframe> {
        match channel {
            Channel::Location => &mut self.location,
            Channel::Rotation => &mut self.rotation,
            Channel::Scale => &mut self.scale,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.location.is_empty() && self.rotation.is_empty() && self.scale.is_empty()
    }

    pub fn key_count(&self) -> usize {
        self.location.len() + self.rotation.len() + self.scale.len()
    }

    /// Every frame that holds at least one key, ascending.
    /// The dope-sheet-lite list in the timeline reads this.
    pub fn key_frames(&self) -> Vec<i32> {
        let mut frames: Vec<i32> = Channel::ALL
            .iter()
            .flat_map(|channel| self.channel(*channel).iter().map(|key| key.frame))
            .collect();
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    pub fn has_key_at(&self, frame: i32) -> bool {
        Channel::ALL
            .iter()
            .any(|channel| self.channel(*channel).iter().any(|key| key.frame == frame))
    }

    fn insert(&mut self, channel: Channel, key: Keyframe) {
        let keys = self.channel_mut(channel);
        match keys.binary_search_by_key(&key.frame, |existing| existing.frame) {
            Ok(index) => keys[index] = key,
            Err(index) => {
                if keys.len() < MAX_KEYS_PER_CHANNEL {
                    keys.insert(index, key);
                }
            }
        }
    }

    fn remove_at(&mut self, channel: Channel, frame: i32) -> bool {
        let keys = self.channel_mut(channel);
        match keys.binary_search_by_key(&frame, |existing| existing.frame) {
            Ok(index) => {
                keys.remove(index);
                true
            }
            Err(_) => false,
        }
    }
}

/// Evaluate one channel at a fractional frame. `None` when the
/// channel has no keys (the base value stands).
pub(crate) fn evaluate_channel(keys: &[Keyframe], frame: f32) -> Option<Vec3> {
    let first = keys.first()?;
    if frame <= first.frame as f32 {
        return Some(first.value);
    }
    let last = keys.last().expect("non-empty checked above");
    if frame >= last.frame as f32 {
        return Some(last.value);
    }
    // Segment [a, b) containing the frame.
    let index = keys.partition_point(|key| (key.frame as f32) <= frame);
    let (a, b) = (&keys[index - 1], &keys[index]);
    let span = (b.frame - a.frame) as f32;
    let t = if span > 0.0 {
        (frame - a.frame as f32) / span
    } else {
        0.0
    };
    Some(a.value.lerp(b.value, a.interpolation.ease(t)))
}

/// Pose-rotation keys for one bone of one armature (Phase 5).
/// Values are Euler degrees in the bone rest frame, the same
/// representation as the authored pose, so interpolation and
/// easing reuse the object channels exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct BoneTrack {
    pub armature: ObjectId,
    pub bone: BoneId,
    pub rotation: Vec<Keyframe>,
}

/// Shape-key value keys for one named key on one mesh
/// (Phase 5). The key is named, not indexed, so reordering
/// keys never retargets a track; renaming a key renames its
/// track (see `Scene::rename_shape_key`). Values ride in
/// `Keyframe::value.x`, clamped 0..=1 on evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeTrack {
    pub object: ObjectId,
    pub key_name: String,
    pub values: Vec<Keyframe>,
}

fn insert_keyframe(keys: &mut Vec<Keyframe>, key: Keyframe) {
    match keys.binary_search_by_key(&key.frame, |existing| existing.frame) {
        Ok(index) => keys[index] = key,
        Err(index) => {
            if keys.len() < MAX_KEYS_PER_CHANNEL {
                keys.insert(index, key);
            }
        }
    }
}

fn remove_keyframe(keys: &mut Vec<Keyframe>, frame: i32) -> bool {
    match keys.binary_search_by_key(&frame, |existing| existing.frame) {
        Ok(index) => {
            keys.remove(index);
            true
        }
        Err(_) => false,
    }
}

/// Which keys of one object a dope-sheet row covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyGroup {
    /// Summary row: every key the object owns.
    All,
    Channel(Channel),
    Bones,
    Shapes,
}

impl KeyGroup {
    fn covers_channel(&self, channel: Channel) -> bool {
        *self == Self::All || *self == Self::Channel(channel)
    }
}

/// Move (or copy) the key at `from` to `to`, replacing any key
/// already there. Returns 1 when a key existed at `from`.
fn transfer_keyframe(keys: &mut Vec<Keyframe>, from: i32, to: i32, keep: bool) -> usize {
    let Ok(index) = keys.binary_search_by_key(&from, |key| key.frame) else {
        return 0;
    };
    if from == to {
        return 0;
    }
    let mut key = keys[index];
    // A copy into a full channel would be dropped; report it.
    if keep
        && keys.len() >= MAX_KEYS_PER_CHANNEL
        && keys.binary_search_by_key(&to, |k| k.frame).is_err()
    {
        return 0;
    }
    if !keep {
        keys.remove(index);
    }
    key.frame = to;
    insert_keyframe(keys, key);
    1
}

/// The scene's animation: timeline range, frame rate, tracks.
#[derive(Clone, Debug, PartialEq)]
pub struct Animation {
    pub fps: u32,
    pub frame_start: i32,
    pub frame_end: i32,
    pub tracks: Vec<ObjectAnimation>,
    /// Bone pose tracks (Phase 5); empty in pre-rig projects.
    pub bone_tracks: Vec<BoneTrack>,
    /// Shape-key value tracks (Phase 5).
    pub shape_tracks: Vec<ShapeTrack>,
}

impl Default for Animation {
    fn default() -> Self {
        Self {
            fps: 24,
            frame_start: 1,
            // One second-plus of bounce room by default; the
            // range fields in the timeline grow it.
            frame_end: 60,
            tracks: Vec::new(),
            bone_tracks: Vec::new(),
            shape_tracks: Vec::new(),
        }
    }
}

impl Animation {
    pub fn track(&self, object: ObjectId) -> Option<&ObjectAnimation> {
        self.tracks.iter().find(|track| track.object == object)
    }

    fn track_mut(&mut self, object: ObjectId) -> &mut ObjectAnimation {
        if let Some(index) = self.tracks.iter().position(|track| track.object == object) {
            return &mut self.tracks[index];
        }
        self.tracks.push(ObjectAnimation::new(object));
        self.tracks.last_mut().expect("just pushed")
    }

    pub fn has_keys(&self) -> bool {
        self.tracks.iter().any(|track| !track.is_empty())
            || self
                .bone_tracks
                .iter()
                .any(|track| !track.rotation.is_empty())
            || self
                .shape_tracks
                .iter()
                .any(|track| !track.values.is_empty())
    }

    pub fn key_count(&self) -> usize {
        self.tracks
            .iter()
            .map(ObjectAnimation::key_count)
            .sum::<usize>()
            + self
                .bone_tracks
                .iter()
                .map(|track| track.rotation.len())
                .sum::<usize>()
            + self
                .shape_tracks
                .iter()
                .map(|track| track.values.len())
                .sum::<usize>()
    }

    // -- bone + shape tracks (Phase 5) -------------------------

    pub fn bone_track(&self, armature: ObjectId, bone: BoneId) -> Option<&BoneTrack> {
        self.bone_tracks
            .iter()
            .find(|track| track.armature == armature && track.bone == bone)
    }

    pub fn insert_bone_key(
        &mut self,
        armature: ObjectId,
        bone: BoneId,
        frame: i32,
        rotation_deg: Vec3,
        interpolation: Interpolation,
    ) {
        if !self
            .bone_tracks
            .iter()
            .any(|track| track.armature == armature && track.bone == bone)
        {
            self.bone_tracks.push(BoneTrack {
                armature,
                bone,
                rotation: Vec::new(),
            });
        }
        let track = self
            .bone_tracks
            .iter_mut()
            .find(|track| track.armature == armature && track.bone == bone)
            .expect("just ensured");
        insert_keyframe(
            &mut track.rotation,
            Keyframe {
                frame,
                value: rotation_deg,
                interpolation,
            },
        );
    }

    /// Bone pose rotation at `frame`, or `base` (authored pose)
    /// when the bone has no keys.
    pub fn evaluate_bone(&self, armature: ObjectId, bone: BoneId, frame: f32, base: Vec3) -> Vec3 {
        self.bone_track(armature, bone)
            .and_then(|track| evaluate_channel(&track.rotation, frame))
            .unwrap_or(base)
    }

    pub fn delete_bone_keys_at(&mut self, armature: ObjectId, frame: i32) -> usize {
        let mut removed = 0;
        for track in &mut self.bone_tracks {
            if track.armature == armature && remove_keyframe(&mut track.rotation, frame) {
                removed += 1;
            }
        }
        self.bone_tracks.retain(|track| !track.rotation.is_empty());
        removed
    }

    pub fn shape_track(&self, object: ObjectId, key_name: &str) -> Option<&ShapeTrack> {
        self.shape_tracks
            .iter()
            .find(|track| track.object == object && track.key_name == key_name)
    }

    pub fn insert_shape_key(
        &mut self,
        object: ObjectId,
        key_name: &str,
        frame: i32,
        value: f32,
        interpolation: Interpolation,
    ) {
        if self.shape_track(object, key_name).is_none() {
            self.shape_tracks.push(ShapeTrack {
                object,
                key_name: key_name.to_string(),
                values: Vec::new(),
            });
        }
        let track = self
            .shape_tracks
            .iter_mut()
            .find(|track| track.object == object && track.key_name == key_name)
            .expect("just ensured");
        insert_keyframe(
            &mut track.values,
            Keyframe {
                frame,
                value: Vec3::new(value.clamp(0.0, 1.0), 0.0, 0.0),
                interpolation,
            },
        );
    }

    /// Shape-key value at `frame` (0..=1), or `base` unkeyed.
    pub fn evaluate_shape(&self, object: ObjectId, key_name: &str, frame: f32, base: f32) -> f32 {
        self.shape_track(object, key_name)
            .and_then(|track| evaluate_channel(&track.values, frame))
            .map(|value| value.x.clamp(0.0, 1.0))
            .unwrap_or(base)
    }

    pub fn delete_shape_keys_at(&mut self, object: ObjectId, frame: i32) -> usize {
        let mut removed = 0;
        for track in &mut self.shape_tracks {
            if track.object == object && remove_keyframe(&mut track.values, frame) {
                removed += 1;
            }
        }
        self.shape_tracks.retain(|track| !track.values.is_empty());
        removed
    }

    /// Key frames holding bone or shape keys for one object,
    /// for the timeline chip list next to object keys.
    pub fn rig_key_frames(&self, object: ObjectId) -> Vec<i32> {
        let mut frames: Vec<i32> = self
            .bone_tracks
            .iter()
            .filter(|track| track.armature == object)
            .flat_map(|track| track.rotation.iter().map(|key| key.frame))
            .chain(
                self.shape_tracks
                    .iter()
                    .filter(|track| track.object == object)
                    .flat_map(|track| track.values.iter().map(|key| key.frame)),
            )
            .collect();
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// Insert (or replace) keys for the given channels at
    /// `frame`, capturing `transform`'s values. The timeline's
    /// Insert Key passes all three channels — one tap keys the
    /// whole pose, which is what a thumb UI can afford; the
    /// channel list stays in the API for autokey, which keys
    /// only the channel the user just dragged.
    pub fn insert_keys(
        &mut self,
        object: ObjectId,
        frame: i32,
        transform: &Transform,
        channels: &[Channel],
        interpolation: Interpolation,
    ) {
        let track = self.track_mut(object);
        for channel in channels {
            track.insert(
                *channel,
                Keyframe {
                    frame,
                    value: channel.value_of(transform),
                    interpolation,
                },
            );
        }
    }

    /// Delete every channel's key at `frame` for one object.
    /// Returns how many keys went; an emptied track is dropped
    /// so the project file stays clean.
    pub fn delete_keys_at(&mut self, object: ObjectId, frame: i32) -> usize {
        let Some(track) = self.tracks.iter_mut().find(|track| track.object == object) else {
            return 0;
        };
        let removed = Channel::ALL
            .iter()
            .filter(|channel| track.remove_at(**channel, frame))
            .count();
        self.tracks.retain(|track| !track.is_empty());
        removed
    }

    /// Set the easing on every key at `frame` (all channels).
    /// Returns false when the object has no key there.
    pub fn set_interpolation_at(
        &mut self,
        object: ObjectId,
        frame: i32,
        interpolation: Interpolation,
    ) -> bool {
        let Some(track) = self.tracks.iter_mut().find(|track| track.object == object) else {
            return false;
        };
        let mut changed = false;
        for channel in Channel::ALL {
            for key in track.channel_mut(channel) {
                if key.frame == frame {
                    key.interpolation = interpolation;
                    changed = true;
                }
            }
        }
        changed
    }

    /// The interpolation of the first key at `frame`, for the
    /// timeline toggle to show what is already there.
    pub fn interpolation_at(&self, object: ObjectId, frame: i32) -> Option<Interpolation> {
        let transform = self.track(object).into_iter().flat_map(|track| {
            Channel::ALL
                .iter()
                .flat_map(|channel| track.channel(*channel).iter())
        });
        let bones = self
            .bone_tracks
            .iter()
            .filter(|track| track.armature == object)
            .flat_map(|track| track.rotation.iter());
        let shapes = self
            .shape_tracks
            .iter()
            .filter(|track| track.object == object)
            .flat_map(|track| track.values.iter());
        transform
            .chain(bones)
            .chain(shapes)
            .find(|key| key.frame == frame)
            .map(|key| key.interpolation)
    }

    /// Ascending key frames of one dope-sheet row.
    pub fn group_frames(&self, object: ObjectId, group: KeyGroup) -> Vec<i32> {
        let mut frames = Vec::new();
        if let Some(track) = self.track(object) {
            for channel in Channel::ALL {
                if group.covers_channel(channel) {
                    frames.extend(track.channel(channel).iter().map(|key| key.frame));
                }
            }
        }
        if matches!(group, KeyGroup::All | KeyGroup::Bones) {
            for track in self.bone_tracks.iter().filter(|t| t.armature == object) {
                frames.extend(track.rotation.iter().map(|key| key.frame));
            }
        }
        if matches!(group, KeyGroup::All | KeyGroup::Shapes) {
            for track in self.shape_tracks.iter().filter(|t| t.object == object) {
                frames.extend(track.values.iter().map(|key| key.frame));
            }
        }
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// Move a row's keys from one frame to another, or copy
    /// them when `keep` is set. Returns how many keys went.
    pub fn transfer_keys(
        &mut self,
        object: ObjectId,
        group: KeyGroup,
        from: i32,
        to: i32,
        keep: bool,
    ) -> usize {
        let mut count = 0;
        if let Some(track) = self.tracks.iter_mut().find(|t| t.object == object) {
            for channel in Channel::ALL {
                if group.covers_channel(channel) {
                    count += transfer_keyframe(track.channel_mut(channel), from, to, keep);
                }
            }
        }
        if matches!(group, KeyGroup::All | KeyGroup::Bones) {
            for track in self.bone_tracks.iter_mut().filter(|t| t.armature == object) {
                count += transfer_keyframe(&mut track.rotation, from, to, keep);
            }
        }
        if matches!(group, KeyGroup::All | KeyGroup::Shapes) {
            for track in self.shape_tracks.iter_mut().filter(|t| t.object == object) {
                count += transfer_keyframe(&mut track.values, from, to, keep);
            }
        }
        count
    }

    /// Delete one row's keys at `frame`; emptied tracks go.
    pub fn delete_group_at(&mut self, object: ObjectId, group: KeyGroup, frame: i32) -> usize {
        match group {
            KeyGroup::All => {
                self.delete_keys_at(object, frame)
                    + self.delete_bone_keys_at(object, frame)
                    + self.delete_shape_keys_at(object, frame)
            }
            KeyGroup::Bones => self.delete_bone_keys_at(object, frame),
            KeyGroup::Shapes => self.delete_shape_keys_at(object, frame),
            KeyGroup::Channel(channel) => {
                let Some(track) = self.tracks.iter_mut().find(|t| t.object == object) else {
                    return 0;
                };
                let removed = usize::from(track.remove_at(channel, frame));
                self.tracks.retain(|track| !track.is_empty());
                removed
            }
        }
    }

    /// Drop tracks for objects that no longer exist (delete).
    pub fn retain_objects(&mut self, live: &[ObjectId]) {
        self.tracks.retain(|track| live.contains(&track.object));
        self.bone_tracks
            .retain(|track| live.contains(&track.armature));
        self.shape_tracks
            .retain(|track| live.contains(&track.object));
    }

    /// Copy one object's track onto a fresh object ID
    /// (duplicate), replacing any track the copy already has.
    pub fn copy_track(&mut self, from: ObjectId, to: ObjectId) {
        self.tracks.retain(|track| track.object != to);
        if let Some(source) = self.track(from).cloned() {
            let mut copy = source;
            copy.object = to;
            if !copy.is_empty() {
                self.tracks.push(copy);
            }
        }
        // Bone/shape tracks copy too: a duplicated armature
        // keeps its pose animation (bone IDs are per-armature,
        // so they carry over unchanged).
        self.bone_tracks.retain(|track| track.armature != to);
        let bone_copies: Vec<BoneTrack> = self
            .bone_tracks
            .iter()
            .filter(|track| track.armature == from)
            .map(|track| BoneTrack {
                armature: to,
                ..track.clone()
            })
            .collect();
        self.bone_tracks.extend(bone_copies);
        self.shape_tracks.retain(|track| track.object != to);
        let shape_copies: Vec<ShapeTrack> = self
            .shape_tracks
            .iter()
            .filter(|track| track.object == from)
            .map(|track| ShapeTrack {
                object: to,
                ..track.clone()
            })
            .collect();
        self.shape_tracks.extend(shape_copies);
    }

    /// The object's transform at `frame`: keyed channels from
    /// the track, unkeyed channels from `base`.
    pub fn evaluate(&self, object: ObjectId, frame: f32, base: Transform) -> Transform {
        let Some(track) = self.track(object) else {
            return base;
        };
        let mut out = base;
        for channel in Channel::ALL {
            if let Some(value) = evaluate_channel(track.channel(channel), frame) {
                channel.apply_to(&mut out, value);
            }
        }
        out
    }

    /// Project-file invariants, shared by save and load so a
    /// file this build writes always loads. `exists` answers
    /// whether a track's object is in the scene.
    pub fn validate(&self, exists: impl Fn(ObjectId) -> bool) -> Result<(), String> {
        if !ANIMATION_FPS_CHOICES.contains(&self.fps) {
            return Err(format!(
                "animation fps {} is not one of {ANIMATION_FPS_CHOICES:?} in project",
                self.fps
            ));
        }
        if self.frame_end < self.frame_start {
            return Err("animation frame range ends before it starts in project".to_string());
        }
        if self.frame_end.saturating_sub(self.frame_start) > MAX_ANIMATION_FRAMES {
            return Err(format!(
                "animation range is over {MAX_ANIMATION_FRAMES} frames in project"
            ));
        }
        let mut seen = Vec::new();
        for track in &self.tracks {
            if seen.contains(&track.object) {
                return Err(format!(
                    "duplicate animation track for object {} in project",
                    track.object.0
                ));
            }
            seen.push(track.object);
            if !exists(track.object) {
                return Err(format!(
                    "animation track points at missing object {} in project",
                    track.object.0
                ));
            }
            for channel in Channel::ALL {
                let keys = track.channel(channel);
                if keys.len() > MAX_KEYS_PER_CHANNEL {
                    return Err(format!(
                        "object {} {} channel has over {MAX_KEYS_PER_CHANNEL} keys in project",
                        track.object.0,
                        channel.label()
                    ));
                }
                for pair in keys.windows(2) {
                    if pair[1].frame <= pair[0].frame {
                        return Err(format!(
                            "object {} {} keys are not in frame order in project",
                            track.object.0,
                            channel.label()
                        ));
                    }
                }
                for key in keys {
                    if !key.value.is_finite() {
                        return Err(format!(
                            "object {} {} key at frame {} is not finite in project",
                            track.object.0,
                            channel.label(),
                            key.frame
                        ));
                    }
                    if channel == Channel::Scale
                        && (key.value.x <= 0.0 || key.value.y <= 0.0 || key.value.z <= 0.0)
                    {
                        return Err(format!(
                            "object {} scale key at frame {} is not positive in project",
                            track.object.0, key.frame
                        ));
                    }
                }
            }
        }
        // Bone/shape tracks: objects exist, keys ordered,
        // finite, shape values in slider range. Bone/key
        // existence itself is checked by the project validator,
        // which can see the armature and mesh.
        for track in &self.bone_tracks {
            if !exists(track.armature) {
                return Err(format!(
                    "bone track points at missing object {} in project",
                    track.armature.0
                ));
            }
            validate_key_list(&track.rotation, "bone")?;
        }
        for track in &self.shape_tracks {
            if !exists(track.object) {
                return Err(format!(
                    "shape track points at missing object {} in project",
                    track.object.0
                ));
            }
            validate_key_list(&track.values, "shape")?;
            for key in &track.values {
                if !(0.0..=1.0).contains(&key.value.x) {
                    return Err(format!(
                        "shape key {:?} value at frame {} is outside 0..=1 in project",
                        track.key_name, key.frame
                    ));
                }
            }
        }
        Ok(())
    }
}

fn validate_key_list(keys: &[Keyframe], what: &str) -> Result<(), String> {
    if keys.len() > MAX_KEYS_PER_CHANNEL {
        return Err(format!(
            "{what} channel has over {MAX_KEYS_PER_CHANNEL} keys in project"
        ));
    }
    for pair in keys.windows(2) {
        if pair[1].frame <= pair[0].frame {
            return Err(format!("{what} keys are not in frame order in project"));
        }
    }
    for key in keys {
        if !key.value.is_finite() {
            return Err(format!(
                "{what} key at frame {} is not finite in project",
                key.frame
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform_at(location: Vec3) -> Transform {
        Transform::at(location)
    }

    #[test]
    fn easing_curves_hit_their_values() {
        assert_eq!(Interpolation::Linear.ease(0.25), 0.25);
        assert!((Interpolation::EaseIn.ease(0.5) - 0.125).abs() < 1e-6);
        assert!((Interpolation::EaseOut.ease(0.5) - 0.875).abs() < 1e-6);
        assert!((Interpolation::EaseInOut.ease(0.5) - 0.5).abs() < 1e-6);
        assert!((Interpolation::EaseInOut.ease(0.25) - 0.0625).abs() < 1e-6);
        for kind in Interpolation::ALL {
            assert_eq!(kind.ease(0.0), 0.0);
            assert_eq!(kind.ease(1.0), 1.0);
            assert_eq!(Interpolation::from_label(kind.label()), Some(kind));
        }
    }

    #[test]
    fn linear_and_eased_scrub_evaluation() {
        let mut animation = Animation::default();
        let cube = ObjectId(0);
        animation.insert_keys(
            cube,
            1,
            &transform_at(Vec3::new(0.0, 0.0, 1.0)),
            &Channel::ALL,
            Interpolation::Linear,
        );
        animation.insert_keys(
            cube,
            13,
            &transform_at(Vec3::new(0.0, 0.0, 5.0)),
            &Channel::ALL,
            Interpolation::Linear,
        );
        let base = Transform::default();
        // Midpoint of a linear segment is the average.
        assert_eq!(animation.evaluate(cube, 7.0, base).location.z, 3.0);
        // Outside the keyed range the end keys hold.
        assert_eq!(animation.evaluate(cube, -10.0, base).location.z, 1.0);
        assert_eq!(animation.evaluate(cube, 99.0, base).location.z, 5.0);
        // Ease-out on the first key: halfway through the
        // segment the value is already 87.5% across.
        assert!(animation.set_interpolation_at(cube, 1, Interpolation::EaseOut));
        let z = animation.evaluate(cube, 7.0, base).location.z;
        assert!((z - 4.5).abs() < 1e-5, "ease-out midpoint z {z}");
        assert_eq!(
            animation.interpolation_at(cube, 1),
            Some(Interpolation::EaseOut)
        );
    }

    #[test]
    fn unkeyed_channels_keep_the_base_transform() {
        let mut animation = Animation::default();
        let cube = ObjectId(0);
        let mut posed = transform_at(Vec3::new(2.0, 0.0, 1.0));
        posed.rotation_deg = Vec3::new(0.0, 0.0, 45.0);
        animation.insert_keys(cube, 1, &posed, &[Channel::Location], Interpolation::Linear);
        let base = Transform {
            rotation_deg: Vec3::new(0.0, 0.0, 10.0),
            scale: Vec3::splat(2.0),
            ..Transform::default()
        };
        let out = animation.evaluate(cube, 1.0, base);
        assert_eq!(out.location.x, 2.0);
        assert_eq!(out.rotation_deg.z, 10.0, "rotation was not keyed");
        assert_eq!(out.scale, Vec3::splat(2.0));
        // No track at all: the base passes through untouched.
        assert_eq!(animation.evaluate(ObjectId(9), 1.0, base), base);
    }

    #[test]
    fn insert_replaces_delete_and_key_list() {
        let mut animation = Animation::default();
        let cube = ObjectId(0);
        for frame in [1, 12, 24] {
            animation.insert_keys(
                cube,
                frame,
                &transform_at(Vec3::new(frame as f32, 0.0, 0.0)),
                &Channel::ALL,
                Interpolation::Linear,
            );
        }
        // Re-inserting at a frame replaces, never duplicates.
        animation.insert_keys(
            cube,
            12,
            &transform_at(Vec3::new(99.0, 0.0, 0.0)),
            &Channel::ALL,
            Interpolation::EaseIn,
        );
        let track = animation.track(cube).expect("track");
        assert_eq!(track.key_frames(), vec![1, 12, 24]);
        assert_eq!(track.key_count(), 9);
        assert_eq!(
            animation
                .evaluate(cube, 12.0, Transform::default())
                .location
                .x,
            99.0
        );
        assert_eq!(animation.delete_keys_at(cube, 12), 3);
        assert_eq!(animation.track(cube).unwrap().key_frames(), vec![1, 24]);
        assert_eq!(animation.delete_keys_at(cube, 12), 0, "already gone");
        // Deleting the last keys drops the track entirely.
        animation.delete_keys_at(cube, 1);
        animation.delete_keys_at(cube, 24);
        assert!(animation.track(cube).is_none());
        assert!(!animation.has_keys());
    }

    #[test]
    fn copy_and_retain_tracks() {
        let mut animation = Animation::default();
        animation.insert_keys(
            ObjectId(0),
            1,
            &Transform::default(),
            &Channel::ALL,
            Interpolation::Linear,
        );
        animation.copy_track(ObjectId(0), ObjectId(5));
        assert_eq!(animation.track(ObjectId(5)).unwrap().key_count(), 3);
        animation.retain_objects(&[ObjectId(5)]);
        assert!(animation.track(ObjectId(0)).is_none());
        assert!(animation.track(ObjectId(5)).is_some());
    }

    #[test]
    fn validation_rejects_bad_animation() {
        let mut animation = Animation {
            fps: 60,
            ..Animation::default()
        };
        assert!(animation.validate(|_| true).is_err(), "fps choice");
        animation.fps = 30;
        animation.frame_end = animation.frame_start - 1;
        assert!(animation.validate(|_| true).is_err(), "range order");
        animation.frame_end = animation.frame_start + MAX_ANIMATION_FRAMES + 1;
        assert!(animation.validate(|_| true).is_err(), "range length");
        animation.frame_end = 60;
        animation.insert_keys(
            ObjectId(0),
            1,
            &Transform::default(),
            &Channel::ALL,
            Interpolation::Linear,
        );
        assert!(animation.validate(|id| id == ObjectId(0)).is_ok());
        assert!(
            animation.validate(|_| false).is_err(),
            "track object must exist"
        );
        // A non-positive scale key is damage, like a bad scale.
        let bad_scale = Transform {
            scale: Vec3::new(0.0, 1.0, 1.0),
            ..Transform::default()
        };
        animation.insert_keys(
            ObjectId(0),
            2,
            &bad_scale,
            &[Channel::Scale],
            Interpolation::Linear,
        );
        assert!(animation.validate(|_| true).is_err(), "scale key");
    }

    #[test]
    fn bone_and_shape_key_interpolation() {
        let mut animation = Animation::default();
        let armature = ObjectId(3);
        let bone = BoneId(0);
        animation.insert_bone_key(armature, bone, 1, Vec3::ZERO, Interpolation::Linear);
        animation.insert_bone_key(
            armature,
            bone,
            13,
            Vec3::new(90.0, 0.0, 0.0),
            Interpolation::Linear,
        );
        // Midpoint of the segment is half the rotation.
        let mid = animation.evaluate_bone(armature, bone, 7.0, Vec3::splat(5.0));
        assert!((mid.x - 45.0).abs() < 1e-5, "{mid}");
        // Unkeyed bone keeps its authored pose.
        assert_eq!(
            animation.evaluate_bone(armature, BoneId(9), 7.0, Vec3::splat(5.0)),
            Vec3::splat(5.0)
        );
        animation.insert_shape_key(ObjectId(0), "Smile", 1, 0.0, Interpolation::EaseOut);
        animation.insert_shape_key(ObjectId(0), "Smile", 13, 1.0, Interpolation::Linear);
        let value = animation.evaluate_shape(ObjectId(0), "Smile", 7.0, 0.25);
        assert!((value - 0.875).abs() < 1e-5, "ease-out midpoint {value}");
        assert_eq!(animation.rig_key_frames(armature), vec![1, 13]);
        assert_eq!(animation.delete_bone_keys_at(armature, 1), 1);
        assert!(animation.validate(|_| true).is_ok());
    }

    #[test]
    fn easing_is_read_from_shape_only_keys() {
        let mut animation = Animation::default();
        let id = ObjectId(0);
        animation.shape_tracks.push(ShapeTrack {
            object: id,
            key_name: "Smile".to_string(),
            values: vec![Keyframe {
                frame: 4,
                value: Vec3::ONE,
                interpolation: Interpolation::EaseIn,
            }],
        });
        assert_eq!(
            animation.interpolation_at(id, 4),
            Some(Interpolation::EaseIn)
        );
        assert_eq!(animation.interpolation_at(id, 5), None);
    }

    #[test]
    fn rows_move_copy_and_delete_keys() {
        let mut animation = Animation::default();
        let id = ObjectId(0);
        animation.insert_keys(
            id,
            1,
            &Transform::default(),
            &Channel::ALL,
            Interpolation::Linear,
        );
        let location = KeyGroup::Channel(Channel::Location);
        assert_eq!(animation.transfer_keys(id, location, 1, 9, false), 1);
        assert_eq!(animation.group_frames(id, location), vec![9]);
        assert_eq!(animation.group_frames(id, KeyGroup::All), vec![1, 9]);
        assert_eq!(animation.transfer_keys(id, KeyGroup::All, 1, 20, true), 2);
        assert_eq!(animation.group_frames(id, KeyGroup::All), vec![1, 9, 20]);
        assert_eq!(animation.delete_group_at(id, location, 9), 1);
        assert!(animation.group_frames(id, location).is_empty());
        assert_eq!(animation.transfer_keys(id, KeyGroup::All, 5, 6, false), 0);
    }
}
