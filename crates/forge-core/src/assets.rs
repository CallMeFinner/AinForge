//! Local asset library data model (Phase 7 core).
//!
//! A library is the user's own shelf of reusable pieces:
//! characters and props stored as whole `.aforge` project
//! payloads (the same JSON the project module writes, kept as
//! an opaque string here), and materials stored as typed
//! fields mirroring [`Material`]. This module owns the data,
//! validation, tags and search; where the library JSON lives
//! on disk (app storage, export/import) is integration's job,
//! and appending a character/prop payload into the open scene
//! goes through `project::load_json` there — the payload is
//! only shape-checked here, never trusted as a scene.
//!
//! Caps are phone budgets, like the rest of the core: at most
//! [`MAX_ASSETS`] entries and [`MAX_PAYLOAD_BYTES`] per project
//! payload, so a damaged or hostile library file cannot make
//! the app hold unbounded data. Loading re-validates every
//! entry and repairs `next_id` past the largest live id, so
//! ids are never reused after a remove or a hand-edited file.

use serde::{Deserialize, Serialize};

use crate::material::{Material, MaterialId};

/// Entries per library cap.
pub const MAX_ASSETS: usize = 512;
/// Name length cap, in characters.
pub const MAX_ASSET_NAME_CHARS: usize = 64;
/// Description length cap, in characters.
pub const MAX_ASSET_DESCRIPTION_CHARS: usize = 512;
/// Tags per entry cap.
pub const MAX_TAGS_PER_ASSET: usize = 16;
/// One tag's length cap, in characters.
pub const MAX_TAG_CHARS: usize = 32;
/// Project payload size cap (4 MiB of JSON is a large scene;
/// textures inside are base64, which is what eats the budget).
pub const MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;
/// Whole library JSON size cap on load.
pub const MAX_LIBRARY_BYTES: usize = 32 * 1024 * 1024;
/// Highest `.aforge` format version this module shape-checks.
/// Newer payloads are refused here so integration never hands
/// `project::load_json` something it would reject anyway;
/// raise this when the project format version rises.
pub const MAX_AFORGE_VERSION: u32 = 7;

/// Stable entry handle inside one library. Never reused there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AssetId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssetKind {
    Character,
    Prop,
    Material,
}

impl AssetKind {
    pub const ALL: [Self; 3] = [Self::Character, Self::Prop, Self::Material];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Character => "Character",
            Self::Prop => "Prop",
            Self::Material => "Material",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }
}

/// Material fields as stored in the library: the flat shading
/// fields of [`Material`] without texture or node graph (those
/// stay in project payloads; a library material is the quick
/// reusable color/roughness preset). Ranges match
/// `Material::validate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetMaterial {
    pub name: String,
    /// Linear RGBA.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Linear RGB.
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
}

impl AssetMaterial {
    pub fn from_material(material: &Material) -> Self {
        Self {
            name: material.name.clone(),
            base_color: material.base_color,
            metallic: material.metallic,
            roughness: material.roughness,
            emissive: material.emissive,
            emissive_strength: material.emissive_strength,
        }
    }

    /// Build a scene material with the caller's fresh id.
    /// Texture and node graph start empty by design (above).
    pub fn to_material(&self, id: MaterialId) -> Material {
        Material {
            id,
            name: self.name.clone(),
            base_color: self.base_color,
            metallic: self.metallic,
            roughness: self.roughness,
            emissive: self.emissive,
            emissive_strength: self.emissive_strength,
            texture: None,
            node_graph: None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.name.chars().count() > MAX_ASSET_NAME_CHARS {
            return Err("material name must be 1..=64 characters".to_string());
        }
        let unit = |value: f32| value.is_finite() && (0.0..=1.0).contains(&value);
        if !self.base_color.iter().all(|value| unit(*value)) {
            return Err("material base color channels must be 0..=1".to_string());
        }
        if !unit(self.metallic) || !unit(self.roughness) {
            return Err("material metallic and roughness must be 0..=1".to_string());
        }
        if !self.emissive.iter().all(|value| unit(*value))
            || !self.emissive_strength.is_finite()
            || !(0.0..=100.0).contains(&self.emissive_strength)
        {
            return Err("material emissive values out of range".to_string());
        }
        Ok(())
    }
}

/// What an entry carries. Kind and payload must agree:
/// Character/Prop hold project payloads, Material holds
/// material fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AssetPayload {
    /// A whole `.aforge` project JSON document, as written by
    /// `project::save_json`. Shape-checked on entry
    /// ([`validate_project_payload`]); full validation is
    /// `project::load_json` at append time.
    Project(String),
    Material(AssetMaterial),
}

impl AssetPayload {
    pub fn kind(&self) -> Option<AssetKind> {
        match self {
            Self::Project(_) => None, // character or prop: caller's choice
            Self::Material(_) => Some(AssetKind::Material),
        }
    }

    fn validate(&self, kind: AssetKind) -> Result<(), String> {
        match (kind, self) {
            (AssetKind::Material, Self::Material(material)) => material.validate(),
            (AssetKind::Character | AssetKind::Prop, Self::Project(json)) => {
                validate_project_payload(json)
            }
            _ => Err(format!(
                "{} assets cannot hold this payload type",
                kind.label()
            )),
        }
    }
}

/// Shape-check a `.aforge` payload without building a scene:
/// valid JSON object, `format == "aforge"`, integer `version`
/// in `1..=`[`MAX_AFORGE_VERSION`], inside the size cap.
pub fn validate_project_payload(json: &str) -> Result<(), String> {
    if json.len() > MAX_PAYLOAD_BYTES {
        return Err(format!(
            "project payload exceeds {} MiB cap",
            MAX_PAYLOAD_BYTES / (1024 * 1024)
        ));
    }
    let value: serde_json::Value = serde_json::from_str(json)
        .map_err(|error| format!("project payload is not JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or("project payload must be a JSON object")?;
    match object.get("format").and_then(serde_json::Value::as_str) {
        Some("aforge") => {}
        _ => return Err("project payload format tag is not \"aforge\"".to_string()),
    }
    match object.get("version").and_then(serde_json::Value::as_u64) {
        Some(version) if (1..=MAX_AFORGE_VERSION as u64).contains(&version) => Ok(()),
        Some(version) => Err(format!(
            "project payload version {version} outside 1..={MAX_AFORGE_VERSION}"
        )),
        None => Err("project payload has no integer version".to_string()),
    }
}

/// Normalize one tag: trimmed, lowercased, spaces become `-`.
/// Returns `None` for empty or over-long tags or characters
/// outside letters/digits/`-`/`_`.
pub fn normalize_tag(raw: &str) -> Option<String> {
    let tag: String = raw
        .trim()
        .to_lowercase()
        .chars()
        .map(|ch| if ch == ' ' { '-' } else { ch })
        .collect();
    if tag.is_empty()
        || tag.chars().count() > MAX_TAG_CHARS
        || !tag
            .chars()
            .all(|ch| ch.is_alphanumeric() || ch == '-' || ch == '_')
    {
        return None;
    }
    Some(tag)
}

/// Normalize a tag list: invalid tags dropped, duplicates
/// removed (first wins), capped at [`MAX_TAGS_PER_ASSET`].
pub fn normalize_tags(raw: &[String]) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    for candidate in raw {
        if let Some(tag) = normalize_tag(candidate) {
            if !tags.contains(&tag) {
                tags.push(tag);
                if tags.len() >= MAX_TAGS_PER_ASSET {
                    break;
                }
            }
        }
    }
    tags
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssetEntry {
    pub id: AssetId,
    pub name: String,
    pub kind: AssetKind,
    pub description: String,
    /// Normalized tags (see [`normalize_tags`]).
    pub tags: Vec<String>,
    pub payload: AssetPayload,
}

impl AssetEntry {
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.name.chars().count() > MAX_ASSET_NAME_CHARS {
            return Err("asset name must be 1..=64 characters".to_string());
        }
        if self.description.chars().count() > MAX_ASSET_DESCRIPTION_CHARS {
            return Err("asset description exceeds 512 characters".to_string());
        }
        if self.tags.len() > MAX_TAGS_PER_ASSET
            || self
                .tags
                .iter()
                .any(|tag| normalize_tag(tag).as_deref() != Some(tag.as_str()))
        {
            return Err("asset tags are not normalized".to_string());
        }
        self.payload.validate(self.kind)
    }
}

/// The library. Serializes as one JSON document
/// ([`Self::to_json`]/[`Self::from_json`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AssetLibrary {
    pub entries: Vec<AssetEntry>,
    pub next_id: u32,
}

impl AssetLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, id: AssetId) -> Option<&AssetEntry> {
        self.entries.iter().find(|entry| entry.id == id)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Add an entry after validation and tag normalization.
    /// Returns the fresh id; ids are never reused.
    pub fn add(
        &mut self,
        name: &str,
        kind: AssetKind,
        description: &str,
        tags: &[String],
        payload: AssetPayload,
    ) -> Result<AssetId, String> {
        if self.entries.len() >= MAX_ASSETS {
            return Err(format!("asset library is full ({MAX_ASSETS} entries)"));
        }
        let entry = AssetEntry {
            id: AssetId(self.next_id),
            name: name.trim().to_string(),
            kind,
            description: description.trim().to_string(),
            tags: normalize_tags(tags),
            payload,
        };
        entry.validate()?;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or("asset id space exhausted")?;
        let id = entry.id;
        self.entries.push(entry);
        Ok(id)
    }

    pub fn remove(&mut self, id: AssetId) -> bool {
        let before = self.entries.len();
        self.entries.retain(|entry| entry.id != id);
        self.entries.len() != before
    }

    pub fn rename(&mut self, id: AssetId, name: &str) -> Result<(), String> {
        let name = name.trim();
        if name.is_empty() || name.chars().count() > MAX_ASSET_NAME_CHARS {
            return Err("asset name must be 1..=64 characters".to_string());
        }
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.id == id)
            .ok_or("no such asset")?;
        entry.name = name.to_string();
        Ok(())
    }

    pub fn set_tags(&mut self, id: AssetId, tags: &[String]) -> Result<(), String> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.id == id)
            .ok_or("no such asset")?;
        entry.tags = normalize_tags(tags);
        Ok(())
    }

    /// Every tag in use, sorted, for filter chips.
    pub fn all_tags(&self) -> Vec<String> {
        let mut tags: Vec<String> = Vec::new();
        for entry in &self.entries {
            for tag in &entry.tags {
                if !tags.contains(tag) {
                    tags.push(tag.clone());
                }
            }
        }
        tags.sort();
        tags
    }

    /// Search by free text and optional kind. Ranking: name
    /// prefix, then name substring, then exact tag, then tag
    /// substring, then description substring; ties keep
    /// library order. An empty query returns everything (of
    /// the kind) in library order. Matching is
    /// case-insensitive; multi-word queries must match as one
    /// phrase in a single field.
    pub fn search(&self, query: &str, kind: Option<AssetKind>) -> Vec<&AssetEntry> {
        let query = query.trim().to_lowercase();
        let mut scored: Vec<(u8, usize, &AssetEntry)> = Vec::new();
        for (position, entry) in self.entries.iter().enumerate() {
            if kind.is_some_and(|kind| entry.kind != kind) {
                continue;
            }
            let score = if query.is_empty() {
                Some(0)
            } else {
                let name = entry.name.to_lowercase();
                if name.starts_with(&query) {
                    Some(0)
                } else if name.contains(&query) {
                    Some(1)
                } else if entry.tags.iter().any(|tag| tag == &query) {
                    Some(2)
                } else if entry.tags.iter().any(|tag| tag.contains(&query)) {
                    Some(3)
                } else if entry.description.to_lowercase().contains(&query) {
                    Some(4)
                } else {
                    None
                }
            };
            if let Some(score) = score {
                scored.push((score, position, entry));
            }
        }
        scored.sort_by_key(|(score, position, _)| (*score, *position));
        scored.into_iter().map(|(_, _, entry)| entry).collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.entries.len() > MAX_ASSETS {
            return Err(format!("asset library exceeds {MAX_ASSETS} entries"));
        }
        let mut seen: Vec<AssetId> = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            entry.validate()?;
            if seen.contains(&entry.id) {
                return Err(format!("duplicate asset id {}", entry.id.0));
            }
            seen.push(entry.id);
        }
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|error| format!("library save failed: {error}"))
    }

    /// Load a library document, re-validating every entry.
    /// `next_id` is repaired past the largest live id so a
    /// hand-edited file cannot cause id reuse.
    pub fn from_json(json: &str) -> Result<Self, String> {
        if json.len() > MAX_LIBRARY_BYTES {
            return Err("asset library file exceeds size cap".to_string());
        }
        let mut library: Self = serde_json::from_str(json)
            .map_err(|error| format!("asset library is not valid JSON: {error}"))?;
        library.validate()?;
        let max_id = library
            .entries
            .iter()
            .map(|entry| entry.id.0)
            .max()
            .map_or(0, |max| max.saturating_add(1));
        library.next_id = library.next_id.max(max_id);
        Ok(library)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_payload() -> AssetPayload {
        AssetPayload::Project(
            r#"{"format":"aforge","version":6,"name":"Hero","objects":[]}"#.to_string(),
        )
    }

    fn material_payload() -> AssetPayload {
        AssetPayload::Material(AssetMaterial {
            name: "Gold".to_string(),
            base_color: [0.83, 0.68, 0.22, 1.0],
            metallic: 1.0,
            roughness: 0.25,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
        })
    }

    fn library() -> AssetLibrary {
        let mut library = AssetLibrary::new();
        library
            .add(
                "Hero Knight",
                AssetKind::Character,
                "Armored hero with sword",
                &["Hero".into(), "medieval".into(), "hero".into()],
                project_payload(),
            )
            .expect("hero");
        library
            .add(
                "Wooden Crate",
                AssetKind::Prop,
                "Stackable crate",
                &["wood".into(), "medieval".into()],
                project_payload(),
            )
            .expect("crate");
        library
            .add(
                "Gold",
                AssetKind::Material,
                "Shiny metal",
                &["metal".into()],
                material_payload(),
            )
            .expect("gold");
        library
    }

    #[test]
    fn add_normalizes_tags_and_ids_are_not_reused() {
        let mut library = library();
        let hero = &library.entries[0];
        assert_eq!(hero.tags, vec!["hero".to_string(), "medieval".to_string()]);
        assert!(library.remove(hero.id));
        let new_id = library
            .add("Barrel", AssetKind::Prop, "", &[], project_payload())
            .expect("barrel");
        assert_eq!(new_id, AssetId(3), "removed id 0 must not come back");
        assert_eq!(library.all_tags(), vec!["medieval", "metal", "wood"]);
    }

    #[test]
    fn search_ranks_name_then_tag_then_description() {
        let library = library();
        let names = |query: &str, kind: Option<AssetKind>| {
            library
                .search(query, kind)
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>()
        };
        // Name prefix beats tag/description matches.
        assert_eq!(names("hero", None), vec!["Hero Knight"]);
        assert_eq!(names("medieval", None), vec!["Hero Knight", "Wooden Crate"]);
        assert_eq!(names("shiny", None), vec!["Gold"]);
        assert_eq!(names("", Some(AssetKind::Prop)), vec!["Wooden Crate"]);
        assert_eq!(
            names("crate", Some(AssetKind::Character)),
            Vec::<&str>::new()
        );
        assert_eq!(names("HERO", None), vec!["Hero Knight"]);
    }

    #[test]
    fn kind_and_payload_must_agree() {
        let mut library = AssetLibrary::new();
        assert!(library
            .add("Wrong", AssetKind::Material, "", &[], project_payload())
            .is_err());
        assert!(library
            .add("Wrong", AssetKind::Prop, "", &[], material_payload())
            .is_err());
        assert!(library.is_empty());
    }

    #[test]
    fn project_payload_shape_is_checked() {
        assert!(validate_project_payload(r#"{"format":"aforge","version":1}"#).is_ok());
        assert!(validate_project_payload(r#"{"format":"aforge","version":6}"#).is_ok());
        assert!(validate_project_payload(r#"{"format":"aforge","version":7}"#).is_ok());
        assert!(validate_project_payload(r#"{"format":"aforge","version":8}"#).is_err());
        assert!(validate_project_payload(r#"{"format":"other","version":6}"#).is_err());
        assert!(validate_project_payload(r#"{"version":6}"#).is_err());
        assert!(validate_project_payload("not json").is_err());
        assert!(validate_project_payload("[1,2]").is_err());
        let oversized = "x".repeat(MAX_PAYLOAD_BYTES + 1);
        assert!(validate_project_payload(&oversized).is_err());
    }

    #[test]
    fn material_ranges_are_checked_and_round_trip() {
        let mut bad = match material_payload() {
            AssetPayload::Material(material) => material,
            _ => unreachable!(),
        };
        bad.roughness = 1.5;
        assert!(bad.validate().is_err());
        bad.roughness = f32::NAN;
        assert!(bad.validate().is_err());

        let scene_material = Material::default_gray(MaterialId(7));
        let stored = AssetMaterial::from_material(&scene_material);
        let restored = stored.to_material(MaterialId(9));
        assert_eq!(restored.id, MaterialId(9));
        assert_eq!(restored.base_color, scene_material.base_color);
        assert!(restored.validate().is_ok());
    }

    #[test]
    fn caps_are_enforced() {
        let mut library = AssetLibrary::new();
        assert!(library
            .add(&"x".repeat(65), AssetKind::Prop, "", &[], project_payload())
            .is_err());
        assert!(library
            .add("  ", AssetKind::Prop, "", &[], project_payload())
            .is_err());
        let many_tags: Vec<String> = (0..40).map(|index| format!("tag{index}")).collect();
        let id = library
            .add("Tagged", AssetKind::Prop, "", &many_tags, project_payload())
            .expect("tagged");
        assert_eq!(
            library.get(id).expect("entry").tags.len(),
            MAX_TAGS_PER_ASSET
        );
        assert_eq!(normalize_tag(" Sci Fi! "), None);
        assert_eq!(normalize_tag(" Sci Fi "), Some("sci-fi".to_string()));
    }

    #[test]
    fn json_round_trip_and_next_id_repair() {
        let library = library();
        let json = library.to_json().expect("save");
        let loaded = AssetLibrary::from_json(&json).expect("load");
        assert_eq!(loaded, library);

        // Hand-edited next_id below live ids gets repaired.
        let mut edited = library.clone();
        edited.next_id = 0;
        let loaded = AssetLibrary::from_json(&edited.to_json().expect("save")).expect("load");
        assert_eq!(loaded.next_id, 3);

        // Duplicate ids and garbage are rejected.
        let mut duplicated = library.clone();
        duplicated.entries[1].id = duplicated.entries[0].id;
        assert!(AssetLibrary::from_json(&duplicated.to_json().expect("save")).is_err());
        assert!(AssetLibrary::from_json("{nope").is_err());
    }

    #[test]
    fn rename_and_set_tags_validate() {
        let mut library = library();
        let id = library.entries[0].id;
        library.rename(id, "  Sir Hero  ").expect("rename");
        assert_eq!(library.get(id).expect("entry").name, "Sir Hero");
        assert!(library.rename(id, "").is_err());
        assert!(library.rename(AssetId(999), "Ghost").is_err());
        library
            .set_tags(id, &["Knight".into(), "knight".into(), "bad tag!".into()])
            .expect("tags");
        assert_eq!(
            library.get(id).expect("entry").tags,
            vec!["knight".to_string()]
        );
    }
}
