//! Viewport quality tiers: render resolution plus shadow map
//! size. Tiers scale cost, never features: every tier shades
//! the same materials and lights, with smaller shadow maps.
//!
//! Only the 3D viewport scales; the egui shell always renders at
//! native resolution so text and touch targets stay sharp. The
//! choice persists in `settings.json` in app storage, next to
//! `session.json`, and survives restarts. A missing or damaged
//! file falls back to the platform default, never an error the
//! user has to fix before editing.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quality {
    /// Native viewport resolution.
    High,
    /// 0.75x per axis (56% of the pixels).
    Balanced,
    /// 0.6x per axis (36% of the pixels).
    Performance,
}

impl Quality {
    pub const ALL: [Self; 3] = [Self::High, Self::Balanced, Self::Performance];

    /// Balanced on Android: the test phone (OPPO A3x, Adreno 610,
    /// 90 Hz) missed vsync at native resolution and quantized to
    /// ~45 FPS. High on desktop, where the GPU is not the limit.
    pub fn platform_default() -> Self {
        if cfg!(target_os = "android") {
            Self::Balanced
        } else {
            Self::High
        }
    }

    /// Linear render scale for the 3D viewport.
    pub fn scale(self) -> f32 {
        match self {
            Self::High => 1.0,
            Self::Balanced => 0.75,
            Self::Performance => 0.6,
        }
    }

    /// Shadow map edge size. Two maps at High is 32 MiB of
    /// depth; Balanced 8 MiB; Performance 2 MiB. The size also
    /// selects the renderer's PCF kernel (forge-render derives
    /// it from this value, so no second setting can drift):
    /// High 2048 keeps a 3x3 kernel, Balanced/Performance use a
    /// cheaper 4-tap rotated grid. Shadow maps re-render only
    /// when the scene or light changes, never on camera orbit,
    /// at every tier.
    pub fn shadow_map_size(self) -> u32 {
        match self {
            Self::High => 2048,
            Self::Balanced => 1024,
            Self::Performance => 512,
        }
    }

    /// Honest menu label: name plus the actual scale and shadow
    /// size, so nobody has to guess what a tier costs or saves.
    pub fn label(self) -> &'static str {
        match self {
            Self::High => "High 100% · shadow 2048",
            Self::Balanced => "Balanced 75% · shadow 1024",
            Self::Performance => "Performance 60% · shadow 512",
        }
    }

    /// Short label for the segmented menu control.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::High => "High",
            Self::Balanced => "75%",
            Self::Performance => "60%",
        }
    }
}

/// Internal viewport size for a surface viewport of `width` x
/// `height` physical pixels at `scale`. Never zero, never larger
/// than the surface viewport.
pub fn scaled_size(width: f32, height: f32, scale: f32) -> (u32, u32) {
    let scale = scale.clamp(0.1, 1.0);
    (
        ((width * scale).round() as u32).max(1),
        ((height * scale).round() as u32).max(1),
    )
}

#[derive(Serialize, Deserialize)]
struct Settings {
    quality: Quality,
}

pub fn settings_path(data_dir: &Path) -> PathBuf {
    data_dir.join("settings.json")
}

/// Stored quality, or the platform default when there is no
/// readable settings file yet.
pub fn load_quality(data_dir: Option<&Path>) -> Quality {
    let Some(dir) = data_dir else {
        return Quality::platform_default();
    };
    std::fs::read_to_string(settings_path(dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Settings>(&text).ok())
        .map(|settings| settings.quality)
        .unwrap_or_else(Quality::platform_default)
}

/// Persists the choice atomically (temp file + rename, same
/// pattern as project saves). Failure is reported to the caller
/// so the UI can say the choice will not survive a restart.
pub fn save_quality(data_dir: &Path, quality: Quality) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(data_dir)?;
    let path = settings_path(data_dir);
    let text = serde_json::to_string(&Settings { quality })
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    let tmp = path.with_file_name("settings.json.tmp");
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, &path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_are_the_documented_tiers() {
        assert_eq!(Quality::High.scale(), 1.0);
        assert_eq!(Quality::Balanced.scale(), 0.75);
        assert_eq!(Quality::Performance.scale(), 0.6);
        // Pixel counts: balanced is 56%, performance 36%.
        assert!((Quality::Balanced.scale().powi(2) - 0.5625).abs() < 1e-6);
        assert!((Quality::Performance.scale().powi(2) - 0.36).abs() < 1e-6);
    }

    #[test]
    fn shadow_sizes_are_the_documented_tiers() {
        assert_eq!(Quality::Performance.shadow_map_size(), 512);
        assert_eq!(Quality::Balanced.shadow_map_size(), 1024);
        assert_eq!(Quality::High.shadow_map_size(), 2048);
    }

    #[test]
    fn scaled_size_rounds_and_never_vanishes() {
        // A3x-class landscape viewport, roughly.
        assert_eq!(scaled_size(1200.0, 720.0, 0.75), (900, 540));
        assert_eq!(scaled_size(1200.0, 720.0, 0.6), (720, 432));
        assert_eq!(scaled_size(1200.0, 720.0, 1.0), (1200, 720));
        assert_eq!(scaled_size(1.0, 1.0, 0.6), (1, 1));
        assert_eq!(scaled_size(100.0, 100.0, 2.0), (100, 100));
    }

    #[test]
    fn quality_round_trips_through_settings_file() {
        let dir =
            std::env::temp_dir().join(format!("ainforge-quality-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // No file yet: platform default, not an error.
        assert_eq!(load_quality(Some(&dir)), Quality::platform_default());
        save_quality(&dir, Quality::Performance).expect("save");
        assert_eq!(load_quality(Some(&dir)), Quality::Performance);
        // Damaged file: default again, never a crash.
        std::fs::write(settings_path(&dir), "not json").expect("corrupt");
        assert_eq!(load_quality(Some(&dir)), Quality::platform_default());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
