//! Discord avatar image: CDN URL, on-disk cache, PNG decode.
//!
//! The server stores the Discord avatar *hash* (see `cloud::User`);
//! turning it into pixels is the app's job. The image itself is
//! public CDN content — fetching it needs no token and sends
//! nothing but the user id and hash already in the URL. The
//! download runs on a cloud background thread (see
//! `CloudService::fetch_avatar`); this module is the pure part:
//! URL/key building, cache files, and decoding, all unit-tested.
//!
//! While the image is loading or if anything fails, the UI keeps
//! drawing the initial-letter circle, so a dead CDN can never
//! break the account button.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use crate::cloud::User;

/// Download/cache ceiling. A 128px avatar PNG is tens of KiB;
/// anything past this is not an avatar.
pub const MAX_AVATAR_BYTES: usize = 512 * 1024;
/// Decoded dimension ceiling (we request 128px; Discord's
/// default avatars may be larger, but never this large). Caps
/// the RGBA buffer at 4 MiB whatever the PNG header claims.
const MAX_AVATAR_DIMENSION: u32 = 1024;

/// Decoded avatar, ready for an egui texture
/// (`ColorImage::from_rgba_unmultiplied`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvatarImage {
    pub width: u32,
    pub height: u32,
    /// RGBA8, row-major, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

/// Discord snowflake id as a number, or `None` when the stored
/// id is not one — then there is no safe URL to build and the
/// UI falls back to the initial circle.
fn user_id(user: &User) -> Option<u64> {
    if user.id.is_empty() || !user.id.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    user.id.parse().ok()
}

/// The custom avatar hash, when present and shaped like one
/// (hex, or `a_` + hex for animated). Anything else is treated
/// as "no custom avatar" instead of being pasted into a URL or
/// a cache file name.
fn avatar_hash(user: &User) -> Option<&str> {
    let hash = user.avatar.as_deref()?.trim();
    let valid = !hash.is_empty()
        && hash.len() <= 64
        && hash
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    valid.then_some(hash)
}

/// Discord's default-avatar slot for users without a custom
/// avatar: `(id >> 22) % 6` over the six embed images.
fn default_avatar_index(id: u64) -> u64 {
    (id >> 22) % 6
}

/// Public CDN URL for this user's avatar, or `None` when the
/// stored id is unusable. Animated avatars (hash starts `a_`)
/// still request `.png`: Discord serves a static frame, which
/// is all a 34pt circle needs.
pub fn avatar_url(user: &User) -> Option<String> {
    let id = user_id(user)?;
    Some(match avatar_hash(user) {
        Some(hash) => format!("https://cdn.discordapp.com/avatars/{id}/{hash}.png?size=128"),
        None => format!(
            "https://cdn.discordapp.com/embed/avatars/{}.png",
            default_avatar_index(id)
        ),
    })
}

/// Identity of the avatar image for this user: cache file name
/// stem and the guard that stops a stale download (previous
/// account, previous hash) from ever being shown. Changes
/// exactly when the image should change.
pub fn avatar_key(user: &User) -> Option<String> {
    let id = user_id(user)?;
    Some(match avatar_hash(user) {
        Some(hash) => format!("{id}_{hash}"),
        None => format!("{id}_default{}", default_avatar_index(id)),
    })
}

/// `avatars/<key>.png` in the app's private storage, next to
/// `session.json` and `projects/`. The key is built only from
/// a numeric id and a validated hash, so it is always a plain
/// file name.
pub fn cache_path(data_dir: &Path, key: &str) -> PathBuf {
    data_dir.join("avatars").join(format!("{key}.png"))
}

/// Decodes a PNG to RGBA8 with byte/dimension caps. Discord
/// serves avatars as PNG, so no other format is accepted.
pub fn decode_png(bytes: &[u8]) -> Result<AvatarImage, String> {
    if bytes.is_empty() || bytes.len() > MAX_AVATAR_BYTES {
        return Err("avatar image has an implausible size".to_string());
    }
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Bound decoder allocations well below its 64 MiB default;
    // the dimension check below is the real cap.
    decoder.set_limits(png::Limits {
        bytes: 8 * 1024 * 1024,
    });
    // Palette/grayscale/tRNS expand to color, 16-bit strips to
    // 8-bit: output is 8-bit gray, gray+alpha, RGB, or RGBA.
    decoder.set_transformations(
        png::Transformations::EXPAND | png::Transformations::STRIP_16 | png::Transformations::ALPHA,
    );
    let mut reader = decoder
        .read_info()
        .map_err(|_| "avatar image is not a readable PNG".to_string())?;
    let (width, height) = {
        let info = reader.info();
        (info.width, info.height)
    };
    if width == 0 || height == 0 || width > MAX_AVATAR_DIMENSION || height > MAX_AVATAR_DIMENSION {
        return Err("avatar image has implausible dimensions".to_string());
    }
    let buffer_size = reader
        .output_buffer_size()
        .ok_or_else(|| "avatar image is too large".to_string())?;
    let mut buffer = vec![0u8; buffer_size];
    let frame = reader
        .next_frame(&mut buffer)
        .map_err(|_| "avatar image is not a readable PNG".to_string())?;
    if frame.width != width || frame.height != height || frame.bit_depth != png::BitDepth::Eight {
        return Err("avatar image has an unsupported format".to_string());
    }
    let channels = match frame.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Grayscale => 1,
        png::ColorType::Indexed => return Err("avatar image has an unsupported format".to_string()),
    };
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * frame.line_size;
        let line = buffer
            .get(start..start + width as usize * channels)
            .ok_or_else(|| "avatar image is truncated".to_string())?;
        for pixel in line.chunks_exact(channels) {
            match channels {
                4 => rgba.extend_from_slice(pixel),
                3 => rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 0xFF]),
                2 => rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]),
                _ => rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], 0xFF]),
            }
        }
    }
    Ok(AvatarImage {
        width,
        height,
        rgba,
    })
}

/// Cached avatar for `key`, decoded. A missing, oversized, or
/// corrupt cache file reads as `None` (the caller downloads
/// fresh); a corrupt file is removed so it cannot shadow the
/// fresh download.
pub fn load_cached(path: &Path) -> Option<AvatarImage> {
    let bytes = std::fs::read(path).ok()?;
    match decode_png(&bytes) {
        Ok(image) => Some(image),
        Err(_) => {
            let _ = std::fs::remove_file(path);
            None
        }
    }
}

/// Writes the downloaded PNG to the cache atomically (temp
/// file + rename, same pattern as session/project saves) so a
/// crash mid-write never leaves a half image behind. Callers
/// decode first: only validated bytes are cached. Best
/// effort — a failed write just means re-downloading next
/// launch.
pub fn store_cached(path: &Path, bytes: &[u8]) {
    use std::io::Write;
    if bytes.len() > MAX_AVATAR_BYTES {
        return;
    }
    if let Some(parent) = path.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let tmp = path.with_extension("png.tmp");
    let written = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(id: &str, avatar: Option<&str>) -> User {
        User {
            id: id.to_string(),
            username: "itsnotkaizer".to_string(),
            avatar: avatar.map(str::to_string),
        }
    }

    /// 2x2 RGBA PNG: red, green / blue, half-transparent white.
    const TINY_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 6,
        0, 0, 0, 114, 182, 13, 36, 0, 0, 0, 19, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 240,
        31, 12, 129, 52, 8, 52, 0, 0, 73, 73, 9, 120, 40, 160, 219, 119, 0, 0, 0, 0, 73, 69, 78,
        68, 174, 66, 96, 130,
    ];

    #[test]
    fn custom_avatar_url_uses_cdn_png_at_128() {
        let user = user("80351110224678912", Some("d34db33fcafe0123"));
        assert_eq!(
            avatar_url(&user).as_deref(),
            Some("https://cdn.discordapp.com/avatars/80351110224678912/d34db33fcafe0123.png?size=128")
        );
        assert_eq!(
            avatar_key(&user).as_deref(),
            Some("80351110224678912_d34db33fcafe0123")
        );
    }

    #[test]
    fn animated_avatar_still_requests_static_png() {
        let user = user("80351110224678912", Some("a_0123456789abcdef"));
        assert_eq!(
            avatar_url(&user).as_deref(),
            Some(
                "https://cdn.discordapp.com/avatars/80351110224678912/a_0123456789abcdef.png?size=128"
            )
        );
    }

    #[test]
    fn missing_avatar_uses_default_embed_index() {
        // (80351110224678912 >> 22) % 6 == 5,
        // (1234567890123456789 >> 22) % 6 == 1.
        assert_eq!(
            avatar_url(&user("80351110224678912", None)).as_deref(),
            Some("https://cdn.discordapp.com/embed/avatars/5.png")
        );
        assert_eq!(
            avatar_url(&user("1234567890123456789", Some(""))).as_deref(),
            Some("https://cdn.discordapp.com/embed/avatars/1.png")
        );
        assert_eq!(
            avatar_key(&user("80351110224678912", None)).as_deref(),
            Some("80351110224678912_default5")
        );
        // A hash that is not hash-shaped is never pasted into a
        // URL or file name; the default avatar stands in.
        assert_eq!(
            avatar_url(&user("80351110224678912", Some("../session"))).as_deref(),
            Some("https://cdn.discordapp.com/embed/avatars/5.png")
        );
    }

    #[test]
    fn unusable_id_has_no_url_or_key() {
        for id in ["", "abc", "12/34", "99999999999999999999999"] {
            assert_eq!(avatar_url(&user(id, Some("abc123"))), None, "id {id:?}");
            assert_eq!(avatar_key(&user(id, None)), None, "id {id:?}");
        }
    }

    #[test]
    fn cache_path_is_keyed_png_under_avatars() {
        let path = cache_path(Path::new("/data"), "42_abc123");
        assert_eq!(path, Path::new("/data/avatars/42_abc123.png"));
    }

    #[test]
    fn tiny_png_decodes_to_rgba() {
        let image = decode_png(TINY_PNG).unwrap();
        assert_eq!((image.width, image.height), (2, 2));
        assert_eq!(
            image.rgba,
            vec![
                0xFF, 0x00, 0x00, 0xFF, // red
                0x00, 0xFF, 0x00, 0xFF, // green
                0x00, 0x00, 0xFF, 0xFF, // blue
                0xFF, 0xFF, 0xFF, 0x80, // half-transparent white
            ]
        );
        assert!(decode_png(b"not a png").is_err());
        assert!(decode_png(&[]).is_err());
        assert!(decode_png(&vec![0u8; MAX_AVATAR_BYTES + 1]).is_err());
    }

    #[test]
    fn cache_round_trips_and_corrupt_cache_is_ignored() {
        let dir = std::env::temp_dir().join(format!("ainforge-avatar-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = cache_path(&dir, "42_abc123");
        assert_eq!(load_cached(&path), None);

        store_cached(&path, TINY_PNG);
        let image = load_cached(&path).expect("cached avatar decodes");
        assert_eq!((image.width, image.height), (2, 2));
        assert!(!path.with_extension("png.tmp").exists());

        // Corrupt cache: ignored and removed, never an error.
        std::fs::write(&path, b"{oops").unwrap();
        assert_eq!(load_cached(&path), None);
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
