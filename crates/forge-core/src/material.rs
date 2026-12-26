//! Materials, image textures, and lights (Phase 3A).
//!
//! Materials live in a scene-level library ([`crate::Scene`]);
//! mesh objects hold material *slots* (a list of [`MaterialId`]s)
//! and each edit-mesh face names a slot index, the same shape as
//! the reference editor's material slots. One material can serve many objects,
//! and editing it updates every user at once.
//!
//! Colors are linear RGB(A) in `0.0..=1.0`, matching glTF's
//! `baseColorFactor` / `emissiveFactor`, so export is a copy, not
//! a conversion. The editor's color picker converts to and from
//! sRGB for display. Textures are stored as their encoded PNG or
//! JPEG bytes plus the decoded RGBA the GPU uploads; the encoded
//! bytes are what `.aforge` (base64) and GLB embed, so a texture
//! survives save/export byte-for-byte.
//!
//! Lights are scene objects (see [`crate::scene`]); this module
//! holds their parameters. A light points along its object's
//! local -Z axis, like desktop editors. Sun strength is a plain
//! multiplier; point/spot strength is multiplied by a
//! radius falloff in the shader, so `1.0` is a sane default at
//! phone-scene distances instead of the reference editor's physical watts.

use std::io::Cursor;
use std::sync::Arc;

use crate::material_nodes::NodeGraph;

/// Stable handle to a material in the scene library. IDs are
/// never reused within a scene, like object IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaterialId(pub u32);

/// Longest texture side after import. 1024 is plenty for a
/// phone-sized model and bounds GPU memory at 4 MiB per texture.
pub const MAX_TEXTURE_DIMENSION: u32 = 1024;
/// Encoded-size cap per texture. A project with one capped
/// texture can already pass the 1 MiB cloud limit once base64
/// inflates it, which the cloud save path reports honestly.
pub const MAX_TEXTURE_BYTES: usize = 1024 * 1024;
/// Import refuses source files past this before decoding, so a
/// huge photo cannot exhaust memory on the way to downscaling.
const MAX_IMPORT_BYTES: usize = 32 * 1024 * 1024;
/// Decoded-pixel cap on import (e.g. 6000x4000). Past this the
/// file is rejected instead of allocating an unbounded buffer.
const MAX_IMPORT_PIXELS: u64 = 32_000_000;
/// Decoded RGBA bytes all textures in one project may hold together
/// (32 full-size textures). A few hundred KiB of PNG can otherwise
/// expand to hundreds of MiB and get the app killed on a phone.
pub const MAX_PROJECT_TEXTURE_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureFormat {
    Png,
    Jpeg,
}

impl TextureFormat {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpeg",
        }
    }

    pub fn mime(&self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "png" => Some(Self::Png),
            "jpeg" | "jpg" => Some(Self::Jpeg),
            _ => None,
        }
    }

    /// Sniff by magic bytes; the file name is never trusted.
    fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            Some(Self::Png)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Self::Jpeg)
        } else {
            None
        }
    }
}

/// One embedded texture: encoded bytes for save/export, decoded
/// RGBA8 (sRGB values, row-major) for the GPU. Shared behind an
/// [`Arc`] so undo snapshots and scene clones never copy pixels.
#[derive(Clone, Debug)]
pub struct TextureData {
    pub format: TextureFormat,
    pub width: u32,
    pub height: u32,
    pub encoded: Vec<u8>,
    pub rgba: Vec<u8>,
}

impl PartialEq for TextureData {
    /// The encoded bytes are the identity; `rgba` is derived
    /// from them by decoding, so comparing it too would only
    /// cost time on every scene comparison.
    fn eq(&self, other: &Self) -> bool {
        self.format == other.format
            && self.width == other.width
            && self.height == other.height
            && self.encoded == other.encoded
    }
}

impl TextureData {
    /// Decode already-capped encoded bytes (project load, GLB
    /// round-trip). Enforces the stored caps: at most
    /// [`MAX_TEXTURE_DIMENSION`] per side and
    /// [`MAX_TEXTURE_BYTES`] encoded, so a damaged or hostile
    /// project file cannot allocate unbounded GPU memory.
    pub fn from_encoded(bytes: Vec<u8>) -> Result<Arc<Self>, String> {
        if bytes.is_empty() || bytes.len() > MAX_TEXTURE_BYTES {
            return Err(format!(
                "texture is {} bytes, over the {} MiB per-texture cap",
                bytes.len(),
                MAX_TEXTURE_BYTES / (1024 * 1024)
            ));
        }
        let format = TextureFormat::sniff(&bytes)
            .ok_or_else(|| "texture is not a PNG or JPEG image".to_string())?;
        let (width, height, rgba) = decode_image(format, &bytes, MAX_TEXTURE_DIMENSION)?;
        Ok(Arc::new(Self {
            format,
            width,
            height,
            encoded: bytes,
            rgba,
        }))
    }

    /// Import a user-picked image: decode PNG/JPEG, downscale to
    /// at most [`MAX_TEXTURE_DIMENSION`] per side, and re-encode
    /// as PNG when the original was resized or over the byte cap
    /// (shrinking further if a photographic PNG still does not
    /// fit). An original that already fits is kept byte-for-byte,
    /// so a small JPEG stays a JPEG. JPEG EXIF orientation is
    /// not applied: a camera photo may import rotated, which the
    /// editor status line does not hide.
    pub fn import(bytes: &[u8]) -> Result<Arc<Self>, String> {
        if bytes.is_empty() {
            return Err("image file is empty".to_string());
        }
        if bytes.len() > MAX_IMPORT_BYTES {
            return Err(format!(
                "image is {:.1} MiB, over the {} MiB import cap",
                bytes.len() as f32 / (1024.0 * 1024.0),
                MAX_IMPORT_BYTES / (1024 * 1024)
            ));
        }
        let format = TextureFormat::sniff(bytes)
            .ok_or_else(|| "only PNG and JPEG images can be textures".to_string())?;
        let (width, height, rgba) = decode_image(format, bytes, u32::MAX)?;
        if width as u64 * height as u64 > MAX_IMPORT_PIXELS {
            return Err(format!("image is {width}x{height}, too large to import"));
        }
        if width <= MAX_TEXTURE_DIMENSION
            && height <= MAX_TEXTURE_DIMENSION
            && bytes.len() <= MAX_TEXTURE_BYTES
        {
            return Ok(Arc::new(Self {
                format,
                width,
                height,
                encoded: bytes.to_vec(),
                rgba,
            }));
        }
        // Downscale (and, if the PNG re-encode is still over the
        // byte cap, shrink again) until it fits. 128px is the
        // floor: below that the texture is mush and the honest
        // answer is an error, not a silent blur.
        let mut target = MAX_TEXTURE_DIMENSION;
        loop {
            let (w, h, pixels) = downscale(width, height, &rgba, target);
            let encoded = encode_png(w, h, &pixels)?;
            if encoded.len() <= MAX_TEXTURE_BYTES {
                return Ok(Arc::new(Self {
                    format: TextureFormat::Png,
                    width: w,
                    height: h,
                    encoded,
                    rgba: pixels,
                }));
            }
            if target <= 128 {
                return Err("image does not fit the 1 MiB texture cap even at 128px".to_string());
            }
            target = (target * 3 / 4).max(128);
        }
    }
}

/// `max_side` is checked from the image header, before any pixel
/// buffer is allocated.
fn decode_image(
    format: TextureFormat,
    bytes: &[u8],
    max_side: u32,
) -> Result<(u32, u32, Vec<u8>), String> {
    match format {
        TextureFormat::Png => decode_png(bytes, max_side),
        TextureFormat::Jpeg => decode_jpeg(bytes, max_side),
    }
}

fn check_side(width: u32, height: u32, max_side: u32) -> Result<(), String> {
    if width > max_side || height > max_side {
        return Err(format!(
            "texture is {width}x{height}, over the {max_side}px cap"
        ));
    }
    Ok(())
}

/// PNG to RGBA8. Palette/grayscale/tRNS expand, 16-bit strips
/// to 8-bit (same transformations as the avatar decoder).
fn decode_png(bytes: &[u8], max_side: u32) -> Result<(u32, u32, Vec<u8>), String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Bound decoder allocations; the pixel cap is checked from
    // the header before the frame buffer is allocated.
    decoder.set_limits(png::Limits {
        bytes: 160 * 1024 * 1024,
    });
    decoder.set_transformations(
        png::Transformations::EXPAND | png::Transformations::STRIP_16 | png::Transformations::ALPHA,
    );
    let mut reader = decoder
        .read_info()
        .map_err(|_| "image is not a readable PNG".to_string())?;
    let (width, height) = {
        let info = reader.info();
        (info.width, info.height)
    };
    if width == 0 || height == 0 || width as u64 * height as u64 > MAX_IMPORT_PIXELS {
        return Err(format!("PNG is {width}x{height}, too large to import"));
    }
    check_side(width, height, max_side)?;
    let buffer_size = reader
        .output_buffer_size()
        .ok_or_else(|| "PNG is too large to import".to_string())?;
    let mut buffer = vec![0u8; buffer_size];
    let frame = reader
        .next_frame(&mut buffer)
        .map_err(|_| "image is not a readable PNG".to_string())?;
    if frame.width != width || frame.height != height || frame.bit_depth != png::BitDepth::Eight {
        return Err("PNG has an unsupported format".to_string());
    }
    let channels = match frame.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::Rgb => 3,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Grayscale => 1,
        png::ColorType::Indexed => return Err("PNG has an unsupported format".to_string()),
    };
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * frame.line_size;
        let line = buffer
            .get(start..start + width as usize * channels)
            .ok_or_else(|| "PNG is truncated".to_string())?;
        for pixel in line.chunks_exact(channels) {
            match channels {
                4 => rgba.extend_from_slice(pixel),
                3 => rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 0xFF]),
                2 => rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]),
                _ => rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], 0xFF]),
            }
        }
    }
    Ok((width, height, rgba))
}

/// JPEG to RGBA8 via zune-jpeg (pure Rust, NEON on arm64).
fn decode_jpeg(bytes: &[u8], max_side: u32) -> Result<(u32, u32, Vec<u8>), String> {
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    // Headers first so the pixel cap is enforced before the
    // full-size RGBA buffer is allocated.
    decoder
        .decode_headers()
        .map_err(|_| "image is not a readable JPEG".to_string())?;
    let info = decoder
        .info()
        .ok_or_else(|| "image is not a readable JPEG".to_string())?;
    let (width, height) = (info.width as u32, info.height as u32);
    if width == 0 || height == 0 || width as u64 * height as u64 > MAX_IMPORT_PIXELS {
        return Err(format!("JPEG is {width}x{height}, too large to import"));
    }
    check_side(width, height, max_side)?;
    let rgba = decoder
        .decode()
        .map_err(|_| "image is not a readable JPEG".to_string())?;
    if rgba.len() != (width * height * 4) as usize {
        return Err("JPEG decoded to an unexpected size".to_string());
    }
    Ok((width, height, rgba))
}

/// Bilinear downscale so the longest side is at most `target`.
/// Alpha is interpolated like color (straight alpha); a
/// premultiplied filter would be better at cutout edges, but
/// box-projected textures rarely have hard alpha edges.
fn downscale(width: u32, height: u32, rgba: &[u8], target: u32) -> (u32, u32, Vec<u8>) {
    let longest = width.max(height);
    if longest <= target {
        return (width, height, rgba.to_vec());
    }
    let scale = target as f32 / longest as f32;
    let out_w = ((width as f32 * scale).round() as u32).max(1);
    let out_h = ((height as f32 * scale).round() as u32).max(1);
    let mut out = Vec::with_capacity((out_w * out_h * 4) as usize);
    for y in 0..out_h {
        // Center-aligned sampling: output pixel centers map to
        // source coordinates, clamped at the edges.
        let src_y = ((y as f32 + 0.5) / scale - 0.5).clamp(0.0, (height - 1) as f32);
        let y0 = src_y.floor() as u32;
        let y1 = (y0 + 1).min(height - 1);
        let fy = src_y - y0 as f32;
        for x in 0..out_w {
            let src_x = ((x as f32 + 0.5) / scale - 0.5).clamp(0.0, (width - 1) as f32);
            let x0 = src_x.floor() as u32;
            let x1 = (x0 + 1).min(width - 1);
            let fx = src_x - x0 as f32;
            for channel in 0..4 {
                let at = |px: u32, py: u32| rgba[((py * width + px) * 4) as usize + channel] as f32;
                let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                out.push((top * (1.0 - fy) + bottom * fy).round() as u8);
            }
        }
    }
    (out_w, out_h, out)
}

/// Encode RGBA8 as PNG. Also used for render output thumbnails
/// by the app, which shares this one encoder.
pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if rgba.len() != (width as usize) * (height as usize) * 4 {
        return Err("pixel buffer does not match image size".to_string());
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|error| format!("could not encode PNG: {error}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|error| format!("could not encode PNG: {error}"))?;
        writer
            .finish()
            .map_err(|error| format!("could not encode PNG: {error}"))?;
    }
    Ok(out)
}

/// One library material. See the module docs for color space.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub id: MaterialId,
    pub name: String,
    /// Linear RGBA. Alpha below 1 renders blended (glass).
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Linear RGB, multiplied by `emissive_strength` in the
    /// shader (and by KHR_materials_emissive_strength in GLB).
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub texture: Option<Arc<TextureData>>,
    /// Material node graph (Phase 6). `None` shades from the
    /// flat fields above; `Some` shades from the graph (the
    /// flat fields stay as the fallback and the starting point
    /// when the graph is removed).
    pub node_graph: Option<NodeGraph>,
}

impl Material {
    /// The gray every new project and primitive starts with.
    /// Close to the pre-material viewport gray so old projects
    /// look the same when they migrate.
    pub fn default_gray(id: MaterialId) -> Self {
        Self {
            id,
            name: "Material".to_string(),
            base_color: [0.55, 0.57, 0.60, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            texture: None,
            node_graph: None,
        }
    }

    /// True when the material must draw in the transparent pass.
    pub fn is_transparent(&self) -> bool {
        if self.base_color[3] < 0.999 {
            return true;
        }
        // A node graph can make alpha vary over UV; sample a
        // few points so a mostly-transparent graph still draws
        // in the blended pass. A graph transparent only in a
        // small UV corner may stay in the opaque pass (its
        // alpha still blends, depth write is the only cost).
        match &self.node_graph {
            Some(graph) => [[0.5, 0.5], [0.25, 0.25], [0.75, 0.75], [0.25, 0.75]]
                .iter()
                .any(|uv| {
                    graph
                        .evaluate_cpu(*uv, 1.0)
                        .is_ok_and(|sample| sample.alpha < 0.999)
                }),
            None => false,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let unit = |values: &[f32]| {
            values
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        };
        if !unit(&self.base_color) {
            return Err(format!(
                "material {:?} base color is out of range",
                self.name
            ));
        }
        if !unit(&[self.metallic, self.roughness]) {
            return Err(format!(
                "material {:?} metallic/roughness is out of range",
                self.name
            ));
        }
        if !unit(&self.emissive) {
            return Err(format!("material {:?} emissive is out of range", self.name));
        }
        if !self.emissive_strength.is_finite() || !(0.0..=100.0).contains(&self.emissive_strength) {
            return Err(format!(
                "material {:?} emissive strength is out of range",
                self.name
            ));
        }
        if let Some(graph) = &self.node_graph {
            graph
                .validate()
                .map_err(|error| format!("material {:?} node graph: {error}", self.name))?;
        }
        if let Some(texture) = &self.texture {
            if texture.width == 0
                || texture.height == 0
                || texture.width > MAX_TEXTURE_DIMENSION
                || texture.height > MAX_TEXTURE_DIMENSION
                || texture.encoded.len() > MAX_TEXTURE_BYTES
                || texture.rgba.len() != (texture.width * texture.height * 4) as usize
            {
                return Err(format!("material {:?} texture is over its caps", self.name));
            }
        }
        Ok(())
    }
}

/// A one-tap material recipe in the Mat panel. Applying one
/// overwrites the shading fields of the active material (name
/// and texture stay), as one undo entry.
#[derive(Clone, Copy, Debug)]
pub struct MaterialPreset {
    pub label: &'static str,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
}

pub const MATERIAL_PRESETS: [MaterialPreset; 6] = [
    MaterialPreset {
        label: "Matte Plastic",
        base_color: [0.65, 0.12, 0.08, 1.0],
        metallic: 0.0,
        roughness: 0.38,
        emissive: [0.0, 0.0, 0.0],
        emissive_strength: 1.0,
    },
    MaterialPreset {
        label: "Metal",
        base_color: [0.85, 0.87, 0.89, 1.0],
        metallic: 1.0,
        roughness: 0.32,
        emissive: [0.0, 0.0, 0.0],
        emissive_strength: 1.0,
    },
    MaterialPreset {
        label: "Gold",
        // Linear form of the usual sRGB gold tint; metals tint
        // their reflections with the base color.
        base_color: [1.0, 0.766, 0.336, 1.0],
        metallic: 1.0,
        roughness: 0.24,
        emissive: [0.0, 0.0, 0.0],
        emissive_strength: 1.0,
    },
    MaterialPreset {
        label: "Glass",
        // Transparent, smooth, slight blue tint. No refraction:
        // it blends, it does not bend light (documented limit).
        base_color: [0.75, 0.88, 1.0, 0.32],
        metallic: 0.0,
        roughness: 0.06,
        emissive: [0.0, 0.0, 0.0],
        emissive_strength: 1.0,
    },
    MaterialPreset {
        label: "Neon",
        base_color: [0.02, 0.05, 0.06, 1.0],
        metallic: 0.0,
        roughness: 0.4,
        emissive: [0.05, 0.85, 1.0],
        emissive_strength: 3.0,
    },
    MaterialPreset {
        label: "Clay",
        base_color: [0.42, 0.15, 0.08, 1.0],
        metallic: 0.0,
        roughness: 0.95,
        emissive: [0.0, 0.0, 0.0],
        emissive_strength: 1.0,
    },
];

impl Material {
    pub fn apply_preset(&mut self, preset: &MaterialPreset) {
        // A preset is a flat recipe; keeping a node graph
        // would hide it entirely, so the graph goes.
        self.node_graph = None;
        self.base_color = preset.base_color;
        self.metallic = preset.metallic;
        self.roughness = preset.roughness;
        self.emissive = preset.emissive;
        self.emissive_strength = preset.emissive_strength;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LightKind {
    Sun,
    Point,
    Spot,
}

impl LightKind {
    pub const ALL: [Self; 3] = [Self::Sun, Self::Point, Self::Spot];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Sun => "Sun",
            Self::Point => "Point",
            Self::Spot => "Spot",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.label() == label)
    }
}

/// Parameters of one light object. Which fields matter depends
/// on the kind: `radius` is the point/spot falloff range,
/// `cone_deg` the spot outer cone half-angle. Sun uses neither
/// (direction comes from the object rotation). Inert fields keep
/// their values so switching kinds later loses nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    /// Linear RGB.
    pub color: [f32; 3],
    pub strength: f32,
    pub radius: f32,
    pub cone_deg: f32,
    /// Sun/spot may cast from one of the two shadow maps;
    /// point lights never cast (cube shadow maps cost six
    /// renders, documented limit). The flag is still stored for
    /// point lights so the UI can say so honestly.
    pub cast_shadow: bool,
}

impl Light {
    pub fn default_for(kind: LightKind) -> Self {
        match kind {
            LightKind::Sun => Self {
                kind,
                color: [1.0, 0.98, 0.94],
                strength: 1.15,
                radius: 30.0,
                cone_deg: 45.0,
                cast_shadow: true,
            },
            LightKind::Point => Self {
                kind,
                color: [1.0, 0.95, 0.88],
                strength: 1.0,
                radius: 12.0,
                cone_deg: 45.0,
                cast_shadow: false,
            },
            LightKind::Spot => Self {
                kind,
                color: [1.0, 0.97, 0.92],
                strength: 1.4,
                radius: 18.0,
                cone_deg: 35.0,
                cast_shadow: true,
            },
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self
            .color
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        {
            return Err("light color is out of range".to_string());
        }
        if !self.strength.is_finite() || !(0.0..=1000.0).contains(&self.strength) {
            return Err("light strength is out of range".to_string());
        }
        if !self.radius.is_finite() || !(0.1..=1000.0).contains(&self.radius) {
            return Err("light radius is out of range".to_string());
        }
        if !self.cone_deg.is_finite() || !(1.0..=89.0).contains(&self.cone_deg) {
            return Err("light cone angle is out of range".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        let pixels: Vec<u8> = rgba.repeat((width * height) as usize);
        encode_png(width, height, &pixels).expect("encode")
    }

    #[test]
    fn presets_are_valid_materials() {
        for preset in MATERIAL_PRESETS {
            let mut material = Material::default_gray(MaterialId(0));
            material.apply_preset(&preset);
            material
                .validate()
                .unwrap_or_else(|error| panic!("{} preset invalid: {error}", preset.label));
        }
        let glass = MATERIAL_PRESETS
            .iter()
            .find(|p| p.label == "Glass")
            .unwrap();
        assert!(glass.base_color[3] < 1.0, "glass is transparent");
        let neon = MATERIAL_PRESETS.iter().find(|p| p.label == "Neon").unwrap();
        assert!(neon.emissive_strength > 1.0, "neon glows past 1");
    }

    #[test]
    fn small_png_imports_byte_for_byte() {
        let bytes = solid_png(8, 4, [200, 40, 30, 255]);
        let texture = TextureData::import(&bytes).expect("import");
        assert_eq!(texture.format, TextureFormat::Png);
        assert_eq!((texture.width, texture.height), (8, 4));
        assert_eq!(texture.encoded, bytes, "kept as-is");
        assert_eq!(&texture.rgba[..4], &[200, 40, 30, 255]);
    }

    #[test]
    fn large_png_downscales_to_cap() {
        // Gradient so the re-encode is not trivially tiny.
        let (width, height) = (2048, 512);
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                pixels.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, 128, 255]);
            }
        }
        let bytes = encode_png(width, height, &pixels).expect("encode");
        let texture = TextureData::import(&bytes).expect("import");
        assert_eq!(texture.width, MAX_TEXTURE_DIMENSION);
        assert_eq!(texture.height, 256);
        assert!(texture.encoded.len() <= MAX_TEXTURE_BYTES);
        assert_eq!(
            texture.rgba.len(),
            (texture.width * texture.height * 4) as usize
        );
    }

    #[test]
    fn import_rejects_non_images_and_garbage() {
        assert!(TextureData::import(b"not an image").is_err());
        assert!(TextureData::import(&[]).is_err());
        // PNG magic but no real chunks.
        assert!(TextureData::import(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]).is_err());
        // JPEG magic but garbage after it.
        assert!(TextureData::import(&[0xFF, 0xD8, 0xFF, 0x00, 0x01]).is_err());
    }

    #[test]
    fn from_encoded_enforces_stored_caps() {
        let bytes = solid_png(2048, 4, [1, 2, 3, 255]);
        let error = TextureData::from_encoded(bytes).expect_err("over dimension cap");
        assert!(error.contains("cap"), "{error}");
        let ok = TextureData::from_encoded(solid_png(4, 4, [9, 9, 9, 255])).expect("small ok");
        assert_eq!(ok.width, 4);
    }

    #[test]
    fn light_defaults_validate() {
        for kind in LightKind::ALL {
            Light::default_for(kind).validate().expect("default valid");
            assert_eq!(LightKind::from_label(kind.label()), Some(kind));
        }
        let mut bad = Light::default_for(LightKind::Spot);
        bad.cone_deg = 120.0;
        assert!(bad.validate().is_err());
    }
    #[test]
    fn jpeg_import_decodes_and_keeps_bytes() {
        // 8x8 red JPEG generated once and embedded; a small
        // JPEG under the caps is stored byte-for-byte.
        use base64::Engine;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode("/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDwKiiivzI/uM//2Q==")
            .expect("fixture base64");
        let texture = TextureData::import(&bytes).expect("jpeg imports");
        assert_eq!(texture.format, TextureFormat::Jpeg);
        assert_eq!((texture.width, texture.height), (8, 8));
        assert_eq!(texture.encoded, bytes, "kept byte-for-byte");
        assert_eq!(texture.rgba.len(), 8 * 8 * 4);
        // Center pixel is red-ish, alpha opaque.
        let center = ((4 * 8 + 4) * 4) as usize;
        assert!(texture.rgba[center] > 150, "red {}", texture.rgba[center]);
        assert!(texture.rgba[center + 1] < 90);
        assert_eq!(texture.rgba[center + 3], 255);
    }
}
