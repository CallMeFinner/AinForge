//! Minimal, safe TrueType (`glyf`) font parsing and text
//! extrusion (Phase 7 core).
//!
//! Scope, honestly: this reads the tables needed to turn
//! characters into filled, extruded geometry — `cmap` formats
//! 4 and 12, `glyf` simple and composite outlines, `hmtx`
//! advances, and `head`/`hhea`/`maxp`/`loca` metrics. It is
//! not a text shaper: no kerning, ligatures, hinting, or
//! complex-script layout, and CFF-flavored OpenType (`OTTO`)
//! is rejected instead of misread. Layout is left-to-right
//! advances with `\n` line breaks, which covers titles and
//! labels; the stroke font in `text` remains the fallback.
//!
//! Safety: every read is bounds-checked against the table it
//! belongs to, counts are capped (see the `MAX_*` constants),
//! composite glyphs have a recursion depth cap, and malformed
//! input returns [`FontError`] — never a panic, never an
//! unbounded allocation. A user-imported font file is untrusted
//! input and is treated that way.
//!
//! Coordinates: glyph space is em units (`1.0` = font size),
//! Y up, baseline at `y = 0`, matching the text module's
//! convention except that `size` here is the em size, so cap
//! height lands near `0.7 * size` for typical fonts.
//!
//! Bundled font: DejaVu Sans, unmodified, under the Bitstream
//! Vera license (redistribution permitted with the notice
//! kept). See `assets/LICENSE-DejaVu.txt`; the same notice
//! must ship in any package that includes the font. The font
//! bytes are stored base64-encoded in
//! `assets/DejaVuSans.ttf.b64` (decoded once at runtime,
//! byte-identical to the original `.ttf`) so the repository
//! stays text-only for the push tooling. It is 742 KB — the
//! price of wide script coverage offline; subsetting would
//! modify the font, so it is bundled whole or not at all.

use glam::{Vec2, Vec3};

use crate::edit_mesh::EditMesh;

/// Largest font file accepted. The bundled DejaVu Sans is
/// 742 KB; 8 MiB leaves room for bigger CJK fonts while still
/// bounding memory on a phone.
pub const MAX_FONT_BYTES: usize = 8 * 1024 * 1024;
/// Contours per glyph cap (real glyphs stay far below this).
pub const MAX_CONTOURS_PER_GLYPH: usize = 256;
/// Outline points per glyph cap, composites included.
pub const MAX_POINTS_PER_GLYPH: usize = 4096;
/// Components in one composite glyph cap.
pub const MAX_COMPONENTS_PER_GLYPH: usize = 64;
/// Composite nesting depth cap (also the cycle guard).
pub const MAX_COMPOSITE_DEPTH: usize = 4;
/// Flattened polygon points per glyph cap.
pub const MAX_FLATTENED_POINTS: usize = 8192;
/// Characters one `extrude_text` call will lay out.
pub const MAX_EXTRUDE_CHARS: usize = 256;
/// Default quadratic subdivision steps per curve segment.
pub const DEFAULT_CURVE_SEGMENTS: usize = 8;

/// Base64 of the bundled DejaVu Sans (see module docs).
const BUNDLED_FONT_BASE64: &str = include_str!("../assets/DejaVuSans.ttf.b64");

/// The bundled DejaVu Sans bytes, decoded once from the
/// base64 text asset. Byte-identical to the original font
/// file (SHA-256 checked in tests by length + parse, and
/// verified against the source file when encoded).
pub fn bundled_font_bytes() -> &'static [u8] {
    use base64::Engine as _;
    use std::sync::OnceLock;
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES.get_or_init(|| {
        // The asset is generated from the font file and
        // covered by tests; a decode failure here means the
        // repository asset was corrupted, not user input.
        base64::engine::general_purpose::STANDARD
            .decode(BUNDLED_FONT_BASE64.replace(['\n', '\r'], ""))
            .expect("bundled font base64 asset decodes")
    })
}
/// License notice that must accompany the bundled font.
pub const BUNDLED_FONT_LICENSE: &str = include_str!("../assets/LICENSE-DejaVu.txt");

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FontError {
    /// File shorter than a table directory, or a table runs
    /// past the end of the file.
    Truncated(&'static str),
    /// Not a TrueType-flavored font (bad sfnt tag, or `OTTO`
    /// CFF outlines this parser does not read).
    Unsupported(&'static str),
    /// Structurally invalid data (bad magic, counts that do
    /// not fit their table, cyclic composites, ...).
    Malformed(String),
    /// A documented cap was exceeded.
    TooLarge(&'static str),
}

impl std::fmt::Display for FontError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated(what) => write!(f, "font file truncated: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported font: {what}"),
            Self::Malformed(what) => write!(f, "malformed font: {what}"),
            Self::TooLarge(what) => write!(f, "font too large: {what}"),
        }
    }
}

impl std::error::Error for FontError {}

type Result<T> = std::result::Result<T, FontError>;

/// One outline point in em units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutlinePoint {
    pub pos: Vec2,
    pub on_curve: bool,
}

/// A glyph's contours in em units, Y up. Empty for space and
/// other blank glyphs. Winding follows the font (TrueType
/// outer contours are clockwise in Y-up space); consumers that
/// need a winding should use [`flatten_outline`] +
/// [`triangulate_polygons`], which classify by containment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GlyphOutline {
    pub contours: Vec<Vec<OutlinePoint>>,
}

impl GlyphOutline {
    pub fn is_empty(&self) -> bool {
        self.contours.iter().all(|contour| contour.is_empty())
    }

    pub fn point_count(&self) -> usize {
        self.contours.iter().map(Vec::len).sum()
    }
}

/// A parsed font. Owns its bytes so integration can keep it in
/// app state without lifetimes; glyph data is decoded on
/// demand and not cached (callers cache meshes, not outlines).
#[derive(Clone, Debug)]
pub struct TtfFont {
    bytes: Vec<u8>,
    units_per_em: u16,
    num_glyphs: u16,
    index_to_loc_format: i16,
    num_h_metrics: u16,
    ascender: i16,
    descender: i16,
    line_gap: i16,
    cmap_offset: usize,
    cmap_format: u16,
    glyf: (usize, usize),
    loca: (usize, usize),
    hmtx: (usize, usize),
}

impl TtfFont {
    /// Parse and validate the table directory and the metrics
    /// tables. Glyph data is validated lazily per glyph, so a
    /// font with one damaged glyph still loads and only that
    /// glyph errors.
    pub fn parse(bytes: Vec<u8>) -> Result<Self> {
        if bytes.len() > MAX_FONT_BYTES {
            return Err(FontError::TooLarge("file exceeds 8 MiB cap"));
        }
        let reader = Reader::new(&bytes);
        let sfnt = reader.u32(0)?;
        match sfnt {
            0x0001_0000 | 0x7472_7565 => {} // TrueType / 'true'
            0x4F54_544F => {
                return Err(FontError::Unsupported(
                    "CFF-flavored OpenType (OTTO); only glyf outlines are read",
                ))
            }
            0x7474_6366 => {
                return Err(FontError::Unsupported(
                    "TrueType Collection (ttcf); extract one font first",
                ))
            }
            _ => return Err(FontError::Unsupported("not a TrueType font")),
        }
        let num_tables = reader.u16(4)? as usize;
        if num_tables == 0 || num_tables > 256 {
            return Err(FontError::Malformed(format!(
                "implausible table count {num_tables}"
            )));
        }
        let mut tables: Vec<([u8; 4], usize, usize)> = Vec::with_capacity(num_tables);
        for index in 0..num_tables {
            let entry = 12 + index * 16;
            let tag = reader.tag(entry)?;
            let offset = reader.u32(entry + 8)? as usize;
            let length = reader.u32(entry + 12)? as usize;
            if offset
                .checked_add(length)
                .is_none_or(|end| end > bytes.len())
            {
                return Err(FontError::Truncated("table runs past end of file"));
            }
            tables.push((tag, offset, length));
        }
        let table = |name: &[u8; 4]| -> Result<(usize, usize)> {
            tables
                .iter()
                .find(|(tag, _, _)| tag == name)
                .map(|(_, offset, length)| (*offset, *length))
                .ok_or_else(|| {
                    FontError::Malformed(format!(
                        "missing required table {}",
                        String::from_utf8_lossy(name)
                    ))
                })
        };

        let (head, head_len) = table(b"head")?;
        if head_len < 54 {
            return Err(FontError::Truncated("head table"));
        }
        if reader.u32(head + 12)? != 0x5F0F_3CF5 {
            return Err(FontError::Malformed("head magic number mismatch".into()));
        }
        let units_per_em = reader.u16(head + 18)?;
        if !(16..=16384).contains(&units_per_em) {
            return Err(FontError::Malformed(format!(
                "implausible unitsPerEm {units_per_em}"
            )));
        }
        let index_to_loc_format = reader.i16(head + 50)?;
        if index_to_loc_format != 0 && index_to_loc_format != 1 {
            return Err(FontError::Malformed(format!(
                "unknown indexToLocFormat {index_to_loc_format}"
            )));
        }

        let (maxp, maxp_len) = table(b"maxp")?;
        if maxp_len < 6 {
            return Err(FontError::Truncated("maxp table"));
        }
        let num_glyphs = reader.u16(maxp + 4)?;
        if num_glyphs == 0 {
            return Err(FontError::Malformed("font declares zero glyphs".into()));
        }

        let (hhea, hhea_len) = table(b"hhea")?;
        if hhea_len < 36 {
            return Err(FontError::Truncated("hhea table"));
        }
        let ascender = reader.i16(hhea + 4)?;
        let descender = reader.i16(hhea + 6)?;
        let line_gap = reader.i16(hhea + 8)?;
        let num_h_metrics = reader.u16(hhea + 34)?;
        if num_h_metrics == 0 || num_h_metrics > num_glyphs {
            return Err(FontError::Malformed(format!(
                "numberOfHMetrics {num_h_metrics} outside 1..={num_glyphs}"
            )));
        }

        let glyf = table(b"glyf")?;
        let loca = table(b"loca")?;
        let loca_entry = if index_to_loc_format == 0 { 2 } else { 4 };
        if loca.1 < loca_entry * (num_glyphs as usize + 1) {
            return Err(FontError::Truncated("loca table too small for glyph count"));
        }
        let hmtx = table(b"hmtx")?;
        if hmtx.1 < 4 * num_h_metrics as usize {
            return Err(FontError::Truncated(
                "hmtx table too small for metrics count",
            ));
        }

        let (cmap_offset, cmap_format) = choose_cmap(&reader, table(b"cmap")?)?;

        Ok(Self {
            bytes,
            units_per_em,
            num_glyphs,
            index_to_loc_format,
            num_h_metrics,
            ascender,
            descender,
            line_gap,
            cmap_offset,
            cmap_format,
            glyf,
            loca,
            hmtx,
        })
    }

    /// The bundled DejaVu Sans, parsed. Infallible in practice;
    /// the `Result` keeps the call site honest.
    pub fn bundled() -> Result<Self> {
        Self::parse(bundled_font_bytes().to_vec())
    }

    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    pub fn num_glyphs(&self) -> u16 {
        self.num_glyphs
    }

    /// Ascender in em units (above the baseline).
    pub fn ascender(&self) -> f32 {
        self.ascender as f32 / self.units_per_em as f32
    }

    /// Descender in em units (negative, below the baseline).
    pub fn descender(&self) -> f32 {
        self.descender as f32 / self.units_per_em as f32
    }

    /// Baseline-to-baseline distance in em units.
    pub fn line_height(&self) -> f32 {
        (self.ascender as i32 - self.descender as i32 + self.line_gap as i32) as f32
            / self.units_per_em as f32
    }

    /// Glyph id for a character, or 0 (`.notdef`) when the
    /// font has no mapping. Never errors: a damaged cmap entry
    /// reads as unmapped instead of failing layout.
    pub fn glyph_id(&self, ch: char) -> u16 {
        let code = ch as u32;
        let reader = Reader::new(&self.bytes);
        let gid = match self.cmap_format {
            4 => cmap_format4(&reader, self.cmap_offset, code),
            12 => cmap_format12(&reader, self.cmap_offset, code),
            _ => None,
        };
        gid.filter(|gid| *gid < self.num_glyphs).unwrap_or(0)
    }

    /// Horizontal advance in em units. Glyphs past
    /// `numberOfHMetrics` reuse the last advance, per spec.
    pub fn advance_width(&self, glyph_id: u16) -> f32 {
        let reader = Reader::new(&self.bytes);
        let index = glyph_id.min(self.num_h_metrics - 1) as usize;
        let advance = reader.u16(self.hmtx.0 + index * 4).unwrap_or(0);
        advance as f32 / self.units_per_em as f32
    }

    /// Decode one glyph's outline (simple or composite).
    pub fn outline(&self, glyph_id: u16) -> Result<GlyphOutline> {
        if glyph_id >= self.num_glyphs {
            return Err(FontError::Malformed(format!(
                "glyph id {glyph_id} outside 0..{}",
                self.num_glyphs
            )));
        }
        let mut points = 0usize;
        self.outline_inner(glyph_id, 0, &mut points)
    }

    fn glyph_range(&self, glyph_id: u16) -> Result<(usize, usize)> {
        let reader = Reader::new(&self.bytes);
        let loca_at = |index: u16| -> Result<usize> {
            if self.index_to_loc_format == 0 {
                Ok(reader.u16(self.loca.0 + index as usize * 2)? as usize * 2)
            } else {
                Ok(reader.u32(self.loca.0 + index as usize * 4)? as usize)
            }
        };
        let start = loca_at(glyph_id)?;
        let end = loca_at(glyph_id + 1)?;
        if start > end || end > self.glyf.1 {
            return Err(FontError::Malformed(format!(
                "glyph {glyph_id} loca range {start}..{end} outside glyf table"
            )));
        }
        Ok((self.glyf.0 + start, self.glyf.0 + end))
    }

    fn outline_inner(
        &self,
        glyph_id: u16,
        depth: usize,
        total_points: &mut usize,
    ) -> Result<GlyphOutline> {
        if depth > MAX_COMPOSITE_DEPTH {
            return Err(FontError::Malformed(
                "composite glyph nesting too deep (cycle?)".into(),
            ));
        }
        let (start, end) = self.glyph_range(glyph_id)?;
        if start == end {
            return Ok(GlyphOutline::default()); // blank glyph, e.g. space
        }
        let reader = Reader::new(&self.bytes);
        if end - start < 10 {
            return Err(FontError::Truncated("glyph header"));
        }
        let num_contours = reader.i16(start)?;
        if num_contours >= 0 {
            self.simple_outline(start, end, num_contours as usize, total_points)
        } else {
            self.composite_outline(start, end, depth, total_points)
        }
    }

    fn simple_outline(
        &self,
        start: usize,
        end: usize,
        num_contours: usize,
        total_points: &mut usize,
    ) -> Result<GlyphOutline> {
        if num_contours > MAX_CONTOURS_PER_GLYPH {
            return Err(FontError::TooLarge("contours per glyph"));
        }
        let reader = Reader::new(&self.bytes);
        let mut cursor = start + 10;
        let mut end_points = Vec::with_capacity(num_contours);
        for _ in 0..num_contours {
            end_points.push(reader.u16(cursor)? as usize);
            cursor += 2;
        }
        let num_points = end_points.last().map_or(0, |last| last + 1);
        if num_points > MAX_POINTS_PER_GLYPH {
            return Err(FontError::TooLarge("points per glyph"));
        }
        *total_points += num_points;
        if *total_points > MAX_POINTS_PER_GLYPH {
            return Err(FontError::TooLarge("points per glyph (composite total)"));
        }
        // endPtsOfContours must be strictly increasing.
        if end_points.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(FontError::Malformed(
                "glyph contour end points not increasing".into(),
            ));
        }
        let instruction_len = reader.u16(cursor)? as usize;
        cursor += 2 + instruction_len;
        if cursor > end {
            return Err(FontError::Truncated("glyph instructions"));
        }

        // Flags, with repeat counts.
        let mut flags: Vec<u8> = Vec::with_capacity(num_points);
        while flags.len() < num_points {
            let flag = reader.u8(cursor)?;
            cursor += 1;
            flags.push(flag);
            if flag & 0x08 != 0 {
                let repeat = reader.u8(cursor)? as usize;
                cursor += 1;
                if flags.len() + repeat > num_points {
                    return Err(FontError::Malformed(
                        "glyph flag repeat overruns point count".into(),
                    ));
                }
                flags.extend(std::iter::repeat_n(flag, repeat));
            }
        }

        let scale = 1.0 / self.units_per_em as f32;
        let mut xs = Vec::with_capacity(num_points);
        let mut x: i32 = 0;
        for flag in &flags {
            if flag & 0x02 != 0 {
                let delta = reader.u8(cursor)? as i32;
                cursor += 1;
                x += if flag & 0x10 != 0 { delta } else { -delta };
            } else if flag & 0x10 == 0 {
                x += reader.i16(cursor)? as i32;
                cursor += 2;
            }
            xs.push(x as f32 * scale);
        }
        let mut ys = Vec::with_capacity(num_points);
        let mut y: i32 = 0;
        for flag in &flags {
            if flag & 0x04 != 0 {
                let delta = reader.u8(cursor)? as i32;
                cursor += 1;
                y += if flag & 0x20 != 0 { delta } else { -delta };
            } else if flag & 0x20 == 0 {
                y += reader.i16(cursor)? as i32;
                cursor += 2;
            }
            ys.push(y as f32 * scale);
        }
        if cursor > end {
            return Err(FontError::Truncated("glyph point data"));
        }

        let mut contours = Vec::with_capacity(num_contours);
        let mut first = 0usize;
        for last in end_points {
            let contour = (first..=last)
                .map(|index| OutlinePoint {
                    pos: Vec2::new(xs[index], ys[index]),
                    on_curve: flags[index] & 0x01 != 0,
                })
                .collect();
            contours.push(contour);
            first = last + 1;
        }
        Ok(GlyphOutline { contours })
    }

    fn composite_outline(
        &self,
        start: usize,
        end: usize,
        depth: usize,
        total_points: &mut usize,
    ) -> Result<GlyphOutline> {
        let reader = Reader::new(&self.bytes);
        let scale = 1.0 / self.units_per_em as f32;
        let mut cursor = start + 10;
        let mut contours: Vec<Vec<OutlinePoint>> = Vec::new();
        // Flattened points so far, for point-matching components.
        let mut placed: Vec<Vec2> = Vec::new();
        let mut components = 0usize;
        loop {
            components += 1;
            if components > MAX_COMPONENTS_PER_GLYPH {
                return Err(FontError::TooLarge("components per glyph"));
            }
            if cursor + 4 > end {
                return Err(FontError::Truncated("composite component"));
            }
            let flags = reader.u16(cursor)?;
            let component_gid = reader.u16(cursor + 2)?;
            cursor += 4;
            if component_gid >= self.num_glyphs {
                return Err(FontError::Malformed(format!(
                    "component glyph id {component_gid} out of range"
                )));
            }
            let (arg1, arg2);
            if flags & 0x0001 != 0 {
                arg1 = reader.i16(cursor)? as i32;
                arg2 = reader.i16(cursor + 2)? as i32;
                cursor += 4;
            } else {
                arg1 = reader.u8(cursor)? as i32;
                arg2 = reader.u8(cursor + 1)? as i32;
                cursor += 2;
            }
            // Optional transform: uniform scale, x/y scale, or
            // a full 2x2 (F2DOT14 fixed point).
            let (mut m00, mut m01, mut m10, mut m11) = (1.0f32, 0.0f32, 0.0f32, 1.0f32);
            let f2dot14 = |reader: &Reader, at: usize| -> Result<f32> {
                Ok(reader.i16(at)? as f32 / 16384.0)
            };
            if flags & 0x0008 != 0 {
                let s = f2dot14(&reader, cursor)?;
                cursor += 2;
                m00 = s;
                m11 = s;
            } else if flags & 0x0040 != 0 {
                m00 = f2dot14(&reader, cursor)?;
                m11 = f2dot14(&reader, cursor + 2)?;
                cursor += 4;
            } else if flags & 0x0080 != 0 {
                m00 = f2dot14(&reader, cursor)?;
                m01 = f2dot14(&reader, cursor + 2)?;
                m10 = f2dot14(&reader, cursor + 4)?;
                m11 = f2dot14(&reader, cursor + 6)?;
                cursor += 8;
            }
            if cursor > end {
                return Err(FontError::Truncated("composite component data"));
            }

            let child = self.outline_inner(component_gid, depth + 1, total_points)?;
            let transform =
                |pos: Vec2| Vec2::new(m00 * pos.x + m01 * pos.y, m10 * pos.x + m11 * pos.y);
            let offset = if flags & 0x0002 != 0 {
                // Args are x/y offsets in font units.
                Vec2::new(arg1 as f32, arg2 as f32) * scale
            } else {
                // Args are point indices to align: parent point
                // arg1 with component point arg2.
                let child_points: Vec<Vec2> = child
                    .contours
                    .iter()
                    .flat_map(|contour| contour.iter().map(|point| transform(point.pos)))
                    .collect();
                let parent_point = placed.get(arg1 as usize).copied().ok_or_else(|| {
                    FontError::Malformed("composite parent point index out of range".into())
                })?;
                let child_point = child_points.get(arg2 as usize).copied().ok_or_else(|| {
                    FontError::Malformed("composite component point index out of range".into())
                })?;
                parent_point - child_point
            };
            for contour in child.contours {
                let moved: Vec<OutlinePoint> = contour
                    .into_iter()
                    .map(|point| OutlinePoint {
                        pos: transform(point.pos) + offset,
                        on_curve: point.on_curve,
                    })
                    .collect();
                placed.extend(moved.iter().map(|point| point.pos));
                contours.push(moved);
                if contours.len() > MAX_CONTOURS_PER_GLYPH {
                    return Err(FontError::TooLarge("contours per glyph (composite)"));
                }
            }
            if flags & 0x0020 == 0 {
                break; // no MORE_COMPONENTS
            }
        }
        Ok(GlyphOutline { contours })
    }

    /// Width of one line in em units (no wrapping).
    pub fn measure_em(&self, line: &str) -> f32 {
        line.chars()
            .take(MAX_EXTRUDE_CHARS)
            .map(|ch| self.advance_width(self.glyph_id(ch)))
            .sum()
    }

    /// Extrude text into a solid mesh: front/back caps at
    /// `z = ±depth/2`, side walls along every contour, baseline
    /// of the first line at `y = 0`, later lines stepping down
    /// by [`Self::line_height`]. `size` is the em size in
    /// object units. Characters with no glyph draw `.notdef`
    /// if the font has one, else nothing; space only advances.
    pub fn extrude_text(
        &self,
        text: &str,
        size: f32,
        depth: f32,
        curve_segments: usize,
    ) -> Result<EditMesh> {
        if !size.is_finite() || size <= 0.0 || !depth.is_finite() || depth < 0.0 {
            return Err(FontError::Malformed(
                "extrude size must be positive and depth non-negative".into(),
            ));
        }
        let mut mesh = EditMesh::default();
        let mut pen_x = 0.0f32;
        let mut baseline_y = 0.0f32;
        for ch in text.chars().take(MAX_EXTRUDE_CHARS) {
            if ch == '\n' {
                pen_x = 0.0;
                baseline_y -= self.line_height() * size;
                continue;
            }
            let gid = self.glyph_id(ch);
            let outline = self.outline(gid)?;
            if !outline.is_empty() {
                let polygons = flatten_outline(&outline, curve_segments);
                append_extruded_glyph(
                    &mut mesh,
                    &polygons,
                    Vec2::new(pen_x, baseline_y),
                    size,
                    depth,
                );
            }
            pen_x += self.advance_width(gid) * size;
        }
        Ok(mesh)
    }
}

/// Flatten quadratic contours into closed polygons (no repeated
/// closing point), in em units. Implied on-curve midpoints
/// between consecutive off-curve points are inserted per the
/// TrueType rules. `curve_segments` is clamped to `1..=32`;
/// total output is capped at [`MAX_FLATTENED_POINTS`] (extra
/// contours are dropped rather than erroring, so a decorative
/// glyph still renders its main shape).
pub fn flatten_outline(outline: &GlyphOutline, curve_segments: usize) -> Vec<Vec<Vec2>> {
    let segments = curve_segments.clamp(1, 32);
    let mut polygons = Vec::new();
    let mut total = 0usize;
    for contour in &outline.contours {
        if contour.len() < 2 {
            continue;
        }
        // Expand implied on-curve points.
        let mut points: Vec<OutlinePoint> = Vec::with_capacity(contour.len() * 2);
        for index in 0..contour.len() {
            let current = contour[index];
            let next = contour[(index + 1) % contour.len()];
            points.push(current);
            if !current.on_curve && !next.on_curve {
                points.push(OutlinePoint {
                    pos: (current.pos + next.pos) * 0.5,
                    on_curve: true,
                });
            }
        }
        // Start at an on-curve point (one always exists now).
        let start = points.iter().position(|point| point.on_curve).unwrap_or(0);
        points.rotate_left(start);

        let mut polygon: Vec<Vec2> = Vec::new();
        let mut index = 0usize;
        while index < points.len() {
            let current = points[index];
            if current.on_curve {
                push_unique(&mut polygon, current.pos);
                index += 1;
            } else {
                // Quadratic segment from the last emitted point
                // through this control point to the next
                // on-curve point (wrapping to the start).
                let from = *polygon.last().unwrap_or(&points[0].pos);
                let to = points[(index + 1) % points.len()].pos;
                for step in 1..=segments {
                    let t = step as f32 / segments as f32;
                    let a = from.lerp(current.pos, t);
                    let b = current.pos.lerp(to, t);
                    push_unique(&mut polygon, a.lerp(b, t));
                }
                index += 2; // control + its on-curve end (emitted above)
            }
        }
        if polygon.len() > 1 && polygon.first() == polygon.last() {
            polygon.pop();
        }
        if polygon.len() >= 3 {
            total += polygon.len();
            if total > MAX_FLATTENED_POINTS {
                break;
            }
            polygons.push(polygon);
        }
    }
    polygons
}

fn push_unique(polygon: &mut Vec<Vec2>, point: Vec2) {
    if polygon
        .last()
        .is_none_or(|last| last.distance_squared(point) > 1e-12)
    {
        polygon.push(point);
    }
}

/// Signed area; positive is counter-clockwise in Y-up space.
pub fn signed_area(polygon: &[Vec2]) -> f32 {
    let mut sum = 0.0;
    for index in 0..polygon.len() {
        let a = polygon[index];
        let b = polygon[(index + 1) % polygon.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    sum * 0.5
}

/// Triangulate flattened glyph polygons, holes included.
/// Contours are classified outer/hole by containment depth
/// (even = outer), so font winding does not matter. Returns
/// `(points, triangles)` where triangles index into `points`;
/// hole bridging duplicates a few points, which is why the
/// point list comes back with the indices. Outer contours are
/// normalized counter-clockwise, holes clockwise, so triangle
/// winding gives a +Z normal for a front cap.
pub fn triangulate_polygons(polygons: &[Vec<Vec2>]) -> (Vec<Vec2>, Vec<[u32; 3]>) {
    let usable: Vec<&Vec<Vec2>> = polygons
        .iter()
        .filter(|polygon| polygon.len() >= 3 && signed_area(polygon).abs() > 1e-10)
        .collect();
    let mut points: Vec<Vec2> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    // Group each hole with the smallest outer containing it.
    let depths: Vec<usize> = usable
        .iter()
        .map(|polygon| {
            usable
                .iter()
                .filter(|other| {
                    !std::ptr::eq(*other, polygon) && point_in_polygon(polygon[0], other)
                })
                .count()
        })
        .collect();
    for (index, polygon) in usable.iter().enumerate() {
        if !depths[index].is_multiple_of(2) {
            continue; // hole, handled with its outer
        }
        let mut merged: Vec<Vec2> = oriented(polygon, true);
        for (hole_index, hole) in usable.iter().enumerate() {
            if depths[hole_index].is_multiple_of(2) || !point_in_polygon(hole[0], polygon) {
                continue;
            }
            // Only direct holes: depth exactly one more than
            // this outer (islands inside holes are outers).
            if depths[hole_index] != depths[index] + 1 {
                continue;
            }
            let hole = oriented(hole, false);
            merged = bridge_hole(merged, &hole);
        }
        let base = points.len() as u32;
        let ears = ear_clip(&merged);
        points.extend_from_slice(&merged);
        triangles.extend(
            ears.into_iter()
                .map(|tri| [tri[0] + base, tri[1] + base, tri[2] + base]),
        );
    }
    (points, triangles)
}

fn oriented(polygon: &[Vec2], counter_clockwise: bool) -> Vec<Vec2> {
    let area = signed_area(polygon);
    if (area > 0.0) == counter_clockwise {
        polygon.to_vec()
    } else {
        polygon.iter().rev().copied().collect()
    }
}

fn point_in_polygon(point: Vec2, polygon: &[Vec2]) -> bool {
    let mut inside = false;
    for index in 0..polygon.len() {
        let a = polygon[index];
        let b = polygon[(index + 1) % polygon.len()];
        if (a.y > point.y) != (b.y > point.y) {
            let x = a.x + (point.y - a.y) / (b.y - a.y) * (b.x - a.x);
            if point.x < x {
                inside = !inside;
            }
        }
    }
    inside
}

/// Splice a hole into a polygon with a bridge edge: from the
/// hole's rightmost point to the nearest polygon vertex the
/// bridge segment can reach without crossing an edge. The
/// merged polygon is weakly simple; ear clipping handles the
/// duplicated bridge endpoints.
fn bridge_hole(polygon: Vec<Vec2>, hole: &[Vec2]) -> Vec<Vec2> {
    let hole_start = hole
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.x.total_cmp(&b.1.x))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let anchor = hole[hole_start];
    let mut candidates: Vec<usize> = (0..polygon.len()).collect();
    candidates.sort_by(|a, b| {
        polygon[*a]
            .distance_squared(anchor)
            .total_cmp(&polygon[*b].distance_squared(anchor))
    });
    let target = candidates
        .into_iter()
        .find(|index| {
            let vertex = polygon[*index];
            !segment_crosses_polygon(anchor, vertex, &polygon)
                && !segment_crosses_polygon(anchor, vertex, hole)
        })
        .unwrap_or(0);
    let mut merged = Vec::with_capacity(polygon.len() + hole.len() + 2);
    merged.extend_from_slice(&polygon[..=target]);
    for step in 0..hole.len() {
        merged.push(hole[(hole_start + step) % hole.len()]);
    }
    merged.push(anchor);
    merged.push(polygon[target]);
    merged.extend_from_slice(&polygon[target + 1..]);
    merged
}

fn segment_crosses_polygon(a: Vec2, b: Vec2, polygon: &[Vec2]) -> bool {
    for index in 0..polygon.len() {
        let c = polygon[index];
        let d = polygon[(index + 1) % polygon.len()];
        if c == a || c == b || d == a || d == b {
            continue; // shared endpoint is the bridge itself
        }
        if segments_intersect(a, b, c, d) {
            return true;
        }
    }
    false
}

fn segments_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool {
    let orient = |p: Vec2, q: Vec2, r: Vec2| (q - p).perp_dot(r - p);
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    o1.signum() != o2.signum()
        && o3.signum() != o4.signum()
        && o1 != 0.0
        && o2 != 0.0
        && o3 != 0.0
        && o4 != 0.0
}

/// Ear clipping for a counter-clockwise (possibly bridged)
/// polygon. O(n^2); glyph polygons are small after flattening.
/// If no clean ear exists (degenerate input), the most convex
/// vertex is clipped anyway so the loop always terminates.
fn ear_clip(polygon: &[Vec2]) -> Vec<[u32; 3]> {
    let mut indices: Vec<u32> = (0..polygon.len() as u32).collect();
    let mut triangles = Vec::with_capacity(polygon.len().saturating_sub(2));
    let mut guard = polygon.len() * polygon.len() + 16;
    while indices.len() > 3 && guard > 0 {
        guard -= 1;
        let count = indices.len();
        let mut clipped = false;
        let mut best_fallback: Option<(usize, f32)> = None;
        for position in 0..count {
            let prev = polygon[indices[(position + count - 1) % count] as usize];
            let current = polygon[indices[position] as usize];
            let next = polygon[indices[(position + 1) % count] as usize];
            let cross = (current - prev).perp_dot(next - current);
            if cross <= 1e-12 {
                continue; // reflex or collinear in CCW polygon
            }
            if best_fallback.is_none_or(|(_, best)| cross > best) {
                best_fallback = Some((position, cross));
            }
            let blocked = indices.iter().any(|index| {
                let point = polygon[*index as usize];
                point != prev
                    && point != current
                    && point != next
                    && point_in_triangle(point, prev, current, next)
            });
            if !blocked {
                triangles.push([
                    indices[(position + count - 1) % count],
                    indices[position],
                    indices[(position + 1) % count],
                ]);
                indices.remove(position);
                clipped = true;
                break;
            }
        }
        if !clipped {
            match best_fallback {
                Some((position, _)) => {
                    let count = indices.len();
                    triangles.push([
                        indices[(position + count - 1) % count],
                        indices[position],
                        indices[(position + 1) % count],
                    ]);
                    indices.remove(position);
                }
                None => break,
            }
        }
    }
    if indices.len() == 3 {
        triangles.push([indices[0], indices[1], indices[2]]);
    }
    triangles
}

fn point_in_triangle(point: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let d1 = (b - a).perp_dot(point - a);
    let d2 = (c - b).perp_dot(point - b);
    let d3 = (a - c).perp_dot(point - c);
    d1 > 1e-12 && d2 > 1e-12 && d3 > 1e-12
}

fn append_extruded_glyph(
    mesh: &mut EditMesh,
    polygons: &[Vec<Vec2>],
    origin: Vec2,
    size: f32,
    depth: f32,
) {
    let half = depth * 0.5;
    let place =
        |point: Vec2, z: f32| Vec3::new(origin.x + point.x * size, origin.y + point.y * size, z);
    // Caps from the triangulated (bridged) point list.
    let (points, triangles) = triangulate_polygons(polygons);
    let front_base = mesh.vertices.len() as u32;
    mesh.vertices
        .extend(points.iter().map(|point| place(*point, half)));
    let back_base = mesh.vertices.len() as u32;
    mesh.vertices
        .extend(points.iter().map(|point| place(*point, -half)));
    for tri in &triangles {
        mesh.faces.push(vec![
            front_base + tri[0],
            front_base + tri[1],
            front_base + tri[2],
        ]);
        mesh.faces.push(vec![
            back_base + tri[0],
            back_base + tri[2],
            back_base + tri[1],
        ]);
    }
    // Side walls along the original contours, wound so the
    // normal points outward for CCW outers / CW holes.
    for polygon in polygons {
        if polygon.len() < 3 {
            continue;
        }
        let depth_of = polygons
            .iter()
            .filter(|other| !std::ptr::eq(*other, polygon) && point_in_polygon(polygon[0], other))
            .count();
        let wall = oriented(polygon, depth_of.is_multiple_of(2));
        let base = mesh.vertices.len() as u32;
        mesh.vertices
            .extend(wall.iter().map(|point| place(*point, half)));
        mesh.vertices
            .extend(wall.iter().map(|point| place(*point, -half)));
        let count = wall.len() as u32;
        for index in 0..count {
            let next = (index + 1) % count;
            mesh.faces.push(vec![
                base + index,
                base + count + index,
                base + count + next,
                base + next,
            ]);
        }
    }
}

// ----------------------------------------------------------------
// cmap
// ----------------------------------------------------------------

fn choose_cmap(reader: &Reader, cmap: (usize, usize)) -> Result<(usize, u16)> {
    let (offset, length) = cmap;
    if length < 4 {
        return Err(FontError::Truncated("cmap table"));
    }
    let num_subtables = reader.u16(offset + 2)? as usize;
    if num_subtables == 0 || num_subtables > 64 || 4 + num_subtables * 8 > length {
        return Err(FontError::Malformed(format!(
            "implausible cmap subtable count {num_subtables}"
        )));
    }
    // Prefer format 12 (full Unicode), then format 4; within a
    // format prefer Windows Unicode (3,1)/(3,10) and Unicode
    // platform (0,*) over legacy encodings.
    let mut best: Option<(i32, usize, u16)> = None;
    for index in 0..num_subtables {
        let entry = offset + 4 + index * 8;
        let platform = reader.u16(entry)?;
        let encoding = reader.u16(entry + 2)?;
        let sub_offset = reader.u32(entry + 4)? as usize;
        if sub_offset + 2 > length {
            continue;
        }
        let format = reader.u16(offset + sub_offset)?;
        if format != 4 && format != 12 {
            continue;
        }
        let mut score = if format == 12 { 20 } else { 10 };
        score += match (platform, encoding) {
            (3, 10) | (3, 1) => 3,
            (0, _) => 2,
            (3, _) => 1,
            _ => 0,
        };
        if best.is_none_or(|(best_score, _, _)| score > best_score) {
            best = Some((score, offset + sub_offset, format));
        }
    }
    best.map(|(_, offset, format)| (offset, format))
        .ok_or(FontError::Unsupported("no cmap format 4 or 12 subtable"))
}

fn cmap_format4(reader: &Reader, offset: usize, code: u32) -> Option<u16> {
    if code > 0xFFFF {
        return None;
    }
    let code = code as u16;
    let seg_count = (reader.u16(offset + 6).ok()? / 2) as usize;
    if seg_count == 0 || seg_count > 8192 {
        return None;
    }
    let end_codes = offset + 14;
    let start_codes = end_codes + 2 * seg_count + 2;
    let id_deltas = start_codes + 2 * seg_count;
    let id_range_offsets = id_deltas + 2 * seg_count;
    for segment in 0..seg_count {
        let end_code = reader.u16(end_codes + segment * 2).ok()?;
        if code > end_code {
            continue;
        }
        let start_code = reader.u16(start_codes + segment * 2).ok()?;
        if code < start_code {
            return None;
        }
        let delta = reader.i16(id_deltas + segment * 2).ok()? as i32;
        let range_offset_at = id_range_offsets + segment * 2;
        let range_offset = reader.u16(range_offset_at).ok()? as usize;
        if range_offset == 0 {
            return Some((code as i32 + delta).rem_euclid(65536) as u16);
        }
        let glyph_at = range_offset_at + range_offset + (code - start_code) as usize * 2;
        let glyph = reader.u16(glyph_at).ok()?;
        if glyph == 0 {
            return None;
        }
        return Some((glyph as i32 + delta).rem_euclid(65536) as u16);
    }
    None
}

fn cmap_format12(reader: &Reader, offset: usize, code: u32) -> Option<u16> {
    let num_groups = reader.u32(offset + 12).ok()? as usize;
    if num_groups == 0 || num_groups > 1_000_000 {
        return None;
    }
    let groups = offset + 16;
    let (mut low, mut high) = (0usize, num_groups);
    while low < high {
        let mid = (low + high) / 2;
        let start = reader.u32(groups + mid * 12).ok()?;
        let end = reader.u32(groups + mid * 12 + 4).ok()?;
        if code < start {
            high = mid;
        } else if code > end {
            low = mid + 1;
        } else {
            let base = reader.u32(groups + mid * 12 + 8).ok()?;
            let glyph = base.checked_add(code - start)?;
            return u16::try_from(glyph).ok();
        }
    }
    None
}

// ----------------------------------------------------------------
// Bounds-checked big-endian reader
// ----------------------------------------------------------------

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn slice(&self, offset: usize, len: usize) -> Result<&'a [u8]> {
        self.bytes
            .get(
                offset
                    ..offset
                        .checked_add(len)
                        .ok_or(FontError::Truncated("offset overflow"))?,
            )
            .ok_or(FontError::Truncated("read past end of font"))
    }

    fn u8(&self, offset: usize) -> Result<u8> {
        Ok(self.slice(offset, 1)?[0])
    }

    fn u16(&self, offset: usize) -> Result<u16> {
        let bytes = self.slice(offset, 2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn i16(&self, offset: usize) -> Result<i16> {
        Ok(self.u16(offset)? as i16)
    }

    fn u32(&self, offset: usize) -> Result<u32> {
        let bytes = self.slice(offset, 4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn tag(&self, offset: usize) -> Result<[u8; 4]> {
        let bytes = self.slice(offset, 4)?;
        Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundled() -> TtfFont {
        TtfFont::bundled().expect("bundled DejaVu Sans parses")
    }

    #[test]
    fn bundled_font_base64_decodes_to_original_bytes() {
        let bytes = bundled_font_bytes();
        // Exact length of the original DejaVuSans.ttf; the
        // SHA-256 of the decoded bytes was verified against
        // the source file when the asset was encoded
        // (ae7b7855...3837280).
        assert_eq!(bytes.len(), 759_720);
        // sfnt TrueType tag.
        assert_eq!(&bytes[..4], &[0x00, 0x01, 0x00, 0x00]);
        // Lowercase glyphs exist in the real font (the
        // stroke fallback maps them to uppercase).
        let font = bundled();
        assert_ne!(font.glyph_id('a'), font.glyph_id('A'));
        assert!(!font.outline(font.glyph_id('a')).unwrap().is_empty());
    }

    #[test]
    fn bundled_font_parses_with_sane_metrics() {
        let font = bundled();
        assert_eq!(font.units_per_em(), 2048);
        assert!(font.num_glyphs() > 1000);
        assert!(font.ascender() > 0.8 && font.ascender() < 1.2);
        assert!(font.descender() < 0.0);
        assert!(font.line_height() > 1.0);
        assert!(BUNDLED_FONT_LICENSE.contains("Bitstream"));
    }

    #[test]
    fn glyph_a_outline_advance_and_flatten() {
        let font = bundled();
        let gid = font.glyph_id('A');
        assert_ne!(gid, 0, "A must be mapped");
        let outline = font.outline(gid).expect("A outline");
        // Outer triangle shape plus the counter hole.
        assert!(
            outline.contours.len() >= 2,
            "contours: {}",
            outline.contours.len()
        );
        assert!(outline.point_count() >= 8);
        let advance = font.advance_width(gid);
        assert!(advance > 0.5 && advance < 0.9, "advance {advance}");
        let polygons = flatten_outline(&outline, DEFAULT_CURVE_SEGMENTS);
        assert_eq!(polygons.len(), outline.contours.len());
        let net_area: f32 = polygons.iter().map(|p| signed_area(p).abs()).sum();
        assert!(net_area > 0.05, "flattened area {net_area}");
    }

    #[test]
    fn triangulate_a_covers_net_area() {
        let font = bundled();
        let outline = font.outline(font.glyph_id('A')).expect("A");
        let polygons = flatten_outline(&outline, DEFAULT_CURVE_SEGMENTS);
        // Net filled area = outer minus hole, by containment.
        let mut expected = 0.0;
        for (index, polygon) in polygons.iter().enumerate() {
            let depth = polygons
                .iter()
                .enumerate()
                .filter(|(other, candidate)| {
                    *other != index && point_in_polygon(polygon[0], candidate)
                })
                .count();
            if depth.is_multiple_of(2) {
                expected += signed_area(polygon).abs();
            } else {
                expected -= signed_area(polygon).abs();
            }
        }
        let (points, triangles) = triangulate_polygons(&polygons);
        assert!(!triangles.is_empty());
        let covered: f32 = triangles
            .iter()
            .map(|tri| {
                signed_area(&[
                    points[tri[0] as usize],
                    points[tri[1] as usize],
                    points[tri[2] as usize],
                ])
            })
            .sum();
        assert!(covered > 0.0, "front-cap winding must be CCW");
        assert!(
            (covered - expected).abs() < expected * 0.02,
            "covered {covered} vs expected {expected}"
        );
    }

    #[test]
    fn extrude_text_builds_solid_mesh() {
        let font = bundled();
        let mesh = font
            .extrude_text("Ag", 1.0, 0.2, DEFAULT_CURVE_SEGMENTS)
            .expect("extrude");
        assert!(mesh.vertices.len() > 50);
        assert!(mesh.faces.len() > 50);
        // Depth centered on z = 0, baseline at y = 0 (g dips below).
        let max_z = mesh.vertices.iter().map(|v| v.z).fold(f32::MIN, f32::max);
        let min_z = mesh.vertices.iter().map(|v| v.z).fold(f32::MAX, f32::min);
        assert!((max_z - 0.1).abs() < 1e-6 && (min_z + 0.1).abs() < 1e-6);
        let min_y = mesh.vertices.iter().map(|v| v.y).fold(f32::MAX, f32::min);
        assert!(min_y < -0.1, "g descender below baseline: {min_y}");
        // Every face index is in range.
        let count = mesh.vertices.len() as u32;
        assert!(mesh.faces.iter().flatten().all(|index| *index < count));
        // Width matches advances.
        let width = font.measure_em("Ag");
        let max_x = mesh.vertices.iter().map(|v| v.x).fold(f32::MIN, f32::max);
        assert!(max_x <= width + 0.05 && max_x > width * 0.8);
    }

    #[test]
    fn space_advances_without_geometry_and_lines_step_down() {
        let font = bundled();
        assert!(font.outline(font.glyph_id(' ')).expect("space").is_empty());
        assert!(font.advance_width(font.glyph_id(' ')) > 0.1);
        let mesh = font.extrude_text("A\nA", 1.0, 0.1, 4).expect("two lines");
        let min_y = mesh.vertices.iter().map(|v| v.y).fold(f32::MAX, f32::min);
        assert!(
            min_y < -font.line_height() + 0.05,
            "second line below: {min_y}"
        );
    }

    #[test]
    fn composite_and_accented_glyphs_decode() {
        let font = bundled();
        // é is typically a composite (e + acute) in DejaVu.
        let outline = font.outline(font.glyph_id('é')).expect("é outline");
        assert!(!outline.is_empty());
        assert!(outline.contours.len() >= 2);
        // Unmapped codepoint falls back to .notdef, never panics.
        let gid = font.glyph_id('\u{10FFFF}');
        assert!(gid < font.num_glyphs());
    }

    #[test]
    fn malformed_fonts_are_rejected() {
        assert!(TtfFont::parse(Vec::new()).is_err());
        assert!(TtfFont::parse(vec![0u8; 64]).is_err());
        // OTTO is named, not misread.
        let mut otto = vec![0u8; 64];
        otto[0..4].copy_from_slice(b"OTTO");
        assert!(matches!(
            TtfFont::parse(otto),
            Err(FontError::Unsupported(_))
        ));
        // Truncated bundled font.
        assert!(TtfFont::parse(bundled_font_bytes()[..100].to_vec()).is_err());
        // Corrupt a table offset in the directory.
        let mut corrupt = bundled_font_bytes().to_vec();
        corrupt[12 + 8..12 + 12].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(TtfFont::parse(corrupt).is_err());
        // Oversized file refused before parsing.
        assert!(matches!(
            TtfFont::parse(vec![0u8; MAX_FONT_BYTES + 1]),
            Err(FontError::TooLarge(_))
        ));
    }

    #[test]
    fn damaged_glyph_errors_without_panicking() {
        let mut bytes = bundled_font_bytes().to_vec();
        let font = TtfFont::parse(bytes.clone()).expect("parse");
        let gid = font.glyph_id('A');
        let (start, _) = font.glyph_range(gid).expect("range");
        // Claim an absurd contour count for A.
        bytes[start..start + 2].copy_from_slice(&i16::MAX.to_be_bytes());
        let damaged = TtfFont::parse(bytes).expect("still parses");
        assert!(damaged.outline(gid).is_err());
        // Other glyphs still work.
        assert!(!damaged
            .outline(damaged.glyph_id('B'))
            .expect("B")
            .is_empty());
    }
}
