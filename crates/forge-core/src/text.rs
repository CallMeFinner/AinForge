//! Text objects from an own stroke font (Phase 6 core).
//!
//! Honest scope: this is not a filled outline font. There is no
//! TrueType/OpenType parsing and no glyph filling. Each letter
//! is a small set of polylines drawn for this module on a unit
//! grid (cap height `1.0`, glyph box [`GLYPH_WIDTH`] wide), and
//! [`TextData::evaluate_mesh`] turns every stroke segment into
//! a rectangular prism extruded along Z. Converting text to a
//! mesh therefore gives blocky stroke letters — legible and
//! solid, but visibly built from bars, with square joints where
//! strokes meet. That trade keeps the whole feature in a few
//! hundred lines with no font file to ship or license.
//!
//! Coverage is uppercase `A-Z`, digits `0-9`, the punctuation
//! `. , ! ? - + : ; ' " ( ) /`, and space. Lowercase letters
//! map to their uppercase glyph. Anything else (accents, emoji,
//! symbols) advances like a space and draws nothing, which
//! [`TextData::validate`] does not reject: the text stays
//! editable even when a character has no glyph yet.
//!
//! Layout: the first line's baseline sits at `y = 0`, later
//! lines step down by `line_spacing * size`. `size` is the cap
//! height in object units; stroke width scales with it
//! ([`STROKE_WIDTH_RATIO`] of size). `extrude` and `bevel` are
//! plain object units along Z, centered on `z = 0`. Alignment
//! is horizontal only, per line.
//!
//! These are plain structs with no serialization: the project
//! format decides how text is stored when scene integration
//! lands. [`TextData::validate`] reports out-of-range values;
//! evaluation additionally clamps defensively (including
//! truncating the body to the character cap) so damaged data
//! can never allocate an unbounded mesh.

use glam::Vec3;

use crate::edit_mesh::EditMesh;

/// Most characters (Unicode scalar values) one text may hold.
pub const MAX_TEXT_CHARS: usize = 128;
/// Glyph box width in unit space, where cap height is `1.0`.
pub const GLYPH_WIDTH: f32 = 0.6;
/// Horizontal step per character in unit space. Fixed for
/// every character, so the font is effectively monospace.
pub const GLYPH_ADVANCE: f32 = 0.75;
/// Stroke thickness as a fraction of `size`.
pub const STROKE_WIDTH_RATIO: f32 = 0.12;
/// Depth used when `extrude` is `0.0`, so flat text is still a
/// closed thin plate instead of a degenerate sheet.
pub const MIN_TEXT_DEPTH: f32 = 0.02;
/// Largest cap height [`TextData::validate`] accepts.
pub const MAX_TEXT_SIZE: f32 = 10.0;
/// Largest extrusion depth [`TextData::validate`] accepts.
pub const MAX_TEXT_EXTRUDE: f32 = 5.0;
/// Largest bevel [`TextData::validate`] accepts. Evaluation
/// further clamps the effective chamfer to fit the stroke and
/// the depth, so a large bevel on thin text simply maxes out.
pub const MAX_TEXT_BEVEL: f32 = 1.0;

/// Horizontal placement of each line around `x = 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextAlign {
    /// Line starts at `x = 0` and runs right.
    #[default]
    Left,
    /// Line is centered on `x = 0`.
    Center,
    /// Line ends at `x = 0` and runs left.
    Right,
}

impl TextAlign {
    pub const ALL: [Self; 3] = [Self::Left, Self::Center, Self::Right];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Center => "Center",
            Self::Right => "Right",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|align| align.label() == label)
    }
}

/// Which font builds the mesh (Phase 7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextFont {
    /// The own stroke font: blocky prism letters, no font file.
    #[default]
    Stroke,
    /// Bundled DejaVu Sans (TrueType outlines, filled and
    /// extruded). Real letterforms, lowercase and accents;
    /// bevel does not apply (the extrude is the solid).
    DejaVu,
}

impl TextFont {
    pub const ALL: [Self; 2] = [Self::Stroke, Self::DejaVu];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Stroke => "Stroke",
            Self::DejaVu => "DejaVu Sans",
        }
    }

    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|font| font.label() == label)
    }
}

/// A whole text object: body plus layout and extrusion settings.
#[derive(Clone, Debug, PartialEq)]
pub struct TextData {
    /// The text; `\n` starts a new line. At most
    /// [`MAX_TEXT_CHARS`] characters.
    pub body: String,
    /// Cap height in object units, `0.0 < size <= 10.0`.
    pub size: f32,
    /// Extrusion depth along Z, centered on `z = 0`.
    /// `0.0` builds a [`MIN_TEXT_DEPTH`] plate.
    pub extrude: f32,
    /// Chamfer inset on the front and back faces. The front
    /// and back rings shrink by this much (clamped to fit the
    /// stroke and depth) and slope out to the full stroke.
    pub bevel: f32,
    pub align: TextAlign,
    /// Baseline-to-baseline step as a multiple of `size`,
    /// `0.5..=3.0`.
    pub line_spacing: f32,
    /// Font choice; `Stroke` for pre-Phase-7 files.
    pub font: TextFont,
}

impl Default for TextData {
    fn default() -> Self {
        Self::new("Text")
    }
}

impl TextData {
    pub fn new(body: impl Into<String>) -> Self {
        Self {
            body: body.into(),
            size: 1.0,
            extrude: 0.1,
            bevel: 0.0,
            align: TextAlign::Left,
            line_spacing: 1.25,
            font: TextFont::Stroke,
        }
    }

    /// Check every cap and range. Unsupported characters are
    /// not an error; they render as spaces (see module docs).
    pub fn validate(&self) -> Result<(), String> {
        let chars = self.body.chars().count();
        if chars > MAX_TEXT_CHARS {
            return Err(format!(
                "text has {chars} characters, over the {MAX_TEXT_CHARS} character cap"
            ));
        }
        if !self.size.is_finite() || self.size <= 0.0 || self.size > MAX_TEXT_SIZE {
            return Err(format!(
                "text size {} is outside 0..={MAX_TEXT_SIZE}",
                self.size
            ));
        }
        if !self.extrude.is_finite() || !(0.0..=MAX_TEXT_EXTRUDE).contains(&self.extrude) {
            return Err(format!(
                "text extrude {} is outside 0..={MAX_TEXT_EXTRUDE}",
                self.extrude
            ));
        }
        if !self.bevel.is_finite() || !(0.0..=MAX_TEXT_BEVEL).contains(&self.bevel) {
            return Err(format!(
                "text bevel {} is outside 0..={MAX_TEXT_BEVEL}",
                self.bevel
            ));
        }
        if !self.line_spacing.is_finite() || !(0.5..=3.0).contains(&self.line_spacing) {
            return Err(format!(
                "text line spacing {} is outside 0.5..=3",
                self.line_spacing
            ));
        }
        Ok(())
    }

    /// Width of one line in object units at the current size:
    /// every character advances [`GLYPH_ADVANCE`], and the last
    /// character only needs its glyph box. Empty lines are 0.
    pub fn line_width(&self, line: &str) -> f32 {
        let count = line.chars().filter(|&ch| ch != '\r').count();
        if count == 0 {
            0.0
        } else {
            ((count - 1) as f32 * GLYPH_ADVANCE + GLYPH_WIDTH) * self.effective_size()
        }
    }

    /// Build the stroke-prism mesh. Every stroke segment is one
    /// closed prism (8 vertices, 6 quad faces; 16 vertices and
    /// 14 faces with a bevel chamfer), all in material slot 0.
    /// Prisms overlap at stroke joints rather than being merged,
    /// so the mesh is a set of closed components — watertight
    /// per prism, with internal overlaps where strokes cross.
    /// Empty or whitespace-only text yields an empty mesh.
    pub fn evaluate_mesh(&self) -> EditMesh {
        if self.font == TextFont::DejaVu {
            if let Some(mesh) = self.evaluate_mesh_ttf() {
                return mesh;
            }
            // Bundled font failed to parse/extrude: fall back
            // to stroke letters rather than an empty object.
        }
        let size = self.effective_size();
        let extrude = finite_or(self.extrude, 0.0).clamp(0.0, MAX_TEXT_EXTRUDE);
        let depth = if extrude > 0.0 {
            extrude
        } else {
            MIN_TEXT_DEPTH
        };
        let bevel = finite_or(self.bevel, 0.0).clamp(0.0, MAX_TEXT_BEVEL);
        let line_spacing = finite_or(self.line_spacing, 1.25).clamp(0.5, 3.0);
        let half_stroke = STROKE_WIDTH_RATIO * size * 0.5;

        // Bound the work even if validate was never called.
        let body: String = self.body.chars().take(MAX_TEXT_CHARS).collect();

        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        for (line_index, line) in body.split('\n').enumerate() {
            let width = self.line_width(line);
            let mut cursor_x = match self.align {
                TextAlign::Left => 0.0,
                TextAlign::Center => -width * 0.5,
                TextAlign::Right => -width,
            };
            let baseline_y = -(line_index as f32) * line_spacing * size;
            for ch in line.chars() {
                if ch == '\r' {
                    continue;
                }
                for polyline in glyph_polylines(ch) {
                    for segment in polyline.windows(2) {
                        let a = Vec3::new(
                            cursor_x + segment[0].0 * size,
                            baseline_y + segment[0].1 * size,
                            0.0,
                        );
                        let b = Vec3::new(
                            cursor_x + segment[1].0 * size,
                            baseline_y + segment[1].1 * size,
                            0.0,
                        );
                        push_stroke_prism(
                            &mut vertices,
                            &mut faces,
                            a,
                            b,
                            half_stroke,
                            depth,
                            bevel,
                        );
                    }
                }
                cursor_x += GLYPH_ADVANCE * size;
            }
        }
        EditMesh::new(vertices, faces)
    }

    /// DejaVu path: each line extruded by the TTF engine and
    /// offset for alignment/line spacing, then merged. `size`
    /// is cap height like the stroke font; DejaVu's cap height
    /// is about 0.729 em, so the em size scales up by
    /// `size / 0.729` to keep the same visual height when
    /// switching fonts. `None` on any font error.
    fn evaluate_mesh_ttf(&self) -> Option<EditMesh> {
        use std::sync::OnceLock;
        static FONT: OnceLock<Option<crate::font_ttf::TtfFont>> = OnceLock::new();
        let font = FONT
            .get_or_init(|| crate::font_ttf::TtfFont::bundled().ok())
            .as_ref()?;
        let size = self.effective_size();
        let em = size / 0.729;
        let extrude = finite_or(self.extrude, 0.0).clamp(0.0, MAX_TEXT_EXTRUDE);
        let depth = if extrude > 0.0 {
            extrude
        } else {
            MIN_TEXT_DEPTH
        };
        let line_spacing = finite_or(self.line_spacing, 1.25).clamp(0.5, 3.0);
        let body: String = self.body.chars().take(MAX_TEXT_CHARS).collect();
        let mut out = EditMesh::default();
        for (line_index, line) in body.split('\n').enumerate() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let mesh = font
                .extrude_text(line, em, depth, crate::font_ttf::DEFAULT_CURVE_SEGMENTS)
                .ok()?;
            let width = font.measure_em(line) * em;
            let x_offset = match self.align {
                TextAlign::Left => 0.0,
                TextAlign::Center => -width * 0.5,
                TextAlign::Right => -width,
            };
            let y_offset = -(line_index as f32) * line_spacing * size;
            let base = out.vertices.len() as u32;
            out.vertices.extend(
                mesh.vertices
                    .iter()
                    .map(|v| *v + Vec3::new(x_offset, y_offset, 0.0)),
            );
            out.faces.extend(
                mesh.faces
                    .iter()
                    .map(|face| face.iter().map(|v| v + base).collect::<Vec<_>>()),
            );
        }
        Some(out)
    }

    fn effective_size(&self) -> f32 {
        finite_or(self.size, 1.0).clamp(0.01, MAX_TEXT_SIZE)
    }
}

/// Stroke polylines for one character in unit space: `x` runs
/// `0.0..=GLYPH_WIDTH`, `y` runs `0.0` (baseline) to `1.0` (cap
/// height), with `,` and `;` dipping slightly below the
/// baseline. Lowercase maps to uppercase. Space and unsupported
/// characters return an empty slice.
///
/// The coordinates are this module's own grid design — simple
/// straight and chamfered strokes, no borrowed font data.
pub fn glyph_polylines(ch: char) -> &'static [&'static [(f32, f32)]] {
    match ch.to_ascii_uppercase() {
        'A' => &[
            &[(0.0, 0.0), (0.3, 1.0), (0.6, 0.0)],
            &[(0.11, 0.38), (0.49, 0.38)],
        ],
        'B' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[
                (0.0, 1.0),
                (0.38, 1.0),
                (0.52, 0.82),
                (0.52, 0.66),
                (0.38, 0.52),
                (0.0, 0.52),
            ],
            &[
                (0.0, 0.52),
                (0.42, 0.52),
                (0.56, 0.36),
                (0.56, 0.16),
                (0.42, 0.0),
                (0.0, 0.0),
            ],
        ],
        'C' => &[&[
            (0.56, 0.84),
            (0.4, 1.0),
            (0.16, 1.0),
            (0.0, 0.82),
            (0.0, 0.18),
            (0.16, 0.0),
            (0.4, 0.0),
            (0.56, 0.16),
        ]],
        'D' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[
                (0.0, 1.0),
                (0.34, 1.0),
                (0.56, 0.76),
                (0.56, 0.24),
                (0.34, 0.0),
                (0.0, 0.0),
            ],
        ],
        'E' => &[
            &[(0.56, 1.0), (0.0, 1.0), (0.0, 0.0), (0.56, 0.0)],
            &[(0.0, 0.52), (0.44, 0.52)],
        ],
        'F' => &[
            &[(0.56, 1.0), (0.0, 1.0), (0.0, 0.0)],
            &[(0.0, 0.52), (0.44, 0.52)],
        ],
        'G' => &[&[
            (0.56, 0.84),
            (0.4, 1.0),
            (0.16, 1.0),
            (0.0, 0.82),
            (0.0, 0.18),
            (0.16, 0.0),
            (0.42, 0.0),
            (0.56, 0.14),
            (0.56, 0.42),
            (0.34, 0.42),
        ]],
        'H' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[(0.6, 0.0), (0.6, 1.0)],
            &[(0.0, 0.5), (0.6, 0.5)],
        ],
        'I' => &[
            &[(0.3, 0.0), (0.3, 1.0)],
            &[(0.08, 1.0), (0.52, 1.0)],
            &[(0.08, 0.0), (0.52, 0.0)],
        ],
        'J' => &[&[
            (0.28, 1.0),
            (0.56, 1.0),
            (0.56, 0.18),
            (0.42, 0.0),
            (0.16, 0.0),
            (0.0, 0.14),
        ]],
        'K' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[(0.56, 1.0), (0.0, 0.44)],
            &[(0.14, 0.56), (0.58, 0.0)],
        ],
        'L' => &[&[(0.0, 1.0), (0.0, 0.0), (0.56, 0.0)]],
        'M' => &[&[(0.0, 0.0), (0.0, 1.0), (0.3, 0.42), (0.6, 1.0), (0.6, 0.0)]],
        'N' => &[&[(0.0, 0.0), (0.0, 1.0), (0.6, 0.0), (0.6, 1.0)]],
        'O' => &[&[
            (0.16, 0.0),
            (0.0, 0.2),
            (0.0, 0.8),
            (0.16, 1.0),
            (0.44, 1.0),
            (0.6, 0.8),
            (0.6, 0.2),
            (0.44, 0.0),
            (0.16, 0.0),
        ]],
        'P' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[
                (0.0, 1.0),
                (0.4, 1.0),
                (0.56, 0.84),
                (0.56, 0.62),
                (0.4, 0.48),
                (0.0, 0.48),
            ],
        ],
        'Q' => &[
            &[
                (0.16, 0.0),
                (0.0, 0.2),
                (0.0, 0.8),
                (0.16, 1.0),
                (0.44, 1.0),
                (0.6, 0.8),
                (0.6, 0.2),
                (0.44, 0.0),
                (0.16, 0.0),
            ],
            &[(0.36, 0.24), (0.6, 0.0)],
        ],
        'R' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[
                (0.0, 1.0),
                (0.4, 1.0),
                (0.56, 0.84),
                (0.56, 0.62),
                (0.4, 0.48),
                (0.0, 0.48),
            ],
            &[(0.3, 0.48), (0.58, 0.0)],
        ],
        'S' => &[&[
            (0.54, 0.86),
            (0.4, 1.0),
            (0.16, 1.0),
            (0.02, 0.84),
            (0.04, 0.66),
            (0.18, 0.54),
            (0.42, 0.44),
            (0.56, 0.32),
            (0.54, 0.14),
            (0.4, 0.0),
            (0.14, 0.0),
            (0.0, 0.14),
        ]],
        'T' => &[&[(0.0, 1.0), (0.6, 1.0)], &[(0.3, 1.0), (0.3, 0.0)]],
        'U' => &[&[
            (0.0, 1.0),
            (0.0, 0.18),
            (0.16, 0.0),
            (0.44, 0.0),
            (0.6, 0.18),
            (0.6, 1.0),
        ]],
        'V' => &[&[(0.0, 1.0), (0.3, 0.0), (0.6, 1.0)]],
        'W' => &[&[
            (0.0, 1.0),
            (0.12, 0.0),
            (0.3, 0.55),
            (0.48, 0.0),
            (0.6, 1.0),
        ]],
        'X' => &[&[(0.0, 0.0), (0.6, 1.0)], &[(0.0, 1.0), (0.6, 0.0)]],
        'Y' => &[
            &[(0.0, 1.0), (0.3, 0.52), (0.6, 1.0)],
            &[(0.3, 0.52), (0.3, 0.0)],
        ],
        'Z' => &[&[(0.0, 1.0), (0.6, 1.0), (0.0, 0.0), (0.6, 0.0)]],
        '0' => &[&[
            (0.2, 0.0),
            (0.08, 0.18),
            (0.08, 0.82),
            (0.2, 1.0),
            (0.4, 1.0),
            (0.52, 0.82),
            (0.52, 0.18),
            (0.4, 0.0),
            (0.2, 0.0),
        ]],
        '1' => &[
            &[(0.14, 0.78), (0.34, 1.0), (0.34, 0.0)],
            &[(0.12, 0.0), (0.54, 0.0)],
        ],
        '2' => &[&[
            (0.06, 0.84),
            (0.18, 1.0),
            (0.42, 1.0),
            (0.56, 0.84),
            (0.54, 0.62),
            (0.0, 0.0),
            (0.58, 0.0),
        ]],
        '3' => &[
            &[
                (0.06, 0.88),
                (0.2, 1.0),
                (0.42, 1.0),
                (0.54, 0.84),
                (0.44, 0.58),
                (0.24, 0.52),
            ],
            &[
                (0.24, 0.52),
                (0.46, 0.46),
                (0.56, 0.3),
                (0.5, 0.12),
                (0.36, 0.0),
                (0.14, 0.0),
                (0.04, 0.12),
            ],
        ],
        '4' => &[&[(0.42, 0.0), (0.42, 1.0), (0.0, 0.34), (0.6, 0.34)]],
        '5' => &[&[
            (0.56, 1.0),
            (0.06, 1.0),
            (0.04, 0.56),
            (0.4, 0.56),
            (0.56, 0.42),
            (0.54, 0.14),
            (0.4, 0.0),
            (0.12, 0.0),
            (0.02, 0.14),
        ]],
        '6' => &[&[
            (0.52, 0.88),
            (0.34, 1.0),
            (0.14, 0.86),
            (0.02, 0.5),
            (0.04, 0.16),
            (0.18, 0.0),
            (0.42, 0.0),
            (0.56, 0.16),
            (0.54, 0.38),
            (0.4, 0.5),
            (0.16, 0.48),
            (0.06, 0.36),
        ]],
        '7' => &[&[(0.0, 1.0), (0.6, 1.0), (0.24, 0.0)]],
        '8' => &[
            &[
                (0.18, 0.52),
                (0.06, 0.66),
                (0.1, 0.88),
                (0.24, 1.0),
                (0.4, 1.0),
                (0.52, 0.86),
                (0.5, 0.66),
                (0.42, 0.52),
                (0.18, 0.52),
            ],
            &[
                (0.18, 0.52),
                (0.04, 0.36),
                (0.06, 0.14),
                (0.2, 0.0),
                (0.42, 0.0),
                (0.56, 0.14),
                (0.54, 0.38),
                (0.42, 0.52),
            ],
        ],
        '9' => &[&[
            (0.08, 0.12),
            (0.26, 0.0),
            (0.46, 0.14),
            (0.58, 0.5),
            (0.56, 0.84),
            (0.42, 1.0),
            (0.18, 1.0),
            (0.04, 0.84),
            (0.06, 0.62),
            (0.2, 0.5),
            (0.44, 0.52),
            (0.56, 0.66),
        ]],
        '.' => &[&[(0.24, 0.02), (0.36, 0.02)]],
        ',' => &[&[(0.38, 0.08), (0.26, -0.08)]],
        '!' => &[&[(0.3, 1.0), (0.3, 0.28)], &[(0.24, 0.02), (0.36, 0.02)]],
        '?' => &[
            &[
                (0.06, 0.84),
                (0.18, 1.0),
                (0.42, 1.0),
                (0.56, 0.84),
                (0.5, 0.62),
                (0.3, 0.46),
                (0.3, 0.3),
            ],
            &[(0.24, 0.02), (0.36, 0.02)],
        ],
        '-' => &[&[(0.08, 0.5), (0.52, 0.5)]],
        '+' => &[&[(0.3, 0.78), (0.3, 0.22)], &[(0.06, 0.5), (0.54, 0.5)]],
        ':' => &[&[(0.24, 0.72), (0.36, 0.72)], &[(0.24, 0.08), (0.36, 0.08)]],
        ';' => &[
            &[(0.24, 0.72), (0.36, 0.72)],
            &[(0.38, 0.14), (0.26, -0.06)],
        ],
        '\'' => &[&[(0.36, 1.0), (0.26, 0.76)]],
        '"' => &[&[(0.18, 1.0), (0.1, 0.76)], &[(0.46, 1.0), (0.38, 0.76)]],
        '(' => &[&[
            (0.44, 1.0),
            (0.24, 0.82),
            (0.16, 0.5),
            (0.24, 0.18),
            (0.44, 0.0),
        ]],
        ')' => &[&[
            (0.16, 1.0),
            (0.36, 0.82),
            (0.44, 0.5),
            (0.36, 0.18),
            (0.16, 0.0),
        ]],
        '/' => &[&[(0.06, 0.0), (0.54, 1.0)]],
        _ => &[],
    }
}

/// One stroke segment as a closed rectangular prism. The
/// rectangle is the segment thickened by `half_stroke` on every
/// side (square caps, so joints overlap instead of gapping),
/// extruded `depth` along Z centered on zero. With `bevel > 0`
/// the front and back rings shrink by the effective chamfer
/// and slope out to the full rectangle, adding two chamfer
/// bands; the chamfer is clamped so it always fits inside the
/// stroke width, the segment length, and the depth.
fn push_stroke_prism(
    vertices: &mut Vec<Vec3>,
    faces: &mut Vec<Vec<u32>>,
    a: Vec3,
    b: Vec3,
    half_stroke: f32,
    depth: f32,
    bevel: f32,
) {
    let direction = (b - a).normalize_or_zero();
    if direction == Vec3::ZERO {
        return;
    }
    let normal = Vec3::new(-direction.y, direction.x, 0.0);
    let half_length = (b - a).length() * 0.5 + half_stroke;
    let chamfer = bevel
        .min(half_stroke * 0.9)
        .min(half_length * 0.9)
        .min(depth * 0.45);
    // (z, inset) rings from back to front.
    let rings: &[(f32, f32)] = if chamfer > 1e-6 {
        &[
            (-depth * 0.5, chamfer),
            (-depth * 0.5 + chamfer, 0.0),
            (depth * 0.5 - chamfer, 0.0),
            (depth * 0.5, chamfer),
        ]
    } else {
        &[(-depth * 0.5, 0.0), (depth * 0.5, 0.0)]
    };

    let base = vertices.len() as u32;
    for &(z, inset) in rings {
        let reach = half_stroke - inset;
        let start = a - direction * reach;
        let end = b + direction * reach;
        // Clockwise seen from +Z, so the back cap keeps this
        // order (normal -Z) and the front cap reverses it.
        for corner in [
            start + normal * reach,
            end + normal * reach,
            end - normal * reach,
            start - normal * reach,
        ] {
            vertices.push(Vec3::new(corner.x, corner.y, z));
        }
    }
    let ring = |layer: usize, corner: usize| base + (layer * 4 + corner) as u32;
    let layers = rings.len();
    faces.push(vec![ring(0, 0), ring(0, 1), ring(0, 2), ring(0, 3)]);
    faces.push(vec![
        ring(layers - 1, 3),
        ring(layers - 1, 2),
        ring(layers - 1, 1),
        ring(layers - 1, 0),
    ]);
    for layer in 0..layers - 1 {
        for corner in 0..4 {
            let following = (corner + 1) % 4;
            faces.push(vec![
                ring(layer, following),
                ring(layer, corner),
                ring(layer + 1, corner),
                ring(layer + 1, following),
            ]);
        }
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letter_a_counts_and_closed() {
        // A is three stroke segments (two legs, one bar), each
        // an 8-vertex, 6-quad prism.
        let mesh = TextData::new("A").evaluate_mesh();
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.faces.len(), 18);
        assert_eq!(mesh.triangulate().len(), 36);
        assert!(mesh.face_materials.is_empty());
        assert!(mesh.is_closed_manifold());
        let (min, max) = mesh.bounds().unwrap();
        // Cap height 1 plus stroke overshoot at both ends.
        assert!(max.y > 1.0 && min.y < 0.0, "y {min}..{max}");
        assert!((max.z - min.z - 0.1).abs() < 1e-6);
    }

    #[test]
    fn empty_and_space_have_no_faces() {
        for body in ["", " ", "   ", "\n\n", " \n "] {
            let mesh = TextData::new(body).evaluate_mesh();
            assert!(mesh.vertices.is_empty(), "body {body:?}");
            assert!(mesh.faces.is_empty(), "body {body:?}");
            assert!(mesh.bounds().is_none());
        }
        // A space still advances: the second A sits one advance
        // further right than in "AA".
        let spaced = TextData::new("A A").evaluate_mesh();
        let tight = TextData::new("AA").evaluate_mesh();
        let spaced_width = {
            let (min, max) = spaced.bounds().unwrap();
            max.x - min.x
        };
        let tight_width = {
            let (min, max) = tight.bounds().unwrap();
            max.x - min.x
        };
        assert!((spaced_width - tight_width - GLYPH_ADVANCE).abs() < 1e-5);
    }

    #[test]
    fn alignment_offsets() {
        let mut text = TextData::new("A");
        let (min, max) = text.evaluate_mesh().bounds().unwrap();
        assert!(min.x > -0.1 && max.x > GLYPH_WIDTH, "left {min}..{max}");

        text.align = TextAlign::Center;
        let (min, max) = text.evaluate_mesh().bounds().unwrap();
        assert!(min.x < 0.0 && max.x > 0.0, "center {min}..{max}");
        assert!(
            ((min.x + max.x) * 0.5).abs() < 0.02,
            "centered {min}..{max}"
        );

        text.align = TextAlign::Right;
        let (min, max) = text.evaluate_mesh().bounds().unwrap();
        assert!(max.x < 0.1 && min.x < -GLYPH_WIDTH, "right {min}..{max}");
        assert!((text.line_width("A") - GLYPH_WIDTH).abs() < 1e-6);
        assert!((text.line_width("AAA") - (2.0 * GLYPH_ADVANCE + GLYPH_WIDTH)).abs() < 1e-6);
        assert_eq!(text.line_width(""), 0.0);
    }

    #[test]
    fn extrude_depth_changes_z_extent() {
        let mut text = TextData::new("H");
        text.extrude = 0.1;
        let (min, max) = text.evaluate_mesh().bounds().unwrap();
        assert!((max.z - min.z - 0.1).abs() < 1e-6);
        assert!((min.z + 0.05).abs() < 1e-6, "centered on z=0");

        text.extrude = 0.5;
        let mesh = text.evaluate_mesh();
        let (min, max) = mesh.bounds().unwrap();
        assert!((max.z - min.z - 0.5).abs() < 1e-6);
        assert!(mesh.is_closed_manifold());

        // Zero extrude still closes, as a thin plate.
        text.extrude = 0.0;
        let mesh = text.evaluate_mesh();
        let (min, max) = mesh.bounds().unwrap();
        assert!((max.z - min.z - MIN_TEXT_DEPTH).abs() < 1e-6);
        assert!(mesh.is_closed_manifold());
    }

    #[test]
    fn bevel_chamfer_stays_closed() {
        let mut text = TextData::new("A");
        text.extrude = 0.2;
        text.bevel = 0.03;
        let mesh = text.evaluate_mesh();
        // Three segments, each now 4 rings: 16 vertices and
        // 2 caps + 3 bands * 4 quads = 14 faces per prism.
        assert_eq!(mesh.vertices.len(), 48);
        assert_eq!(mesh.faces.len(), 42);
        assert!(mesh.is_closed_manifold());
        // The chamfer stays inside the extrusion depth.
        let (min, max) = mesh.bounds().unwrap();
        assert!((max.z - min.z - 0.2).abs() < 1e-6);

        // An oversized bevel clamps instead of breaking the mesh.
        text.bevel = MAX_TEXT_BEVEL;
        let mesh = text.evaluate_mesh();
        assert!(mesh.is_closed_manifold());
        assert!(mesh.degenerate_faces().is_empty());
    }

    #[test]
    fn validation_caps() {
        assert!(TextData::default().validate().is_ok());

        let mut text = TextData::new("A".repeat(MAX_TEXT_CHARS + 1));
        assert!(text.validate().is_err(), "character cap");
        text.body = "A".repeat(MAX_TEXT_CHARS);
        assert!(text.validate().is_ok(), "at the cap");
        // Evaluation truncates past the cap instead of growing.
        text.body = "A".repeat(MAX_TEXT_CHARS + 50);
        let capped = TextData::new("A".repeat(MAX_TEXT_CHARS)).evaluate_mesh();
        assert_eq!(text.evaluate_mesh().faces.len(), capped.faces.len());

        let mut text = TextData::new("A");
        text.size = 0.0;
        assert!(text.validate().is_err(), "size zero");
        text.size = f32::NAN;
        assert!(text.validate().is_err(), "size NaN");
        text.size = MAX_TEXT_SIZE + 1.0;
        assert!(text.validate().is_err(), "size cap");

        let mut text = TextData::new("A");
        text.extrude = -0.1;
        assert!(text.validate().is_err(), "extrude");
        text.extrude = 0.1;
        text.bevel = MAX_TEXT_BEVEL + 0.1;
        assert!(text.validate().is_err(), "bevel");
        text.bevel = 0.0;
        text.line_spacing = 0.1;
        assert!(text.validate().is_err(), "line spacing");
    }

    #[test]
    fn lowercase_matches_uppercase() {
        let lower = TextData::new("abc xyz").evaluate_mesh();
        let upper = TextData::new("ABC XYZ").evaluate_mesh();
        assert_eq!(lower.vertices.len(), upper.vertices.len());
        assert_eq!(lower.faces.len(), upper.faces.len());
        assert_eq!(lower.vertices, upper.vertices);
    }

    #[test]
    fn glyph_coverage_and_multiline() {
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-+:;'\"()/".chars() {
            assert!(!glyph_polylines(ch).is_empty(), "glyph for {ch:?}");
            for polyline in glyph_polylines(ch) {
                assert!(polyline.len() >= 2, "polyline for {ch:?}");
                for &(x, y) in *polyline {
                    assert!((0.0..=GLYPH_WIDTH).contains(&x), "{ch:?} x {x}");
                    assert!((-0.1..=1.0).contains(&y), "{ch:?} y {y}");
                }
            }
        }
        assert!(glyph_polylines(' ').is_empty());
        assert!(glyph_polylines('~').is_empty(), "unsupported is space-like");
        assert_eq!(glyph_polylines('a'), glyph_polylines('A'));

        let single = TextData::new("A").evaluate_mesh();
        let double = TextData::new("A\nA").evaluate_mesh();
        assert_eq!(double.faces.len(), single.faces.len() * 2);
        let (min, _) = double.bounds().unwrap();
        // Second baseline one line_spacing (1.25) below the first.
        assert!(min.y < -1.25, "second line y {min}");
        assert!(double.is_closed_manifold());
    }
}
