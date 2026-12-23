use std::{
    io::{self, Write},
    sync::OnceLock,
};

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Style},
    text::Text,
    widgets::{Clear, Widget},
};

use crate::{
    canvas::Canvas,
    menu::{MENU_WIDTH, Menu},
    palette::{GLOW_LUT_LEN, Palette, TONE_LUT_LEN},
    pattern::Pattern,
};

const SYNC_BEGIN: &[u8] = b"\x1b[?2026h";
const SYNC_END: &[u8] = b"\x1b[?2026l";
const CLEAR_SCREEN: &[u8] = b"\x1b[0m\x1b[2J";

/// Maximum bytes emitted (or touched by fixed-width stores) for a single cell when
/// `row < 999` and `col < 999`:
/// CUP (`ROW_PREFIX` len <= 6, touch 8 + `DEC_H` len <= 4, touch 4 -> max pos 10) +
/// SGR (`\x1b[38;2;255;255;255m` len <= 19, max touch 20 -> max pos 29) +
/// UTF-8 char (len <= 4, touch 4 -> max pos 33, max touch 34). Padded to 40 bytes.
const MAX_CELL_BYTES: usize = 40;
const WORD_RESERVE_BYTES: usize = 64 * MAX_CELL_BYTES;
const PALETTE_LUT_LEN: usize = TONE_LUT_LEN * GLOW_LUT_LEN;
const PALETTE_COUNT: usize = 15;

/// Packed 4-byte foreground colour supporting every colour `mote` emits.
///
/// Tag in top byte:
/// - `0x00`: `Color::Reset` (`\x1b[39m`)
/// - `0x01`: `Color::DarkGray` (`\x1b[90m`)
/// - `0x02`: `Color::Gray` (`\x1b[37m`)
/// - `0x03`: `Color::Rgb(r, g, b)` (`\x1b[38;2;r;g;bm`)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct CellFg(u32);

impl CellFg {
    pub const RESET: Self = Self(0);
    pub const DARK_GRAY: Self = Self(0x01_00_00_00);
    pub const GRAY: Self = Self(0x02_00_00_00);

    #[inline(always)]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self(0x03_00_00_00 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32))
    }

    #[inline(always)]
    pub const fn from_ratatui(color: Color) -> Self {
        match color {
            Color::Reset => Self::RESET,
            Color::DarkGray => Self::DARK_GRAY,
            Color::Gray => Self::GRAY,
            Color::Rgb(r, g, b) => Self::rgb(r, g, b),
            _ => Self::RESET,
        }
    }

    #[inline(always)]
    const fn tag(self) -> u8 {
        (self.0 >> 24) as u8
    }

    #[inline(always)]
    const fn r(self) -> u8 {
        ((self.0 >> 16) & 0xFF) as u8
    }

    #[inline(always)]
    const fn g(self) -> u8 {
        ((self.0 >> 8) & 0xFF) as u8
    }

    #[inline(always)]
    const fn b(self) -> u8 {
        (self.0 & 0xFF) as u8
    }
}

/// Compact 8-byte, 8-byte-aligned terminal cell so loads, stores, and equality compile to single
/// 64-bit integer instructions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C, align(8))]
pub struct ScreenCell {
    pub ch: u32,
    pub fg: CellFg,
}

impl ScreenCell {
    pub const EMPTY: Self = Self {
        ch: ' ' as u32,
        fg: CellFg::RESET,
    };

    #[inline(always)]
    pub const fn new(ch: char, fg: CellFg) -> Self {
        Self { ch: ch as u32, fg }
    }

    #[inline(always)]
    pub const fn braille(mask: u8, fg: CellFg) -> Self {
        Self {
            ch: 0x2800 + mask as u32,
            fg,
        }
    }
}

/// 8-byte aligned decimal + delimiter LUT entry: 1 load + 1 unaligned 4-byte store + 1 add.
#[derive(Clone, Copy)]
#[repr(C)]
struct DecDelim {
    bytes: [u8; 4],
    len: u32,
}

/// Precomputed `"\x1b[<row+1>;"` CUP row prefix (4–6 valid bytes in an 8-byte word).
#[derive(Clone, Copy)]
#[repr(C)]
struct RowPrefix {
    bytes: [u8; 8],
    len: u32,
}

/// Per-palette tiny L1-resident LUTs (2.7 KB each):
/// - `packed_rgb`: `((r as u32) << 24) | ((g as u32) << 16) | ((b as u32) << 8)` so ORing with
///   non-zero braille `mask` (`1..=255`) yields a unique non-zero 4-byte cell representation!
/// - `fg`: `CellFg::rgb(r, g, b)` for overlay `draw_canvas`.
struct PaletteTables {
    packed_rgb: [u32; PALETTE_LUT_LEN],
    fg: [CellFg; PALETTE_LUT_LEN],
}

fn palette_tables(palette: Palette) -> &'static PaletteTables {
    static TABLES: [OnceLock<Box<PaletteTables>>; PALETTE_COUNT] =
        [const { OnceLock::new() }; PALETTE_COUNT];
    TABLES[palette as usize].get_or_init(|| {
        let rgb = palette.rgb_lut();
        let mut tables = Box::new(PaletteTables {
            packed_rgb: [0; PALETTE_LUT_LEN],
            fg: [CellFg::RESET; PALETTE_LUT_LEN],
        });
        for (i, &[r, g, b]) in rgb.iter().enumerate() {
            tables.packed_rgb[i] =
                ((r as u32) << 24) | ((g as u32) << 16) | ((b as u32) << 8);
            tables.fg[i] = CellFg::rgb(r, g, b);
        }
        tables
    })
}

#[inline(always)]
const fn packed_to_fg(packed: u32) -> CellFg {
    CellFg(0x03_00_00_00 | (packed >> 8))
}

#[inline(always)]
const fn packed_to_screen_cell(packed: u32) -> ScreenCell {
    ScreenCell::braille((packed & 0xFF) as u8, packed_to_fg(packed))
}

const DEC_LUT_LEN: usize = 1000;

const fn build_dec_delim<const N: usize>(delim: u8) -> [DecDelim; N] {
    let mut table = [DecDelim {
        bytes: [0; 4],
        len: 0,
    }; N];
    let mut i = 0usize;
    while i < N {
        if i < 10 {
            table[i] = DecDelim {
                bytes: [b'0' + i as u8, delim, 0, 0],
                len: 2,
            };
        } else if i < 100 {
            table[i] = DecDelim {
                bytes: [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8, delim, 0],
                len: 3,
            };
        } else {
            table[i] = DecDelim {
                bytes: [
                    b'0' + (i / 100) as u8,
                    b'0' + ((i / 10) % 10) as u8,
                    b'0' + (i % 10) as u8,
                    delim,
                ],
                len: 4,
            };
        }
        i += 1;
    }
    table
}

/// Precomputed decimal + `';'` for `0..=999` (covers RGB `r`/`g`).
const DEC_SEMI: [DecDelim; DEC_LUT_LEN] = build_dec_delim(b';');
/// Precomputed decimal + `'H'` for `0..=999` (covers 1-based cursor `col`).
const DEC_H: [DecDelim; DEC_LUT_LEN] = build_dec_delim(b'H');
/// Precomputed decimal + `'m'` for `0..=255` (covers RGB `b`).
const DEC_M: [DecDelim; 256] = build_dec_delim(b'm');

/// Precomputed `"\x1b[<row+1>;"` indexed by 0-based `row` in `0..999`.
const ROW_PREFIX: [RowPrefix; DEC_LUT_LEN - 1] = {
    let mut table = [RowPrefix {
        bytes: [0; 8],
        len: 0,
    }; DEC_LUT_LEN - 1];
    let mut r = 0usize;
    while r < DEC_LUT_LEN - 1 {
        let row1 = r + 1;
        let dec = DEC_SEMI[row1];
        table[r] = RowPrefix {
            bytes: [
                0x1B,
                b'[',
                dec.bytes[0],
                dec.bytes[1],
                dec.bytes[2],
                dec.bytes[3],
                0,
                0,
            ],
            len: 2 + dec.len,
        };
        r += 1;
    }
    table
};

/// Precomputed 3-byte UTF-8 encodings for all 256 braille characters (`U+2800..=U+28FF`),
/// padded to 4 bytes for single-instruction loads/stores.
const BRAILLE_UTF8: [[u8; 4]; 256] = {
    let mut table = [[0u8; 4]; 256];
    let mut m = 0usize;
    while m < 256 {
        table[m] = [0xE2, 0xA0 | ((m >> 6) as u8), 0x80 | ((m & 0x3F) as u8), 0];
        m += 1;
    }
    table
};

const SGR_RGB_PREFIX: [u8; 8] = [0x1B, b'[', b'3', b'8', b';', b'2', b';', 0];
const FIXED_SGR: [[u8; 8]; 3] = [
    [0x1B, b'[', b'3', b'9', b'm', 0, 0, 0],
    [0x1B, b'[', b'9', b'0', b'm', 0, 0, 0],
    [0x1B, b'[', b'3', b'7', b'm', 0, 0, 0],
];

/// Direct, zero-allocation terminal renderer replacing per-frame `ratatui::Terminal::draw` +
/// `Buffer::reset`/`diff` + `CrosstermBackend`.
///
/// - On the common no-overlay path (`render_canvas`), performs a **single-pass branchless per-word
///   bitset diff** directly against a compact 4-byte-per-cell `prev_packed` array (`(r,g,b,mask)` —
///   only 48 KB at 200×60, L1D resident!). Zero `curr`/`curr_bits` writes, zero `if new == old`
///   branch mispredictions, zero `before != 0` merge mispredictions, strict row-major ANSI emission.
/// - On overlay frames (`draw_canvas` + `draw_notice`/`draw_menu` + `flush`), lazily materializes
///   `prev`, stages into `curr`/`curr_bits`, and diffs in strict row-major order.
/// - Both paths emit byte-for-byte identical synchronized ANSI updates (`\x1b[?2026h` .. `\x1b[?2026l`)
///   in one `write_all` + `flush`.
pub struct TerminalRenderer<W: Write> {
    writer: W,
    cols: u16,
    rows: u16,
    cell_count: usize,
    // State invariant:
    // - When `prev_is_canvas_only == true`: `prev_packed` + `prev_bits` is the exact screen state;
    //   `prev` is all EMPTY.
    // - When `prev_is_canvas_only == false`: `prev` + `prev_bits` is the exact screen state;
    //   `prev_packed` is all 0.
    prev_is_canvas_only: bool,
    prev_packed: Vec<u32>,
    prev: Vec<ScreenCell>,
    curr: Vec<ScreenCell>,
    prev_bits: Vec<u64>,
    curr_bits: Vec<u64>,
    out: Vec<u8>,
    emitted_fg: CellFg,
    needs_clear: bool,
    last_lit_count: usize,
    // Tiny scratch buffer used only for non-ASCII notices or tiny-terminal menu fallback.
    overlay_scratch: Buffer,
}

impl<W: Write> TerminalRenderer<W> {
    pub fn new(writer: W, cols: u16, rows: u16) -> Self {
        let cell_count = usize::from(cols) * usize::from(rows);
        let words = cell_count.div_ceil(64);
        let padded = words * 64;
        Self {
            writer,
            cols,
            rows,
            cell_count,
            prev_is_canvas_only: true,
            prev_packed: vec![0; padded],
            prev: vec![ScreenCell::EMPTY; padded],
            curr: vec![ScreenCell::EMPTY; padded],
            prev_bits: vec![0; words],
            curr_bits: vec![0; words],
            out: Vec::with_capacity(cell_count.saturating_mul(12).max(4096)),
            emitted_fg: CellFg::RESET,
            needs_clear: false,
            last_lit_count: 0,
            overlay_scratch: Buffer::empty(Rect::ZERO),
        }
    }

    #[inline]
    pub fn size(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    #[inline]
    pub fn writer_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Number of non-empty cells present in the most recently flushed frame.
    #[inline]
    pub fn last_lit_count(&self) -> usize {
        self.last_lit_count
    }

    /// Resizes backing buffers and schedules a clean screen clear on the next flush.
    pub fn resize(&mut self, cols: u16, rows: u16) {
        if self.cols == cols && self.rows == rows {
            return;
        }
        let had_size = self.cols > 0 && self.rows > 0;
        self.cols = cols;
        self.rows = rows;
        let cell_count = usize::from(cols) * usize::from(rows);
        let words = cell_count.div_ceil(64);
        let padded = words * 64;
        self.cell_count = cell_count;
        self.prev_is_canvas_only = true;
        self.prev_packed.clear();
        self.prev_packed.resize(padded, 0);
        self.prev.clear();
        self.prev.resize(padded, ScreenCell::EMPTY);
        self.curr.clear();
        self.curr.resize(padded, ScreenCell::EMPTY);
        self.prev_bits.clear();
        self.prev_bits.resize(words, 0);
        self.curr_bits.clear();
        self.curr_bits.resize(words, 0);
        self.emitted_fg = CellFg::RESET;
        self.last_lit_count = 0;
        if had_size {
            self.needs_clear = true;
        }
    }

    /// Writes a single cell into the staging buffer at linear index `idx`.
    #[inline(always)]
    pub fn put_idx(&mut self, idx: usize, cell: ScreenCell) {
        if idx < self.cell_count {
            self.curr[idx] = cell;
            let bit = 1u64 << (idx & 63);
            if cell == ScreenCell::EMPTY {
                self.curr_bits[idx >> 6] &= !bit;
            } else {
                self.curr_bits[idx >> 6] |= bit;
            }
        }
    }

    /// Writes a single cell into the staging buffer at `(col, row)`.
    #[inline(always)]
    pub fn put_cell(&mut self, col: u16, row: u16, cell: ScreenCell) {
        if col < self.cols && row < self.rows {
            let idx = usize::from(row) * usize::from(self.cols) + usize::from(col);
            self.put_idx(idx, cell);
        }
    }

    /// Materializes `self.prev` from `self.prev_packed` (and zeroes `prev_packed`) when
    /// transitioning from canvas-only mode into overlay (`flush`) mode.
    #[cold]
    fn materialize_prev_from_packed(&mut self) {
        if !self.prev_is_canvas_only {
            return;
        }
        let words = self.prev_bits.len();
        let packed_ptr = self.prev_packed.as_mut_ptr();
        let prev_ptr = self.prev.as_mut_ptr();
        for w in 0..words {
            let mut bits = self.prev_bits[w];
            if bits == 0 {
                continue;
            }
            let base = w << 6;
            while bits != 0 {
                let tz = (bits.trailing_zeros() as usize) & 63;
                bits &= bits - 1;
                let idx = base + tz;
                // SAFETY: `prev_packed` and `prev` are both padded to `words * 64`.
                unsafe {
                    let p = *packed_ptr.add(idx);
                    *packed_ptr.add(idx) = 0;
                    *prev_ptr.add(idx) = packed_to_screen_cell(p);
                }
            }
        }
        self.prev_is_canvas_only = false;
    }

    /// Fused single-pass canvas render + branchless bitset diff + ANSI flush for no-overlay frames.
    ///
    /// Diffs `canvas.visible_cells()` directly against compact 4-byte `prev_packed` in 64-cell
    /// words: builds `changed_mask` branchlessly, computes `dying = pbits & !cbits` in one
    /// instruction, and emits ONLY `changed_mask | dying` in strict row-major order. Produces
    /// byte-for-byte identical ANSI output to `draw_canvas` + `flush`.
    pub fn render_canvas(&mut self, canvas: &Canvas, palette: Palette) -> io::Result<usize> {
        let (grid_cols, grid_rows) = canvas.grid_size();
        if self.cols == 0 || self.rows == 0 {
            return self.flush();
        }
        if grid_cols != self.cols
            || grid_rows != self.rows
            || usize::from(self.rows) >= DEC_LUT_LEN
            || usize::from(self.cols) >= DEC_LUT_LEN
        {
            self.draw_canvas(canvas, palette);
            return self.flush();
        }
        if !self.prev_is_canvas_only {
            return self.render_canvas_from_grid(canvas, palette);
        }

        let packed_lut = &palette_tables(palette).packed_rgb;
        let visible = canvas.visible_cells();

        self.out.clear();
        self.out.extend_from_slice(SYNC_BEGIN);
        if self.needs_clear {
            self.out.extend_from_slice(CLEAR_SCREEN);
            self.emitted_fg = CellFg::RESET;
            self.needs_clear = false;
        }

        let cols_usize = usize::from(self.cols);
        let words = self.prev_bits.len();

        let mut expected_idx = usize::MAX;
        let mut emitted_fg = self.emitted_fg;

        let mut row: u16 = 0;
        let mut row_start: usize = 0;
        let mut next_row_start: usize = cols_usize;
        let mut row_prefix = ROW_PREFIX[0];

        let mut out_len = self.out.len();
        let mut out_cap = self.out.capacity();
        let mut base_ptr = self.out.as_mut_ptr();

        let packed_ptr = self.prev_packed.as_mut_ptr();
        let prev_bits_ptr = self.prev_bits.as_mut_ptr();
        let vis_ptr = visible.as_ptr();
        let vis_len = visible.len();
        let mut vis_i = 0usize;

        for w in 0..words {
            // SAFETY: `w < words == self.prev_bits.len()`.
            let pbits = unsafe { *prev_bits_ptr.add(w) };
            let base = w << 6;
            let end = base + 64;

            let has_vis = vis_i < vis_len && (unsafe { (*vis_ptr.add(vis_i)).index } as usize) < end;
            if pbits == 0 && !has_vis {
                continue;
            }

            if !has_vis {
                // Only dying cells in this 64-cell word.
                if out_cap - out_len < WORD_RESERVE_BYTES {
                    unsafe { self.out.set_len(out_len) };
                    self.out.reserve(WORD_RESERVE_BYTES);
                    out_cap = self.out.capacity();
                    base_ptr = self.out.as_mut_ptr();
                }
                unsafe {
                    *prev_bits_ptr.add(w) = 0;
                    let mut dying = pbits;
                    while dying != 0 {
                        let tz = (dying.trailing_zeros() as usize) & 63;
                        dying &= dying - 1;
                        let idx = base + tz;
                        *packed_ptr.add(idx) = 0;
                        emit_clear_idx(
                            idx,
                            base_ptr,
                            &mut out_len,
                            cols_usize,
                            &mut row,
                            &mut row_start,
                            &mut next_row_start,
                            &mut row_prefix,
                            &mut expected_idx,
                            &mut emitted_fg,
                        );
                    }
                }
                continue;
            }

            // Step 1: Branchless per-word diff against compact 4-byte `prev_packed` (256 B chunk!).
            let mut cbits = 0u64;
            let mut changed_mask = 0u64;
            // SAFETY: `prev_packed` is padded to `words * 64`; `base + 64 <= prev_packed.len()`.
            let chunk = unsafe { packed_ptr.add(base) };

            while vis_i < vis_len {
                // SAFETY: `vis_i < vis_len == visible.len()`.
                let vc = unsafe { *vis_ptr.add(vis_i) };
                let idx = vc.index as usize;
                if idx >= end {
                    break;
                }
                vis_i += 1;
                let tz = idx & 63;
                cbits |= 1u64 << tz;
                let lut_idx =
                    usize::from(vc.tone_idx) * GLOW_LUT_LEN + usize::from(vc.glow_idx);
                // SAFETY: `tz < 64`, `lut_idx < PALETTE_LUT_LEN`.
                unsafe {
                    let packed = *packed_lut.get_unchecked(lut_idx) | u32::from(vc.mask);
                    let slot = chunk.add(tz);
                    let old = *slot;
                    changed_mask |= u64::from(packed != old) << tz;
                    *slot = packed;
                }
            }

            // SAFETY: `w < words`.
            unsafe { *prev_bits_ptr.add(w) = cbits };

            let dying = pbits & !cbits;
            let mut emit_mask = changed_mask | dying;
            if emit_mask == 0 {
                continue;
            }

            if out_cap - out_len < WORD_RESERVE_BYTES {
                unsafe { self.out.set_len(out_len) };
                self.out.reserve(WORD_RESERVE_BYTES);
                out_cap = self.out.capacity();
                base_ptr = self.out.as_mut_ptr();
            }

            // Step 2: Emit ONLY changed & dying cells in strict ascending row-major order.
            while emit_mask != 0 {
                let tz = (emit_mask.trailing_zeros() as usize) & 63;
                emit_mask &= emit_mask - 1;
                let idx = base + tz;

                // SAFETY: `tz < 64`, `out_cap - out_len >= WORD_RESERVE_BYTES`.
                unsafe {
                    if (dying >> tz) & 1 != 0 {
                        *chunk.add(tz) = 0;
                        emit_clear_idx(
                            idx,
                            base_ptr,
                            &mut out_len,
                            cols_usize,
                            &mut row,
                            &mut row_start,
                            &mut next_row_start,
                            &mut row_prefix,
                            &mut expected_idx,
                            &mut emitted_fg,
                        );
                    } else {
                        let packed = *chunk.add(tz);
                        emit_packed_braille(
                            idx,
                            packed,
                            base_ptr,
                            &mut out_len,
                            cols_usize,
                            &mut row,
                            &mut row_start,
                            &mut next_row_start,
                            &mut row_prefix,
                            &mut expected_idx,
                            &mut emitted_fg,
                        );
                    }
                }
            }
        }

        // SAFETY: `out_len` advanced strictly by initialized byte counts and stays `<= out_cap`.
        unsafe {
            debug_assert!(out_len <= self.out.capacity());
            self.out.set_len(out_len);
        }

        self.emitted_fg = emitted_fg;
        self.last_lit_count = vis_len;
        self.out.extend_from_slice(SYNC_END);

        let bytes = self.out.len();
        self.writer.write_all(&self.out)?;
        self.writer.flush()?;
        Ok(bytes)
    }

    /// One-shot transition from overlay mode (`prev_is_canvas_only == false`) back to canvas-only
    /// mode: diffs `visible` against `self.prev`/`self.prev_bits`, populates `self.prev_packed`
    /// and clears `self.prev` in place.
    #[cold]
    fn render_canvas_from_grid(&mut self, canvas: &Canvas, palette: Palette) -> io::Result<usize> {
        let packed_lut = &palette_tables(palette).packed_rgb;
        let visible = canvas.visible_cells();

        self.out.clear();
        self.out.extend_from_slice(SYNC_BEGIN);
        if self.needs_clear {
            self.out.extend_from_slice(CLEAR_SCREEN);
            self.emitted_fg = CellFg::RESET;
            self.needs_clear = false;
        }

        let cols_usize = usize::from(self.cols);
        let words = self.prev_bits.len();

        let mut expected_idx = usize::MAX;
        let mut emitted_fg = self.emitted_fg;

        let mut row: u16 = 0;
        let mut row_start: usize = 0;
        let mut next_row_start: usize = cols_usize;
        let mut row_prefix = ROW_PREFIX[0];

        let mut out_len = self.out.len();
        let mut out_cap = self.out.capacity();
        let mut base_ptr = self.out.as_mut_ptr();

        let prev_ptr = self.prev.as_mut_ptr();
        let packed_ptr = self.prev_packed.as_mut_ptr();
        let prev_bits_ptr = self.prev_bits.as_mut_ptr();
        let vis_ptr = visible.as_ptr();
        let vis_len = visible.len();
        let mut vis_i = 0usize;

        for w in 0..words {
            let pbits = unsafe { *prev_bits_ptr.add(w) };
            let base = w << 6;
            let end = base + 64;

            let has_vis = vis_i < vis_len && (unsafe { (*vis_ptr.add(vis_i)).index } as usize) < end;
            if pbits == 0 && !has_vis {
                continue;
            }

            if out_cap - out_len < WORD_RESERVE_BYTES {
                unsafe { self.out.set_len(out_len) };
                self.out.reserve(WORD_RESERVE_BYTES);
                out_cap = self.out.capacity();
                base_ptr = self.out.as_mut_ptr();
            }

            let mut cbits = 0u64;
            let mut changed_mask = 0u64;
            let p_chunk = unsafe { packed_ptr.add(base) };
            let g_chunk = unsafe { prev_ptr.add(base) };

            while vis_i < vis_len {
                let vc = unsafe { *vis_ptr.add(vis_i) };
                let idx = vc.index as usize;
                if idx >= end {
                    break;
                }
                vis_i += 1;
                let tz = idx & 63;
                cbits |= 1u64 << tz;
                let lut_idx =
                    usize::from(vc.tone_idx) * GLOW_LUT_LEN + usize::from(vc.glow_idx);
                unsafe {
                    let packed = *packed_lut.get_unchecked(lut_idx) | u32::from(vc.mask);
                    let new_cell = packed_to_screen_cell(packed);
                    let old_cell = *g_chunk.add(tz);
                    *g_chunk.add(tz) = ScreenCell::EMPTY;
                    *p_chunk.add(tz) = packed;
                    changed_mask |= u64::from(new_cell != old_cell) << tz;
                }
            }

            unsafe { *prev_bits_ptr.add(w) = cbits };

            let dying = pbits & !cbits;
            let mut emit_mask = changed_mask | dying;
            while emit_mask != 0 {
                let tz = (emit_mask.trailing_zeros() as usize) & 63;
                emit_mask &= emit_mask - 1;
                let idx = base + tz;
                unsafe {
                    if (dying >> tz) & 1 != 0 {
                        *g_chunk.add(tz) = ScreenCell::EMPTY;
                        emit_clear_idx(
                            idx,
                            base_ptr,
                            &mut out_len,
                            cols_usize,
                            &mut row,
                            &mut row_start,
                            &mut next_row_start,
                            &mut row_prefix,
                            &mut expected_idx,
                            &mut emitted_fg,
                        );
                    } else {
                        let packed = *p_chunk.add(tz);
                        emit_packed_braille(
                            idx,
                            packed,
                            base_ptr,
                            &mut out_len,
                            cols_usize,
                            &mut row,
                            &mut row_start,
                            &mut next_row_start,
                            &mut row_prefix,
                            &mut expected_idx,
                            &mut emitted_fg,
                        );
                    }
                }
            }
        }

        unsafe {
            debug_assert!(out_len <= self.out.capacity());
            self.out.set_len(out_len);
        }

        self.emitted_fg = emitted_fg;
        self.last_lit_count = vis_len;
        self.prev_is_canvas_only = true;
        self.out.extend_from_slice(SYNC_END);

        let bytes = self.out.len();
        self.writer.write_all(&self.out)?;
        self.writer.flush()?;
        Ok(bytes)
    }

    /// Populates the staging buffer directly from `canvas.visible_cells()` and pre-packed `CellFg`
    /// palette LUTs, bypassing `ratatui::Buffer` completely.
    pub fn draw_canvas(&mut self, canvas: &Canvas, palette: Palette) {
        let (grid_cols, grid_rows) = canvas.grid_size();
        if self.cols == 0 || self.rows == 0 || grid_cols == 0 || grid_rows == 0 {
            return;
        }
        let fg_lut = &palette_tables(palette).fg;
        let visible = canvas.visible_cells();

        if grid_cols == self.cols && grid_rows == self.rows {
            let cell_count = self.cell_count;
            assert!(self.curr.len() >= cell_count);
            assert!(self.curr_bits.len() * 64 >= cell_count);
            let curr_ptr = self.curr.as_mut_ptr();
            let bits_ptr = self.curr_bits.as_mut_ptr();
            for vc in visible {
                let idx = vc.index as usize;
                let lut_idx =
                    usize::from(vc.tone_idx) * GLOW_LUT_LEN + usize::from(vc.glow_idx);
                if idx < cell_count && lut_idx < PALETTE_LUT_LEN {
                    // SAFETY: `idx < cell_count <= curr.len()`, `(idx >> 6) < curr_bits.len()`,
                    // and `lut_idx < PALETTE_LUT_LEN == fg_lut.len()`.
                    unsafe {
                        let fg = *fg_lut.get_unchecked(lut_idx);
                        *curr_ptr.add(idx) = ScreenCell::braille(vc.mask, fg);
                        *bits_ptr.add(idx >> 6) |= 1u64 << (idx & 63);
                    }
                }
            }
        } else {
            let g_cols = usize::from(grid_cols);
            let r_cols = usize::from(self.cols);
            let max_w = usize::from(self.cols.min(grid_cols));
            let max_h = usize::from(self.rows.min(grid_rows));
            for vc in visible {
                let g_idx = vc.index as usize;
                let y = g_idx / g_cols;
                let x = g_idx - y * g_cols;
                let lut_idx =
                    usize::from(vc.tone_idx) * GLOW_LUT_LEN + usize::from(vc.glow_idx);
                if x < max_w && y < max_h && lut_idx < PALETTE_LUT_LEN {
                    let idx = y * r_cols + x;
                    self.curr[idx] = ScreenCell::braille(vc.mask, fg_lut[lut_idx]);
                    self.curr_bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
    }

    /// Draws the bottom-left `DarkGray` notice overlay directly into the staging buffer.
    pub fn draw_notice(&mut self, text: &str) {
        if self.cols == 0 || self.rows == 0 || text.is_empty() {
            return;
        }

        // Fast zero-allocation path for printable ASCII + arrow glyphs (100% of HELP & summary notices).
        let is_fast = text.chars().all(|c| {
            c == '\n'
                || (' '..='~').contains(&c)
                || matches!(c, '↑' | '↓' | '←' | '→')
        });

        if !is_fast {
            self.draw_notice_fallback(text);
            return;
        }

        let mut line_count = 0usize;
        let mut max_width = 0usize;
        for line in text.lines() {
            line_count += 1;
            max_width = max_width.max(line.chars().count());
        }
        let height = (line_count as u16).min(self.rows);
        let width = (max_width as u16).min(self.cols);
        if height == 0 || width == 0 {
            return;
        }

        let start_y = self.rows - height;
        let cols_usize = usize::from(self.cols);
        let width_usize = usize::from(width);
        let pad = ScreenCell::new(' ', CellFg::DARK_GRAY);

        for (dy, line) in text.lines().take(usize::from(height)).enumerate() {
            let row_start = (usize::from(start_y) + dy) * cols_usize;
            let row_slice = &mut self.curr[row_start..row_start + width_usize];
            let mut x = 0usize;
            for ch in line.chars().take(width_usize) {
                row_slice[x] = ScreenCell::new(ch, CellFg::DARK_GRAY);
                x += 1;
            }
            while x < width_usize {
                row_slice[x] = pad;
                x += 1;
            }
            set_bits_range(&mut self.curr_bits, row_start, width_usize);
        }
    }

    #[cold]
    fn draw_notice_fallback(&mut self, text: &str) {
        let styled = Text::styled(text, Style::new().fg(Color::DarkGray));
        let height = (styled.height() as u16).min(self.rows);
        let width = (styled.width() as u16).min(self.cols);
        if height == 0 || width == 0 {
            return;
        }
        let local = Rect::new(0, 0, width, height);
        self.overlay_scratch.resize(local);
        self.overlay_scratch.reset();
        Clear.render(local, &mut self.overlay_scratch);
        styled.render(local, &mut self.overlay_scratch);
        self.blit_scratch(0, self.rows - height, width, height);
    }

    /// Draws the centered modal `Menu` directly into the staging buffer.
    pub fn draw_menu(&mut self, menu: Menu, pattern: Pattern, palette: Palette) {
        if self.cols == 0 || self.rows == 0 {
            return;
        }
        let static_rows = menu.static_rows();
        let menu_height = static_rows.len() as u16;
        if self.cols < MENU_WIDTH || self.rows < menu_height {
            self.draw_menu_fallback(menu, pattern, palette);
            return;
        }

        let rect = menu.rect(self.cols, self.rows);
        let cols_usize = usize::from(self.cols);
        let x0 = usize::from(rect.x);
        let y0 = usize::from(rect.y);
        let selected = menu.selected_index(pattern, palette);
        let highlight_fg = CellFg::from_ratatui(palette.colour(0.8, 1.0));

        for (dy, static_row) in static_rows.iter().enumerate() {
            let row_start = (y0 + dy) * cols_usize + x0;
            let dst = &mut self.curr[row_start..row_start + MENU_WIDTH as usize];
            dst.copy_from_slice(static_row);
            if dy == selected + 1 {
                dst[1] = ScreenCell::new('›', highlight_fg);
                for cell in &mut dst[2..MENU_WIDTH as usize - 1] {
                    cell.fg = highlight_fg;
                }
            }
            set_bits_range(&mut self.curr_bits, row_start, MENU_WIDTH as usize);
        }
    }

    #[cold]
    fn draw_menu_fallback(&mut self, menu: Menu, pattern: Pattern, palette: Palette) {
        let area = Rect::new(0, 0, self.cols, self.rows);
        let rect = menu.rect(self.cols, self.rows);
        if rect.is_empty() {
            return;
        }
        let local = Rect::new(0, 0, rect.width, rect.height);
        self.overlay_scratch.resize(local);
        self.overlay_scratch.reset();
        if rect == area {
            menu.render_to_buffer(pattern, palette, local, &mut self.overlay_scratch);
            self.blit_scratch(0, 0, rect.width, rect.height);
        } else {
            self.overlay_scratch.resize(area);
            self.overlay_scratch.reset();
            menu.render_to_buffer(pattern, palette, area, &mut self.overlay_scratch);
            for dy in 0..rect.height {
                let y = rect.y + dy;
                for dx in 0..rect.width {
                    let x = rect.x + dx;
                    let c = &self.overlay_scratch[(x, y)];
                    let ch = c.symbol().chars().next().unwrap_or(' ');
                    self.put_cell(x, y, ScreenCell::new(ch, CellFg::from_ratatui(c.fg)));
                }
            }
        }
    }

    fn blit_scratch(&mut self, dst_x: u16, dst_y: u16, width: u16, height: u16) {
        let cols_usize = usize::from(self.cols);
        for dy in 0..height {
            let row_start = usize::from(dst_y + dy) * cols_usize + usize::from(dst_x);
            for dx in 0..width {
                let c = &self.overlay_scratch[(dx, dy)];
                let ch = c.symbol().chars().next().unwrap_or(' ');
                let sc = ScreenCell::new(ch, CellFg::from_ratatui(c.fg));
                let idx = row_start + usize::from(dx);
                self.curr[idx] = sc;
                let bit = 1u64 << (idx & 63);
                if sc == ScreenCell::EMPTY {
                    self.curr_bits[idx >> 6] &= !bit;
                } else {
                    self.curr_bits[idx >> 6] |= bit;
                }
            }
        }
    }

    /// Diffs the staged frame against the previously emitted frame, writes a single synchronized
    /// ANSI update to the underlying writer, flushes once, and resets the staging buffer.
    ///
    /// Returns the number of ANSI bytes emitted.
    pub fn flush(&mut self) -> io::Result<usize> {
        if self.prev_is_canvas_only {
            self.materialize_prev_from_packed();
        }

        self.out.clear();
        self.out.extend_from_slice(SYNC_BEGIN);

        if self.needs_clear {
            self.out.extend_from_slice(CLEAR_SCREEN);
            self.emitted_fg = CellFg::RESET;
            self.needs_clear = false;
        }

        let cols = self.cols;
        let cols_usize = usize::from(cols);
        let mut expected_idx = usize::MAX;
        let mut emitted_fg = self.emitted_fg;

        let mut row: u16 = 0;
        let mut row_start: usize = 0;
        let mut next_row_start: usize = cols_usize;
        let mut row_prefix = ROW_PREFIX[0];
        let mut lit_count: usize = 0;

        let words = self.curr_bits.len();
        let fast_coords = usize::from(self.rows) < DEC_LUT_LEN && cols_usize < DEC_LUT_LEN;

        if fast_coords {
            let mut out_len = self.out.len();
            let mut out_cap = self.out.capacity();
            let mut base_ptr = self.out.as_mut_ptr();

            for w in 0..words {
                let cbits = self.curr_bits[w];
                let pbits = self.prev_bits[w];
                self.prev_bits[w] = cbits;
                self.curr_bits[w] = 0;
                lit_count += cbits.count_ones() as usize;

                let mut mask = pbits | cbits;
                if mask == 0 {
                    continue;
                }
                if out_cap - out_len < WORD_RESERVE_BYTES {
                    unsafe { self.out.set_len(out_len) };
                    self.out.reserve(WORD_RESERVE_BYTES);
                    out_cap = self.out.capacity();
                    base_ptr = self.out.as_mut_ptr();
                }

                let base = w << 6;
                let curr_chunk: &mut [ScreenCell; 64] = (&mut self.curr[base..base + 64])
                    .try_into()
                    .expect("padded to 64");
                let prev_chunk: &mut [ScreenCell; 64] = (&mut self.prev[base..base + 64])
                    .try_into()
                    .expect("padded to 64");

                while mask != 0 {
                    let tz = (mask.trailing_zeros() as usize) & 63;
                    mask &= mask - 1;

                    let new_cell = curr_chunk[tz];
                    curr_chunk[tz] = ScreenCell::EMPTY;
                    let old_cell = prev_chunk[tz];
                    if new_cell == old_cell {
                        continue;
                    }
                    prev_chunk[tz] = new_cell;

                    let idx = base + tz;
                    let need_move = idx != expected_idx;
                    let need_sgr = new_cell.fg != emitted_fg;

                    unsafe {
                        let p = base_ptr.add(out_len);
                        let mut pos = 0usize;
                        if need_move {
                            advance_row(
                                idx,
                                cols_usize,
                                &mut row,
                                &mut row_start,
                                &mut next_row_start,
                                &mut row_prefix,
                            );
                            let col = (idx - row_start) as u16;
                            pos = write_cup_unchecked(p, row_prefix, col);
                        }
                        if need_sgr {
                            pos = write_sgr_unchecked(p, pos, new_cell.fg);
                        }
                        out_len += write_char_unchecked(p, pos, new_cell.ch);
                    }

                    emitted_fg = new_cell.fg;
                    let next = idx + 1;
                    expected_idx = if next < next_row_start {
                        next
                    } else {
                        usize::MAX
                    };
                }
            }

            unsafe {
                debug_assert!(out_len <= self.out.capacity());
                self.out.set_len(out_len);
            }
        } else {
            let mut cursor_col: u16 = 0;
            let mut cursor_row: u16 = 0;
            let mut cursor_valid = false;
            for w in 0..words {
                let cbits = self.curr_bits[w];
                let pbits = self.prev_bits[w];
                self.prev_bits[w] = cbits;
                self.curr_bits[w] = 0;
                lit_count += cbits.count_ones() as usize;

                let mut mask = pbits | cbits;
                if mask == 0 {
                    continue;
                }
                let base = w << 6;
                let curr_chunk: &mut [ScreenCell; 64] = (&mut self.curr[base..base + 64])
                    .try_into()
                    .expect("padded to 64");
                let prev_chunk: &mut [ScreenCell; 64] = (&mut self.prev[base..base + 64])
                    .try_into()
                    .expect("padded to 64");

                while mask != 0 {
                    let tz = (mask.trailing_zeros() as usize) & 63;
                    mask &= mask - 1;

                    let new_cell = curr_chunk[tz];
                    curr_chunk[tz] = ScreenCell::EMPTY;
                    let old_cell = prev_chunk[tz];
                    if new_cell == old_cell {
                        continue;
                    }
                    prev_chunk[tz] = new_cell;

                    let idx = base + tz;
                    if idx >= next_row_start {
                        row = (idx / cols_usize) as u16;
                        row_start = usize::from(row) * cols_usize;
                        next_row_start = row_start + cols_usize;
                    }
                    let col = (idx - row_start) as u16;

                    let need_move = !cursor_valid || cursor_row != row || cursor_col != col;
                    let need_sgr = new_cell.fg != emitted_fg;
                    emit_cell_large_coords(&mut self.out, row, col, need_move, new_cell, need_sgr);

                    emitted_fg = new_cell.fg;
                    cursor_row = row;
                    cursor_col = col + 1;
                    cursor_valid = cursor_col < cols;
                }
            }
        }

        self.emitted_fg = emitted_fg;
        self.last_lit_count = lit_count;
        self.out.extend_from_slice(SYNC_END);

        let bytes = self.out.len();
        self.writer.write_all(&self.out)?;
        self.writer.flush()?;
        Ok(bytes)
    }

    /// Resets terminal SGR attributes cleanly on shutdown.
    pub fn reset_style(&mut self) -> io::Result<()> {
        if self.emitted_fg != CellFg::RESET {
            self.writer.write_all(b"\x1b[0m")?;
            self.writer.flush()?;
            self.emitted_fg = CellFg::RESET;
        }
        Ok(())
    }
}

#[inline(always)]
unsafe fn advance_row(
    idx: usize,
    cols_usize: usize,
    row: &mut u16,
    row_start: &mut usize,
    next_row_start: &mut usize,
    row_prefix: &mut RowPrefix,
) {
    if idx >= *next_row_start {
        let next2 = *next_row_start + cols_usize;
        if idx < next2 {
            *row += 1;
            *row_start = *next_row_start;
            *next_row_start = next2;
        } else {
            *row = (idx / cols_usize) as u16;
            *row_start = usize::from(*row) * cols_usize;
            *next_row_start = *row_start + cols_usize;
        }
        // SAFETY: Caller guarantees `rows < DEC_LUT_LEN`, so `*row < ROW_PREFIX.len()`.
        *row_prefix = unsafe { *ROW_PREFIX.get_unchecked(usize::from(*row)) };
    }
}

#[inline(always)]
unsafe fn write_cup_unchecked(p: *mut u8, row_prefix: RowPrefix, col: u16) -> usize {
    unsafe {
        std::ptr::copy_nonoverlapping(row_prefix.bytes.as_ptr(), p, 8);
        let pos = row_prefix.len as usize;
        let dec = *DEC_H.get_unchecked(usize::from(col) + 1);
        std::ptr::copy_nonoverlapping(dec.bytes.as_ptr(), p.add(pos), 4);
        pos + dec.len as usize
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn emit_packed_braille(
    idx: usize,
    packed: u32,
    base_ptr: *mut u8,
    out_len: &mut usize,
    cols_usize: usize,
    row: &mut u16,
    row_start: &mut usize,
    next_row_start: &mut usize,
    row_prefix: &mut RowPrefix,
    expected_idx: &mut usize,
    emitted_fg: &mut CellFg,
) {
    unsafe {
        let p = base_ptr.add(*out_len);
        let mut pos = 0usize;
        if idx != *expected_idx {
            advance_row(idx, cols_usize, row, row_start, next_row_start, row_prefix);
            let col = (idx - *row_start) as u16;
            pos = write_cup_unchecked(p, *row_prefix, col);
        }
        let fg = packed_to_fg(packed);
        if fg != *emitted_fg {
            std::ptr::copy_nonoverlapping(SGR_RGB_PREFIX.as_ptr(), p.add(pos), 8);
            pos = write_dec_delim(p, pos + 7, *DEC_SEMI.get_unchecked((packed >> 24) as usize));
            pos = write_dec_delim(p, pos, *DEC_SEMI.get_unchecked(((packed >> 16) & 0xFF) as usize));
            pos = write_dec_delim(p, pos, *DEC_M.get_unchecked(((packed >> 8) & 0xFF) as usize));
            *emitted_fg = fg;
        }
        let braille = BRAILLE_UTF8.get_unchecked((packed & 0xFF) as usize);
        std::ptr::copy_nonoverlapping(braille.as_ptr(), p.add(pos), 4);
        *out_len += pos + 3;

        let next = idx + 1;
        *expected_idx = if next < *next_row_start {
            next
        } else {
            usize::MAX
        };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn emit_clear_idx(
    idx: usize,
    base_ptr: *mut u8,
    out_len: &mut usize,
    cols_usize: usize,
    row: &mut u16,
    row_start: &mut usize,
    next_row_start: &mut usize,
    row_prefix: &mut RowPrefix,
    expected_idx: &mut usize,
    emitted_fg: &mut CellFg,
) {
    unsafe {
        let p = base_ptr.add(*out_len);
        let mut pos = 0usize;
        if idx != *expected_idx {
            advance_row(idx, cols_usize, row, row_start, next_row_start, row_prefix);
            let col = (idx - *row_start) as u16;
            pos = write_cup_unchecked(p, *row_prefix, col);
        }
        if *emitted_fg != CellFg::RESET {
            std::ptr::copy_nonoverlapping(FIXED_SGR[0].as_ptr(), p.add(pos), 8);
            pos += 5;
            *emitted_fg = CellFg::RESET;
        }
        *p.add(pos) = b' ';
        *out_len += pos + 1;

        let next = idx + 1;
        *expected_idx = if next < *next_row_start {
            next
        } else {
            usize::MAX
        };
    }
}

#[inline(always)]
fn set_bits_range(bits: &mut [u64], start: usize, len: usize) {
    let mut idx = start;
    let end = start + len;
    while idx < end {
        let w = idx >> 6;
        let bit_off = idx & 63;
        let take = (end - idx).min(64 - bit_off);
        let mask = if take == 64 {
            u64::MAX
        } else {
            ((1u64 << take) - 1) << bit_off
        };
        bits[w] |= mask;
        idx += take;
    }
}

#[inline(always)]
unsafe fn write_dec_delim(p: *mut u8, pos: usize, entry: DecDelim) -> usize {
    unsafe {
        std::ptr::copy_nonoverlapping(entry.bytes.as_ptr(), p.add(pos), 4);
    }
    pos + entry.len as usize
}

#[inline(always)]
unsafe fn write_sgr_unchecked(p: *mut u8, mut pos: usize, fg: CellFg) -> usize {
    unsafe {
        let tag = fg.tag();
        if tag == 3 {
            std::ptr::copy_nonoverlapping(SGR_RGB_PREFIX.as_ptr(), p.add(pos), 8);
            pos = write_dec_delim(p, pos + 7, *DEC_SEMI.get_unchecked(usize::from(fg.r())));
            pos = write_dec_delim(p, pos, *DEC_SEMI.get_unchecked(usize::from(fg.g())));
            write_dec_delim(p, pos, *DEC_M.get_unchecked(usize::from(fg.b())))
        } else {
            let seq = FIXED_SGR.get_unchecked((tag as usize).min(2));
            std::ptr::copy_nonoverlapping(seq.as_ptr(), p.add(pos), 8);
            pos + 5
        }
    }
}

#[inline(always)]
unsafe fn write_char_unchecked(p: *mut u8, pos: usize, ch: u32) -> usize {
    unsafe {
        if (ch & !0xFF) == 0x2800 {
            let bytes = BRAILLE_UTF8.get_unchecked((ch & 0xFF) as usize);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(pos), 4);
            pos + 3
        } else if ch < 0x80 {
            *p.add(pos) = ch as u8;
            pos + 1
        } else if let Some(c) = char::from_u32(ch) {
            let mut tmp = [0u8; 4];
            let s = c.encode_utf8(&mut tmp);
            std::ptr::copy_nonoverlapping(s.as_ptr(), p.add(pos), s.len());
            pos + s.len()
        } else {
            *p.add(pos) = b' ';
            pos + 1
        }
    }
}

#[cold]
fn emit_cell_large_coords(
    out: &mut Vec<u8>,
    row: u16,
    col: u16,
    need_move: bool,
    cell: ScreenCell,
    need_sgr: bool,
) {
    if need_move {
        out.extend_from_slice(b"\x1b[");
        push_usize_dec(out, usize::from(row) + 1);
        out.push(b';');
        push_usize_dec(out, usize::from(col) + 1);
        out.push(b'H');
    }
    out.reserve(MAX_CELL_BYTES);
    let len = out.len();
    // SAFETY: `MAX_CELL_BYTES` reserved; SGR + char writes at most 24 bytes (max touch 25 <= 40).
    unsafe {
        let p = out.as_mut_ptr().add(len);
        let mut pos = 0usize;
        if need_sgr {
            pos = write_sgr_unchecked(p, pos, cell.fg);
        }
        pos = write_char_unchecked(p, pos, cell.ch);
        out.set_len(len + pos);
    }
}

#[cold]
fn push_usize_dec(out: &mut Vec<u8>, mut val: usize) {
    let mut digits = [0u8; 20];
    let mut n = 0usize;
    loop {
        digits[n] = b'0' + (val % 10) as u8;
        n += 1;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    for i in (0..n).rev() {
        out.push(digits[i]);
    }
}

#[cfg(test)]
mod tests {
    use clap::ValueEnum;

    use super::*;
    use crate::{COVERAGES, HELP, field::Field};

    #[test]
    fn dec_lut_and_row_prefix_match_std_formatting() {
        for i in 0..DEC_LUT_LEN {
            let e_semi = DEC_SEMI[i];
            let s_semi = std::str::from_utf8(&e_semi.bytes[..e_semi.len as usize]).unwrap();
            assert_eq!(s_semi, format!("{i};"));

            let e_h = DEC_H[i];
            let s_h = std::str::from_utf8(&e_h.bytes[..e_h.len as usize]).unwrap();
            assert_eq!(s_h, format!("{i}H"));
        }
        for (r, &rp) in ROW_PREFIX.iter().enumerate() {
            let s = std::str::from_utf8(&rp.bytes[..rp.len as usize]).unwrap();
            assert_eq!(s, format!("\x1b[{};", r + 1));
        }
        for (i, &e_m) in DEC_M.iter().enumerate() {
            let s_m = std::str::from_utf8(&e_m.bytes[..e_m.len as usize]).unwrap();
            assert_eq!(s_m, format!("{i}m"));
        }
    }

    #[test]
    fn packed_rgb_lut_roundtrips_to_cell_fg_for_all_palettes() {
        for &palette in Palette::value_variants() {
            let tables = palette_tables(palette);
            let rgb = palette.rgb_lut();
            for (i, &[r, g, b]) in rgb.iter().enumerate() {
                let packed = tables.packed_rgb[i] | 0xA5;
                assert_eq!(packed_to_fg(packed), CellFg::rgb(r, g, b));
                assert_eq!(
                    packed_to_screen_cell(packed),
                    ScreenCell::braille(0xA5, CellFg::rgb(r, g, b))
                );
            }
        }
    }

    #[test]
    fn braille_utf8_lut_matches_char_encoding() {
        for m in 0..256u32 {
            let ch = char::from_u32(0x2800 + m).unwrap();
            let mut expected = [0u8; 4];
            let s = ch.encode_utf8(&mut expected);
            assert_eq!(s.len(), 3);
            assert_eq!(&BRAILLE_UTF8[m as usize][..3], s.as_bytes());
        }
    }

    #[test]
    fn elides_adjacent_cup_and_duplicate_sgr_and_handles_right_edge() {
        let mut r = TerminalRenderer::new(Vec::<u8>::new(), 4, 2);
        let fg = CellFg::rgb(10, 20, 30);
        r.put_cell(2, 0, ScreenCell::braille(0x01, fg));
        r.put_cell(3, 0, ScreenCell::braille(0x08, fg));
        r.put_cell(0, 1, ScreenCell::braille(0xFF, fg));
        r.flush().unwrap();

        let out = std::str::from_utf8(r.writer_mut()).unwrap();
        assert_eq!(
            out,
            "\x1b[?2026h\x1b[1;3H\x1b[38;2;10;20;30m⠁⠈\x1b[2;1H⣿\x1b[?2026l"
        );
    }

    #[test]
    fn incremental_diff_skips_unchanged_and_clears_removed() {
        let mut r = TerminalRenderer::new(Vec::<u8>::new(), 10, 4);
        let fg = CellFg::rgb(100, 150, 200);
        r.put_cell(1, 1, ScreenCell::braille(0x01, fg));
        r.put_cell(2, 1, ScreenCell::braille(0x02, fg));
        r.flush().unwrap();
        r.writer_mut().clear();

        r.put_cell(1, 1, ScreenCell::braille(0x01, fg));
        r.flush().unwrap();
        let out = std::str::from_utf8(r.writer_mut()).unwrap();
        assert_eq!(out, "\x1b[?2026h\x1b[2;3H\x1b[39m \x1b[?2026l");
    }

    #[test]
    fn resize_emits_clear_screen_and_resets_state() {
        let mut r = TerminalRenderer::new(Vec::<u8>::new(), 10, 4);
        r.put_cell(0, 0, ScreenCell::braille(0x01, CellFg::rgb(1, 2, 3)));
        r.flush().unwrap();
        r.writer_mut().clear();

        r.resize(12, 5);
        r.put_cell(0, 0, ScreenCell::braille(0x01, CellFg::rgb(1, 2, 3)));
        r.flush().unwrap();
        let out = std::str::from_utf8(r.writer_mut()).unwrap();
        assert_eq!(
            out,
            "\x1b[?2026h\x1b[0m\x1b[2J\x1b[1;1H\x1b[38;2;1;2;3m⠁\x1b[?2026l"
        );
    }

    #[test]
    fn single_pass_render_canvas_is_byte_identical_to_draw_and_flush() {
        fastrand::seed(0xCAFE_BABE);
        let mut canvas = Canvas::default();
        canvas.resize(64, 30);
        let (cw, ch) = canvas.size();
        let mut field = Field::default();
        field.resize(cw, ch);

        let mut fast = TerminalRenderer::new(Vec::<u8>::new(), 64, 30);
        let mut staged = TerminalRenderer::new(Vec::<u8>::new(), 64, 30);

        for frame in 0..80 {
            if frame == 45 {
                canvas.resize(72, 28);
                let (nw, nh) = canvas.size();
                field.resize(nw, nh);
                fast.resize(72, 28);
                staged.resize(72, 28);
            }
            let pattern = if frame < 30 {
                Pattern::Halo
            } else if frame < 60 {
                Pattern::BlackHole
            } else {
                Pattern::Chladni
            };
            let palette = if frame % 17 == 0 {
                Palette::Ember
            } else {
                Palette::Aurora
            };
            field.step(pattern, COVERAGES[3], 1.0 / 30.0, None, &mut canvas);
            canvas.settle(1.0 / 30.0, pattern.trail_secs());

            fast.writer_mut().clear();
            staged.writer_mut().clear();

            // Interleave overlay frames to test seamless state handoff in both directions.
            if frame == 20 {
                fast.draw_canvas(&canvas, palette);
                fast.draw_notice(HELP);
                fast.flush().unwrap();

                staged.draw_canvas(&canvas, palette);
                staged.draw_notice(HELP);
                staged.flush().unwrap();
            } else if frame == 22 {
                fast.draw_canvas(&canvas, palette);
                fast.draw_menu(Menu::Palette(Palette::Aurora), pattern, palette);
                fast.flush().unwrap();

                staged.draw_canvas(&canvas, palette);
                staged.draw_menu(Menu::Palette(Palette::Aurora), pattern, palette);
                staged.flush().unwrap();
            } else {
                fast.render_canvas(&canvas, palette).unwrap();

                staged.draw_canvas(&canvas, palette);
                staged.flush().unwrap();
            }

            assert_eq!(
                fast.writer_mut(),
                staged.writer_mut(),
                "ANSI mismatch on frame {frame}"
            );
            assert_eq!(fast.last_lit_count(), staged.last_lit_count());
        }
    }
}
