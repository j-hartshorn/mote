use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    rc::Rc,
};

use clap::ValueEnum;
use mote::{
    COVERAGES, HELP, SPEEDS,
    black_hole::{self, Camera},
    canvas::Canvas,
    draw_notice,
    field::{Field, Particle, Space},
    harmonograph::HarmonographFrame,
    history::History,
    incense,
    menu::Menu,
    morph::Morph,
    name,
    palette::Palette,
    pattern::Pattern,
    renderer::TerminalRenderer,
    sound::Sound,
};
use ratatui::{
    Terminal, TerminalOptions, Viewport,
    backend::CrosstermBackend,
    buffer::{Buffer, Cell},
    crossterm::{
        execute,
        terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate},
    },
    layout::Rect,
    style::{Color, Modifier},
};

const DT: f32 = 1.0 / 30.0;
const SYNC_BEGIN: &[u8] = b"\x1b[?2026h";
const SYNC_END: &[u8] = b"\x1b[?2026l";

#[derive(Clone, Debug, PartialEq, Eq)]
struct CellSnap {
    symbol: String,
    fg: Color,
    bg: Color,
    modifier: Modifier,
}

impl Default for CellSnap {
    fn default() -> Self {
        Self {
            symbol: " ".to_owned(),
            fg: Color::Reset,
            bg: Color::Reset,
            modifier: Modifier::empty(),
        }
    }
}

impl CellSnap {
    fn from_cell(cell: &Cell) -> Self {
        Self {
            symbol: cell.symbol().to_owned(),
            fg: cell.fg,
            bg: cell.bg,
            modifier: cell.modifier,
        }
    }

    fn is_default(&self) -> bool {
        self.symbol == " "
            && self.fg == Color::Reset
            && self.bg == Color::Reset
            && self.modifier == Modifier::empty()
    }
}

struct FrameSnap {
    name: String,
    width: u16,
    height: u16,
    cells: Vec<CellSnap>,
}

impl FrameSnap {
    fn from_buffer(name: impl Into<String>, buf: &Buffer) -> Self {
        let width = buf.area.width;
        let height = buf.area.height;
        let mut cells = Vec::with_capacity(usize::from(width) * usize::from(height));
        for y in 0..height {
            for x in 0..width {
                let cell = &buf[(buf.area.x + x, buf.area.y + y)];
                cells.push(CellSnap::from_cell(cell));
            }
        }
        Self {
            name: name.into(),
            width,
            height,
            cells,
        }
    }

    fn lit_count(&self) -> usize {
        self.cells.iter().filter(|c| !c.is_default()).count()
    }

    fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut feed = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        feed(&self.width.to_le_bytes());
        feed(&self.height.to_le_bytes());
        for c in &self.cells {
            feed(c.symbol.as_bytes());
            feed(&[0xff]);
            feed(format_color(c.fg).as_bytes());
            feed(&[0xfe]);
            feed(format_color(c.bg).as_bytes());
            feed(&c.modifier.bits().to_le_bytes());
        }
        h
    }

    fn serialize(&self, out: &mut String) {
        out.push_str(&format!(
            "# frame\t{}\t{}x{}\tlit={}\thash={:016x}\n",
            self.name,
            self.width,
            self.height,
            self.lit_count(),
            self.hash()
        ));
        for y in 0..self.height {
            for x in 0..self.width {
                let c = &self.cells[usize::from(y) * usize::from(self.width) + usize::from(x)];
                if !c.is_default() {
                    out.push_str(&format!(
                        "{}\t{}\t{}\t{}\t{}\t{}\n",
                        x,
                        y,
                        escape_symbol(&c.symbol),
                        format_color(c.fg),
                        format_color(c.bg),
                        c.modifier.bits()
                    ));
                }
            }
        }
        out.push_str("# end\n");
    }
}

fn escape_symbol(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn unescape_symbol(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next().expect("dangling escape") {
                '\\' => out.push('\\'),
                't' => out.push('\t'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                other => panic!("unknown escape \\{other}"),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn format_color(c: Color) -> String {
    match c {
        Color::Reset => "reset".to_owned(),
        Color::Black => "black".to_owned(),
        Color::Red => "red".to_owned(),
        Color::Green => "green".to_owned(),
        Color::Yellow => "yellow".to_owned(),
        Color::Blue => "blue".to_owned(),
        Color::Magenta => "magenta".to_owned(),
        Color::Cyan => "cyan".to_owned(),
        Color::Gray => "gray".to_owned(),
        Color::DarkGray => "darkgray".to_owned(),
        Color::LightRed => "lightred".to_owned(),
        Color::LightGreen => "lightgreen".to_owned(),
        Color::LightYellow => "lightyellow".to_owned(),
        Color::LightBlue => "lightblue".to_owned(),
        Color::LightMagenta => "lightmagenta".to_owned(),
        Color::LightCyan => "lightcyan".to_owned(),
        Color::White => "white".to_owned(),
        Color::Rgb(r, g, b) => format!("rgb:{r},{g},{b}"),
        Color::Indexed(i) => format!("idx:{i}"),
    }
}

fn parse_color(s: &str) -> Color {
    match s {
        "reset" => Color::Reset,
        "black" => Color::Black,
        "red" => Color::Red,
        "green" => Color::Green,
        "yellow" => Color::Yellow,
        "blue" => Color::Blue,
        "magenta" => Color::Magenta,
        "cyan" => Color::Cyan,
        "gray" => Color::Gray,
        "darkgray" => Color::DarkGray,
        "lightred" => Color::LightRed,
        "lightgreen" => Color::LightGreen,
        "lightyellow" => Color::LightYellow,
        "lightblue" => Color::LightBlue,
        "lightmagenta" => Color::LightMagenta,
        "lightcyan" => Color::LightCyan,
        "white" => Color::White,
        _ if s.starts_with("rgb:") => {
            let mut parts = s["rgb:".len()..].split(',');
            let r = parts.next().unwrap().parse().unwrap();
            let g = parts.next().unwrap().parse().unwrap();
            let b = parts.next().unwrap().parse().unwrap();
            Color::Rgb(r, g, b)
        }
        _ if s.starts_with("idx:") => Color::Indexed(s["idx:".len()..].parse().unwrap()),
        other => panic!("unknown color: {other}"),
    }
}

fn parse_snapshot_file(content: &str) -> BTreeMap<String, (FrameSnap, u64)> {
    let mut map = BTreeMap::new();
    let mut lines = content.lines();
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let header: Vec<&str> = line.split('\t').collect();
        assert_eq!(header[0], "# frame", "unexpected line: {line}");
        let name = header[1].to_owned();
        let (w_str, h_str) = header[2].split_once('x').unwrap();
        let width: u16 = w_str.parse().unwrap();
        let height: u16 = h_str.parse().unwrap();
        let expected_hash = u64::from_str_radix(header[4].strip_prefix("hash=").unwrap(), 16)
            .expect("hex hash");

        let mut cells = vec![CellSnap::default(); usize::from(width) * usize::from(height)];
        for entry in lines.by_ref() {
            if entry == "# end" {
                break;
            }
            let parts: Vec<&str> = entry.split('\t').collect();
            assert_eq!(parts.len(), 6, "malformed cell line: {entry}");
            let x: u16 = parts[0].parse().unwrap();
            let y: u16 = parts[1].parse().unwrap();
            let symbol = unescape_symbol(parts[2]);
            let fg = parse_color(parts[3]);
            let bg = parse_color(parts[4]);
            let modifier = Modifier::from_bits(parts[5].parse().unwrap()).unwrap();
            cells[usize::from(y) * usize::from(width) + usize::from(x)] = CellSnap {
                symbol,
                fg,
                bg,
                modifier,
            };
        }
        let snap = FrameSnap {
            name: name.clone(),
            width,
            height,
            cells,
        };
        assert_eq!(
            snap.hash(),
            expected_hash,
            "corrupted golden file for frame {name}"
        );
        map.insert(name, (snap, expected_hash));
    }
    map
}

fn color_delta(a: Color, b: Color) -> u8 {
    match (a, b) {
        (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
            r1.abs_diff(r2).max(g1.abs_diff(g2)).max(b1.abs_diff(b2))
        }
        _ if a == b => 0,
        _ => 255,
    }
}

fn compare_frames(actual: &FrameSnap, expected: &FrameSnap) -> Result<(), (usize, u8, String)> {
    if (actual.width, actual.height) != (expected.width, expected.height) {
        return Err((
            usize::MAX,
            255,
            format!(
                "frame {} size mismatch: expected {}x{}, actual {}x{}",
                actual.name, expected.width, expected.height, actual.width, actual.height
            ),
        ));
    }
    let mut diffs = Vec::new();
    let mut max_rgb_delta = 0u8;
    for y in 0..actual.height {
        for x in 0..actual.width {
            let idx = usize::from(y) * usize::from(actual.width) + usize::from(x);
            let a = &actual.cells[idx];
            let e = &expected.cells[idx];
            if a != e {
                max_rgb_delta = max_rgb_delta
                    .max(color_delta(a.fg, e.fg))
                    .max(color_delta(a.bg, e.bg));
                if diffs.len() < 20 {
                    diffs.push(format!(
                        "  ({x},{y}): expected=({:?}, {}, {}, {:?}) actual=({:?}, {}, {}, {:?})",
                        e.symbol,
                        format_color(e.fg),
                        format_color(e.bg),
                        e.modifier,
                        a.symbol,
                        format_color(a.fg),
                        format_color(a.bg),
                        a.modifier,
                    ));
                } else {
                    diffs.push(String::new());
                }
            }
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        let shown: Vec<&str> = diffs.iter().take(20).map(String::as_str).collect();
        Err((
            diffs.len(),
            max_rgb_delta,
            format!(
                "golden frame mismatch in '{}': {} cells differ (max_rgb_delta={})\n{}",
                actual.name,
                diffs.len(),
                max_rgb_delta,
                shown.join("\n")
            ),
        ))
    }
}

fn assert_frame_matches(actual: &FrameSnap, expected: &FrameSnap) {
    if let Err((_, _, msg)) = compare_frames(actual, expected) {
        panic!("{msg}");
    }
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

fn update_golden() -> bool {
    std::env::var("MOTE_UPDATE_GOLDEN").as_deref() == Ok("1")
}

fn verify_or_update_golden(file_name: &str, frames: &[FrameSnap]) {
    let path = golden_dir().join(file_name);
    if update_golden() {
        fs::create_dir_all(golden_dir()).expect("create tests/golden");
        let mut out = String::new();
        for f in frames {
            f.serialize(&mut out);
        }
        fs::write(&path, out).expect("write golden file");
        return;
    }

    let content = fs::read_to_string(&path).unwrap_or_else(|err| {
        panic!(
            "missing golden file {} ({err}). Run with MOTE_UPDATE_GOLDEN=1 to generate.",
            path.display()
        )
    });
    let expected = parse_snapshot_file(&content);
    assert_eq!(
        expected.len(),
        frames.len(),
        "golden file {} has {} frames, test produced {}",
        file_name,
        expected.len(),
        frames.len()
    );
    for actual in frames {
        let (exp, exp_hash) = expected.get(&actual.name).unwrap_or_else(|| {
            panic!("frame '{}' missing from golden file {}", actual.name, file_name)
        });
        assert_frame_matches(actual, exp);
        assert_eq!(
            actual.hash(),
            *exp_hash,
            "hash mismatch for frame '{}'",
            actual.name
        );
    }
}

/// Minimal ANSI terminal emulator verifying that raw emitted bytes replay identically to ratatui's Buffer.
struct AnsiEmulator {
    width: u16,
    height: u16,
    cx: u16,
    cy: u16,
    fg: Color,
    bg: Color,
    modifier: Modifier,
    cells: Vec<CellSnap>,
}

impl AnsiEmulator {
    fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            cx: 0,
            cy: 0,
            fg: Color::Reset,
            bg: Color::Reset,
            modifier: Modifier::empty(),
            cells: vec![CellSnap::default(); usize::from(width) * usize::from(height)],
        }
    }

    fn feed_frame(&mut self, bytes: &[u8]) {
        assert!(
            bytes.starts_with(SYNC_BEGIN),
            "frame ANSI stream missing BeginSynchronizedUpdate"
        );
        assert!(
            bytes.ends_with(SYNC_END),
            "frame ANSI stream missing EndSynchronizedUpdate"
        );
        let text = std::str::from_utf8(bytes).expect("ANSI output must be valid UTF-8");
        let mut iter = text.chars().peekable();
        while let Some(ch) = iter.next() {
            if ch == '\x1b' {
                if iter.peek() == Some(&'[') {
                    iter.next();
                    let mut seq = String::new();
                    let mut final_ch = '\0';
                    for c in iter.by_ref() {
                        if ('@'..='~').contains(&c) {
                            final_ch = c;
                            break;
                        }
                        seq.push(c);
                    }
                    self.handle_csi(&seq, final_ch);
                }
            } else if ch == '\r' {
                self.cx = 0;
            } else if ch == '\n' {
                self.cy = (self.cy + 1).min(self.height.saturating_sub(1));
            } else {
                if self.cx < self.width && self.cy < self.height {
                    let idx = usize::from(self.cy) * usize::from(self.width) + usize::from(self.cx);
                    self.cells[idx] = CellSnap {
                        symbol: ch.to_string(),
                        fg: self.fg,
                        bg: self.bg,
                        modifier: self.modifier,
                    };
                }
                self.cx = self.cx.saturating_add(1);
            }
        }
    }

    fn handle_csi(&mut self, params: &str, final_ch: char) {
        match final_ch {
            'H' | 'f' => {
                let mut parts = params.split(';');
                let row: u16 = parts
                    .next()
                    .filter(|s| !s.is_empty())
                    .map_or(1, |s| s.parse().unwrap());
                let col: u16 = parts
                    .next()
                    .filter(|s| !s.is_empty())
                    .map_or(1, |s| s.parse().unwrap());
                self.cy = row.saturating_sub(1);
                self.cx = col.saturating_sub(1);
            }
            'm' => {
                let nums: Vec<u16> = if params.is_empty() {
                    vec![0]
                } else {
                    params
                        .split(';')
                        .map(|p| if p.is_empty() { 0 } else { p.parse().unwrap() })
                        .collect()
                };
                let mut i = 0;
                while i < nums.len() {
                    match nums[i] {
                        0 => {
                            self.fg = Color::Reset;
                            self.bg = Color::Reset;
                            self.modifier = Modifier::empty();
                        }
                        1 => self.modifier |= Modifier::BOLD,
                        2 => self.modifier |= Modifier::DIM,
                        3 => self.modifier |= Modifier::ITALIC,
                        4 => self.modifier |= Modifier::UNDERLINED,
                        5 => self.modifier |= Modifier::SLOW_BLINK,
                        6 => self.modifier |= Modifier::RAPID_BLINK,
                        7 => self.modifier |= Modifier::REVERSED,
                        8 => self.modifier |= Modifier::HIDDEN,
                        9 => self.modifier |= Modifier::CROSSED_OUT,
                        22 => self.modifier.remove(Modifier::BOLD | Modifier::DIM),
                        23 => self.modifier.remove(Modifier::ITALIC),
                        24 => self.modifier.remove(Modifier::UNDERLINED),
                        25 => self
                            .modifier
                            .remove(Modifier::SLOW_BLINK | Modifier::RAPID_BLINK),
                        27 => self.modifier.remove(Modifier::REVERSED),
                        28 => self.modifier.remove(Modifier::HIDDEN),
                        29 => self.modifier.remove(Modifier::CROSSED_OUT),
                        30 => self.fg = Color::Black,
                        31 => self.fg = Color::Red,
                        32 => self.fg = Color::Green,
                        33 => self.fg = Color::Yellow,
                        34 => self.fg = Color::Blue,
                        35 => self.fg = Color::Magenta,
                        36 => self.fg = Color::Cyan,
                        37 => self.fg = Color::Gray,
                        38 => {
                            if i + 1 < nums.len() && nums[i + 1] == 2 && i + 4 < nums.len() {
                                self.fg = Color::Rgb(
                                    nums[i + 2] as u8,
                                    nums[i + 3] as u8,
                                    nums[i + 4] as u8,
                                );
                                i += 4;
                            } else if i + 2 < nums.len() && nums[i + 1] == 5 {
                                self.fg = indexed_to_color(nums[i + 2] as u8);
                                i += 2;
                            }
                        }
                        39 => self.fg = Color::Reset,
                        40 => self.bg = Color::Black,
                        41 => self.bg = Color::Red,
                        42 => self.bg = Color::Green,
                        43 => self.bg = Color::Yellow,
                        44 => self.bg = Color::Blue,
                        45 => self.bg = Color::Magenta,
                        46 => self.bg = Color::Cyan,
                        47 => self.bg = Color::Gray,
                        48 => {
                            if i + 1 < nums.len() && nums[i + 1] == 2 && i + 4 < nums.len() {
                                self.bg = Color::Rgb(
                                    nums[i + 2] as u8,
                                    nums[i + 3] as u8,
                                    nums[i + 4] as u8,
                                );
                                i += 4;
                            } else if i + 2 < nums.len() && nums[i + 1] == 5 {
                                self.bg = indexed_to_color(nums[i + 2] as u8);
                                i += 2;
                            }
                        }
                        49 => self.bg = Color::Reset,
                        58 => {
                            // Underline colour (ignored for fg/bg cell equality)
                            if i + 1 < nums.len() && nums[i + 1] == 2 && i + 4 < nums.len() {
                                i += 4;
                            } else if i + 2 < nums.len() && nums[i + 1] == 5 {
                                i += 2;
                            }
                        }
                        59 => {} // Reset underline colour
                        90 => self.fg = Color::DarkGray,
                        91 => self.fg = Color::LightRed,
                        92 => self.fg = Color::LightGreen,
                        93 => self.fg = Color::LightYellow,
                        94 => self.fg = Color::LightBlue,
                        95 => self.fg = Color::LightMagenta,
                        96 => self.fg = Color::LightCyan,
                        97 => self.fg = Color::White,
                        100 => self.bg = Color::DarkGray,
                        101 => self.bg = Color::LightRed,
                        102 => self.bg = Color::LightGreen,
                        103 => self.bg = Color::LightYellow,
                        104 => self.bg = Color::LightBlue,
                        105 => self.bg = Color::LightMagenta,
                        106 => self.bg = Color::LightCyan,
                        107 => self.bg = Color::White,
                        other => panic!("unhandled SGR code {other} in '{params}'"),
                    }
                    i += 1;
                }
            }
            'J' => {
                if params == "2" {
                    self.cells.fill(CellSnap::default());
                }
            }
            'h' | 'l' => {} // private modes (sync update, cursor visibility)
            other => panic!("unhandled CSI sequence '\\x1b[{params}{other}'"),
        }
    }

    fn snapshot(&self, name: impl Into<String>) -> FrameSnap {
        FrameSnap {
            name: name.into(),
            width: self.width,
            height: self.height,
            cells: self.cells.clone(),
        }
    }
}

#[derive(Clone, Default)]
struct SharedSink(Rc<RefCell<Vec<u8>>>);

impl Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn indexed_to_color(idx: u8) -> Color {
    match idx {
        0 => Color::Black,
        1 => Color::Red,
        2 => Color::Green,
        3 => Color::Yellow,
        4 => Color::Blue,
        5 => Color::Magenta,
        6 => Color::Cyan,
        7 => Color::Gray,
        8 => Color::DarkGray,
        9 => Color::LightRed,
        10 => Color::LightGreen,
        11 => Color::LightYellow,
        12 => Color::LightBlue,
        13 => Color::LightMagenta,
        14 => Color::LightCyan,
        15 => Color::White,
        other => Color::Indexed(other),
    }
}

struct TestRig {
    field: Field,
    canvas: Canvas,
    terminal: Terminal<CrosstermBackend<SharedSink>>,
    sink: SharedSink,
    emulator: AnsiEmulator,
}

impl TestRig {
    fn new(width: u16, height: u16, seed: u64) -> Self {
        fastrand::seed(seed);
        let area = Rect::new(0, 0, width, height);
        let mut canvas = Canvas::default();
        canvas.resize(width, height);
        let (cw, ch) = canvas.size();
        let mut field = Field::default();
        field.resize(cw, ch);
        let sink = SharedSink::default();
        let backend = CrosstermBackend::new(sink.clone());
        let terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(area),
            },
        )
        .unwrap();
        Self {
            field,
            canvas,
            terminal,
            sink,
            emulator: AnsiEmulator::new(width, height),
        }
    }

    fn resize(&mut self, width: u16, height: u16) {
        let area = Rect::new(0, 0, width, height);
        self.canvas.resize(width, height);
        let (cw, ch) = self.canvas.size();
        self.field.resize(cw, ch);
        let sink = SharedSink::default();
        let backend = CrosstermBackend::new(sink.clone());
        self.terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(area),
            },
        )
        .unwrap();
        self.sink = sink;
        self.emulator = AnsiEmulator::new(width, height);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_and_render(
        &mut self,
        pattern: Pattern,
        palette: Palette,
        coverage: f32,
        speed: f32,
        dt: f32,
        sound: Option<Sound>,
        notice: Option<&str>,
        menu: Option<Menu>,
        verify_ansi: bool,
        snap_name: &str,
    ) -> FrameSnap {
        self.field
            .step(pattern, coverage, dt * speed, sound, &mut self.canvas);
        self.canvas.settle(dt, pattern.trail_secs());
        self.render_only(pattern, palette, notice, menu, verify_ansi, snap_name)
    }

    fn render_only(
        &mut self,
        pattern: Pattern,
        palette: Palette,
        notice: Option<&str>,
        menu: Option<Menu>,
        verify_ansi: bool,
        snap_name: &str,
    ) -> FrameSnap {
        let canvas = &self.canvas;
        let mut buffer_snap = None;

        execute!(self.sink, BeginSynchronizedUpdate).unwrap();
        self.terminal
            .draw(|frame| {
                canvas.draw(palette, frame.area(), frame.buffer_mut());
                if let Some(text) = notice {
                    draw_notice(text, frame);
                }
                if let Some(m) = menu {
                    m.draw(pattern, palette, frame);
                }
                buffer_snap = Some(FrameSnap::from_buffer(snap_name, frame.buffer_mut()));
            })
            .unwrap();
        execute!(self.sink, EndSynchronizedUpdate).unwrap();

        let snap = buffer_snap.unwrap();
        let mut writer = self.sink.0.borrow_mut();
        if verify_ansi {
            self.emulator.feed_frame(writer.as_slice());
            let replayed = self.emulator.snapshot(format!("{snap_name} (ansi-replay)"));
            assert_frame_matches(&replayed, &snap);
        }
        writer.clear();
        snap
    }
}

#[test]
fn enum_variants_order_and_metadata_invariants() {
    let pattern_names: Vec<String> = Pattern::value_variants().iter().map(|p| name(*p)).collect();
    assert_eq!(
        pattern_names,
        vec![
            "flow",
            "drift",
            "orbit",
            "waves",
            "rain",
            "fireflies",
            "ripples",
            "helix",
            "borealis",
            "breathe",
            "lanterns",
            "waterfall",
            "halo",
            "ridges",
            "reeds",
            "eddies",
            "river",
            "chladni",
            "black-hole",
            "black-hole-orbit",
            "mandala",
            "harmonograph",
            "incense",
            "lorenz",
        ]
    );

    let palette_names: Vec<String> = Palette::value_variants().iter().map(|p| name(*p)).collect();
    assert_eq!(
        palette_names,
        vec![
            "aurora", "ocean", "dusk", "ember", "forest", "sakura", "sand", "moon", "garnet",
            "nebula", "patina", "rainbow", "peacock", "reef", "vapour",
        ]
    );

    assert_eq!(SPEEDS, [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]);
    assert_eq!(COVERAGES, [0.003, 0.006, 0.012, 0.02, 0.035]);
}

#[test]
fn all_24_patterns_golden() {
    let mut frames = Vec::new();
    for (idx, &pattern) in Pattern::value_variants().iter().enumerate() {
        let mut rig = TestRig::new(60, 24, 0x5EED_0100 + idx as u64);
        for step in 1..=90 {
            let verify_ansi = step >= 88 || step == 30;
            if step == 30 || step == 90 {
                let snap = rig.step_and_render(
                    pattern,
                    Palette::Aurora,
                    COVERAGES[2],
                    SPEEDS[3],
                    DT,
                    None,
                    None,
                    None,
                    verify_ansi,
                    &format!("pattern/{}/f{}", name(pattern), step),
                );
                assert!(
                    snap.lit_count() > 0,
                    "pattern {} drew 0 cells at frame {}",
                    name(pattern),
                    step
                );
                frames.push(snap);
            } else if verify_ansi {
                // Keep incremental Terminal buffer & emulator synchronized on frames 88-89.
                rig.step_and_render(
                    pattern,
                    Palette::Aurora,
                    COVERAGES[2],
                    SPEEDS[3],
                    DT,
                    None,
                    None,
                    None,
                    true,
                    "intermediate",
                );
            } else {
                rig.field
                    .step(pattern, COVERAGES[2], DT * SPEEDS[3], None, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
                // Sync terminal/emulator at frame 29 so frame 30 diff starts cleanly.
                if step == 29 || step == 87 {
                    rig.render_only(pattern, Palette::Aurora, None, None, true, "sync");
                }
            }
        }
    }
    verify_or_update_golden("all_patterns.snap", &frames);
}

#[test]
fn all_15_palettes_golden() {
    // 1. Exhaustive quantized grid (33 tone steps x 21 glow steps) + boundary clamping for all 15 palettes.
    let mut palette_lines = String::new();
    for &palette in Palette::value_variants() {
        let swatch = palette.swatch();
        let swatch_str: Vec<String> = swatch.iter().map(|c| format_color(*c)).collect();
        palette_lines.push_str(&format!(
            "swatch\t{}\t{}\n",
            name(palette),
            swatch_str.join(" ")
        ));
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for g_step in 0..=20 {
            let glow = g_step as f32 / 20.0;
            for t_step in 0..=32 {
                let tone = t_step as f32 / 32.0;
                let Color::Rgb(r, g, b) = palette.colour(tone, glow) else {
                    panic!("palette colour must return Rgb");
                };
                for byte in [r, g, b] {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        // Check clamping at out-of-bounds tone/glow.
        assert_eq!(palette.colour(-0.5, 0.5), palette.colour(0.0, 0.5));
        assert_eq!(palette.colour(1.5, 0.5), palette.colour(1.0, 0.5));
        assert_eq!(palette.colour(0.5, -0.5), palette.colour(0.5, 0.0));
        assert_eq!(palette.colour(0.5, 1.5), palette.colour(0.5, 1.0));
        palette_lines.push_str(&format!("lut\t{}\t{:016x}\n", name(palette), h));
    }

    let lut_path = golden_dir().join("palettes_lut.snap");
    if update_golden() {
        fs::create_dir_all(golden_dir()).unwrap();
        fs::write(&lut_path, &palette_lines).unwrap();
    } else {
        let expected = fs::read_to_string(&lut_path).unwrap_or_else(|e| {
            panic!("missing {}: {e}", lut_path.display());
        });
        assert_eq!(palette_lines, expected, "palette LUT/swatch golden mismatch");
    }

    // 2. Render the same settled multi-tone Canvas across all 15 palettes and verify Buffer + ANSI.
    let mut rig = TestRig::new(40, 16, 0x5EED_0200);
    for _ in 0..45 {
        rig.field.step(
            Pattern::Flow,
            COVERAGES[3],
            DT,
            None,
            &mut rig.canvas,
        );
        rig.canvas.settle(DT, Pattern::Flow.trail_secs());
    }
    let mut frames = Vec::new();
    for &palette in Palette::value_variants() {
        let snap = rig.render_only(
            Pattern::Flow,
            palette,
            None,
            None,
            true,
            &format!("palette/{}", name(palette)),
        );
        assert!(snap.lit_count() > 0);
        frames.push(snap);
    }
    verify_or_update_golden("all_palettes.snap", &frames);
}

#[test]
fn morph_transitions_and_pattern_switching_golden() {
    let mut rig = TestRig::new(60, 24, 0x5EED_0300);
    let mut frames = Vec::new();

    // Switch through Morph & physics patterns with persistent particles and evolving audio.
    let sequence = [
        (Pattern::Flow, 30),
        (Pattern::Eddies, 30),
        (Pattern::River, 30),
        (Pattern::Chladni, 30),
        (Pattern::Mandala, 30),
        (Pattern::Harmonograph, 30),
        (Pattern::BlackHole, 30),
        (Pattern::Incense, 30),
    ];

    let mut total_step = 0usize;
    for (stage_idx, &(pattern, steps)) in sequence.iter().enumerate() {
        // Test mid-run resize between Chladni and Mandala to verify proportional particle scaling.
        if stage_idx == 4 {
            rig.resize(72, 28);
        }
        for s in 1..=steps {
            total_step += 1;
            let t = total_step as f32 * DT;
            let sound = Some(Sound::idle(t * 3.0));
            if s == steps {
                let snap = rig.step_and_render(
                    pattern,
                    Palette::Rainbow,
                    COVERAGES[2],
                    SPEEDS[3],
                    DT,
                    sound,
                    None,
                    None,
                    true,
                    &format!("switch/{}/{}", stage_idx, name(pattern)),
                );
                assert!(snap.lit_count() > 0);
                frames.push(snap);
            } else {
                rig.field.step(pattern, COVERAGES[2], DT, sound, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
                if s + 1 == steps {
                    rig.render_only(pattern, Palette::Rainbow, None, None, true, "sync");
                }
            }
        }
    }

    verify_or_update_golden("morph_and_switching.snap", &frames);
}

#[test]
fn swell_and_audio_reactivity_golden() {
    let mut frames = Vec::new();

    // Non-draws_sound pattern (Flow): verifies Swell thinning + twinkle + recovery.
    {
        let mut rig = TestRig::new(60, 24, 0x5EED_0400);
        // Phase 1: Loud (45 frames)
        for i in 1..=45 {
            let s = Sound::idle(i as f32 * DT * 4.0);
            if i == 44 {
                rig.step_and_render(Pattern::Flow, Palette::Ocean, COVERAGES[3], 1.0, DT, Some(s), None, None, true, "sync");
            } else if i == 45 {
                frames.push(rig.step_and_render(Pattern::Flow, Palette::Ocean, COVERAGES[3], 1.0, DT, Some(s), None, None, true, "swell/flow-loud"));
            } else {
                rig.field.step(Pattern::Flow, COVERAGES[3], DT, Some(s), &mut rig.canvas);
                rig.canvas.settle(DT, Pattern::Flow.trail_secs());
            }
        }
        // Phase 2: Quiet dip (120 frames, scaled to 0.15)
        for i in 46..=165 {
            let base = Sound::idle(i as f32 * DT * 4.0);
            let s = Sound {
                levels: base.levels.scaled(0.3),
                loudness: base.loudness.scaled(0.15),
            };
            if i == 164 {
                rig.step_and_render(Pattern::Flow, Palette::Ocean, COVERAGES[3], 1.0, DT, Some(s), None, None, true, "sync");
            } else if i == 165 {
                frames.push(rig.step_and_render(Pattern::Flow, Palette::Ocean, COVERAGES[3], 1.0, DT, Some(s), None, None, true, "swell/flow-quiet"));
            } else {
                rig.field.step(Pattern::Flow, COVERAGES[3], DT, Some(s), &mut rig.canvas);
                rig.canvas.settle(DT, Pattern::Flow.trail_secs());
            }
        }
        // Phase 3: Sound turned off (None -> Swell refills to 1.0)
        for i in 166..=225 {
            if i == 224 {
                rig.step_and_render(Pattern::Flow, Palette::Ocean, COVERAGES[3], 1.0, DT, None, None, None, true, "sync");
            } else if i == 225 {
                frames.push(rig.step_and_render(Pattern::Flow, Palette::Ocean, COVERAGES[3], 1.0, DT, None, None, None, true, "swell/flow-off-refill"));
            } else {
                rig.field.step(Pattern::Flow, COVERAGES[3], DT, None, &mut rig.canvas);
                rig.canvas.settle(DT, Pattern::Flow.trail_secs());
            }
        }
    }

    // draws_sound patterns with active Sound (History multi-delay + loudness colouring).
    for (idx, &pattern) in [
        Pattern::Waterfall,
        Pattern::Halo,
        Pattern::Ridges,
        Pattern::Reeds,
        Pattern::BlackHole,
        Pattern::Incense,
    ]
    .iter()
    .enumerate()
    {
        let mut rig = TestRig::new(60, 24, 0x5EED_0450 + idx as u64);
        for i in 1..=90 {
            let sound = Some(Sound::idle(i as f32 * DT * 5.0));
            if i == 89 {
                rig.step_and_render(pattern, Palette::Ember, COVERAGES[2], 1.0, DT, sound, None, None, true, "sync");
            } else if i == 90 {
                let snap = rig.step_and_render(
                    pattern,
                    Palette::Ember,
                    COVERAGES[2],
                    1.0,
                    DT,
                    sound,
                    None,
                    None,
                    true,
                    &format!("sound/{}", name(pattern)),
                );
                assert!(snap.lit_count() > 0);
                frames.push(snap);
            } else {
                rig.field.step(pattern, COVERAGES[2], DT, sound, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
            }
        }
    }

    verify_or_update_golden("swell_and_audio.snap", &frames);
}

#[test]
fn tall_canvas_black_hole_and_speed_scaling_golden() {
    let mut frames = Vec::new();

    // Tall aspect ratio (36x50 cells = 72x200 dots) exercises the resting camera's lean.
    let mut tall = TestRig::new(36, 50, 0x5EED_0500);
    for i in 1..=75 {
        if i == 74 {
            tall.step_and_render(Pattern::BlackHole, Palette::Ember, COVERAGES[2], SPEEDS[3], DT, None, None, None, true, "sync");
        } else if i == 75 {
            let snap = tall.step_and_render(
                Pattern::BlackHole,
                Palette::Ember,
                COVERAGES[2],
                SPEEDS[3],
                DT,
                None,
                None,
                None,
                true,
                "tall/black-hole-36x50",
            );
            assert!(snap.lit_count() > 0);
            frames.push(snap);
        } else {
            tall.field.step(Pattern::BlackHole, COVERAGES[2], DT * SPEEDS[3], None, &mut tall.canvas);
            tall.canvas.settle(DT, Pattern::BlackHole.trail_secs());
        }
    }

    // Non-unit speed (SPEEDS[6] = 3.0) verifies field.step gets dt * speed while canvas.settle gets unscaled dt.
    let mut fast = TestRig::new(60, 24, 0x5EED_0501);
    for i in 1..=60 {
        if i == 59 {
            fast.step_and_render(Pattern::Rain, Palette::Forest, COVERAGES[3], SPEEDS[6], DT, None, None, None, true, "sync");
        } else if i == 60 {
            let snap = fast.step_and_render(
                Pattern::Rain,
                Palette::Forest,
                COVERAGES[3],
                SPEEDS[6],
                DT,
                None,
                None,
                None,
                true,
                "speed/rain-3x",
            );
            assert!(snap.lit_count() > 0);
            frames.push(snap);
        } else {
            fast.field.step(Pattern::Rain, COVERAGES[3], DT * SPEEDS[6], None, &mut fast.canvas);
            fast.canvas.settle(DT, Pattern::Rain.trail_secs());
        }
    }

    verify_or_update_golden("tall_and_speed.snap", &frames);
}

#[test]
fn menu_and_notice_overlays_golden() {
    let mut frames = Vec::new();
    let mut rig = TestRig::new(64, 30, 0x5EED_0600);

    for _ in 0..60 {
        rig.field.step(Pattern::BlackHole, COVERAGES[2], DT, None, &mut rig.canvas);
        rig.canvas.settle(DT, Pattern::BlackHole.trail_secs());
    }

    // Frame 1: clean canvas
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        None,
        None,
        true,
        "overlay/base-canvas",
    ));

    // Frame 2: HELP notice overlay in bottom-left
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        Some(HELP),
        None,
        true,
        "overlay/notice-help",
    ));

    // Frame 3: summary notice overlay
    let summary = "black-hole\nember\nspeed 4\ndensity 3\nsound off\npaused";
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        Some(summary),
        None,
        true,
        "overlay/notice-summary",
    ));

    // Frame 4: Menu::Pattern open over canvas (while paused — same canvas, menu rendered on top)
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        None,
        Some(Menu::Pattern(Pattern::Flow)),
        true,
        "overlay/menu-pattern",
    ));

    // Frame 5: Menu::Palette open over canvas (exercises all 15 swatch lines + highlight colour)
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Vapour,
        None,
        Some(Menu::Palette(Palette::Aurora)),
        true,
        "overlay/menu-palette",
    ));

    // Frame 6: Menu closed again — verifies incremental ANSI diff restores exact underlying canvas cells!
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Vapour,
        None,
        None,
        true,
        "overlay/restored-after-menu",
    ));

    verify_or_update_golden("overlays.snap", &frames);
}

#[test]
fn large_terminal_sizes_golden() {
    let mut frames = Vec::new();
    let cases = [
        (Pattern::Flow, Palette::Aurora, 120u16, 40u16, 0x5EED_0701),
        (Pattern::Chladni, Palette::Vapour, 120, 40, 0x5EED_0702),
        (Pattern::BlackHole, Palette::Ember, 120, 40, 0x5EED_0703),
        (Pattern::Mandala, Palette::Peacock, 120, 40, 0x5EED_0704),
        (Pattern::Incense, Palette::Moon, 120, 40, 0x5EED_0705),
        (Pattern::Halo, Palette::Dusk, 120, 40, 0x5EED_0706),
        (Pattern::BlackHole, Palette::Ember, 200, 60, 0x5EED_0707),
        (Pattern::Chladni, Palette::Vapour, 200, 60, 0x5EED_0708),
    ];

    for (pattern, palette, w, h, seed) in cases {
        let mut rig = TestRig::new(w, h, seed);
        for i in 1..=60 {
            if i == 59 {
                rig.step_and_render(pattern, palette, COVERAGES[2], 1.0, DT, None, None, None, true, "sync");
            } else if i == 60 {
                let snap = rig.step_and_render(
                    pattern,
                    palette,
                    COVERAGES[2],
                    1.0,
                    DT,
                    None,
                    None,
                    None,
                    true,
                    &format!("large/{}/{}x{}", name(pattern), w, h),
                );
                assert!(snap.lit_count() > 0);
                frames.push(snap);
            } else {
                rig.field.step(pattern, COVERAGES[2], DT, None, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
            }
        }
    }

    verify_or_update_golden("large_sizes.snap", &frames);
}

#[test]
fn component_math_golden() {
    // Direct component checks for Morph, black_hole, incense, and Canvas braille quantization.
    let space = Space {
        width: 240.0,
        height: 160.0,
        time: 12.5,
        clock: 0.0,
    };
    let mut history = History::default();
    for i in 0..80 {
        history.record(0.05, Sound::idle(i as f32 * 0.15).levels);
    }
    let mut morph = Morph::default();
    for i in 0..120 {
        morph.follow(DT, &Sound::idle(i as f32 * DT * 2.0).loudness);
    }

    let mut actual = Vec::<(String, f32)>::new();

    // Morph sample points
    for &(x, y) in &[(15.0, 20.0), (120.0, 80.0), (210.5, 140.25)] {
        let (ex, ey) = morph.eddies(x, y, space);
        let (mx, my) = morph.meander(x, y, space);
        let (cx, cy) = morph.to_still_line(x, y, space);
        let (rx, ry) = morph.to_still_rosette(x, y, space);
        actual.push((format!("morph.eddies({x},{y}).x"), ex));
        actual.push((format!("morph.eddies({x},{y}).y"), ey));
        actual.push((format!("morph.meander({x},{y}).x"), mx));
        actual.push((format!("morph.meander({x},{y}).y"), my));
        actual.push((format!("morph.chladni({x},{y}).x"), cx));
        actual.push((format!("morph.chladni({x},{y}).y"), cy));
        actual.push((format!("morph.rosette({x},{y}).x"), rx));
        actual.push((format!("morph.rosette({x},{y}).y"), ry));
    }
    let harmonograph = HarmonographFrame::new(space, &morph);
    for &phase in &[0.0, 1.25, 3.75] {
        let (hx, hy) = harmonograph.place(phase);
        actual.push((format!("harmonograph({phase}).x"), hx));
        actual.push((format!("harmonograph({phase}).y"), hy));
    }

    // BlackHole & Incense across seeded particles covering stars/falling/looped/disk & stick/plume/return
    let camera = Camera::resting(space);
    fastrand::seed(0xC0DE_0001);
    for i in 0..16 {
        let p = Particle::spawn(space);
        let (bx, by) = black_hole::place(&p, space, camera);
        let bl = black_hole::light(&p, space, camera, &history);
        let (ix, iy) = incense::place(&p, space);
        let il = incense::light(&p, space, &history);
        actual.push((format!("bh[{i}].x"), bx));
        actual.push((format!("bh[{i}].y"), by));
        actual.push((format!("bh[{i}].light"), bl));
        actual.push((format!("incense[{i}].x"), ix));
        actual.push((format!("incense[{i}].y"), iy));
        actual.push((format!("incense[{i}].light"), il));
    }

    let path = golden_dir().join("components.snap");
    if update_golden() {
        fs::create_dir_all(golden_dir()).unwrap();
        let mut out = String::new();
        for (k, v) in &actual {
            out.push_str(&format!("{k}\t{v:.6}\n"));
        }
        fs::write(&path, out).unwrap();
    } else {
        let content = fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("missing {}: {e}", path.display());
        });
        let expected: Vec<(&str, f32)> = content
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| {
                let (k, v) = l.split_once('\t').unwrap();
                (k, v.parse::<f32>().unwrap())
            })
            .collect();
        assert_eq!(actual.len(), expected.len());
        for ((ak, av), (ek, ev)) in actual.iter().zip(expected.iter()) {
            assert_eq!(ak, ek);
            assert!(
                (av - ev).abs() <= 1e-4,
                "component golden mismatch for {ak}: expected={ev:.6} actual={av:.6} diff={}",
                (av - ev).abs()
            );
        }
    }

    // Canvas exact braille 8-dot mask + quantization + OOB pre-wrap check.
    let mut canvas = Canvas::default();
    canvas.resize(4, 2);
    // Deposit all 8 dots of cell (0,0) and single dots in (1,0), (2,0), (3,0)
    for dy in 0..4 {
        for dx in 0..2 {
            canvas.deposit(dx as f32, dy as f32, 1.0, 0.5);
        }
    }
    canvas.deposit(2.0, 0.0, 0.4, 0.25); // cell (1,0) top-left -> ⠁
    canvas.deposit(5.0, 3.0, 0.8, 0.75); // cell (2,0) bottom-right -> ⢀
    canvas.deposit(-1.0, 0.0, 1.0, 1.0); // OOB ignored
    canvas.deposit(8.0, 0.0, 1.0, 1.0); // OOB ignored
    canvas.settle(1.0, 1.0);

    let area = Rect::new(0, 0, 4, 2);
    let mut buf = Buffer::empty(area);
    canvas.draw(Palette::Moon, area, &mut buf);
    assert_eq!(buf[(0, 0)].symbol(), "⣿");
    assert_eq!(buf[(1, 0)].symbol(), "⠁");
    assert_eq!(buf[(2, 0)].symbol(), "⢀");
    assert_eq!(buf[(3, 0)].symbol(), " ");
}

#[test]
fn harness_catches_subtle_visual_regressions() {
    let mut rig = TestRig::new(20, 10, 0x5EED_0999);
    for _ in 0..20 {
        rig.field
            .step(Pattern::Flow, COVERAGES[3], DT, None, &mut rig.canvas);
        rig.canvas.settle(DT, Pattern::Flow.trail_secs());
    }
    let baseline = rig.render_only(Pattern::Flow, Palette::Aurora, None, None, true, "base");
    let lit_idx = baseline
        .cells
        .iter()
        .position(|c| matches!(c.fg, Color::Rgb(_, _, _)) && c.symbol != " ")
        .expect("at least one lit RGB braille cell");

    // 1. Single RGB channel off by 1
    let mut rgb_off = FrameSnap {
        name: "rgb_off".to_owned(),
        width: baseline.width,
        height: baseline.height,
        cells: baseline.cells.clone(),
    };
    if let Color::Rgb(r, g, b) = rgb_off.cells[lit_idx].fg {
        rgb_off.cells[lit_idx].fg = Color::Rgb(r.saturating_add(1), g, b);
    }
    let (count, delta, _) = compare_frames(&rgb_off, &baseline).unwrap_err();
    assert_eq!((count, delta), (1, 1));
    assert_ne!(rgb_off.hash(), baseline.hash());

    // 2. Single braille dot flipped
    let mut char_off = FrameSnap {
        name: "char_off".to_owned(),
        width: baseline.width,
        height: baseline.height,
        cells: baseline.cells.clone(),
    };
    let orig_ch = char_off.cells[lit_idx].symbol.chars().next().unwrap() as u32;
    let flipped = char::from_u32(orig_ch ^ 0x01).unwrap();
    char_off.cells[lit_idx].symbol = flipped.to_string();
    let (count, _, _) = compare_frames(&char_off, &baseline).unwrap_err();
    assert_eq!(count, 1);

    // 3. Modifier / bg regression
    let mut mod_off = FrameSnap {
        name: "mod_off".to_owned(),
        width: baseline.width,
        height: baseline.height,
        cells: baseline.cells.clone(),
    };
    mod_off.cells[lit_idx].modifier |= Modifier::BOLD;
    let (count, _, _) = compare_frames(&mod_off, &baseline).unwrap_err();
    assert_eq!(count, 1);

    // 4. ANSI stream tampering caught by emulator replay
    let mut emu = AnsiEmulator::new(20, 10);
    let fake_stream = b"\x1b[?2026h\x1b[1;1H\x1b[38;2;1;2;3m\xe2\xa0\x81\x1b[?2026l";
    emu.feed_frame(fake_stream);
    assert!(compare_frames(&emu.snapshot("tampered"), &baseline).is_err());
}

struct RendererTestRig {
    field: Field,
    canvas: Canvas,
    renderer: TerminalRenderer<SharedSink>,
    sink: SharedSink,
    emulator: AnsiEmulator,
}

impl RendererTestRig {
    fn new(width: u16, height: u16, seed: u64) -> Self {
        fastrand::seed(seed);
        let mut canvas = Canvas::default();
        canvas.resize(width, height);
        let (cw, ch) = canvas.size();
        let mut field = Field::default();
        field.resize(cw, ch);
        let sink = SharedSink::default();
        let renderer = TerminalRenderer::new(sink.clone(), width, height);
        Self {
            field,
            canvas,
            renderer,
            sink,
            emulator: AnsiEmulator::new(width, height),
        }
    }

    fn resize(&mut self, width: u16, height: u16) {
        self.canvas.resize(width, height);
        let (cw, ch) = self.canvas.size();
        self.field.resize(cw, ch);
        self.renderer.resize(width, height);
        self.emulator = AnsiEmulator::new(width, height);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_and_render(
        &mut self,
        pattern: Pattern,
        palette: Palette,
        coverage: f32,
        speed: f32,
        dt: f32,
        sound: Option<Sound>,
        notice: Option<&str>,
        menu: Option<Menu>,
        snap_name: &str,
    ) -> FrameSnap {
        self.field
            .step(pattern, coverage, dt * speed, sound, &mut self.canvas);
        self.canvas.settle(dt, pattern.trail_secs());
        self.render_only(pattern, palette, notice, menu, snap_name)
    }

    fn render_only(
        &mut self,
        pattern: Pattern,
        palette: Palette,
        notice: Option<&str>,
        menu: Option<Menu>,
        snap_name: &str,
    ) -> FrameSnap {
        self.renderer.draw_canvas(&self.canvas, palette);
        if let Some(text) = notice {
            self.renderer.draw_notice(text);
        }
        if let Some(m) = menu {
            self.renderer.draw_menu(m, pattern, palette);
        }
        self.renderer.flush().unwrap();

        let mut writer = self.sink.0.borrow_mut();
        self.emulator.feed_frame(writer.as_slice());
        writer.clear();
        self.emulator.snapshot(snap_name)
    }
}

#[test]
fn terminal_renderer_all_24_patterns_golden() {
    let mut frames = Vec::new();
    for (idx, &pattern) in Pattern::value_variants().iter().enumerate() {
        let mut rig = RendererTestRig::new(60, 24, 0x5EED_0100 + idx as u64);
        for step in 1..=90 {
            if step == 30 || step == 90 {
                let snap = rig.step_and_render(
                    pattern,
                    Palette::Aurora,
                    COVERAGES[2],
                    SPEEDS[3],
                    DT,
                    None,
                    None,
                    None,
                    &format!("pattern/{}/f{}", name(pattern), step),
                );
                assert!(snap.lit_count() > 0);
                frames.push(snap);
            } else if step >= 88 {
                // Exercise incremental multi-frame ANSI diffing on frames 88-89.
                rig.step_and_render(
                    pattern,
                    Palette::Aurora,
                    COVERAGES[2],
                    SPEEDS[3],
                    DT,
                    None,
                    None,
                    None,
                    "intermediate",
                );
            } else {
                rig.field
                    .step(pattern, COVERAGES[2], DT * SPEEDS[3], None, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
                if step == 29 || step == 87 {
                    rig.render_only(pattern, Palette::Aurora, None, None, "sync");
                }
            }
        }
    }
    verify_or_update_golden("all_patterns.snap", &frames);
}

#[test]
fn terminal_renderer_all_15_palettes_golden() {
    let mut rig = RendererTestRig::new(40, 16, 0x5EED_0200);
    for _ in 0..45 {
        rig.field
            .step(Pattern::Flow, COVERAGES[3], DT, None, &mut rig.canvas);
        rig.canvas.settle(DT, Pattern::Flow.trail_secs());
    }
    let mut frames = Vec::new();
    for &palette in Palette::value_variants() {
        let snap = rig.render_only(
            Pattern::Flow,
            palette,
            None,
            None,
            &format!("palette/{}", name(palette)),
        );
        assert!(snap.lit_count() > 0);
        frames.push(snap);
    }
    verify_or_update_golden("all_palettes.snap", &frames);
}

#[test]
fn terminal_renderer_overlays_and_restoration_golden() {
    let mut frames = Vec::new();
    let mut rig = RendererTestRig::new(64, 30, 0x5EED_0600);
    for _ in 0..60 {
        rig.field
            .step(Pattern::BlackHole, COVERAGES[2], DT, None, &mut rig.canvas);
        rig.canvas.settle(DT, Pattern::BlackHole.trail_secs());
    }

    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        None,
        None,
        "overlay/base-canvas",
    ));
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        Some(HELP),
        None,
        "overlay/notice-help",
    ));
    let summary = "black-hole\nember\nspeed 4\ndensity 3\nsound off\npaused";
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        Some(summary),
        None,
        "overlay/notice-summary",
    ));
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Ember,
        None,
        Some(Menu::Pattern(Pattern::Flow)),
        "overlay/menu-pattern",
    ));
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Vapour,
        None,
        Some(Menu::Palette(Palette::Aurora)),
        "overlay/menu-palette",
    ));
    frames.push(rig.render_only(
        Pattern::BlackHole,
        Palette::Vapour,
        None,
        None,
        "overlay/restored-after-menu",
    ));

    verify_or_update_golden("overlays.snap", &frames);
}

#[test]
fn terminal_renderer_large_sizes_and_resize_golden() {
    let mut frames = Vec::new();
    let cases = [
        (Pattern::Flow, Palette::Aurora, 120u16, 40u16, 0x5EED_0701),
        (Pattern::Chladni, Palette::Vapour, 120, 40, 0x5EED_0702),
        (Pattern::BlackHole, Palette::Ember, 120, 40, 0x5EED_0703),
        (Pattern::Mandala, Palette::Peacock, 120, 40, 0x5EED_0704),
        (Pattern::Incense, Palette::Moon, 120, 40, 0x5EED_0705),
        (Pattern::Halo, Palette::Dusk, 120, 40, 0x5EED_0706),
        (Pattern::BlackHole, Palette::Ember, 200, 60, 0x5EED_0707),
        (Pattern::Chladni, Palette::Vapour, 200, 60, 0x5EED_0708),
    ];

    for (pattern, palette, w, h, seed) in cases {
        let mut rig = RendererTestRig::new(w, h, seed);
        for i in 1..=60 {
            if i == 59 {
                rig.step_and_render(
                    pattern,
                    palette,
                    COVERAGES[2],
                    1.0,
                    DT,
                    None,
                    None,
                    None,
                    "sync",
                );
            } else if i == 60 {
                let snap = rig.step_and_render(
                    pattern,
                    palette,
                    COVERAGES[2],
                    1.0,
                    DT,
                    None,
                    None,
                    None,
                    &format!("large/{}/{}x{}", name(pattern), w, h),
                );
                assert!(snap.lit_count() > 0);
                frames.push(snap);
            } else {
                rig.field
                    .step(pattern, COVERAGES[2], DT, None, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
            }
        }
    }
    verify_or_update_golden("large_sizes.snap", &frames);

    // Also verify live resize + morph transitions against morph_and_switching.snap.
    let mut rig = RendererTestRig::new(60, 24, 0x5EED_0300);
    let mut switch_frames = Vec::new();
    let sequence = [
        (Pattern::Flow, 30),
        (Pattern::Eddies, 30),
        (Pattern::River, 30),
        (Pattern::Chladni, 30),
        (Pattern::Mandala, 30),
        (Pattern::Harmonograph, 30),
        (Pattern::BlackHole, 30),
        (Pattern::Incense, 30),
    ];
    let mut total_step = 0usize;
    for (stage_idx, &(pattern, steps)) in sequence.iter().enumerate() {
        if stage_idx == 4 {
            rig.resize(72, 28);
        }
        for s in 1..=steps {
            total_step += 1;
            let t = total_step as f32 * DT;
            let sound = Some(Sound::idle(t * 3.0));
            if s == steps {
                let snap = rig.step_and_render(
                    pattern,
                    Palette::Rainbow,
                    COVERAGES[2],
                    SPEEDS[3],
                    DT,
                    sound,
                    None,
                    None,
                    &format!("switch/{}/{}", stage_idx, name(pattern)),
                );
                assert!(snap.lit_count() > 0);
                switch_frames.push(snap);
            } else {
                rig.field
                    .step(pattern, COVERAGES[2], DT, sound, &mut rig.canvas);
                rig.canvas.settle(DT, pattern.trail_secs());
                if s + 1 == steps {
                    rig.render_only(pattern, Palette::Rainbow, None, None, "sync");
                }
            }
        }
    }
    verify_or_update_golden("morph_and_switching.snap", &switch_frames);
}

#[test]
fn terminal_renderer_tiny_terminal_menu_matches_ratatui() {
    // Exercise the tiny-terminal menu scrolling fallback against ratatui directly.
    let mut rat = TestRig::new(18, 10, 0x5EED_0888);
    for _ in 0..20 {
        rat.field
            .step(Pattern::Flow, COVERAGES[2], DT, None, &mut rat.canvas);
        rat.canvas.settle(DT, Pattern::Flow.trail_secs());
    }
    let mut fast = RendererTestRig::new(18, 10, 0x5EED_0888);
    for _ in 0..20 {
        fast.field
            .step(Pattern::Flow, COVERAGES[2], DT, None, &mut fast.canvas);
        fast.canvas.settle(DT, Pattern::Flow.trail_secs());
    }

    let expected = rat.render_only(
        Pattern::Incense,
        Palette::Vapour,
        None,
        Some(Menu::Pattern(Pattern::Flow)),
        true,
        "tiny-menu",
    );
    let actual = fast.render_only(
        Pattern::Incense,
        Palette::Vapour,
        None,
        Some(Menu::Pattern(Pattern::Flow)),
        "tiny-menu",
    );
    assert_frame_matches(&actual, &expected);

    // Also exercise the non-ASCII notice fallback path against ratatui.
    let notice = "no sound: café\nline two — ok";
    let exp_notice = rat.render_only(
        Pattern::Flow,
        Palette::Aurora,
        Some(notice),
        None,
        true,
        "unicode-notice",
    );
    let act_notice = fast.render_only(
        Pattern::Flow,
        Palette::Aurora,
        Some(notice),
        None,
        "unicode-notice",
    );
    assert_frame_matches(&act_notice, &exp_notice);
}
