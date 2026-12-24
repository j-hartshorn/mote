use std::{
    cell::RefCell,
    hint::black_box,
    io::{self, Write},
    rc::Rc,
    time::{Duration, Instant},
};

use clap::ValueEnum;
use mote::{
    COVERAGES, HELP, SPEEDS,
    canvas::Canvas,
    field::Field,
    menu::Menu,
    name,
    palette::Palette,
    pattern::Pattern,
    renderer::TerminalRenderer,
    sound::Sound,
};

const DT: f32 = 1.0 / 30.0;
const BASE_SEED: u64 = 0x4D4F_5445_0000_0001;

#[derive(Clone, Copy)]
enum SoundMode {
    Silent,
    ActiveSwell,
}

#[derive(Clone, Copy)]
enum OverlayMode {
    None,
    NoticeHelp,
    MenuPattern,
    MenuPalette,
}

#[derive(Clone)]
struct Scenario {
    label: String,
    patterns: Vec<Pattern>,
    palette: Palette,
    width: u16,
    height: u16,
    density_idx: usize,
    speed_idx: usize,
    sound_mode: SoundMode,
    overlay: OverlayMode,
    seed: u64,
}

struct BenchStats {
    label: String,
    size: (u16, u16),
    e2e_us: f64,
    fps: f64,
    p50_us: f64,
    p95_us: f64,
    step_us: f64,
    settle_us: f64,
    draw_us: f64,
    flush_us: f64,
    bytes_per_frame: f64,
    lit_cells_per_frame: f64,
    checksum: u64,
}

#[derive(Clone)]
struct SharedSink(Rc<RefCell<Vec<u8>>>);

impl SharedSink {
    fn with_capacity(cap: usize) -> Self {
        Self(Rc::new(RefCell::new(Vec::with_capacity(cap))))
    }
}

impl Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Harness {
    field: Field,
    canvas: Canvas,
    renderer: TerminalRenderer<SharedSink>,
    sink: SharedSink,
    width: u16,
    height: u16,
    frame_index: usize,
}

impl Harness {
    fn new(width: u16, height: u16, seed: u64) -> Self {
        fastrand::seed(seed);
        let mut canvas = Canvas::default();
        canvas.resize(width, height);
        let (cw, ch) = canvas.size();
        let mut field = Field::default();
        field.resize(cw, ch);
        let sink = SharedSink::with_capacity(usize::from(width) * usize::from(height) * 32);
        let renderer = TerminalRenderer::new(sink.clone(), width, height);
        Self {
            field,
            canvas,
            renderer,
            sink,
            width,
            height,
            frame_index: 0,
        }
    }

    fn current_pattern(&self, scenario: &Scenario) -> Pattern {
        if scenario.patterns.len() == 1 {
            scenario.patterns[0]
        } else {
            let idx = (self.frame_index / 15) % scenario.patterns.len();
            scenario.patterns[idx]
        }
    }

    fn current_sound(&self, scenario: &Scenario) -> Option<Sound> {
        match scenario.sound_mode {
            SoundMode::Silent => None,
            SoundMode::ActiveSwell => {
                let t = self.frame_index as f32 * DT;
                let base = Sound::idle(t * 2.5);
                // Smoothly swell between 0.25 and 1.0 so Swell and Morph actively track changes.
                let gain = 0.625 + 0.375 * (t * 0.7).sin();
                Some(Sound {
                    levels: base.levels,
                    loudness: base.loudness.scaled(gain),
                })
            }
        }
    }

    /// Runs one full end-to-end frame matching `src/main.rs` (`App::advance` + `App::render`).
    #[inline(never)]
    fn render_frame_e2e(&mut self, scenario: &Scenario) -> usize {
        let pattern = self.current_pattern(scenario);
        let sound = self.current_sound(scenario);
        let coverage = COVERAGES[scenario.density_idx];
        let step_dt = DT * SPEEDS[scenario.speed_idx];
        let palette = scenario.palette;
        let overlay = scenario.overlay;

        self.field.step(
            black_box(pattern),
            black_box(coverage),
            black_box(step_dt),
            black_box(sound),
            &mut self.canvas,
        );
        self.canvas.settle(black_box(DT), pattern.trail_secs());
        match overlay {
            OverlayMode::None => {
                self.renderer
                    .render_canvas(&self.canvas, black_box(palette))
                    .expect("renderer render_canvas");
            }
            OverlayMode::NoticeHelp => {
                self.renderer.draw_canvas(&self.canvas, black_box(palette));
                self.renderer.draw_notice(HELP);
                self.renderer.flush().expect("renderer flush");
            }
            OverlayMode::MenuPattern => {
                self.renderer.draw_canvas(&self.canvas, black_box(palette));
                self.renderer
                    .draw_menu(Menu::Pattern(Pattern::Flow), pattern, palette);
                self.renderer.flush().expect("renderer flush");
            }
            OverlayMode::MenuPalette => {
                self.renderer.draw_canvas(&self.canvas, black_box(palette));
                self.renderer
                    .draw_menu(Menu::Palette(Palette::Aurora), pattern, palette);
                self.renderer.flush().expect("renderer flush");
            }
        }

        self.frame_index += 1;

        let mut writer = self.sink.0.borrow_mut();
        let bytes = writer.len();
        black_box(writer.as_slice());
        writer.clear();
        bytes
    }

    /// Runs one full end-to-end frame with per-stage timing breakdown.
    #[inline(never)]
    fn render_frame_staged(
        &mut self,
        scenario: &Scenario,
    ) -> (Duration, Duration, Duration, Duration, Duration, usize, usize, u64) {
        let pattern = self.current_pattern(scenario);
        let sound = self.current_sound(scenario);
        let coverage = COVERAGES[scenario.density_idx];
        let step_dt = DT * SPEEDS[scenario.speed_idx];
        let palette = scenario.palette;
        let overlay = scenario.overlay;

        let t0 = Instant::now();
        self.field.step(
            black_box(pattern),
            black_box(coverage),
            black_box(step_dt),
            black_box(sound),
            &mut self.canvas,
        );
        let t1 = Instant::now();
        self.canvas.settle(black_box(DT), pattern.trail_secs());
        let t2 = Instant::now();
        let (draw_dur, flush_dur) = match overlay {
            OverlayMode::None => {
                self.renderer
                    .render_canvas(&self.canvas, black_box(palette))
                    .expect("renderer render_canvas");
                let t3 = Instant::now();
                (Duration::ZERO, t3 - t2)
            }
            OverlayMode::NoticeHelp => {
                self.renderer.draw_canvas(&self.canvas, black_box(palette));
                self.renderer.draw_notice(HELP);
                let t3 = Instant::now();
                self.renderer.flush().expect("renderer flush");
                let t4 = Instant::now();
                (t3 - t2, t4 - t3)
            }
            OverlayMode::MenuPattern => {
                self.renderer.draw_canvas(&self.canvas, black_box(palette));
                self.renderer
                    .draw_menu(Menu::Pattern(Pattern::Flow), pattern, palette);
                let t3 = Instant::now();
                self.renderer.flush().expect("renderer flush");
                let t4 = Instant::now();
                (t3 - t2, t4 - t3)
            }
            OverlayMode::MenuPalette => {
                self.renderer.draw_canvas(&self.canvas, black_box(palette));
                self.renderer
                    .draw_menu(Menu::Palette(Palette::Aurora), pattern, palette);
                let t3 = Instant::now();
                self.renderer.flush().expect("renderer flush");
                let t4 = Instant::now();
                (t3 - t2, t4 - t3)
            }
        };

        let step_dur = t1 - t0;
        let settle_dur = t2 - t1;
        let lit_cells = self.renderer.last_lit_count();

        self.frame_index += 1;

        let mut writer = self.sink.0.borrow_mut();
        let bytes = writer.len();
        let hash = fnv1a_sample(black_box(writer.as_slice()));
        writer.clear();

        let total_dur = step_dur + settle_dur + draw_dur + flush_dur;
        (
            total_dur, step_dur, settle_dur, draw_dur, flush_dur, bytes, lit_cells, hash,
        )
    }
}

fn fnv1a_sample(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn run_scenario(scenario: &Scenario, warmup: usize, frames: usize) -> BenchStats {
    // Pass A: Pure un-instrumented E2E loop for clean headline us/frame & FPS.
    let mut e2e_harness = Harness::new(scenario.width, scenario.height, scenario.seed);
    for _ in 0..warmup {
        black_box(e2e_harness.render_frame_e2e(scenario));
    }

    let mut total_bytes = 0usize;
    let t0 = Instant::now();
    for _ in 0..frames {
        total_bytes += e2e_harness.render_frame_e2e(scenario);
    }
    let e2e_elapsed = t0.elapsed();
    black_box(total_bytes);
    assert!(
        total_bytes > 0,
        "scenario {} emitted 0 ANSI bytes",
        scenario.label
    );

    // Pass B: Identical seed & warmup with per-stage timers, percentiles, and deterministic checksum
    // (checksum is computed after t4 so it adds zero timing overhead).
    let mut staged_harness = Harness::new(scenario.width, scenario.height, scenario.seed);
    for _ in 0..warmup {
        black_box(staged_harness.render_frame_e2e(scenario));
    }

    let mut frame_us_samples = Vec::with_capacity(frames);
    let mut sum_step = Duration::ZERO;
    let mut sum_settle = Duration::ZERO;
    let mut sum_draw = Duration::ZERO;
    let mut sum_flush = Duration::ZERO;
    let mut sum_lit = 0usize;
    let mut checksum = 0u64;

    for _ in 0..frames {
        let (total, step, settle, draw, flush, _bytes, lit, hash) =
            staged_harness.render_frame_staged(scenario);
        frame_us_samples.push(total.as_secs_f64() * 1e6);
        sum_step += step;
        sum_settle += settle;
        sum_draw += draw;
        sum_flush += flush;
        sum_lit += lit;
        checksum = checksum.rotate_left(7) ^ hash;
    }
    black_box(checksum);

    frame_us_samples.sort_by(f64::total_cmp);
    let p50_us = percentile(&frame_us_samples, 0.50);
    let p95_us = percentile(&frame_us_samples, 0.95);

    let n = frames as f64;
    let e2e_us = (e2e_elapsed.as_secs_f64() * 1e6) / n;
    let fps = 1_000_000.0 / e2e_us;

    // Sanity check that real cells were drawn (skip if area is 0).
    let expected_area = usize::from(staged_harness.width) * usize::from(staged_harness.height);
    assert!(
        expected_area == 0 || sum_lit > 0,
        "scenario {} drew 0 lit cells",
        scenario.label
    );

    BenchStats {
        label: scenario.label.clone(),
        size: (scenario.width, scenario.height),
        e2e_us,
        fps,
        p50_us,
        p95_us,
        step_us: (sum_step.as_secs_f64() * 1e6) / n,
        settle_us: (sum_settle.as_secs_f64() * 1e6) / n,
        draw_us: (sum_draw.as_secs_f64() * 1e6) / n,
        flush_us: (sum_flush.as_secs_f64() * 1e6) / n,
        bytes_per_frame: total_bytes as f64 / n,
        lit_cells_per_frame: sum_lit as f64 / n,
        checksum,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn build_scenarios(sizes: &[(u16, u16)]) -> Vec<Scenario> {
    let mut scenarios = Vec::new();
    let mut seed_counter = 0u64;
    let mut next_seed = || {
        seed_counter += 1;
        BASE_SEED + seed_counter
    };

    // 1. All 24 patterns at each terminal size (default density=3, speed=4, palette=Aurora, silent).
    for &(w, h) in sizes {
        for &pattern in Pattern::value_variants() {
            scenarios.push(Scenario {
                label: format!("pattern/{}/{}x{}", name(pattern), w, h),
                patterns: vec![pattern],
                palette: Palette::Aurora,
                width: w,
                height: h,
                density_idx: 2, // density 3 (0.012)
                speed_idx: 3,   // speed 4 (1.0)
                sound_mode: SoundMode::Silent,
                overlay: OverlayMode::None,
                seed: next_seed(),
            });
        }
    }

    // 2. Active sound + Swell + Morph reactivity on key patterns across sizes.
    for &(w, h) in sizes {
        for &pattern in &[
            Pattern::Flow,
            Pattern::Chladni,
            Pattern::BlackHole,
            Pattern::Incense,
            Pattern::Halo,
            Pattern::Mandala,
        ] {
            scenarios.push(Scenario {
                label: format!("sound/{}/{}x{}", name(pattern), w, h),
                patterns: vec![pattern],
                palette: Palette::Ember,
                width: w,
                height: h,
                density_idx: 2,
                speed_idx: 3,
                sound_mode: SoundMode::ActiveSwell,
                overlay: OverlayMode::None,
                seed: next_seed(),
            });
        }
    }

    // 3. Max density (density=5, coverage=0.035) stress scenarios across sizes.
    for &(w, h) in sizes {
        for &pattern in &[
            Pattern::Flow,
            Pattern::Chladni,
            Pattern::BlackHole,
            Pattern::Halo,
            Pattern::Mandala,
        ] {
            scenarios.push(Scenario {
                label: format!("dense5/{}/{}x{}", name(pattern), w, h),
                patterns: vec![pattern],
                palette: Palette::Vapour,
                width: w,
                height: h,
                density_idx: 4, // density 5 (0.035)
                speed_idx: 3,
                sound_mode: SoundMode::Silent,
                overlay: OverlayMode::None,
                seed: next_seed(),
            });
        }
    }

    // 4. Overlays (Menu::Pattern, Menu::Palette, HELP notice) at 120x40.
    let (ow, oh) = sizes[0];
    scenarios.push(Scenario {
        label: format!("overlay/menu-pattern/{}x{}", ow, oh),
        patterns: vec![Pattern::BlackHole],
        palette: Palette::Ember,
        width: ow,
        height: oh,
        density_idx: 2,
        speed_idx: 3,
        sound_mode: SoundMode::Silent,
        overlay: OverlayMode::MenuPattern,
        seed: next_seed(),
    });
    scenarios.push(Scenario {
        label: format!("overlay/menu-palette/{}x{}", ow, oh),
        patterns: vec![Pattern::Chladni],
        palette: Palette::Vapour,
        width: ow,
        height: oh,
        density_idx: 2,
        speed_idx: 3,
        sound_mode: SoundMode::Silent,
        overlay: OverlayMode::MenuPalette,
        seed: next_seed(),
    });
    scenarios.push(Scenario {
        label: format!("overlay/notice-help/{}x{}", ow, oh),
        patterns: vec![Pattern::Flow],
        palette: Palette::Aurora,
        width: ow,
        height: oh,
        density_idx: 2,
        speed_idx: 3,
        sound_mode: SoundMode::Silent,
        overlay: OverlayMode::NoticeHelp,
        seed: next_seed(),
    });

    // 5. Pattern-switch & morph transition workload at 120x40.
    scenarios.push(Scenario {
        label: format!("transition/morph-cycle/{}x{}", ow, oh),
        patterns: vec![
            Pattern::Flow,
            Pattern::Eddies,
            Pattern::River,
            Pattern::Chladni,
            Pattern::Mandala,
            Pattern::Harmonograph,
            Pattern::BlackHole,
            Pattern::Incense,
        ],
        palette: Palette::Rainbow,
        width: ow,
        height: oh,
        density_idx: 2,
        speed_idx: 3,
        sound_mode: SoundMode::ActiveSwell,
        overlay: OverlayMode::None,
        seed: next_seed(),
    });

    scenarios
}

fn print_table(title: &str, rows: &[&BenchStats]) {
    if rows.is_empty() {
        return;
    }
    println!("\n=== {title} ===");
    println!(
        "{:<34} {:>9} {:>8} {:>9} {:>9} | {:>8} {:>8} {:>8} {:>8} | {:>8} {:>6}",
        "scenario",
        "e2e(us)",
        "fps",
        "p50(us)",
        "p95(us)",
        "step",
        "settle",
        "draw",
        "flush",
        "bytes/f",
        "lit"
    );
    println!("{}", "-".repeat(132));
    for r in rows {
        println!(
            "{:<34} {:>9.1} {:>8.1} {:>9.1} {:>9.1} | {:>8.1} {:>8.1} {:>8.1} {:>8.1} | {:>8.0} {:>6.0}",
            r.label,
            r.e2e_us,
            r.fps,
            r.p50_us,
            r.p95_us,
            r.step_us,
            r.settle_us,
            r.draw_us,
            r.flush_us,
            r.bytes_per_frame,
            r.lit_cells_per_frame,
        );
    }

    let n = rows.len() as f64;
    let avg_e2e = rows.iter().map(|r| r.e2e_us).sum::<f64>() / n;
    let avg_step = rows.iter().map(|r| r.step_us).sum::<f64>() / n;
    let avg_settle = rows.iter().map(|r| r.settle_us).sum::<f64>() / n;
    let avg_draw = rows.iter().map(|r| r.draw_us).sum::<f64>() / n;
    let avg_flush = rows.iter().map(|r| r.flush_us).sum::<f64>() / n;
    let avg_bytes = rows.iter().map(|r| r.bytes_per_frame).sum::<f64>() / n;
    let avg_lit = rows.iter().map(|r| r.lit_cells_per_frame).sum::<f64>() / n;
    let stage_sum = (avg_step + avg_settle + avg_draw + avg_flush).max(1e-9);

    println!("{}", "-".repeat(132));
    println!(
        "{:<34} {:>9.1} {:>8.1} {:>9} {:>9} | {:>8.1} {:>8.1} {:>8.1} {:>8.1} | {:>8.0} {:>6.0}",
        format!("MEAN ({} scenarios)", rows.len()),
        avg_e2e,
        1_000_000.0 / avg_e2e,
        "-",
        "-",
        avg_step,
        avg_settle,
        avg_draw,
        avg_flush,
        avg_bytes,
        avg_lit,
    );
    println!(
        "{:<34} {:>9} {:>8} {:>9} {:>9} | {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}% |",
        "STAGE SHARE (%)",
        "",
        "",
        "",
        "",
        100.0 * avg_step / stage_sum,
        100.0 * avg_settle / stage_sum,
        100.0 * avg_draw / stage_sum,
        100.0 * avg_flush / stage_sum,
    );
}

fn main() {
    let mut warmup = 60usize;
    let mut frames = 120usize;
    let mut filter: Option<String> = None;
    let mut quick = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => {} // passed by `cargo bench`
            "--quick" => {
                quick = true;
                warmup = 30;
                frames = 45;
            }
            "--warmup" => {
                warmup = args
                    .next()
                    .expect("--warmup requires integer")
                    .parse()
                    .expect("invalid --warmup");
            }
            "--frames" => {
                frames = args
                    .next()
                    .expect("--frames requires integer")
                    .parse()
                    .expect("invalid --frames");
            }
            "--filter" => {
                filter = Some(args.next().expect("--filter requires substring"));
            }
            other => {
                if !other.starts_with('-') && filter.is_none() {
                    filter = Some(other.to_owned());
                }
            }
        }
    }

    let sizes: &[(u16, u16)] = &[(120, 40), (200, 60)];
    let mut scenarios = build_scenarios(sizes);
    if let Some(ref f) = filter {
        scenarios.retain(|s| s.label.contains(f.as_str()));
    }

    println!(
        "mote headless rendering benchmark (warmup={} frames, measured={} frames, mode={})",
        warmup,
        frames,
        if quick { "quick" } else { "full" }
    );
    println!("sizes: 120x40 (4,800 cells / 38,400 dots) and 200x60 (12,000 cells / 96,000 dots)");

    let results: Vec<BenchStats> = scenarios
        .iter()
        .map(|scenario| run_scenario(scenario, warmup, frames))
        .collect();

    let pat_120: Vec<&BenchStats> = results
        .iter()
        .filter(|r| r.label.starts_with("pattern/") && r.size == (120, 40))
        .collect();
    let pat_200: Vec<&BenchStats> = results
        .iter()
        .filter(|r| r.label.starts_with("pattern/") && r.size == (200, 60))
        .collect();
    let sound_rows: Vec<&BenchStats> = results
        .iter()
        .filter(|r| r.label.starts_with("sound/"))
        .collect();
    let dense_rows: Vec<&BenchStats> = results
        .iter()
        .filter(|r| r.label.starts_with("dense5/"))
        .collect();
    let misc_rows: Vec<&BenchStats> = results
        .iter()
        .filter(|r| r.label.starts_with("overlay/") || r.label.starts_with("transition/"))
        .collect();

    print_table("All 24 Patterns @ 120x40 (density=3, speed=4)", &pat_120);
    print_table("All 24 Patterns @ 200x60 (density=3, speed=4)", &pat_200);
    print_table("Active Sound + Swell Scenarios", &sound_rows);
    print_table("High Density (density=5, coverage=0.035) Scenarios", &dense_rows);
    print_table("Overlays & Pattern/Morph Transitions", &misc_rows);

    // Overall checksum across all scenarios to anchor dead-code prevention.
    let global_checksum = results
        .iter()
        .fold(0u64, |acc, r| acc.rotate_left(5) ^ r.checksum);
    println!("\nGlobal ANSI output checksum: 0x{global_checksum:016x}");
}
