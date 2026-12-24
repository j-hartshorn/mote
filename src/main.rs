use std::{
    io::{Write, stdout},
    time::{Duration, Instant, SystemTime},
};

use anyhow::Result;
use clap::{Parser, ValueEnum};
use ratatui::{
    crossterm::{
        cursor,
        event::{
            self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
            PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
        },
        execute,
        terminal::{self, supports_keyboard_enhancement},
    },
    layout::{Rect, Size},
};

use mote::{
    COVERAGES, HELP, SPEEDS,
    canvas::Canvas,
    field::Field,
    menu::{Menu, index_of},
    name,
    palette::Palette,
    pattern::Pattern,
    renderer::TerminalRenderer,
    sound::Listener,
};

const NOTICE_SECS: Duration = Duration::from_secs(3);
const HOLD_SECS: Duration = Duration::from_secs(1);
const DEVICE_CHECK_SECS: Duration = Duration::from_secs(2);
const LONGEST_STEP_SECS: f32 = 0.1;

/// Calm particles for a spare terminal pane. Press ? while it runs for the keys.
#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(short, long, value_enum, default_value_t = Pattern::Flow)]
    pattern: Pattern,

    #[arg(short, long, value_enum, default_value_t = Palette::Aurora)]
    colours: Palette,

    /// From 1 (barely moving) to 7 (brisk)
    #[arg(short, long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=7))]
    speed: u8,

    /// From 1 (sparse) to 5 (lush)
    #[arg(short, long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=5))]
    density: u8,

    /// React to system sound (macOS 14.6 or later)
    #[arg(long)]
    sound: bool,

    /// Frames per second. Lower is lighter on the CPU
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u8).range(5..=60))]
    fps: u8,
}

/// A key that's down, and the menu it opens if it stays down.
struct Hold {
    key: KeyCode,
    since: Instant,
    menu: Menu,
}

struct App {
    pattern: Pattern,
    palette: Palette,
    speed: usize,
    density: usize,
    paused: bool,
    dirty: bool,
    reports_releases: bool,
    hold: Option<Hold>,
    menu: Option<Menu>,
    listener: Option<Listener>,
    device_checked: Instant,
    notice: Option<(String, Instant)>,
    canvas: Canvas,
    canvas_size: Size,
    field: Field,
}

impl App {
    fn new(args: &Args) -> Self {
        let mut app = Self {
            pattern: args.pattern,
            palette: args.colours,
            speed: usize::from(args.speed) - 1,
            density: usize::from(args.density) - 1,
            paused: false,
            dirty: true,
            reports_releases: false,
            hold: None,
            menu: None,
            listener: None,
            device_checked: Instant::now(),
            notice: None,
            canvas: Canvas::default(),
            canvas_size: Size::default(),
            field: Field::starting_at(secs_since_epoch()),
        };
        if args.sound {
            app.listen();
        }
        app
    }

    fn run<W: Write>(&mut self, renderer: &mut TerminalRenderer<W>, fps: u8) -> Result<()> {
        let frame_time = Duration::from_secs(1) / u32::from(fps);
        let mut last_frame = Instant::now();
        let (cols, rows) = renderer.size();
        self.fit(Rect::new(0, 0, cols, rows));

        loop {
            while event::poll(frame_time.saturating_sub(last_frame.elapsed()))? {
                match event::read()? {
                    Event::Key(key) => {
                        if !self.on_key(key) {
                            return Ok(());
                        }
                        self.dirty = true;
                    }
                    Event::Resize(cols, rows) => {
                        self.fit(Rect::new(0, 0, cols, rows));
                        renderer.resize(cols, rows);
                        self.dirty = true;
                    }
                    _ => {}
                }
            }
            let dt = last_frame.elapsed().as_secs_f32().min(LONGEST_STEP_SECS);
            last_frame = Instant::now();

            self.tick(dt, renderer)?;
        }
    }

    /// Advances one frame tick, skipping redraw & flush completely when paused and nothing changed.
    fn tick<W: Write>(&mut self, dt: f32, renderer: &mut TerminalRenderer<W>) -> Result<bool> {
        if self.follow_output_device() {
            self.dirty = true;
        }
        if self.open_held_menu() {
            self.dirty = true;
        }
        if self
            .notice
            .take_if(|(_, shown)| shown.elapsed() > NOTICE_SECS)
            .is_some()
        {
            self.dirty = true;
        }
        if !self.paused {
            self.advance(dt);
            self.dirty = true;
        }
        if !self.dirty {
            return Ok(false);
        }
        self.render(renderer)?;
        self.dirty = false;
        Ok(true)
    }

    /// Returns false when it's time to quit.
    fn on_key(&mut self, key: KeyEvent) -> bool {
        let held = self
            .hold
            .as_ref()
            .is_some_and(|hold| is_same_key(hold.key, key.code));
        if key.kind == KeyEventKind::Release {
            if held && let Some(hold) = self.hold.take() {
                self.on_tap(hold.key);
            }
            return true;
        }
        let is_arrow = matches!(
            key.code,
            KeyCode::Up | KeyCode::Down | KeyCode::Left | KeyCode::Right
        );
        if (held || key.kind == KeyEventKind::Repeat) && !is_arrow {
            return true;
        }
        if key.code == KeyCode::Char('q')
            || key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL)
        {
            return false;
        }
        if let Some(menu) = self.menu {
            self.on_menu_key(menu, key.code);
            return true;
        }
        match key.code {
            KeyCode::Esc => return false,
            KeyCode::Char('?') => {
                self.notify(HELP);
                return true;
            }
            KeyCode::Char('p' | 'P') => {
                self.press_or_hold(key.code, Menu::Pattern(self.pattern));
                return true;
            }
            KeyCode::Char('c' | 'C') => {
                self.press_or_hold(key.code, Menu::Palette(self.palette));
                return true;
            }
            KeyCode::Up => self.speed = (self.speed + 1).min(SPEEDS.len() - 1),
            KeyCode::Down => self.speed = self.speed.saturating_sub(1),
            KeyCode::Right => self.density = (self.density + 1).min(COVERAGES.len() - 1),
            KeyCode::Left => self.density = self.density.saturating_sub(1),
            KeyCode::Char(' ') => self.paused = !self.paused,
            KeyCode::Char('s') => {
                if self.listener.take().is_none() && !self.listen() {
                    return true;
                }
            }
            _ => return true,
        }
        self.notify(self.summary());
        true
    }

    fn on_menu_key(&mut self, menu: Menu, key: KeyCode) {
        let step = match key {
            KeyCode::Up => -1,
            KeyCode::Down => 1,
            KeyCode::Enter => {
                self.menu = None;
                return;
            }
            KeyCode::Esc => {
                match menu {
                    Menu::Pattern(original) => self.pattern = original,
                    Menu::Palette(original) => self.palette = original,
                }
                self.menu = None;
                return;
            }
            _ => return,
        };
        match menu {
            Menu::Pattern(_) => self.pattern = cycle(self.pattern, step),
            Menu::Palette(_) => self.palette = cycle(self.palette, step),
        }
    }

    /// Waits for the release to tell a tap from a hold, if the terminal reports releases.
    fn press_or_hold(&mut self, key: KeyCode, menu: Menu) {
        if self.reports_releases {
            self.hold = Some(Hold {
                key,
                since: Instant::now(),
                menu,
            });
        } else {
            self.on_tap(key);
        }
    }

    fn on_tap(&mut self, key: KeyCode) {
        match key {
            KeyCode::Char('p') => self.pattern = cycle(self.pattern, 1),
            KeyCode::Char('P') => self.pattern = cycle(self.pattern, -1),
            KeyCode::Char('c') => self.palette = cycle(self.palette, 1),
            KeyCode::Char('C') => self.palette = cycle(self.palette, -1),
            _ => return,
        }
        self.notify(self.summary());
    }

    fn open_held_menu(&mut self) -> bool {
        if let Some(hold) = self.hold.take_if(|hold| hold.since.elapsed() >= HOLD_SECS) {
            self.menu = Some(hold.menu);
            self.notice = None;
            true
        } else {
            false
        }
    }

    fn summary(&self) -> String {
        format!(
            "{}\n{}\nspeed {}\ndensity {}\nsound {}{}",
            name(self.pattern),
            name(self.palette),
            self.speed + 1,
            self.density + 1,
            if self.listener.is_some() { "on" } else { "off" },
            if self.paused { "\npaused" } else { "" },
        )
    }

    fn notify(&mut self, text: impl Into<String>) {
        self.notice = Some((text.into(), Instant::now()));
    }

    fn listen(&mut self) -> bool {
        self.device_checked = Instant::now();
        match Listener::open() {
            Ok(listener) => {
                self.listener = Some(listener);
                true
            }
            Err(error) => {
                self.notify(format!("no sound: {error}"));
                false
            }
        }
    }

    fn follow_output_device(&mut self) -> bool {
        if self.device_checked.elapsed() < DEVICE_CHECK_SECS {
            return false;
        }
        self.device_checked = Instant::now();
        if self.listener.as_ref().is_some_and(Listener::is_stale) {
            self.listener = None;
            !self.listen()
        } else {
            false
        }
    }

    fn fit(&mut self, area: Rect) {
        if area.is_empty() || area.as_size() == self.canvas_size {
            return;
        }
        self.canvas_size = area.as_size();
        self.canvas.resize(area.width, area.height);
        let (width, height) = self.canvas.size();
        self.field.resize(width, height);
    }

    fn advance(&mut self, dt: f32) {
        self.field.step(
            self.pattern,
            COVERAGES[self.density],
            dt * SPEEDS[self.speed],
            self.listener.as_ref().map(Listener::sound),
            &mut self.canvas,
        );
        self.canvas.settle(dt, self.pattern.trail_secs());
    }

    fn render<W: Write>(&mut self, renderer: &mut TerminalRenderer<W>) -> Result<()> {
        if self.notice.is_none() && self.menu.is_none() {
            renderer.render_canvas(&self.canvas, self.palette)?;
        } else {
            renderer.draw_canvas(&self.canvas, self.palette);
            if let Some((text, _)) = &self.notice {
                renderer.draw_notice(text);
            }
            if let Some(menu) = self.menu {
                renderer.draw_menu(menu, self.pattern, self.palette);
            }
            renderer.flush()?;
        }
        Ok(())
    }
}

// Letting go of shift first turns the release of P into a release of p.
fn is_same_key(a: KeyCode, b: KeyCode) -> bool {
    match (a, b) {
        (KeyCode::Char(a), KeyCode::Char(b)) => a.eq_ignore_ascii_case(&b),
        _ => a == b,
    }
}

fn secs_since_epoch() -> f64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn cycle<T: ValueEnum + PartialEq>(current: T, step: isize) -> T {
    let all = T::value_variants();
    let index = index_of(current) as isize;
    all[(index + step).rem_euclid(all.len() as isize) as usize].clone()
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut app = App::new(&args);
    let _terminal = ratatui::init();
    execute!(stdout(), cursor::Hide)?;
    app.reports_releases = supports_keyboard_enhancement().unwrap_or(false);
    if app.reports_releases {
        execute!(
            stdout(),
            PushKeyboardEnhancementFlags(
                KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
                    | KeyboardEnhancementFlags::REPORT_EVENT_TYPES
                    | KeyboardEnhancementFlags::REPORT_ALTERNATE_KEYS
            )
        )?;
    }
    let (cols, rows) = terminal::size()?;
    let mut renderer = TerminalRenderer::new(stdout(), cols, rows);
    let result = app.run(&mut renderer, args.fps);
    let _ = renderer.reset_style();
    if app.reports_releases {
        let _ = execute!(stdout(), PopKeyboardEnhancementFlags);
    }
    let _ = execute!(stdout(), cursor::Show);
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> App {
        App::new(&Args::parse_from(["mote"]))
    }

    fn press(app: &mut App, code: KeyCode) -> bool {
        app.on_key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    #[test]
    fn patterns_cycle_both_ways() {
        let mut app = app();
        press(&mut app, KeyCode::Char('P'));
        assert_eq!(app.pattern, Pattern::Lorenz);
        press(&mut app, KeyCode::Char('p'));
        assert_eq!(app.pattern, Pattern::Flow);
    }

    #[test]
    fn speed_and_density_stop_at_their_limits() {
        let mut app = app();
        for _ in 0..10 {
            press(&mut app, KeyCode::Up);
            press(&mut app, KeyCode::Left);
        }
        assert_eq!((app.speed, app.density), (SPEEDS.len() - 1, 0));
    }

    #[test]
    fn only_quit_keys_quit() {
        let mut app = app();
        assert!(press(&mut app, KeyCode::Char('c')));
        assert!(!press(&mut app, KeyCode::Char('q')));
        assert!(!app.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)));
    }

    fn hold_for(app: &mut App, code: KeyCode, held: Duration) {
        app.reports_releases = true;
        press(app, code);
        app.hold.as_mut().unwrap().since -= held;
        app.open_held_menu();
    }

    fn release(app: &mut App, code: KeyCode) {
        app.on_key(KeyEvent {
            kind: KeyEventKind::Release,
            ..KeyEvent::from(code)
        });
    }

    #[test]
    fn a_tap_acts_when_the_key_is_let_go() {
        let mut app = app();
        hold_for(&mut app, KeyCode::Char('p'), Duration::from_millis(300));
        assert_eq!((app.pattern, app.menu), (Pattern::Flow, None));
        release(&mut app, KeyCode::Char('p'));
        assert_eq!((app.pattern, app.menu), (Pattern::Drift, None));
    }

    #[test]
    fn holding_opens_a_menu_without_changing_anything() {
        let mut app = app();
        hold_for(&mut app, KeyCode::Char('c'), HOLD_SECS);
        release(&mut app, KeyCode::Char('c'));
        assert_eq!(app.palette, Palette::Aurora);
        assert_eq!(app.menu, Some(Menu::Palette(Palette::Aurora)));
    }

    #[test]
    fn a_shifted_tap_survives_letting_go_of_shift_first() {
        let mut app = app();
        hold_for(&mut app, KeyCode::Char('P'), Duration::ZERO);
        release(&mut app, KeyCode::Char('p'));
        assert_eq!(app.pattern, Pattern::Lorenz);
        assert!(app.hold.is_none());
    }

    #[test]
    fn key_repeat_does_not_race_through_patterns() {
        let mut app = app();
        app.reports_releases = true;
        for _ in 0..5 {
            press(&mut app, KeyCode::Char('p'));
        }
        release(&mut app, KeyCode::Char('p'));
        assert_eq!(app.pattern, Pattern::Drift);
    }

    #[test]
    fn terminals_without_releases_still_cycle_on_every_tap() {
        let mut app = app();
        press(&mut app, KeyCode::Char('p'));
        press(&mut app, KeyCode::Char('p'));
        assert_eq!(app.pattern, Pattern::Orbit);
    }

    #[test]
    fn enter_keeps_the_choice_and_escape_puts_it_back() {
        let mut app = app();
        hold_for(&mut app, KeyCode::Char('p'), HOLD_SECS);
        press(&mut app, KeyCode::Down);
        press(&mut app, KeyCode::Enter);
        assert_eq!((app.pattern, app.menu), (Pattern::Drift, None));

        hold_for(&mut app, KeyCode::Char('p'), HOLD_SECS);
        press(&mut app, KeyCode::Down);
        assert!(press(&mut app, KeyCode::Esc));
        assert_eq!((app.pattern, app.menu), (Pattern::Drift, None));
    }

    #[test]
    fn paused_skips_redraw_until_notice_expires_or_state_changes() {
        let mut app = app();
        let mut renderer = TerminalRenderer::new(Vec::<u8>::new(), 40, 12);
        app.fit(Rect::new(0, 0, 40, 12));

        // Initial running frame renders.
        assert!(app.tick(1.0 / 30.0, &mut renderer).unwrap());
        assert!(!renderer.writer_mut().is_empty());

        // Press space to pause (posts summary notice and marks dirty).
        assert!(press(&mut app, KeyCode::Char(' ')));
        app.dirty = true;
        renderer.writer_mut().clear();
        assert!(app.tick(1.0 / 30.0, &mut renderer).unwrap());
        assert!(!renderer.writer_mut().is_empty());

        // Next paused frame with no changes skips redraw & writes 0 bytes.
        renderer.writer_mut().clear();
        assert!(!app.tick(1.0 / 30.0, &mut renderer).unwrap());
        assert!(renderer.writer_mut().is_empty());

        // Notice expiry triggers exactly one redraw to clear it, then skips again.
        app.notice.as_mut().unwrap().1 -= NOTICE_SECS + Duration::from_millis(10);
        assert!(app.tick(1.0 / 30.0, &mut renderer).unwrap());
        assert!(!renderer.writer_mut().is_empty());
        assert!(app.notice.is_none());

        renderer.writer_mut().clear();
        assert!(!app.tick(1.0 / 30.0, &mut renderer).unwrap());
        assert!(renderer.writer_mut().is_empty());
    }
}
