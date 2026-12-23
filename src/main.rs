mod black_hole;
mod canvas;
mod field;
mod history;
mod incense;
mod menu;
mod morph;
mod palette;
mod pattern;
mod sound;
mod swell;

use std::{
    io::stdout,
    time::{Duration, Instant},
};

use anyhow::Result;
use clap::{Parser, ValueEnum};
use ratatui::{
    DefaultTerminal, Frame,
    crossterm::{
        event::{
            self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, KeyboardEnhancementFlags,
            PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
        },
        execute,
        terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate, supports_keyboard_enhancement},
    },
    layout::{Rect, Size},
    style::{Color, Style},
    text::Text,
};

use crate::{
    canvas::Canvas, field::Field, menu::Menu, menu::index_of, palette::Palette, pattern::Pattern,
    sound::Listener,
};

const SPEEDS: [f32; 7] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0];
const COVERAGES: [f32; 5] = [0.003, 0.006, 0.012, 0.02, 0.035];
const NOTICE_SECS: Duration = Duration::from_secs(3);
const HOLD_SECS: Duration = Duration::from_secs(1);
const DEVICE_CHECK_SECS: Duration = Duration::from_secs(2);
const LONGEST_STEP_SECS: f32 = 0.1;
const HELP: &str = "\
p   pattern, hold for menu
c   colours, hold for menu
↑↓  speed
←→  density
s   sound
spc pause
?   help
q   quit";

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
            reports_releases: false,
            hold: None,
            menu: None,
            listener: None,
            device_checked: Instant::now(),
            notice: None,
            canvas: Canvas::default(),
            canvas_size: Size::default(),
            field: Field::default(),
        };
        if args.sound {
            app.listen();
        }
        app
    }

    fn run(&mut self, terminal: &mut DefaultTerminal, fps: u8) -> Result<()> {
        let frame_time = Duration::from_secs(1) / u32::from(fps);
        let mut last_frame = Instant::now();
        loop {
            while event::poll(frame_time.saturating_sub(last_frame.elapsed()))? {
                if let Event::Key(key) = event::read()?
                    && !self.on_key(key)
                {
                    return Ok(());
                }
            }
            let dt = last_frame.elapsed().as_secs_f32().min(LONGEST_STEP_SECS);
            last_frame = Instant::now();

            self.follow_output_device();
            self.open_held_menu();
            execute!(stdout(), BeginSynchronizedUpdate)?;
            terminal.draw(|frame| {
                self.fit(frame.area());
                if !self.paused {
                    self.advance(dt);
                }
                self.draw(frame);
            })?;
            execute!(stdout(), EndSynchronizedUpdate)?;
        }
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

    fn open_held_menu(&mut self) {
        if let Some(hold) = self.hold.take_if(|hold| hold.since.elapsed() >= HOLD_SECS) {
            self.menu = Some(hold.menu);
            self.notice = None;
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

    fn follow_output_device(&mut self) {
        if self.device_checked.elapsed() < DEVICE_CHECK_SECS {
            return;
        }
        self.device_checked = Instant::now();
        if self.listener.as_ref().is_some_and(Listener::is_stale) {
            self.listener = None;
            self.listen();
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

    fn draw(&mut self, frame: &mut Frame) {
        let area = frame.area();
        self.canvas.draw(self.palette, area, frame.buffer_mut());

        self.notice
            .take_if(|(_, shown)| shown.elapsed() > NOTICE_SECS);
        if let Some((text, _)) = &self.notice {
            let text = Text::styled(text.as_str(), Style::new().fg(Color::DarkGray));
            let height = (text.height() as u16).min(area.height);
            let width = (text.width() as u16).min(area.width);
            let corner = Rect::new(area.x, area.bottom() - height, width, height);
            frame.render_widget(ratatui::widgets::Clear, corner);
            frame.render_widget(text, corner);
        }
        if let Some(menu) = self.menu {
            menu.draw(self.pattern, self.palette, frame);
        }
    }
}

// Letting go of shift first turns the release of P into a release of p.
fn is_same_key(a: KeyCode, b: KeyCode) -> bool {
    match (a, b) {
        (KeyCode::Char(a), KeyCode::Char(b)) => a.eq_ignore_ascii_case(&b),
        _ => a == b,
    }
}

fn cycle<T: ValueEnum + PartialEq>(current: T, step: isize) -> T {
    let all = T::value_variants();
    let index = index_of(current) as isize;
    all[(index + step).rem_euclid(all.len() as isize) as usize].clone()
}

fn name(value: impl ValueEnum) -> String {
    value
        .to_possible_value()
        .map_or_else(String::new, |value| value.get_name().to_owned())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut app = App::new(&args);
    let mut terminal = ratatui::init();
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
    let result = app.run(&mut terminal, args.fps);
    if app.reports_releases {
        execute!(stdout(), PopKeyboardEnhancementFlags)?;
    }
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
        assert_eq!(app.pattern, Pattern::Incense);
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
        assert_eq!(app.pattern, Pattern::Incense);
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
}
