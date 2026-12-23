mod canvas;
mod field;
mod history;
mod palette;
mod pattern;
mod sound;

use std::{
    io::stdout,
    time::{Duration, Instant},
};

use anyhow::Result;
use clap::{Parser, ValueEnum};
use ratatui::{
    DefaultTerminal, Frame,
    crossterm::{
        event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
        execute,
        terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate},
    },
    layout::{Rect, Size},
    style::{Color, Style},
    text::Text,
};

use crate::{canvas::Canvas, field::Field, palette::Palette, pattern::Pattern, sound::Listener};

const SPEEDS: [f32; 7] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0];
const COVERAGES: [f32; 5] = [0.003, 0.006, 0.012, 0.02, 0.035];
const NOTICE_SECS: Duration = Duration::from_secs(3);
const DEVICE_CHECK_SECS: Duration = Duration::from_secs(2);
const LONGEST_STEP_SECS: f32 = 0.1;
const HELP: &str = "\
p   pattern
c   colours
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

struct App {
    pattern: Pattern,
    palette: Palette,
    speed: usize,
    density: usize,
    paused: bool,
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
                    && key.kind == KeyEventKind::Press
                    && !self.on_key(key)
                {
                    return Ok(());
                }
            }
            let dt = last_frame.elapsed().as_secs_f32().min(LONGEST_STEP_SECS);
            last_frame = Instant::now();

            self.follow_output_device();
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
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => return false,
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return false,
            KeyCode::Char('?') => {
                self.notify(HELP);
                return true;
            }
            KeyCode::Char('p') => self.pattern = cycle(self.pattern, 1),
            KeyCode::Char('P') => self.pattern = cycle(self.pattern, -1),
            KeyCode::Char('c') => self.palette = cycle(self.palette, 1),
            KeyCode::Char('C') => self.palette = cycle(self.palette, -1),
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
            self.listener.as_ref().map(Listener::levels),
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
    }
}

fn cycle<T: ValueEnum + PartialEq>(current: T, step: isize) -> T {
    let all = T::value_variants();
    let index = all.iter().position(|item| *item == current).unwrap_or(0) as isize;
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
    let result = app.run(&mut ratatui::init(), args.fps);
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
        assert_eq!(app.pattern, Pattern::Reeds);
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
}
