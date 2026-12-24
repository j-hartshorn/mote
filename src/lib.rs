pub mod black_hole;
pub mod canvas;
pub mod fast_math;
pub mod field;
pub mod harmonograph;
pub mod history;
pub mod incense;
pub mod lorenz;
pub mod menu;
pub mod morph;
pub mod palette;
pub mod pattern;
pub mod renderer;
pub mod sound;
pub mod swell;

use clap::ValueEnum;
use ratatui::{
    Frame,
    layout::Rect,
    style::{Color, Style},
    text::Text,
};

pub const SPEEDS: [f32; 7] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0];
pub const COVERAGES: [f32; 5] = [0.003, 0.006, 0.012, 0.02, 0.035];
pub const HELP: &str = "\
p   pattern, hold for menu
c   colours, hold for menu
↑↓  speed
←→  density
s   sound
spc pause
?   help
q   quit";

pub fn name(value: impl ValueEnum) -> String {
    value
        .to_possible_value()
        .map_or_else(String::new, |value| value.get_name().to_owned())
}

pub fn draw_notice(text: &str, frame: &mut Frame) {
    let area = frame.area();
    let text = Text::styled(text, Style::new().fg(Color::DarkGray));
    let height = (text.height() as u16).min(area.height);
    let width = (text.width() as u16).min(area.width);
    let corner = Rect::new(area.x, area.bottom() - height, width, height);
    frame.render_widget(ratatui::widgets::Clear, corner);
    frame.render_widget(text, corner);
}
