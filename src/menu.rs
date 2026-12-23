use clap::ValueEnum;
use ratatui::{
    Frame,
    layout::Constraint,
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Clear, List, ListState},
};

use crate::{name, palette::Palette, pattern::Pattern};

/// An open menu, holding the choice to go back to if it's cancelled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Menu {
    Pattern(Pattern),
    Palette(Palette),
}

impl Menu {
    /// Draws the menu with the current pattern or palette highlighted.
    pub fn draw(self, pattern: Pattern, palette: Palette, frame: &mut Frame) {
        let (title, items, selected) = match self {
            Self::Pattern(_) => (" pattern ", pattern_items(), index_of(pattern)),
            Self::Palette(_) => (" colours ", palette_items(), index_of(palette)),
        };
        let height = items.len() as u16 + 2;
        let list = List::new(items)
            .block(
                Block::bordered()
                    .border_type(BorderType::Rounded)
                    .border_style(Style::new().fg(Color::DarkGray))
                    .title(title),
            )
            .style(Style::new().fg(Color::Gray))
            .highlight_symbol("› ")
            .highlight_style(Style::new().fg(palette.colour(0.8, 1.0)));
        let area = frame
            .area()
            .centered(Constraint::Length(20), Constraint::Length(height));
        frame.render_widget(Clear, area);
        frame.render_stateful_widget(
            list,
            area,
            &mut ListState::default().with_selected(Some(selected)),
        );
    }
}

fn pattern_items() -> Vec<Line<'static>> {
    Pattern::value_variants()
        .iter()
        .map(|pattern| Line::from(name(*pattern)))
        .collect()
}

fn palette_items() -> Vec<Line<'static>> {
    Palette::value_variants()
        .iter()
        .map(|palette| {
            let mut line: Line = palette
                .swatch()
                .map(|colour| Span::styled("●", Style::new().fg(colour)))
                .into_iter()
                .collect();
            line.push_span(format!(" {}", name(*palette)));
            line
        })
        .collect()
}

pub fn index_of<T: ValueEnum + PartialEq>(value: T) -> usize {
    T::value_variants()
        .iter()
        .position(|item| *item == value)
        .unwrap_or(0)
}
