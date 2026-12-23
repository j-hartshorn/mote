use std::sync::OnceLock;

use clap::ValueEnum;
use ratatui::{
    Frame,
    buffer::Buffer,
    layout::{Constraint, Rect},
    style::{Color, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Clear, List, ListState, StatefulWidget, Widget},
};

use crate::{
    name,
    palette::Palette,
    pattern::Pattern,
    renderer::{CellFg, ScreenCell},
};

pub const MENU_WIDTH: u16 = 20;

/// An open menu, holding the choice to go back to if it's cancelled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Menu {
    Pattern(Pattern),
    Palette(Palette),
}

impl Menu {
    /// Returns the centered screen rectangle this menu occupies for a terminal of `(cols, rows)`.
    /// Matches `Rect::new(0, 0, cols, rows).centered(Constraint::Length(MENU_WIDTH), Constraint::Length(height))`
    /// in O(1) integer arithmetic without invoking ratatui's constraint solver.
    #[inline]
    pub fn rect(self, cols: u16, rows: u16) -> Rect {
        let height = self.item_count() as u16 + 2;
        let w = MENU_WIDTH.min(cols);
        let h = height.min(rows);
        let x = (cols - w).div_ceil(2);
        let y = (rows - h).div_ceil(2);
        Rect::new(x, y, w, h)
    }

    /// Number of selectable items in this menu.
    #[inline]
    pub fn item_count(self) -> usize {
        match self {
            Self::Pattern(_) => Pattern::value_variants().len(),
            Self::Palette(_) => Palette::value_variants().len(),
        }
    }

    /// Index of the currently selected item in this menu.
    #[inline]
    pub fn selected_index(self, pattern: Pattern, palette: Palette) -> usize {
        match self {
            Self::Pattern(_) => index_of(pattern),
            Self::Palette(_) => index_of(palette),
        }
    }

    /// Precomputed static unselected cell rows (`height` rows × `MENU_WIDTH` cols) including
    /// the rounded border and title, ready for zero-allocation blitting into `TerminalRenderer`.
    #[inline]
    pub fn static_rows(self) -> &'static [[ScreenCell; MENU_WIDTH as usize]] {
        match self {
            Self::Pattern(_) => pattern_rows().as_slice(),
            Self::Palette(_) => palette_rows().as_slice(),
        }
    }

    /// Draws the menu with the current pattern or palette highlighted.
    pub fn draw(self, pattern: Pattern, palette: Palette, frame: &mut Frame) {
        let area = frame.area();
        self.render_to_buffer(pattern, palette, area, frame.buffer_mut());
    }

    /// Renders the menu into an arbitrary `ratatui::Buffer` (used by `draw` and tiny-terminal fallback).
    pub fn render_to_buffer(self, pattern: Pattern, palette: Palette, area: Rect, buf: &mut Buffer) {
        let (title, items, selected) = match self {
            Self::Pattern(_) => (" pattern ", pattern_items(), index_of(pattern)),
            Self::Palette(_) => (" colours ", palette_items(), index_of(palette)),
        };
        let height = items.len() as u16 + 2;
        let list = List::new(items.iter().cloned())
            .block(
                Block::bordered()
                    .border_type(BorderType::Rounded)
                    .border_style(Style::new().fg(Color::DarkGray))
                    .title(title),
            )
            .style(Style::new().fg(Color::Gray))
            .highlight_symbol("› ")
            .highlight_style(Style::new().fg(palette.colour(0.8, 1.0)));
        let rect = area.centered(Constraint::Length(MENU_WIDTH), Constraint::Length(height));
        Clear.render(rect, buf);
        StatefulWidget::render(
            list,
            rect,
            buf,
            &mut ListState::default().with_selected(Some(selected)),
        );
    }
}

fn pattern_names() -> &'static [String] {
    static NAMES: OnceLock<Vec<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        Pattern::value_variants()
            .iter()
            .map(|pattern| name(*pattern))
            .collect()
    })
}

fn palette_labels() -> &'static [String] {
    static LABELS: OnceLock<Vec<String>> = OnceLock::new();
    LABELS.get_or_init(|| {
        Palette::value_variants()
            .iter()
            .map(|palette| format!(" {}", name(*palette)))
            .collect()
    })
}

fn pattern_items() -> &'static [Line<'static>] {
    static ITEMS: OnceLock<Vec<Line<'static>>> = OnceLock::new();
    ITEMS.get_or_init(|| {
        pattern_names()
            .iter()
            .map(|label| Line::from(Span::raw(label.as_str())))
            .collect()
    })
}

fn palette_items() -> &'static [Line<'static>] {
    static ITEMS: OnceLock<Vec<Line<'static>>> = OnceLock::new();
    ITEMS.get_or_init(|| {
        Palette::value_variants()
            .iter()
            .zip(palette_labels().iter())
            .map(|(palette, label)| {
                let mut line: Line<'static> = palette
                    .swatch()
                    .map(|colour| Span::styled("●", Style::new().fg(colour)))
                    .into_iter()
                    .collect();
                line.push_span(Span::raw(label.as_str()));
                line
            })
            .collect()
    })
}

fn make_top_border(title: &str) -> [ScreenCell; MENU_WIDTH as usize] {
    let mut row = [ScreenCell::new('─', CellFg::DARK_GRAY); MENU_WIDTH as usize];
    row[0] = ScreenCell::new('╭', CellFg::DARK_GRAY);
    row[MENU_WIDTH as usize - 1] = ScreenCell::new('╮', CellFg::DARK_GRAY);
    for (i, ch) in title.chars().enumerate() {
        let col = 1 + i;
        if col < MENU_WIDTH as usize - 1 {
            row[col] = ScreenCell::new(ch, CellFg::DARK_GRAY);
        }
    }
    row
}

fn make_bottom_border() -> [ScreenCell; MENU_WIDTH as usize] {
    let mut row = [ScreenCell::new('─', CellFg::DARK_GRAY); MENU_WIDTH as usize];
    row[0] = ScreenCell::new('╰', CellFg::DARK_GRAY);
    row[MENU_WIDTH as usize - 1] = ScreenCell::new('╯', CellFg::DARK_GRAY);
    row
}

fn pattern_rows() -> &'static Vec<[ScreenCell; MENU_WIDTH as usize]> {
    static ROWS: OnceLock<Vec<[ScreenCell; MENU_WIDTH as usize]>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let names = pattern_names();
        let mut rows = Vec::with_capacity(names.len() + 2);
        rows.push(make_top_border(" pattern "));
        for label in names {
            let mut row = [ScreenCell::new(' ', CellFg::GRAY); MENU_WIDTH as usize];
            row[0] = ScreenCell::new('│', CellFg::DARK_GRAY);
            row[MENU_WIDTH as usize - 1] = ScreenCell::new('│', CellFg::DARK_GRAY);
            for (i, ch) in label.chars().enumerate() {
                let col = 3 + i;
                if col < MENU_WIDTH as usize - 1 {
                    row[col] = ScreenCell::new(ch, CellFg::GRAY);
                }
            }
            rows.push(row);
        }
        rows.push(make_bottom_border());
        rows
    })
}

fn palette_rows() -> &'static Vec<[ScreenCell; MENU_WIDTH as usize]> {
    static ROWS: OnceLock<Vec<[ScreenCell; MENU_WIDTH as usize]>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let variants = Palette::value_variants();
        let labels = palette_labels();
        let mut rows = Vec::with_capacity(variants.len() + 2);
        rows.push(make_top_border(" colours "));
        for (palette, label) in variants.iter().zip(labels.iter()) {
            let mut row = [ScreenCell::new(' ', CellFg::GRAY); MENU_WIDTH as usize];
            row[0] = ScreenCell::new('│', CellFg::DARK_GRAY);
            row[MENU_WIDTH as usize - 1] = ScreenCell::new('│', CellFg::DARK_GRAY);
            let swatch = palette.swatch();
            for (i, colour) in swatch.iter().enumerate() {
                row[3 + i] = ScreenCell::new('●', CellFg::from_ratatui(*colour));
            }
            for (i, ch) in label.chars().enumerate() {
                let col = 3 + swatch.len() + i;
                if col < MENU_WIDTH as usize - 1 {
                    row[col] = ScreenCell::new(ch, CellFg::GRAY);
                }
            }
            rows.push(row);
        }
        rows.push(make_bottom_border());
        rows
    })
}

pub fn index_of<T: ValueEnum + PartialEq>(value: T) -> usize {
    T::value_variants()
        .iter()
        .position(|item| *item == value)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_rect_matches_ratatui_centered_exhaustively() {
        for menu in [Menu::Pattern(Pattern::Flow), Menu::Palette(Palette::Aurora)] {
            let h = menu.item_count() as u16 + 2;
            for cols in 0..=210u16 {
                for rows in 0..=70u16 {
                    let expected = Rect::new(0, 0, cols, rows)
                        .centered(Constraint::Length(MENU_WIDTH), Constraint::Length(h));
                    assert_eq!(
                        menu.rect(cols, rows),
                        expected,
                        "mismatch for {menu:?} at {cols}x{rows}"
                    );
                }
            }
        }
    }
}
