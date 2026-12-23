use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
};

use crate::palette::Palette;

const DOTS_X: usize = 2;
const DOTS_Y: usize = 4;
const VISIBLE: f32 = 0.06;
const ATTACK_SECS: f32 = 0.12;
// Coarse colour steps let the terminal diff skip cells that have barely changed.
const GLOW_STEPS: f32 = 20.0;
const TONE_STEPS: f32 = 32.0;

#[derive(Clone, Copy, Default)]
struct Dot {
    target: f32,
    target_tone: f32,
    glow: f32,
    tone: f32,
}

/// A grid of glowing dots, eight to a terminal cell, drawn as braille.
#[derive(Default)]
pub struct Canvas {
    width: usize,
    height: usize,
    dots: Vec<Dot>,
}

impl Canvas {
    pub fn resize(&mut self, columns: u16, rows: u16) {
        self.width = usize::from(columns) * DOTS_X;
        self.height = usize::from(rows) * DOTS_Y;
        self.dots = vec![Dot::default(); self.width * self.height];
    }

    pub fn size(&self) -> (f32, f32) {
        (self.width as f32, self.height as f32)
    }

    pub fn deposit(&mut self, x: f32, y: f32, glow: f32, tone: f32) {
        if x < 0.0 || y < 0.0 || x >= self.width as f32 || y >= self.height as f32 {
            return;
        }
        let dot = &mut self.dots[y as usize * self.width + x as usize];
        if glow > dot.target {
            dot.target = glow;
            dot.target_tone = tone;
        }
    }

    /// Eases dots towards what was deposited since the last call, and fades the rest.
    pub fn settle(&mut self, dt: f32, trail_secs: f32) {
        let attack = 1.0 - (-dt / ATTACK_SECS).exp();
        let release = (-dt / trail_secs).exp();
        for dot in &mut self.dots {
            if dot.glow < VISIBLE {
                dot.tone = dot.target_tone;
            } else if dot.target > 0.0 {
                dot.tone += (dot.target_tone - dot.tone) * attack;
            }
            if dot.target > dot.glow {
                dot.glow += (dot.target - dot.glow) * attack;
            } else {
                dot.glow = (dot.glow * release).max(dot.target);
            }
            dot.target = 0.0;
        }
    }

    pub fn draw(&self, palette: Palette, area: Rect, buffer: &mut Buffer) {
        for row in 0..area.height {
            for column in 0..area.width {
                let Some((symbol, glow, tone)) = self.cell(column.into(), row.into()) else {
                    continue;
                };
                let position = Position::new(area.x + column, area.y + row);
                if let Some(cell) = buffer.cell_mut(position) {
                    let glow = (glow * GLOW_STEPS).ceil() / GLOW_STEPS;
                    let tone = (tone * TONE_STEPS).round() / TONE_STEPS;
                    cell.set_char(symbol).set_fg(palette.colour(tone, glow));
                }
            }
        }
    }

    fn cell(&self, column: usize, row: usize) -> Option<(char, f32, f32)> {
        const BITS: [[u8; DOTS_X]; DOTS_Y] =
            [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
        let mut mask = 0;
        let (mut glow, mut squares, mut tone) = (0.0, 0.0, 0.0);
        for (dy, bits) in BITS.iter().enumerate() {
            for (dx, bit) in bits.iter().enumerate() {
                let index = (row * DOTS_Y + dy) * self.width + column * DOTS_X + dx;
                let dot = *self.dots.get(index)?;
                if dot.glow > VISIBLE {
                    mask |= bit;
                    glow += dot.glow;
                    squares += dot.glow * dot.glow;
                    tone += dot.glow * dot.tone;
                }
            }
        }
        (mask != 0).then(|| {
            let symbol = char::from_u32(0x2800 + u32::from(mask)).expect("braille block");
            // Averages favour the brighter dots, without jumping as the brightest one changes.
            (symbol, squares / glow, tone / glow)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Canvas {
        let mut canvas = Canvas::default();
        canvas.resize(3, 2);
        canvas
    }

    fn symbols(canvas: &Canvas) -> Vec<Option<char>> {
        (0..2)
            .flat_map(|row| (0..3).map(move |column| (column, row)))
            .map(|(column, row)| canvas.cell(column, row).map(|cell| cell.0))
            .collect()
    }

    #[test]
    fn dots_map_to_braille_positions() {
        let mut canvas = canvas();
        canvas.deposit(0.0, 0.0, 1.0, 0.0);
        canvas.deposit(5.9, 7.9, 1.0, 0.0);
        canvas.settle(1.0, 1.0);
        assert_eq!(
            symbols(&canvas),
            [Some('⠁'), None, None, None, None, Some('⢀')]
        );
    }

    #[test]
    fn deposits_outside_the_canvas_are_ignored() {
        let mut canvas = canvas();
        for (x, y) in [(-0.1, 0.0), (0.0, -0.1), (6.0, 0.0), (0.0, 8.0)] {
            canvas.deposit(x, y, 1.0, 0.0);
        }
        canvas.settle(1.0, 1.0);
        assert!(symbols(&canvas).iter().all(Option::is_none));
    }

    #[test]
    fn dots_ease_in_then_fade_out() {
        let mut canvas = canvas();
        canvas.deposit(0.0, 0.0, 1.0, 0.0);
        canvas.settle(0.03, 1.0);
        let early = canvas.cell(0, 0).unwrap().1;
        canvas.deposit(0.0, 0.0, 1.0, 0.0);
        canvas.settle(0.03, 1.0);
        let later = canvas.cell(0, 0).unwrap().1;
        assert!(early < later && later < 1.0);

        canvas.settle(5.0, 1.0);
        assert!(canvas.cell(0, 0).is_none());
    }
}
