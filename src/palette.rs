use clap::ValueEnum;
use ratatui::style::Color;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Palette {
    Aurora,
    Ocean,
    Dusk,
    Ember,
    Forest,
    Sakura,
    Sand,
    Moon,
}

impl Palette {
    fn stops(self) -> [[u8; 3]; 4] {
        match self {
            Self::Aurora => [
                [72, 120, 190],
                [70, 190, 180],
                [130, 220, 160],
                [170, 130, 210],
            ],
            Self::Ocean => [
                [40, 80, 150],
                [50, 130, 190],
                [90, 185, 210],
                [180, 225, 225],
            ],
            Self::Dusk => [
                [90, 80, 160],
                [160, 100, 170],
                [220, 130, 150],
                [240, 185, 150],
            ],
            Self::Ember => [
                [130, 50, 50],
                [200, 90, 60],
                [230, 145, 80],
                [245, 205, 140],
            ],
            Self::Forest => [
                [50, 95, 80],
                [85, 140, 90],
                [150, 180, 105],
                [215, 210, 150],
            ],
            Self::Sakura => [
                [150, 110, 150],
                [215, 140, 170],
                [240, 180, 195],
                [245, 220, 215],
            ],
            Self::Sand => [
                [125, 105, 95],
                [175, 145, 115],
                [210, 185, 145],
                [235, 220, 190],
            ],
            Self::Moon => [
                [85, 95, 115],
                [130, 142, 165],
                [175, 187, 205],
                [225, 230, 240],
            ],
        }
    }

    /// `tone` picks a point along the gradient, `glow` fades it towards black. Both are 0 to 1.
    pub fn colour(self, tone: f32, glow: f32) -> Color {
        let stops = self.stops();
        let position = tone.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
        let index = (position as usize).min(stops.len() - 2);
        let mix = position - index as f32;
        let brightness = 0.15 + 0.85 * glow.clamp(0.0, 1.0);
        let channel = |i: usize| {
            let from = f32::from(stops[index][i]);
            let to = f32::from(stops[index + 1][i]);
            ((from + (to - from) * mix) * brightness).round() as u8
        };
        Color::Rgb(channel(0), channel(1), channel(2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_runs_from_first_stop_to_last() {
        assert_eq!(Palette::Moon.colour(0.0, 1.0), Color::Rgb(85, 95, 115));
        assert_eq!(Palette::Moon.colour(1.0, 1.0), Color::Rgb(225, 230, 240));
    }

    #[test]
    fn low_glow_is_dimmer() {
        assert_eq!(Palette::Moon.colour(1.0, 0.0), Color::Rgb(34, 35, 36));
    }
}
