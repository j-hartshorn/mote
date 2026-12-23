use clap::ValueEnum;
use ratatui::style::Color;

const STOPS: usize = 8;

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
    Garnet,
    Nebula,
    Patina,
    Rainbow,
    Peacock,
    Reef,
    Vapour,
}

impl Palette {
    fn stops(self) -> [[u8; 3]; STOPS] {
        match self {
            Self::Aurora => [
                [125, 85, 175],
                [90, 95, 185],
                [65, 120, 195],
                [55, 155, 185],
                [65, 185, 160],
                [110, 210, 140],
                [165, 228, 150],
                [215, 240, 185],
            ],
            Self::Ocean => [
                [50, 65, 140],
                [45, 90, 165],
                [45, 120, 185],
                [55, 150, 195],
                [75, 178, 200],
                [115, 203, 205],
                [165, 222, 215],
                [215, 238, 230],
            ],
            Self::Dusk => [
                [75, 75, 150],
                [110, 80, 165],
                [150, 90, 170],
                [185, 100, 165],
                [215, 120, 150],
                [235, 150, 140],
                [245, 182, 145],
                [250, 215, 170],
            ],
            Self::Ember => [
                [110, 45, 70],
                [150, 50, 60],
                [190, 65, 50],
                [218, 92, 50],
                [235, 125, 60],
                [245, 160, 80],
                [248, 195, 115],
                [250, 225, 165],
            ],
            Self::Forest => [
                [40, 80, 85],
                [45, 105, 90],
                [60, 130, 90],
                [90, 152, 90],
                [130, 172, 95],
                [170, 190, 110],
                [205, 205, 135],
                [232, 222, 175],
            ],
            Self::Sakura => [
                [110, 90, 145],
                [145, 100, 155],
                [180, 112, 160],
                [210, 130, 165],
                [230, 155, 178],
                [240, 180, 192],
                [246, 205, 208],
                [248, 228, 222],
            ],
            Self::Sand => [
                [105, 85, 95],
                [135, 102, 95],
                [162, 122, 98],
                [185, 145, 108],
                [205, 167, 125],
                [220, 188, 148],
                [232, 207, 175],
                [242, 226, 205],
            ],
            Self::Moon => [
                [70, 80, 115],
                [92, 104, 138],
                [116, 130, 160],
                [142, 156, 180],
                [168, 181, 198],
                [193, 203, 214],
                [216, 221, 224],
                [238, 236, 228],
            ],
            Self::Garnet => [
                [70, 15, 30],
                [105, 20, 35],
                [140, 25, 40],
                [172, 35, 48],
                [200, 55, 62],
                [218, 88, 88],
                [232, 130, 122],
                [245, 180, 168],
            ],
            Self::Nebula => [
                [60, 45, 120],
                [90, 55, 155],
                [125, 65, 180],
                [165, 80, 190],
                [200, 105, 195],
                [222, 140, 205],
                [228, 180, 225],
                [225, 215, 245],
            ],
            Self::Patina => [
                [95, 55, 45],
                [135, 78, 55],
                [165, 105, 75],
                [160, 135, 105],
                [125, 160, 135],
                [120, 185, 165],
                [155, 210, 190],
                [205, 235, 215],
            ],
            Self::Rainbow => [
                [95, 60, 160],
                [60, 95, 200],
                [40, 140, 185],
                [70, 175, 110],
                [165, 190, 70],
                [240, 180, 70],
                [250, 178, 150],
                [250, 195, 215],
            ],
            Self::Peacock => [
                [15, 75, 85],
                [20, 105, 120],
                [45, 120, 175],
                [95, 120, 210],
                [150, 125, 215],
                [205, 140, 185],
                [235, 175, 125],
                [248, 215, 130],
            ],
            Self::Reef => [
                [20, 80, 95],
                [30, 110, 120],
                [50, 142, 138],
                [105, 170, 140],
                [185, 180, 125],
                [232, 172, 125],
                [250, 180, 150],
                [252, 212, 195],
            ],
            Self::Vapour => [
                [130, 50, 120],
                [175, 70, 145],
                [205, 100, 165],
                [195, 135, 195],
                [165, 165, 215],
                [130, 190, 225],
                [140, 215, 230],
                [190, 238, 240],
            ],
        }
    }

    /// The colours that make up the gradient, darkest first.
    pub fn swatch(self) -> [Color; STOPS] {
        self.stops()
            .map(|[red, green, blue]| Color::Rgb(red, green, blue))
    }

    /// `tone` picks a point along the gradient, `glow` fades it towards black. Both are 0 to 1.
    pub fn colour(self, tone: f32, glow: f32) -> Color {
        let stops = self.stops();
        let position = tone.clamp(0.0, 1.0) * (STOPS - 1) as f32;
        let index = (position as usize).min(STOPS - 2);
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
        assert_eq!(Palette::Moon.colour(0.0, 1.0), Color::Rgb(70, 80, 115));
        assert_eq!(Palette::Moon.colour(1.0, 1.0), Color::Rgb(238, 236, 228));
    }

    #[test]
    fn low_glow_is_dimmer() {
        assert_eq!(Palette::Moon.colour(1.0, 0.0), Color::Rgb(36, 35, 34));
    }

    #[test]
    fn every_gradient_brightens_so_louder_sound_looks_louder() {
        for palette in Palette::value_variants() {
            let luminance = palette.stops().map(|[red, green, blue]| {
                0.2126 * f32::from(red) + 0.7152 * f32::from(green) + 0.0722 * f32::from(blue)
            });
            assert!(luminance.is_sorted(), "{palette:?}: {luminance:?}");
        }
    }
}
