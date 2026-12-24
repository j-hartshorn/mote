use std::f32::consts::TAU;

use crate::{
    fast_math,
    field::{Space, sin_x4_fast},
    morph::Morph,
};

const LOOPS: f32 = 6.0;
const PACE: f32 = 0.06;

const SIZES: [f32; 4] = [0.7, 0.3, 0.7, 0.3];
// Slightly off whole numbers, so the line never closes and each loop lands beside the last.
const BEATS: [f32; 4] = [1.0, 3.04, 2.03, 0.97];
const WAVES: [usize; 4] = [4, 7, 9, 12];

/// One endless line drawn by four swinging pendulums, two across then two down. Particles share out a
/// window that slides along it, so old loops fade as new ones are drawn.
pub struct HarmonographFrame {
    swings: [f32; 4],
    centre: (f32, f32),
    scale: (f32, f32),
}

impl HarmonographFrame {
    pub fn new(space: Space, morph: &Morph) -> Self {
        let travelled = f64::from(space.time) * f64::from(PACE);
        Self {
            swings: [0, 1, 2, 3].map(|swing| {
                let swung = travelled * f64::from(BEATS[swing]) % f64::from(TAU);
                swung as f32 + morph.swing(WAVES[swing])
            }),
            centre: (space.width * 0.5, space.height * 0.5),
            scale: (space.width * 0.47, space.height * 0.47),
        }
    }

    #[inline(always)]
    pub fn place(&self, phase: f32) -> (f32, f32) {
        let (sines, _) = fast_math::sin_cos_x4(self.angles(phase));
        self.on_canvas(sines)
    }

    #[inline(always)]
    pub fn place_x4(&self, phases: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        let angles = phases.map(|phase| self.angles(phase));
        let sines = [0, 1, 2, 3].map(|swing| sin_x4_fast(angles.map(|angles| angles[swing])));
        let places = [0, 1, 2, 3].map(|lane| self.on_canvas(sines.map(|sines| sines[lane])));
        (places.map(|(x, _)| x), places.map(|(_, y)| y))
    }

    #[inline(always)]
    fn angles(&self, phase: f32) -> [f32; 4] {
        let along = phase * LOOPS;
        [0, 1, 2, 3].map(|swing| along * BEATS[swing] + self.swings[swing])
    }

    #[inline(always)]
    fn on_canvas(&self, sines: [f32; 4]) -> (f32, f32) {
        let [a, b, c, d] = [0, 1, 2, 3].map(|swing| SIZES[swing] * sines[swing]);
        (
            self.centre.0 + self.scale.0 * (a + b),
            self.centre.1 + self.scale.1 * (c + d),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::Sound;

    const SPACE: Space = Space {
        width: 240.0,
        height: 160.0,
        time: 0.0,
        clock: 0.0,
    };

    fn phases() -> impl Iterator<Item = f32> {
        (0..2000).map(|step| step as f32 / 2000.0 * TAU)
    }

    fn apart(a: (f32, f32), b: (f32, f32)) -> f32 {
        (a.0 - b.0).hypot(a.1 - b.1)
    }

    #[test]
    fn each_loop_lands_beside_the_last() {
        let frame = HarmonographFrame::new(SPACE, &Morph::default());
        let gaps: Vec<f32> = phases()
            .map(|phase| apart(frame.place(phase), frame.place(phase + TAU / LOOPS)))
            .collect();
        let average = gaps.iter().sum::<f32>() / gaps.len() as f32;
        assert!((4.0..20.0).contains(&average), "{average}");
    }

    #[test]
    fn particles_follow_the_line_while_it_barely_moves() {
        let mut morph = Morph::default();
        for second in 0..3600 {
            let time = second as f32;
            let now = HarmonographFrame::new(Space { time, ..SPACE }, &morph);
            morph.follow(1.0, &Sound::idle(time).loudness);
            let time = time + 1.0;
            let soon = HarmonographFrame::new(Space { time, ..SPACE }, &morph);
            for phase in phases().step_by(20) {
                let strayed = apart(soon.place(phase), now.place(phase + PACE / LOOPS));
                assert!(strayed < 2.0, "{strayed} at {time}");
            }
        }
    }

    #[test]
    fn four_at_a_time_matches_one_at_a_time() {
        let space = Space {
            time: 86_400.0,
            ..SPACE
        };
        let frame = HarmonographFrame::new(space, &Morph::default());
        let phases: Vec<f32> = phases().collect();
        for &four in phases.as_chunks::<4>().0 {
            let (xs, ys) = frame.place_x4(four);
            for lane in 0..4 {
                let strayed = apart((xs[lane], ys[lane]), frame.place(four[lane]));
                assert!(strayed < 0.01, "{strayed}");
            }
        }
    }
}
