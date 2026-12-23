use std::f32::consts::{PI, SQRT_2, TAU};

use crate::{field::Space, sound::Levels};

const WAVES: usize = 16;
const MORPH_SECS: f32 = 6.0;
// Primes share no common beat, so the waves never line up the same way twice in a sitting.
const PERIOD_SECS: [f32; WAVES] = [
    79.0, 73.0, 71.0, 67.0, 61.0, 59.0, 53.0, 47.0, 43.0, 41.0, 37.0, 31.0, 29.0, 23.0, 19.0, 17.0,
];
// Sand needs time to gather before the figure moves on. Must be whole, so turns wrap cleanly.
const PLATE_SLOWDOWN: f32 = 3.0;
const SILENCE: f32 = 1e-3;
const AVERAGE_STRENGTH: f32 = 0.25;
const GOLDEN_ANGLE: f32 = 2.399_963;

/// Vector fields built from waves, one for each pitch, that never stop evolving.
///
/// Sound sets how strong each wave is and how fast it turns. Strengths always add up to the same
/// energy, so sound bends the paths without changing the pace.
pub struct Morph {
    strengths: [f32; WAVES],
    turns: [f32; WAVES],
}

impl Default for Morph {
    fn default() -> Self {
        Self {
            strengths: [AVERAGE_STRENGTH; WAVES],
            turns: std::array::from_fn(|wave| (wave as f32 * 0.618).fract()),
        }
    }
}

impl Morph {
    /// Moves every wave on, and leans towards the current balance of pitches.
    pub fn follow(&mut self, dt: f32, loudness: &Levels) {
        let heard = std::array::from_fn(|wave| loudness.at(wave as f32 / (WAVES - 1) as f32));
        if magnitude(&heard) > SILENCE {
            let heard = normalised(heard);
            let rate = 1.0 - (-dt / MORPH_SECS).exp();
            self.strengths = normalised(std::array::from_fn(|wave| {
                self.strengths[wave] + (heard[wave] - self.strengths[wave]) * rate
            }));
        }
        for (wave, turn) in self.turns.iter_mut().enumerate() {
            let pace = 0.4 + 0.6 * self.strengths[wave] / AVERAGE_STRENGTH;
            *turn = (*turn + dt * pace / PERIOD_SECS[wave]) % PLATE_SLOWDOWN;
        }
    }

    /// Swirls: broad for low pitches, small for high ones. Roughly unit speed.
    pub fn eddies(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        self.shear_waves(x, y, space, |wave, wavelength| {
            let (down, across) = (wave as f32 * GOLDEN_ANGLE).sin_cos();
            (
                (across * space.width / wavelength).round(),
                (down * space.height / wavelength).round(),
            )
        })
    }

    /// Bends in a downward stream: long for low pitches, tight for high ones. Roughly unit speed.
    pub fn meander(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        self.shear_waves(x, y, space, |wave, wavelength| {
            (
                (wave % 3) as f32 - 1.0,
                (space.height / wavelength).round().max(1.0),
            )
        })
    }

    // Each wave pushes along its own crests and repeats exactly across the canvas, so
    // particles never clump.
    fn shear_waves(
        &self,
        x: f32,
        y: f32,
        space: Space,
        repeats: impl Fn(usize, f32) -> (f32, f32),
    ) -> (f32, f32) {
        let mut flow = (0.0, 0.0);
        for (wave, strength) in self.strengths.iter().enumerate() {
            let (across, down) = match repeats(wave, wavelength(wave, 200.0, 26.0)) {
                (0.0, 0.0) => (0.0, 1.0),
                repeats => repeats,
            };
            let (kx, ky) = (across / space.width, down / space.height);
            let length = kx.hypot(ky);
            let drift = self.drift(wave);
            let push = SQRT_2 * strength * ((x * kx + y * ky + drift) * TAU).cos() / length;
            flow.0 += ky * push;
            flow.1 -= kx * push;
        }
        flow
    }

    // Neighbouring waves turn in opposite directions, so the field as a whole goes nowhere.
    fn drift(&self, wave: usize) -> f32 {
        if wave.is_multiple_of(2) {
            self.turns[wave]
        } else {
            -self.turns[wave]
        }
    }

    /// Sand on a vibrating plate: the way to the nearest line that stays still.
    pub fn to_still_line(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        let (height, slope) = self.plate(x, y, space);
        downhill(height, slope)
    }

    /// Sand on round plates, as many as fit, settling into rosettes with six-fold symmetry.
    pub fn to_still_rosette(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        let from_middle = |position: f32, length: f32, across: f32| {
            let plate = length / (length / across).round().max(1.0);
            (position % plate) - plate / 2.0
        };
        let across = space.width.min(space.height);
        let (x, y) = (
            from_middle(x, space.width, across),
            from_middle(y, space.height, across),
        );
        let distance = x.hypot(y).max(0.5);
        let angle = y.atan2(x);
        let (mut height, mut outward, mut around) = (0.0, 0.0, 0.0);
        for (wave, strength) in self.strengths.iter().enumerate() {
            let strength = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            let k = TAU / wavelength(wave, across, across * 0.3);
            let (sin_out, cos_out) = (k * distance + wave as f32).sin_cos();
            let folds = (wave % 3 * 6) as f32;
            let (sin_around, cos_around) = (folds * angle).sin_cos();
            // Waves with many folds can't reach the middle of a round plate.
            let reach = (k * distance / folds.max(0.1)).powi(2);
            let (calm, calm_slope) = (
                reach / (1.0 + reach),
                2.0 * reach / distance / (1.0 + reach).powi(2),
            );
            height += strength * cos_out * calm * cos_around;
            outward += strength * cos_around * (cos_out * calm_slope - k * sin_out * calm);
            around -= strength * folds * sin_around * cos_out * calm / distance;
        }
        let (out_x, out_y) = (x / distance, y / distance);
        downhill(
            height,
            (
                outward * out_x - around * out_y,
                outward * out_y + around * out_x,
            ),
        )
    }

    /// A point on the curve drawn by four swinging pendulums, from -1 to 1 on each axis.
    pub fn pendulums(&self, along: f32) -> (f32, f32) {
        let swing = |wave: usize, beats: f32| {
            (along * beats + self.turns[wave] * TAU / PLATE_SLOWDOWN).sin()
        };
        (
            0.7 * swing(4, 1.0) + 0.3 * swing(7, 3.0),
            0.7 * swing(9, 2.0) + 0.3 * swing(12, 1.0),
        )
    }

    // Even numbers of half waves keep the figure symmetrical.
    fn plate(&self, x: f32, y: f32, space: Space) -> (f32, (f32, f32)) {
        let (mut height, mut slope) = (0.0, (0.0, 0.0));
        for (wave, strength) in self.strengths.iter().enumerate() {
            let wavelength = wavelength(wave, 170.0, 36.0);
            let (down, across) = ((wave as f32 * 0.618).fract() * PI / 2.0).sin_cos();
            let across = 2.0 * (across * space.width / wavelength).round();
            let down = 2.0 * (down * space.height / wavelength).round();
            let (kx, ky) = (across * PI / space.width, down * PI / space.height);
            let ((sin_x, cos_x), (sin_y, cos_y)) = ((x * kx).sin_cos(), (y * ky).sin_cos());
            let strength = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            height += strength * cos_x * cos_y;
            slope.0 -= strength * kx * sin_x * cos_y;
            slope.1 -= strength * ky * cos_x * sin_y;
        }
        (height, slope)
    }
}

fn downhill(height: f32, slope: (f32, f32)) -> (f32, f32) {
    let steepness = slope.0 * slope.0 + slope.1 * slope.1 + 2e-4;
    (-height * slope.0 / steepness, -height * slope.1 / steepness)
}

fn wavelength(wave: usize, longest: f32, shortest: f32) -> f32 {
    longest * (shortest / longest).powf(wave as f32 / (WAVES - 1) as f32)
}

fn magnitude(strengths: &[f32; WAVES]) -> f32 {
    strengths.iter().map(|s| s * s).sum::<f32>().sqrt()
}

fn normalised(strengths: [f32; WAVES]) -> [f32; WAVES] {
    let magnitude = magnitude(&strengths);
    strengths.map(|strength| strength / magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::Sound;

    const SPACE: Space = Space {
        width: 100.0,
        height: 240.0,
        time: 3.0,
    };

    fn after(secs: f32, loudness: Levels) -> Morph {
        let mut morph = Morph::default();
        for _ in 0..(secs * 30.0) as usize {
            morph.follow(1.0 / 30.0, &loudness);
        }
        morph
    }

    fn pace(morph: &Morph) -> f32 {
        let points = (0..100).flat_map(|x| (0..240).map(move |y| (x as f32, y as f32)));
        let energy: f32 = points
            .map(|(x, y)| {
                let (vx, vy) = morph.eddies(x, y, SPACE);
                vx * vx + vy * vy
            })
            .sum();
        (energy / (100.0 * 240.0)).sqrt()
    }

    #[test]
    fn sound_bends_the_field_without_changing_its_pace() {
        let before = Morph::default();
        let after = after(30.0, Sound::idle(40.0).loudness);
        assert_ne!(
            before.eddies(20.0, 50.0, SPACE),
            after.eddies(20.0, 50.0, SPACE)
        );
        for morph in [before, after] {
            let pace = pace(&morph);
            assert!((0.8..1.2).contains(&pace), "{pace}");
        }
    }

    #[test]
    fn a_sudden_change_of_sound_arrives_slowly() {
        let calm = Morph::default().strengths;
        let moved = |secs| {
            let now = after(secs, Sound::idle(40.0).loudness).strengths;
            magnitude(&std::array::from_fn(|wave| now[wave] - calm[wave]))
        };
        assert!(
            moved(0.5) < 0.15 * moved(60.0),
            "{} {}",
            moved(0.5),
            moved(60.0)
        );
    }

    #[test]
    fn steady_sound_never_settles_into_a_still_or_repeating_figure() {
        let steady = Sound::idle(40.0).loudness;
        let mut morph = after(60.0, steady);
        let figure = |morph: &Morph| -> Vec<bool> {
            (0..600)
                .map(|i| ((i % 20) as f32 * 5.0, (i / 20) as f32 * 8.0))
                .map(|(x, y)| morph.plate(x, y, SPACE).0 > 0.0)
                .collect()
        };
        let first = figure(&morph);
        for step in 1..=60 {
            for _ in 0..300 {
                morph.follow(1.0 / 30.0, &steady);
            }
            let changed = figure(&morph)
                .iter()
                .zip(&first)
                .filter(|(now, then)| now != then)
                .count();
            assert!(changed > 30, "after {}s: {changed} of 600", step * 10);
        }
    }

    #[test]
    fn silence_keeps_the_balance_it_last_heard() {
        let silent = after(60.0, Levels::default());
        assert_eq!(silent.strengths, Morph::default().strengths);
    }
}
