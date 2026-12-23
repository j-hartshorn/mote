use std::f32::consts::{PI, TAU};

use clap::ValueEnum;

use crate::{
    black_hole,
    field::{Memory, Particle, Space},
    history::History,
    incense,
    morph::Morph,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Pattern {
    /// Ribbons following a slow, winding current
    Flow,
    /// Dust hanging in still air
    Drift,
    /// A tilted spiral turning around the centre
    Orbit,
    /// Rows of gentle swell
    Waves,
    /// Soft, sparse rainfall
    Rain,
    /// Wandering lights that pulse on and off
    Fireflies,
    /// Rings of light spreading across still water
    Ripples,
    /// Two strands winding around each other
    Helix,
    /// Curtains of light rising from a swaying hem
    Borealis,
    /// A slow swell outwards, then back in
    Breathe,
    /// Lights swaying as they rise and dim
    Lanterns,
    /// A spectrogram falling down the pane, low notes on the left
    Waterfall,
    /// A spectrogram spreading from the centre, low notes at the bottom
    Halo,
    /// Rows of peaks, each showing the sound a moment before the row below
    Ridges,
    /// Reeds that grow with the loudness of each pitch
    Reeds,
    /// Swirls that slowly take on the shape of the sound
    Eddies,
    /// A stream whose bends follow the sound
    River,
    /// Sand gathering on the still lines of a vibrating plate
    Chladni,
    /// A black hole, its glowing disk bent into view by gravity
    BlackHole,
    /// Sand on a round plate, gathering into rosettes
    Mandala,
    /// A looping curve drawn by swinging pendulums
    Harmonograph,
    /// A thread of smoke that rises, then rolls over into curls
    Incense,
}

impl Pattern {
    pub fn trail_secs(self) -> f32 {
        match self {
            Self::Flow => 1.0,
            Self::Drift => 0.5,
            Self::Orbit => 0.7,
            Self::Waves => 0.6,
            Self::Rain => 0.5,
            Self::Fireflies => 0.4,
            Self::Ripples => 0.5,
            Self::Helix => 0.5,
            Self::Borealis => 1.0,
            Self::Breathe => 0.8,
            Self::Lanterns => 0.7,
            Self::Waterfall => 0.6,
            Self::Halo => 0.4,
            Self::Ridges => 0.3,
            Self::Reeds => 0.8,
            Self::Eddies => 1.2,
            Self::River => 1.0,
            Self::Chladni => 0.5,
            Self::BlackHole => 0.7,
            Self::Mandala => 0.5,
            Self::Harmonograph => 0.6,
            Self::Incense => 0.9,
        }
    }

    // Long trails cover more of the canvas, so those patterns need fewer particles.
    pub fn crowding(self) -> f32 {
        match self {
            Self::Flow => 0.5,
            Self::Drift => 1.0,
            Self::Orbit => 0.8,
            Self::Waves => 0.9,
            Self::Rain => 0.35,
            Self::Fireflies => 1.0,
            Self::Ripples => 7.0,
            Self::Helix => 0.8,
            Self::Borealis => 3.0,
            Self::Breathe => 0.8,
            Self::Lanterns => 0.5,
            Self::Waterfall => 6.0,
            Self::Halo => 14.0,
            Self::Ridges => 5.0,
            Self::Reeds => 4.0,
            Self::Eddies => 0.6,
            Self::River => 0.6,
            Self::Chladni => 3.0,
            Self::BlackHole => 4.0,
            Self::Mandala => 3.0,
            Self::Harmonograph => 2.0,
            Self::Incense => 3.0,
        }
    }

    /// The share of particles still seen when the music is at its quietest.
    pub fn quietest_share(self) -> f32 {
        match self {
            _ if self.draws_sound() => 1.0,
            Self::Chladni | Self::Mandala | Self::Harmonograph => 0.6,
            _ => 0.35,
        }
    }

    /// Whether the pattern is itself a picture of the sound, coloured by loudness.
    pub fn draws_sound(self) -> bool {
        matches!(
            self,
            Self::Waterfall
                | Self::Halo
                | Self::Ridges
                | Self::Reeds
                | Self::BlackHole
                | Self::Incense
        )
    }

    /// Dots per second.
    pub fn velocity(self, particle: &Particle, space: Space, memory: &Memory) -> (f32, f32) {
        let Particle {
            x, y, depth, phase, ..
        } = *particle;
        let Space {
            width,
            height,
            time,
        } = space;
        let (nx, ny) = space.centred(particle);
        let Memory { history, morph, .. } = memory;
        match self {
            Self::Flow => {
                let (vx, vy) = current(x, y, space, 90.0);
                let pace = 9.0 + 7.0 * depth;
                (vx * pace, vy * pace)
            }
            Self::Drift => {
                let (vx, vy) = current(x, y, space, 140.0);
                let pace = 1.0 + 3.0 * depth;
                (vx * pace + phase.cos(), vy * pace + phase.sin())
            }
            Self::Orbit => {
                let turn = 0.06 / (0.2 + nx.hypot(ny));
                (-ny * width * turn, nx * height * turn)
            }
            Self::Waves => {
                let rows = wave_rows(height);
                let row = (y / height * rows).floor();
                let swell = (x * 0.045 + time * 0.5 + row).sin()
                    + 0.6 * (x * 0.021 - time * 0.3 + row * 2.0).sin();
                let target = (row + 0.5) / rows * height + swell * 5.0 + (depth - 0.5) * 8.0;
                (3.0 + 4.0 * depth, ((target - y) * 1.2).clamp(-6.0, 6.0))
            }
            Self::Rain => ((time * 0.2 + phase).sin(), 9.0 + 20.0 * depth),
            Self::Fireflies => {
                let heading = phase + time * (0.2 + 0.3 * depth) * phase.cos().signum();
                let (vx, vy) = current(x, y, space, 140.0);
                (
                    vx * 2.0 + heading.cos() * 3.0,
                    vy * 2.0 + heading.sin() * 3.0,
                )
            }
            Self::Ripples => {
                let (vx, vy) = current(x, y, space, 140.0);
                (vx * 0.6, vy * 0.6)
            }
            Self::Helix => {
                let columns = helix_columns(width);
                let column = (x / width * columns).floor();
                let radius = width / columns * 0.32;
                let target = (column + 0.5) / columns * width
                    + radius * helix_angle(particle, time).sin()
                    + (depth - 0.5) * 6.0;
                (((target - x) * 1.5).clamp(-14.0, 14.0), -1.0 - 2.0 * depth)
            }
            Self::Borealis => ((time * 0.15 + phase).sin(), -4.0 - 7.0 * depth),
            Self::Breathe => {
                // Fades to nothing at the edges, so nothing is pushed across them.
                let breath = 0.055 * (time * 0.45).cos();
                (
                    width * ((TAU * nx).sin() * breath - ny * 0.05),
                    height * ((TAU * ny).sin() * breath + nx * 0.05),
                )
            }
            Self::Lanterns => (
                3.0 * (time * (0.3 + 0.3 * depth) + phase).sin(),
                -3.0 - 6.0 * depth,
            ),
            Self::Waterfall => (0.0, FALL_SPEED),
            Self::Halo => {
                let (vx, vy) = current(x, y, space, 140.0);
                (vx * 0.4, vy * 0.4)
            }
            Self::Ridges => {
                let peak = ridge_level(particle, space, history) * (RIDGE_SPACING - 4.0);
                let rows = ridge_rows(height);
                let base = ((y / height * rows).floor() + 1.0) / rows * height - 2.0;
                let target = base - peak + (depth - 0.5) * 1.5;
                (1.0, ((target - y) * 3.0).clamp(-12.0, 12.0))
            }
            Self::Reeds => (0.0, -2.0 - 4.0 * depth),
            Self::Eddies => {
                let (vx, vy) = morph.eddies(x, y, space);
                let pace = 8.0 + 6.0 * depth;
                (vx * pace, vy * pace)
            }
            Self::River => {
                let (vx, vy) = morph.meander(x, y, space);
                (vx * 8.0, vy * 8.0 + 11.0)
            }
            Self::Chladni => sand_drift(morph.to_still_line(x, y, space)),
            Self::Mandala => sand_drift(morph.to_still_rosette(x, y, space)),
            Self::BlackHole => glide(particle, space, |space| black_hole::place(particle, space)),
            Self::Incense => glide(particle, space, |space| incense::place(particle, space)),
            Self::Harmonograph => glide(particle, space, |space| on_curve(particle, space, morph)),
        }
    }

    /// Brightness from 0 to 1.
    pub fn shimmer(self, particle: &Particle, space: Space, memory: &Memory) -> f32 {
        let Particle {
            x, y, depth, phase, ..
        } = *particle;
        let Space {
            width,
            height,
            time,
        } = space;
        let Memory { history, morph, .. } = memory;
        match self {
            Self::Orbit => {
                let (nx, ny) = space.centred(particle);
                let arms = (2.0 * ny.atan2(nx) + 11.0 * nx.hypot(ny) - time * 0.15).sin();
                0.55 + 0.45 * arms
            }
            Self::Fireflies => {
                let pulse = (time * (0.5 + 0.6 * depth) + phase).sin();
                pulse.max(0.0).powi(2)
            }
            Self::Ripples => ripples(x, y, space),
            Self::BlackHole => {
                black_hole::light(particle, space, history)
                    * arrival(particle, black_hole::place(particle, space))
            }
            Self::Incense => {
                incense::light(particle, space, history)
                    * arrival(particle, incense::place(particle, space))
            }
            Self::Harmonograph => arrival(particle, on_curve(particle, space, morph)),
            Self::Helix => 0.6 + 0.4 * helix_angle(particle, time).cos(),
            Self::Borealis => {
                let sway = (x * 0.035 + time * 0.12).sin() + 0.5 * (x * 0.08 - time * 0.2).sin();
                let hem = height * (0.72 + 0.09 * sway);
                let above = (hem - y) / (height * 0.5);
                if above < 0.0 {
                    return 0.0;
                }
                let rays = 0.6 + 0.4 * (x * 0.16 + sway * 2.0 + time * 0.25).sin();
                (above * 12.0).min(1.0) * (1.0 - above).max(0.0) * rays
            }
            Self::Waterfall => 0.1 + 0.9 * history.level(y / FALL_SPEED, x / width).powi(2),
            Self::Halo => {
                let (dx, dy) = (x - width / 2.0, y - height / 2.0);
                let pitch = dx.abs().atan2(dy) / PI;
                0.1 + 0.9 * history.level(dx.hypot(dy) / FALL_SPEED, pitch).powi(2)
            }
            Self::Ridges => 0.3 + 0.7 * ridge_level(particle, space, history),
            Self::Reeds => {
                let up = 1.0 - y / height;
                let tip = 0.06 + 0.8 * history.level(0.0, x / width);
                let inside = ((tip - up) / 0.08).clamp(0.0, 1.0);
                inside * (0.25 + 0.75 * up / tip)
            }
            Self::Lanterns => {
                let flicker = 0.85 + 0.15 * (time * (0.8 + depth) + phase).sin();
                (0.25 + 0.75 * y / height) * flicker
            }
            Self::Flow
            | Self::Drift
            | Self::Waves
            | Self::Rain
            | Self::Breathe
            | Self::Eddies
            | Self::River
            | Self::Chladni
            | Self::Mandala => 1.0,
        }
    }
}

const FALL_SPEED: f32 = 12.0;
const RIDGE_SPACING: f32 = 20.0;

fn ridge_rows(height: f32) -> f32 {
    (height / RIDGE_SPACING).floor().max(1.0)
}

fn ridge_level(particle: &Particle, space: Space, history: &History) -> f32 {
    const ROW_DELAY_SECS: f32 = 0.6;
    let rows = ridge_rows(space.height);
    let rows_behind = rows - 1.0 - (particle.y / space.height * rows).floor();
    let across = particle.x / space.width;
    let taper = (across * PI).sin();
    taper * history.level(rows_behind * ROW_DELAY_SECS, across)
}

fn sand_drift((dx, dy): (f32, f32)) -> (f32, f32) {
    let pace = 7.0 / (7.0 + dx.hypot(dy));
    (dx * pace, dy * pace)
}

/// Follows a moving place, for patterns that say where a particle belongs.
fn glide(particle: &Particle, space: Space, place: impl Fn(Space) -> (f32, f32)) -> (f32, f32) {
    const TOP_SPEED: f32 = 35.0;
    const LOOK_AHEAD_SECS: f32 = 0.03;
    let now = place(space);
    let soon = place(Space {
        time: space.time + LOOK_AHEAD_SECS,
        ..space
    });
    let keep_up = |now: f32, soon: f32, at: f32| (soon - now) / LOOK_AHEAD_SECS + (now - at) * 4.0;
    let (vx, vy) = (
        keep_up(now.0, soon.0, particle.x),
        keep_up(now.1, soon.1, particle.y),
    );
    let pace = (TOP_SPEED / vx.hypot(vy).max(0.01)).min(1.0);
    (vx * pace, vy * pace)
}

/// Keeps particles dark until they're nearly where they belong.
fn arrival(particle: &Particle, place: (f32, f32)) -> f32 {
    let away = (place.0 - particle.x).hypot(place.1 - particle.y);
    (-(away - 2.0).max(0.0) / 1.2).exp()
}

fn on_curve(particle: &Particle, space: Space, morph: &Morph) -> (f32, f32) {
    let strand = (particle.depth * 6.0).floor();
    let (across, down) = morph.pendulums(particle.phase + space.time * 0.03);
    let size = 1.0 - 0.05 * strand;
    (
        space.width * (0.5 + 0.47 * size * across),
        space.height * (0.5 + 0.47 * size * down),
    )
}

fn wave_rows(height: f32) -> f32 {
    (height / 30.0).floor().max(1.0)
}

fn helix_columns(width: f32) -> f32 {
    (width / 130.0).round().max(1.0)
}

fn helix_angle(particle: &Particle, time: f32) -> f32 {
    let strand = if particle.phase < PI { 0.0 } else { PI };
    particle.y * TAU / 110.0 + time * 0.3 + strand
}

/// Drops land in turn at scattered spots, each sending out a ring that fades as it widens.
fn ripples(x: f32, y: f32, space: Space) -> f32 {
    const LIFE_SECS: f32 = 10.0;
    const RING_SPEED: f32 = 9.0;
    const DOTS_PER_DROP: f32 = 6000.0;

    let drops = (space.width * space.height / DOTS_PER_DROP).clamp(2.0, 12.0) as usize;
    let light: f32 = (0..drops)
        .map(|drop| {
            let turns = space.time / LIFE_SECS + drop as f32 / drops as f32;
            let seed = turns.floor() * 12.0 + drop as f32;
            let (drop_x, drop_y) = (
                (seed * 0.618_034).fract() * space.width,
                (seed * 0.754_878).fract() * space.height,
            );
            let age = turns.fract();
            let from_ring = (x - drop_x).hypot(y - drop_y) - age * LIFE_SECS * RING_SPEED;
            (-(from_ring / 4.0).powi(2)).exp() * (1.0 - age).sqrt()
        })
        .sum();
    (0.05 + light).min(1.0)
}

/// A swirling flow of roughly unit speed. Each term is a shear wave, so the sum has no
/// sources or sinks, and each repeats exactly across the canvas, so particles never clump.
fn current(x: f32, y: f32, space: Space, wavelength: f32) -> (f32, f32) {
    let Space {
        width,
        height,
        time,
    } = space;
    const WAVES: [(f32, f32, f32); 4] = [
        (0.96, 0.28, 0.11),
        (-0.59, 1.16, -0.08),
        (0.43, -0.43, 0.05),
        (0.08, 0.79, 0.07),
    ];
    let mut flow = (0.0, 0.0);
    for (across, down, drift) in WAVES {
        let across = (across * width / wavelength).round();
        let down = (down * height / wavelength).round();
        let (kx, ky) = (across / width, down / height);
        let length = kx.hypot(ky);
        if length == 0.0 {
            continue;
        }
        let wave = ((x * kx + y * ky + time * drift) * TAU).cos();
        flow.0 += ky / length * wave * 0.7;
        flow.1 -= kx / length * wave * 0.7;
    }
    flow
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{canvas::Canvas, field::Field};
    use crate::{palette::Palette, sound::Sound};
    use ratatui::{
        buffer::{Buffer, Cell},
        layout::Rect,
        style::Color,
    };

    fn settled(pattern: Pattern, seconds: f32) -> (Vec<Particle>, Space, Memory) {
        const DT: f32 = 1.0 / 30.0;
        fastrand::seed(7);
        let mut canvas = Canvas::default();
        canvas.resize(40, 50);
        let (width, height) = canvas.size();
        let mut field = Field::default();
        field.resize(width, height);
        for _ in 0..(seconds / DT) as usize {
            field.step(pattern, 0.02, DT, None, &mut canvas);
        }
        field.into_parts()
    }

    #[test]
    fn free_flowing_patterns_keep_the_canvas_evenly_filled() {
        for pattern in Pattern::value_variants() {
            if matches!(
                pattern,
                Pattern::Waves
                    | Pattern::Helix
                    | Pattern::Breathe
                    | Pattern::Chladni
                    | Pattern::BlackHole
                    | Pattern::Mandala
                    | Pattern::Harmonograph
                    | Pattern::Incense
            ) {
                continue;
            }
            let (particles, space, _) = settled(*pattern, 120.0);
            let mut quadrants = [0usize; 4];
            for particle in &particles {
                let right = usize::from(particle.x > space.width / 2.0);
                let below = usize::from(particle.y > space.height / 2.0);
                quadrants[right + 2 * below] += 1;
            }
            let fair_share = particles.len() / 4;
            assert!(
                quadrants.iter().all(|&count| count > fair_share / 2),
                "{pattern:?}: {quadrants:?}"
            );
        }
    }

    #[test]
    fn particles_do_not_pile_up_where_the_canvas_wraps() {
        for pattern in [
            Pattern::Flow,
            Pattern::Drift,
            Pattern::Fireflies,
            Pattern::Ripples,
            Pattern::Eddies,
            Pattern::River,
        ] {
            let (particles, space, _) = settled(pattern, 120.0);
            let margin = 4.0;
            let near_edge = particles.iter().filter(|particle| {
                particle.x < margin
                    || particle.x > space.width - margin
                    || particle.y < margin
                    || particle.y > space.height - margin
            });
            let inner = (space.width - 2.0 * margin) * (space.height - 2.0 * margin);
            let edge_share = 1.0 - inner / (space.width * space.height);
            let expected = particles.len() as f32 * edge_share;
            let count = near_edge.count() as f32;
            assert!(count < expected * 1.6, "{pattern:?}: {count} of {expected}");
        }
    }

    #[test]
    fn waves_leave_clear_water_between_rows() {
        let (particles, space, _) = settled(Pattern::Waves, 30.0);
        let spacing = space.height / wave_rows(space.height);
        let between_rows = particles.iter().filter(|particle| {
            let offset = particle.y % spacing;
            offset < 2.0 || offset > spacing - 2.0
        });
        let evenly_spread = particles.len() as f32 * 4.0 / spacing;
        assert!((between_rows.count() as f32) < evenly_spread / 2.0);
    }

    #[test]
    fn every_pattern_stays_calm() {
        for pattern in Pattern::value_variants() {
            let (particles, space, memory) = settled(*pattern, 20.0);
            for particle in &particles {
                let (vx, vy) = pattern.velocity(particle, space, &memory);
                assert!(vx.hypot(vy) < 40.0, "{pattern:?}: {vx} {vy}");
                let glow = pattern.shimmer(particle, space, &memory);
                assert!((0.0..=1.0).contains(&glow), "{pattern:?}: {glow}");
            }
        }
    }

    /// How much cells jerk between brighter and darker from one frame to the next, out of 255.
    fn flicker(pattern: Pattern) -> f32 {
        const DT: f32 = 1.0 / 30.0;
        fastrand::seed(7);
        let area = Rect::new(0, 0, 50, 60);
        let mut canvas = Canvas::default();
        canvas.resize(area.width, area.height);
        let (width, height) = canvas.size();
        let mut field = Field::default();
        field.resize(width, height);
        let mut frames: Vec<Vec<f32>> = Vec::new();
        for frame in 0..500 {
            let sound = Sound::idle(frame as f32 * DT * 6.0);
            field.step(pattern, 0.012, DT, Some(sound), &mut canvas);
            canvas.settle(DT, pattern.trail_secs());
            if frame >= 440 {
                let mut buffer = Buffer::empty(area);
                canvas.draw(Palette::Moon, area, &mut buffer);
                let brightness = |cell: &Cell| match cell.fg {
                    Color::Rgb(_, green, _) => f32::from(green),
                    _ => 0.0,
                };
                frames.push(buffer.content.iter().map(brightness).collect());
            }
        }
        let (mut jerk, mut lit) = (0.0, 0.0);
        for window in frames.windows(3) {
            for ((before, now), after) in window[0].iter().zip(&window[1]).zip(&window[2]) {
                if *now > 0.0 {
                    jerk += (before - 2.0 * now + after).abs();
                    lit += 1.0;
                }
            }
        }
        jerk / lit
    }

    #[test]
    fn loud_music_does_not_make_dense_patterns_flicker() {
        for pattern in Pattern::value_variants() {
            let flicker = flicker(*pattern);
            assert!(flicker < 7.5, "{pattern:?}: {flicker}");
        }
    }
}
