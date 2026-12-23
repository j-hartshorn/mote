use std::f32::consts::{FRAC_PI_2, PI, TAU};

use clap::ValueEnum;

use crate::{
    black_hole::{self, BlackHoleFrame},
    canvas::Canvas,
    fast_math,
    field::{Memory, Particle, Space, step_lit_x4, step_sound_drawn, step_sound_drawn_x4},
    history::History,
    incense::{self, IncenseFrame},
    morph::Morph,
    sound::Sound,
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

    /// Hoisted per-pattern particle step loop with fused `(velocity, shimmer)` evaluation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_particles(
        self,
        particles: &mut [Particle],
        space: Space,
        memory: &Memory,
        dt: f32,
        share: f32,
        sound: Option<Sound>,
        canvas: &mut Canvas,
    ) {
        if particles.is_empty() {
            return;
        }
        let Space {
            width,
            height,
            time,
        } = space;
        let inv_w = 1.0 / width;
        let inv_h = 1.0 / height;
        let Memory { history, morph, .. } = memory;

        match self {
            Self::Flow => {
                let current = CurrentFrame::new(space, 90.0, 1.0);
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let (mut vx, mut vy) = current.eval_x4(
                            [ps[0].x, ps[1].x, ps[2].x, ps[3].x],
                            [ps[0].y, ps[1].y, ps[2].y, ps[3].y],
                        );
                        for i in 0..4 {
                            let pace = 9.0 + 7.0 * ps[i].depth;
                            vx[i] *= pace;
                            vy[i] *= pace;
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let (vx, vy) = current.eval(p.x, p.y);
                        let pace = 9.0 + 7.0 * p.depth;
                        (vx * pace, vy * pace, 1.0)
                    },
                );
            }
            Self::Drift => {
                let current = CurrentFrame::new(space, 140.0, 1.0);
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let (mut vx, mut vy) = current.eval_x4(
                            [ps[0].x, ps[1].x, ps[2].x, ps[3].x],
                            [ps[0].y, ps[1].y, ps[2].y, ps[3].y],
                        );
                        let (sp, cp) = fast_math::sin_cos_x4([
                            ps[0].phase,
                            ps[1].phase,
                            ps[2].phase,
                            ps[3].phase,
                        ]);
                        for i in 0..4 {
                            let pace = 1.0 + 3.0 * ps[i].depth;
                            vx[i] = vx[i] * pace + cp[i];
                            vy[i] = vy[i] * pace + sp[i];
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let (vx, vy) = current.eval(p.x, p.y);
                        let pace = 1.0 + 3.0 * p.depth;
                        let (sp, cp) = fast_math::sin_cos(p.phase);
                        (vx * pace + cp, vy * pace + sp, 1.0)
                    },
                );
            }
            Self::Orbit => {
                let w_turn = width * 0.06;
                let h_turn = height * 0.06;
                let t_arm = time * 0.15;
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        let mut angles = [0.0; 4];
                        for i in 0..4 {
                            let nx = ps[i].x * inv_w - 0.5;
                            let ny = ps[i].y * inv_h - 0.5;
                            let r = (nx * nx + ny * ny).sqrt();
                            let inv_denom = 1.0 / (0.2 + r);
                            vx[i] = -ny * w_turn * inv_denom;
                            vy[i] = nx * h_turn * inv_denom;
                            angles[i] = 2.0 * fast_math::atan2(ny, nx) + 11.0 * r - t_arm;
                        }
                        let (arms, _) = fast_math::sin_cos_x4(angles);
                        let shimmer = [
                            0.55 + 0.45 * arms[0],
                            0.55 + 0.45 * arms[1],
                            0.55 + 0.45 * arms[2],
                            0.55 + 0.45 * arms[3],
                        ];
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let nx = p.x * inv_w - 0.5;
                        let ny = p.y * inv_h - 0.5;
                        let r = (nx * nx + ny * ny).sqrt();
                        let inv_denom = 1.0 / (0.2 + r);
                        let vx = -ny * w_turn * inv_denom;
                        let vy = nx * h_turn * inv_denom;
                        let shimmer = if visible {
                            let angle = 2.0 * fast_math::atan2(ny, nx) + 11.0 * r - t_arm;
                            0.55 + 0.45 * fast_math::sin_cos(angle).0
                        } else {
                            0.0
                        };
                        (vx, vy, shimmer)
                    },
                );
            }
            Self::Waves => {
                let rows = wave_rows(height);
                let rows_over_h = rows * inv_h;
                let row_h = height / rows;
                let t1 = time * 0.5;
                let t2 = -time * 0.3;
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut row = [0.0; 4];
                        let mut a1 = [0.0; 4];
                        let mut a2 = [0.0; 4];
                        for i in 0..4 {
                            let r = (ps[i].y * rows_over_h).floor();
                            row[i] = r;
                            a1[i] = ps[i].x * 0.045 + t1 + r;
                            a2[i] = ps[i].x * 0.021 + t2 + r * 2.0;
                        }
                        let (s1, _) = fast_math::sin_cos_x4(a1);
                        let (s2, _) = fast_math::sin_cos_x4(a2);
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        for i in 0..4 {
                            let swell = s1[i] + 0.6 * s2[i];
                            let target = (row[i] + 0.5) * row_h
                                + swell * 5.0
                                + (ps[i].depth - 0.5) * 8.0;
                            vx[i] = 3.0 + 4.0 * ps[i].depth;
                            vy[i] = ((target - ps[i].y) * 1.2).clamp(-6.0, 6.0);
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let row = (p.y * rows_over_h).floor();
                        let swell = fast_math::sin_cos(p.x * 0.045 + t1 + row).0
                            + 0.6 * fast_math::sin_cos(p.x * 0.021 + t2 + row * 2.0).0;
                        let target = (row + 0.5) * row_h + swell * 5.0 + (p.depth - 0.5) * 8.0;
                        (
                            3.0 + 4.0 * p.depth,
                            ((target - p.y) * 1.2).clamp(-6.0, 6.0),
                            1.0,
                        )
                    },
                );
            }
            Self::Rain => {
                let t_rain = time * 0.2;
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let (vx, _) = fast_math::sin_cos_x4([
                            t_rain + ps[0].phase,
                            t_rain + ps[1].phase,
                            t_rain + ps[2].phase,
                            t_rain + ps[3].phase,
                        ]);
                        let vy = [
                            9.0 + 20.0 * ps[0].depth,
                            9.0 + 20.0 * ps[1].depth,
                            9.0 + 20.0 * ps[2].depth,
                            9.0 + 20.0 * ps[3].depth,
                        ];
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        (
                            fast_math::sin_cos(t_rain + p.phase).0,
                            9.0 + 20.0 * p.depth,
                            1.0,
                        )
                    },
                );
            }
            Self::Fireflies => {
                let current = CurrentFrame::new(space, 140.0, 2.0);
                const THREE_FRAC_PI_2: f32 = 3.0 * FRAC_PI_2;
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let (mut vx, mut vy) = current.eval_x4(
                            [ps[0].x, ps[1].x, ps[2].x, ps[3].x],
                            [ps[0].y, ps[1].y, ps[2].y, ps[3].y],
                        );
                        let mut headings = [0.0; 4];
                        let mut pulse_args = [0.0; 4];
                        for i in 0..4 {
                            let sign = if ps[i].phase < FRAC_PI_2 || ps[i].phase > THREE_FRAC_PI_2 {
                                1.0
                            } else {
                                -1.0
                            };
                            headings[i] = ps[i].phase + time * (0.2 + 0.3 * ps[i].depth) * sign;
                            pulse_args[i] = time * (0.5 + 0.6 * ps[i].depth) + ps[i].phase;
                        }
                        let (sh, ch) = fast_math::sin_cos_x4(headings);
                        let (pulses, _) = fast_math::sin_cos_x4(pulse_args);
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            vx[i] += ch[i] * 3.0;
                            vy[i] += sh[i] * 3.0;
                            let pulse = pulses[i];
                            shimmer[i] = if pulse > 0.0 { pulse * pulse } else { 0.0 };
                        }
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let sign = if p.phase < FRAC_PI_2 || p.phase > THREE_FRAC_PI_2 {
                            1.0
                        } else {
                            -1.0
                        };
                        let heading = p.phase + time * (0.2 + 0.3 * p.depth) * sign;
                        let (sh, ch) = fast_math::sin_cos(heading);
                        let (vx, vy) = current.eval(p.x, p.y);
                        let shimmer = if visible {
                            let pulse = fast_math::sin_cos(time * (0.5 + 0.6 * p.depth) + p.phase).0;
                            if pulse > 0.0 { pulse * pulse } else { 0.0 }
                        } else {
                            0.0
                        };
                        (vx + ch * 3.0, vy + sh * 3.0, shimmer)
                    },
                );
            }
            Self::Ripples => {
                let current = CurrentFrame::new(space, 140.0, 0.6);
                let ripples = RipplesFrame::new(space);
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let xs = [ps[0].x, ps[1].x, ps[2].x, ps[3].x];
                        let ys = [ps[0].y, ps[1].y, ps[2].y, ps[3].y];
                        let (vx, vy) = current.eval_x4(xs, ys);
                        let shimmer = [
                            ripples.eval(xs[0], ys[0]),
                            ripples.eval(xs[1], ys[1]),
                            ripples.eval(xs[2], ys[2]),
                            ripples.eval(xs[3], ys[3]),
                        ];
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let (vx, vy) = current.eval(p.x, p.y);
                        let shimmer = if visible { ripples.eval(p.x, p.y) } else { 0.0 };
                        (vx, vy, shimmer)
                    },
                );
            }
            Self::Helix => {
                let columns = helix_columns(width);
                let cols_over_w = columns * inv_w;
                let col_w = width / columns;
                let radius = col_w * 0.32;
                let t_helix = time * 0.3;
                const Y_SCALE: f32 = TAU / 110.0;
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut angles = [0.0; 4];
                        for i in 0..4 {
                            let strand = if ps[i].phase < PI { 0.0 } else { PI };
                            angles[i] = ps[i].y * Y_SCALE + t_helix + strand;
                        }
                        let (sin_a, cos_a) = fast_math::sin_cos_x4(angles);
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            let column = (ps[i].x * cols_over_w).floor();
                            let target = (column + 0.5) * col_w
                                + radius * sin_a[i]
                                + (ps[i].depth - 0.5) * 6.0;
                            vx[i] = ((target - ps[i].x) * 1.5).clamp(-14.0, 14.0);
                            vy[i] = -1.0 - 2.0 * ps[i].depth;
                            shimmer[i] = 0.6 + 0.4 * cos_a[i];
                        }
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let column = (p.x * cols_over_w).floor();
                        let strand = if p.phase < PI { 0.0 } else { PI };
                        let (sin_a, cos_a) = fast_math::sin_cos(p.y * Y_SCALE + t_helix + strand);
                        let target = (column + 0.5) * col_w + radius * sin_a + (p.depth - 0.5) * 6.0;
                        let vx = ((target - p.x) * 1.5).clamp(-14.0, 14.0);
                        let vy = -1.0 - 2.0 * p.depth;
                        let shimmer = if visible { 0.6 + 0.4 * cos_a } else { 0.0 };
                        (vx, vy, shimmer)
                    },
                );
            }
            Self::Borealis => {
                let t_vel = time * 0.15;
                let t_s1 = time * 0.12;
                let t_s2 = -time * 0.2;
                let t_ray = time * 0.25;
                let inv_half_h = 2.0 * inv_h;
                // sway in [-1.5, 1.5] => hem in [0.585*h, 0.855*h] => above in (0, 1) requires
                // y in (0.085*h, 0.855*h).
                let min_y = height * 0.0849;
                let max_y = height * 0.8551;
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let (vx, _) = fast_math::sin_cos_x4([
                            t_vel + ps[0].phase,
                            t_vel + ps[1].phase,
                            t_vel + ps[2].phase,
                            t_vel + ps[3].phase,
                        ]);
                        let vy = [
                            -4.0 - 7.0 * ps[0].depth,
                            -4.0 - 7.0 * ps[1].depth,
                            -4.0 - 7.0 * ps[2].depth,
                            -4.0 - 7.0 * ps[3].depth,
                        ];
                        let any_in_band = (ps[0].y > min_y && ps[0].y < max_y)
                            || (ps[1].y > min_y && ps[1].y < max_y)
                            || (ps[2].y > min_y && ps[2].y < max_y)
                            || (ps[3].y > min_y && ps[3].y < max_y);
                        if !any_in_band {
                            return (vx, vy, [0.0; 4]);
                        }
                        let (s1, _) = fast_math::sin_cos_x4([
                            ps[0].x * 0.035 + t_s1,
                            ps[1].x * 0.035 + t_s1,
                            ps[2].x * 0.035 + t_s1,
                            ps[3].x * 0.035 + t_s1,
                        ]);
                        let (s2, _) = fast_math::sin_cos_x4([
                            ps[0].x * 0.08 + t_s2,
                            ps[1].x * 0.08 + t_s2,
                            ps[2].x * 0.08 + t_s2,
                            ps[3].x * 0.08 + t_s2,
                        ]);
                        let mut above = [0.0; 4];
                        let mut ray_args = [0.0; 4];
                        let mut any_lit = false;
                        for i in 0..4 {
                            let sway = s1[i] + 0.5 * s2[i];
                            let hem = height * (0.72 + 0.09 * sway);
                            let ab = (hem - ps[i].y) * inv_half_h;
                            above[i] = ab;
                            ray_args[i] = ps[i].x * 0.16 + sway * 2.0 + t_ray;
                            if ab > 0.0 && ab < 1.0 {
                                any_lit = true;
                            }
                        }
                        if !any_lit {
                            return (vx, vy, [0.0; 4]);
                        }
                        let (ray_sins, _) = fast_math::sin_cos_x4(ray_args);
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            let ab = above[i];
                            if ab > 0.0 && ab < 1.0 {
                                let rays = 0.6 + 0.4 * ray_sins[i];
                                shimmer[i] = (ab * 12.0).min(1.0) * (1.0 - ab) * rays;
                            }
                        }
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let vx = fast_math::sin_cos(t_vel + p.phase).0;
                        let vy = -4.0 - 7.0 * p.depth;
                        let shimmer = if visible && p.y > min_y && p.y < max_y {
                            let sway = fast_math::sin_cos(p.x * 0.035 + t_s1).0
                                + 0.5 * fast_math::sin_cos(p.x * 0.08 + t_s2).0;
                            let hem = height * (0.72 + 0.09 * sway);
                            let above = (hem - p.y) * inv_half_h;
                            if above <= 0.0 || above >= 1.0 {
                                0.0
                            } else {
                                let rays = 0.6
                                    + 0.4
                                        * fast_math::sin_cos(p.x * 0.16 + sway * 2.0 + t_ray).0;
                                (above * 12.0).min(1.0) * (1.0 - above) * rays
                            }
                        } else {
                            0.0
                        };
                        (vx, vy, shimmer)
                    },
                );
            }
            Self::Breathe => {
                let breath = 0.055 * (time * 0.45).cos();
                let w_breath = width * breath;
                let h_breath = height * breath;
                let w_spin = width * 0.05;
                let h_spin = height * 0.05;
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let nx = [
                            ps[0].x * inv_w - 0.5,
                            ps[1].x * inv_w - 0.5,
                            ps[2].x * inv_w - 0.5,
                            ps[3].x * inv_w - 0.5,
                        ];
                        let ny = [
                            ps[0].y * inv_h - 0.5,
                            ps[1].y * inv_h - 0.5,
                            ps[2].y * inv_h - 0.5,
                            ps[3].y * inv_h - 0.5,
                        ];
                        let (sx, _) = fast_math::sin_cos_x4([
                            TAU * nx[0],
                            TAU * nx[1],
                            TAU * nx[2],
                            TAU * nx[3],
                        ]);
                        let (sy, _) = fast_math::sin_cos_x4([
                            TAU * ny[0],
                            TAU * ny[1],
                            TAU * ny[2],
                            TAU * ny[3],
                        ]);
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        for i in 0..4 {
                            vx[i] = sx[i] * w_breath - ny[i] * w_spin;
                            vy[i] = sy[i] * h_breath + nx[i] * h_spin;
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let nx = p.x * inv_w - 0.5;
                        let ny = p.y * inv_h - 0.5;
                        (
                            fast_math::sin_cos(TAU * nx).0 * w_breath - ny * w_spin,
                            fast_math::sin_cos(TAU * ny).0 * h_breath + nx * h_spin,
                            1.0,
                        )
                    },
                );
            }
            Self::Lanterns => {
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let (sv, _) = fast_math::sin_cos_x4([
                            time * (0.3 + 0.3 * ps[0].depth) + ps[0].phase,
                            time * (0.3 + 0.3 * ps[1].depth) + ps[1].phase,
                            time * (0.3 + 0.3 * ps[2].depth) + ps[2].phase,
                            time * (0.3 + 0.3 * ps[3].depth) + ps[3].phase,
                        ]);
                        let (sf, _) = fast_math::sin_cos_x4([
                            time * (0.8 + ps[0].depth) + ps[0].phase,
                            time * (0.8 + ps[1].depth) + ps[1].phase,
                            time * (0.8 + ps[2].depth) + ps[2].phase,
                            time * (0.8 + ps[3].depth) + ps[3].phase,
                        ]);
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            vx[i] = 3.0 * sv[i];
                            vy[i] = -3.0 - 6.0 * ps[i].depth;
                            shimmer[i] = (0.25 + 0.75 * (ps[i].y * inv_h)) * (0.85 + 0.15 * sf[i]);
                        }
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let vx =
                            3.0 * fast_math::sin_cos(time * (0.3 + 0.3 * p.depth) + p.phase).0;
                        let vy = -3.0 - 6.0 * p.depth;
                        let shimmer = if visible {
                            let flicker = 0.85
                                + 0.15 * fast_math::sin_cos(time * (0.8 + p.depth) + p.phase).0;
                            (0.25 + 0.75 * (p.y * inv_h)) * flicker
                        } else {
                            0.0
                        };
                        (vx, vy, shimmer)
                    },
                );
            }
            Self::Waterfall => {
                const INV_FALL: f32 = 1.0 / FALL_SPEED;
                step_sound_drawn(particles, space, dt, canvas, |p, visible| {
                    let shimmer = if visible {
                        let level = history.level(p.y * INV_FALL, p.x * inv_w);
                        0.1 + 0.9 * level * level
                    } else {
                        0.0
                    };
                    (0.0, FALL_SPEED, shimmer)
                });
            }
            Self::Halo => {
                let current = CurrentFrame::new(space, 140.0, 0.4);
                let half_w = width * 0.5;
                let half_h = height * 0.5;
                const INV_PI: f32 = 1.0 / PI;
                const INV_FALL: f32 = 1.0 / FALL_SPEED;
                step_sound_drawn_x4(
                    particles,
                    space,
                    dt,
                    canvas,
                    |ps| {
                        let xs = [ps[0].x, ps[1].x, ps[2].x, ps[3].x];
                        let ys = [ps[0].y, ps[1].y, ps[2].y, ps[3].y];
                        let (vx, vy) = current.eval_x4(xs, ys);
                        let mut ages = [0.0; 4];
                        let mut pitches = [0.0; 4];
                        for i in 0..4 {
                            let dx = xs[i] - half_w;
                            let dy = ys[i] - half_h;
                            ages[i] = (dx * dx + dy * dy).sqrt() * INV_FALL;
                            pitches[i] = fast_math::atan2(dx.abs(), dy) * INV_PI;
                        }
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            let level = history.level(ages[i], pitches[i]);
                            shimmer[i] = 0.1 + 0.9 * level * level;
                        }
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let (vx, vy) = current.eval(p.x, p.y);
                        let shimmer = if visible {
                            let dx = p.x - half_w;
                            let dy = p.y - half_h;
                            let pitch = fast_math::atan2(dx.abs(), dy) * INV_PI;
                            let dist = (dx * dx + dy * dy).sqrt();
                            let level = history.level(dist * INV_FALL, pitch);
                            0.1 + 0.9 * level * level
                        } else {
                            0.0
                        };
                        (vx, vy, shimmer)
                    },
                );
            }
            Self::Ridges => {
                let ridges = RidgesFrame::new(space, history);
                let pi_inv_w = PI * inv_w;
                step_sound_drawn_x4(
                    particles,
                    space,
                    dt,
                    canvas,
                    |ps| {
                        let (tapers, _) = fast_math::sin_cos_x4([
                            ps[0].x * pi_inv_w,
                            ps[1].x * pi_inv_w,
                            ps[2].x * pi_inv_w,
                            ps[3].x * pi_inv_w,
                        ]);
                        let mut vy = [0.0; 4];
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            let r_raw = (ps[i].y * ridges.rows_over_h) as usize;
                            let across = ps[i].x * inv_w;
                            let (h, base) = ridges.sample_row(r_raw, ps[i].y, across, history);
                            let level = tapers[i] * h;
                            let peak = level * (RIDGE_SPACING - 4.0);
                            let target = base - peak + (ps[i].depth - 0.5) * 1.5;
                            vy[i] = ((target - ps[i].y) * 3.0).clamp(-12.0, 12.0);
                            shimmer[i] = 0.3 + 0.7 * level;
                        }
                        ([1.0; 4], vy, shimmer)
                    },
                    |p, visible| {
                        let r_raw = (p.y * ridges.rows_over_h) as usize;
                        let across = p.x * inv_w;
                        let (h, base) = ridges.sample_row(r_raw, p.y, across, history);
                        let level = fast_math::sin_cos(across * PI).0 * h;
                        let peak = level * (RIDGE_SPACING - 4.0);
                        let target = base - peak + (p.depth - 0.5) * 1.5;
                        let vy = ((target - p.y) * 3.0).clamp(-12.0, 12.0);
                        let shimmer = if visible { 0.3 + 0.7 * level } else { 0.0 };
                        (1.0, vy, shimmer)
                    },
                );
            }
            Self::Reeds => {
                let reeds = ReedsFrame::new(history, width);
                step_sound_drawn(particles, space, dt, canvas, |p, visible| {
                    let vy = -2.0 - 4.0 * p.depth;
                    let shimmer = if visible {
                        let up = 1.0 - p.y * inv_h;
                        if up >= reeds.max_tip {
                            0.0
                        } else {
                            let tip = 0.06 + 0.8 * reeds.sample(p.x);
                            if up >= tip {
                                0.0
                            } else {
                                let inside = ((tip - up) * 12.5).min(1.0);
                                inside * (0.25 + 0.75 * up / tip)
                            }
                        }
                    } else {
                        0.0
                    };
                    (0.0, vy, shimmer)
                });
            }
            Self::Eddies => {
                let frame = morph.eddies_frame(space);
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        for i in 0..4 {
                            let (fx, fy) = frame.eval(ps[i].x, ps[i].y);
                            let pace = 8.0 + 6.0 * ps[i].depth;
                            vx[i] = fx * pace;
                            vy[i] = fy * pace;
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let (vx, vy) = frame.eval(p.x, p.y);
                        let pace = 8.0 + 6.0 * p.depth;
                        (vx * pace, vy * pace, 1.0)
                    },
                );
            }
            Self::River => {
                let frame = morph.meander_frame(space);
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        for i in 0..4 {
                            let (fx, fy) = frame.eval(ps[i].x, ps[i].y);
                            vx[i] = fx * 8.0;
                            vy[i] = fy * 8.0 + 11.0;
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let (vx, vy) = frame.eval(p.x, p.y);
                        (vx * 8.0, vy * 8.0 + 11.0, 1.0)
                    },
                );
            }
            Self::Chladni => {
                let frame = morph.plate_frame(space);
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        for i in 0..4 {
                            let (fx, fy) = sand_drift_fast(frame.to_still_line(ps[i].x, ps[i].y));
                            vx[i] = fx;
                            vy[i] = fy;
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let (vx, vy) = sand_drift_fast(frame.to_still_line(p.x, p.y));
                        (vx, vy, 1.0)
                    },
                );
            }
            Self::Mandala => {
                let frame = morph.rosette_frame(space);
                step_lit_x4::<true, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        for i in 0..4 {
                            let (fx, fy) =
                                sand_drift_fast(frame.to_still_rosette(ps[i].x, ps[i].y));
                            vx[i] = fx;
                            vy[i] = fy;
                        }
                        (vx, vy, [1.0; 4])
                    },
                    |p, _| {
                        let (vx, vy) = sand_drift_fast(frame.to_still_rosette(p.x, p.y));
                        (vx, vy, 1.0)
                    },
                );
            }
            Self::BlackHole => {
                let frame = BlackHoleFrame::new(space);
                step_sound_drawn(particles, space, dt, canvas, |p, _| {
                    frame.evaluate(p, history)
                });
            }
            Self::Incense => {
                let frame = IncenseFrame::new(space);
                step_sound_drawn(particles, space, dt, canvas, |p, _| {
                    frame.evaluate(p, history)
                });
            }
            Self::Harmonograph => {
                let frame = morph.pendulum_frame();
                let half_w = width * 0.5;
                let half_h = height * 0.5;
                let w_47 = width * 0.47;
                let h_47 = height * 0.47;
                let t_now = time * 0.03;
                let t_soon = (time + LOOK_AHEAD_SECS) * 0.03;
                step_lit_x4::<false, _, _>(
                    particles,
                    space,
                    dt,
                    share,
                    sound,
                    canvas,
                    |ps| {
                        let mut vx = [0.0; 4];
                        let mut vy = [0.0; 4];
                        let mut shimmer = [0.0; 4];
                        for i in 0..4 {
                            let p = &ps[i];
                            let strand = (p.depth * 6.0).floor();
                            let size = 1.0 - 0.05 * strand;
                            let sx = w_47 * size;
                            let sy = h_47 * size;
                            let (ax0, ay0) = frame.pendulums(p.phase + t_now);
                            let (ax1, ay1) = frame.pendulums(p.phase + t_soon);
                            let now = (half_w + sx * ax0, half_h + sy * ay0);
                            let soon = (half_w + sx * ax1, half_h + sy * ay1);
                            let (fx, fy) = glide_from(p, now, soon);
                            vx[i] = fx;
                            vy[i] = fy;
                            shimmer[i] = arrival_fast(p, now);
                        }
                        (vx, vy, shimmer)
                    },
                    |p, visible| {
                        let strand = (p.depth * 6.0).floor();
                        let size = 1.0 - 0.05 * strand;
                        let sx = w_47 * size;
                        let sy = h_47 * size;
                        let (ax0, ay0) = frame.pendulums(p.phase + t_now);
                        let (ax1, ay1) = frame.pendulums(p.phase + t_soon);
                        let now = (half_w + sx * ax0, half_h + sy * ay0);
                        let soon = (half_w + sx * ax1, half_h + sy * ay1);
                        let (vx, vy) = glide_from(p, now, soon);
                        let shimmer = if visible { arrival_fast(p, now) } else { 0.0 };
                        (vx, vy, shimmer)
                    },
                );
            }
        }
    }
}

const LOOK_AHEAD_SECS: f32 = 0.03;
const INV_LOOK_AHEAD_SECS: f32 = 1.0 / LOOK_AHEAD_SECS;

#[inline(always)]
fn sand_drift_fast((dx, dy): (f32, f32)) -> (f32, f32) {
    let pace = 7.0 / (7.0 + (dx * dx + dy * dy).sqrt());
    (dx * pace, dy * pace)
}

#[inline(always)]
fn glide_from(particle: &Particle, now: (f32, f32), soon: (f32, f32)) -> (f32, f32) {
    const TOP_SPEED: f32 = 35.0;
    let vx = (soon.0 - now.0) * INV_LOOK_AHEAD_SECS + (now.0 - particle.x) * 4.0;
    let vy = (soon.1 - now.1) * INV_LOOK_AHEAD_SECS + (now.1 - particle.y) * 4.0;
    let speed = (vx * vx + vy * vy).sqrt().max(0.01);
    let pace = (TOP_SPEED / speed).min(1.0);
    (vx * pace, vy * pace)
}

#[inline(always)]
fn arrival_fast(particle: &Particle, place: (f32, f32)) -> f32 {
    let dx = place.0 - particle.x;
    let dy = place.1 - particle.y;
    let d2 = dx * dx + dy * dy;
    if d2 <= 4.0 {
        1.0
    } else {
        fast_math::exp(-(d2.sqrt() - 2.0) * (1.0 / 1.2))
    }
}

const CURRENT_TABLE_LEN: usize = 8;
const CURRENT_TABLE_MASK: usize = CURRENT_TABLE_LEN - 1;

#[derive(Clone, Copy, Default)]
struct CurrentWave {
    abs_m: usize,
    abs_n: usize,
    cos_phi: f32,
    s_phi_m: f32,
    s_phi_n: f32,
    c_phi_mn: f32,
    ax: f32,
    ay: f32,
    kx_tau: f32,
    ky_tau: f32,
    phi: f32,
}

struct CurrentFrame {
    waves: [CurrentWave; 4],
    inv_w_tau: f32,
    inv_h_tau: f32,
    max_m: usize,
    max_n: usize,
    use_harmonics: bool,
}

impl CurrentFrame {
    fn new(space: Space, wavelength: f32, scale: f32) -> Self {
        const WAVES: [(f32, f32, f32); 4] = [
            (0.96, 0.28, 0.11),
            (-0.59, 1.16, -0.08),
            (0.43, -0.43, 0.05),
            (0.08, 0.79, 0.07),
        ];
        let mut waves = [CurrentWave::default(); 4];
        let mut max_m = 0usize;
        let mut max_n = 0usize;
        let inv_w = 1.0 / space.width;
        let inv_h = 1.0 / space.height;

        for (i, (across, down, drift)) in WAVES.into_iter().enumerate() {
            let across = (across * space.width / wavelength).round();
            let down = (down * space.height / wavelength).round();
            let (kx, ky) = (across * inv_w, down * inv_h);
            let length = kx.hypot(ky);
            if length == 0.0 {
                continue;
            }
            let abs_m = across.abs() as usize;
            let abs_n = down.abs() as usize;
            max_m = max_m.max(abs_m);
            max_n = max_n.max(abs_n);
            let phi = space.time * drift * TAU;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let sign_m = if across < 0.0 { -1.0 } else { 1.0 };
            let sign_n = if down < 0.0 { -1.0 } else { 1.0 };
            let coeff = 0.7 * scale / length;
            waves[i] = CurrentWave {
                abs_m,
                abs_n,
                cos_phi,
                s_phi_m: sign_m * sin_phi,
                s_phi_n: sign_n * sin_phi,
                c_phi_mn: sign_m * sign_n * cos_phi,
                ax: ky * coeff,
                ay: -kx * coeff,
                kx_tau: kx * TAU,
                ky_tau: ky * TAU,
                phi,
            };
        }

        Self {
            waves,
            inv_w_tau: TAU * inv_w,
            inv_h_tau: TAU * inv_h,
            max_m,
            max_n,
            use_harmonics: max_m < CURRENT_TABLE_LEN && max_n < CURRENT_TABLE_LEN,
        }
    }

    #[inline(always)]
    fn eval(&self, x: f32, y: f32) -> (f32, f32) {
        if self.use_harmonics {
            let mut cx = [0.0f32; CURRENT_TABLE_LEN];
            let mut sx = [0.0f32; CURRENT_TABLE_LEN];
            cx[0] = 1.0;
            if self.max_m >= 1 {
                let (s1, c1) = fast_math::sin_cos(x * self.inv_w_tau);
                cx[1] = c1;
                sx[1] = s1;
                let mut k = 2;
                while k <= self.max_m {
                    cx[k] = cx[k - 1] * c1 - sx[k - 1] * s1;
                    sx[k] = sx[k - 1] * c1 + cx[k - 1] * s1;
                    k += 1;
                }
            }

            let mut cy = [0.0f32; CURRENT_TABLE_LEN];
            let mut sy = [0.0f32; CURRENT_TABLE_LEN];
            cy[0] = 1.0;
            if self.max_n >= 1 {
                let (s1, c1) = fast_math::sin_cos(y * self.inv_h_tau);
                cy[1] = c1;
                sy[1] = s1;
                let mut k = 2;
                while k <= self.max_n {
                    cy[k] = cy[k - 1] * c1 - sy[k - 1] * s1;
                    sy[k] = sy[k - 1] * c1 + cy[k - 1] * s1;
                    k += 1;
                }
            }

            let mut fx = 0.0f32;
            let mut fy = 0.0f32;
            for w in &self.waves {
                let m = w.abs_m & CURRENT_TABLE_MASK;
                let n = w.abs_n & CURRENT_TABLE_MASK;
                let cm = cx[m];
                let sm = sx[m];
                let cn = cy[n];
                let sn = sy[n];
                let wave =
                    cm * (cn * w.cos_phi - sn * w.s_phi_n) - sm * (cn * w.s_phi_m + sn * w.c_phi_mn);
                fx += w.ax * wave;
                fy += w.ay * wave;
            }
            (fx, fy)
        } else {
            let mut fx = 0.0f32;
            let mut fy = 0.0f32;
            for w in &self.waves {
                if w.ax != 0.0 || w.ay != 0.0 {
                    let wave = fast_math::sin_cos(x * w.kx_tau + y * w.ky_tau + w.phi).1;
                    fx += w.ax * wave;
                    fy += w.ay * wave;
                }
            }
            (fx, fy)
        }
    }

    #[inline(always)]
    fn eval_x4(&self, xs: [f32; 4], ys: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        if self.use_harmonics {
            let mut cx = [[0.0f32; 4]; CURRENT_TABLE_LEN];
            let mut sx = [[0.0f32; 4]; CURRENT_TABLE_LEN];
            cx[0] = [1.0; 4];
            if self.max_m >= 1 {
                let (s1, c1) = fast_math::sin_cos_x4([
                    xs[0] * self.inv_w_tau,
                    xs[1] * self.inv_w_tau,
                    xs[2] * self.inv_w_tau,
                    xs[3] * self.inv_w_tau,
                ]);
                cx[1] = c1;
                sx[1] = s1;
                let mut k = 2;
                while k <= self.max_m {
                    for i in 0..4 {
                        cx[k][i] = cx[k - 1][i] * c1[i] - sx[k - 1][i] * s1[i];
                        sx[k][i] = sx[k - 1][i] * c1[i] + cx[k - 1][i] * s1[i];
                    }
                    k += 1;
                }
            }

            let mut cy = [[0.0f32; 4]; CURRENT_TABLE_LEN];
            let mut sy = [[0.0f32; 4]; CURRENT_TABLE_LEN];
            cy[0] = [1.0; 4];
            if self.max_n >= 1 {
                let (s1, c1) = fast_math::sin_cos_x4([
                    ys[0] * self.inv_h_tau,
                    ys[1] * self.inv_h_tau,
                    ys[2] * self.inv_h_tau,
                    ys[3] * self.inv_h_tau,
                ]);
                cy[1] = c1;
                sy[1] = s1;
                let mut k = 2;
                while k <= self.max_n {
                    for i in 0..4 {
                        cy[k][i] = cy[k - 1][i] * c1[i] - sy[k - 1][i] * s1[i];
                        sy[k][i] = sy[k - 1][i] * c1[i] + cy[k - 1][i] * s1[i];
                    }
                    k += 1;
                }
            }

            let mut fx = [0.0f32; 4];
            let mut fy = [0.0f32; 4];
            for w in &self.waves {
                let m = w.abs_m & CURRENT_TABLE_MASK;
                let n = w.abs_n & CURRENT_TABLE_MASK;
                let cm = cx[m];
                let sm = sx[m];
                let cn = cy[n];
                let sn = sy[n];
                for i in 0..4 {
                    let wave = cm[i] * (cn[i] * w.cos_phi - sn[i] * w.s_phi_n)
                        - sm[i] * (cn[i] * w.s_phi_m + sn[i] * w.c_phi_mn);
                    fx[i] += w.ax * wave;
                    fy[i] += w.ay * wave;
                }
            }
            (fx, fy)
        } else {
            let mut fx = [0.0f32; 4];
            let mut fy = [0.0f32; 4];
            for i in 0..4 {
                let (x, y) = self.eval(xs[i], ys[i]);
                fx[i] = x;
                fy[i] = y;
            }
            (fx, fy)
        }
    }
}

const RIPPLE_GRID_X: usize = 32;
const RIPPLE_GRID_Y: usize = 32;

#[derive(Clone, Copy, Default)]
struct RippleDrop {
    x: f32,
    y: f32,
    radius: f32,
    fade: f32,
    r_min_sq: f32,
    r_max_sq: f32,
}

struct RipplesFrame {
    drops: [RippleDrop; 12],
    grid: [u16; RIPPLE_GRID_X * RIPPLE_GRID_Y],
    x_to_cell: f32,
    y_to_cell: f32,
}

impl RipplesFrame {
    fn new(space: Space) -> Self {
        const LIFE_SECS: f32 = 10.0;
        const RING_SPEED: f32 = 9.0;
        const DOTS_PER_DROP: f32 = 6000.0;
        const BAND: f32 = 15.0;

        let total = (space.width * space.height / DOTS_PER_DROP).clamp(2.0, 12.0) as usize;
        let mut drops = [RippleDrop::default(); 12];
        let mut count = 0usize;
        let base_turns = space.time / LIFE_SECS;
        let inv_total = 1.0 / total as f32;

        for drop in 0..total {
            let turns = base_turns + drop as f32 * inv_total;
            let age = turns.fract();
            let fade = (1.0 - age).sqrt();
            if fade <= 1e-6 {
                continue;
            }
            let seed = turns.floor() * 12.0 + drop as f32;
            let x = (seed * 0.618_034).fract() * space.width;
            let y = (seed * 0.754_878).fract() * space.height;
            let radius = age * (LIFE_SECS * RING_SPEED);
            let r_min = (radius - BAND).max(0.0);
            let r_max = radius + BAND;
            drops[count] = RippleDrop {
                x,
                y,
                radius,
                fade,
                r_min_sq: r_min * r_min,
                r_max_sq: r_max * r_max,
            };
            count += 1;
        }

        let mut grid = [0u16; RIPPLE_GRID_X * RIPPLE_GRID_Y];
        let x_to_cell = RIPPLE_GRID_X as f32 / space.width;
        let y_to_cell = RIPPLE_GRID_Y as f32 / space.height;
        let cell_w = space.width / RIPPLE_GRID_X as f32;
        let cell_h = space.height / RIPPLE_GRID_Y as f32;
        for (idx, drop) in drops[..count].iter().enumerate() {
            let bit = 1u16 << idx;
            let r_max = drop.radius + BAND;
            let cy0 = (((drop.y - r_max) * y_to_cell).floor().max(0.0) as usize)
                .min(RIPPLE_GRID_Y - 1);
            let cy1 = (((drop.y + r_max) * y_to_cell).floor().max(0.0) as usize)
                .min(RIPPLE_GRID_Y - 1);
            let cx0 = (((drop.x - r_max) * x_to_cell).floor().max(0.0) as usize)
                .min(RIPPLE_GRID_X - 1);
            let cx1 = (((drop.x + r_max) * x_to_cell).floor().max(0.0) as usize)
                .min(RIPPLE_GRID_X - 1);
            for cy in cy0..=cy1 {
                let y0 = cy as f32 * cell_h;
                let y1 = y0 + cell_h;
                let ny = drop.y.clamp(y0, y1) - drop.y;
                let min_dy2 = ny * ny;
                if min_dy2 > drop.r_max_sq {
                    continue;
                }
                let fy = (drop.y - y0).abs().max((drop.y - y1).abs());
                let max_dy2 = fy * fy;
                let row_off = cy * RIPPLE_GRID_X;
                for cx in cx0..=cx1 {
                    let x0 = cx as f32 * cell_w;
                    let x1 = x0 + cell_w;
                    let nx = drop.x.clamp(x0, x1) - drop.x;
                    let min_d2 = nx * nx + min_dy2;
                    if min_d2 > drop.r_max_sq {
                        continue;
                    }
                    let fx = (drop.x - x0).abs().max((drop.x - x1).abs());
                    let max_d2 = fx * fx + max_dy2;
                    if max_d2 >= drop.r_min_sq {
                        grid[row_off + cx] |= bit;
                    }
                }
            }
        }

        Self {
            drops,
            grid,
            x_to_cell,
            y_to_cell,
        }
    }

    #[inline(always)]
    fn eval(&self, x: f32, y: f32) -> f32 {
        let cx = ((x * self.x_to_cell) as usize).min(RIPPLE_GRID_X - 1);
        let cy = ((y * self.y_to_cell) as usize).min(RIPPLE_GRID_Y - 1);
        let mut mask = self.grid[(cy << 5) | cx];
        if mask == 0 {
            return 0.05;
        }
        let mut light = 0.0f32;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let drop = &self.drops[idx];
            let dx = x - drop.x;
            let dy = y - drop.y;
            let d2 = dx * dx + dy * dy;
            if d2 >= drop.r_min_sq && d2 <= drop.r_max_sq {
                let from_ring = d2.sqrt() - drop.radius;
                light += fast_math::exp(-(from_ring * from_ring) * 0.0625) * drop.fade;
                if light >= 0.95 {
                    return 1.0;
                }
            }
        }
        (0.05 + light).min(1.0)
    }
}

const HISTORY_BANDS: usize = 24;
const MAX_HISTORY_BAND_F: f32 = (HISTORY_BANDS - 1) as f32;

#[inline(always)]
fn sample_history_bands(history: &History, age: f32) -> [f32; HISTORY_BANDS] {
    std::array::from_fn(|i| {
        let mut p = i as f32 / MAX_HISTORY_BAND_F;
        if i > 0 && i < HISTORY_BANDS - 1 && (p * MAX_HISTORY_BAND_F) < (i as f32) {
            p = p.next_up();
        }
        history.level(age, p)
    })
}

#[inline(always)]
fn interp_bands(bands: &[f32; HISTORY_BANDS], pos: f32) -> f32 {
    let band = (pos as usize).min(HISTORY_BANDS - 2);
    let mix = pos - band as f32;
    bands[band] + (bands[band + 1] - bands[band]) * mix
}

struct ReedsFrame {
    bands: [f32; HISTORY_BANDS],
    x_to_band: f32,
    max_tip: f32,
}

impl ReedsFrame {
    fn new(history: &History, width: f32) -> Self {
        let bands = sample_history_bands(history, 0.0);
        let max_level = bands.iter().copied().fold(0.0f32, f32::max);
        Self {
            bands,
            x_to_band: (HISTORY_BANDS - 1) as f32 / width,
            max_tip: 0.06 + 0.8 * max_level,
        }
    }

    #[inline(always)]
    fn sample(&self, x: f32) -> f32 {
        let pos = (x * self.x_to_band).clamp(0.0, (HISTORY_BANDS - 1) as f32);
        interp_bands(&self.bands, pos)
    }
}

const MAX_RIDGE_ROWS: usize = 32;

struct RidgesFrame {
    rows: f32,
    rows_usize: usize,
    rows_over_h: f32,
    row_h: f32,
    row_base: [f32; MAX_RIDGE_ROWS],
    row_bands: [[f32; HISTORY_BANDS]; MAX_RIDGE_ROWS],
    cached: bool,
}

impl RidgesFrame {
    fn new(space: Space, history: &History) -> Self {
        const ROW_DELAY_SECS: f32 = 0.6;
        let rows = ridge_rows(space.height);
        let rows_usize = rows as usize;
        let row_h = space.height / rows;
        let cached = rows_usize <= MAX_RIDGE_ROWS;
        let mut row_bands = [[0.0f32; HISTORY_BANDS]; MAX_RIDGE_ROWS];
        let mut row_base = [0.0f32; MAX_RIDGE_ROWS];
        if cached {
            for r in 0..rows_usize {
                let rows_behind = rows - 1.0 - r as f32;
                row_bands[r] = sample_history_bands(history, rows_behind * ROW_DELAY_SECS);
                row_base[r] = (r as f32 + 1.0) * row_h - 2.0;
            }
        }
        Self {
            rows,
            rows_usize,
            rows_over_h: rows / space.height,
            row_h,
            row_base,
            row_bands,
            cached,
        }
    }

    #[inline(always)]
    fn sample_row(&self, r_raw: usize, y: f32, across: f32, history: &History) -> (f32, f32) {
        const ROW_DELAY_SECS: f32 = 0.6;
        if self.cached {
            let r = r_raw.min(self.rows_usize - 1);
            let pos = across.clamp(0.0, 1.0) * MAX_HISTORY_BAND_F;
            let h = interp_bands(&self.row_bands[r], pos);
            (h, self.row_base[r])
        } else {
            let row_f = (y * self.rows_over_h).floor();
            let rows_behind = self.rows - 1.0 - row_f;
            let h = history.level(rows_behind * ROW_DELAY_SECS, across);
            (h, (row_f + 1.0) * self.row_h - 2.0)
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
