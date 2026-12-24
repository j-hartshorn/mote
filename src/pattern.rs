use std::f32::consts::{FRAC_PI_2, PI, TAU};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use clap::ValueEnum;

#[cfg(target_arch = "aarch64")]
use crate::field::neon_cos_turns;
use crate::{
    black_hole::{self, BlackHoleFrame, Camera},
    canvas::Canvas,
    fast_math,
    field::{
        Memory, Particle, ParticleSoA, Space, deposit_segment, sin_cos_x4_fast, sin_x4_fast,
        step_lit_soa, step_sound_drawn_range, step_sound_drawn_soa, wrap, wrap_xy_x4_cold,
    },
    history::History,
    incense::{self, IncenseFrame},
    lorenz::LorenzFrame,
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
    /// The black hole from every angle, as you drift slowly around it
    BlackHoleOrbit,
    /// Sand on a round plate, gathering into rosettes
    Mandala,
    /// A looping curve drawn by swinging pendulums
    Harmonograph,
    /// A thread of smoke that rises, then rolls over into curls
    Incense,
    /// The butterfly traced by the Lorenz attractor, never quite repeating
    Lorenz,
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
            Self::BlackHole | Self::BlackHoleOrbit => 0.7,
            Self::Mandala => 0.5,
            Self::Harmonograph => 0.6,
            Self::Incense => 0.9,
            Self::Lorenz => 0.8,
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
            Self::BlackHole | Self::BlackHoleOrbit => 4.0,
            Self::Mandala => 3.0,
            Self::Harmonograph => 2.0,
            Self::Incense => 3.0,
            Self::Lorenz => 2.0,
        }
    }

    /// The share of particles still seen when the music is at its quietest.
    pub fn quietest_share(self) -> f32 {
        match self {
            _ if self.draws_sound() => 1.0,
            Self::Chladni | Self::Mandala | Self::Harmonograph | Self::Lorenz => 0.6,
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
                | Self::BlackHoleOrbit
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
            ..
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
            Self::BlackHole => glide(particle, space, |space| {
                black_hole::place(particle, space, Camera::resting(space))
            }),
            Self::BlackHoleOrbit => glide(particle, space, |space| {
                black_hole::place(particle, space, Camera::orbiting(space))
            }),
            Self::Incense => glide(particle, space, |space| incense::place(particle, space)),
            Self::Harmonograph => glide(particle, space, |space| on_curve(particle, space, morph)),
            Self::Lorenz => glide(particle, space, |space| LorenzFrame::new(space).place(phase)),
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
            ..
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
                let camera = Camera::resting(space);
                black_hole::light(particle, space, camera, history)
                    * arrival(particle, black_hole::place(particle, space, camera))
            }
            Self::BlackHoleOrbit => {
                let camera = Camera::orbiting(space);
                black_hole::light(particle, space, camera, history)
                    * arrival(particle, black_hole::place(particle, space, camera))
            }
            Self::Incense => {
                incense::light(particle, space, history)
                    * arrival(particle, incense::place(particle, space))
            }
            Self::Harmonograph => arrival(particle, on_curve(particle, space, morph)),
            Self::Lorenz => arrival(particle, LorenzFrame::new(space).place(phase)),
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

    /// Hoisted per-pattern SoA particle step dispatch into dedicated `#[inline(never)]` kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_particles(
        self,
        particles: &mut ParticleSoA,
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
        match self {
            Self::Flow => step_flow_soa(particles, space, dt, share, sound, canvas),
            Self::Drift => step_drift_soa(particles, space, dt, share, sound, canvas),
            Self::Orbit => step_orbit_soa(particles, space, dt, share, sound, canvas),
            Self::Waves => step_waves_soa(particles, space, dt, share, sound, canvas),
            Self::Rain => step_rain_soa(particles, space, dt, share, sound, canvas),
            Self::Fireflies => step_fireflies_soa(particles, space, dt, share, sound, canvas),
            Self::Ripples => step_ripples_soa(particles, space, dt, share, sound, canvas),
            Self::Helix => step_helix_soa(particles, space, dt, share, sound, canvas),
            Self::Borealis => step_borealis_soa(particles, space, dt, share, sound, canvas),
            Self::Breathe => step_breathe_soa(particles, space, dt, share, sound, canvas),
            Self::Lanterns => step_lanterns_soa(particles, space, dt, share, sound, canvas),
            Self::Waterfall => step_waterfall_soa(particles, space, memory, dt, canvas),
            Self::Halo => step_halo_soa(particles, space, memory, dt, canvas),
            Self::Ridges => step_ridges_soa(particles, space, &memory.history, dt, canvas),
            Self::Reeds => step_reeds_soa(particles, space, &memory.history, dt, canvas),
            Self::Eddies => {
                step_eddies_soa(particles, space, &memory.morph, dt, share, sound, canvas)
            }
            Self::River => {
                step_river_soa(particles, space, &memory.morph, dt, share, sound, canvas)
            }
            Self::Chladni => {
                step_chladni_soa(particles, space, &memory.morph, dt, share, sound, canvas)
            }
            Self::Mandala => {
                step_mandala_soa(particles, space, &memory.morph, dt, share, sound, canvas)
            }
            Self::BlackHole => {
                let camera = Camera::resting(space);
                step_black_hole_soa(particles, space, camera, &memory.history, dt, canvas)
            }
            Self::BlackHoleOrbit => {
                let camera = Camera::orbiting(space);
                step_black_hole_soa(particles, space, camera, &memory.history, dt, canvas)
            }
            Self::Incense => step_incense_soa(particles, space, &memory.history, dt, canvas),
            Self::Harmonograph => {
                step_harmonograph_soa(particles, space, &memory.morph, dt, share, sound, canvas)
            }
            Self::Lorenz => step_lorenz_soa(particles, space, dt, share, sound, canvas),
        }
    }
}

#[inline(never)]
fn step_flow_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let current = CurrentFrame::new(space, 90.0, 1.0);
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, ds, _| {
            let (mut vx, mut vy) = current.eval_x4(xs, ys);
            for i in 0..4 {
                let pace = 9.0 + 7.0 * ds[i];
                vx[i] *= pace;
                vy[i] *= pace;
            }
            (vx, vy, [1.0; 4])
        },
        |x, y, depth, _, _| {
            let (vx, vy) = current.eval(x, y);
            let pace = 9.0 + 7.0 * depth;
            (vx * pace, vy * pace, 1.0)
        },
    );
}

#[inline(never)]
fn step_drift_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let current = CurrentFrame::new(space, 140.0, 1.0);
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, ds, phs| {
            let (mut vx, mut vy) = current.eval_x4(xs, ys);
            let (sp, cp) = sin_cos_x4_fast(phs);
            for i in 0..4 {
                let pace = 1.0 + 3.0 * ds[i];
                vx[i] = vx[i] * pace + cp[i];
                vy[i] = vy[i] * pace + sp[i];
            }
            (vx, vy, [1.0; 4])
        },
        |x, y, depth, phase, _| {
            let (vx, vy) = current.eval(x, y);
            let pace = 1.0 + 3.0 * depth;
            let (sp, cp) = fast_math::sin_cos(phase);
            (vx * pace + cp, vy * pace + sp, 1.0)
        },
    );
}

#[inline(never)]
fn step_orbit_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let inv_w = 1.0 / space.width;
    let inv_h = 1.0 / space.height;
    let w_turn = space.width * 0.06;
    let h_turn = space.height * 0.06;
    let t_arm = space.time * 0.15;
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, _, _| {
            let mut vx = [0.0; 4];
            let mut vy = [0.0; 4];
            let mut nxs = [0.0; 4];
            let mut nys = [0.0; 4];
            let mut rs = [0.0; 4];
            for i in 0..4 {
                let nx = xs[i] * inv_w - 0.5;
                let ny = ys[i] * inv_h - 0.5;
                let r = (nx * nx + ny * ny).sqrt();
                let inv_denom = 1.0 / (0.2 + r);
                vx[i] = -ny * w_turn * inv_denom;
                vy[i] = nx * h_turn * inv_denom;
                nxs[i] = nx;
                nys[i] = ny;
                rs[i] = r;
            }
            let atan = fast_math::atan2_x4(nys, nxs);
            let angles = [
                2.0 * atan[0] + 11.0 * rs[0] - t_arm,
                2.0 * atan[1] + 11.0 * rs[1] - t_arm,
                2.0 * atan[2] + 11.0 * rs[2] - t_arm,
                2.0 * atan[3] + 11.0 * rs[3] - t_arm,
            ];
            let arms = sin_x4_fast(angles);
            let shimmer = [
                0.55 + 0.45 * arms[0],
                0.55 + 0.45 * arms[1],
                0.55 + 0.45 * arms[2],
                0.55 + 0.45 * arms[3],
            ];
            (vx, vy, shimmer)
        },
        |x, y, _, _, visible| {
            let nx = x * inv_w - 0.5;
            let ny = y * inv_h - 0.5;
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

#[inline(never)]
fn step_waves_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let rows = wave_rows(space.height);
    let rows_over_h = rows / space.height;
    let row_h = space.height / rows;
    let t1 = space.time * 0.5;
    let t2 = -space.time * 0.3;
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, ds, _| {
            let mut row = [0.0; 4];
            let mut a1 = [0.0; 4];
            let mut a2 = [0.0; 4];
            for i in 0..4 {
                let r = (ys[i] * rows_over_h).floor();
                row[i] = r;
                a1[i] = xs[i] * 0.045 + t1 + r;
                a2[i] = xs[i] * 0.021 + t2 + r * 2.0;
            }
            let s1 = sin_x4_fast(a1);
            let s2 = sin_x4_fast(a2);
            let mut vx = [0.0; 4];
            let mut vy = [0.0; 4];
            for i in 0..4 {
                let swell = s1[i] + 0.6 * s2[i];
                let target = (row[i] + 0.5) * row_h + swell * 5.0 + (ds[i] - 0.5) * 8.0;
                vx[i] = 3.0 + 4.0 * ds[i];
                vy[i] = ((target - ys[i]) * 1.2).clamp(-6.0, 6.0);
            }
            (vx, vy, [1.0; 4])
        },
        |x, y, depth, _, _| {
            let row = (y * rows_over_h).floor();
            let swell = fast_math::sin_cos(x * 0.045 + t1 + row).0
                + 0.6 * fast_math::sin_cos(x * 0.021 + t2 + row * 2.0).0;
            let target = (row + 0.5) * row_h + swell * 5.0 + (depth - 0.5) * 8.0;
            (
                3.0 + 4.0 * depth,
                ((target - y) * 1.2).clamp(-6.0, 6.0),
                1.0,
            )
        },
    );
}

#[inline(never)]
fn step_rain_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let t_rain = space.time * 0.2;
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |_, _, ds, phs| {
            let vx = sin_x4_fast([
                t_rain + phs[0],
                t_rain + phs[1],
                t_rain + phs[2],
                t_rain + phs[3],
            ]);
            let vy = [
                9.0 + 20.0 * ds[0],
                9.0 + 20.0 * ds[1],
                9.0 + 20.0 * ds[2],
                9.0 + 20.0 * ds[3],
            ];
            (vx, vy, [1.0; 4])
        },
        |_, _, depth, phase, _| (fast_math::sin_cos(t_rain + phase).0, 9.0 + 20.0 * depth, 1.0),
    );
}

#[inline(never)]
fn step_fireflies_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let current = CurrentFrame::new(space, 140.0, 2.0);
    let time = space.time;
    const THREE_FRAC_PI_2: f32 = 3.0 * FRAC_PI_2;
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, ds, phs| {
            let (mut vx, mut vy) = current.eval_x4(xs, ys);
            let mut headings = [0.0; 4];
            let mut pulse_args = [0.0; 4];
            for i in 0..4 {
                let sign = if phs[i] < FRAC_PI_2 || phs[i] > THREE_FRAC_PI_2 {
                    1.0
                } else {
                    -1.0
                };
                headings[i] = phs[i] + time * (0.2 + 0.3 * ds[i]) * sign;
                pulse_args[i] = time * (0.5 + 0.6 * ds[i]) + phs[i];
            }
            let (sh, ch) = sin_cos_x4_fast(headings);
            let pulses = sin_x4_fast(pulse_args);
            let mut shimmer = [0.0; 4];
            for i in 0..4 {
                vx[i] += ch[i] * 3.0;
                vy[i] += sh[i] * 3.0;
                let pulse = pulses[i];
                shimmer[i] = if pulse > 0.0 { pulse * pulse } else { 0.0 };
            }
            (vx, vy, shimmer)
        },
        |x, y, depth, phase, visible| {
            let sign = if phase < FRAC_PI_2 || phase > THREE_FRAC_PI_2 {
                1.0
            } else {
                -1.0
            };
            let heading = phase + time * (0.2 + 0.3 * depth) * sign;
            let (sh, ch) = fast_math::sin_cos(heading);
            let (vx, vy) = current.eval(x, y);
            let shimmer = if visible {
                let pulse = fast_math::sin_cos(time * (0.5 + 0.6 * depth) + phase).0;
                if pulse > 0.0 { pulse * pulse } else { 0.0 }
            } else {
                0.0
            };
            (vx + ch * 3.0, vy + sh * 3.0, shimmer)
        },
    );
}

#[inline(never)]
fn step_ripples_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let current = CurrentFrame::new(space, 140.0, 0.6);
    let mut ripples = RipplesFrame::empty();
    ripples.fill(space);
    let unit = current.max_abs_vel() * dt <= 1.0;

    #[cfg(target_arch = "aarch64")]
    if sound.is_none() && share >= 1.0 && unit {
        const FADE_SECS: f32 = 2.5;
        const INV_TAU: f32 = 1.0 / TAU;
        let n = particles.len();
        let chunks_end = n & !3;
        let width = space.width;
        let height = space.height;
        let tone_kx_u = (2.0 / width) * INV_TAU;
        let tone_ky_u = (3.0 / height) * INV_TAU;
        let tone_t_u = (space.time * 0.06 * INV_TAU).fract() - 0.25;

        let mut idx = 0;
        while idx < chunks_end {
            // SAFETY: NEON available on aarch64; `idx + 4 <= n`.
            unsafe {
                let v_dt = vdupq_n_f32(dt);
                let v_age = vaddq_f32(vld1q_f32(particles.age.as_ptr().add(idx)), v_dt);
                let v_life = vld1q_f32(particles.lifespan.as_ptr().add(idx));
                if vmaxvq_u32(vcgeq_f32(v_age, v_life)) != 0 {
                    step_lit_soa_subslice_ripples(
                        particles, idx, idx + 4, space, dt, &current, &ripples, canvas,
                    );
                    idx += 4;
                    continue;
                }
                vst1q_f32(particles.age.as_mut_ptr().add(idx), v_age);

                let v_x = vld1q_f32(particles.x.as_ptr().add(idx));
                let v_y = vld1q_f32(particles.y.as_ptr().add(idx));
                let v_d = vld1q_f32(particles.depth.as_ptr().add(idx));

                let (v_vx, v_vy) = current.eval_neon(v_x, v_y);
                let v_sh = ripples.eval_neon(v_x, v_y);

                let edge = vminq_f32(v_age, vsubq_f32(v_life, v_age));
                let v_fade =
                    vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
                let v_light = vmulq_f32(
                    vfmaq_f32(vdupq_n_f32(0.5), vdupq_n_f32(0.5), v_d),
                    v_sh,
                );
                let v_glow = vmulq_f32(v_fade, v_light);

                let v_sweep_u = vfmaq_f32(
                    vfmaq_f32(vdupq_n_f32(tone_t_u), v_x, vdupq_n_f32(tone_kx_u)),
                    v_y,
                    vdupq_n_f32(tone_ky_u),
                );
                let v_tone = vfmaq_f32(
                    vfmaq_f32(
                        vdupq_n_f32(0.5),
                        vdupq_n_f32(0.35),
                        neon_cos_turns(v_sweep_u),
                    ),
                    vdupq_n_f32(0.3),
                    vsubq_f32(v_d, vdupq_n_f32(0.5)),
                );

                let v_nx = vfmaq_f32(v_x, v_vx, v_dt);
                let v_ny = vfmaq_f32(v_y, v_vy, v_dt);

                let mut glows = [0.0f32; 4];
                let mut tones = [0.0f32; 4];
                let mut nxs = [0.0f32; 4];
                let mut nys = [0.0f32; 4];
                vst1q_f32(glows.as_mut_ptr(), v_glow);
                vst1q_f32(tones.as_mut_ptr(), v_tone);
                vst1q_f32(nxs.as_mut_ptr(), v_nx);
                vst1q_f32(nys.as_mut_ptr(), v_ny);

                for i in 0..4 {
                    canvas.deposit(nxs[i], nys[i], glows[i], tones[i]);
                }

                let zero = vdupq_n_f32(0.0);
                let in_x =
                    vandq_u32(vcgeq_f32(v_nx, zero), vcltq_f32(v_nx, vdupq_n_f32(width)));
                let in_y =
                    vandq_u32(vcgeq_f32(v_ny, zero), vcltq_f32(v_ny, vdupq_n_f32(height)));
                if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                    vst1q_f32(particles.x.as_mut_ptr().add(idx), v_nx);
                    vst1q_f32(particles.y.as_mut_ptr().add(idx), v_ny);
                } else {
                    wrap_xy_x4_cold(particles, idx, nxs, nys, width, height);
                }
            }
            idx += 4;
        }
        if chunks_end < n {
            step_lit_soa_subslice_ripples(
                particles, chunks_end, n, space, dt, &current, &ripples, canvas,
            );
        }
        return;
    }

    step_ripples_fallback(particles, space, dt, share, sound, unit, &current, &ripples, canvas);
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn step_ripples_fallback(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    unit: bool,
    current: &CurrentFrame,
    ripples: &RipplesFrame,
    canvas: &mut Canvas,
) {
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        unit,
        canvas,
        |xs, ys, _, _| {
            let (vx, vy) = current.eval_x4(xs, ys);
            let shimmer = ripples.eval_x4(xs, ys);
            (vx, vy, shimmer)
        },
        |x, y, _, _, visible| {
            let (vx, vy) = current.eval(x, y);
            let shimmer = if visible { ripples.eval(x, y) } else { 0.0 };
            (vx, vy, shimmer)
        },
    );
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn step_lit_soa_subslice_ripples(
    ps: &mut ParticleSoA,
    start: usize,
    end: usize,
    space: Space,
    dt: f32,
    current: &CurrentFrame,
    ripples: &RipplesFrame,
    canvas: &mut Canvas,
) {
    const FADE_SECS: f32 = 2.5;
    let width = space.width;
    let height = space.height;
    let tone_kx = 2.0 / width;
    let tone_ky = 3.0 / height;
    let tone_t = space.time * 0.06;
    for i in start..end {
        let new_age = ps.age[i] + dt;
        if new_age >= ps.lifespan[i] {
            ps.respawn_at(i, space);
            let x = ps.x[i];
            let y = ps.y[i];
            let (vx, vy) = current.eval(x, y);
            ps.x[i] = wrap(x + vx * dt, width);
            ps.y[i] = wrap(y + vy * dt, height);
            continue;
        }
        ps.age[i] = new_age;
        let x = ps.x[i];
        let y = ps.y[i];
        let depth = ps.depth[i];
        let (vx, vy) = current.eval(x, y);
        let shimmer = ripples.eval(x, y);
        let edge = new_age.min(ps.lifespan[i] - new_age);
        let fade = if edge >= FADE_SECS {
            1.0
        } else {
            edge / FADE_SECS
        };
        let glow = fade * (0.5 + 0.5 * depth) * shimmer;
        let dx = vx * dt;
        let dy = vy * dt;
        if glow > 0.0 {
            let sweep = x * tone_kx + y * tone_ky + tone_t;
            let tone = 0.5 + 0.35 * fast_math::sin_cos(sweep).0 + 0.3 * (depth - 0.5);
            deposit_segment(canvas, x, y, dx, dy, glow, tone);
        }
        ps.x[i] = wrap(x + dx, width);
        ps.y[i] = wrap(y + dy, height);
    }
}

#[inline(never)]
fn step_helix_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let columns = helix_columns(space.width);
    let cols_over_w = columns / space.width;
    let col_w = space.width / columns;
    let radius = col_w * 0.32;
    let t_helix = space.time * 0.3;
    const Y_SCALE: f32 = TAU / 110.0;
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, ds, phs| {
            let mut angles = [0.0; 4];
            for i in 0..4 {
                let strand = if phs[i] < PI { 0.0 } else { PI };
                angles[i] = ys[i] * Y_SCALE + t_helix + strand;
            }
            let (sin_a, cos_a) = sin_cos_x4_fast(angles);
            let mut vx = [0.0; 4];
            let mut vy = [0.0; 4];
            let mut shimmer = [0.0; 4];
            for i in 0..4 {
                let column = (xs[i] * cols_over_w).floor();
                let target = (column + 0.5) * col_w + radius * sin_a[i] + (ds[i] - 0.5) * 6.0;
                vx[i] = ((target - xs[i]) * 1.5).clamp(-14.0, 14.0);
                vy[i] = -1.0 - 2.0 * ds[i];
                shimmer[i] = 0.6 + 0.4 * cos_a[i];
            }
            (vx, vy, shimmer)
        },
        |x, y, depth, phase, visible| {
            let column = (x * cols_over_w).floor();
            let strand = if phase < PI { 0.0 } else { PI };
            let (sin_a, cos_a) = fast_math::sin_cos(y * Y_SCALE + t_helix + strand);
            let target = (column + 0.5) * col_w + radius * sin_a + (depth - 0.5) * 6.0;
            let vx = ((target - x) * 1.5).clamp(-14.0, 14.0);
            let vy = -1.0 - 2.0 * depth;
            let shimmer = if visible { 0.6 + 0.4 * cos_a } else { 0.0 };
            (vx, vy, shimmer)
        },
    );
}

#[inline(never)]
fn step_borealis_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let width = space.width;
    let height = space.height;
    let time = space.time;
    let t_vel = time * 0.15;
    let t_s1 = time * 0.12;
    let t_s2 = -time * 0.2;
    let t_ray = time * 0.25;
    let inv_half_h = 2.0 / height;
    let min_y = height * 0.0849;
    let max_y = height * 0.8551;
    let unit = 11.0 * dt <= 1.0;

    #[cfg(target_arch = "aarch64")]
    if sound.is_none() && share >= 1.0 && unit {
        const FADE_SECS: f32 = 2.5;
        const INV_TAU: f32 = 1.0 / TAU;
        let n = particles.len();
        let chunks_end = n & !3;
        let t_vel_u = (t_vel * INV_TAU).fract() - 0.25;
        let t_s1_u = (t_s1 * INV_TAU).fract() - 0.25;
        let t_s2_u = (t_s2 * INV_TAU).fract() - 0.25;
        let t_ray_u = (t_ray * INV_TAU).fract() - 0.25;
        let tone_kx_u = (2.0 / width) * INV_TAU;
        let tone_ky_u = (3.0 / height) * INV_TAU;
        let tone_t_u = (time * 0.06 * INV_TAU).fract() - 0.25;

        let mut idx = 0;
        while idx < chunks_end {
            // SAFETY: NEON available on aarch64; `idx + 4 <= n`.
            unsafe {
                let v_dt = vdupq_n_f32(dt);
                let v_age = vaddq_f32(vld1q_f32(particles.age.as_ptr().add(idx)), v_dt);
                let v_life = vld1q_f32(particles.lifespan.as_ptr().add(idx));
                if vmaxvq_u32(vcgeq_f32(v_age, v_life)) != 0 {
                    step_borealis_subslice(
                        particles, idx, idx + 4, space, dt, inv_half_h, t_vel, t_s1, t_s2, t_ray,
                        min_y, max_y, canvas,
                    );
                    idx += 4;
                    continue;
                }
                vst1q_f32(particles.age.as_mut_ptr().add(idx), v_age);

                let v_x = vld1q_f32(particles.x.as_ptr().add(idx));
                let v_y = vld1q_f32(particles.y.as_ptr().add(idx));
                let v_d = vld1q_f32(particles.depth.as_ptr().add(idx));
                let v_ph = vld1q_f32(particles.phase.as_ptr().add(idx));

                let v_vx = neon_cos_turns(vfmaq_f32(
                    vdupq_n_f32(t_vel_u),
                    v_ph,
                    vdupq_n_f32(INV_TAU),
                ));
                let v_vy = vfmsq_f32(vdupq_n_f32(-4.0), vdupq_n_f32(7.0), v_d);
                let v_nx = vfmaq_f32(v_x, v_vx, v_dt);
                let v_ny = vfmaq_f32(v_y, v_vy, v_dt);

                let in_band = vandq_u32(
                    vcgtq_f32(v_y, vdupq_n_f32(min_y)),
                    vcltq_f32(v_y, vdupq_n_f32(max_y)),
                );
                if vmaxvq_u32(in_band) != 0 {
                    let v_s1 = neon_cos_turns(vfmaq_f32(
                        vdupq_n_f32(t_s1_u),
                        v_x,
                        vdupq_n_f32(0.035 * INV_TAU),
                    ));
                    let v_s2 = neon_cos_turns(vfmaq_f32(
                        vdupq_n_f32(t_s2_u),
                        v_x,
                        vdupq_n_f32(0.08 * INV_TAU),
                    ));
                    let v_sway = vfmaq_f32(v_s1, vdupq_n_f32(0.5), v_s2);
                    let v_hem = vmulq_f32(
                        vdupq_n_f32(height),
                        vfmaq_f32(vdupq_n_f32(0.72), vdupq_n_f32(0.09), v_sway),
                    );
                    let v_above = vmulq_f32(vsubq_f32(v_hem, v_y), vdupq_n_f32(inv_half_h));
                    let zero = vdupq_n_f32(0.0);
                    let one = vdupq_n_f32(1.0);
                    let lit_mask = vandq_u32(vcgtq_f32(v_above, zero), vcltq_f32(v_above, one));
                    if vmaxvq_u32(lit_mask) != 0 {
                        let v_ray_u = vfmaq_f32(
                            vfmaq_f32(vdupq_n_f32(t_ray_u), v_x, vdupq_n_f32(0.16 * INV_TAU)),
                            v_sway,
                            vdupq_n_f32(2.0 * INV_TAU),
                        );
                        let v_rays = vfmaq_f32(
                            vdupq_n_f32(0.6),
                            vdupq_n_f32(0.4),
                            neon_cos_turns(v_ray_u),
                        );
                        let v_fade_ab = vmulq_f32(
                            vminq_f32(vmulq_f32(v_above, vdupq_n_f32(12.0)), one),
                            vsubq_f32(one, v_above),
                        );
                        let v_sh = vbslq_f32(lit_mask, vmulq_f32(v_fade_ab, v_rays), zero);
                        let edge = vminq_f32(v_age, vsubq_f32(v_life, v_age));
                        let v_fade =
                            vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), one);
                        let v_glow = vmulq_f32(
                            vmulq_f32(v_fade, vfmaq_f32(vdupq_n_f32(0.5), vdupq_n_f32(0.5), v_d)),
                            v_sh,
                        );
                        let v_sweep_u = vfmaq_f32(
                            vfmaq_f32(vdupq_n_f32(tone_t_u), v_x, vdupq_n_f32(tone_kx_u)),
                            v_y,
                            vdupq_n_f32(tone_ky_u),
                        );
                        let v_tone = vfmaq_f32(
                            vfmaq_f32(
                                vdupq_n_f32(0.5),
                                vdupq_n_f32(0.35),
                                neon_cos_turns(v_sweep_u),
                            ),
                            vdupq_n_f32(0.3),
                            vsubq_f32(v_d, vdupq_n_f32(0.5)),
                        );

                        let mut glows = [0.0f32; 4];
                        let mut tones = [0.0f32; 4];
                        let mut nxs = [0.0f32; 4];
                        let mut nys = [0.0f32; 4];
                        vst1q_f32(glows.as_mut_ptr(), v_glow);
                        vst1q_f32(tones.as_mut_ptr(), v_tone);
                        vst1q_f32(nxs.as_mut_ptr(), v_nx);
                        vst1q_f32(nys.as_mut_ptr(), v_ny);
                        for i in 0..4 {
                            if glows[i] > 0.0 {
                                canvas.deposit(nxs[i], nys[i], glows[i], tones[i]);
                            }
                        }
                    }
                }

                let zero = vdupq_n_f32(0.0);
                let in_x =
                    vandq_u32(vcgeq_f32(v_nx, zero), vcltq_f32(v_nx, vdupq_n_f32(width)));
                let in_y =
                    vandq_u32(vcgeq_f32(v_ny, zero), vcltq_f32(v_ny, vdupq_n_f32(height)));
                if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                    vst1q_f32(particles.x.as_mut_ptr().add(idx), v_nx);
                    vst1q_f32(particles.y.as_mut_ptr().add(idx), v_ny);
                } else {
                    let mut nxs = [0.0f32; 4];
                    let mut nys = [0.0f32; 4];
                    vst1q_f32(nxs.as_mut_ptr(), v_nx);
                    vst1q_f32(nys.as_mut_ptr(), v_ny);
                    wrap_xy_x4_cold(particles, idx, nxs, nys, width, height);
                }
            }
            idx += 4;
        }
        if chunks_end < n {
            step_borealis_subslice(
                particles, chunks_end, n, space, dt, inv_half_h, t_vel, t_s1, t_s2, t_ray, min_y,
                max_y, canvas,
            );
        }
        return;
    }

    step_borealis_fallback(
        particles, space, dt, share, sound, unit, height, inv_half_h, t_vel, t_s1, t_s2, t_ray,
        min_y, max_y, canvas,
    );
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn step_borealis_fallback(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    unit: bool,
    height: f32,
    inv_half_h: f32,
    t_vel: f32,
    t_s1: f32,
    t_s2: f32,
    t_ray: f32,
    min_y: f32,
    max_y: f32,
    canvas: &mut Canvas,
) {
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        unit,
        canvas,
        |xs, ys, ds, phs| {
            eval_borealis_x4(
                xs, ys, ds, phs, height, inv_half_h, t_vel, t_s1, t_s2, t_ray, min_y, max_y,
            )
        },
        |x, y, depth, phase, visible| {
            eval_borealis_scalar(
                x, y, depth, phase, visible, height, inv_half_h, t_vel, t_s1, t_s2, t_ray, min_y,
                max_y,
            )
        },
    );
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn step_borealis_subslice(
    ps: &mut ParticleSoA,
    start: usize,
    end: usize,
    space: Space,
    dt: f32,
    inv_half_h: f32,
    t_vel: f32,
    t_s1: f32,
    t_s2: f32,
    t_ray: f32,
    min_y: f32,
    max_y: f32,
    canvas: &mut Canvas,
) {
    const FADE_SECS: f32 = 2.5;
    let width = space.width;
    let height = space.height;
    let tone_kx = 2.0 / width;
    let tone_ky = 3.0 / height;
    let tone_t = space.time * 0.06;
    for i in start..end {
        let new_age = ps.age[i] + dt;
        if new_age >= ps.lifespan[i] {
            ps.respawn_at(i, space);
            let x = ps.x[i];
            let y = ps.y[i];
            let (vx, vy, _) = eval_borealis_scalar(
                x, y, ps.depth[i], ps.phase[i], false, height, inv_half_h, t_vel, t_s1, t_s2,
                t_ray, min_y, max_y,
            );
            ps.x[i] = wrap(x + vx * dt, width);
            ps.y[i] = wrap(y + vy * dt, height);
            continue;
        }
        ps.age[i] = new_age;
        let x = ps.x[i];
        let y = ps.y[i];
        let depth = ps.depth[i];
        let phase = ps.phase[i];
        let (vx, vy, shimmer) = eval_borealis_scalar(
            x, y, depth, phase, true, height, inv_half_h, t_vel, t_s1, t_s2, t_ray, min_y, max_y,
        );
        let dx = vx * dt;
        let dy = vy * dt;
        if shimmer > 0.0 {
            let edge = new_age.min(ps.lifespan[i] - new_age);
            let fade = if edge >= FADE_SECS {
                1.0
            } else {
                edge / FADE_SECS
            };
            let glow = fade * (0.5 + 0.5 * depth) * shimmer;
            if glow > 0.0 {
                let sweep = x * tone_kx + y * tone_ky + tone_t;
                let tone = 0.5 + 0.35 * fast_math::sin_cos(sweep).0 + 0.3 * (depth - 0.5);
                deposit_segment(canvas, x, y, dx, dy, glow, tone);
            }
        }
        ps.x[i] = wrap(x + dx, width);
        ps.y[i] = wrap(y + dy, height);
    }
}

#[inline(never)]
fn step_breathe_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let inv_w = 1.0 / space.width;
    let inv_h = 1.0 / space.height;
    let breath = 0.055 * (space.time * 0.45).cos();
    let w_breath = space.width * breath;
    let h_breath = space.height * breath;
    let w_spin = space.width * 0.05;
    let h_spin = space.height * 0.05;
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, _, _| {
            let nx = [
                xs[0] * inv_w - 0.5,
                xs[1] * inv_w - 0.5,
                xs[2] * inv_w - 0.5,
                xs[3] * inv_w - 0.5,
            ];
            let ny = [
                ys[0] * inv_h - 0.5,
                ys[1] * inv_h - 0.5,
                ys[2] * inv_h - 0.5,
                ys[3] * inv_h - 0.5,
            ];
            let sx = sin_x4_fast([TAU * nx[0], TAU * nx[1], TAU * nx[2], TAU * nx[3]]);
            let sy = sin_x4_fast([TAU * ny[0], TAU * ny[1], TAU * ny[2], TAU * ny[3]]);
            let mut vx = [0.0; 4];
            let mut vy = [0.0; 4];
            for i in 0..4 {
                vx[i] = sx[i] * w_breath - ny[i] * w_spin;
                vy[i] = sy[i] * h_breath + nx[i] * h_spin;
            }
            (vx, vy, [1.0; 4])
        },
        |x, y, _, _, _| {
            let nx = x * inv_w - 0.5;
            let ny = y * inv_h - 0.5;
            (
                fast_math::sin_cos(TAU * nx).0 * w_breath - ny * w_spin,
                fast_math::sin_cos(TAU * ny).0 * h_breath + nx * h_spin,
                1.0,
            )
        },
    );
}

#[inline(never)]
fn step_lanterns_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let inv_h = 1.0 / space.height;
    let time = space.time;
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |_, ys, ds, phs| {
            let sv = sin_x4_fast([
                time * (0.3 + 0.3 * ds[0]) + phs[0],
                time * (0.3 + 0.3 * ds[1]) + phs[1],
                time * (0.3 + 0.3 * ds[2]) + phs[2],
                time * (0.3 + 0.3 * ds[3]) + phs[3],
            ]);
            let sf = sin_x4_fast([
                time * (0.8 + ds[0]) + phs[0],
                time * (0.8 + ds[1]) + phs[1],
                time * (0.8 + ds[2]) + phs[2],
                time * (0.8 + ds[3]) + phs[3],
            ]);
            let mut vx = [0.0; 4];
            let mut vy = [0.0; 4];
            let mut shimmer = [0.0; 4];
            for i in 0..4 {
                vx[i] = 3.0 * sv[i];
                vy[i] = -3.0 - 6.0 * ds[i];
                shimmer[i] = (0.25 + 0.75 * (ys[i] * inv_h)) * (0.85 + 0.15 * sf[i]);
            }
            (vx, vy, shimmer)
        },
        |_, y, depth, phase, visible| {
            let vx = 3.0 * fast_math::sin_cos(time * (0.3 + 0.3 * depth) + phase).0;
            let vy = -3.0 - 6.0 * depth;
            let shimmer = if visible {
                let flicker = 0.85 + 0.15 * fast_math::sin_cos(time * (0.8 + depth) + phase).0;
                (0.25 + 0.75 * (y * inv_h)) * flicker
            } else {
                0.0
            };
            (vx, vy, shimmer)
        },
    );
}

#[inline(never)]
fn step_ridges_soa(
    particles: &mut ParticleSoA,
    space: Space,
    history: &History,
    dt: f32,
    canvas: &mut Canvas,
) {
    const FADE_SECS: f32 = 2.5;
    let ridges = RidgesFrame::new(space, history);
    let width = space.width;
    let height = space.height;
    let inv_w = 1.0 / width;
    let dx = dt;
    let unit = 12.0 * dt <= 1.0;
    let n = particles.len();
    let chunks_end = n & !3;

    #[cfg(target_arch = "aarch64")]
    if ridges.cached && unit {
        let max_r = ridges.rows_usize - 1;
        let x_to_band = MAX_HISTORY_BAND_F * inv_w;
        let mut idx = 0;
        if !ridges.any_sound {
            while idx < chunks_end {
                // SAFETY: NEON available on aarch64; `idx + 4 <= n`.
                unsafe {
                    let v_dt = vdupq_n_f32(dt);
                    let v_age = vaddq_f32(vld1q_f32(particles.age.as_ptr().add(idx)), v_dt);
                    let v_life = vld1q_f32(particles.lifespan.as_ptr().add(idx));
                    if vmaxvq_u32(vcgeq_f32(v_age, v_life)) != 0 {
                        step_ridges_subslice(
                            particles, idx, idx + 4, space, dt, &ridges, inv_w, history, canvas,
                        );
                        idx += 4;
                        continue;
                    }
                    vst1q_f32(particles.age.as_mut_ptr().add(idx), v_age);

                    let v_x = vld1q_f32(particles.x.as_ptr().add(idx));
                    let v_y = vld1q_f32(particles.y.as_ptr().add(idx));
                    let v_d = vld1q_f32(particles.depth.as_ptr().add(idx));

                    let v_ru = vcvtq_u32_f32(vmaxq_f32(
                        vmulq_f32(v_y, vdupq_n_f32(ridges.rows_over_h)),
                        vdupq_n_f32(0.0),
                    ));
                    let mut rus = [0u32; 4];
                    vst1q_u32(rus.as_mut_ptr(), v_ru);
                    let bases = [
                        ridges.row_base[(rus[0] as usize).min(max_r)],
                        ridges.row_base[(rus[1] as usize).min(max_r)],
                        ridges.row_base[(rus[2] as usize).min(max_r)],
                        ridges.row_base[(rus[3] as usize).min(max_r)],
                    ];

                    let v_target = vfmaq_f32(
                        vld1q_f32(bases.as_ptr()),
                        vsubq_f32(v_d, vdupq_n_f32(0.5)),
                        vdupq_n_f32(1.5),
                    );
                    let v_vy = vminq_f32(
                        vmaxq_f32(
                            vmulq_f32(vsubq_f32(v_target, v_y), vdupq_n_f32(3.0)),
                            vdupq_n_f32(-12.0),
                        ),
                        vdupq_n_f32(12.0),
                    );
                    let edge = vminq_f32(v_age, vsubq_f32(v_life, v_age));
                    let v_fade =
                        vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
                    let v_glow = vmulq_f32(v_fade, vdupq_n_f32(0.3));
                    let v_nx = vaddq_f32(v_x, vdupq_n_f32(dx));
                    let v_ny = vfmaq_f32(v_y, v_vy, v_dt);

                    let mut glows = [0.0f32; 4];
                    let mut nxs = [0.0f32; 4];
                    let mut nys = [0.0f32; 4];
                    vst1q_f32(glows.as_mut_ptr(), v_glow);
                    vst1q_f32(nxs.as_mut_ptr(), v_nx);
                    vst1q_f32(nys.as_mut_ptr(), v_ny);

                    for i in 0..4 {
                        canvas.deposit(nxs[i], nys[i], glows[i], 0.3);
                    }

                    let zero = vdupq_n_f32(0.0);
                    let in_x = vcltq_f32(v_nx, vdupq_n_f32(width));
                    let in_y = vandq_u32(
                        vcgeq_f32(v_ny, zero),
                        vcltq_f32(v_ny, vdupq_n_f32(height)),
                    );
                    if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                        vst1q_f32(particles.x.as_mut_ptr().add(idx), v_nx);
                        vst1q_f32(particles.y.as_mut_ptr().add(idx), v_ny);
                    } else {
                        wrap_xy_x4_cold(particles, idx, nxs, nys, width, height);
                    }
                }
                idx += 4;
            }
        } else {
            while idx < chunks_end {
                // SAFETY: NEON available on aarch64; `idx + 4 <= n`.
                unsafe {
                    let v_max_band_u = vdupq_n_u32((HISTORY_BANDS - 2) as u32);
                    let v_dt = vdupq_n_f32(dt);
                    let v_age = vaddq_f32(vld1q_f32(particles.age.as_ptr().add(idx)), v_dt);
                    let v_life = vld1q_f32(particles.lifespan.as_ptr().add(idx));
                    if vmaxvq_u32(vcgeq_f32(v_age, v_life)) != 0 {
                        step_ridges_subslice(
                            particles, idx, idx + 4, space, dt, &ridges, inv_w, history, canvas,
                        );
                        idx += 4;
                        continue;
                    }
                    vst1q_f32(particles.age.as_mut_ptr().add(idx), v_age);

                    let v_x = vld1q_f32(particles.x.as_ptr().add(idx));
                    let v_y = vld1q_f32(particles.y.as_ptr().add(idx));
                    let v_d = vld1q_f32(particles.depth.as_ptr().add(idx));

                    let v_across = vmulq_f32(v_x, vdupq_n_f32(inv_w));
                    let v_taper = neon_sin_pi_unit(v_across);

                    let zero = vdupq_n_f32(0.0);
                    let v_ru = vcvtq_u32_f32(vmaxq_f32(
                        vmulq_f32(v_y, vdupq_n_f32(ridges.rows_over_h)),
                        zero,
                    ));
                    let v_pos = vminq_f32(
                        vmaxq_f32(vmulq_f32(v_x, vdupq_n_f32(x_to_band)), zero),
                        vdupq_n_f32(MAX_HISTORY_BAND_F),
                    );
                    let v_band = vminq_u32(vcvtq_u32_f32(v_pos), v_max_band_u);
                    let v_mix = vsubq_f32(v_pos, vcvtq_f32_u32(v_band));

                    let mut rus = [0u32; 4];
                    let mut bands = [0u32; 4];
                    vst1q_u32(rus.as_mut_ptr(), v_ru);
                    vst1q_u32(bands.as_mut_ptr(), v_band);

                    let mut b0 = [0.0f32; 4];
                    let mut b1 = [0.0f32; 4];
                    let mut bases = [0.0f32; 4];
                    for i in 0..4 {
                        let r = (rus[i] as usize).min(max_r);
                        let row = ridges.row_bands[r].assume_init_ref();
                        let bi = bands[i] as usize;
                        b0[i] = row[bi];
                        b1[i] = row[bi + 1];
                        bases[i] = ridges.row_base[r];
                    }

                    let v_b0 = vld1q_f32(b0.as_ptr());
                    let v_h = vfmaq_f32(v_b0, vsubq_f32(vld1q_f32(b1.as_ptr()), v_b0), v_mix);
                    let v_level = vmulq_f32(v_taper, v_h);
                    let v_peak = vmulq_f32(v_level, vdupq_n_f32(RIDGE_SPACING - 4.0));
                    let v_target = vfmaq_f32(
                        vsubq_f32(vld1q_f32(bases.as_ptr()), v_peak),
                        vsubq_f32(v_d, vdupq_n_f32(0.5)),
                        vdupq_n_f32(1.5),
                    );
                    let v_vy = vminq_f32(
                        vmaxq_f32(
                            vmulq_f32(vsubq_f32(v_target, v_y), vdupq_n_f32(3.0)),
                            vdupq_n_f32(-12.0),
                        ),
                        vdupq_n_f32(12.0),
                    );
                    let v_sh = vfmaq_f32(vdupq_n_f32(0.3), vdupq_n_f32(0.7), v_level);
                    let edge = vminq_f32(v_age, vsubq_f32(v_life, v_age));
                    let v_fade =
                        vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
                    let v_glow = vmulq_f32(v_fade, v_sh);

                    let v_nx = vaddq_f32(v_x, vdupq_n_f32(dx));
                    let v_ny = vfmaq_f32(v_y, v_vy, v_dt);

                    let mut glows = [0.0f32; 4];
                    let mut shs = [0.0f32; 4];
                    let mut nxs = [0.0f32; 4];
                    let mut nys = [0.0f32; 4];
                    vst1q_f32(glows.as_mut_ptr(), v_glow);
                    vst1q_f32(shs.as_mut_ptr(), v_sh);
                    vst1q_f32(nxs.as_mut_ptr(), v_nx);
                    vst1q_f32(nys.as_mut_ptr(), v_ny);

                    for i in 0..4 {
                        canvas.deposit(nxs[i], nys[i], glows[i], shs[i]);
                    }

                    let in_x = vcltq_f32(v_nx, vdupq_n_f32(width));
                    let in_y = vandq_u32(
                        vcgeq_f32(v_ny, zero),
                        vcltq_f32(v_ny, vdupq_n_f32(height)),
                    );
                    if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                        vst1q_f32(particles.x.as_mut_ptr().add(idx), v_nx);
                        vst1q_f32(particles.y.as_mut_ptr().add(idx), v_ny);
                    } else {
                        wrap_xy_x4_cold(particles, idx, nxs, nys, width, height);
                    }
                }
                idx += 4;
            }
        }
        if chunks_end < n {
            step_ridges_subslice(
                particles, chunks_end, n, space, dt, &ridges, inv_w, history, canvas,
            );
        }
        return;
    }

    let _ = (dx, unit, chunks_end);
    step_ridges_subslice(particles, 0, n, space, dt, &ridges, inv_w, history, canvas);
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn step_ridges_subslice(
    particles: &mut ParticleSoA,
    start: usize,
    end: usize,
    space: Space,
    dt: f32,
    ridges: &RidgesFrame,
    inv_w: f32,
    history: &History,
    canvas: &mut Canvas,
) {
    step_sound_drawn_range(
        particles,
        start,
        end,
        space,
        dt,
        canvas,
        |x, y, depth, _, vis| eval_ridges_scalar(ridges, x, y, depth, vis, inv_w, history),
    );
}

#[inline(never)]
fn step_eddies_soa(
    particles: &mut ParticleSoA,
    space: Space,
    morph: &Morph,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let frame = morph.eddies_frame(space);
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, ds, _| {
            let (fx, fy) = frame.eval_x4(xs, ys);
            let mut vx = [0.0; 4];
            let mut vy = [0.0; 4];
            for i in 0..4 {
                let pace = 8.0 + 6.0 * ds[i];
                vx[i] = fx[i] * pace;
                vy[i] = fy[i] * pace;
            }
            (vx, vy, [1.0; 4])
        },
        |x, y, depth, _, _| {
            let (vx, vy) = frame.eval(x, y);
            let pace = 8.0 + 6.0 * depth;
            (vx * pace, vy * pace, 1.0)
        },
    );
}

#[inline(never)]
fn step_river_soa(
    particles: &mut ParticleSoA,
    space: Space,
    morph: &Morph,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let frame = morph.meander_frame(space);
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        false,
        canvas,
        |xs, ys, _, _| {
            let (fx, fy) = frame.eval_x4(xs, ys);
            let vx = [fx[0] * 8.0, fx[1] * 8.0, fx[2] * 8.0, fx[3] * 8.0];
            let vy = [
                fy[0] * 8.0 + 11.0,
                fy[1] * 8.0 + 11.0,
                fy[2] * 8.0 + 11.0,
                fy[3] * 8.0 + 11.0,
            ];
            (vx, vy, [1.0; 4])
        },
        |x, y, _, _, _| {
            let (vx, vy) = frame.eval(x, y);
            (vx * 8.0, vy * 8.0 + 11.0, 1.0)
        },
    );
}

#[inline(never)]
fn step_chladni_soa(
    particles: &mut ParticleSoA,
    space: Space,
    morph: &Morph,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let frame = morph.plate_frame(space);
    let unit = 7.0 * dt <= 1.0;
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        unit,
        canvas,
        |xs, ys, _, _| {
            let (dx, dy) = frame.to_still_line_x4(xs, ys);
            let (vx, vy) = sand_drift_x4(dx, dy);
            (vx, vy, [1.0; 4])
        },
        |x, y, _, _, _| {
            let (vx, vy) = sand_drift_fast(frame.to_still_line(x, y));
            (vx, vy, 1.0)
        },
    );
}

#[inline(never)]
fn step_mandala_soa(
    particles: &mut ParticleSoA,
    space: Space,
    morph: &Morph,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let frame = morph.rosette_frame(space);
    let unit = 7.0 * dt <= 1.0;
    step_lit_soa::<true, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        unit,
        canvas,
        |xs, ys, _, _| {
            let (dx, dy) = frame.to_still_rosette_x4(xs, ys);
            let (vx, vy) = sand_drift_x4(dx, dy);
            (vx, vy, [1.0; 4])
        },
        |x, y, _, _, _| {
            let (vx, vy) = sand_drift_fast(frame.to_still_rosette(x, y));
            (vx, vy, 1.0)
        },
    );
}

#[inline(never)]
fn step_black_hole_soa(
    particles: &mut ParticleSoA,
    space: Space,
    camera: Camera,
    history: &History,
    dt: f32,
    canvas: &mut Canvas,
) {
    let frame = BlackHoleFrame::new(space, camera);
    let unit = 35.0 * dt <= 1.0;
    step_sound_drawn_soa(
        particles,
        space,
        dt,
        unit,
        canvas,
        |xs, ys, ds, phs| {
            let batch = [
                particle_view(xs[0], ys[0], ds[0], phs[0]),
                particle_view(xs[1], ys[1], ds[1], phs[1]),
                particle_view(xs[2], ys[2], ds[2], phs[2]),
                particle_view(xs[3], ys[3], ds[3], phs[3]),
            ];
            frame.evaluate_x4(&batch, history)
        },
        |x, y, depth, phase, _| {
            let p = particle_view(x, y, depth, phase);
            frame.evaluate(&p, history)
        },
    );
}

#[inline(never)]
fn step_incense_soa(
    particles: &mut ParticleSoA,
    space: Space,
    history: &History,
    dt: f32,
    canvas: &mut Canvas,
) {
    let frame = IncenseFrame::new(space);
    let unit = 35.0 * dt <= 1.0;
    step_sound_drawn_soa(
        particles,
        space,
        dt,
        unit,
        canvas,
        |xs, ys, ds, phs| {
            let batch = [
                particle_view(xs[0], ys[0], ds[0], phs[0]),
                particle_view(xs[1], ys[1], ds[1], phs[1]),
                particle_view(xs[2], ys[2], ds[2], phs[2]),
                particle_view(xs[3], ys[3], ds[3], phs[3]),
            ];
            frame.evaluate_x4(&batch, history)
        },
        |x, y, depth, phase, _| {
            let p = particle_view(x, y, depth, phase);
            frame.evaluate(&p, history)
        },
    );
}

#[inline(never)]
fn step_harmonograph_soa(
    particles: &mut ParticleSoA,
    space: Space,
    morph: &Morph,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let frame = morph.pendulum_frame();
    let half_w = space.width * 0.5;
    let half_h = space.height * 0.5;
    let w_47 = space.width * 0.47;
    let h_47 = space.height * 0.47;
    let t_now = space.time * 0.03;
    let t_soon = (space.time + LOOK_AHEAD_SECS) * 0.03;
    let unit = 35.0 * dt <= 1.0;
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        unit,
        canvas,
        |xs, ys, ds, phs| {
            let (ax0, ay0) = frame.pendulums_x4([
                phs[0] + t_now,
                phs[1] + t_now,
                phs[2] + t_now,
                phs[3] + t_now,
            ]);
            let (ax1, ay1) = frame.pendulums_x4([
                phs[0] + t_soon,
                phs[1] + t_soon,
                phs[2] + t_soon,
                phs[3] + t_soon,
            ]);
            #[cfg(target_arch = "aarch64")]
            let (now_x, now_y, soon_x, soon_y) = unsafe {
                let v_d = vld1q_f32(ds.as_ptr());
                let v_strand = vrndmq_f32(vmulq_f32(v_d, vdupq_n_f32(6.0)));
                let v_size = vfmsq_f32(vdupq_n_f32(1.0), vdupq_n_f32(0.05), v_strand);
                let v_sx = vmulq_f32(vdupq_n_f32(w_47), v_size);
                let v_sy = vmulq_f32(vdupq_n_f32(h_47), v_size);
                let v_hw = vdupq_n_f32(half_w);
                let v_hh = vdupq_n_f32(half_h);
                let mut nx = [0.0f32; 4];
                let mut ny = [0.0f32; 4];
                let mut sx = [0.0f32; 4];
                let mut sy = [0.0f32; 4];
                vst1q_f32(nx.as_mut_ptr(), vfmaq_f32(v_hw, v_sx, vld1q_f32(ax0.as_ptr())));
                vst1q_f32(ny.as_mut_ptr(), vfmaq_f32(v_hh, v_sy, vld1q_f32(ay0.as_ptr())));
                vst1q_f32(sx.as_mut_ptr(), vfmaq_f32(v_hw, v_sx, vld1q_f32(ax1.as_ptr())));
                vst1q_f32(sy.as_mut_ptr(), vfmaq_f32(v_hh, v_sy, vld1q_f32(ay1.as_ptr())));
                (nx, ny, sx, sy)
            };
            #[cfg(not(target_arch = "aarch64"))]
            let (now_x, now_y, soon_x, soon_y) = {
                let mut now_x = [0.0; 4];
                let mut now_y = [0.0; 4];
                let mut soon_x = [0.0; 4];
                let mut soon_y = [0.0; 4];
                for i in 0..4 {
                    let strand = (ds[i] * 6.0).floor();
                    let size = 1.0 - 0.05 * strand;
                    let sx = w_47 * size;
                    let sy = h_47 * size;
                    now_x[i] = half_w + sx * ax0[i];
                    now_y[i] = half_h + sy * ay0[i];
                    soon_x[i] = half_w + sx * ax1[i];
                    soon_y[i] = half_h + sy * ay1[i];
                }
                (now_x, now_y, soon_x, soon_y)
            };
            let (vx, vy) = glide_from_x4(xs, ys, now_x, now_y, soon_x, soon_y);
            let shimmer = arrival_fast_x4(xs, ys, now_x, now_y);
            (vx, vy, shimmer)
        },
        |x, y, depth, phase, visible| {
            let strand = (depth * 6.0).floor();
            let size = 1.0 - 0.05 * strand;
            let sx = w_47 * size;
            let sy = h_47 * size;
            let (ax0, ay0) = frame.pendulums(phase + t_now);
            let (ax1, ay1) = frame.pendulums(phase + t_soon);
            let now = (half_w + sx * ax0, half_h + sy * ay0);
            let soon = (half_w + sx * ax1, half_h + sy * ay1);
            let (vx, vy) = glide_from_xy(x, y, now, soon);
            let shimmer = if visible {
                arrival_fast_xy(x, y, now)
            } else {
                0.0
            };
            (vx, vy, shimmer)
        },
    );
}

#[inline(never)]
fn step_lorenz_soa(
    particles: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
) {
    let now = LorenzFrame::new(space);
    let soon = LorenzFrame::new(Space {
        time: space.time + LOOK_AHEAD_SECS,
        ..space
    });
    let unit = 35.0 * dt <= 1.0;
    step_lit_soa::<false, _, _>(
        particles,
        space,
        dt,
        share,
        sound,
        unit,
        canvas,
        |xs, ys, _, phs| {
            let (now_x, now_y) = now.place_x4(phs);
            let (soon_x, soon_y) = soon.place_x4(phs);
            let (vx, vy) = glide_from_x4(xs, ys, now_x, now_y, soon_x, soon_y);
            (vx, vy, arrival_fast_x4(xs, ys, now_x, now_y))
        },
        |x, y, _, phase, visible| {
            let place = now.place(phase);
            let (vx, vy) = glide_from_xy(x, y, place, soon.place(phase));
            let shimmer = if visible {
                arrival_fast_xy(x, y, place)
            } else {
                0.0
            };
            (vx, vy, shimmer)
        },
    );
}

#[inline(always)]
fn particle_view(x: f32, y: f32, depth: f32, phase: f32) -> Particle {
    Particle::from_kinematics(x, y, depth, phase)
}

const LOOK_AHEAD_SECS: f32 = 0.03;
const INV_LOOK_AHEAD_SECS: f32 = 1.0 / LOOK_AHEAD_SECS;

#[inline(always)]
fn sand_drift_fast((dx, dy): (f32, f32)) -> (f32, f32) {
    let pace = 7.0 / (7.0 + (dx * dx + dy * dy).sqrt());
    (dx * pace, dy * pace)
}

#[inline(always)]
fn sand_drift_x4(dx: [f32; 4], dy: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON available on aarch64; 4-element arrays are valid for vld1q/vst1q.
        unsafe {
            let vdx = vld1q_f32(dx.as_ptr());
            let vdy = vld1q_f32(dy.as_ptr());
            let d2 = vfmaq_f32(vmulq_f32(vdx, vdx), vdy, vdy);
            let seven = vdupq_n_f32(7.0);
            let pace = vdivq_f32(seven, vaddq_f32(seven, vsqrtq_f32(d2)));
            let mut vx = [0.0f32; 4];
            let mut vy = [0.0f32; 4];
            vst1q_f32(vx.as_mut_ptr(), vmulq_f32(vdx, pace));
            vst1q_f32(vy.as_mut_ptr(), vmulq_f32(vdy, pace));
            (vx, vy)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut vx = [0.0; 4];
        let mut vy = [0.0; 4];
        for i in 0..4 {
            let (fx, fy) = sand_drift_fast((dx[i], dy[i]));
            vx[i] = fx;
            vy[i] = fy;
        }
        (vx, vy)
    }
}

#[inline(always)]
fn glide_from_x4(
    x: [f32; 4],
    y: [f32; 4],
    now_x: [f32; 4],
    now_y: [f32; 4],
    soon_x: [f32; 4],
    soon_y: [f32; 4],
) -> ([f32; 4], [f32; 4]) {
    const TOP_SPEED: f32 = 35.0;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON available on aarch64; 4-element arrays are valid for vld1q/vst1q.
        unsafe {
            let vx_p = vld1q_f32(x.as_ptr());
            let vy_p = vld1q_f32(y.as_ptr());
            let vnx = vld1q_f32(now_x.as_ptr());
            let vny = vld1q_f32(now_y.as_ptr());
            let vsx = vld1q_f32(soon_x.as_ptr());
            let vsy = vld1q_f32(soon_y.as_ptr());
            let inv_la = vdupq_n_f32(INV_LOOK_AHEAD_SECS);
            let four = vdupq_n_f32(4.0);
            let vx = vfmaq_f32(vmulq_f32(vsubq_f32(vsx, vnx), inv_la), vsubq_f32(vnx, vx_p), four);
            let vy = vfmaq_f32(vmulq_f32(vsubq_f32(vsy, vny), inv_la), vsubq_f32(vny, vy_p), four);
            let s2 = vfmaq_f32(vmulq_f32(vx, vx), vy, vy);
            let speed = vmaxq_f32(vsqrtq_f32(s2), vdupq_n_f32(0.01));
            let pace = vminq_f32(vdivq_f32(vdupq_n_f32(TOP_SPEED), speed), vdupq_n_f32(1.0));
            let mut ox = [0.0f32; 4];
            let mut oy = [0.0f32; 4];
            vst1q_f32(ox.as_mut_ptr(), vmulq_f32(vx, pace));
            vst1q_f32(oy.as_mut_ptr(), vmulq_f32(vy, pace));
            (ox, oy)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ox = [0.0; 4];
        let mut oy = [0.0; 4];
        for i in 0..4 {
            let (fx, fy) = glide_from_xy(x[i], y[i], (now_x[i], now_y[i]), (soon_x[i], soon_y[i]));
            ox[i] = fx;
            oy[i] = fy;
        }
        (ox, oy)
    }
}

#[inline(always)]
fn arrival_fast_x4(x: [f32; 4], y: [f32; 4], px: [f32; 4], py: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON available on aarch64; 4-element arrays are valid for vld1q/vst1q.
        unsafe {
            let dx = vsubq_f32(vld1q_f32(px.as_ptr()), vld1q_f32(x.as_ptr()));
            let dy = vsubq_f32(vld1q_f32(py.as_ptr()), vld1q_f32(y.as_ptr()));
            let d2 = vfmaq_f32(vmulq_f32(dx, dx), dy, dy);
            let four = vdupq_n_f32(4.0);
            let far = vcgtq_f32(d2, four);
            let one = vdupq_n_f32(1.0);
            let val = if vmaxvq_u32(far) == 0 {
                one
            } else {
                let dist = vsqrtq_f32(d2);
                let arg = vmaxq_f32(
                    vmulq_f32(vsubq_f32(vdupq_n_f32(2.0), dist), vdupq_n_f32(1.0 / 1.2)),
                    vdupq_n_f32(-80.0),
                );
                vbslq_f32(far, neon_exp_neg(arg), one)
            };
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), val);
            out
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut d2 = [0.0f32; 4];
        let mut any_far = false;
        for i in 0..4 {
            let dx = px[i] - x[i];
            let dy = py[i] - y[i];
            let v = dx * dx + dy * dy;
            d2[i] = v;
            if v > 4.0 {
                any_far = true;
            }
        }
        if !any_far {
            return [1.0; 4];
        }
        let args = [
            if d2[0] > 4.0 { -(d2[0].sqrt() - 2.0) * (1.0 / 1.2) } else { 0.0 },
            if d2[1] > 4.0 { -(d2[1].sqrt() - 2.0) * (1.0 / 1.2) } else { 0.0 },
            if d2[2] > 4.0 { -(d2[2].sqrt() - 2.0) * (1.0 / 1.2) } else { 0.0 },
            if d2[3] > 4.0 { -(d2[3].sqrt() - 2.0) * (1.0 / 1.2) } else { 0.0 },
        ];
        fast_math::exp_x4(args)
    }
}

#[inline(always)]
fn glide_from_xy(x: f32, y: f32, now: (f32, f32), soon: (f32, f32)) -> (f32, f32) {
    const TOP_SPEED: f32 = 35.0;
    let vx = (soon.0 - now.0) * INV_LOOK_AHEAD_SECS + (now.0 - x) * 4.0;
    let vy = (soon.1 - now.1) * INV_LOOK_AHEAD_SECS + (now.1 - y) * 4.0;
    let speed = (vx * vx + vy * vy).sqrt().max(0.01);
    let pace = (TOP_SPEED / speed).min(1.0);
    (vx * pace, vy * pace)
}

#[inline(always)]
fn arrival_fast_xy(x: f32, y: f32, place: (f32, f32)) -> f32 {
    let dx = place.0 - x;
    let dy = place.1 - y;
    let d2 = dx * dx + dy * dy;
    if d2 <= 4.0 {
        1.0
    } else {
        fast_math::exp(-(d2.sqrt() - 2.0) * (1.0 / 1.2))
    }
}

/// Fast 4-wide NEON `atan2(y, x)` for `y >= 0.0` (returns angle in `[0, PI]`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_atan2_pos_y(y: float32x4_t, x: float32x4_t) -> float32x4_t {
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let ax = vabsq_f32(x);
        let mn = vminq_f32(ax, y);
        let mx = vmaxq_f32(ax, y);
        let mx_pos = vcgtq_f32(mx, zero);
        let t = vbslq_f32(mx_pos, vdivq_f32(mn, mx), zero);
        let s = vmulq_f32(t, t);

        let p = vfmaq_f32(vdupq_n_f32(-2.002_674_7e-2), s, vdupq_n_f32(3.866_739e-3));
        let p = vfmaq_f32(vdupq_n_f32(4.891_432e-2), s, p);
        let p = vfmaq_f32(vdupq_n_f32(-8.009_682e-2), s, p);
        let p = vfmaq_f32(vdupq_n_f32(1.086_575_9e-1), s, p);
        let p = vfmaq_f32(vdupq_n_f32(-1.425_704_5e-1), s, p);
        let p = vfmaq_f32(vdupq_n_f32(1.999_868_1e-1), s, p);
        let p = vfmaq_f32(vdupq_n_f32(-3.333_332_2e-1), s, p);
        let r = vfmaq_f32(t, vmulq_f32(t, s), p);

        let r = vbslq_f32(vcgtq_f32(y, ax), vsubq_f32(vdupq_n_f32(FRAC_PI_2), r), r);
        vbslq_f32(vcltq_f32(x, zero), vsubq_f32(vdupq_n_f32(PI), r), r)
    }
}

#[cfg(target_arch = "aarch64")]
const LN2_HI: f32 = f32::from_bits(0x3f31_7000);
#[cfg(target_arch = "aarch64")]
const LN2_LO: f32 = f32::from_bits(0x3805_fdf4);

/// Fast 4-wide NEON `exp(x)` for `x` in `[-80, 0]`, accurate to `< 2e-7`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_exp_neg(x: float32x4_t) -> float32x4_t {
    unsafe {
        let k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
        let r = vfmsq_f32(x, k, vdupq_n_f32(LN2_HI));
        let r = vfmsq_f32(r, k, vdupq_n_f32(LN2_LO));

        let p = vfmaq_f32(vdupq_n_f32(8.363_173e-3), r, vdupq_n_f32(1.392_617_6e-3));
        let p = vfmaq_f32(vdupq_n_f32(4.166_655_5e-2), r, p);
        let p = vfmaq_f32(vdupq_n_f32(1.666_657_7e-1), r, p);
        let p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
        let poly = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0), r), vmulq_f32(r, r), p);

        let ki = vcvtq_s32_f32(k);
        let scale = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vdupq_n_s32(127))));
        vmulq_f32(poly, scale)
    }
}

/// Fast 4-wide NEON `sin(PI * u)` for `u` in `[0, 1]` via 6-FMA even polynomial `cos(PI * (u - 0.5))`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neon_sin_pi_unit(vu: float32x4_t) -> float32x4_t {
    unsafe {
        let r = vmulq_f32(vsubq_f32(vu, vdupq_n_f32(0.5)), vdupq_n_f32(PI));
        let s = vmulq_f32(r, r);
        let p = vfmaq_f32(
            vdupq_n_f32(-2.755_732e-7),
            s,
            vdupq_n_f32(2.087_675_7e-9),
        );
        let p = vfmaq_f32(vdupq_n_f32(2.480_158_8e-5), s, p);
        let p = vfmaq_f32(vdupq_n_f32(-1.388_888_9e-3), s, p);
        let p = vfmaq_f32(vdupq_n_f32(4.166_666_8e-2), s, p);
        let p = vfmaq_f32(vdupq_n_f32(-0.5), s, p);
        vfmaq_f32(vdupq_n_f32(1.0), s, p)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_borealis_x4(
    xs: [f32; 4],
    ys: [f32; 4],
    ds: [f32; 4],
    phs: [f32; 4],
    height: f32,
    inv_half_h: f32,
    t_vel: f32,
    t_s1: f32,
    t_s2: f32,
    t_ray: f32,
    min_y: f32,
    max_y: f32,
) -> ([f32; 4], [f32; 4], [f32; 4]) {
    let vx = sin_x4_fast([
        t_vel + phs[0],
        t_vel + phs[1],
        t_vel + phs[2],
        t_vel + phs[3],
    ]);
    let vy = [
        -4.0 - 7.0 * ds[0],
        -4.0 - 7.0 * ds[1],
        -4.0 - 7.0 * ds[2],
        -4.0 - 7.0 * ds[3],
    ];
    let any_in_band = (ys[0] > min_y && ys[0] < max_y)
        || (ys[1] > min_y && ys[1] < max_y)
        || (ys[2] > min_y && ys[2] < max_y)
        || (ys[3] > min_y && ys[3] < max_y);
    if !any_in_band {
        return (vx, vy, [0.0; 4]);
    }
    let s1 = sin_x4_fast([
        xs[0] * 0.035 + t_s1,
        xs[1] * 0.035 + t_s1,
        xs[2] * 0.035 + t_s1,
        xs[3] * 0.035 + t_s1,
    ]);
    let s2 = sin_x4_fast([
        xs[0] * 0.08 + t_s2,
        xs[1] * 0.08 + t_s2,
        xs[2] * 0.08 + t_s2,
        xs[3] * 0.08 + t_s2,
    ]);
    let mut above = [0.0; 4];
    let mut ray_args = [0.0; 4];
    let mut any_lit = false;
    for i in 0..4 {
        let sway = s1[i] + 0.5 * s2[i];
        let hem = height * (0.72 + 0.09 * sway);
        let ab = (hem - ys[i]) * inv_half_h;
        above[i] = ab;
        ray_args[i] = xs[i] * 0.16 + sway * 2.0 + t_ray;
        if ab > 0.0 && ab < 1.0 {
            any_lit = true;
        }
    }
    if !any_lit {
        return (vx, vy, [0.0; 4]);
    }
    let ray_sins = sin_x4_fast(ray_args);
    let mut shimmer = [0.0; 4];
    for i in 0..4 {
        let ab = above[i];
        if ab > 0.0 && ab < 1.0 {
            let rays = 0.6 + 0.4 * ray_sins[i];
            shimmer[i] = (ab * 12.0).min(1.0) * (1.0 - ab) * rays;
        }
    }
    (vx, vy, shimmer)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_borealis_scalar(
    x: f32,
    y: f32,
    depth: f32,
    phase: f32,
    visible: bool,
    height: f32,
    inv_half_h: f32,
    t_vel: f32,
    t_s1: f32,
    t_s2: f32,
    t_ray: f32,
    min_y: f32,
    max_y: f32,
) -> (f32, f32, f32) {
    let vx = fast_math::sin_cos(t_vel + phase).0;
    let vy = -4.0 - 7.0 * depth;
    let shimmer = if visible && y > min_y && y < max_y {
        let sway =
            fast_math::sin_cos(x * 0.035 + t_s1).0 + 0.5 * fast_math::sin_cos(x * 0.08 + t_s2).0;
        let hem = height * (0.72 + 0.09 * sway);
        let above = (hem - y) * inv_half_h;
        if above <= 0.0 || above >= 1.0 {
            0.0
        } else {
            let rays = 0.6 + 0.4 * fast_math::sin_cos(x * 0.16 + sway * 2.0 + t_ray).0;
            (above * 12.0).min(1.0) * (1.0 - above) * rays
        }
    } else {
        0.0
    };
    (vx, vy, shimmer)
}

#[inline(always)]
fn eval_ridges_scalar(
    ridges: &RidgesFrame,
    x: f32,
    y: f32,
    depth: f32,
    visible: bool,
    inv_w: f32,
    history: &History,
) -> (f32, f32, f32) {
    let r_raw = (y * ridges.rows_over_h) as usize;
    let across = x * inv_w;
    let (h, base) = ridges.sample_row(r_raw, y, across, history);
    let level = fast_math::sin_cos(across * PI).0 * h;
    let peak = level * (RIDGE_SPACING - 4.0);
    let target = base - peak + (depth - 0.5) * 1.5;
    let vy = ((target - y) * 3.0).clamp(-12.0, 12.0);
    let shimmer = if visible { 0.3 + 0.7 * level } else { 0.0 };
    (1.0, vy, shimmer)
}

/// Dedicated flat 4-wide NEON + SoA step for `Halo`: zero closures, zero stack harmonic table,
/// 4 parallel pipelined `neon_cos` waves, 4-wide `atan2_pos_y`, exact `max_active_d2` skip.
#[inline(never)]
fn step_halo_soa(
    particles: &mut ParticleSoA,
    space: Space,
    memory: &Memory,
    dt: f32,
    canvas: &mut Canvas,
) {
    const FADE_SECS: f32 = 2.5;
    const INV_PI: f32 = 1.0 / PI;
    const INV_FALL: f32 = 1.0 / FALL_SPEED;

    let current = CurrentFrame::new(space, 140.0, 0.4);
    let width = space.width;
    let height = space.height;
    let half_w = width * 0.5;
    let half_h = height * 0.5;
    let history = &memory.history;
    let max_active_r = (memory.history_max_age() + 1e-3) * FALL_SPEED;
    let max_active_d2 = max_active_r * max_active_r;
    let unit = current.max_abs_vel() * dt <= 1.0;

    let n = particles.len();
    let chunks_end = n & !3;

    #[cfg(target_arch = "aarch64")]
    if unit {
        let mut idx = 0;
        while idx < chunks_end {
            // SAFETY: NEON available on aarch64; `idx + 4 <= n`.
            unsafe {
                let v_dt = vdupq_n_f32(dt);
                let v_age = vaddq_f32(vld1q_f32(particles.age.as_ptr().add(idx)), v_dt);
                let v_life = vld1q_f32(particles.lifespan.as_ptr().add(idx));
                if vmaxvq_u32(vcgeq_f32(v_age, v_life)) != 0 {
                    step_halo_subslice(
                        particles,
                        idx,
                        idx + 4,
                        space,
                        dt,
                        &current,
                        half_w,
                        half_h,
                        max_active_d2,
                        history,
                        canvas,
                    );
                    idx += 4;
                    continue;
                }
                vst1q_f32(particles.age.as_mut_ptr().add(idx), v_age);

                let v_x = vld1q_f32(particles.x.as_ptr().add(idx));
                let v_y = vld1q_f32(particles.y.as_ptr().add(idx));

                let (v_vx, v_vy) = current.eval_neon(v_x, v_y);
                let v_nx = vfmaq_f32(v_x, v_vx, v_dt);
                let v_ny = vfmaq_f32(v_y, v_vy, v_dt);

                let edge = vminq_f32(v_age, vsubq_f32(v_life, v_age));
                let v_fade =
                    vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));

                let v_dx_c = vsubq_f32(v_x, vdupq_n_f32(half_w));
                let v_dy_c = vsubq_f32(v_y, vdupq_n_f32(half_h));
                let v_d2 = vfmaq_f32(vmulq_f32(v_dx_c, v_dx_c), v_dy_c, v_dy_c);

                let mut nxs = [0.0f32; 4];
                let mut nys = [0.0f32; 4];
                vst1q_f32(nxs.as_mut_ptr(), v_nx);
                vst1q_f32(nys.as_mut_ptr(), v_ny);

                if vmaxvq_u32(vcltq_f32(v_d2, vdupq_n_f32(max_active_d2))) == 0 {
                    let v_glow = vmulq_f32(v_fade, vdupq_n_f32(0.1));
                    let mut glows = [0.0f32; 4];
                    vst1q_f32(glows.as_mut_ptr(), v_glow);
                    for i in 0..4 {
                        canvas.deposit(nxs[i], nys[i], glows[i], 0.1);
                    }
                } else {
                    let v_ages = vmulq_f32(vsqrtq_f32(v_d2), vdupq_n_f32(INV_FALL));
                    let v_pitches = vmulq_f32(
                        neon_atan2_pos_y(vabsq_f32(v_dx_c), v_dy_c),
                        vdupq_n_f32(INV_PI),
                    );
                    let mut d2s = [0.0f32; 4];
                    let mut ages = [0.0f32; 4];
                    let mut pitches = [0.0f32; 4];
                    let mut fades = [0.0f32; 4];
                    vst1q_f32(d2s.as_mut_ptr(), v_d2);
                    vst1q_f32(ages.as_mut_ptr(), v_ages);
                    vst1q_f32(pitches.as_mut_ptr(), v_pitches);
                    vst1q_f32(fades.as_mut_ptr(), v_fade);
                    for i in 0..4 {
                        let sh = if d2s[i] < max_active_d2 {
                            let level = history.level(ages[i], pitches[i]);
                            0.1 + 0.9 * level * level
                        } else {
                            0.1
                        };
                        canvas.deposit(nxs[i], nys[i], fades[i] * sh, sh);
                    }
                }

                let zero = vdupq_n_f32(0.0);
                let in_x =
                    vandq_u32(vcgeq_f32(v_nx, zero), vcltq_f32(v_nx, vdupq_n_f32(width)));
                let in_y =
                    vandq_u32(vcgeq_f32(v_ny, zero), vcltq_f32(v_ny, vdupq_n_f32(height)));
                if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                    vst1q_f32(particles.x.as_mut_ptr().add(idx), v_nx);
                    vst1q_f32(particles.y.as_mut_ptr().add(idx), v_ny);
                } else {
                    wrap_xy_x4_cold(particles, idx, nxs, nys, width, height);
                }
            }
            idx += 4;
        }
        if chunks_end < n {
            step_halo_subslice(
                particles,
                chunks_end,
                n,
                space,
                dt,
                &current,
                half_w,
                half_h,
                max_active_d2,
                history,
                canvas,
            );
        }
        return;
    }

    let _ = (chunks_end, unit, FADE_SECS, INV_PI, INV_FALL);
    step_halo_subslice(
        particles,
        0,
        n,
        space,
        dt,
        &current,
        half_w,
        half_h,
        max_active_d2,
        history,
        canvas,
    );
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn step_halo_subslice(
    particles: &mut ParticleSoA,
    start: usize,
    end: usize,
    space: Space,
    dt: f32,
    current: &CurrentFrame,
    half_w: f32,
    half_h: f32,
    max_active_d2: f32,
    history: &History,
    canvas: &mut Canvas,
) {
    const INV_PI: f32 = 1.0 / PI;
    const INV_FALL: f32 = 1.0 / FALL_SPEED;
    step_sound_drawn_range(particles, start, end, space, dt, canvas, |x, y, _, _, visible| {
        let (vx, vy) = current.eval(x, y);
        let shimmer = if visible {
            let dx = x - half_w;
            let dy = y - half_h;
            let d2 = dx * dx + dy * dy;
            if d2 < max_active_d2 {
                let pitch = fast_math::atan2(dx.abs(), dy) * INV_PI;
                let level = history.level(d2.sqrt() * INV_FALL, pitch);
                0.1 + 0.9 * level * level
            } else {
                0.1
            }
        } else {
            0.0
        };
        (vx, vy, shimmer)
    });
}

/// Dedicated 4-wide SoA step for `Waterfall` (`vx == 0.0`, frame-invariant `dy`, `max_active_y`).
#[inline(never)]
fn step_waterfall_soa(
    ps: &mut ParticleSoA,
    space: Space,
    memory: &Memory,
    dt: f32,
    canvas: &mut Canvas,
) {
    const INV_FALL: f32 = 1.0 / FALL_SPEED;
    const FADE_SECS: f32 = 2.5;
    let width = space.width;
    let height = space.height;
    let inv_w = 1.0 / width;
    let history = &memory.history;
    let max_active_y = (memory.history_max_age() + 1e-3) * FALL_SPEED;
    let dy = FALL_SPEED * dt;
    let unit = dy <= 1.0;

    let n = ps.len();
    let chunks_end = n & !3;
    let mut idx = 0;

    while idx < chunks_end {
        #[cfg(target_arch = "aarch64")]
        let any_respawn = unsafe {
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), vdupq_n_f32(dt));
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            vmaxvq_u32(vcgeq_f32(ages, lifes)) != 0
        };
        #[cfg(not(target_arch = "aarch64"))]
        let any_respawn = ps.age[idx] + dt >= ps.lifespan[idx]
            || ps.age[idx + 1] + dt >= ps.lifespan[idx + 1]
            || ps.age[idx + 2] + dt >= ps.lifespan[idx + 2]
            || ps.age[idx + 3] + dt >= ps.lifespan[idx + 3];

        if any_respawn {
            step_sound_drawn_range(ps, idx, idx + 4, space, dt, canvas, |x, y, _, _, vis| {
                let sh = if vis {
                    if y < max_active_y {
                        let lvl = history.level(y * INV_FALL, x * inv_w);
                        0.1 + 0.9 * lvl * lvl
                    } else {
                        0.1
                    }
                } else {
                    0.0
                };
                (0.0, FALL_SPEED, sh)
            });
            idx += 4;
            continue;
        }

        let xs = [ps.x[idx], ps.x[idx + 1], ps.x[idx + 2], ps.x[idx + 3]];
        let ys = [ps.y[idx], ps.y[idx + 1], ps.y[idx + 2], ps.y[idx + 3]];
        let mut shimmers = [0.1f32; 4];
        for i in 0..4 {
            if ys[i] < max_active_y {
                let lvl = history.level(ys[i] * INV_FALL, xs[i] * inv_w);
                shimmers[i] = 0.1 + 0.9 * lvl * lvl;
            }
        }

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let v_dt = vdupq_n_f32(dt);
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), v_dt);
            vst1q_f32(ps.age.as_mut_ptr().add(idx), ages);
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            let edge = vminq_f32(ages, vsubq_f32(lifes, ages));
            let fade = vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
            let v_glow = vmulq_f32(fade, vld1q_f32(shimmers.as_ptr()));
            let v_ny = vaddq_f32(vld1q_f32(ys.as_ptr()), vdupq_n_f32(dy));

            let mut glows = [0.0f32; 4];
            let mut nys = [0.0f32; 4];
            vst1q_f32(glows.as_mut_ptr(), v_glow);
            vst1q_f32(nys.as_mut_ptr(), v_ny);

            if unit {
                for i in 0..4 {
                    canvas.deposit(xs[i], nys[i], glows[i], shimmers[i]);
                }
            } else {
                for i in 0..4 {
                    deposit_segment(canvas, xs[i], ys[i], 0.0, dy, glows[i], shimmers[i]);
                }
            }

            let v_h = vdupq_n_f32(height);
            let wrapped = vbslq_f32(vcltq_f32(v_ny, v_h), v_ny, vsubq_f32(v_ny, v_h));
            if vminvq_u32(vcltq_f32(wrapped, v_h)) != 0 {
                vst1q_f32(ps.y.as_mut_ptr().add(idx), wrapped);
            } else {
                for (i, &ny) in nys.iter().enumerate() {
                    ps.y[idx + i] = wrap(ny, height);
                }
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..4 {
                let age = ps.age[idx + i] + dt;
                ps.age[idx + i] = age;
                let edge = age.min(ps.lifespan[idx + i] - age);
                let fade = if edge >= FADE_SECS {
                    1.0
                } else {
                    edge / FADE_SECS
                };
                let glow = fade * shimmers[i];
                if unit {
                    canvas.deposit(xs[i], ys[i] + dy, glow, shimmers[i]);
                } else {
                    deposit_segment(canvas, xs[i], ys[i], 0.0, dy, glow, shimmers[i]);
                }
                ps.y[idx + i] = wrap(ys[i] + dy, height);
            }
        }

        idx += 4;
    }

    if chunks_end < n {
        step_sound_drawn_range(ps, chunks_end, n, space, dt, canvas, |x, y, _, _, vis| {
            let sh = if vis {
                if y < max_active_y {
                    let lvl = history.level(y * INV_FALL, x * inv_w);
                    0.1 + 0.9 * lvl * lvl
                } else {
                    0.1
                }
            } else {
                0.0
            };
            (0.0, FALL_SPEED, sh)
        });
    }
}

/// Dedicated 4-wide SoA step for `Reeds` (`vx == 0.0`, 4-lane `max_tip` early-out, branchless y wrap).
#[inline(never)]
fn step_reeds_soa(
    ps: &mut ParticleSoA,
    space: Space,
    history: &History,
    dt: f32,
    canvas: &mut Canvas,
) {
    const FADE_SECS: f32 = 2.5;
    let width = space.width;
    let height = space.height;
    let inv_h = 1.0 / height;
    let reeds = ReedsFrame::new(history, width);
    let unit = 6.0 * dt <= 1.0;

    let n = ps.len();
    let chunks_end = n & !3;
    let mut idx = 0;

    while idx < chunks_end {
        #[cfg(target_arch = "aarch64")]
        let any_respawn = unsafe {
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), vdupq_n_f32(dt));
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            vmaxvq_u32(vcgeq_f32(ages, lifes)) != 0
        };
        #[cfg(not(target_arch = "aarch64"))]
        let any_respawn = ps.age[idx] + dt >= ps.lifespan[idx]
            || ps.age[idx + 1] + dt >= ps.lifespan[idx + 1]
            || ps.age[idx + 2] + dt >= ps.lifespan[idx + 2]
            || ps.age[idx + 3] + dt >= ps.lifespan[idx + 3];

        if any_respawn {
            step_sound_drawn_range(ps, idx, idx + 4, space, dt, canvas, |x, y, depth, _, vis| {
                let vy = -2.0 - 4.0 * depth;
                let sh = if vis {
                    let up = 1.0 - y * inv_h;
                    if up >= reeds.max_tip {
                        0.0
                    } else {
                        let tip = 0.06 + 0.8 * reeds.sample(x);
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
                (0.0, vy, sh)
            });
            idx += 4;
            continue;
        }

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let v_dt = vdupq_n_f32(dt);
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), v_dt);
            vst1q_f32(ps.age.as_mut_ptr().add(idx), ages);
            let v_y = vld1q_f32(ps.y.as_ptr().add(idx));
            let v_d = vld1q_f32(ps.depth.as_ptr().add(idx));
            let v_vy = vfmsq_f32(vdupq_n_f32(-2.0), vdupq_n_f32(4.0), v_d);
            let v_dy = vmulq_f32(v_vy, v_dt);
            let v_ny = vaddq_f32(v_y, v_dy);
            let v_up = vfmsq_f32(vdupq_n_f32(1.0), v_y, vdupq_n_f32(inv_h));

            if vmaxvq_u32(vcltq_f32(v_up, vdupq_n_f32(reeds.max_tip))) != 0 {
                let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
                let edge = vminq_f32(ages, vsubq_f32(lifes, ages));
                let v_fade = vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
                let mut ups = [0.0f32; 4];
                let mut fades = [0.0f32; 4];
                let mut nys = [0.0f32; 4];
                vst1q_f32(ups.as_mut_ptr(), v_up);
                vst1q_f32(fades.as_mut_ptr(), v_fade);
                vst1q_f32(nys.as_mut_ptr(), v_ny);
                for i in 0..4 {
                    let up = ups[i];
                    if up < reeds.max_tip {
                        let x = ps.x[idx + i];
                        let tip = 0.06 + 0.8 * reeds.sample(x);
                        if up < tip {
                            let inside = ((tip - up) * 12.5).min(1.0);
                            let sh = inside * (0.25 + 0.75 * up / tip);
                            let glow = fades[i] * sh;
                            if unit {
                                canvas.deposit(x, nys[i], glow, sh);
                            } else {
                                let y = ps.y[idx + i];
                                deposit_segment(canvas, x, y, 0.0, nys[i] - y, glow, sh);
                            }
                        }
                    }
                }
            }

            let zero = vdupq_n_f32(0.0);
            let v_h = vdupq_n_f32(height);
            let wrapped = vbslq_f32(vcgeq_f32(v_ny, zero), v_ny, vaddq_f32(v_ny, v_h));
            if vminvq_u32(vcgeq_f32(wrapped, zero)) != 0 {
                vst1q_f32(ps.y.as_mut_ptr().add(idx), wrapped);
            } else {
                let mut nys = [0.0f32; 4];
                vst1q_f32(nys.as_mut_ptr(), v_ny);
                for (i, &ny) in nys.iter().enumerate() {
                    ps.y[idx + i] = wrap(ny, height);
                }
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..4 {
                let age = ps.age[idx + i] + dt;
                ps.age[idx + i] = age;
                let y = ps.y[idx + i];
                let dy = (-2.0 - 4.0 * ps.depth[idx + i]) * dt;
                let up = 1.0 - y * inv_h;
                if up < reeds.max_tip {
                    let x = ps.x[idx + i];
                    let tip = 0.06 + 0.8 * reeds.sample(x);
                    if up < tip {
                        let inside = ((tip - up) * 12.5).min(1.0);
                        let sh = inside * (0.25 + 0.75 * up / tip);
                        let edge = age.min(ps.lifespan[idx + i] - age);
                        let fade = if edge >= FADE_SECS {
                            1.0
                        } else {
                            edge / FADE_SECS
                        };
                        let glow = fade * sh;
                        if unit {
                            canvas.deposit(x, y + dy, glow, sh);
                        } else {
                            deposit_segment(canvas, x, y, 0.0, dy, glow, sh);
                        }
                    }
                }
                ps.y[idx + i] = wrap(y + dy, height);
            }
        }

        idx += 4;
    }

    if chunks_end < n {
        step_sound_drawn_range(ps, chunks_end, n, space, dt, canvas, |x, y, depth, _, vis| {
            let vy = -2.0 - 4.0 * depth;
            let sh = if vis {
                let up = 1.0 - y * inv_h;
                if up >= reeds.max_tip {
                    0.0
                } else {
                    let tip = 0.06 + 0.8 * reeds.sample(x);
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
            (0.0, vy, sh)
        });
    }
}

#[derive(Clone, Copy, Default)]
struct CurrentWave {
    kx: f32,
    ky: f32,
    phi_turns: f32,
    kx_tau: f32,
    ky_tau: f32,
    phi: f32,
    ax: f32,
    ay: f32,
}

struct CurrentFrame {
    waves: [CurrentWave; 4],
    count: usize,
    max_abs_vel: f32,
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
        let mut count = 0usize;
        let mut sum_ax = 0.0f32;
        let mut sum_ay = 0.0f32;
        let inv_w = 1.0 / space.width;
        let inv_h = 1.0 / space.height;

        for (across, down, drift) in WAVES {
            let across = (across * space.width / wavelength).round();
            let down = (down * space.height / wavelength).round();
            let (kx, ky) = (across * inv_w, down * inv_h);
            let length = kx.hypot(ky);
            if length == 0.0 {
                continue;
            }
            let coeff = 0.7 * scale / length;
            let ax = ky * coeff;
            let ay = -kx * coeff;
            sum_ax += ax.abs();
            sum_ay += ay.abs();
            let phi_turns = (space.time * drift).fract();
            waves[count] = CurrentWave {
                kx,
                ky,
                phi_turns,
                kx_tau: kx * TAU,
                ky_tau: ky * TAU,
                phi: space.time * drift * TAU,
                ax,
                ay,
            };
            count += 1;
        }

        Self {
            waves,
            count,
            max_abs_vel: sum_ax.max(sum_ay),
        }
    }

    #[inline(always)]
    fn max_abs_vel(&self) -> f32 {
        self.max_abs_vel
    }

    #[inline(always)]
    fn eval(&self, x: f32, y: f32) -> (f32, f32) {
        let mut fx = 0.0f32;
        let mut fy = 0.0f32;
        for w in &self.waves[..self.count] {
            let wave = fast_math::sin_cos(x * w.kx_tau + y * w.ky_tau + w.phi).1;
            fx += w.ax * wave;
            fy += w.ay * wave;
        }
        (fx, fy)
    }

    /// Fully unrolled, zero-stack, zero-branch 4-wave NEON evaluation via 11-op `neon_cos_turns`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn eval_neon(&self, vx: float32x4_t, vy: float32x4_t) -> (float32x4_t, float32x4_t) {
        unsafe {
            let w0 = &self.waves[0];
            let w1 = &self.waves[1];
            let w2 = &self.waves[2];
            let w3 = &self.waves[3];

            let u0 = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(w0.phi_turns), vx, vdupq_n_f32(w0.kx)),
                vy,
                vdupq_n_f32(w0.ky),
            );
            let u1 = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(w1.phi_turns), vx, vdupq_n_f32(w1.kx)),
                vy,
                vdupq_n_f32(w1.ky),
            );
            let u2 = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(w2.phi_turns), vx, vdupq_n_f32(w2.kx)),
                vy,
                vdupq_n_f32(w2.ky),
            );
            let u3 = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(w3.phi_turns), vx, vdupq_n_f32(w3.kx)),
                vy,
                vdupq_n_f32(w3.ky),
            );

            let c0 = neon_cos_turns(u0);
            let c1 = neon_cos_turns(u1);
            let c2 = neon_cos_turns(u2);
            let c3 = neon_cos_turns(u3);

            let fx01 = vfmaq_f32(vmulq_f32(vdupq_n_f32(w0.ax), c0), vdupq_n_f32(w1.ax), c1);
            let fx23 = vfmaq_f32(vmulq_f32(vdupq_n_f32(w2.ax), c2), vdupq_n_f32(w3.ax), c3);
            let fy01 = vfmaq_f32(vmulq_f32(vdupq_n_f32(w0.ay), c0), vdupq_n_f32(w1.ay), c1);
            let fy23 = vfmaq_f32(vmulq_f32(vdupq_n_f32(w2.ay), c2), vdupq_n_f32(w3.ay), c3);
            (vaddq_f32(fx01, fx23), vaddq_f32(fy01, fy23))
        }
    }

    #[inline(always)]
    fn eval_x4(&self, xs: [f32; 4], ys: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                let (fx, fy) = self.eval_neon(vld1q_f32(xs.as_ptr()), vld1q_f32(ys.as_ptr()));
                let mut fx_out = [0.0f32; 4];
                let mut fy_out = [0.0f32; 4];
                vst1q_f32(fx_out.as_mut_ptr(), fx);
                vst1q_f32(fy_out.as_mut_ptr(), fy);
                (fx_out, fy_out)
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut fx = [0.0f32; 4];
            let mut fy = [0.0f32; 4];
            for w in &self.waves[..self.count] {
                let (_, waves) = sin_cos_x4_fast([
                    xs[0] * w.kx_tau + ys[0] * w.ky_tau + w.phi,
                    xs[1] * w.kx_tau + ys[1] * w.ky_tau + w.phi,
                    xs[2] * w.kx_tau + ys[2] * w.ky_tau + w.phi,
                    xs[3] * w.kx_tau + ys[3] * w.ky_tau + w.phi,
                ]);
                for i in 0..4 {
                    fx[i] += w.ax * waves[i];
                    fy[i] += w.ay * waves[i];
                }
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
    count: usize,
    grid: [u16; RIPPLE_GRID_X * RIPPLE_GRID_Y],
    x_to_cell: f32,
    y_to_cell: f32,
}

impl RipplesFrame {
    #[inline(always)]
    fn empty() -> Self {
        Self {
            drops: [RippleDrop::default(); 12],
            count: 0,
            grid: [0u16; RIPPLE_GRID_X * RIPPLE_GRID_Y],
            x_to_cell: 0.0,
            y_to_cell: 0.0,
        }
    }

    #[inline(never)]
    fn fill(&mut self, space: Space) {
        const LIFE_SECS: f32 = 10.0;
        const RING_SPEED: f32 = 9.0;
        const DOTS_PER_DROP: f32 = 6000.0;
        const BAND: f32 = 15.0;

        let total = (space.width * space.height / DOTS_PER_DROP).clamp(2.0, 12.0) as usize;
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
            self.drops[count] = RippleDrop {
                x,
                y,
                radius,
                fade,
                r_min_sq: r_min * r_min,
                r_max_sq: r_max * r_max,
            };
            count += 1;
        }

        let x_to_cell = RIPPLE_GRID_X as f32 / space.width;
        let y_to_cell = RIPPLE_GRID_Y as f32 / space.height;
        let cell_w = space.width / RIPPLE_GRID_X as f32;
        let cell_h = space.height / RIPPLE_GRID_Y as f32;
        for (idx, drop) in self.drops[..count].iter().enumerate() {
            let bit = 1u16 << idx;
            let r_max = drop.radius + BAND;
            let cy0 =
                (((drop.y - r_max) * y_to_cell).floor().max(0.0) as usize).min(RIPPLE_GRID_Y - 1);
            let cy1 =
                (((drop.y + r_max) * y_to_cell).floor().max(0.0) as usize).min(RIPPLE_GRID_Y - 1);
            let cx0 =
                (((drop.x - r_max) * x_to_cell).floor().max(0.0) as usize).min(RIPPLE_GRID_X - 1);
            let cx1 =
                (((drop.x + r_max) * x_to_cell).floor().max(0.0) as usize).min(RIPPLE_GRID_X - 1);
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
                        self.grid[row_off + cx] |= bit;
                    }
                }
            }
        }

        self.count = count;
        self.x_to_cell = x_to_cell;
        self.y_to_cell = y_to_cell;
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

    /// Spatial-grid-filtered, branchless 4-particle NEON evaluation: evaluates ONLY the union of
    /// drops intersecting the 4 particles' 32×32 cells (~3-4 drops instead of 12) with zero inner
    /// branches!
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn eval_neon(&self, vx: float32x4_t, vy: float32x4_t) -> float32x4_t {
        unsafe {
            let v_cx = vcvtq_u32_f32(vminq_f32(
                vmaxq_f32(vmulq_f32(vx, vdupq_n_f32(self.x_to_cell)), vdupq_n_f32(0.0)),
                vdupq_n_f32((RIPPLE_GRID_X - 1) as f32),
            ));
            let v_cy = vcvtq_u32_f32(vminq_f32(
                vmaxq_f32(vmulq_f32(vy, vdupq_n_f32(self.y_to_cell)), vdupq_n_f32(0.0)),
                vdupq_n_f32((RIPPLE_GRID_Y - 1) as f32),
            ));
            let v_cell = vorrq_u32(vshlq_n_u32::<5>(v_cy), v_cx);
            let mut cells = [0u32; 4];
            vst1q_u32(cells.as_mut_ptr(), v_cell);
            let mut mask = self.grid[cells[0] as usize & 1023]
                | self.grid[cells[1] as usize & 1023]
                | self.grid[cells[2] as usize & 1023]
                | self.grid[cells[3] as usize & 1023];

            let mut v_light = vdupq_n_f32(0.05);
            if mask == 0 {
                return v_light;
            }
            let v_neg_inv_16 = vdupq_n_f32(-0.0625);
            let v_min_arg = vdupq_n_f32(-20.0);
            while (mask & mask.wrapping_sub(1)) != 0 {
                let idx0 = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx1 = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let d0 = &self.drops[idx0];
                let d1 = &self.drops[idx1];
                let dx0 = vsubq_f32(vx, vdupq_n_f32(d0.x));
                let dy0 = vsubq_f32(vy, vdupq_n_f32(d0.y));
                let dx1 = vsubq_f32(vx, vdupq_n_f32(d1.x));
                let dy1 = vsubq_f32(vy, vdupq_n_f32(d1.y));
                let d2_0 = vfmaq_f32(vmulq_f32(dx0, dx0), dy0, dy0);
                let d2_1 = vfmaq_f32(vmulq_f32(dx1, dx1), dy1, dy1);
                let fr0 = vsubq_f32(vsqrtq_f32(d2_0), vdupq_n_f32(d0.radius));
                let fr1 = vsubq_f32(vsqrtq_f32(d2_1), vdupq_n_f32(d1.radius));
                let arg0 = vmaxq_f32(vmulq_f32(vmulq_f32(fr0, fr0), v_neg_inv_16), v_min_arg);
                let arg1 = vmaxq_f32(vmulq_f32(vmulq_f32(fr1, fr1), v_neg_inv_16), v_min_arg);
                v_light = vfmaq_f32(v_light, neon_exp_neg(arg0), vdupq_n_f32(d0.fade));
                v_light = vfmaq_f32(v_light, neon_exp_neg(arg1), vdupq_n_f32(d1.fade));
            }
            if mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                let drop = &self.drops[idx];
                let dx = vsubq_f32(vx, vdupq_n_f32(drop.x));
                let dy = vsubq_f32(vy, vdupq_n_f32(drop.y));
                let d2 = vfmaq_f32(vmulq_f32(dx, dx), dy, dy);
                let fr = vsubq_f32(vsqrtq_f32(d2), vdupq_n_f32(drop.radius));
                let arg = vmaxq_f32(vmulq_f32(vmulq_f32(fr, fr), v_neg_inv_16), v_min_arg);
                v_light = vfmaq_f32(v_light, neon_exp_neg(arg), vdupq_n_f32(drop.fade));
            }
            let _ = self.count;
            vminq_f32(v_light, vdupq_n_f32(1.0))
        }
    }

    #[inline(always)]
    fn eval_x4(&self, xs: [f32; 4], ys: [f32; 4]) -> [f32; 4] {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                let r = self.eval_neon(vld1q_f32(xs.as_ptr()), vld1q_f32(ys.as_ptr()));
                let mut out = [0.0f32; 4];
                vst1q_f32(out.as_mut_ptr(), r);
                out
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            [
                self.eval(xs[0], ys[0]),
                self.eval(xs[1], ys[1]),
                self.eval(xs[2], ys[2]),
                self.eval(xs[3], ys[3]),
            ]
        }
    }
}

const HISTORY_BANDS: usize = 24;
const MAX_HISTORY_BAND_F: f32 = (HISTORY_BANDS - 1) as f32;

#[inline(always)]
fn fill_history_bands(out: &mut [f32; HISTORY_BANDS], history: &History, age: f32) -> bool {
    let mut any = false;
    for (i, slot) in out.iter_mut().enumerate() {
        let mut p = i as f32 / MAX_HISTORY_BAND_F;
        if i > 0 && i < HISTORY_BANDS - 1 && (p * MAX_HISTORY_BAND_F) < (i as f32) {
            p = p.next_up();
        }
        let v = history.level(age, p);
        *slot = v;
        if v > 0.0 {
            any = true;
        }
    }
    any
}

#[inline(always)]
fn sample_history_bands(history: &History, age: f32) -> [f32; HISTORY_BANDS] {
    let mut bands = [0.0f32; HISTORY_BANDS];
    fill_history_bands(&mut bands, history, age);
    bands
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
            x_to_band: MAX_HISTORY_BAND_F / width,
            max_tip: 0.06 + 0.8 * max_level,
        }
    }

    #[inline(always)]
    fn sample(&self, x: f32) -> f32 {
        let pos = (x * self.x_to_band).clamp(0.0, MAX_HISTORY_BAND_F);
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
    row_bands: [MaybeUninit<[f32; HISTORY_BANDS]>; MAX_RIDGE_ROWS],
    cached: bool,
    any_sound: bool,
}

impl RidgesFrame {
    fn new(space: Space, history: &History) -> Self {
        const ROW_DELAY_SECS: f32 = 0.6;
        let rows = ridge_rows(space.height);
        let rows_usize = rows as usize;
        let row_h = space.height / rows;
        let cached = rows_usize <= MAX_RIDGE_ROWS;
        let mut row_bands: [MaybeUninit<[f32; HISTORY_BANDS]>; MAX_RIDGE_ROWS] =
            [MaybeUninit::uninit(); MAX_RIDGE_ROWS];
        let mut row_base = [0.0f32; MAX_RIDGE_ROWS];
        let mut any_sound = false;
        if cached {
            for r in 0..rows_usize {
                let rows_behind = rows - 1.0 - r as f32;
                let dst = row_bands[r].write([0.0f32; HISTORY_BANDS]);
                if fill_history_bands(dst, history, rows_behind * ROW_DELAY_SECS) {
                    any_sound = true;
                }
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
            any_sound,
        }
    }

    #[inline(always)]
    fn sample_row(&self, r_raw: usize, y: f32, across: f32, history: &History) -> (f32, f32) {
        const ROW_DELAY_SECS: f32 = 0.6;
        if self.cached {
            let r = r_raw.min(self.rows_usize - 1);
            let pos = across.clamp(0.0, 1.0) * MAX_HISTORY_BAND_F;
            // SAFETY: when `self.cached` is true, `row_bands[0..self.rows_usize]` are initialized.
            let row = unsafe { self.row_bands[r].assume_init_ref() };
            let h = interp_bands(row, pos);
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
        ..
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
                    | Pattern::BlackHoleOrbit
                    | Pattern::Mandala
                    | Pattern::Harmonograph
                    | Pattern::Incense
                    | Pattern::Lorenz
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
