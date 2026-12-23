use std::f32::consts::TAU;

use crate::{
    fast_math,
    field::{Particle, Space},
    history::History,
};

const RISE_SPEED: f32 = 11.0;
const RETURN_SPEED: f32 = 30.0;
const TIP: f32 = 0.9;
const STICK_SHARE: f32 = 0.05;
const TOP_SPEED: f32 = 35.0;
const LOOK_AHEAD_SECS: f32 = 0.03;
const INV_LOOK_AHEAD: f32 = 1.0 / LOOK_AHEAD_SECS;
const INV_ARRIVAL_FADE: f32 = 1.0 / 1.2;
const INV_TAU: f32 = 1.0 / TAU;

/// Frame-precomputed incense evaluator fusing `glide(place)` and `light * arrival(place)`.
pub struct IncenseFrame {
    tip_x: f32,
    tip_y: f32,
    stick_len: f32,
    inv_height: f32,
    inv_tip_y: f32,
    climb_secs: f32,
    cycle_secs: f32,
    time_phase_now: f32,
    time_phase_soon: f32,
    k_rolls: [f32; 3],
    rise_now: [f32; 3],
    rise_soon: [f32; 3],
    c_sway_x: f32,
    c_big: f32,
    c_small: f32,
    c_sheet_x: f32,
}

impl IncenseFrame {
    pub fn new(space: Space) -> Self {
        let tip_x = space.width * 0.5;
        let tip_y = space.height * TIP;
        let size = space.width.min(space.height * 0.6);
        let climb_secs = tip_y / RISE_SPEED;
        let cycle_secs = climb_secs + space.height / RETURN_SPEED;
        let time_now = space.time;
        let time_soon = space.time + LOOK_AHEAD_SECS;

        Self {
            tip_x,
            tip_y,
            stick_len: space.height - tip_y,
            inv_height: if space.height > 0.0 {
                1.0 / space.height
            } else {
                0.0
            },
            inv_tip_y: if tip_y > 0.0 { 1.0 / tip_y } else { 0.0 },
            climb_secs,
            cycle_secs,
            time_phase_now: if cycle_secs > 0.0 {
                time_now / cycle_secs
            } else {
                0.0
            },
            time_phase_soon: if cycle_secs > 0.0 {
                time_soon / cycle_secs
            } else {
                0.0
            },
            k_rolls: if size > 0.0 {
                [TAU / (2.3 * size), TAU / (0.83 * size), TAU / (0.47 * size)]
            } else {
                [0.0; 3]
            },
            rise_now: [
                RISE_SPEED * 0.7 * time_now,
                RISE_SPEED * 0.85 * time_now,
                RISE_SPEED * 0.9 * time_now,
            ],
            rise_soon: [
                RISE_SPEED * 0.7 * time_soon,
                RISE_SPEED * 0.85 * time_soon,
                RISE_SPEED * 0.9 * time_soon,
            ],
            c_sway_x: 0.13 * size,
            c_big: 0.19 * size,
            c_small: 0.095 * size,
            c_sheet_x: 0.16 * size,
        }
    }

    /// Evaluates fused `(vx, vy, shimmer)` for one particle.
    #[inline(always)]
    pub fn evaluate(&self, particle: &Particle, history: &History) -> (f32, f32, f32) {
        let share = (particle.depth * 61.0).fract();
        if share < STICK_SHARE {
            let down = share / STICK_SHARE;
            let now = (self.tip_x, self.tip_y + down * self.stick_len);
            let vx = (now.0 - particle.x) * 4.0;
            let vy = (now.1 - particle.y) * 4.0;
            let speed = (vx * vx + vy * vy).sqrt().max(0.01);
            let pace = (TOP_SPEED / speed).min(1.0);
            let light = if down < 0.12 { 1.0 } else { 0.22 };
            return (vx * pace, vy * pace, light * arrival_fast(particle, now));
        }

        let base_phase = particle.phase * INV_TAU;
        let secs_now = (base_phase + self.time_phase_now).fract() * self.cycle_secs;
        let secs_soon = (base_phase + self.time_phase_soon).fract() * self.cycle_secs;

        if secs_now >= self.climb_secs {
            let now = (self.tip_x, self.tip_y);
            let soon = if secs_soon < self.climb_secs {
                let sheet = wisp(particle);
                self.plume(secs_soon * RISE_SPEED, sheet, &self.rise_soon)
            } else {
                now
            };
            let (vx, vy) = glide_vel(particle, now, soon);
            return (vx, vy, 0.0);
        }

        let climbed_now = secs_now * RISE_SPEED;
        let sheet = wisp(particle);
        let now = self.plume(climbed_now, sheet, &self.rise_now);
        let soon = if secs_soon < self.climb_secs {
            self.plume(secs_soon * RISE_SPEED, sheet, &self.rise_soon)
        } else {
            (self.tip_x, self.tip_y)
        };
        let (vx, vy) = glide_vel(particle, now, soon);

        let heard = history.level_averaged(secs_now, 6, 3, particle.depth);
        let thinning = (1.0 - climbed_now * self.inv_tip_y).max(0.0);
        let light = fast_math::pow_0_55(thinning) * (0.55 + 0.45 * heard);
        (vx, vy, light * arrival_fast(particle, now))
    }

    #[inline(always)]
    fn plume(&self, climbed: f32, sheet: f32, rise: &[f32; 3]) -> (f32, f32) {
        let unrest = smoothstep((climbed * self.inv_height - 0.12) * (1.0 / 0.6));
        if unrest == 0.0 {
            return (self.tip_x, self.tip_y - climbed);
        }
        let su = sheet * unrest;
        let args = [
            (climbed - rise[0]) * self.k_rolls[0] + su * 0.8,
            (climbed - rise[1]) * self.k_rolls[1] + su * 2.0,
            (climbed - rise[2]) * self.k_rolls[2] + su * 3.4,
            0.0,
        ];
        let (sin_v, cos_v) = fast_math::sin_cos_x4(args);
        let big = self.c_big * unrest;
        let small = self.c_small * unrest * unrest;
        (
            self.tip_x
                + self.c_sway_x * unrest * sin_v[0]
                + big * sin_v[1]
                + small * sin_v[2]
                + self.c_sheet_x * su,
            self.tip_y - climbed + big * cos_v[1] + small * cos_v[2],
        )
    }
}

#[inline(always)]
fn glide_vel(particle: &Particle, now: (f32, f32), soon: (f32, f32)) -> (f32, f32) {
    let vx = (soon.0 - now.0) * INV_LOOK_AHEAD + (now.0 - particle.x) * 4.0;
    let vy = (soon.1 - now.1) * INV_LOOK_AHEAD + (now.1 - particle.y) * 4.0;
    let speed = (vx * vx + vy * vy).sqrt().max(0.01);
    let pace = (TOP_SPEED / speed).min(1.0);
    (vx * pace, vy * pace)
}

#[inline(always)]
fn arrival_fast(particle: &Particle, place: (f32, f32)) -> f32 {
    let dx = place.0 - particle.x;
    let dy = place.1 - particle.y;
    let away = (dx * dx + dy * dy).sqrt();
    if away <= 2.0 {
        1.0
    } else {
        fast_math::exp((2.0 - away) * INV_ARRIVAL_FADE)
    }
}

/// Where a particle is in the plume: a still thread at first, rolling over into curls as it climbs.
pub fn place(particle: &Particle, space: Space) -> (f32, f32) {
    let tip = (space.width / 2.0, space.height * TIP);
    if let Some(down) = down_the_stick(particle) {
        return (tip.0, tip.1 + down * (space.height - tip.1));
    }
    let Some(climbed) = climbed(particle, space) else {
        return tip;
    };

    let size = space.width.min(space.height * 0.6);
    let unrest = smoothstep((climbed / space.height - 0.12) / 0.6);
    let sheet = wisp(particle);
    // Waves climb almost as fast as the smoke does, so the curls ride up with it.
    let roll = |length: f32, pace: f32, fold: f32| {
        let turns = (climbed - RISE_SPEED * pace * space.time) / (length * size);
        (turns * TAU + sheet * fold * unrest).sin_cos()
    };
    let (sway, _) = roll(2.3, 0.7, 0.8);
    let (big_x, big_y) = roll(0.83, 0.85, 2.0);
    let (small_x, small_y) = roll(0.47, 0.9, 3.4);

    let (big, small) = (0.19 * size * unrest, 0.095 * size * unrest * unrest);
    (
        tip.0
            + 0.13 * size * unrest * sway
            + big * big_x
            + small * small_x
            + 0.16 * size * unrest * sheet,
        tip.1 - climbed + big * big_y + small * small_y,
    )
}

/// Smoke thins as it climbs, and carries up the loudness from when it left the stick.
pub fn light(particle: &Particle, space: Space, history: &History) -> f32 {
    if let Some(down) = down_the_stick(particle) {
        return if down < 0.12 { 1.0 } else { 0.22 };
    }
    let Some(climbed) = climbed(particle, space) else {
        return 0.0;
    };
    let heard = [0.0, 0.3, 0.6]
        .map(|delay| history.level(climbed / RISE_SPEED + delay, particle.depth))
        .iter()
        .sum::<f32>()
        / 3.0;
    let thinning = 1.0 - climbed / (space.height * TIP);
    thinning.max(0.0).powf(0.55) * (0.55 + 0.45 * heard)
}

/// How far up the smoke has climbed, or nothing while it's on its way back to the stick.
fn climbed(particle: &Particle, space: Space) -> Option<f32> {
    let climb_secs = space.height * TIP / RISE_SPEED;
    let cycle_secs = climb_secs + space.height / RETURN_SPEED;
    let secs = (particle.phase / TAU + space.time / cycle_secs).fract() * cycle_secs;
    (secs < climb_secs).then_some(secs * RISE_SPEED)
}

/// Which side of the plume a particle keeps to, from -0.5 to 0.5, gathered into separate wisps.
fn wisp(particle: &Particle) -> f32 {
    const WISPS: f32 = 7.0;
    let across = particle.depth * WISPS;
    (across.floor() + 0.5 + (across.fract() - 0.5) * 0.35) / WISPS - 0.5
}

/// A few particles draw the stick itself, from the glowing tip at 0 down to 1.
fn down_the_stick(particle: &Particle) -> Option<f32> {
    let share = (particle.depth * 61.0).fract();
    (share < STICK_SHARE).then_some(share / STICK_SHARE)
}

fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_leaves_as_a_thread_and_spreads_as_it_climbs() {
        fastrand::seed(7);
        let space = Space {
            width: 100.0,
            height: 240.0,
            time: 50.0,
        };
        let widest = |heights: std::ops::Range<f32>| {
            (0..4000)
                .map(|_| Particle::spawn(space))
                .filter(|particle| {
                    climbed(particle, space).is_some_and(|climbed| heights.contains(&climbed))
                })
                .map(|particle| (place(&particle, space).0 - space.width / 2.0).abs())
                .fold(0.0, f32::max)
        };
        assert!(widest(0.0..25.0) < 1.0);
        assert!(widest(120.0..200.0) > 15.0);
    }

    #[test]
    fn frame_evaluate_matches_reference_across_roles_and_aspects() {
        use crate::sound::Sound;

        fastrand::seed(99);
        let mut history = History::default();
        for i in 0..300 {
            history.record(1.0 / 30.0, Sound::idle(i as f32 * 0.1).levels);
        }

        let spaces = [
            Space {
                width: 400.0,
                height: 240.0,
                time: 42.3,
            },
            Space {
                width: 72.0,
                height: 200.0,
                time: 121.6,
            },
        ];

        for &space in &spaces {
            let frame = IncenseFrame::new(space);
            let mut stick = 0usize;
            let mut returning = 0usize;
            let mut thread = 0usize;
            let mut curls = 0usize;
            let mut max_v_err = 0.0f32;
            let mut max_s_err = 0.0f32;

            for _ in 0..2000 {
                let particle = Particle::spawn(space);
                if down_the_stick(&particle).is_some() {
                    stick += 1;
                } else if let Some(c) = climbed(&particle, space) {
                    if c / space.height <= 0.12 {
                        thread += 1;
                    } else {
                        curls += 1;
                    }
                } else {
                    returning += 1;
                }

                let (vx, vy, shimmer) = frame.evaluate(&particle, &history);

                let now = place(&particle, space);
                let soon = place(
                    &particle,
                    Space {
                        time: space.time + LOOK_AHEAD_SECS,
                        ..space
                    },
                );
                let rvx_raw = (soon.0 - now.0) / LOOK_AHEAD_SECS + (now.0 - particle.x) * 4.0;
                let rvy_raw = (soon.1 - now.1) / LOOK_AHEAD_SECS + (now.1 - particle.y) * 4.0;
                let pace = (TOP_SPEED / rvx_raw.hypot(rvy_raw).max(0.01)).min(1.0);
                let (rvx, rvy) = (rvx_raw * pace, rvy_raw * pace);
                let away = (now.0 - particle.x).hypot(now.1 - particle.y);
                let r_arrival = (-(away - 2.0).max(0.0) / 1.2).exp();
                let r_shimmer = light(&particle, space, &history) * r_arrival;

                let v_scale = rvx.abs().max(rvy.abs()).max(1.0);
                max_v_err = max_v_err
                    .max((vx - rvx).abs() / v_scale)
                    .max((vy - rvy).abs() / v_scale);
                max_s_err = max_s_err.max((shimmer - r_shimmer).abs());
            }

            assert!(stick > 50 && returning > 200 && thread > 100 && curls > 1000);
            // Finite difference `(soon - now) / 0.03` amplifies a 1-ULP (~1.5e-5) coordinate
            // difference at ~200 dots by 33.3x (~5e-4 dots/s, i.e. ~4e-4 relative velocity).
            assert!(max_v_err < 5e-4, "incense v_err={max_v_err}");
            assert!(max_s_err < 1e-5, "incense s_err={max_s_err}");
        }
    }
}
