use std::f32::consts::{E, FRAC_PI_2, PI};

use crate::{
    fast_math,
    field::{Particle, Space},
    history::History,
};

// Distances from the hole are in event horizon radii.
const INNER_EDGE: f32 = 3.0;
const OUTER_EDGE: f32 = 8.5;
const SHADOW: f32 = 2.598;
const ARCH_HEIGHT: f32 = 6.2;
const LOOPED: f32 = 0.27;
const FALLING: f32 = 0.14;
const FALL_SECS: f32 = 9.0;
const FALL_DEPTH: f32 = 1.4;
const STARS: f32 = 0.06;
const INNER_SPEED: f32 = 10.0;
const SOUND_FALL_SPEED: f32 = 0.9;
const TOP_SPEED: f32 = 35.0;
const LOOK_AHEAD_SECS: f32 = 0.03;
const INV_LOOK_AHEAD: f32 = 1.0 / LOOK_AHEAD_SECS;
const INV_SOUND_FALL_SPEED: f32 = 1.0 / SOUND_FALL_SPEED;
const INV_ARRIVAL_FADE: f32 = 1.0 / 1.2;

/// Frame-precomputed black hole evaluator fusing `glide(place)` and `light * arrival(place)`.
pub struct BlackHoleFrame {
    half_w: f32,
    half_h: f32,
    horizon: f32,
    shadow_horizon_sq: f32,
    base_turn: f32,
    time_now: f32,
    time_soon: f32,
    fall_time_now: f32,
    fall_time_soon: f32,
    sin_view_now: f32,
    cos_view_now: f32,
    inv_sqrt_cos_view_now: f32,
    roll_sin_now: f32,
    roll_cos_now: f32,
    sin_view_soon: f32,
    cos_view_soon: f32,
    inv_sqrt_cos_view_soon: f32,
    roll_sin_soon: f32,
    roll_cos_soon: f32,
}

impl BlackHoleFrame {
    pub fn new(space: Space) -> Self {
        let h = horizon(space);
        let shadow_h = SHADOW * h;
        let ln = lean(space);
        let time_now = space.time;
        let time_soon = space.time + LOOK_AHEAD_SECS;

        let (sin_view_now, cos_view_now) = view(space).sin_cos();
        let (sin_view_soon, cos_view_soon) = view(Space {
            time: time_soon,
            ..space
        })
        .sin_cos();
        let (roll_sin_now, roll_cos_now) = (ln + 0.1 * (time_now * 0.037).sin()).sin_cos();
        let (roll_sin_soon, roll_cos_soon) = (ln + 0.1 * (time_soon * 0.037).sin()).sin_cos();

        Self {
            half_w: space.width * 0.5,
            half_h: space.height * 0.5,
            horizon: h,
            shadow_horizon_sq: shadow_h * shadow_h,
            base_turn: INNER_SPEED / (INNER_EDGE * h),
            time_now,
            time_soon,
            fall_time_now: time_now / FALL_SECS,
            fall_time_soon: time_soon / FALL_SECS,
            sin_view_now,
            cos_view_now,
            inv_sqrt_cos_view_now: 1.0 / cos_view_now.sqrt(),
            roll_sin_now,
            roll_cos_now,
            sin_view_soon,
            cos_view_soon,
            inv_sqrt_cos_view_soon: 1.0 / cos_view_soon.sqrt(),
            roll_sin_soon,
            roll_cos_soon,
        }
    }

    /// Evaluates fused `(vx, vy, shimmer)` for one particle.
    #[inline(always)]
    pub fn evaluate(&self, particle: &Particle, history: &History) -> (f32, f32, f32) {
        let sc = (particle.depth * 61.0).fract();
        if sc > 1.0 - STARS {
            let dx = particle.x - self.half_w;
            let dy = particle.y - self.half_h;
            let shimmer = if dx * dx + dy * dy < self.shadow_horizon_sq {
                0.0
            } else {
                0.1 + 0.2 * particle.depth
            };
            return (0.0, 0.0, shimmer);
        }

        if (LOOPED..LOOPED + FALLING).contains(&sc) {
            let fallen_now = (particle.depth + self.fall_time_now).fract();
            let fallen_soon = (particle.depth + self.fall_time_soon).fract();
            let fn2 = fallen_now * fallen_now;
            let fs2 = fallen_soon * fallen_soon;
            let r_now = INNER_EDGE - FALL_DEPTH * fn2;
            let r_soon = INNER_EDGE - FALL_DEPTH * fs2;
            let turn = self.base_turn;

            let (sin_now, cos_now) = orbit_fast(
                particle.phase + turn * self.time_now + 1.5 * fn2,
                self.inv_sqrt_cos_view_now,
            );
            let (sin_soon, cos_soon) = orbit_fast(
                particle.phase + turn * self.time_soon + 1.5 * fs2,
                self.inv_sqrt_cos_view_soon,
            );

            let now = self.project_now(r_now, sin_now, cos_now, false);
            let soon = self.project_soon(r_soon, sin_soon, cos_soon, false);
            let (vx, vy) = glide_vel(particle, now, soon);
            let light = 0.45 * fast_math::sin_cos(fallen_now * PI).0;
            return (vx, vy, light * arrival_fast(particle, now));
        }

        let radius = OUTER_EDGE + (INNER_EDGE - OUTER_EDGE) * particle.depth;
        let inv_radius = 1.0 / radius;
        let ratio = INNER_EDGE * inv_radius;
        let turn = self.base_turn * ratio * ratio.sqrt();

        let (sin_now, cos_now) = orbit_fast(
            particle.phase + turn * self.time_now,
            self.inv_sqrt_cos_view_now,
        );
        let (sin_soon, cos_soon) = orbit_fast(
            particle.phase + turn * self.time_soon,
            self.inv_sqrt_cos_view_soon,
        );

        let is_looped = sc < LOOPED;
        let now = self.project_now(radius, sin_now, cos_now, is_looped);
        let soon = self.project_soon(radius, sin_soon, cos_soon, is_looped);
        let (vx, vy) = glide_vel(particle, now, soon);

        let orbital_speed = (0.5 * inv_radius).sqrt();
        let approaching = 1.0 / (1.0 + orbital_speed * self.sin_view_now * cos_now);
        let heat = 1.3 * fast_math::pow_0_7(ratio) * approaching;
        let pitch = 0.5 + 0.5 * cos_now;
        let age = (OUTER_EDGE - radius) * INV_SOUND_FALL_SPEED;
        let heard = history.level_averaged(age, 6, 4, pitch);
        let light = (heat * (0.65 + 0.35 * heard)).min(1.0);
        (vx, vy, light * arrival_fast(particle, now))
    }

    #[inline(always)]
    fn project_now(&self, radius: f32, sin: f32, cos: f32, is_looped: bool) -> (f32, f32) {
        let across = cos;
        let up = sin * self.cos_view_now;
        let length = (across * across + up * up).sqrt().max(1e-3);
        let towards_viewer = -sin * self.sin_view_now;
        let dist = if is_looped {
            -looped_distance_fast(radius, towards_viewer)
        } else {
            bent_distance_fast(radius, towards_viewer)
        } * self.horizon
            / length;
        let (x, y) = (across * dist, -up * dist);
        (
            self.half_w + x * self.roll_cos_now - y * self.roll_sin_now,
            self.half_h + x * self.roll_sin_now + y * self.roll_cos_now,
        )
    }

    #[inline(always)]
    fn project_soon(&self, radius: f32, sin: f32, cos: f32, is_looped: bool) -> (f32, f32) {
        let across = cos;
        let up = sin * self.cos_view_soon;
        let length = (across * across + up * up).sqrt().max(1e-3);
        let towards_viewer = -sin * self.sin_view_soon;
        let dist = if is_looped {
            -looped_distance_fast(radius, towards_viewer)
        } else {
            bent_distance_fast(radius, towards_viewer)
        } * self.horizon
            / length;
        let (x, y) = (across * dist, -up * dist);
        (
            self.half_w + x * self.roll_cos_soon - y * self.roll_sin_soon,
            self.half_h + x * self.roll_sin_soon + y * self.roll_cos_soon,
        )
    }
}

#[inline(always)]
fn orbit_fast(angle: f32, inv_sqrt_cos_view: f32) -> (f32, f32) {
    let (sin, cos) = fast_math::sin_cos(angle);
    let sin = sin * inv_sqrt_cos_view;
    let inv_len = 1.0 / (sin * sin + cos * cos).sqrt();
    (sin * inv_len, cos * inv_len)
}

#[inline(always)]
fn bent_distance_fast(radius: f32, towards_viewer: f32) -> f32 {
    let pull = 1.0 / radius;
    let turned = (1.0 - towards_viewer).min(1.999);
    let pt = pull * turned;
    let half_t = turned * 0.5;
    let correction =
        1.0 + (pt * pt) * (1.0 / 112.0) - (E / 100.0) * pt * (fast_math::ln(1.0 - half_t) + half_t);
    let one_minus_pull = 1.0 - pull;
    let cos_leaving = 1.0 - one_minus_pull * turned * correction;
    radius
        * ((1.0 - cos_leaving * cos_leaving) / one_minus_pull)
            .max(0.0)
            .sqrt()
}

#[inline(always)]
fn looped_distance_fast(radius: f32, towards_viewer: f32) -> f32 {
    let turned_past = FRAC_PI_2 - fast_math::acos(towards_viewer.clamp(-1.0, 1.0));
    let inv_r = 1.0 / radius;
    let size = 0.408 * (1.0 - 1.965 * inv_r);
    let closing = 0.97 + 0.42 * (1.0 - INNER_EDGE * inv_r);
    SHADOW + size * fast_math::exp(-closing * turned_past)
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

/// Where a particle appears once its light has bent around the hole.
pub fn place(particle: &Particle, space: Space) -> (f32, f32) {
    if is_star(particle) {
        return (particle.x, particle.y);
    }
    let radius = radius(particle, space);
    let (sin_view, cos_view) = view(space).sin_cos();
    let (sin, cos) = orbit(particle, space);

    let (across, up) = (cos, sin * cos_view);
    let length = across.hypot(up).max(1e-3);
    let towards_viewer = -sin * sin_view;
    let distance = if scatter(particle) < LOOPED {
        -looped_distance(radius, towards_viewer)
    } else {
        bent_distance(radius, towards_viewer)
    } * horizon(space)
        / length;

    let (roll_sin, roll_cos) = (lean(space) + 0.1 * (space.time * 0.037).sin()).sin_cos();
    let (x, y) = (across * distance, -up * distance);
    (
        space.width / 2.0 + x * roll_cos - y * roll_sin,
        space.height / 2.0 + x * roll_sin + y * roll_cos,
    )
}

/// How brightly a particle glows. Sound falls in from the rim, brightening the disk as it goes.
pub fn light(particle: &Particle, space: Space, history: &History) -> f32 {
    if is_star(particle) {
        let from_centre = (particle.x - space.width / 2.0).hypot(particle.y - space.height / 2.0);
        let hidden = from_centre < SHADOW * horizon(space);
        return if hidden {
            0.0
        } else {
            0.1 + 0.2 * particle.depth
        };
    }
    if let Some(fallen) = fallen(particle, space) {
        return 0.45 * (fallen * PI).sin();
    }
    let radius = radius(particle, space);
    let (_, cos) = orbit(particle, space);
    let orbital_speed = (0.5 / radius).sqrt();
    let approaching = 1.0 / (1.0 + orbital_speed * view(space).sin() * cos);
    let heat = 1.3 * (INNER_EDGE / radius).powf(0.7) * approaching;

    // Neighbours hear the same pitch, and a blend of moments, so the disk swells as one.
    let pitch = 0.5 + 0.5 * cos;
    let age = (OUTER_EDGE - radius) / SOUND_FALL_SPEED;
    let heard = [0.0, 0.3, 0.6, 0.9]
        .map(|delay| history.level(age + delay, pitch))
        .iter()
        .sum::<f32>()
        / 4.0;
    (heat * (0.65 + 0.35 * heard)).min(1.0)
}

// Depth also decides the radius, so its finer digits stand in for a second random number.
fn scatter(particle: &Particle) -> f32 {
    (particle.depth * 61.0).fract()
}

fn is_star(particle: &Particle) -> bool {
    scatter(particle) > 1.0 - STARS
}

/// How far a particle has fallen from the inner edge towards the hole, from 0 to 1. Gas can't
/// hold an orbit inside the disk, so what strays there spirals in.
fn fallen(particle: &Particle, space: Space) -> Option<f32> {
    (LOOPED..LOOPED + FALLING)
        .contains(&scatter(particle))
        .then(|| (particle.depth + space.time / FALL_SECS).fract())
}

fn radius(particle: &Particle, space: Space) -> f32 {
    fallen(particle, space).map_or(
        OUTER_EDGE + (INNER_EDGE - OUTER_EDGE) * particle.depth,
        |fallen| INNER_EDGE - FALL_DEPTH * fallen * fallen,
    )
}

/// The angle between the viewer and the disk's axis: nearly edge on, rocking slightly.
fn view(space: Space) -> f32 {
    FRAC_PI_2 - 0.17 + 0.04 * (space.time * 0.05).sin()
}

/// Sine and cosine of a particle's angle around the disk.
fn orbit(particle: &Particle, space: Space) -> (f32, f32) {
    let fallen = fallen(particle, space);
    let orbit_radius = fallen.map_or_else(|| radius(particle, space), |_| INNER_EDGE);
    let turn = INNER_SPEED / (INNER_EDGE * horizon(space)) * (INNER_EDGE / orbit_radius).powf(1.5);
    let spiral = fallen.map_or(0.0, |fallen| 1.5 * fallen * fallen);
    let (sin, cos) = (particle.phase + turn * space.time + spiral).sin_cos();
    // Particles race through the arches, which would leave them faint, so slow them down there.
    let sin = sin / view(space).cos().sqrt();
    let length = sin.hypot(cos);
    (sin / length, cos / length)
}

// Leaning over in a tall canvas leaves room for a bigger hole.
fn lean(space: Space) -> f32 {
    -0.1 - 0.8 * (space.height / space.width - 1.0).clamp(0.0, 1.0)
}

fn horizon(space: Space) -> f32 {
    let (sin, cos) = lean(space).abs().sin_cos();
    let reach = OUTER_EDGE + 0.3;
    let half_width = (reach * cos).max(ARCH_HEIGHT);
    let half_height = (reach * sin).max(ARCH_HEIGHT);
    (space.width / 2.0 / half_width).min(space.height / 2.0 / half_height)
}

/// Poutanen's approximation for light leaving a point near a black hole: how far from the centre
/// of the hole it appears to a distant viewer.
fn bent_distance(radius: f32, towards_viewer: f32) -> f32 {
    let pull = 1.0 / radius;
    let turned = (1.0 - towards_viewer).min(1.999);
    let correction = 1.0 + (pull * turned).powi(2) / 112.0
        - E / 100.0 * pull * turned * ((1.0 - turned / 2.0).ln() + turned / 2.0);
    let cos_leaving = 1.0 - (1.0 - pull) * turned * correction;
    radius
        * ((1.0 - cos_leaving * cos_leaving) / (1.0 - pull))
            .max(0.0)
            .sqrt()
}

/// The same for light that leaves the other way and loops around the hole. Each extra bit of
/// turn brings it closer to the edge of the shadow by a constant factor, fitted to traced rays.
fn looped_distance(radius: f32, towards_viewer: f32) -> f32 {
    let turned_past = FRAC_PI_2 - towards_viewer.clamp(-1.0, 1.0).acos();
    let size = 0.408 * (1.0 - 1.965 / radius);
    let closing = 0.97 + 0.42 * (1.0 - INNER_EDGE / radius);
    SHADOW + size * (-closing * turned_past).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bent_light_matches_traced_rays() {
        let traced = [
            (1.6, 90.0, 2.044),
            (1.6, 170.0, 2.579),
            (3.0, 10.0, 0.518),
            (3.0, 90.0, 3.461),
            (3.0, 170.0, 3.327),
            (8.5, 90.0, 8.986),
            (8.5, 170.0, 5.457),
        ];
        for (radius, degrees, distance) in traced {
            let bent = bent_distance(radius, f32::to_radians(degrees).cos());
            assert!((bent - distance).abs() < 0.04, "{radius} {degrees}: {bent}");
        }
    }

    #[test]
    fn looped_light_matches_traced_rays() {
        let traced = [
            (3.0, 10.0, 2.632),
            (3.0, 90.0, 2.739),
            (3.0, 170.0, 3.153),
            (5.0, 90.0, 2.833),
            (5.0, 170.0, 3.716),
            (8.5, 10.0, 2.665),
            (8.5, 90.0, 2.912),
            (8.5, 170.0, 4.425),
        ];
        for (radius, degrees, distance) in traced {
            let fitted = looped_distance(radius, f32::to_radians(degrees).cos());
            assert!(
                (fitted - distance).abs() < 0.1,
                "{radius} {degrees}: {fitted}"
            );
        }
    }

    #[test]
    fn frame_evaluate_matches_reference_across_roles_and_aspects() {
        use crate::sound::Sound;

        fastrand::seed(42);
        let mut history = History::default();
        for i in 0..300 {
            history.record(1.0 / 30.0, Sound::idle(i as f32 * 0.1).levels);
        }

        // Wide (200x60 -> 400x240 dots) and tall lean (36x50 -> 72x200 dots)
        let spaces = [
            Space {
                width: 400.0,
                height: 240.0,
                time: 23.7,
            },
            Space {
                width: 72.0,
                height: 200.0,
                time: 108.4,
            },
        ];

        for &space in &spaces {
            let frame = BlackHoleFrame::new(space);
            let mut stars = 0usize;
            let mut falling = 0usize;
            let mut looped = 0usize;
            let mut disk = 0usize;
            let mut max_v_err = 0.0f32;
            let mut max_s_err = 0.0f32;

            for _ in 0..2000 {
                let particle = Particle::spawn(space);
                let sc = scatter(&particle);
                if sc > 1.0 - STARS {
                    stars += 1;
                } else if (LOOPED..LOOPED + FALLING).contains(&sc) {
                    falling += 1;
                } else if sc < LOOPED {
                    looped += 1;
                } else {
                    disk += 1;
                }

                let (vx, vy, shimmer) = frame.evaluate(&particle, &history);

                // Reference glide + light * arrival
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

            assert!(stars > 50 && falling > 150 && looped > 350 && disk > 800);
            // Finite difference `(soon - now) / 0.03` amplifies a 1-ULP (~1.5e-5) coordinate
            // difference at ~200 dots by 33.3x (~5e-4 dots/s, i.e. ~1e-4 relative velocity).
            assert!(max_v_err < 2e-4, "black_hole v_err={max_v_err}");
            assert!(max_s_err < 2e-5, "black_hole s_err={max_s_err}");
        }
    }
}
