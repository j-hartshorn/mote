use std::f32::consts::{E, FRAC_PI_2, PI};

use crate::{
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
}
