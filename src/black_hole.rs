use std::f32::consts::{FRAC_PI_2, TAU};

use crate::{
    field::{Particle, Space},
    history::History,
};

// Distances from the hole are in event horizon radii.
const INNER_EDGE: f32 = 3.0;
const OUTER_EDGE: f32 = 8.5;
const PHOTON_RING: f32 = 2.6;
const ARCH_HEIGHT: f32 = 6.2;
const LOOPED_UNDERNEATH: f32 = 0.2;
const STARS: f32 = 0.06;
const INNER_SPEED: f32 = 10.0;
const SOUND_FALL_SPEED: f32 = 0.9;

/// Where a particle of the accretion disk appears once its light has bent around the hole, and
/// how brightly it glows. Sound falls in from the rim, brightening the disk as it goes.
pub fn appearance(particle: &Particle, space: Space, history: &History) -> ((f32, f32), f32) {
    let Space {
        width,
        height,
        time,
    } = space;
    let scatter = (particle.depth * 7.0).fract();
    let roll = lean(space) + 0.1 * (time * 0.037).sin();
    let horizon = horizon(space);
    if scatter > 1.0 - STARS {
        let from_centre = (particle.x - width / 2.0).hypot(particle.y - height / 2.0);
        let hidden = from_centre < PHOTON_RING * horizon;
        let light = if hidden {
            0.0
        } else {
            0.1 + 0.2 * particle.depth
        };
        return ((particle.x, particle.y), light);
    }

    let radius = OUTER_EDGE + (INNER_EDGE - OUTER_EDGE) * particle.depth;
    let turn = INNER_SPEED / (INNER_EDGE * horizon) * (INNER_EDGE / radius).powf(1.5);
    let (sin_view, cos_view) = (FRAC_PI_2 - 0.17 + 0.05 * (time * 0.05).sin()).sin_cos();

    // Particles race through the arches, which would leave them faint, so slow them down there.
    let (sin, cos) = (particle.phase + turn * time).sin_cos();
    let (sin, cos) = (sin / cos_view.sqrt(), cos);
    let (sin, cos) = (sin / sin.hypot(cos), cos / sin.hypot(cos));

    let (across, up) = (cos, sin * cos_view);
    let length = across.hypot(up).max(1e-3);
    let distance = if scatter < LOOPED_UNDERNEATH {
        -(PHOTON_RING + 0.12 * (radius - INNER_EDGE))
    } else {
        bent_distance(radius, -sin * sin_view)
    } * horizon
        / length;

    let (roll_sin, roll_cos) = roll.sin_cos();
    let (x, y) = (across * distance, -up * distance);
    let position = (
        width / 2.0 + x * roll_cos - y * roll_sin,
        height / 2.0 + x * roll_sin + y * roll_cos,
    );

    let orbital_speed = (0.5 / radius).sqrt();
    let approaching = 1.0 / (1.0 + orbital_speed * sin_view * cos);
    let heat = 1.4 * (INNER_EDGE / radius).powf(0.7) * approaching;
    let heard = history.level(
        (OUTER_EDGE - radius) / SOUND_FALL_SPEED,
        particle.phase / TAU,
    );
    (position, (heat * (0.45 + 0.55 * heard)).min(1.0))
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

/// Beloborodov's approximation for light leaving a point near a black hole: how far from the
/// centre of the hole it appears to a distant viewer.
fn bent_distance(radius: f32, towards_viewer: f32) -> f32 {
    let stretch = 1.0 - 1.0 / radius;
    let cos_leaving = 1.0 - (1.0 - towards_viewer) * stretch;
    radius
        * ((1.0 - cos_leaving * cos_leaving) / stretch)
            .max(0.0)
            .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_from_behind_the_hole_arches_over_its_shadow() {
        for radius in [INNER_EDGE, 5.0, OUTER_EDGE] {
            assert!(bent_distance(radius, -0.99) > PHOTON_RING);
        }
    }

    #[test]
    fn light_from_beside_the_hole_barely_bends_far_away() {
        assert!((bent_distance(1000.0, 0.0) / 1000.0 - 1.0).abs() < 0.01);
    }
}
