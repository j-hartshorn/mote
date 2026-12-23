use std::f32::consts::TAU;

use crate::{
    field::{Particle, Space},
    history::History,
};

const RISE_SPEED: f32 = 11.0;
const RETURN_SPEED: f32 = 30.0;
const TIP: f32 = 0.9;
const STICK_SHARE: f32 = 0.05;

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
}
