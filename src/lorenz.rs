use std::{
    f32::consts::{FRAC_PI_4, TAU},
    sync::OnceLock,
};

use crate::field::Space;

const PATH_LEN: usize = 131_072;
const WINDOW: f32 = 8192.0;
const SETTLING_STEPS: usize = 2000;
const STEP: f32 = 0.005;
// Any faster and particles can't keep up on the outer loops, so they go dark.
const PACE: f32 = 0.12;
// The attractor spans about REACH either side of its axis, and HALF_HEIGHT either side of MIDDLE.
const REACH: f32 = 31.0;
const HALF_HEIGHT: f32 = 22.0;
const MIDDLE: f32 = 25.0;

type Point = [f32; 3];

/// The attractor as seen at one moment, swaying about its upright axis. Particles share out a
/// window that slides along the path, so old loops fade as new ones are drawn.
pub struct LorenzFrame {
    path: &'static [Point],
    start: usize,
    lead: f32,
    sin_yaw: f32,
    cos_yaw: f32,
    centre: (f32, f32),
    scale: (f32, f32),
}

impl LorenzFrame {
    pub fn new(space: Space) -> Self {
        let centre = (space.width * 0.5, space.height * 0.5);
        let scale = (
            space.width * 0.47 / REACH,
            space.height * 0.47 / HALF_HEIGHT,
        );
        // The wings lie along x = y, so swaying around that keeps them facing the viewer.
        let yaw = -FRAC_PI_4 + 0.6 * (space.time * 0.1).sin();
        let (sin_yaw, cos_yaw) = yaw.sin_cos();
        let pace = PACE / (scale.0.max(scale.1) * STEP);
        let travelled = f64::from(space.time) * f64::from(pace);
        Self {
            path: path(),
            start: travelled as usize,
            lead: travelled.fract() as f32,
            sin_yaw,
            cos_yaw,
            centre,
            scale,
        }
    }

    #[inline(always)]
    pub fn place(&self, phase: f32) -> (f32, f32) {
        let along = phase / TAU * WINDOW + self.lead;
        let step = along as usize;
        let mix = along - step as f32;
        let from = (self.start + step) % PATH_LEN;
        let (from, to) = (self.path[from], self.path[from + 1]);
        let [x, y, z] = [0, 1, 2].map(|axis| from[axis] + (to[axis] - from[axis]) * mix);
        let across = x * self.cos_yaw - y * self.sin_yaw;
        (
            self.centre.0 + self.scale.0 * across,
            self.centre.1 - self.scale.1 * (z - MIDDLE),
        )
    }

    #[inline(always)]
    pub fn place_x4(&self, phases: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        let places = phases.map(|phase| self.place(phase));
        (places.map(|(x, _)| x), places.map(|(_, y)| y))
    }
}

/// One long trajectory, with its points evenly spaced in time so that particles rush and linger.
fn path() -> &'static [Point] {
    static PATH: OnceLock<Vec<Point>> = OnceLock::new();
    PATH.get_or_init(|| {
        std::iter::successors(Some([1.0, 1.0, 1.0]), |&point| Some(advance(point)))
            .skip(SETTLING_STEPS)
            .take(PATH_LEN + 1)
            .collect()
    })
}

/// Moves one step along the trajectory, by fourth-order Runge-Kutta.
fn advance(point: Point) -> Point {
    let nudged = |by: Point, amount: f32| [0, 1, 2].map(|axis| point[axis] + by[axis] * amount);
    let a = flow(point);
    let b = flow(nudged(a, STEP / 2.0));
    let c = flow(nudged(b, STEP / 2.0));
    let d = flow(nudged(c, STEP));
    [0, 1, 2].map(|axis| point[axis] + STEP * (a[axis] + 2.0 * (b[axis] + c[axis]) + d[axis]) / 6.0)
}

/// The Lorenz equations, with the classic constants.
fn flow([x, y, z]: Point) -> Point {
    [10.0 * (y - x), x * (28.0 - z) - y, x * y - 8.0 / 3.0 * z]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACE: Space = Space {
        width: 240.0,
        height: 160.0,
        time: 0.0,
        clock: 0.0,
    };

    fn places(time: f32) -> impl Iterator<Item = (f32, f32)> {
        let frame = LorenzFrame::new(Space { time, ..SPACE });
        (0..2000).map(move |step| frame.place(step as f32 / 2000.0 * TAU))
    }

    #[test]
    fn both_wings_are_drawn_wherever_the_window_is() {
        for window in path().as_chunks::<{ WINDOW as usize }>().0 {
            let wings: Vec<bool> = window
                .iter()
                .filter(|[x, y, _]| (x + y).abs() > 10.0)
                .map(|[x, y, _]| x + y > 0.0)
                .collect();
            let crossings = wings.windows(2).filter(|pair| pair[0] != pair[1]).count();
            let right = wings.iter().filter(|&&right| right).count() as f32 / wings.len() as f32;
            assert!(crossings > 10, "{crossings}");
            assert!((0.25..0.75).contains(&right), "{right}");
        }
    }

    #[test]
    fn the_butterfly_fills_the_canvas_without_leaving_it() {
        const SIX_HOURS: usize = 6 * 60 * 60;
        let (mut widest, mut tallest) = (0.0f32, 0.0f32);
        for time in (0..SIX_HOURS).step_by(50) {
            for (x, y) in places(time as f32) {
                widest = widest.max((x / SPACE.width - 0.5).abs());
                tallest = tallest.max((y / SPACE.height - 0.5).abs());
            }
        }
        assert!(widest > 0.45 && widest < 0.5, "{widest}");
        assert!(tallest > 0.45 && tallest < 0.5, "{tallest}");
    }

    #[test]
    fn particles_flow_into_new_loops_without_jumping() {
        const DT: f32 = 1.0 / 30.0;
        for time in (0..3600).step_by(10) {
            for (now, soon) in places(time as f32).zip(places(time as f32 + DT)) {
                let moved = (soon.0 - now.0).hypot(soon.1 - now.1);
                assert!(moved < 2.0, "{moved} at {time}");
            }
        }
    }
}
