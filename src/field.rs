use std::f32::consts::TAU;

use clap::ValueEnum;

use crate::{canvas::Canvas, sound::Levels};

const FADE_SECS: f32 = 2.5;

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
        }
    }

    // Long trails cover more of the canvas, so those patterns need fewer particles.
    fn crowding(self) -> f32 {
        match self {
            Self::Flow => 0.5,
            Self::Drift => 1.0,
            Self::Orbit => 0.8,
            Self::Waves => 0.9,
            Self::Rain => 0.35,
            Self::Fireflies => 1.0,
        }
    }
}

struct Particle {
    x: f32,
    y: f32,
    depth: f32,
    phase: f32,
    age: f32,
    lifespan: f32,
}

impl Particle {
    fn spawn(width: f32, height: f32) -> Self {
        Self {
            x: fastrand::f32() * width,
            y: fastrand::f32() * height,
            depth: fastrand::f32(),
            phase: fastrand::f32() * TAU,
            age: 0.0,
            lifespan: 12.0 + 18.0 * fastrand::f32(),
        }
    }

    fn fade(&self) -> f32 {
        let edge = self.age.min(self.lifespan - self.age);
        (edge / FADE_SECS).clamp(0.0, 1.0)
    }
}

/// Particles that persist across patterns, so switching pattern bends their paths
/// rather than restarting the scene.
#[derive(Default)]
pub struct Field {
    particles: Vec<Particle>,
    width: f32,
    height: f32,
    time: f32,
}

impl Field {
    pub fn resize(&mut self, width: f32, height: f32) {
        for particle in &mut self.particles {
            particle.x *= width / self.width;
            particle.y *= height / self.height;
        }
        self.width = width;
        self.height = height;
    }

    /// Advances by `dt` seconds. `coverage` is the fraction of dots that hold a particle.
    pub fn step(
        &mut self,
        pattern: Pattern,
        coverage: f32,
        dt: f32,
        levels: Option<Levels>,
        canvas: &mut Canvas,
    ) {
        self.populate((self.width * self.height * coverage * pattern.crowding()) as usize);

        self.time += dt;
        let (width, height, time) = (self.width, self.height, self.time);

        for particle in &mut self.particles {
            particle.age += dt;
            if particle.age >= particle.lifespan {
                *particle = Particle::spawn(width, height);
            }

            let (vx, vy) = velocity(pattern, particle, width, height, time);
            let glow = particle.fade()
                * (0.5 + 0.5 * particle.depth)
                * shimmer(pattern, particle, width, height, time)
                * levels.map_or(1.0, |levels| twinkle(particle, levels, time));
            let tone = tone(particle, width, height, time);

            let (dx, dy) = (vx * dt, vy * dt);
            let plots = dx.abs().max(dy.abs()).ceil().max(1.0);
            for plot in 1..=plots as usize {
                let along = plot as f32 / plots;
                canvas.deposit(particle.x + dx * along, particle.y + dy * along, glow, tone);
            }
            particle.x = (particle.x + dx).rem_euclid(width);
            particle.y = (particle.y + dy).rem_euclid(height);
        }
    }

    fn populate(&mut self, count: usize) {
        let first_fill = self.particles.is_empty();
        self.particles.truncate(count);
        while self.particles.len() < count {
            let mut particle = Particle::spawn(self.width, self.height);
            if first_fill {
                particle.age = fastrand::f32() * particle.lifespan;
            }
            self.particles.push(particle);
        }
    }
}

/// Dots per second.
fn velocity(
    pattern: Pattern,
    particle: &Particle,
    width: f32,
    height: f32,
    time: f32,
) -> (f32, f32) {
    let Particle {
        x, y, depth, phase, ..
    } = *particle;
    match pattern {
        Pattern::Flow => {
            let (vx, vy) = current(x, y, width, height, time, 90.0);
            let pace = 9.0 + 7.0 * depth;
            (vx * pace, vy * pace)
        }
        Pattern::Drift => {
            let (vx, vy) = current(x, y, width, height, time, 140.0);
            let pace = 1.0 + 3.0 * depth;
            (vx * pace + phase.cos(), vy * pace + phase.sin())
        }
        Pattern::Orbit => {
            let (nx, ny) = (x / width - 0.5, y / height - 0.5);
            let turn = 0.06 / (0.2 + nx.hypot(ny));
            (-ny * width * turn, nx * height * turn)
        }
        Pattern::Waves => {
            let rows = wave_rows(height);
            let row = (y / height * rows).floor();
            let swell = (x * 0.045 + time * 0.5 + row).sin()
                + 0.6 * (x * 0.021 - time * 0.3 + row * 2.0).sin();
            let target = (row + 0.5) / rows * height + swell * 5.0 + (depth - 0.5) * 8.0;
            (3.0 + 4.0 * depth, ((target - y) * 1.2).clamp(-6.0, 6.0))
        }
        Pattern::Rain => ((time * 0.2 + phase).sin(), 9.0 + 20.0 * depth),
        Pattern::Fireflies => {
            let heading = phase + time * (0.2 + 0.3 * depth) * phase.cos().signum();
            let (vx, vy) = current(x, y, width, height, time, 140.0);
            (
                vx * 2.0 + heading.cos() * 3.0,
                vy * 2.0 + heading.sin() * 3.0,
            )
        }
    }
}

fn wave_rows(height: f32) -> f32 {
    (height / 30.0).floor().max(1.0)
}

/// A swirling flow of roughly unit speed. Each term is a shear wave, so the sum has no
/// sources or sinks, and each repeats exactly across the canvas, so particles never clump.
fn current(x: f32, y: f32, width: f32, height: f32, time: f32, wavelength: f32) -> (f32, f32) {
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

fn shimmer(pattern: Pattern, particle: &Particle, width: f32, height: f32, time: f32) -> f32 {
    match pattern {
        Pattern::Orbit => {
            let (nx, ny) = (particle.x / width - 0.5, particle.y / height - 0.5);
            let arms = (2.0 * ny.atan2(nx) + 11.0 * nx.hypot(ny) - time * 0.15).sin();
            0.55 + 0.45 * arms
        }
        Pattern::Fireflies => {
            let pulse = (time * (0.5 + 0.6 * particle.depth) + particle.phase).sin();
            pulse.max(0.0).powi(2)
        }
        _ => 1.0,
    }
}

/// Each particle listens to its own pitch and glints at its own pace while that pitch is heard.
fn twinkle(particle: &Particle, levels: Levels, time: f32) -> f32 {
    let glint = 0.7 + 0.3 * (time * (1.0 + 2.0 * particle.depth) + particle.phase).sin();
    0.3 + 0.7 * levels.at(particle.phase / TAU) * glint
}

fn tone(particle: &Particle, width: f32, height: f32, time: f32) -> f32 {
    let sweep = particle.x / width * 2.0 + particle.y / height * 3.0 + time * 0.06;
    0.5 + 0.35 * sweep.sin() + 0.3 * (particle.depth - 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;

    fn run(pattern: Pattern, seconds: f32, levels: Option<Levels>) -> Field {
        fastrand::seed(7);
        let mut canvas = Canvas::default();
        canvas.resize(40, 50);
        let (width, height) = canvas.size();
        let mut field = Field::default();
        field.resize(width, height);
        for _ in 0..(seconds / DT) as usize {
            field.step(pattern, 0.02, DT, levels, &mut canvas);
        }
        field
    }

    #[test]
    fn free_flowing_patterns_keep_the_canvas_evenly_filled() {
        for pattern in Pattern::value_variants() {
            if *pattern == Pattern::Waves {
                continue;
            }
            let field = run(*pattern, 120.0, None);
            let mut quadrants = [0usize; 4];
            for particle in &field.particles {
                let right = usize::from(particle.x > field.width / 2.0);
                let below = usize::from(particle.y > field.height / 2.0);
                quadrants[right + 2 * below] += 1;
            }
            let fair_share = field.particles.len() / 4;
            assert!(
                quadrants.iter().all(|&count| count > fair_share / 2),
                "{pattern:?}: {quadrants:?}"
            );
        }
    }

    #[test]
    fn particles_do_not_pile_up_where_the_canvas_wraps() {
        for pattern in [Pattern::Flow, Pattern::Drift, Pattern::Fireflies] {
            let field = run(pattern, 120.0, None);
            let margin = 4.0;
            let near_edge = field.particles.iter().filter(|particle| {
                particle.x < margin
                    || particle.x > field.width - margin
                    || particle.y < margin
                    || particle.y > field.height - margin
            });
            let inner = (field.width - 2.0 * margin) * (field.height - 2.0 * margin);
            let edge_share = 1.0 - inner / (field.width * field.height);
            let expected = field.particles.len() as f32 * edge_share;
            let count = near_edge.count() as f32;
            assert!(count < expected * 1.6, "{pattern:?}: {count} of {expected}");
        }
    }

    #[test]
    fn waves_leave_clear_water_between_rows() {
        let field = run(Pattern::Waves, 30.0, None);
        let spacing = field.height / wave_rows(field.height);
        let between_rows = field.particles.iter().filter(|particle| {
            let offset = particle.y % spacing;
            offset < 2.0 || offset > spacing - 2.0
        });
        let evenly_spread = field.particles.len() as f32 * 4.0 / spacing;
        assert!((between_rows.count() as f32) < evenly_spread / 2.0);
    }

    #[test]
    fn sound_never_changes_how_particles_move() {
        let silent = run(Pattern::Flow, 5.0, None);
        let listening = run(Pattern::Flow, 5.0, Some(Levels::default()));
        let positions =
            |field: &Field| -> Vec<_> { field.particles.iter().map(|p| (p.x, p.y)).collect() };
        assert_eq!(positions(&silent), positions(&listening));
    }

    #[test]
    fn resizing_keeps_particles_in_proportion() {
        let mut field = run(Pattern::Drift, 1.0, None);
        let before = field.particles[0].x / field.width;
        field.resize(field.width * 2.0, field.height / 2.0);
        assert!((field.particles[0].x / field.width - before).abs() < 1e-4);
    }

    #[test]
    fn an_empty_canvas_is_harmless() {
        let mut canvas = Canvas::default();
        let mut field = Field::default();
        field.step(Pattern::Flow, 0.02, DT, None, &mut canvas);
        assert!(field.particles.is_empty());
    }
}
