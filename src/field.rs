use std::f32::consts::TAU;

use crate::{
    canvas::Canvas,
    history::History,
    morph::Morph,
    pattern::Pattern,
    sound::{Levels, Sound},
    swell::Swell,
};

const FADE_SECS: f32 = 2.5;
const RANK_FADE: f32 = 0.15;

pub struct Particle {
    pub x: f32,
    pub y: f32,
    pub depth: f32,
    pub phase: f32,
    rank: f32,
    age: f32,
    lifespan: f32,
}

impl Particle {
    pub fn spawn(space: Space) -> Self {
        Self {
            x: fastrand::f32() * space.width,
            y: fastrand::f32() * space.height,
            depth: fastrand::f32(),
            phase: fastrand::f32() * TAU,
            rank: fastrand::f32(),
            age: 0.0,
            lifespan: 12.0 + 18.0 * fastrand::f32(),
        }
    }

    fn fade(&self) -> f32 {
        let edge = self.age.min(self.lifespan - self.age);
        (edge / FADE_SECS).clamp(0.0, 1.0)
    }

    /// Fades out the highest ranked particles, so that about `share` of them can be seen.
    fn presence(&self, share: f32) -> f32 {
        ((share * (1.0 + RANK_FADE) - self.rank) / RANK_FADE).clamp(0.0, 1.0)
    }
}

/// The canvas size in dots, and how long the scene has been running.
#[derive(Clone, Copy, Default)]
pub struct Space {
    pub width: f32,
    pub height: f32,
    pub time: f32,
}

impl Space {
    /// Position relative to the centre, from -0.5 to 0.5 on each axis.
    pub fn centred(self, particle: &Particle) -> (f32, f32) {
        (
            particle.x / self.width - 0.5,
            particle.y / self.height - 0.5,
        )
    }
}

/// What the field remembers of the sound so far.
#[derive(Default)]
pub struct Memory {
    pub history: History,
    pub morph: Morph,
    swell: Swell,
}

/// Particles that persist across patterns, so switching pattern bends their paths
/// rather than restarting the scene.
#[derive(Default)]
pub struct Field {
    particles: Vec<Particle>,
    space: Space,
    memory: Memory,
}

impl Field {
    pub fn resize(&mut self, width: f32, height: f32) {
        for particle in &mut self.particles {
            particle.x *= width / self.space.width;
            particle.y *= height / self.space.height;
        }
        self.space.width = width;
        self.space.height = height;
    }

    /// Advances by `dt` seconds. `coverage` is the fraction of dots that hold a particle.
    pub fn step(
        &mut self,
        pattern: Pattern,
        coverage: f32,
        dt: f32,
        sound: Option<Sound>,
        canvas: &mut Canvas,
    ) {
        self.populate(
            (self.space.width * self.space.height * coverage * pattern.crowding()) as usize,
        );

        self.space.time += dt;
        let space = self.space;
        let heard = sound.unwrap_or_else(|| Sound::idle(space.time));
        self.memory.history.record(dt, heard.levels);
        self.memory.morph.follow(dt, &heard.loudness);
        self.memory
            .swell
            .follow(dt, sound.as_ref().map(|sound| &sound.loudness));
        let quietest = pattern.quietest_share();
        let share = quietest + (1.0 - quietest) * self.memory.swell.level();

        for particle in &mut self.particles {
            particle.age += dt;
            if particle.age >= particle.lifespan {
                *particle = Particle::spawn(space);
            }

            let (vx, vy) = pattern.velocity(particle, space, &self.memory);
            let shimmer = pattern.shimmer(particle, space, &self.memory);
            let (light, tone) = if pattern.draws_sound() {
                (shimmer, shimmer)
            } else {
                let sparkle =
                    sound.map_or(1.0, |sound| twinkle(particle, sound.levels, space.time));
                let light = (0.5 + 0.5 * particle.depth) * shimmer * sparkle;
                (light, tone(particle, space))
            };
            let glow = particle.fade() * particle.presence(share) * light;

            let (dx, dy) = (vx * dt, vy * dt);
            let plots = dx.abs().max(dy.abs()).ceil().max(1.0);
            for plot in 1..=plots as usize {
                let along = plot as f32 / plots;
                canvas.deposit(particle.x + dx * along, particle.y + dy * along, glow, tone);
            }
            particle.x = (particle.x + dx).rem_euclid(space.width);
            particle.y = (particle.y + dy).rem_euclid(space.height);
        }
    }

    #[cfg(test)]
    pub fn into_parts(self) -> (Vec<Particle>, Space, Memory) {
        (self.particles, self.space, self.memory)
    }

    fn populate(&mut self, count: usize) {
        let first_fill = self.particles.is_empty();
        self.particles.truncate(count);
        while self.particles.len() < count {
            let mut particle = Particle::spawn(self.space);
            if first_fill {
                particle.age = fastrand::f32() * particle.lifespan;
            }
            self.particles.push(particle);
        }
    }
}

/// Each particle listens to its own pitch and glints at its own pace while that pitch is heard.
fn twinkle(particle: &Particle, levels: Levels, time: f32) -> f32 {
    let glint = 0.7 + 0.3 * (time * (1.0 + 2.0 * particle.depth) + particle.phase).sin();
    0.3 + 0.7 * levels.at(particle.phase / TAU) * glint
}

fn tone(particle: &Particle, space: Space) -> f32 {
    let sweep =
        particle.x / space.width * 2.0 + particle.y / space.height * 3.0 + space.time * 0.06;
    0.5 + 0.35 * sweep.sin() + 0.3 * (particle.depth - 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 30.0;

    fn run(pattern: Pattern, seconds: f32, sound: Option<Sound>) -> Field {
        fastrand::seed(7);
        let mut canvas = Canvas::default();
        canvas.resize(40, 50);
        let (width, height) = canvas.size();
        let mut field = Field::default();
        field.resize(width, height);
        for _ in 0..(seconds / DT) as usize {
            field.step(pattern, 0.02, DT, sound, &mut canvas);
        }
        field
    }

    #[test]
    fn sound_never_changes_how_particles_move() {
        let silent = run(Pattern::Flow, 5.0, None);
        let listening = run(Pattern::Flow, 5.0, Some(Sound::default()));
        let positions =
            |field: &Field| -> Vec<_> { field.particles.iter().map(|p| (p.x, p.y)).collect() };
        assert_eq!(positions(&silent), positions(&listening));
    }

    #[test]
    fn the_share_of_particles_seen_matches_what_was_asked_for() {
        let field = run(Pattern::Ripples, 1.0, None);
        for share in [0.35, 0.6, 1.0] {
            let seen: f32 = field.particles.iter().map(|p| p.presence(share)).sum();
            let seen = seen / field.particles.len() as f32;
            assert!((seen - share).abs() < 0.06, "{seen} of {share}");
        }
    }

    #[test]
    fn resizing_keeps_particles_in_proportion() {
        let mut field = run(Pattern::Drift, 1.0, None);
        let before = field.particles[0].x / field.space.width;
        field.resize(field.space.width * 2.0, field.space.height / 2.0);
        assert!((field.particles[0].x / field.space.width - before).abs() < 1e-4);
    }

    #[test]
    fn an_empty_canvas_is_harmless() {
        let mut canvas = Canvas::default();
        let mut field = Field::default();
        field.step(Pattern::Flow, 0.02, DT, None, &mut canvas);
        assert!(field.particles.is_empty());
    }
}
