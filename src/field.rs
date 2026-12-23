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
const INV_TAU: f32 = 1.0 / TAU;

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

    /// Fades out the highest ranked particles, so that about `share` of them can be seen.
    #[cfg(test)]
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

        pattern.step_particles(
            &mut self.particles,
            space,
            &self.memory,
            dt,
            share,
            sound,
            canvas,
        );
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

#[inline(always)]
fn wrap(v: f32, limit: f32) -> f32 {
    if v >= 0.0 && v < limit {
        v
    } else {
        let wrapped = if v < 0.0 { v + limit } else { v - limit };
        if wrapped >= 0.0 && wrapped < limit {
            wrapped
        } else {
            v.rem_euclid(limit)
        }
    }
}

#[inline(always)]
fn deposit_segment(
    canvas: &mut Canvas,
    x: f32,
    y: f32,
    dx: f32,
    dy: f32,
    glow: f32,
    tone: f32,
) {
    let max_d = dx.abs().max(dy.abs());
    if max_d <= 1.0 {
        canvas.deposit(x + dx, y + dy, glow, tone);
    } else {
        let plots = max_d.ceil();
        let count = plots as usize;
        for plot in 1..=count {
            let along = plot as f32 / plots;
            canvas.deposit(x + dx * along, y + dy * along, glow, tone);
        }
    }
}

/// Monomorphized particle loop for `draws_sound()` patterns (`share == 1.0`, `light = tone = shimmer`).
#[inline(always)]
pub(crate) fn step_sound_drawn<F>(
    particles: &mut [Particle],
    space: Space,
    dt: f32,
    canvas: &mut Canvas,
    mut eval: F,
) where
    F: FnMut(&Particle, bool) -> (f32, f32, f32),
{
    let width = space.width;
    let height = space.height;
    for particle in particles {
        particle.age += dt;
        if particle.age >= particle.lifespan {
            *particle = Particle::spawn(space);
            let (vx, vy, _) = eval(particle, false);
            particle.x = wrap(particle.x + vx * dt, width);
            particle.y = wrap(particle.y + vy * dt, height);
            continue;
        }
        let edge = particle.age.min(particle.lifespan - particle.age);
        let fade = if edge >= FADE_SECS {
            1.0
        } else {
            edge / FADE_SECS
        };
        let (vx, vy, shimmer) = eval(particle, true);
        let dx = vx * dt;
        let dy = vy * dt;
        let glow = fade * shimmer;
        if glow > 0.0 {
            deposit_segment(canvas, particle.x, particle.y, dx, dy, glow, shimmer);
        }
        particle.x = wrap(particle.x + dx, width);
        particle.y = wrap(particle.y + dy, height);
    }
}

/// Monomorphized particle loop for non-`draws_sound()` patterns.
#[inline(always)]
pub(crate) fn step_lit<const CONST_SHIMMER: bool, F>(
    particles: &mut [Particle],
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
    eval: F,
) where
    F: FnMut(&Particle, bool) -> (f32, f32, f32),
{
    match (sound, share < 1.0) {
        (None, false) => step_lit_inner::<CONST_SHIMMER, false, false, F>(
            particles,
            space,
            dt,
            share,
            Levels::default(),
            canvas,
            eval,
        ),
        (None, true) => step_lit_inner::<CONST_SHIMMER, false, true, F>(
            particles,
            space,
            dt,
            share,
            Levels::default(),
            canvas,
            eval,
        ),
        (Some(sound), false) => step_lit_inner::<CONST_SHIMMER, true, false, F>(
            particles,
            space,
            dt,
            share,
            sound.levels,
            canvas,
            eval,
        ),
        (Some(sound), true) => step_lit_inner::<CONST_SHIMMER, true, true, F>(
            particles,
            space,
            dt,
            share,
            sound.levels,
            canvas,
            eval,
        ),
    }
}

#[inline(always)]
fn step_lit_inner<const CONST_SHIMMER: bool, const HAS_SOUND: bool, const HAS_PRESENCE: bool, F>(
    particles: &mut [Particle],
    space: Space,
    dt: f32,
    share: f32,
    levels: Levels,
    canvas: &mut Canvas,
    mut eval: F,
) where
    F: FnMut(&Particle, bool) -> (f32, f32, f32),
{
    let width = space.width;
    let height = space.height;
    let time = space.time;
    let share_limit = share * (1.0 + RANK_FADE);
    let tone_kx = 2.0 / width;
    let tone_ky = 3.0 / height;
    let tone_t = time * 0.06;

    for particle in particles {
        particle.age += dt;
        if particle.age >= particle.lifespan {
            *particle = Particle::spawn(space);
            let (vx, vy, _) = eval(particle, false);
            particle.x = wrap(particle.x + vx * dt, width);
            particle.y = wrap(particle.y + vy * dt, height);
            continue;
        }

        let presence = if HAS_PRESENCE {
            let p_num = share_limit - particle.rank;
            if p_num <= 0.0 {
                let (vx, vy, _) = eval(particle, false);
                particle.x = wrap(particle.x + vx * dt, width);
                particle.y = wrap(particle.y + vy * dt, height);
                continue;
            }
            if p_num >= RANK_FADE {
                1.0
            } else {
                p_num / RANK_FADE
            }
        } else {
            1.0
        };

        let edge = particle.age.min(particle.lifespan - particle.age);
        let fade = if edge >= FADE_SECS {
            1.0
        } else {
            edge / FADE_SECS
        };

        let (vx, vy, shimmer) = eval(particle, true);
        let dx = vx * dt;
        let dy = vy * dt;

        let light = if CONST_SHIMMER {
            let base = 0.5 + 0.5 * particle.depth;
            if HAS_SOUND {
                base * twinkle_fast(particle, levels, time)
            } else {
                base
            }
        } else if shimmer > 0.0 {
            let base = (0.5 + 0.5 * particle.depth) * shimmer;
            if HAS_SOUND {
                base * twinkle_fast(particle, levels, time)
            } else {
                base
            }
        } else {
            0.0
        };

        let glow = fade * presence * light;
        if glow > 0.0 {
            let sweep = particle.x * tone_kx + particle.y * tone_ky + tone_t;
            let tone = 0.5 + 0.35 * sweep.sin() + 0.3 * (particle.depth - 0.5);
            deposit_segment(canvas, particle.x, particle.y, dx, dy, glow, tone);
        }

        particle.x = wrap(particle.x + dx, width);
        particle.y = wrap(particle.y + dy, height);
    }
}

/// Each particle listens to its own pitch and glints at its own pace while that pitch is heard.
#[inline(always)]
fn twinkle_fast(particle: &Particle, levels: Levels, time: f32) -> f32 {
    let glint = 0.7 + 0.3 * (time * (1.0 + 2.0 * particle.depth) + particle.phase).sin();
    0.3 + 0.7 * levels.at(particle.phase * INV_TAU) * glint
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
