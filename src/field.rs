use std::f32::consts::TAU;

use crate::{
    canvas::Canvas,
    fast_math,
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

/// 4-wide batched particle loop for `draws_sound()` patterns.
#[inline(always)]
pub(crate) fn step_sound_drawn_x4<F4, F1>(
    particles: &mut [Particle],
    space: Space,
    dt: f32,
    canvas: &mut Canvas,
    mut eval_x4: F4,
    mut eval_scalar: F1,
) where
    F4: FnMut(&[Particle; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    F1: FnMut(&Particle, bool) -> (f32, f32, f32),
{
    let width = space.width;
    let height = space.height;
    let (chunks, rem) = particles.as_chunks_mut::<4>();
    for chunk in chunks {
        if chunk[0].age + dt >= chunk[0].lifespan
            || chunk[1].age + dt >= chunk[1].lifespan
            || chunk[2].age + dt >= chunk[2].lifespan
            || chunk[3].age + dt >= chunk[3].lifespan
        {
            step_sound_drawn(chunk, space, dt, canvas, &mut eval_scalar);
            continue;
        }
        chunk[0].age += dt;
        chunk[1].age += dt;
        chunk[2].age += dt;
        chunk[3].age += dt;

        let (vx, vy, shimmer) = eval_x4(chunk);
        for i in 0..4 {
            let p = &mut chunk[i];
            let edge = p.age.min(p.lifespan - p.age);
            let fade = if edge >= FADE_SECS {
                1.0
            } else {
                edge / FADE_SECS
            };
            let dx = vx[i] * dt;
            let dy = vy[i] * dt;
            let glow = fade * shimmer[i];
            if glow > 0.0 {
                deposit_segment(canvas, p.x, p.y, dx, dy, glow, shimmer[i]);
            }
            p.x = wrap(p.x + dx, width);
            p.y = wrap(p.y + dy, height);
        }
    }
    if !rem.is_empty() {
        step_sound_drawn(rem, space, dt, canvas, &mut eval_scalar);
    }
}

/// 4-wide batched particle loop for non-`draws_sound()` patterns, vectorizing `tone` and `twinkle`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn step_lit_x4<const CONST_SHIMMER: bool, F4, F1>(
    particles: &mut [Particle],
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    canvas: &mut Canvas,
    eval_x4: F4,
    eval_scalar: F1,
) where
    F4: FnMut(&[Particle; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    F1: FnMut(&Particle, bool) -> (f32, f32, f32),
{
    match (sound, share < 1.0) {
        (None, false) => step_lit_x4_inner::<CONST_SHIMMER, false, false, _, _>(
            particles,
            space,
            dt,
            share,
            Levels::default(),
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (None, true) if CONST_SHIMMER => step_lit_x4_inner::<true, false, true, _, _>(
            particles,
            space,
            dt,
            share,
            Levels::default(),
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (None, true) => step_lit_inner::<CONST_SHIMMER, false, true, _>(
            particles,
            space,
            dt,
            share,
            Levels::default(),
            canvas,
            eval_scalar,
        ),
        (Some(sound), false) => step_lit_x4_inner::<CONST_SHIMMER, true, false, _, _>(
            particles,
            space,
            dt,
            share,
            sound.levels,
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (Some(sound), true) if CONST_SHIMMER => step_lit_x4_inner::<true, true, true, _, _>(
            particles,
            space,
            dt,
            share,
            sound.levels,
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (Some(sound), true) => step_lit_inner::<CONST_SHIMMER, true, true, _>(
            particles,
            space,
            dt,
            share,
            sound.levels,
            canvas,
            eval_scalar,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_lit_x4_inner<
    const CONST_SHIMMER: bool,
    const HAS_SOUND: bool,
    const HAS_PRESENCE: bool,
    F4,
    F1,
>(
    particles: &mut [Particle],
    space: Space,
    dt: f32,
    share: f32,
    levels: Levels,
    canvas: &mut Canvas,
    mut eval_x4: F4,
    mut eval_scalar: F1,
) where
    F4: FnMut(&[Particle; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    F1: FnMut(&Particle, bool) -> (f32, f32, f32),
{
    let width = space.width;
    let height = space.height;
    let time = space.time;
    let share_limit = share * (1.0 + RANK_FADE);
    let tone_kx = 2.0 / width;
    let tone_ky = 3.0 / height;
    let tone_t = time * 0.06;

    let (chunks, rem) = particles.as_chunks_mut::<4>();
    for chunk in chunks {
        if chunk[0].age + dt >= chunk[0].lifespan
            || chunk[1].age + dt >= chunk[1].lifespan
            || chunk[2].age + dt >= chunk[2].lifespan
            || chunk[3].age + dt >= chunk[3].lifespan
        {
            step_lit_inner::<CONST_SHIMMER, HAS_SOUND, HAS_PRESENCE, _>(
                chunk,
                space,
                dt,
                share,
                levels,
                canvas,
                &mut eval_scalar,
            );
            continue;
        }
        chunk[0].age += dt;
        chunk[1].age += dt;
        chunk[2].age += dt;
        chunk[3].age += dt;

        let (vx, vy, shimmer) = eval_x4(chunk);

        let sweeps = [
            chunk[0].x * tone_kx + chunk[0].y * tone_ky + tone_t,
            chunk[1].x * tone_kx + chunk[1].y * tone_ky + tone_t,
            chunk[2].x * tone_kx + chunk[2].y * tone_ky + tone_t,
            chunk[3].x * tone_kx + chunk[3].y * tone_ky + tone_t,
        ];
        let (tone_sins, _) = fast_math::sin_cos_x4(sweeps);

        let glint_sins = if HAS_SOUND {
            let args = [
                time * (1.0 + 2.0 * chunk[0].depth) + chunk[0].phase,
                time * (1.0 + 2.0 * chunk[1].depth) + chunk[1].phase,
                time * (1.0 + 2.0 * chunk[2].depth) + chunk[2].phase,
                time * (1.0 + 2.0 * chunk[3].depth) + chunk[3].phase,
            ];
            fast_math::sin_cos_x4(args).0
        } else {
            [0.0; 4]
        };

        for i in 0..4 {
            let p = &mut chunk[i];
            let dx = vx[i] * dt;
            let dy = vy[i] * dt;

            let presence = if HAS_PRESENCE {
                let p_num = share_limit - p.rank;
                if p_num <= 0.0 {
                    p.x = wrap(p.x + dx, width);
                    p.y = wrap(p.y + dy, height);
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

            let light = if CONST_SHIMMER {
                let base = 0.5 + 0.5 * p.depth;
                if HAS_SOUND {
                    let glint = 0.7 + 0.3 * glint_sins[i];
                    base * (0.3 + 0.7 * levels.at(p.phase * INV_TAU) * glint)
                } else {
                    base
                }
            } else if shimmer[i] > 0.0 {
                let base = (0.5 + 0.5 * p.depth) * shimmer[i];
                if HAS_SOUND {
                    let glint = 0.7 + 0.3 * glint_sins[i];
                    base * (0.3 + 0.7 * levels.at(p.phase * INV_TAU) * glint)
                } else {
                    base
                }
            } else {
                0.0
            };

            if light > 0.0 {
                let edge = p.age.min(p.lifespan - p.age);
                let fade = if edge >= FADE_SECS {
                    1.0
                } else {
                    edge / FADE_SECS
                };
                let glow = fade * presence * light;
                if glow > 0.0 {
                    let tone = 0.5 + 0.35 * tone_sins[i] + 0.3 * (p.depth - 0.5);
                    deposit_segment(canvas, p.x, p.y, dx, dy, glow, tone);
                }
            }

            p.x = wrap(p.x + dx, width);
            p.y = wrap(p.y + dy, height);
        }
    }
    if !rem.is_empty() {
        step_lit_inner::<CONST_SHIMMER, HAS_SOUND, HAS_PRESENCE, _>(
            rem,
            space,
            dt,
            share,
            levels,
            canvas,
            &mut eval_scalar,
        );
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
            let tone = 0.5 + 0.35 * fast_math::sin_cos(sweep).0 + 0.3 * (particle.depth - 0.5);
            deposit_segment(canvas, particle.x, particle.y, dx, dy, glow, tone);
        }

        particle.x = wrap(particle.x + dx, width);
        particle.y = wrap(particle.y + dy, height);
    }
}

/// Each particle listens to its own pitch and glints at its own pace while that pitch is heard.
#[inline(always)]
fn twinkle_fast(particle: &Particle, levels: Levels, time: f32) -> f32 {
    let glint =
        0.7 + 0.3 * fast_math::sin_cos(time * (1.0 + 2.0 * particle.depth) + particle.phase).0;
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
