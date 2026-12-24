use std::f32::consts::TAU;
use std::mem::MaybeUninit;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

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
const HISTORY_TICK_SECS: f32 = 0.05;
const HISTORY_MAX_TICKS: usize = 900;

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

    #[inline(always)]
    pub(crate) fn from_kinematics(x: f32, y: f32, depth: f32, phase: f32) -> Self {
        Self {
            x,
            y,
            depth,
            phase,
            rank: 0.0,
            age: 0.0,
            lifespan: 0.0,
        }
    }

    /// Fades out the highest ranked particles, so that about `share` of them can be seen.
    #[cfg(test)]
    fn presence(&self, share: f32) -> f32 {
        ((share * (1.0 + RANK_FADE) - self.rank) / RANK_FADE).clamp(0.0, 1.0)
    }
}

/// Structure-of-Arrays particle storage for contiguous 4-wide NEON loads/stores.
#[derive(Default)]
pub(crate) struct ParticleSoA {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub depth: Vec<f32>,
    pub phase: Vec<f32>,
    pub rank: Vec<f32>,
    pub age: Vec<f32>,
    pub lifespan: Vec<f32>,
}

impl ParticleSoA {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    fn truncate(&mut self, count: usize) {
        self.x.truncate(count);
        self.y.truncate(count);
        self.depth.truncate(count);
        self.phase.truncate(count);
        self.rank.truncate(count);
        self.age.truncate(count);
        self.lifespan.truncate(count);
    }

    fn reserve_to(&mut self, count: usize) {
        if count > self.x.len() {
            let add = count - self.x.len();
            self.x.reserve(add);
            self.y.reserve(add);
            self.depth.reserve(add);
            self.phase.reserve(add);
            self.rank.reserve(add);
            self.age.reserve(add);
            self.lifespan.reserve(add);
        }
    }

    #[inline(always)]
    fn push_spawn(&mut self, space: Space, first_fill: bool) {
        let p = Particle::spawn(space);
        let age = if first_fill {
            fastrand::f32() * p.lifespan
        } else {
            p.age
        };
        self.x.push(p.x);
        self.y.push(p.y);
        self.depth.push(p.depth);
        self.phase.push(p.phase);
        self.rank.push(p.rank);
        self.age.push(age);
        self.lifespan.push(p.lifespan);
    }

    #[inline(always)]
    pub fn respawn_at(&mut self, idx: usize, space: Space) {
        let p = Particle::spawn(space);
        self.x[idx] = p.x;
        self.y[idx] = p.y;
        self.depth[idx] = p.depth;
        self.phase[idx] = p.phase;
        self.rank[idx] = p.rank;
        self.age[idx] = p.age;
        self.lifespan[idx] = p.lifespan;
    }

    #[cfg(test)]
    #[inline(always)]
    pub fn get_particle(&self, idx: usize) -> Particle {
        Particle {
            x: self.x[idx],
            y: self.y[idx],
            depth: self.depth[idx],
            phase: self.phase[idx],
            rank: self.rank[idx],
            age: self.age[idx],
            lifespan: self.lifespan[idx],
        }
    }

    #[cfg(test)]
    fn to_vec(&self) -> Vec<Particle> {
        (0..self.len()).map(|i| self.get_particle(i)).collect()
    }
}

/// The canvas size in dots, and how long the scene has been running.
#[derive(Clone, Copy, Default)]
pub struct Space {
    pub width: f32,
    pub height: f32,
    pub time: f32,
    /// Like `time`, but carries on between runs and stays precise for days.
    pub clock: f64,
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
    history_ticks: usize,
    history_since_tick: f32,
}

impl Memory {
    /// Upper bound on ages for which `history.level(age, _)` can be non-zero.
    /// Any `age >= history_max_age()` is guaranteed to yield `tick >= len` -> `0.0`.
    #[inline(always)]
    pub(crate) fn history_max_age(&self) -> f32 {
        self.history_since_tick + self.history_ticks as f32 * HISTORY_TICK_SECS
    }

    fn track_history(&mut self, dt: f32) {
        self.history_since_tick += dt;
        while self.history_since_tick >= HISTORY_TICK_SECS {
            self.history_since_tick -= HISTORY_TICK_SECS;
            if self.history_ticks < HISTORY_MAX_TICKS {
                self.history_ticks += 1;
            }
        }
    }
}

/// Particles that persist across patterns, so switching pattern bends their paths
/// rather than restarting the scene.
#[derive(Default)]
pub struct Field {
    particles: ParticleSoA,
    space: Space,
    memory: Memory,
}

impl Field {
    pub fn starting_at(clock: f64) -> Self {
        Self {
            space: Space {
                clock,
                ..Space::default()
            },
            ..Self::default()
        }
    }

    pub fn resize(&mut self, width: f32, height: f32) {
        let sx = width / self.space.width;
        let sy = height / self.space.height;
        for x in &mut self.particles.x {
            *x *= sx;
        }
        for y in &mut self.particles.y {
            *y *= sy;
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
        self.space.clock += f64::from(dt);
        let space = self.space;
        let heard = sound.unwrap_or_else(|| Sound::idle(space.time));
        self.memory.history.record(dt, heard.levels);
        self.memory.track_history(dt);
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
        (self.particles.to_vec(), self.space, self.memory)
    }

    fn populate(&mut self, count: usize) {
        let first_fill = self.particles.is_empty();
        self.particles.truncate(count);
        self.particles.reserve_to(count);
        while self.particles.len() < count {
            self.particles.push_spawn(self.space, first_fill);
        }
    }
}

#[cold]
#[inline(never)]
fn wrap_rem_euclid(v: f32, limit: f32) -> f32 {
    v.rem_euclid(limit)
}

#[inline(always)]
pub(crate) fn wrap(v: f32, limit: f32) -> f32 {
    if v >= 0.0 && v < limit {
        v
    } else {
        let wrapped = if v < 0.0 { v + limit } else { v - limit };
        if wrapped >= 0.0 && wrapped < limit {
            wrapped
        } else {
            wrap_rem_euclid(v, limit)
        }
    }
}

#[cold]
#[inline(never)]
pub(crate) fn wrap_xy_x4_cold(
    ps: &mut ParticleSoA,
    idx: usize,
    nxs: [f32; 4],
    nys: [f32; 4],
    width: f32,
    height: f32,
) {
    for i in 0..4 {
        ps.x[idx + i] = wrap(nxs[i], width);
        ps.y[idx + i] = wrap(nys[i], height);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn deposit_segment_multi(
    canvas: &mut Canvas,
    x: f32,
    y: f32,
    dx: f32,
    dy: f32,
    max_d: f32,
    glow: f32,
    tone: f32,
) {
    let plots = max_d.ceil();
    let count = plots as usize;
    for plot in 1..=count {
        let along = plot as f32 / plots;
        canvas.deposit(x + dx * along, y + dy * along, glow, tone);
    }
}

#[inline(always)]
pub(crate) fn deposit_segment(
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
        deposit_segment_multi(canvas, x, y, dx, dy, max_d, glow, tone);
    }
}

const DEPOSIT_TILE: usize = 64;

struct DepositTile {
    x: MaybeUninit<[f32; DEPOSIT_TILE]>,
    y: MaybeUninit<[f32; DEPOSIT_TILE]>,
    dx: MaybeUninit<[f32; DEPOSIT_TILE]>,
    dy: MaybeUninit<[f32; DEPOSIT_TILE]>,
    nx: MaybeUninit<[f32; DEPOSIT_TILE]>,
    ny: MaybeUninit<[f32; DEPOSIT_TILE]>,
    glow: MaybeUninit<[f32; DEPOSIT_TILE]>,
    tone: MaybeUninit<[f32; DEPOSIT_TILE]>,
}

impl DepositTile {
    #[inline(always)]
    fn uninit() -> Self {
        Self {
            x: MaybeUninit::uninit(),
            y: MaybeUninit::uninit(),
            dx: MaybeUninit::uninit(),
            dy: MaybeUninit::uninit(),
            nx: MaybeUninit::uninit(),
            ny: MaybeUninit::uninit(),
            glow: MaybeUninit::uninit(),
            tone: MaybeUninit::uninit(),
        }
    }
}

#[inline(never)]
fn flush_deposits_unit_full(
    canvas: &mut Canvas,
    nx: &[f32; DEPOSIT_TILE],
    ny: &[f32; DEPOSIT_TILE],
    glow: &[f32; DEPOSIT_TILE],
    tone: &[f32; DEPOSIT_TILE],
) {
    for i in 0..DEPOSIT_TILE {
        let g = glow[i];
        if g > 0.0 {
            canvas.deposit(nx[i], ny[i], g, tone[i]);
        }
    }
}

#[inline(never)]
fn flush_deposits_unit_partial(
    canvas: &mut Canvas,
    nx: &[f32],
    ny: &[f32],
    glow: &[f32],
    tone: &[f32],
) {
    let n = nx.len().min(ny.len()).min(glow.len()).min(tone.len());
    for i in 0..n {
        let g = glow[i];
        if g > 0.0 {
            canvas.deposit(nx[i], ny[i], g, tone[i]);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn flush_deposits_seg_full(
    canvas: &mut Canvas,
    x: &[f32; DEPOSIT_TILE],
    y: &[f32; DEPOSIT_TILE],
    dx: &[f32; DEPOSIT_TILE],
    dy: &[f32; DEPOSIT_TILE],
    nx: &[f32; DEPOSIT_TILE],
    ny: &[f32; DEPOSIT_TILE],
    glow: &[f32; DEPOSIT_TILE],
    tone: &[f32; DEPOSIT_TILE],
) {
    for i in 0..DEPOSIT_TILE {
        let g = glow[i];
        if g > 0.0 {
            let dxi = dx[i];
            let dyi = dy[i];
            let adx = dxi.abs();
            let ady = dyi.abs();
            if adx <= 1.0 && ady <= 1.0 {
                canvas.deposit(nx[i], ny[i], g, tone[i]);
            } else if adx <= 2.0 && ady <= 2.0 {
                let xi = x[i];
                let yi = y[i];
                let ti = tone[i];
                canvas.deposit(xi + dxi * 0.5, yi + dyi * 0.5, g, ti);
                canvas.deposit(nx[i], ny[i], g, ti);
            } else {
                deposit_segment_multi(canvas, x[i], y[i], dxi, dyi, adx.max(ady), g, tone[i]);
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn flush_deposits_seg_partial(
    canvas: &mut Canvas,
    x: &[f32],
    y: &[f32],
    dx: &[f32],
    dy: &[f32],
    nx: &[f32],
    ny: &[f32],
    glow: &[f32],
    tone: &[f32],
) {
    let n = x
        .len()
        .min(y.len())
        .min(dx.len())
        .min(dy.len())
        .min(nx.len())
        .min(ny.len())
        .min(glow.len())
        .min(tone.len());
    for i in 0..n {
        let g = glow[i];
        if g > 0.0 {
            let dxi = dx[i];
            let dyi = dy[i];
            let adx = dxi.abs();
            let ady = dyi.abs();
            if adx <= 1.0 && ady <= 1.0 {
                canvas.deposit(nx[i], ny[i], g, tone[i]);
            } else if adx <= 2.0 && ady <= 2.0 {
                let xi = x[i];
                let yi = y[i];
                let ti = tone[i];
                canvas.deposit(xi + dxi * 0.5, yi + dyi * 0.5, g, ti);
                canvas.deposit(nx[i], ny[i], g, ti);
            } else {
                deposit_segment_multi(canvas, x[i], y[i], dxi, dyi, adx.max(ady), g, tone[i]);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn sin_x4_fast(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64; array pointers are valid for 4 f32s.
        unsafe {
            let v = vld1q_f32(x.as_ptr());
            let u = vfmaq_f32(vdupq_n_f32(-0.25), v, vdupq_n_f32(INV_TAU));
            let s = neon_cos_turns(u);
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), s);
            out
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        fast_math::sin_cos_x4(x).0
    }
}

#[inline(always)]
pub(crate) fn sin_cos_x4_fast(x: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    fast_math::sin_cos_x4(x)
}

/// Ultra-fast 4-wide NEON `cos(TAU * u)` (`< 1.4e-7` max error) in 11 NEON ops (zero integer ops).
/// Uses identity `cos(TAU * u) = sin(TAU * (0.25 - |u - round(u)|))` with Estrin degree-11 poly.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn neon_cos_turns(u: float32x4_t) -> float32x4_t {
    unsafe {
        let f = vsubq_f32(u, vrndnq_f32(u));
        let d = vsubq_f32(vdupq_n_f32(0.25), vabsq_f32(f));
        let s = vmulq_f32(d, d);
        let s2 = vmulq_f32(s, s);
        let p0 = vfmaq_f32(vdupq_n_f32(6.283_185_5), s, vdupq_n_f32(-41.341_7));
        let p1 = vfmaq_f32(vdupq_n_f32(81.605_25), s, vdupq_n_f32(-76.705_86));
        let p2 = vfmaq_f32(vdupq_n_f32(42.058_693), s, vdupq_n_f32(-15.094_643));
        let poly = vfmaq_f32(p0, s2, vfmaq_f32(p1, s2, p2));
        vmulq_f32(d, poly)
    }
}

/// Scalar range step for `draws_sound()` patterns on `ParticleSoA`.
#[inline(never)]
pub(crate) fn step_sound_drawn_range<F>(
    ps: &mut ParticleSoA,
    start: usize,
    end: usize,
    space: Space,
    dt: f32,
    canvas: &mut Canvas,
    mut eval: F,
) where
    F: FnMut(f32, f32, f32, f32, bool) -> (f32, f32, f32),
{
    let width = space.width;
    let height = space.height;
    for i in start..end {
        let new_age = ps.age[i] + dt;
        if new_age >= ps.lifespan[i] {
            ps.respawn_at(i, space);
            let x = ps.x[i];
            let y = ps.y[i];
            let (vx, vy, _) = eval(x, y, ps.depth[i], ps.phase[i], false);
            ps.x[i] = wrap(x + vx * dt, width);
            ps.y[i] = wrap(y + vy * dt, height);
            continue;
        }
        ps.age[i] = new_age;
        let edge = new_age.min(ps.lifespan[i] - new_age);
        let fade = if edge >= FADE_SECS {
            1.0
        } else {
            edge / FADE_SECS
        };
        let x = ps.x[i];
        let y = ps.y[i];
        let (vx, vy, shimmer) = eval(x, y, ps.depth[i], ps.phase[i], true);
        let dx = vx * dt;
        let dy = vy * dt;
        let glow = fade * shimmer;
        if glow > 0.0 {
            deposit_segment(canvas, x, y, dx, dy, glow, shimmer);
        }
        ps.x[i] = wrap(x + dx, width);
        ps.y[i] = wrap(y + dy, height);
    }
}

/// 4-wide SoA particle loop for `draws_sound()` patterns (`unit_step` skips `plots` check).
#[inline(always)]
pub(crate) fn step_sound_drawn_soa<F4, F1>(
    ps: &mut ParticleSoA,
    space: Space,
    dt: f32,
    unit_step: bool,
    canvas: &mut Canvas,
    mut eval_x4: F4,
    mut eval_scalar: F1,
) where
    F4: FnMut([f32; 4], [f32; 4], [f32; 4], [f32; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    F1: FnMut(f32, f32, f32, f32, bool) -> (f32, f32, f32),
{
    let n = ps
        .x
        .len()
        .min(ps.y.len())
        .min(ps.depth.len())
        .min(ps.phase.len())
        .min(ps.age.len())
        .min(ps.lifespan.len());
    let chunks_end = n & !3;
    let width = space.width;
    let height = space.height;

    let mut tile = DepositTile::uninit();
    let p_x = tile.x.as_mut_ptr() as *mut f32;
    let p_y = tile.y.as_mut_ptr() as *mut f32;
    let p_dx = tile.dx.as_mut_ptr() as *mut f32;
    let p_dy = tile.dy.as_mut_ptr() as *mut f32;
    let p_nx = tile.nx.as_mut_ptr() as *mut f32;
    let p_ny = tile.ny.as_mut_ptr() as *mut f32;
    let p_glow = tile.glow.as_mut_ptr() as *mut f32;
    let p_tone = tile.tone.as_mut_ptr() as *mut f32;
    let mut k = 0usize;
    let mut any_multi = false;

    let mut idx = 0;
    while idx < chunks_end {
        #[cfg(target_arch = "aarch64")]
        let any_respawn = unsafe {
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), vdupq_n_f32(dt));
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            vmaxvq_u32(vcgeq_f32(ages, lifes)) != 0
        };
        #[cfg(not(target_arch = "aarch64"))]
        let any_respawn = ps.age[idx] + dt >= ps.lifespan[idx]
            || ps.age[idx + 1] + dt >= ps.lifespan[idx + 1]
            || ps.age[idx + 2] + dt >= ps.lifespan[idx + 2]
            || ps.age[idx + 3] + dt >= ps.lifespan[idx + 3];

        if any_respawn {
            if k > 0 {
                // SAFETY: slots `0..k` of `nx, ny, glow, tone` (and `x, y, dx, dy` if `!unit_step`) are initialized.
                unsafe {
                    if unit_step || !any_multi {
                        flush_deposits_unit_partial(
                            canvas,
                            std::slice::from_raw_parts(p_nx, k),
                            std::slice::from_raw_parts(p_ny, k),
                            std::slice::from_raw_parts(p_glow, k),
                            std::slice::from_raw_parts(p_tone, k),
                        );
                    } else {
                        flush_deposits_seg_partial(
                            canvas,
                            std::slice::from_raw_parts(p_x, k),
                            std::slice::from_raw_parts(p_y, k),
                            std::slice::from_raw_parts(p_dx, k),
                            std::slice::from_raw_parts(p_dy, k),
                            std::slice::from_raw_parts(p_nx, k),
                            std::slice::from_raw_parts(p_ny, k),
                            std::slice::from_raw_parts(p_glow, k),
                            std::slice::from_raw_parts(p_tone, k),
                        );
                    }
                }
                k = 0;
                any_multi = false;
            }
            step_sound_drawn_range(ps, idx, idx + 4, space, dt, canvas, &mut eval_scalar);
            idx += 4;
            continue;
        }

        // SAFETY: `idx + 4 <= chunks_end <= n`, and all SoA slices have length >= n.
        let (xs, ys, ds, phs) = unsafe {
            (
                *(ps.x.as_ptr().add(idx) as *const [f32; 4]),
                *(ps.y.as_ptr().add(idx) as *const [f32; 4]),
                *(ps.depth.as_ptr().add(idx) as *const [f32; 4]),
                *(ps.phase.as_ptr().add(idx) as *const [f32; 4]),
            )
        };

        let (vx, vy, shimmer) = eval_x4(xs, ys, ds, phs);

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let v_dt = vdupq_n_f32(dt);
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), v_dt);
            vst1q_f32(ps.age.as_mut_ptr().add(idx), ages);
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            let edge = vminq_f32(ages, vsubq_f32(lifes, ages));
            let fade = vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
            let v_sh = vld1q_f32(shimmer.as_ptr());
            let v_glow = vmulq_f32(fade, v_sh);

            let v_x = vld1q_f32(xs.as_ptr());
            let v_y = vld1q_f32(ys.as_ptr());
            let v_dx = vmulq_f32(vld1q_f32(vx.as_ptr()), v_dt);
            let v_dy = vmulq_f32(vld1q_f32(vy.as_ptr()), v_dt);
            let v_nx = vaddq_f32(v_x, v_dx);
            let v_ny = vaddq_f32(v_y, v_dy);

            vst1q_f32(p_nx.add(k), v_nx);
            vst1q_f32(p_ny.add(k), v_ny);
            vst1q_f32(p_glow.add(k), v_glow);
            vst1q_f32(p_tone.add(k), v_sh);
            if !unit_step {
                vst1q_f32(p_x.add(k), v_x);
                vst1q_f32(p_y.add(k), v_y);
                vst1q_f32(p_dx.add(k), v_dx);
                vst1q_f32(p_dy.add(k), v_dy);
                if vmaxvq_u32(vcgtq_f32(
                    vmaxq_f32(vabsq_f32(v_dx), vabsq_f32(v_dy)),
                    vdupq_n_f32(1.0),
                )) != 0
                {
                    any_multi = true;
                }
            }

            let zero = vdupq_n_f32(0.0);
            let in_x = vandq_u32(vcgeq_f32(v_nx, zero), vcltq_f32(v_nx, vdupq_n_f32(width)));
            let in_y = vandq_u32(vcgeq_f32(v_ny, zero), vcltq_f32(v_ny, vdupq_n_f32(height)));
            if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                vst1q_f32(ps.x.as_mut_ptr().add(idx), v_nx);
                vst1q_f32(ps.y.as_mut_ptr().add(idx), v_ny);
            } else {
                let nxs = *(p_nx.add(k) as *const [f32; 4]);
                let nys = *(p_ny.add(k) as *const [f32; 4]);
                wrap_xy_x4_cold(ps, idx, nxs, nys, width, height);
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            for i in 0..4 {
                let age = ps.age[idx + i] + dt;
                ps.age[idx + i] = age;
                let edge = age.min(ps.lifespan[idx + i] - age);
                let fade = if edge >= FADE_SECS {
                    1.0
                } else {
                    edge / FADE_SECS
                };
                let dx = vx[i] * dt;
                let dy = vy[i] * dt;
                let nx = xs[i] + dx;
                let ny = ys[i] + dy;
                *p_nx.add(k + i) = nx;
                *p_ny.add(k + i) = ny;
                *p_glow.add(k + i) = fade * shimmer[i];
                *p_tone.add(k + i) = shimmer[i];
                if !unit_step {
                    *p_x.add(k + i) = xs[i];
                    *p_y.add(k + i) = ys[i];
                    *p_dx.add(k + i) = dx;
                    *p_dy.add(k + i) = dy;
                    if dx.abs().max(dy.abs()) > 1.0 {
                        any_multi = true;
                    }
                }
                ps.x[idx + i] = wrap(nx, width);
                ps.y[idx + i] = wrap(ny, height);
            }
        }

        k += 4;
        if k == DEPOSIT_TILE {
            // SAFETY: all `DEPOSIT_TILE` slots of active fields were initialized.
            unsafe {
                if unit_step || !any_multi {
                    flush_deposits_unit_full(
                        canvas,
                        tile.nx.assume_init_ref(),
                        tile.ny.assume_init_ref(),
                        tile.glow.assume_init_ref(),
                        tile.tone.assume_init_ref(),
                    );
                } else {
                    flush_deposits_seg_full(
                        canvas,
                        tile.x.assume_init_ref(),
                        tile.y.assume_init_ref(),
                        tile.dx.assume_init_ref(),
                        tile.dy.assume_init_ref(),
                        tile.nx.assume_init_ref(),
                        tile.ny.assume_init_ref(),
                        tile.glow.assume_init_ref(),
                        tile.tone.assume_init_ref(),
                    );
                }
            }
            k = 0;
            any_multi = false;
        }

        idx += 4;
    }

    if k > 0 {
        // SAFETY: slots `0..k` of active fields were initialized.
        unsafe {
            if unit_step || !any_multi {
                flush_deposits_unit_partial(
                    canvas,
                    std::slice::from_raw_parts(p_nx, k),
                    std::slice::from_raw_parts(p_ny, k),
                    std::slice::from_raw_parts(p_glow, k),
                    std::slice::from_raw_parts(p_tone, k),
                );
            } else {
                flush_deposits_seg_partial(
                    canvas,
                    std::slice::from_raw_parts(p_x, k),
                    std::slice::from_raw_parts(p_y, k),
                    std::slice::from_raw_parts(p_dx, k),
                    std::slice::from_raw_parts(p_dy, k),
                    std::slice::from_raw_parts(p_nx, k),
                    std::slice::from_raw_parts(p_ny, k),
                    std::slice::from_raw_parts(p_glow, k),
                    std::slice::from_raw_parts(p_tone, k),
                );
            }
        }
    }

    if chunks_end < n {
        step_sound_drawn_range(ps, chunks_end, n, space, dt, canvas, &mut eval_scalar);
    }
}

/// 4-wide SoA particle loop for non-`draws_sound()` patterns, vectorizing `tone`, `twinkle`,
/// `age`, `fade`, `presence`, and `wrap`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn step_lit_soa<const CONST_SHIMMER: bool, F4, F1>(
    ps: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    sound: Option<Sound>,
    unit_step: bool,
    canvas: &mut Canvas,
    eval_x4: F4,
    eval_scalar: F1,
) where
    F4: FnMut([f32; 4], [f32; 4], [f32; 4], [f32; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    F1: FnMut(f32, f32, f32, f32, bool) -> (f32, f32, f32),
{
    match (sound, share < 1.0) {
        (None, false) => step_lit_soa_inner::<CONST_SHIMMER, false, false, _, _>(
            ps,
            space,
            dt,
            share,
            Levels::default(),
            unit_step,
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (None, true) if CONST_SHIMMER => step_lit_soa_inner::<true, false, true, _, _>(
            ps,
            space,
            dt,
            share,
            Levels::default(),
            unit_step,
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (None, true) => step_lit_range::<CONST_SHIMMER, false, true, _>(
            ps,
            0,
            ps.len(),
            space,
            dt,
            share,
            Levels::default(),
            canvas,
            eval_scalar,
        ),
        (Some(sound), false) => step_lit_soa_inner::<CONST_SHIMMER, true, false, _, _>(
            ps,
            space,
            dt,
            share,
            sound.levels,
            unit_step,
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (Some(sound), true) if CONST_SHIMMER => step_lit_soa_inner::<true, true, true, _, _>(
            ps,
            space,
            dt,
            share,
            sound.levels,
            unit_step,
            canvas,
            eval_x4,
            eval_scalar,
        ),
        (Some(sound), true) => step_lit_range::<CONST_SHIMMER, true, true, _>(
            ps,
            0,
            ps.len(),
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
#[inline(never)]
fn step_lit_soa_inner<
    const CONST_SHIMMER: bool,
    const HAS_SOUND: bool,
    const HAS_PRESENCE: bool,
    F4,
    F1,
>(
    ps: &mut ParticleSoA,
    space: Space,
    dt: f32,
    share: f32,
    levels: Levels,
    unit_step: bool,
    canvas: &mut Canvas,
    mut eval_x4: F4,
    mut eval_scalar: F1,
) where
    F4: FnMut([f32; 4], [f32; 4], [f32; 4], [f32; 4]) -> ([f32; 4], [f32; 4], [f32; 4]),
    F1: FnMut(f32, f32, f32, f32, bool) -> (f32, f32, f32),
{
    let n = ps
        .x
        .len()
        .min(ps.y.len())
        .min(ps.depth.len())
        .min(ps.phase.len())
        .min(ps.rank.len())
        .min(ps.age.len())
        .min(ps.lifespan.len());
    let chunks_end = n & !3;
    let width = space.width;
    let height = space.height;
    let time = space.time;
    let share_limit = share * (1.0 + RANK_FADE);
    let tone_kx = 2.0 / width;
    let tone_ky = 3.0 / height;
    let tone_t = time * 0.06;
    #[cfg(target_arch = "aarch64")]
    let tone_kx_u = tone_kx * INV_TAU;
    #[cfg(target_arch = "aarch64")]
    let tone_ky_u = tone_ky * INV_TAU;
    #[cfg(target_arch = "aarch64")]
    let tone_t_u = (tone_t * INV_TAU).fract() - 0.25;

    let mut tile = DepositTile::uninit();
    let p_x = tile.x.as_mut_ptr() as *mut f32;
    let p_y = tile.y.as_mut_ptr() as *mut f32;
    let p_dx = tile.dx.as_mut_ptr() as *mut f32;
    let p_dy = tile.dy.as_mut_ptr() as *mut f32;
    let p_nx = tile.nx.as_mut_ptr() as *mut f32;
    let p_ny = tile.ny.as_mut_ptr() as *mut f32;
    let p_glow = tile.glow.as_mut_ptr() as *mut f32;
    let p_tone = tile.tone.as_mut_ptr() as *mut f32;
    let mut k = 0usize;
    let mut any_multi = false;

    let mut idx = 0;
    while idx < chunks_end {
        #[cfg(target_arch = "aarch64")]
        let any_respawn = unsafe {
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), vdupq_n_f32(dt));
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            vmaxvq_u32(vcgeq_f32(ages, lifes)) != 0
        };
        #[cfg(not(target_arch = "aarch64"))]
        let any_respawn = ps.age[idx] + dt >= ps.lifespan[idx]
            || ps.age[idx + 1] + dt >= ps.lifespan[idx + 1]
            || ps.age[idx + 2] + dt >= ps.lifespan[idx + 2]
            || ps.age[idx + 3] + dt >= ps.lifespan[idx + 3];

        if any_respawn {
            if k > 0 {
                // SAFETY: slots `0..k` of active fields were initialized.
                unsafe {
                    if unit_step || !any_multi {
                        flush_deposits_unit_partial(
                            canvas,
                            std::slice::from_raw_parts(p_nx, k),
                            std::slice::from_raw_parts(p_ny, k),
                            std::slice::from_raw_parts(p_glow, k),
                            std::slice::from_raw_parts(p_tone, k),
                        );
                    } else {
                        flush_deposits_seg_partial(
                            canvas,
                            std::slice::from_raw_parts(p_x, k),
                            std::slice::from_raw_parts(p_y, k),
                            std::slice::from_raw_parts(p_dx, k),
                            std::slice::from_raw_parts(p_dy, k),
                            std::slice::from_raw_parts(p_nx, k),
                            std::slice::from_raw_parts(p_ny, k),
                            std::slice::from_raw_parts(p_glow, k),
                            std::slice::from_raw_parts(p_tone, k),
                        );
                    }
                }
                k = 0;
                any_multi = false;
            }
            step_lit_range::<CONST_SHIMMER, HAS_SOUND, HAS_PRESENCE, _>(
                ps,
                idx,
                idx + 4,
                space,
                dt,
                share,
                levels,
                canvas,
                &mut eval_scalar,
            );
            idx += 4;
            continue;
        }

        // SAFETY: `idx + 4 <= chunks_end <= n`, and all SoA slices have length >= n.
        let (xs, ys, ds, phs) = unsafe {
            (
                *(ps.x.as_ptr().add(idx) as *const [f32; 4]),
                *(ps.y.as_ptr().add(idx) as *const [f32; 4]),
                *(ps.depth.as_ptr().add(idx) as *const [f32; 4]),
                *(ps.phase.as_ptr().add(idx) as *const [f32; 4]),
            )
        };

        let (vx, vy, shimmer) = eval_x4(xs, ys, ds, phs);

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let v_dt = vdupq_n_f32(dt);
            let ages = vaddq_f32(vld1q_f32(ps.age.as_ptr().add(idx)), v_dt);
            vst1q_f32(ps.age.as_mut_ptr().add(idx), ages);
            let lifes = vld1q_f32(ps.lifespan.as_ptr().add(idx));
            let edge = vminq_f32(ages, vsubq_f32(lifes, ages));
            let v_fade = vminq_f32(vdivq_f32(edge, vdupq_n_f32(FADE_SECS)), vdupq_n_f32(1.0));
            let v_depth = vld1q_f32(ds.as_ptr());
            let mut v_light = vfmaq_f32(vdupq_n_f32(0.5), vdupq_n_f32(0.5), v_depth);
            if !CONST_SHIMMER {
                v_light = vmulq_f32(v_light, vld1q_f32(shimmer.as_ptr()));
            }
            if HAS_SOUND {
                let v_ph = vld1q_f32(phs.as_ptr());
                let v_glint_u = vfmaq_f32(
                    vdupq_n_f32(-0.25),
                    vfmaq_f32(
                        v_ph,
                        vdupq_n_f32(time),
                        vfmaq_f32(vdupq_n_f32(1.0), vdupq_n_f32(2.0), v_depth),
                    ),
                    vdupq_n_f32(INV_TAU),
                );
                let v_glint = vfmaq_f32(
                    vdupq_n_f32(0.7),
                    vdupq_n_f32(0.3),
                    neon_cos_turns(v_glint_u),
                );
                let mut glints = [0.0f32; 4];
                vst1q_f32(glints.as_mut_ptr(), v_glint);
                let mut sparkles = [0.0f32; 4];
                for i in 0..4 {
                    sparkles[i] = 0.3 + 0.7 * levels.at(phs[i] * INV_TAU) * glints[i];
                }
                v_light = vmulq_f32(v_light, vld1q_f32(sparkles.as_ptr()));
            }
            let v_presence = if HAS_PRESENCE {
                let p_num = vsubq_f32(
                    vdupq_n_f32(share_limit),
                    vld1q_f32(ps.rank.as_ptr().add(idx)),
                );
                let p_pos = vmaxq_f32(p_num, vdupq_n_f32(0.0));
                vminq_f32(vdivq_f32(p_pos, vdupq_n_f32(RANK_FADE)), vdupq_n_f32(1.0))
            } else {
                vdupq_n_f32(1.0)
            };
            let v_glow = vmulq_f32(vmulq_f32(v_fade, v_presence), v_light);

            let v_x = vld1q_f32(xs.as_ptr());
            let v_y = vld1q_f32(ys.as_ptr());
            let v_sweep_u = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(tone_t_u), v_x, vdupq_n_f32(tone_kx_u)),
                v_y,
                vdupq_n_f32(tone_ky_u),
            );
            let v_tone = vfmaq_f32(
                vfmaq_f32(
                    vdupq_n_f32(0.5),
                    vdupq_n_f32(0.35),
                    neon_cos_turns(v_sweep_u),
                ),
                vdupq_n_f32(0.3),
                vsubq_f32(v_depth, vdupq_n_f32(0.5)),
            );

            let v_dx = vmulq_f32(vld1q_f32(vx.as_ptr()), v_dt);
            let v_dy = vmulq_f32(vld1q_f32(vy.as_ptr()), v_dt);
            let v_nx = vaddq_f32(v_x, v_dx);
            let v_ny = vaddq_f32(v_y, v_dy);

            vst1q_f32(p_nx.add(k), v_nx);
            vst1q_f32(p_ny.add(k), v_ny);
            vst1q_f32(p_glow.add(k), v_glow);
            vst1q_f32(p_tone.add(k), v_tone);
            if !unit_step {
                vst1q_f32(p_x.add(k), v_x);
                vst1q_f32(p_y.add(k), v_y);
                vst1q_f32(p_dx.add(k), v_dx);
                vst1q_f32(p_dy.add(k), v_dy);
                if vmaxvq_u32(vcgtq_f32(
                    vmaxq_f32(vabsq_f32(v_dx), vabsq_f32(v_dy)),
                    vdupq_n_f32(1.0),
                )) != 0
                {
                    any_multi = true;
                }
            }

            let zero = vdupq_n_f32(0.0);
            let in_x = vandq_u32(vcgeq_f32(v_nx, zero), vcltq_f32(v_nx, vdupq_n_f32(width)));
            let in_y = vandq_u32(vcgeq_f32(v_ny, zero), vcltq_f32(v_ny, vdupq_n_f32(height)));
            if vminvq_u32(vandq_u32(in_x, in_y)) != 0 {
                vst1q_f32(ps.x.as_mut_ptr().add(idx), v_nx);
                vst1q_f32(ps.y.as_mut_ptr().add(idx), v_ny);
            } else {
                let nxs = *(p_nx.add(k) as *const [f32; 4]);
                let nys = *(p_ny.add(k) as *const [f32; 4]);
                wrap_xy_x4_cold(ps, idx, nxs, nys, width, height);
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            let tone_sins = sin_x4_fast([
                xs[0] * tone_kx + ys[0] * tone_ky + tone_t,
                xs[1] * tone_kx + ys[1] * tone_ky + tone_t,
                xs[2] * tone_kx + ys[2] * tone_ky + tone_t,
                xs[3] * tone_kx + ys[3] * tone_ky + tone_t,
            ]);
            let glint_sins = if HAS_SOUND {
                sin_x4_fast([
                    time * (1.0 + 2.0 * ds[0]) + phs[0],
                    time * (1.0 + 2.0 * ds[1]) + phs[1],
                    time * (1.0 + 2.0 * ds[2]) + phs[2],
                    time * (1.0 + 2.0 * ds[3]) + phs[3],
                ])
            } else {
                [0.0; 4]
            };
            for i in 0..4 {
                let age = ps.age[idx + i] + dt;
                ps.age[idx + i] = age;
                let dx = vx[i] * dt;
                let dy = vy[i] * dt;
                let nx = xs[i] + dx;
                let ny = ys[i] + dy;
                *p_nx.add(k + i) = nx;
                *p_ny.add(k + i) = ny;
                let presence = if HAS_PRESENCE {
                    let p_num = share_limit - ps.rank[idx + i];
                    if p_num <= 0.0 {
                        0.0
                    } else if p_num >= RANK_FADE {
                        1.0
                    } else {
                        p_num / RANK_FADE
                    }
                } else {
                    1.0
                };
                let light = if presence <= 0.0 {
                    0.0
                } else if CONST_SHIMMER {
                    let base = 0.5 + 0.5 * ds[i];
                    if HAS_SOUND {
                        let glint = 0.7 + 0.3 * glint_sins[i];
                        base * (0.3 + 0.7 * levels.at(phs[i] * INV_TAU) * glint)
                    } else {
                        base
                    }
                } else if shimmer[i] > 0.0 {
                    let base = (0.5 + 0.5 * ds[i]) * shimmer[i];
                    if HAS_SOUND {
                        let glint = 0.7 + 0.3 * glint_sins[i];
                        base * (0.3 + 0.7 * levels.at(phs[i] * INV_TAU) * glint)
                    } else {
                        base
                    }
                } else {
                    0.0
                };
                if light > 0.0 {
                    let edge = age.min(ps.lifespan[idx + i] - age);
                    let fade = if edge >= FADE_SECS {
                        1.0
                    } else {
                        edge / FADE_SECS
                    };
                    *p_glow.add(k + i) = fade * presence * light;
                    *p_tone.add(k + i) = 0.5 + 0.35 * tone_sins[i] + 0.3 * (ds[i] - 0.5);
                } else {
                    *p_glow.add(k + i) = 0.0;
                    *p_tone.add(k + i) = 0.0;
                }
                if !unit_step {
                    *p_x.add(k + i) = xs[i];
                    *p_y.add(k + i) = ys[i];
                    *p_dx.add(k + i) = dx;
                    *p_dy.add(k + i) = dy;
                    if dx.abs().max(dy.abs()) > 1.0 {
                        any_multi = true;
                    }
                }
                ps.x[idx + i] = wrap(nx, width);
                ps.y[idx + i] = wrap(ny, height);
            }
        }

        k += 4;
        if k == DEPOSIT_TILE {
            // SAFETY: all `DEPOSIT_TILE` slots of active fields were initialized.
            unsafe {
                if unit_step || !any_multi {
                    flush_deposits_unit_full(
                        canvas,
                        tile.nx.assume_init_ref(),
                        tile.ny.assume_init_ref(),
                        tile.glow.assume_init_ref(),
                        tile.tone.assume_init_ref(),
                    );
                } else {
                    flush_deposits_seg_full(
                        canvas,
                        tile.x.assume_init_ref(),
                        tile.y.assume_init_ref(),
                        tile.dx.assume_init_ref(),
                        tile.dy.assume_init_ref(),
                        tile.nx.assume_init_ref(),
                        tile.ny.assume_init_ref(),
                        tile.glow.assume_init_ref(),
                        tile.tone.assume_init_ref(),
                    );
                }
            }
            k = 0;
            any_multi = false;
        }

        idx += 4;
    }

    if k > 0 {
        // SAFETY: slots `0..k` of active fields were initialized.
        unsafe {
            if unit_step || !any_multi {
                flush_deposits_unit_partial(
                    canvas,
                    std::slice::from_raw_parts(p_nx, k),
                    std::slice::from_raw_parts(p_ny, k),
                    std::slice::from_raw_parts(p_glow, k),
                    std::slice::from_raw_parts(p_tone, k),
                );
            } else {
                flush_deposits_seg_partial(
                    canvas,
                    std::slice::from_raw_parts(p_x, k),
                    std::slice::from_raw_parts(p_y, k),
                    std::slice::from_raw_parts(p_dx, k),
                    std::slice::from_raw_parts(p_dy, k),
                    std::slice::from_raw_parts(p_nx, k),
                    std::slice::from_raw_parts(p_ny, k),
                    std::slice::from_raw_parts(p_glow, k),
                    std::slice::from_raw_parts(p_tone, k),
                );
            }
        }
    }

    if chunks_end < n {
        step_lit_range::<CONST_SHIMMER, HAS_SOUND, HAS_PRESENCE, _>(
            ps,
            chunks_end,
            n,
            space,
            dt,
            share,
            levels,
            canvas,
            &mut eval_scalar,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn step_lit_range<const CONST_SHIMMER: bool, const HAS_SOUND: bool, const HAS_PRESENCE: bool, F>(
    ps: &mut ParticleSoA,
    start: usize,
    end: usize,
    space: Space,
    dt: f32,
    share: f32,
    levels: Levels,
    canvas: &mut Canvas,
    mut eval: F,
) where
    F: FnMut(f32, f32, f32, f32, bool) -> (f32, f32, f32),
{
    let width = space.width;
    let height = space.height;
    let time = space.time;
    let share_limit = share * (1.0 + RANK_FADE);
    let tone_kx = 2.0 / width;
    let tone_ky = 3.0 / height;
    let tone_t = time * 0.06;

    for i in start..end {
        let new_age = ps.age[i] + dt;
        if new_age >= ps.lifespan[i] {
            ps.respawn_at(i, space);
            let x = ps.x[i];
            let y = ps.y[i];
            let (vx, vy, _) = eval(x, y, ps.depth[i], ps.phase[i], false);
            ps.x[i] = wrap(x + vx * dt, width);
            ps.y[i] = wrap(y + vy * dt, height);
            continue;
        }
        ps.age[i] = new_age;

        let presence = if HAS_PRESENCE {
            let p_num = share_limit - ps.rank[i];
            if p_num <= 0.0 {
                let x = ps.x[i];
                let y = ps.y[i];
                let (vx, vy, _) = eval(x, y, ps.depth[i], ps.phase[i], false);
                ps.x[i] = wrap(x + vx * dt, width);
                ps.y[i] = wrap(y + vy * dt, height);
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

        let edge = new_age.min(ps.lifespan[i] - new_age);
        let fade = if edge >= FADE_SECS {
            1.0
        } else {
            edge / FADE_SECS
        };

        let x = ps.x[i];
        let y = ps.y[i];
        let depth = ps.depth[i];
        let phase = ps.phase[i];
        let (vx, vy, shimmer) = eval(x, y, depth, phase, true);
        let dx = vx * dt;
        let dy = vy * dt;

        let light = if CONST_SHIMMER {
            let base = 0.5 + 0.5 * depth;
            if HAS_SOUND {
                base * twinkle_fast(depth, phase, levels, time)
            } else {
                base
            }
        } else if shimmer > 0.0 {
            let base = (0.5 + 0.5 * depth) * shimmer;
            if HAS_SOUND {
                base * twinkle_fast(depth, phase, levels, time)
            } else {
                base
            }
        } else {
            0.0
        };

        let glow = fade * presence * light;
        if glow > 0.0 {
            let sweep = x * tone_kx + y * tone_ky + tone_t;
            let tone = 0.5 + 0.35 * fast_math::sin_cos(sweep).0 + 0.3 * (depth - 0.5);
            deposit_segment(canvas, x, y, dx, dy, glow, tone);
        }

        ps.x[i] = wrap(x + dx, width);
        ps.y[i] = wrap(y + dy, height);
    }
}

/// Each particle listens to its own pitch and glints at its own pace while that pitch is heard.
#[inline(always)]
fn twinkle_fast(depth: f32, phase: f32, levels: Levels, time: f32) -> f32 {
    let glint = 0.7 + 0.3 * fast_math::sin_cos(time * (1.0 + 2.0 * depth) + phase).0;
    0.3 + 0.7 * levels.at(phase * INV_TAU) * glint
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
        let positions = |field: &Field| -> Vec<_> {
            field
                .particles
                .x
                .iter()
                .copied()
                .zip(field.particles.y.iter().copied())
                .collect()
        };
        assert_eq!(positions(&silent), positions(&listening));
    }

    #[test]
    fn the_share_of_particles_seen_matches_what_was_asked_for() {
        let field = run(Pattern::Ripples, 1.0, None);
        let particles = field.particles.to_vec();
        for share in [0.35, 0.6, 1.0] {
            let seen: f32 = particles.iter().map(|p| p.presence(share)).sum();
            let seen = seen / particles.len() as f32;
            assert!((seen - share).abs() < 0.06, "{seen} of {share}");
        }
    }

    #[test]
    fn resizing_keeps_particles_in_proportion() {
        let mut field = run(Pattern::Drift, 1.0, None);
        let before = field.particles.x[0] / field.space.width;
        field.resize(field.space.width * 2.0, field.space.height / 2.0);
        assert!((field.particles.x[0] / field.space.width - before).abs() < 1e-4);
    }

    #[test]
    fn an_empty_canvas_is_harmless() {
        let mut canvas = Canvas::default();
        let mut field = Field::default();
        field.step(Pattern::Flow, 0.02, DT, None, &mut canvas);
        assert!(field.particles.is_empty());
    }
}
