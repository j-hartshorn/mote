use std::f32::consts::{E, FRAC_PI_2, PI, TAU};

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
// Any closer to edge on and the arches break up.
const STEEPEST_TILT_DEGREES: f32 = 88.0;
// Coprime minutes, so the same view takes about two days to come round again.
const TILT_SECS: f64 = 47.0 * 60.0;
const ROLL_SECS: f64 = 61.0 * 60.0;
const INNER_SPEED: f32 = 10.0;
const SOUND_FALL_SPEED: f32 = 0.9;
const TOP_SPEED: f32 = 35.0;
const LOOK_AHEAD_SECS: f32 = 0.03;
const INV_LOOK_AHEAD: f32 = 1.0 / LOOK_AHEAD_SECS;
const INV_SOUND_FALL_SPEED: f32 = 1.0 / SOUND_FALL_SPEED;
const INV_ARRIVAL_FADE: f32 = 1.0 / 1.2;

// Degree-5 Chebyshev minimax polynomial for s^1.4 (= x^0.7 where s = sqrt(x)) on s in [0.59, 1.0].
// Max error < 6e-8 across the entire BlackHole disk range ratio in [3.0/8.5, 1.0].
const POW07_C0: f32 = -2.087_664_2e-2;
const POW07_C1: f32 = 4.734_594_5e-1;
const POW07_C2: f32 = 8.123_906e-1;
const POW07_C3: f32 = -3.893_368_5e-1;
const POW07_C4: f32 = 1.520_543_7e-1;
const POW07_C5: f32 = -2.769_098_2e-2;

/// Where the black hole is seen from, and how big it looks.
#[derive(Clone, Copy)]
pub struct Camera {
    /// The angle between the viewer and the disk's axis.
    tilt: f32,
    /// How far the viewer has turned around the line of sight.
    roll: f32,
    /// The size of the event horizon, in dots.
    horizon: f32,
}

impl Camera {
    /// Nearly edge on, rocking slightly.
    pub fn resting(space: Space) -> Self {
        // Leaning over in a tall canvas leaves room for a bigger hole.
        let lean = -0.1 - 0.8 * (space.height / space.width - 1.0).clamp(0.0, 1.0);
        let (sin, cos) = lean.abs().sin_cos();
        let reach = OUTER_EDGE + 0.3;
        let half_width = (reach * cos).max(ARCH_HEIGHT);
        let half_height = (reach * sin).max(ARCH_HEIGHT);
        Self {
            tilt: FRAC_PI_2 - 0.17 + 0.04 * (space.time * 0.05).sin(),
            roll: lean + 0.1 * (space.time * 0.037).sin(),
            horizon: (space.width / 2.0 / half_width).min(space.height / 2.0 / half_height),
        }
    }

    /// Drifting through every angle, from face on to nearly edge on.
    pub fn orbiting(space: Space) -> Self {
        let turn = |secs: f64| (space.clock / secs).fract() as f32 * TAU;
        Self {
            tilt: STEEPEST_TILT_DEGREES.to_radians() * turn(TILT_SECS).cos(),
            roll: turn(ROLL_SECS),
            // The arches always fit. The dim ends of the disk may not.
            horizon: space.width.min(space.height) / 2.0 / ARCH_HEIGHT,
        }
    }
}

/// Frame-precomputed black hole evaluator fusing `glide(place)` and `light * arrival(place)`.
pub struct BlackHoleFrame {
    half_w: f32,
    half_h: f32,
    horizon: f32,
    shadow_horizon_sq: f32,
    base_turn: f32,
    time_now: f32,
    dt_actual: f32,
    fall_time_now: f32,
    fall_time_soon: f32,
    sin_tilt: f32,
    cos_tilt: f32,
    inv_sqrt_cos_tilt: f32,
    sin_roll: f32,
    cos_roll: f32,
}

impl BlackHoleFrame {
    pub fn new(space: Space, camera: Camera) -> Self {
        let h = camera.horizon;
        let shadow_h = SHADOW * h;
        let time_now = space.time;
        let time_soon = space.time + LOOK_AHEAD_SECS;

        let (sin_tilt, cos_tilt) = camera.tilt.sin_cos();
        let (sin_roll, cos_roll) = camera.roll.sin_cos();

        Self {
            half_w: space.width * 0.5,
            half_h: space.height * 0.5,
            horizon: h,
            shadow_horizon_sq: shadow_h * shadow_h,
            base_turn: INNER_SPEED / (INNER_EDGE * h),
            time_now,
            dt_actual: time_soon - time_now,
            fall_time_now: time_now / FALL_SECS,
            fall_time_soon: time_soon / FALL_SECS,
            sin_tilt,
            cos_tilt,
            inv_sqrt_cos_tilt: 1.0 / cos_tilt.sqrt(),
            sin_roll,
            cos_roll,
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

            let a_now = particle.phase + turn * self.time_now + 1.5 * fn2;
            let da = turn * self.dt_actual + 1.5 * (fs2 - fn2);
            let ((sin_now, cos_now), (sin_soon, cos_soon)) = self.orbit_pair(a_now, da);

            let now = self.project(r_now, sin_now, cos_now, false);
            let soon = self.project(r_soon, sin_soon, cos_soon, false);
            let (vx, vy) = glide_vel(particle, now, soon);
            let light = 0.45 * fast_math::sin_cos(fallen_now * PI).0;
            return (vx, vy, light * arrival_fast(particle, now));
        }

        let radius = OUTER_EDGE + (INNER_EDGE - OUTER_EDGE) * particle.depth;
        let inv_radius = 1.0 / radius;
        let ratio = INNER_EDGE * inv_radius;
        let sqrt_ratio = ratio.sqrt();
        let turn = self.base_turn * ratio * sqrt_ratio;

        let a_now = particle.phase + turn * self.time_now;
        let da = turn * self.dt_actual;
        let ((sin_now, cos_now), (sin_soon, cos_soon)) = self.orbit_pair(a_now, da);

        let is_looped = sc < LOOPED;
        let (now, soon) = if is_looped {
            self.project_looped_pair(radius, inv_radius, sin_now, cos_now, sin_soon, cos_soon)
        } else {
            (
                self.project(radius, sin_now, cos_now, false),
                self.project(radius, sin_soon, cos_soon, false),
            )
        };
        let (vx, vy) = glide_vel(particle, now, soon);

        let orbital_speed = (0.5 * inv_radius).sqrt();
        let approaching = 1.0 / (1.0 + orbital_speed * self.sin_tilt * cos_now);
        let heat = 1.3 * pow_0_7_from_sqrt(sqrt_ratio) * approaching;
        let pitch = 0.5 + 0.5 * cos_now;
        let age = (OUTER_EDGE - radius) * INV_SOUND_FALL_SPEED;
        let heard = history.level_averaged(age, 6, 4, pitch);
        let light = (heat * (0.65 + 0.35 * heard)).min(1.0);
        (vx, vy, light * arrival_fast(particle, now))
    }

    /// Four-wide SIMD fused `(vx, vy, shimmer)` evaluator for 4 particles.
    #[inline(always)]
    pub fn evaluate_x4(
        &self,
        particles: &[Particle; 4],
        history: &History,
    ) -> ([f32; 4], [f32; 4], [f32; 4]) {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { self.evaluate_x4_neon(particles, history) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let r0 = self.evaluate(&particles[0], history);
            let r1 = self.evaluate(&particles[1], history);
            let r2 = self.evaluate(&particles[2], history);
            let r3 = self.evaluate(&particles[3], history);
            (
                [r0.0, r1.0, r2.0, r3.0],
                [r0.1, r1.1, r2.1, r3.1],
                [r0.2, r1.2, r2.2, r3.2],
            )
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn evaluate_x4_neon(
        &self,
        particles: &[Particle; 4],
        history: &History,
    ) -> ([f32; 4], [f32; 4], [f32; 4]) {
        use std::arch::aarch64::*;
        unsafe {
            let depth_arr = [
                particles[0].depth,
                particles[1].depth,
                particles[2].depth,
                particles[3].depth,
            ];
            let phase_arr = [
                particles[0].phase,
                particles[1].phase,
                particles[2].phase,
                particles[3].phase,
            ];
            let px_arr = [
                particles[0].x,
                particles[1].x,
                particles[2].x,
                particles[3].x,
            ];
            let py_arr = [
                particles[0].y,
                particles[1].y,
                particles[2].y,
                particles[3].y,
            ];

            let depth = vld1q_f32(depth_arr.as_ptr());
            let phase = vld1q_f32(phase_arr.as_ptr());
            let px = vld1q_f32(px_arr.as_ptr());
            let py = vld1q_f32(py_arr.as_ptr());

            let d61 = vmulq_f32(depth, vdupq_n_f32(61.0));
            let sc = vsubq_f32(d61, vrndmq_f32(d61));

            let is_star = vcgtq_f32(sc, vdupq_n_f32(1.0 - STARS));
            let is_looped = vcltq_f32(sc, vdupq_n_f32(LOOPED));
            let is_falling = vandq_u32(
                vcgeq_f32(sc, vdupq_n_f32(LOOPED)),
                vcltq_f32(sc, vdupq_n_f32(LOOPED + FALLING)),
            );
            let not_star = vmvnq_u32(is_star);
            let is_bent = vandq_u32(not_star, vmvnq_u32(is_looped));
            let is_disk = vandq_u32(not_star, vmvnq_u32(is_falling));

            // Fast path if all 4 are stars (rare).
            let any_non_star = vmaxvq_u32(not_star) != 0;
            if !any_non_star {
                let dx = vsubq_f32(px, vdupq_n_f32(self.half_w));
                let dy = vsubq_f32(py, vdupq_n_f32(self.half_h));
                let d2 = vfmaq_f32(vmulq_f32(dx, dx), dy, dy);
                let hidden = vcltq_f32(d2, vdupq_n_f32(self.shadow_horizon_sq));
                let star_l = vfmaq_f32(vdupq_n_f32(0.1), depth, vdupq_n_f32(0.2));
                let sh = vbslq_f32(hidden, vdupq_n_f32(0.0), star_l);
                let mut out_s = [0.0f32; 4];
                vst1q_f32(out_s.as_mut_ptr(), sh);
                return ([0.0; 4], [0.0; 4], out_s);
            }

            let one = vdupq_n_f32(1.0);
            let zero = vdupq_n_f32(0.0);
            let inner_v = vdupq_n_f32(INNER_EDGE);
            let base_turn_v = vdupq_n_f32(self.base_turn);

            // Disk kinematics (also safe dummy values for star lanes).
            let disk_r = vfmaq_f32(
                vdupq_n_f32(OUTER_EDGE),
                depth,
                vdupq_n_f32(INNER_EDGE - OUTER_EDGE),
            );
            let disk_inv_r = vdivq_f32(one, disk_r);
            let ratio = vmulq_f32(inner_v, disk_inv_r);
            let sqrt_ratio = vsqrtq_f32(ratio);
            let disk_turn = vmulq_f32(base_turn_v, vmulq_f32(ratio, sqrt_ratio));

            let any_falling = vmaxvq_u32(is_falling) != 0;
            let (r_now, r_soon, inv_r_now, inv_r_soon, angle_now, delta_angle, fallen_now) =
                if any_falling {
                    let ft_now = vaddq_f32(depth, vdupq_n_f32(self.fall_time_now));
                    let ft_soon = vaddq_f32(depth, vdupq_n_f32(self.fall_time_soon));
                    let fn_v = vsubq_f32(ft_now, vrndmq_f32(ft_now));
                    let fs_v = vsubq_f32(ft_soon, vrndmq_f32(ft_soon));
                    let fn2 = vmulq_f32(fn_v, fn_v);
                    let fs2 = vmulq_f32(fs_v, fs_v);
                    let fall_r_now = vfmsq_f32(inner_v, vdupq_n_f32(FALL_DEPTH), fn2);
                    let fall_r_soon = vfmsq_f32(inner_v, vdupq_n_f32(FALL_DEPTH), fs2);
                    let r_n = vbslq_f32(is_falling, fall_r_now, disk_r);
                    let r_s = vbslq_f32(is_falling, fall_r_soon, disk_r);
                    let inv_rn = vbslq_f32(is_falling, vdivq_f32(one, fall_r_now), disk_inv_r);
                    let inv_rs = vbslq_f32(is_falling, vdivq_f32(one, fall_r_soon), disk_inv_r);
                    let turn = vbslq_f32(is_falling, base_turn_v, disk_turn);
                    let spiral_n = vbslq_f32(is_falling, vmulq_f32(vdupq_n_f32(1.5), fn2), zero);
                    let spiral_d = vbslq_f32(
                        is_falling,
                        vmulq_f32(vdupq_n_f32(1.5), vsubq_f32(fs2, fn2)),
                        zero,
                    );
                    let a_n =
                        vaddq_f32(vfmaq_f32(phase, turn, vdupq_n_f32(self.time_now)), spiral_n);
                    let da = vfmaq_f32(spiral_d, turn, vdupq_n_f32(self.dt_actual));
                    (r_n, r_s, inv_rn, inv_rs, a_n, da, fn_v)
                } else {
                    let a_n = vfmaq_f32(phase, disk_turn, vdupq_n_f32(self.time_now));
                    let da = vmulq_f32(disk_turn, vdupq_n_f32(self.dt_actual));
                    (disk_r, disk_r, disk_inv_r, disk_inv_r, a_n, da, zero)
                };

            // Single sin_cos_neon + exact small-angle rotation for `soon`.
            let (s_raw_n, c_raw_n) = fast_math::neon::sin_cos_neon(angle_now);
            let large_da = vmaxvq_u32(vcgeq_f32(vabsq_f32(delta_angle), vdupq_n_f32(0.25))) != 0;
            let (s_raw_s, c_raw_s) = if !large_da {
                let da2 = vmulq_f32(delta_angle, delta_angle);
                let sin_d = vmulq_f32(
                    delta_angle,
                    vfmaq_f32(
                        one,
                        da2,
                        vfmaq_f32(vdupq_n_f32(-1.0 / 6.0), da2, vdupq_n_f32(1.0 / 120.0)),
                    ),
                );
                let cos_d = vfmaq_f32(
                    one,
                    da2,
                    vfmaq_f32(vdupq_n_f32(-0.5), da2, vdupq_n_f32(1.0 / 24.0)),
                );
                (
                    vfmaq_f32(vmulq_f32(s_raw_n, cos_d), c_raw_n, sin_d),
                    vfmsq_f32(vmulq_f32(c_raw_n, cos_d), s_raw_n, sin_d),
                )
            } else {
                fast_math::neon::sin_cos_neon(vaddq_f32(angle_now, delta_angle))
            };

            let s_scaled_n = vmulq_f32(s_raw_n, vdupq_n_f32(self.inv_sqrt_cos_tilt));
            let inv_len_n = vdivq_f32(
                one,
                vsqrtq_f32(vfmaq_f32(
                    vmulq_f32(s_scaled_n, s_scaled_n),
                    c_raw_n,
                    c_raw_n,
                )),
            );
            let sin_now = vmulq_f32(s_scaled_n, inv_len_n);
            let cos_now = vmulq_f32(c_raw_n, inv_len_n);

            let s_scaled_s = vmulq_f32(s_raw_s, vdupq_n_f32(self.inv_sqrt_cos_tilt));
            let inv_len_s = vdivq_f32(
                one,
                vsqrtq_f32(vfmaq_f32(
                    vmulq_f32(s_scaled_s, s_scaled_s),
                    c_raw_s,
                    c_raw_s,
                )),
            );
            let sin_soon = vmulq_f32(s_scaled_s, inv_len_s);
            let cos_soon = vmulq_f32(c_raw_s, inv_len_s);

            let tv_now = vmulq_f32(vnegq_f32(sin_now), vdupq_n_f32(self.sin_tilt));
            let tv_soon = vmulq_f32(vnegq_f32(sin_soon), vdupq_n_f32(self.sin_tilt));

            // Ray bending distances (skip bent or looped pass when no lane needs it).
            let any_bent = vmaxvq_u32(is_bent) != 0;
            let any_looped = vmaxvq_u32(is_looped) != 0;

            let (mut d_now, mut d_soon) = if any_bent {
                let omp_n = vsubq_f32(one, inv_r_now);
                let inv_omp_n = vdivq_f32(one, omp_n);
                let (omp_s, inv_omp_s) = if any_falling {
                    let omp_s = vsubq_f32(one, inv_r_soon);
                    (omp_s, vdivq_f32(one, omp_s))
                } else {
                    (omp_n, inv_omp_n)
                };
                bent_distance_pair_neon(
                    r_now, r_soon, inv_r_now, inv_r_soon, omp_n, inv_omp_n, omp_s, inv_omp_s,
                    tv_now, tv_soon,
                )
            } else {
                (zero, zero)
            };

            if any_looped {
                // Looped particles are always disk particles (`inv_r_now == inv_r_soon`).
                let (l_now, l_soon) = looped_distance_pair_neon(inv_r_now, tv_now, tv_soon);
                d_now = vbslq_f32(is_looped, vnegq_f32(l_now), d_now);
                d_soon = vbslq_f32(is_looped, vnegq_f32(l_soon), d_soon);
            }

            // Project `now` and `soon` using Apple Silicon hardware pipelined vsqrtq + vdivq.
            let horizon_v = vdupq_n_f32(self.horizon);
            let min_len = vdupq_n_f32(1e-3);
            let up_now = vmulq_f32(sin_now, vdupq_n_f32(self.cos_tilt));
            let len_now = vmaxq_f32(
                vsqrtq_f32(vfmaq_f32(vmulq_f32(cos_now, cos_now), up_now, up_now)),
                min_len,
            );
            let scale_now = vdivq_f32(vmulq_f32(d_now, horizon_v), len_now);
            let x_n = vmulq_f32(cos_now, scale_now);
            let y_n = vmulq_f32(vnegq_f32(up_now), scale_now);
            let half_w = vdupq_n_f32(self.half_w);
            let half_h = vdupq_n_f32(self.half_h);
            let now_x = vfmsq_f32(
                vfmaq_f32(half_w, x_n, vdupq_n_f32(self.cos_roll)),
                y_n,
                vdupq_n_f32(self.sin_roll),
            );
            let now_y = vfmaq_f32(
                vfmaq_f32(half_h, x_n, vdupq_n_f32(self.sin_roll)),
                y_n,
                vdupq_n_f32(self.cos_roll),
            );

            let up_soon = vmulq_f32(sin_soon, vdupq_n_f32(self.cos_tilt));
            let len_soon = vmaxq_f32(
                vsqrtq_f32(vfmaq_f32(vmulq_f32(cos_soon, cos_soon), up_soon, up_soon)),
                min_len,
            );
            let scale_soon = vdivq_f32(vmulq_f32(d_soon, horizon_v), len_soon);
            let x_s = vmulq_f32(cos_soon, scale_soon);
            let y_s = vmulq_f32(vnegq_f32(up_soon), scale_soon);
            let soon_x = vfmsq_f32(
                vfmaq_f32(half_w, x_s, vdupq_n_f32(self.cos_roll)),
                y_s,
                vdupq_n_f32(self.sin_roll),
            );
            let soon_y = vfmaq_f32(
                vfmaq_f32(half_h, x_s, vdupq_n_f32(self.sin_roll)),
                y_s,
                vdupq_n_f32(self.cos_roll),
            );

            // Glide velocity.
            let dx_now = vsubq_f32(now_x, px);
            let dy_now = vsubq_f32(now_y, py);
            let inv_la = vdupq_n_f32(INV_LOOK_AHEAD);
            let four = vdupq_n_f32(4.0);
            let raw_vx = vfmaq_f32(vmulq_f32(vsubq_f32(soon_x, now_x), inv_la), dx_now, four);
            let raw_vy = vfmaq_f32(vmulq_f32(vsubq_f32(soon_y, now_y), inv_la), dy_now, four);
            let speed = vmaxq_f32(
                vsqrtq_f32(vfmaq_f32(vmulq_f32(raw_vx, raw_vx), raw_vy, raw_vy)),
                vdupq_n_f32(0.01),
            );
            let pace = vminq_f32(vdivq_f32(vdupq_n_f32(TOP_SPEED), speed), one);
            let mut vx = vmulq_f32(raw_vx, pace);
            let mut vy = vmulq_f32(raw_vy, pace);

            // Arrival fade (skip exp_neon when all 4 particles are within 2 dots).
            let away_sq = vfmaq_f32(vmulq_f32(dx_now, dx_now), dy_now, dy_now);
            let far_mask = vcgtq_f32(away_sq, four);
            let arrival = if vmaxvq_u32(far_mask) != 0 {
                let away = vsqrtq_f32(away_sq);
                let arg = vmulq_f32(
                    vsubq_f32(vdupq_n_f32(2.0), away),
                    vdupq_n_f32(INV_ARRIVAL_FADE),
                );
                vbslq_f32(far_mask, fast_math::neon::exp_neon(arg), one)
            } else {
                one
            };

            // Disk light (Doppler heat + pre-averaged History lookup).
            let orbital_speed = vsqrtq_f32(vmulq_f32(vdupq_n_f32(0.5), disk_inv_r));
            let approaching = vdivq_f32(
                one,
                vfmaq_f32(
                    one,
                    vmulq_f32(orbital_speed, vdupq_n_f32(self.sin_tilt)),
                    cos_now,
                ),
            );
            let heat = vmulq_f32(
                vmulq_f32(vdupq_n_f32(1.3), pow_0_7_from_sqrt_neon(sqrt_ratio)),
                approaching,
            );

            let pitch_v = vfmaq_f32(vdupq_n_f32(0.5), vdupq_n_f32(0.5), cos_now);
            let age_v = vmulq_f32(
                vsubq_f32(vdupq_n_f32(OUTER_EDGE), disk_r),
                vdupq_n_f32(INV_SOUND_FALL_SPEED),
            );
            let mut pitch_arr = [0.0f32; 4];
            let mut age_arr = [0.0f32; 4];
            let mut disk_mask_arr = [0u32; 4];
            vst1q_f32(pitch_arr.as_mut_ptr(), pitch_v);
            vst1q_f32(age_arr.as_mut_ptr(), age_v);
            vst1q_u32(disk_mask_arr.as_mut_ptr(), is_disk);

            let heard_arr = history.level_avg4_x4(age_arr, pitch_arr, disk_mask_arr);
            let heard = vld1q_f32(heard_arr.as_ptr());
            let mut light = vminq_f32(
                vmulq_f32(heat, vfmaq_f32(vdupq_n_f32(0.65), vdupq_n_f32(0.35), heard)),
                one,
            );

            if any_falling {
                // 0.45 * sin(PI * x) via degree-4 minimax polynomial in z = x * (1 - x) (< 1e-7 err).
                let z = vmulq_f32(fallen_now, vsubq_f32(one, fallen_now));
                let fp = vfmaq_f32(
                    vdupq_n_f32(0.45 * 1.113_609_3),
                    z,
                    vdupq_n_f32(0.45 * 2.166_544e-1),
                );
                let fp = vfmaq_f32(vdupq_n_f32(0.45 * 3.141_686_2), z, fp);
                let fp = vfmaq_f32(vdupq_n_f32(0.45 * PI), z, fp);
                let fall_light = vmulq_f32(z, fp);
                light = vbslq_f32(is_falling, fall_light, light);
            }

            let mut shimmer = vmulq_f32(light, arrival);

            if vmaxvq_u32(is_star) != 0 {
                let sdx = vsubq_f32(px, half_w);
                let sdy = vsubq_f32(py, half_h);
                let sd2 = vfmaq_f32(vmulq_f32(sdx, sdx), sdy, sdy);
                let hidden = vcltq_f32(sd2, vdupq_n_f32(self.shadow_horizon_sq));
                let star_l = vfmaq_f32(vdupq_n_f32(0.1), depth, vdupq_n_f32(0.2));
                let star_sh = vbslq_f32(hidden, zero, star_l);
                vx = vbslq_f32(is_star, zero, vx);
                vy = vbslq_f32(is_star, zero, vy);
                shimmer = vbslq_f32(is_star, star_sh, shimmer);
            }

            let mut out_vx = [0.0f32; 4];
            let mut out_vy = [0.0f32; 4];
            let mut out_s = [0.0f32; 4];
            vst1q_f32(out_vx.as_mut_ptr(), vx);
            vst1q_f32(out_vy.as_mut_ptr(), vy);
            vst1q_f32(out_s.as_mut_ptr(), shimmer);
            (out_vx, out_vy, out_s)
        }
    }

    #[inline(always)]
    fn orbit_pair(&self, angle_now: f32, da: f32) -> ((f32, f32), (f32, f32)) {
        let (s0, c0) = fast_math::sin_cos(angle_now);
        let (s1, c1) = if da.abs() < 0.25 {
            let da2 = da * da;
            let sin_d = da * (1.0 + da2 * (-1.0 / 6.0 + da2 * (1.0 / 120.0)));
            let cos_d = 1.0 + da2 * (-0.5 + da2 * (1.0 / 24.0));
            (s0 * cos_d + c0 * sin_d, c0 * cos_d - s0 * sin_d)
        } else {
            fast_math::sin_cos(angle_now + da)
        };
        let sn = s0 * self.inv_sqrt_cos_tilt;
        let inv_n = 1.0 / (sn * sn + c0 * c0).sqrt();
        let ss = s1 * self.inv_sqrt_cos_tilt;
        let inv_s = 1.0 / (ss * ss + c1 * c1).sqrt();
        ((sn * inv_n, c0 * inv_n), (ss * inv_s, c1 * inv_s))
    }

    #[inline(always)]
    fn project_looped_pair(
        &self,
        _radius: f32,
        inv_radius: f32,
        sin_now: f32,
        cos_now: f32,
        sin_soon: f32,
        cos_soon: f32,
    ) -> ((f32, f32), (f32, f32)) {
        let tv_now = -sin_now * self.sin_tilt;
        let tv_soon = -sin_soon * self.sin_tilt;
        let tp_now = FRAC_PI_2 - fast_math::acos(tv_now.clamp(-1.0, 1.0));
        let tp_soon = FRAC_PI_2 - fast_math::acos(tv_soon.clamp(-1.0, 1.0));
        let size = 0.408 * (1.0 - 1.965 * inv_radius);
        let closing = 0.97 + 0.42 * (1.0 - INNER_EDGE * inv_radius);
        let exp_now = fast_math::exp(-closing * tp_now);
        let d_arg = -closing * (tp_soon - tp_now);
        let exp_soon = if d_arg.abs() < 0.25 {
            exp_now * (1.0 + d_arg * (1.0 + d_arg * (0.5 + d_arg * (1.0 / 6.0 + d_arg / 24.0))))
        } else {
            fast_math::exp(-closing * tp_soon)
        };
        let dist_now = -(SHADOW + size * exp_now);
        let dist_soon = -(SHADOW + size * exp_soon);

        let up_now = sin_now * self.cos_tilt;
        let len_now = (cos_now * cos_now + up_now * up_now).sqrt().max(1e-3);
        let sc_now = dist_now * self.horizon / len_now;
        let (xn, yn) = (cos_now * sc_now, -up_now * sc_now);
        let now = (
            self.half_w + xn * self.cos_roll - yn * self.sin_roll,
            self.half_h + xn * self.sin_roll + yn * self.cos_roll,
        );

        let up_soon = sin_soon * self.cos_tilt;
        let len_soon = (cos_soon * cos_soon + up_soon * up_soon).sqrt().max(1e-3);
        let sc_soon = dist_soon * self.horizon / len_soon;
        let (xs, ys) = (cos_soon * sc_soon, -up_soon * sc_soon);
        let soon = (
            self.half_w + xs * self.cos_roll - ys * self.sin_roll,
            self.half_h + xs * self.sin_roll + ys * self.cos_roll,
        );
        (now, soon)
    }

    #[inline(always)]
    fn project(&self, radius: f32, sin: f32, cos: f32, is_looped: bool) -> (f32, f32) {
        let across = cos;
        let up = sin * self.cos_tilt;
        let length = (across * across + up * up).sqrt().max(1e-3);
        let towards_viewer = -sin * self.sin_tilt;
        let dist = if is_looped {
            -looped_distance_fast(radius, towards_viewer)
        } else {
            bent_distance_fast(radius, towards_viewer)
        } * self.horizon
            / length;
        let (x, y) = (across * dist, -up * dist);
        (
            self.half_w + x * self.cos_roll - y * self.sin_roll,
            self.half_h + x * self.sin_roll + y * self.cos_roll,
        )
    }
}

#[inline(always)]
fn pow_0_7_from_sqrt(s: f32) -> f32 {
    POW07_C0 + s * (POW07_C1 + s * (POW07_C2 + s * (POW07_C3 + s * (POW07_C4 + s * POW07_C5))))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pow_0_7_from_sqrt_neon(
    s: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let p = vfmaq_f32(vdupq_n_f32(POW07_C4), s, vdupq_n_f32(POW07_C5));
        let p = vfmaq_f32(vdupq_n_f32(POW07_C3), s, p);
        let p = vfmaq_f32(vdupq_n_f32(POW07_C2), s, p);
        let p = vfmaq_f32(vdupq_n_f32(POW07_C1), s, p);
        vfmaq_f32(vdupq_n_f32(POW07_C0), s, p)
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn bent_distance_pair_neon(
    r_now: std::arch::aarch64::float32x4_t,
    r_soon: std::arch::aarch64::float32x4_t,
    pull_n: std::arch::aarch64::float32x4_t,
    pull_s: std::arch::aarch64::float32x4_t,
    omp_n: std::arch::aarch64::float32x4_t,
    inv_omp_n: std::arch::aarch64::float32x4_t,
    omp_s: std::arch::aarch64::float32x4_t,
    inv_omp_s: std::arch::aarch64::float32x4_t,
    tv_now: std::arch::aarch64::float32x4_t,
    tv_soon: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let max_t = vdupq_n_f32(1.999);
        let c112 = vdupq_n_f32(1.0 / 112.0);
        let ce100 = vdupq_n_f32(E / 100.0);
        let zero = vdupq_n_f32(0.0);

        let turned_n = vminq_f32(vsubq_f32(one, tv_now), max_t);
        let turned_s = vminq_f32(vsubq_f32(one, tv_soon), max_t);
        let half_tn = vmulq_f32(turned_n, half);
        let half_ts = vmulq_f32(turned_s, half);
        let u_n = vsubq_f32(one, half_tn);
        let u_s = vsubq_f32(one, half_ts);

        let ln_n = fast_math::neon::ln_pos_neon(u_n);
        // `ln(u_s) = ln(u_n) + ln(1 + (u_s - u_n)/u_n)` avoids a second `ln_pos_neon` in >95% of chunks.
        let du = vsubq_f32(u_s, u_n);
        let ln_s = if vmaxvq_u32(vcgeq_f32(vabsq_f32(du), vmulq_f32(vdupq_n_f32(0.06), u_n))) == 0 {
            let q = vdivq_f32(du, u_n);
            let p = vfmaq_f32(vdupq_n_f32(1.0 / 3.0), q, vdupq_n_f32(-0.25));
            let p = vfmaq_f32(vdupq_n_f32(-0.5), q, p);
            let p = vfmaq_f32(one, q, p);
            vfmaq_f32(ln_n, q, p)
        } else {
            fast_math::neon::ln_pos_neon(u_s)
        };

        let pt_n = vmulq_f32(pull_n, turned_n);
        let corr_n = vfmsq_f32(
            vfmaq_f32(one, vmulq_f32(pt_n, pt_n), c112),
            vmulq_f32(ce100, pt_n),
            vaddq_f32(ln_n, half_tn),
        );
        let cos_ln = vfmsq_f32(one, vmulq_f32(omp_n, turned_n), corr_n);
        let d_n = vmulq_f32(
            r_now,
            vsqrtq_f32(vmaxq_f32(
                vmulq_f32(vfmsq_f32(one, cos_ln, cos_ln), inv_omp_n),
                zero,
            )),
        );

        let pt_s = vmulq_f32(pull_s, turned_s);
        let corr_s = vfmsq_f32(
            vfmaq_f32(one, vmulq_f32(pt_s, pt_s), c112),
            vmulq_f32(ce100, pt_s),
            vaddq_f32(ln_s, half_ts),
        );
        let cos_ls = vfmsq_f32(one, vmulq_f32(omp_s, turned_s), corr_s);
        let d_s = vmulq_f32(
            r_soon,
            vsqrtq_f32(vmaxq_f32(
                vmulq_f32(vfmsq_f32(one, cos_ls, cos_ls), inv_omp_s),
                zero,
            )),
        );
        (d_n, d_s)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn looped_distance_pair_neon(
    inv_r: std::arch::aarch64::float32x4_t,
    tv_now: std::arch::aarch64::float32x4_t,
    tv_soon: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let one = vdupq_n_f32(1.0);
        let neg_one = vdupq_n_f32(-1.0);
        let half_pi = vdupq_n_f32(FRAC_PI_2);
        let tv_n = vminq_f32(vmaxq_f32(tv_now, neg_one), one);
        let tv_s = vminq_f32(vmaxq_f32(tv_soon, neg_one), one);
        let tp_now = vsubq_f32(half_pi, fast_math::neon::acos_neon(tv_n));

        // 2nd-order Taylor for `asin(tv_s) - asin(tv_n)` avoids a second `acos_neon` in >95% of chunks.
        let dv = vsubq_f32(tv_s, tv_n);
        let om_v2 = vfmsq_f32(one, tv_n, tv_n);
        let can_taylor = vmaxvq_u32(vcgeq_f32(
            vabsq_f32(dv),
            vmulq_f32(vdupq_n_f32(0.06), om_v2),
        )) == 0;
        let d_tp = if can_taylor {
            let inv_sqrt_om = vdivq_f32(one, vsqrtq_f32(om_v2));
            let inv_om = vmulq_f32(inv_sqrt_om, inv_sqrt_om);
            let corr = vfmaq_f32(
                one,
                vmulq_f32(vdupq_n_f32(0.5), vmulq_f32(tv_n, dv)),
                inv_om,
            );
            vmulq_f32(vmulq_f32(dv, inv_sqrt_om), corr)
        } else {
            let tp_soon = vsubq_f32(half_pi, fast_math::neon::acos_neon(tv_s));
            vsubq_f32(tp_soon, tp_now)
        };

        let size = vmulq_f32(
            vdupq_n_f32(0.408),
            vfmsq_f32(one, vdupq_n_f32(1.965), inv_r),
        );
        let closing = vfmaq_f32(
            vdupq_n_f32(0.97),
            vdupq_n_f32(0.42),
            vfmsq_f32(one, vdupq_n_f32(INNER_EDGE), inv_r),
        );
        let neg_closing = vnegq_f32(closing);
        let exp_now = fast_math::neon::exp_neon(vmulq_f32(neg_closing, tp_now));
        let d_arg = vmulq_f32(neg_closing, d_tp);
        let exp_soon = if vmaxvq_u32(vcgeq_f32(vabsq_f32(d_arg), vdupq_n_f32(0.25))) == 0 {
            let p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), d_arg, vdupq_n_f32(1.0 / 24.0));
            let p = vfmaq_f32(vdupq_n_f32(0.5), d_arg, p);
            let p = vfmaq_f32(one, d_arg, p);
            vmulq_f32(exp_now, vfmaq_f32(one, d_arg, p))
        } else {
            fast_math::neon::exp_neon(vmulq_f32(neg_closing, vaddq_f32(tp_now, d_tp)))
        };
        let shadow = vdupq_n_f32(SHADOW);
        (
            vfmaq_f32(shadow, size, exp_now),
            vfmaq_f32(shadow, size, exp_soon),
        )
    }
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
    let d2 = dx * dx + dy * dy;
    if d2 <= 4.0 {
        1.0
    } else {
        fast_math::exp((2.0 - d2.sqrt()) * INV_ARRIVAL_FADE)
    }
}

/// Where a particle appears once its light has bent around the hole.
pub fn place(particle: &Particle, space: Space, camera: Camera) -> (f32, f32) {
    if is_star(particle) {
        return (particle.x, particle.y);
    }
    let radius = radius(particle, space);
    let (sin_tilt, cos_tilt) = camera.tilt.sin_cos();
    let (sin, cos) = orbit(particle, space, camera);

    let (across, up) = (cos, sin * cos_tilt);
    let length = across.hypot(up).max(1e-3);
    let towards_viewer = -sin * sin_tilt;
    let distance = if scatter(particle) < LOOPED {
        -looped_distance(radius, towards_viewer)
    } else {
        bent_distance(radius, towards_viewer)
    } * camera.horizon
        / length;

    let (sin_roll, cos_roll) = camera.roll.sin_cos();
    let (x, y) = (across * distance, -up * distance);
    (
        space.width / 2.0 + x * cos_roll - y * sin_roll,
        space.height / 2.0 + x * sin_roll + y * cos_roll,
    )
}

/// How brightly a particle glows. Sound falls in from the rim, brightening the disk as it goes.
pub fn light(particle: &Particle, space: Space, camera: Camera, history: &History) -> f32 {
    if is_star(particle) {
        let from_centre = (particle.x - space.width / 2.0).hypot(particle.y - space.height / 2.0);
        let hidden = from_centre < SHADOW * camera.horizon;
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
    let (_, cos) = orbit(particle, space, camera);
    let orbital_speed = (0.5 / radius).sqrt();
    let approaching = 1.0 / (1.0 + orbital_speed * camera.tilt.sin() * cos);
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

/// Sine and cosine of a particle's angle around the disk.
fn orbit(particle: &Particle, space: Space, camera: Camera) -> (f32, f32) {
    let fallen = fallen(particle, space);
    let orbit_radius = fallen.map_or_else(|| radius(particle, space), |_| INNER_EDGE);
    let turn = INNER_SPEED / (INNER_EDGE * camera.horizon) * (INNER_EDGE / orbit_radius).powf(1.5);
    let spiral = fallen.map_or(0.0, |fallen| 1.5 * fallen * fallen);
    let (sin, cos) = (particle.phase + turn * space.time + spiral).sin_cos();
    // Particles race through the arches, which would leave them faint, so slow them down there.
    let sin = sin / camera.tilt.cos().sqrt();
    let length = sin.hypot(cos);
    (sin / length, cos / length)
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
    fn the_orbiting_camera_reaches_every_angle_and_repeats_after_two_days() {
        const REPEAT_MINS: u32 = 47 * 61;
        let at = |mins: u32| {
            Camera::orbiting(Space {
                clock: f64::from(mins) * 60.0,
                ..Space::default()
            })
        };
        let mut seen = std::collections::HashSet::new();
        for mins in 0..REPEAT_MINS {
            let Camera { tilt, roll, .. } = at(mins);
            let (tilt, roll) = (tilt.to_degrees(), roll.to_degrees());
            assert!(tilt.abs() <= STEEPEST_TILT_DEGREES + 1e-3);
            seen.insert(((tilt / 30.0).floor() as i32, (roll / 30.0) as i32));
        }
        assert_eq!(seen.len(), 6 * 12);

        for mins in [0, 13, 500] {
            let (first, again) = (at(mins), at(mins + REPEAT_MINS));
            assert!((first.tilt - again.tilt).abs() < 1e-3);
            assert!((first.roll - again.roll).abs() < 1e-3);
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

        let spaces = [
            Space {
                width: 400.0,
                height: 240.0,
                time: 23.7,
                clock: 0.0,
            },
            Space {
                width: 400.0,
                height: 240.0,
                time: 61.2,
                clock: 700.0,
            },
            Space {
                width: 72.0,
                height: 200.0,
                time: 108.4,
                clock: 1_800_000_000.0,
            },
        ];

        let views = spaces.iter().flat_map(|&space| {
            [Camera::resting, Camera::orbiting].map(|view| (space, view(space)))
        });
        for (space, camera) in views {
            let frame = BlackHoleFrame::new(space, camera);
            let mut stars = 0usize;
            let mut falling = 0usize;
            let mut looped = 0usize;
            let mut disk = 0usize;
            let mut max_v_err = 0.0f32;
            let mut max_s_err = 0.0f32;

            for _ in 0..500 {
                let batch = [
                    Particle::spawn(space),
                    Particle::spawn(space),
                    Particle::spawn(space),
                    Particle::spawn(space),
                ];
                let (vx4, vy4, sh4) = frame.evaluate_x4(&batch, &history);

                for (lane, particle) in batch.iter().enumerate() {
                    let sc = scatter(particle);
                    if sc > 1.0 - STARS {
                        stars += 1;
                    } else if (LOOPED..LOOPED + FALLING).contains(&sc) {
                        falling += 1;
                    } else if sc < LOOPED {
                        looped += 1;
                    } else {
                        disk += 1;
                    }

                    let (vx, vy, shimmer) = frame.evaluate(particle, &history);

                    let now = place(particle, space, camera);
                    let soon = place(
                        particle,
                        Space {
                            time: space.time + LOOK_AHEAD_SECS,
                            ..space
                        },
                        camera,
                    );
                    let rvx_raw = (soon.0 - now.0) / LOOK_AHEAD_SECS + (now.0 - particle.x) * 4.0;
                    let rvy_raw = (soon.1 - now.1) / LOOK_AHEAD_SECS + (now.1 - particle.y) * 4.0;
                    let pace = (TOP_SPEED / rvx_raw.hypot(rvy_raw).max(0.01)).min(1.0);
                    let (rvx, rvy) = (rvx_raw * pace, rvy_raw * pace);
                    let away = (now.0 - particle.x).hypot(now.1 - particle.y);
                    let r_arrival = (-(away - 2.0).max(0.0) / 1.2).exp();
                    let r_shimmer = light(particle, space, camera, &history) * r_arrival;

                    let v_scale = rvx.abs().max(rvy.abs()).max(1.0);
                    max_v_err = max_v_err
                        .max((vx - rvx).abs() / v_scale)
                        .max((vy - rvy).abs() / v_scale)
                        .max((vx4[lane] - rvx).abs() / v_scale)
                        .max((vy4[lane] - rvy).abs() / v_scale);
                    max_s_err = max_s_err
                        .max((shimmer - r_shimmer).abs())
                        .max((sh4[lane] - r_shimmer).abs());
                }
            }

            assert!(stars > 50 && falling > 150 && looped > 350 && disk > 800);
            // Finite difference `(soon - now) / 0.03` amplifies ~1-ULP coordinate/angle rounding
            // at large `time` (~108s) by 33.3x (~1e-3 dots/s relative velocity).
            assert!(max_v_err < 2e-3, "black_hole v_err={max_v_err}");
            assert!(max_s_err < 2e-5, "black_hole s_err={max_s_err}");
        }
    }
}
