use std::f32::consts::TAU;

use crate::{
    fast_math,
    field::{Particle, Space},
    history::History,
};

const RISE_SPEED: f32 = 11.0;
const RETURN_SPEED: f32 = 30.0;
const TIP: f32 = 0.9;
const STICK_SHARE: f32 = 0.05;
const TOP_SPEED: f32 = 35.0;
const LOOK_AHEAD_SECS: f32 = 0.03;
const INV_LOOK_AHEAD: f32 = 1.0 / LOOK_AHEAD_SECS;
const INV_ARRIVAL_FADE: f32 = 1.0 / 1.2;
const INV_TAU: f32 = 1.0 / TAU;

/// Frame-precomputed incense evaluator fusing `glide(place)` and `light * arrival(place)`.
pub struct IncenseFrame {
    tip_x: f32,
    tip_y: f32,
    stick_len: f32,
    inv_height: f32,
    inv_tip_y: f32,
    climb_secs: f32,
    cycle_secs: f32,
    time_phase_now: f32,
    time_phase_soon: f32,
    k_rolls: [f32; 3],
    rise_now: [f32; 3],
    rise_soon: [f32; 3],
    delta_rise: [f32; 3],
    c_sway_x: f32,
    c_big: f32,
    c_small: f32,
    c_sheet_x: f32,
}

impl IncenseFrame {
    pub fn new(space: Space) -> Self {
        let tip_x = space.width * 0.5;
        let tip_y = space.height * TIP;
        let size = space.width.min(space.height * 0.6);
        let climb_secs = tip_y / RISE_SPEED;
        let cycle_secs = climb_secs + space.height / RETURN_SPEED;
        let time_now = space.time;
        let time_soon = space.time + LOOK_AHEAD_SECS;
        let k_rolls = if size > 0.0 {
            [TAU / (2.3 * size), TAU / (0.83 * size), TAU / (0.47 * size)]
        } else {
            [0.0; 3]
        };

        let rise_now = [
            RISE_SPEED * 0.7 * time_now,
            RISE_SPEED * 0.85 * time_now,
            RISE_SPEED * 0.9 * time_now,
        ];
        let rise_soon = [
            RISE_SPEED * 0.7 * time_soon,
            RISE_SPEED * 0.85 * time_soon,
            RISE_SPEED * 0.9 * time_soon,
        ];
        Self {
            tip_x,
            tip_y,
            stick_len: space.height - tip_y,
            inv_height: if space.height > 0.0 {
                1.0 / space.height
            } else {
                0.0
            },
            inv_tip_y: if tip_y > 0.0 { 1.0 / tip_y } else { 0.0 },
            climb_secs,
            cycle_secs,
            time_phase_now: if cycle_secs > 0.0 {
                time_now / cycle_secs
            } else {
                0.0
            },
            time_phase_soon: if cycle_secs > 0.0 {
                time_soon / cycle_secs
            } else {
                0.0
            },
            k_rolls,
            rise_now,
            rise_soon,
            delta_rise: [
                rise_soon[0] - rise_now[0],
                rise_soon[1] - rise_now[1],
                rise_soon[2] - rise_now[2],
            ],
            c_sway_x: 0.13 * size,
            c_big: 0.19 * size,
            c_small: 0.095 * size,
            c_sheet_x: 0.16 * size,
        }
    }

    /// Evaluates fused `(vx, vy, shimmer)` for one particle.
    #[inline(always)]
    pub fn evaluate(&self, particle: &Particle, history: &History) -> (f32, f32, f32) {
        let share = (particle.depth * 61.0).fract();
        if share < STICK_SHARE {
            let down = share / STICK_SHARE;
            let now = (self.tip_x, self.tip_y + down * self.stick_len);
            let vx = (now.0 - particle.x) * 4.0;
            let vy = (now.1 - particle.y) * 4.0;
            let speed = (vx * vx + vy * vy).sqrt().max(0.01);
            let pace = (TOP_SPEED / speed).min(1.0);
            let light = if down < 0.12 { 1.0 } else { 0.22 };
            return (vx * pace, vy * pace, light * arrival_fast(particle, now));
        }

        let base_phase = particle.phase * INV_TAU;
        let secs_now = (base_phase + self.time_phase_now).fract() * self.cycle_secs;
        let secs_soon = (base_phase + self.time_phase_soon).fract() * self.cycle_secs;

        if secs_now >= self.climb_secs {
            let now = (self.tip_x, self.tip_y);
            let soon = if secs_soon < self.climb_secs {
                let sheet = wisp(particle);
                self.plume(secs_soon * RISE_SPEED, sheet, &self.rise_soon)
            } else {
                now
            };
            let (vx, vy) = glide_vel(particle, now, soon);
            return (vx, vy, 0.0);
        }

        let climbed_now = secs_now * RISE_SPEED;
        let sheet = wisp(particle);
        let (now, soon) = if secs_soon < self.climb_secs {
            self.plume_pair(climbed_now, secs_soon * RISE_SPEED, sheet)
        } else {
            (
                self.plume(climbed_now, sheet, &self.rise_now),
                (self.tip_x, self.tip_y),
            )
        };
        let (vx, vy) = glide_vel(particle, now, soon);

        let heard = history.level_averaged(secs_now, 6, 3, particle.depth);
        let thinning = (1.0 - climbed_now * self.inv_tip_y).max(0.0);
        let light = fast_math::pow_0_55(thinning) * (0.55 + 0.45 * heard);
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

            let zero = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let tip_x = vdupq_n_f32(self.tip_x);
            let tip_y = vdupq_n_f32(self.tip_y);

            let d61 = vmulq_f32(depth, vdupq_n_f32(61.0));
            let share = vsubq_f32(d61, vrndmq_f32(d61));
            let is_stick = vcltq_f32(share, vdupq_n_f32(STICK_SHARE));
            let not_stick = vmvnq_u32(is_stick);

            let base_phase = vmulq_f32(phase, vdupq_n_f32(INV_TAU));
            let p_now = vaddq_f32(base_phase, vdupq_n_f32(self.time_phase_now));
            let p_soon = vaddq_f32(base_phase, vdupq_n_f32(self.time_phase_soon));
            let cycle_v = vdupq_n_f32(self.cycle_secs);
            let secs_now = vmulq_f32(vsubq_f32(p_now, vrndmq_f32(p_now)), cycle_v);
            let secs_soon = vmulq_f32(vsubq_f32(p_soon, vrndmq_f32(p_soon)), cycle_v);

            let climb_v = vdupq_n_f32(self.climb_secs);
            let in_plume_now = vandq_u32(not_stick, vcltq_f32(secs_now, climb_v));
            let in_plume_soon = vandq_u32(not_stick, vcltq_f32(secs_soon, climb_v));
            let rise_v = vdupq_n_f32(RISE_SPEED);
            let climbed_now = vmulq_f32(secs_now, rise_v);
            let climbed_soon = vmulq_f32(secs_soon, rise_v);

            let mut now_x = tip_x;
            let mut now_y = vbslq_f32(in_plume_now, vsubq_f32(tip_y, climbed_now), tip_y);
            let mut soon_x = tip_x;
            let mut soon_y = vbslq_f32(in_plume_soon, vsubq_f32(tip_y, climbed_soon), tip_y);

            // Compute unrest for `now` and `soon` in 4-wide NEON.
            let inv_h = vdupq_n_f32(self.inv_height);
            let inv_06 = vdupq_n_f32(1.0 / 0.6);
            let c012 = vdupq_n_f32(0.12);
            let neg_012 = vdupq_n_f32(-0.12);
            let u_n_raw = vminq_f32(
                vmaxq_f32(
                    vmulq_f32(vfmaq_f32(neg_012, climbed_now, inv_h), inv_06),
                    zero,
                ),
                one,
            );
            let u_s_raw = vminq_f32(
                vmaxq_f32(
                    vmulq_f32(vfmaq_f32(neg_012, climbed_soon, inv_h), inv_06),
                    zero,
                ),
                one,
            );
            let three = vdupq_n_f32(3.0);
            let two = vdupq_n_f32(2.0);
            let unrest_n = vbslq_f32(
                in_plume_now,
                vmulq_f32(vmulq_f32(u_n_raw, u_n_raw), vfmsq_f32(three, two, u_n_raw)),
                zero,
            );
            let unrest_s = vbslq_f32(
                in_plume_soon,
                vmulq_f32(vmulq_f32(u_s_raw, u_s_raw), vfmsq_f32(three, two, u_s_raw)),
                zero,
            );

            let has_curl_n = vcgtq_f32(unrest_n, zero);
            let has_curl_s = vcgtq_f32(unrest_s, zero);
            if vmaxvq_u32(vorrq_u32(has_curl_n, has_curl_s)) != 0 {
                // wisp(particle) in 4-wide NEON.
                let across = vmulq_f32(depth, vdupq_n_f32(7.0));
                let fl = vrndmq_f32(across);
                let fr = vsubq_f32(across, fl);
                let half = vdupq_n_f32(0.5);
                let sheet = vsubq_f32(
                    vmulq_f32(
                        vfmaq_f32(vaddq_f32(fl, half), vsubq_f32(fr, half), vdupq_n_f32(0.35)),
                        vdupq_n_f32(1.0 / 7.0),
                    ),
                    half,
                );
                let su_n = vmulq_f32(sheet, unrest_n);
                let su_s = vmulq_f32(sheet, unrest_s);
                let d_su = vsubq_f32(su_s, su_n);

                // Check whether we can use small-angle `soon` (always true when both in plume
                // and `climbed_soon >= climbed_now`, i.e., no cycle wrap between t and t+0.03).
                let both_plume = vandq_u32(in_plume_now, in_plume_soon);
                let no_wrap = vcgeq_f32(secs_soon, secs_now);
                let can_small = vandq_u32(both_plume, no_wrap);
                // All curl_s lanes covered by small-angle delta if `has_curl_s` subset of `can_small`.
                let all_small = vmaxvq_u32(vandq_u32(has_curl_s, vmvnq_u32(can_small))) == 0
                    && (RISE_SPEED * 0.3 * LOOK_AHEAD_SECS * self.k_rolls[2]).abs() < 0.2;
                let d_climbed = vsubq_f32(climbed_soon, climbed_now);

                let folds = [0.8_f32, 2.0, 3.4];
                let mut sn = [zero; 3];
                let mut cn = [zero; 3];
                let mut ss = [zero; 3];
                let mut cs = [zero; 3];

                for j in 0..3 {
                    let arg_n = vfmaq_f32(
                        vmulq_f32(
                            vsubq_f32(climbed_now, vdupq_n_f32(self.rise_now[j])),
                            vdupq_n_f32(self.k_rolls[j]),
                        ),
                        su_n,
                        vdupq_n_f32(folds[j]),
                    );
                    let (s0, c0) = fast_math::neon::sin_cos_neon(arg_n);
                    sn[j] = s0;
                    cn[j] = c0;
                    if all_small {
                        let da = vfmaq_f32(
                            vmulq_f32(
                                vsubq_f32(d_climbed, vdupq_n_f32(self.delta_rise[j])),
                                vdupq_n_f32(self.k_rolls[j]),
                            ),
                            d_su,
                            vdupq_n_f32(folds[j]),
                        );
                        let da2 = vmulq_f32(da, da);
                        let sin_d = vmulq_f32(
                            da,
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
                        ss[j] = vfmaq_f32(vmulq_f32(s0, cos_d), c0, sin_d);
                        cs[j] = vfmsq_f32(vmulq_f32(c0, cos_d), s0, sin_d);
                    } else {
                        let arg_s = vfmaq_f32(
                            vmulq_f32(
                                vsubq_f32(climbed_soon, vdupq_n_f32(self.rise_soon[j])),
                                vdupq_n_f32(self.k_rolls[j]),
                            ),
                            su_s,
                            vdupq_n_f32(folds[j]),
                        );
                        let (s1, c1) = fast_math::neon::sin_cos_neon(arg_s);
                        ss[j] = s1;
                        cs[j] = c1;
                    }
                }

                let c_sway = vdupq_n_f32(self.c_sway_x);
                let c_big = vdupq_n_f32(self.c_big);
                let c_small = vdupq_n_f32(self.c_small);
                let c_sheet = vdupq_n_f32(self.c_sheet_x);

                let big_n = vmulq_f32(c_big, unrest_n);
                let small_n = vmulq_f32(c_small, vmulq_f32(unrest_n, unrest_n));
                let px_n = vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(
                            vfmaq_f32(tip_x, vmulq_f32(c_sway, unrest_n), sn[0]),
                            big_n,
                            sn[1],
                        ),
                        small_n,
                        sn[2],
                    ),
                    c_sheet,
                    su_n,
                );
                let py_n = vfmaq_f32(vfmaq_f32(now_y, big_n, cn[1]), small_n, cn[2]);
                now_x = vbslq_f32(has_curl_n, px_n, now_x);
                now_y = vbslq_f32(has_curl_n, py_n, now_y);

                let big_s = vmulq_f32(c_big, unrest_s);
                let small_s = vmulq_f32(c_small, vmulq_f32(unrest_s, unrest_s));
                let px_s = vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(
                            vfmaq_f32(tip_x, vmulq_f32(c_sway, unrest_s), ss[0]),
                            big_s,
                            ss[1],
                        ),
                        small_s,
                        ss[2],
                    ),
                    c_sheet,
                    su_s,
                );
                let py_s = vfmaq_f32(vfmaq_f32(soon_y, big_s, cs[1]), small_s, cs[2]);
                soon_x = vbslq_f32(has_curl_s, px_s, soon_x);
                soon_y = vbslq_f32(has_curl_s, py_s, soon_y);
            }

            // Override stick positions (`now == soon`).
            let any_stick = vmaxvq_u32(is_stick) != 0;
            let mut down_v = zero;
            if any_stick {
                down_v = vmulq_f32(share, vdupq_n_f32(1.0 / STICK_SHARE));
                let stick_y = vfmaq_f32(tip_y, down_v, vdupq_n_f32(self.stick_len));
                now_x = vbslq_f32(is_stick, tip_x, now_x);
                now_y = vbslq_f32(is_stick, stick_y, now_y);
                soon_x = vbslq_f32(is_stick, tip_x, soon_x);
                soon_y = vbslq_f32(is_stick, stick_y, soon_y);
            }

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
            let vx = vmulq_f32(raw_vx, pace);
            let vy = vmulq_f32(raw_vy, pace);

            // Arrival fade.
            let away_sq = vfmaq_f32(vmulq_f32(dx_now, dx_now), dy_now, dy_now);
            let far_mask = vcgtq_f32(away_sq, four);
            let arrival = if vmaxvq_u32(far_mask) != 0 {
                let away = vsqrtq_f32(away_sq);
                let arg = vmulq_f32(vsubq_f32(two, away), vdupq_n_f32(INV_ARRIVAL_FADE));
                vbslq_f32(far_mask, fast_math::neon::exp_neon(arg), one)
            } else {
                one
            };

            // Plume light (pre-averaged History lookup + NEON pow_0_55).
            let mut light = zero;
            if vmaxvq_u32(in_plume_now) != 0 {
                let mut secs_arr = [0.0f32; 4];
                let mut plume_mask = [0u32; 4];
                vst1q_f32(secs_arr.as_mut_ptr(), secs_now);
                vst1q_u32(plume_mask.as_mut_ptr(), in_plume_now);
                let heard_arr = history.level_avg3_x4(secs_arr, depth_arr, plume_mask);
                let heard = vld1q_f32(heard_arr.as_ptr());
                let thinning = vmaxq_f32(
                    vfmsq_f32(one, climbed_now, vdupq_n_f32(self.inv_tip_y)),
                    zero,
                );
                let plume_light = vmulq_f32(
                    fast_math::neon::pow_0_55_neon(thinning),
                    vfmaq_f32(vdupq_n_f32(0.55), vdupq_n_f32(0.45), heard),
                );
                light = vbslq_f32(in_plume_now, plume_light, light);
            }

            if any_stick {
                let stick_light = vbslq_f32(vcltq_f32(down_v, c012), one, vdupq_n_f32(0.22));
                light = vbslq_f32(is_stick, stick_light, light);
            }

            let shimmer = vmulq_f32(light, arrival);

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
    fn plume_pair(
        &self,
        climbed_now: f32,
        climbed_soon: f32,
        sheet: f32,
    ) -> ((f32, f32), (f32, f32)) {
        let unrest_n = smoothstep((climbed_now * self.inv_height - 0.12) * (1.0 / 0.6));
        let unrest_s = smoothstep((climbed_soon * self.inv_height - 0.12) * (1.0 / 0.6));
        if unrest_n == 0.0 && unrest_s == 0.0 {
            return (
                (self.tip_x, self.tip_y - climbed_now),
                (self.tip_x, self.tip_y - climbed_soon),
            );
        }
        if unrest_n == 0.0
            || climbed_soon < climbed_now
            || (RISE_SPEED * 0.3 * LOOK_AHEAD_SECS * self.k_rolls[2]).abs() >= 0.2
        {
            return (
                self.plume(climbed_now, sheet, &self.rise_now),
                self.plume(climbed_soon, sheet, &self.rise_soon),
            );
        }
        let su_n = sheet * unrest_n;
        let su_s = sheet * unrest_s;
        let d_su = su_s - su_n;
        let d_climbed = climbed_soon - climbed_now;
        let args = [
            (climbed_now - self.rise_now[0]) * self.k_rolls[0] + su_n * 0.8,
            (climbed_now - self.rise_now[1]) * self.k_rolls[1] + su_n * 2.0,
            (climbed_now - self.rise_now[2]) * self.k_rolls[2] + su_n * 3.4,
            0.0,
        ];
        let (sn, cn) = fast_math::sin_cos_x4(args);
        let big_n = self.c_big * unrest_n;
        let small_n = self.c_small * unrest_n * unrest_n;
        let now = (
            self.tip_x
                + self.c_sway_x * unrest_n * sn[0]
                + big_n * sn[1]
                + small_n * sn[2]
                + self.c_sheet_x * su_n,
            self.tip_y - climbed_now + big_n * cn[1] + small_n * cn[2],
        );

        let da0 = (d_climbed - self.delta_rise[0]) * self.k_rolls[0] + d_su * 0.8;
        let da1 = (d_climbed - self.delta_rise[1]) * self.k_rolls[1] + d_su * 2.0;
        let da2 = (d_climbed - self.delta_rise[2]) * self.k_rolls[2] + d_su * 3.4;
        let (ss0, _) = rotate_small(sn[0], cn[0], da0);
        let (ss1, cs1) = rotate_small(sn[1], cn[1], da1);
        let (ss2, cs2) = rotate_small(sn[2], cn[2], da2);
        let big_s = self.c_big * unrest_s;
        let small_s = self.c_small * unrest_s * unrest_s;
        let soon = (
            self.tip_x
                + self.c_sway_x * unrest_s * ss0
                + big_s * ss1
                + small_s * ss2
                + self.c_sheet_x * su_s,
            self.tip_y - climbed_soon + big_s * cs1 + small_s * cs2,
        );
        (now, soon)
    }

    #[inline(always)]
    fn plume(&self, climbed: f32, sheet: f32, rise: &[f32; 3]) -> (f32, f32) {
        let unrest = smoothstep((climbed * self.inv_height - 0.12) * (1.0 / 0.6));
        if unrest == 0.0 {
            return (self.tip_x, self.tip_y - climbed);
        }
        let su = sheet * unrest;
        let args = [
            (climbed - rise[0]) * self.k_rolls[0] + su * 0.8,
            (climbed - rise[1]) * self.k_rolls[1] + su * 2.0,
            (climbed - rise[2]) * self.k_rolls[2] + su * 3.4,
            0.0,
        ];
        let (sin_v, cos_v) = fast_math::sin_cos_x4(args);
        let big = self.c_big * unrest;
        let small = self.c_small * unrest * unrest;
        (
            self.tip_x
                + self.c_sway_x * unrest * sin_v[0]
                + big * sin_v[1]
                + small * sin_v[2]
                + self.c_sheet_x * su,
            self.tip_y - climbed + big * cos_v[1] + small * cos_v[2],
        )
    }
}

#[inline(always)]
fn rotate_small(s0: f32, c0: f32, da: f32) -> (f32, f32) {
    let da2 = da * da;
    let sin_d = da * (1.0 + da2 * (-1.0 / 6.0 + da2 * (1.0 / 120.0)));
    let cos_d = 1.0 + da2 * (-0.5 + da2 * (1.0 / 24.0));
    (s0 * cos_d + c0 * sin_d, c0 * cos_d - s0 * sin_d)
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
            clock: 0.0,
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

    #[test]
    fn frame_evaluate_matches_reference_across_roles_and_aspects() {
        use crate::sound::Sound;

        fastrand::seed(99);
        let mut history = History::default();
        for i in 0..300 {
            history.record(1.0 / 30.0, Sound::idle(i as f32 * 0.1).levels);
        }

        let spaces = [
            Space {
                width: 400.0,
                height: 240.0,
                time: 42.3,
                clock: 0.0,
            },
            Space {
                width: 72.0,
                height: 200.0,
                time: 121.6,
                clock: 0.0,
            },
        ];

        for &space in &spaces {
            let frame = IncenseFrame::new(space);
            let mut stick = 0usize;
            let mut returning = 0usize;
            let mut thread = 0usize;
            let mut curls = 0usize;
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
                    if down_the_stick(particle).is_some() {
                        stick += 1;
                    } else if let Some(c) = climbed(particle, space) {
                        if c / space.height <= 0.12 {
                            thread += 1;
                        } else {
                            curls += 1;
                        }
                    } else {
                        returning += 1;
                    }

                    let (vx, vy, shimmer) = frame.evaluate(particle, &history);

                    let now = place(particle, space);
                    let soon = place(
                        particle,
                        Space {
                            time: space.time + LOOK_AHEAD_SECS,
                            ..space
                        },
                    );
                    let rvx_raw = (soon.0 - now.0) / LOOK_AHEAD_SECS + (now.0 - particle.x) * 4.0;
                    let rvy_raw = (soon.1 - now.1) / LOOK_AHEAD_SECS + (now.1 - particle.y) * 4.0;
                    let pace = (TOP_SPEED / rvx_raw.hypot(rvy_raw).max(0.01)).min(1.0);
                    let (rvx, rvy) = (rvx_raw * pace, rvy_raw * pace);
                    let away = (now.0 - particle.x).hypot(now.1 - particle.y);
                    let r_arrival = (-(away - 2.0).max(0.0) / 1.2).exp();
                    let r_shimmer = light(particle, space, &history) * r_arrival;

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

            assert!(stick > 50 && returning > 200 && thread > 100 && curls > 1000);
            // Finite difference `(soon - now) / 0.03` amplifies ~1-ULP coordinate/angle rounding
            // at large `time` (~120s) by 33.3x (~5e-4 dots/s relative velocity).
            assert!(max_v_err < 1e-3, "incense v_err={max_v_err}");
            assert!(max_s_err < 1e-5, "incense s_err={max_s_err}");
        }
    }
}
