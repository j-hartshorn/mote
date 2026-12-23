use crate::sound::Levels;

const TICK_SECS: f32 = 0.05;
const INV_TICK_SECS: f32 = 20.0;
const MEMORY_TICKS: usize = 900;
const RING_LEN: usize = 1024;
const RING_MASK: usize = RING_LEN - 1;
const AVG4_SAFE_LIMIT: usize = MEMORY_TICKS - 19; // base_tick + 1 + 18 < MEMORY_TICKS
const AVG3_SAFE_LIMIT: usize = MEMORY_TICKS - 13; // base_tick + 1 + 12 < MEMORY_TICKS

fn alloc_ring() -> Box<[Levels; RING_LEN]> {
    vec![Levels::default(); RING_LEN]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

/// The last 45 seconds of sound, newest first.
pub struct History {
    ticks: Box<[Levels; RING_LEN]>,
    /// Pre-averaged 4-tap (`step=6, count=4`) levels for `BlackHole` (reduces 8 reads to 2).
    avg4: Box<[Levels; RING_LEN]>,
    /// Pre-averaged 3-tap (`step=6, count=3`) levels for `Incense` (reduces 6 reads to 2).
    avg3: Box<[Levels; RING_LEN]>,
    head: usize,
    len: usize,
    since_tick: f32,
}

impl Default for History {
    fn default() -> Self {
        Self {
            ticks: alloc_ring(),
            avg4: alloc_ring(),
            avg3: alloc_ring(),
            head: 0,
            len: 0,
            since_tick: 0.0,
        }
    }
}

impl History {
    pub fn record(&mut self, dt: f32, levels: Levels) {
        self.since_tick += dt;
        let zero = Levels::default();
        while self.since_tick >= TICK_SECS {
            self.since_tick -= TICK_SECS;
            self.head = self.head.wrapping_sub(1) & RING_MASK;
            self.ticks[self.head] = levels;
            if self.len < MEMORY_TICKS {
                self.len += 1;
            }
            let t0 = &self.ticks[self.head];
            let t6 = if 6 < self.len {
                &self.ticks[(self.head + 6) & RING_MASK]
            } else {
                &zero
            };
            let t12 = if 12 < self.len {
                &self.ticks[(self.head + 12) & RING_MASK]
            } else {
                &zero
            };
            let t18 = if 18 < self.len {
                &self.ticks[(self.head + 18) & RING_MASK]
            } else {
                &zero
            };
            self.avg3[self.head] = Levels::add3_scaled(t0, t6, t12, 1.0 / 3.0);
            self.avg4[self.head] = Levels::add_scaled(t0, t6, t12, t18, 0.25);
        }
    }

    #[inline(always)]
    fn tick_at(&self, tick: usize, band: usize, mix: f32) -> f32 {
        if tick < self.len {
            self.ticks[(self.head + tick) & RING_MASK].at_decoded(band, mix)
        } else {
            0.0
        }
    }

    /// How loud `pitch` was `age` seconds ago. Both blend between samples, so motion is smooth.
    #[inline(always)]
    pub fn level(&self, age: f32, pitch: f32) -> f32 {
        let position = ((age - self.since_tick) * INV_TICK_SECS).max(0.0);
        let tick = position as usize;
        if tick >= self.len {
            return 0.0;
        }
        let (band, mix) = Levels::band_mix(pitch);
        let newer = self.ticks[(self.head + tick) & RING_MASK].at_decoded(band, mix);
        let older = self.tick_at(tick + 1, band, mix);
        newer + (older - newer) * position.fract()
    }

    /// Average of `count` samples starting at `base_age`, spaced by `step_ticks` ticks,
    /// decoding `pitch` only once.
    #[inline(always)]
    pub fn level_averaged(
        &self,
        base_age: f32,
        step_ticks: usize,
        count: usize,
        pitch: f32,
    ) -> f32 {
        if count == 0 || self.len == 0 {
            return 0.0;
        }
        let raw_pos = (base_age - self.since_tick) * INV_TICK_SECS;
        let (band, mix) = Levels::band_mix(pitch);
        if raw_pos >= 0.0 {
            let base_tick = raw_pos as usize;
            if base_tick >= self.len {
                return 0.0;
            }
            let frac = raw_pos.fract();
            // O(1) pre-averaged ring fast paths for BlackHole (6, 4) and Incense (6, 3).
            if step_ticks == 6 && count == 4 && base_tick < AVG4_SAFE_LIMIT {
                let newer = self.avg4[(self.head + base_tick) & RING_MASK].at_decoded(band, mix);
                let older = if base_tick + 1 < self.len {
                    self.avg4[(self.head + base_tick + 1) & RING_MASK].at_decoded(band, mix)
                } else {
                    0.0
                };
                return newer + (older - newer) * frac;
            }
            if step_ticks == 6 && count == 3 && base_tick < AVG3_SAFE_LIMIT {
                let newer = self.avg3[(self.head + base_tick) & RING_MASK].at_decoded(band, mix);
                let older = if base_tick + 1 < self.len {
                    self.avg3[(self.head + base_tick + 1) & RING_MASK].at_decoded(band, mix)
                } else {
                    0.0
                };
                return newer + (older - newer) * frac;
            }
            let mut sum = 0.0;
            let mut tick = base_tick;
            for _ in 0..count {
                if tick >= self.len {
                    break;
                }
                let newer = self.ticks[(self.head + tick) & RING_MASK].at_decoded(band, mix);
                let older = self.tick_at(tick + 1, band, mix);
                sum += newer + (older - newer) * frac;
                tick += step_ticks;
            }
            sum / count as f32
        } else {
            let mut sum = 0.0;
            for i in 0..count {
                let pos = (raw_pos + (i * step_ticks) as f32).max(0.0);
                let tick = pos as usize;
                if tick >= self.len {
                    break;
                }
                let newer = self.ticks[(self.head + tick) & RING_MASK].at_decoded(band, mix);
                let older = self.tick_at(tick + 1, band, mix);
                sum += newer + (older - newer) * pos.fract();
            }
            sum / count as f32
        }
    }

    /// Specialized 4-lane batch lookup for `BlackHole` (`step_ticks = 6, count = 4`).
    #[inline(always)]
    pub(crate) fn level_avg4_x4(
        &self,
        ages: [f32; 4],
        pitches: [f32; 4],
        active_mask: [u32; 4],
    ) -> [f32; 4] {
        self.level_avg_ring_x4(
            &self.avg4,
            AVG4_SAFE_LIMIT,
            6,
            4,
            ages,
            pitches,
            active_mask,
        )
    }

    /// Specialized 4-lane batch lookup for `Incense` (`step_ticks = 6, count = 3`).
    #[inline(always)]
    pub(crate) fn level_avg3_x4(
        &self,
        ages: [f32; 4],
        pitches: [f32; 4],
        active_mask: [u32; 4],
    ) -> [f32; 4] {
        self.level_avg_ring_x4(
            &self.avg3,
            AVG3_SAFE_LIMIT,
            6,
            3,
            ages,
            pitches,
            active_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn level_avg_ring_x4(
        &self,
        ring: &[Levels; RING_LEN],
        safe_limit: usize,
        step_ticks: usize,
        count: usize,
        ages: [f32; 4],
        pitches: [f32; 4],
        active_mask: [u32; 4],
    ) -> [f32; 4] {
        let len = self.len;
        if len == 0 {
            return [0.0; 4];
        }
        let head = self.head;
        let since = self.since_tick;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON is baseline on aarch64; all ring indices are masked with RING_MASK.
            unsafe {
                let zero = vdupq_n_f32(0.0);
                let one = vdupq_n_f32(1.0);
                let raw_pos = vmulq_f32(
                    vsubq_f32(vld1q_f32(ages.as_ptr()), vdupq_n_f32(since)),
                    vdupq_n_f32(INV_TICK_SECS),
                );
                let active_v = vld1q_u32(active_mask.as_ptr());
                let max_fast_tick = len.saturating_sub(1).min(safe_limit);
                let in_fast = vandq_u32(
                    vcgeq_f32(raw_pos, zero),
                    vcltq_f32(raw_pos, vdupq_n_f32(max_fast_tick as f32)),
                );
                // Fast NEON path when all active lanes are inside the safe pre-averaged range.
                if vmaxvq_u32(vandq_u32(active_v, vmvnq_u32(in_fast))) == 0 {
                    let tick_v = vcvtq_u32_f32(raw_pos);
                    let frac_v = vsubq_f32(raw_pos, vcvtq_f32_u32(tick_v));
                    let p_clamped = vminq_f32(vmaxq_f32(vld1q_f32(pitches.as_ptr()), zero), one);
                    let pos_v = vmulq_f32(p_clamped, vdupq_n_f32(23.0));
                    let band_v = vminq_u32(vcvtq_u32_f32(pos_v), vdupq_n_u32(22));
                    let mix_v = vsubq_f32(pos_v, vcvtq_f32_u32(band_v));

                    let mut ticks = [0u32; 4];
                    let mut bands = [0u32; 4];
                    let mut mixes = [0.0f32; 4];
                    vst1q_u32(ticks.as_mut_ptr(), tick_v);
                    vst1q_u32(bands.as_mut_ptr(), band_v);
                    vst1q_f32(mixes.as_mut_ptr(), mix_v);

                    let mut newer_arr = [0.0f32; 4];
                    let mut older_arr = [0.0f32; 4];
                    for i in 0..4 {
                        if active_mask[i] != 0 {
                            let t = ticks[i] as usize;
                            let b = bands[i] as usize;
                            let m = mixes[i];
                            newer_arr[i] = ring[(head + t) & RING_MASK].at_decoded(b, m);
                            older_arr[i] = ring[(head + t + 1) & RING_MASK].at_decoded(b, m);
                        }
                    }
                    let newer = vld1q_f32(newer_arr.as_ptr());
                    let older = vld1q_f32(older_arr.as_ptr());
                    let res = vfmaq_f32(newer, vsubq_f32(older, newer), frac_v);
                    let mut out = [0.0f32; 4];
                    vst1q_f32(out.as_mut_ptr(), res);
                    return out;
                }
            }
        }
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            if active_mask[i] == 0 {
                continue;
            }
            let raw_pos = (ages[i] - since) * INV_TICK_SECS;
            if raw_pos >= 0.0 {
                let base_tick = raw_pos as usize;
                if base_tick < len && base_tick < safe_limit {
                    let (band, mix) = Levels::band_mix(pitches[i]);
                    let newer = ring[(head + base_tick) & RING_MASK].at_decoded(band, mix);
                    let older = if base_tick + 1 < len {
                        ring[(head + base_tick + 1) & RING_MASK].at_decoded(band, mix)
                    } else {
                        0.0
                    };
                    out[i] = newer + (older - newer) * raw_pos.fract();
                    continue;
                }
            }
            out[i] = self.level_averaged(ages[i], step_ticks, count, pitches[i]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::Sound;

    #[test]
    fn sound_ages_as_time_passes() {
        let mut history = History::default();
        let burst = Sound::idle(3.0).levels;
        history.record(TICK_SECS, burst);
        for _ in 0..40 {
            history.record(TICK_SECS, Levels::default());
        }
        assert!((history.level(2.0, 0.4) - burst.at(0.4)).abs() < 1e-3);
        assert_eq!(history.level(1.0, 0.4), 0.0);
        assert_eq!(history.level(3.0, 0.4), 0.0);
    }

    #[test]
    fn ring_buffer_truncates_at_memory_ticks() {
        let mut history = History::default();
        for i in 0..1500 {
            history.record(TICK_SECS, Sound::idle(i as f32 * 0.1).levels);
        }
        assert_eq!(history.len, MEMORY_TICKS);
        assert_eq!(history.level(45.5, 0.5), 0.0);
        assert!(history.level(0.5, 0.5) >= 0.0);
    }

    #[test]
    fn level_averaged_matches_looping_level() {
        for &record_steps in &[5usize, 15, 30, 1150] {
            let mut history = History::default();
            for i in 0..record_steps {
                history.record(1.0 / 30.0, Sound::idle(i as f32 * 0.07).levels);
            }
            for &base_age in &[
                0.0, 0.01, 0.03, 0.05, 0.2, 0.5, 3.7, 12.4, 43.9, 44.1, 44.5, 45.0, 50.0,
            ] {
                for &pitch in &[0.0, 0.17, 0.5, 0.83, 1.0] {
                    for &(step_ticks, count) in &[(6usize, 4usize), (6, 3), (1, 5)] {
                        let got = history.level_averaged(base_age, step_ticks, count, pitch);
                        let mut expected_sum = 0.0;
                        for i in 0..count {
                            let age = base_age + (i * step_ticks) as f32 * TICK_SECS;
                            expected_sum += history.level(age, pitch);
                        }
                        let expected = expected_sum / count as f32;
                        assert!(
                            (got - expected).abs() < 1e-6,
                            "steps={record_steps} base_age={base_age} pitch={pitch} step={step_ticks} count={count}: got={got} expected={expected}"
                        );
                    }
                }
            }
        }
    }
}
