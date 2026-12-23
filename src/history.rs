use crate::sound::Levels;

const TICK_SECS: f32 = 0.05;
const INV_TICK_SECS: f32 = 20.0;
const MEMORY_TICKS: usize = 900;
const RING_LEN: usize = 1024;
const RING_MASK: usize = RING_LEN - 1;

/// The last 45 seconds of sound, newest first.
pub struct History {
    ticks: Box<[Levels; RING_LEN]>,
    head: usize,
    len: usize,
    since_tick: f32,
}

impl Default for History {
    fn default() -> Self {
        let ticks = vec![Levels::default(); RING_LEN]
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        Self {
            ticks,
            head: 0,
            len: 0,
            since_tick: 0.0,
        }
    }
}

impl History {
    pub fn record(&mut self, dt: f32, levels: Levels) {
        self.since_tick += dt;
        while self.since_tick >= TICK_SECS {
            self.since_tick -= TICK_SECS;
            self.head = self.head.wrapping_sub(1) & RING_MASK;
            self.ticks[self.head] = levels;
            if self.len < MEMORY_TICKS {
                self.len += 1;
            }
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
        let mut sum = 0.0;
        if raw_pos >= 0.0 {
            let base_tick = raw_pos as usize;
            if base_tick >= self.len {
                return 0.0;
            }
            let frac = raw_pos.fract();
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
        } else {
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
        }
        sum / count as f32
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
        let mut history = History::default();
        // Record past ring wrap (> 1024 ticks) with non-zero since_tick remainder.
        for i in 0..1150 {
            history.record(1.0 / 30.0, Sound::idle(i as f32 * 0.07).levels);
        }
        for &base_age in &[0.0, 0.01, 0.03, 0.05, 0.5, 3.7, 12.4, 44.5, 45.0, 50.0] {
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
                        "base_age={base_age} pitch={pitch} step={step_ticks} count={count}: got={got} expected={expected}"
                    );
                }
            }
        }
    }
}
