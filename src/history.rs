use std::collections::VecDeque;

use crate::sound::Levels;

const TICK_SECS: f32 = 0.05;
const MEMORY_TICKS: usize = 900;

/// The last 45 seconds of sound, newest first.
#[derive(Default)]
pub struct History {
    ticks: VecDeque<Levels>,
    since_tick: f32,
}

impl History {
    pub fn record(&mut self, dt: f32, levels: Levels) {
        self.since_tick += dt;
        while self.since_tick >= TICK_SECS {
            self.since_tick -= TICK_SECS;
            self.ticks.push_front(levels);
        }
        self.ticks.truncate(MEMORY_TICKS);
    }

    /// How loud `pitch` was `age` seconds ago. Both blend between samples, so motion is smooth.
    pub fn level(&self, age: f32, pitch: f32) -> f32 {
        let position = ((age - self.since_tick) / TICK_SECS).max(0.0);
        let tick = position as usize;
        let level = |tick| self.ticks.get(tick).map_or(0.0, |levels| levels.at(pitch));
        let newer = level(tick);
        newer + (level(tick + 1) - newer) * position.fract()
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
}
