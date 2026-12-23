use crate::sound::Levels;

const VOLUME_SECS: f32 = 4.0;
const LOUDEST_SECS: f32 = 60.0;
const EASE_SECS: f32 = 1.0;
const SILENCE: f32 = 1e-4;

/// How full the music sounds, from 0 to 1, compared with the last minute or so.
pub struct Swell {
    volume: f32,
    loudest: f32,
    level: f32,
}

impl Default for Swell {
    fn default() -> Self {
        Self {
            volume: 0.0,
            loudest: 0.0,
            level: 1.0,
        }
    }
}

impl Swell {
    /// Without any sound to follow, the level returns to full.
    pub fn follow(&mut self, dt: f32, loudness: Option<&Levels>) {
        let target = loudness.map_or(1.0, |loudness| {
            self.volume = ease(self.volume, loudness.total(), dt, VOLUME_SECS);
            self.loudest = ease(self.loudest, 0.0, dt, LOUDEST_SECS).max(self.volume);
            // Mastered music varies little in volume, so squaring makes the dips easier to see.
            (self.volume / self.loudest.max(SILENCE)).powi(2)
        });
        self.level = ease(self.level, target, dt, EASE_SECS);
    }

    pub fn level(&self) -> f32 {
        self.level
    }
}

fn ease(from: f32, to: f32, dt: f32, secs: f32) -> f32 {
    to + (from - to) * (-dt / secs).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::Sound;

    fn listen(swell: &mut Swell, volume: f32, secs: f32) -> f32 {
        let loudness = Sound::idle(40.0).loudness.scaled(volume);
        for _ in 0..(secs * 30.0) as usize {
            swell.follow(1.0 / 30.0, Some(&loudness));
        }
        swell.level()
    }

    #[test]
    fn a_quiet_passage_thins_out_slowly() {
        let mut swell = Swell::default();
        assert!(listen(&mut swell, 1.0, 30.0) > 0.95);
        assert!(listen(&mut swell, 0.2, 1.0) > 0.7);
        assert!(listen(&mut swell, 0.2, 15.0) < 0.35);
        assert!(listen(&mut swell, 1.0, 15.0) > 0.9);
    }

    #[test]
    fn a_quiet_song_is_as_full_as_a_loud_one() {
        let loud = listen(&mut Swell::default(), 1.0, 30.0);
        let quiet = listen(&mut Swell::default(), 0.02, 30.0);
        assert!((loud - quiet).abs() < 0.01);
    }

    #[test]
    fn silence_empties_and_switching_sound_off_refills() {
        let mut swell = Swell::default();
        listen(&mut swell, 1.0, 10.0);
        assert!(listen(&mut swell, 0.0, 30.0) < 0.01);
        for _ in 0..300 {
            swell.follow(1.0 / 30.0, None);
        }
        assert!(swell.level() > 0.99);
    }
}
