use std::{
    f32::consts::{LN_2, TAU},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

use anyhow::{Context, Result, ensure};
use cpal::{
    DeviceId, Stream,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};

const BANDS: usize = 24;
const BANDS_PER_OCTAVE: f32 = 3.0;

/// One value for each third of an octave.
#[derive(Clone, Copy, Default, Debug)]
pub struct Levels([f32; BANDS]);

impl Levels {
    /// Decodes a normalized pitch in `0..=1` into `(band_index, blend_mix)` once for reuse.
    #[inline(always)]
    pub fn band_mix(pitch: f32) -> (usize, f32) {
        let position = pitch.clamp(0.0, 1.0) * (BANDS - 1) as f32;
        let band = (position as usize).min(BANDS - 2);
        let mix = position - band as f32;
        (band, mix)
    }

    /// Reads the blended level using a pre-decoded `(band, mix)` from [`Self::band_mix`].
    #[inline(always)]
    pub fn at_decoded(&self, band: usize, mix: f32) -> f32 {
        let base = self.0[band];
        base + (self.0[band + 1] - base) * mix
    }

    #[inline(always)]
    pub(crate) fn add_scaled(a: &Self, b: &Self, c: &Self, d: &Self, scale: f32) -> Self {
        Self(std::array::from_fn(|i| {
            (a.0[i] + b.0[i] + c.0[i] + d.0[i]) * scale
        }))
    }

    #[inline(always)]
    pub(crate) fn add3_scaled(a: &Self, b: &Self, c: &Self, scale: f32) -> Self {
        Self(std::array::from_fn(|i| (a.0[i] + b.0[i] + c.0[i]) * scale))
    }

    /// Spreads the bands across 0 to 1, lowest first, blending between neighbours.
    #[inline(always)]
    pub fn at(&self, position: f32) -> f32 {
        let (band, mix) = Self::band_mix(position);
        self.at_decoded(band, mix)
    }

    pub fn total(&self) -> f32 {
        self.0.iter().map(|level| level * level).sum::<f32>().sqrt()
    }

    pub fn scaled(self, by: f32) -> Self {
        Self(self.0.map(|level| level * by))
    }

    fn idle(time: f32) -> Self {
        Self(std::array::from_fn(|band| {
            let band = band as f32;
            ((band * 0.37 + time * 0.5).sin() * (band * 0.16 - time * 0.31).cos()).powi(2)
        }))
    }
}

/// What can be heard right now.
#[derive(Clone, Copy, Default)]
pub struct Sound {
    /// Loudness from 0 to 1, each band relative to its own last few seconds.
    pub levels: Levels,
    /// Loudness on one scale, so bands can be compared with each other.
    pub loudness: Levels,
}

impl Sound {
    /// Something gentle to draw when there's nothing to listen to.
    pub fn idle(time: f32) -> Self {
        Self {
            levels: Levels::idle(time),
            loudness: Levels::idle(time * 0.15),
        }
    }
}

#[derive(Default)]
struct SharedLevels([AtomicU32; BANDS]);

impl SharedLevels {
    fn store(&self, levels: Levels) {
        for (shared, level) in self.0.iter().zip(levels.0) {
            shared.store(level.to_bits(), Ordering::Relaxed);
        }
    }

    fn load(&self) -> Levels {
        Levels(std::array::from_fn(|band| {
            f32::from_bits(self.0[band].load(Ordering::Relaxed))
        }))
    }
}

/// Listens to whatever the default output device is playing.
pub struct Listener {
    _stream: Stream,
    device: DeviceId,
    failed: Arc<AtomicBool>,
    levels: Arc<SharedLevels>,
    loudness: Arc<SharedLevels>,
}

impl Listener {
    pub fn open() -> Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .context("no output device")?;
        // cpal only taps the output of devices that have no input of their own.
        ensure!(
            !device.supports_input(),
            "output device is also a microphone, can't listen to it"
        );
        let config = device.default_output_config()?.config();
        let channels = usize::from(config.channels);
        let failed = Arc::new(AtomicBool::new(false));
        let levels: Arc<SharedLevels> = Arc::default();
        let loudness: Arc<SharedLevels> = Arc::default();

        let mut analyser = Analyser::new(config.sample_rate as f32);
        let stream = device.build_input_stream::<f32, _, _>(
            config,
            {
                let levels = levels.clone();
                let loudness = loudness.clone();
                move |samples, _| {
                    for frame in samples.chunks_exact(channels) {
                        analyser.push(frame.iter().sum::<f32>() / channels as f32);
                    }
                    levels.store(analyser.levels());
                    loudness.store(analyser.loudness());
                }
            },
            {
                let failed = failed.clone();
                move |_| failed.store(true, Ordering::Relaxed)
            },
            None,
        )?;
        stream.play()?;

        Ok(Self {
            _stream: stream,
            device: device.id()?,
            failed,
            levels,
            loudness,
        })
    }

    pub fn sound(&self) -> Sound {
        Sound {
            levels: self.levels.load(),
            loudness: self.loudness.load(),
        }
    }

    /// True once the stream has failed or the user has switched output device.
    pub fn is_stale(&self) -> bool {
        let current = cpal::default_host()
            .default_output_device()
            .and_then(|device| device.id().ok());
        self.failed.load(Ordering::Relaxed) || current.as_ref() != Some(&self.device)
    }
}

const LOWEST_BAND_HZ: f32 = 50.0;
const ATTACK_SECS: f32 = 0.35;
const RELEASE_SECS: f32 = 0.7;
const PEAK_SECS: f32 = 12.0;
const QUIETEST_PEAK: f32 = 0.0005;
const TILT_PER_OCTAVE: f32 = 0.4;

/// Splits sound into bands and follows each one's loudness, slowly enough to look calm.
struct Analyser {
    bands: [Band; BANDS],
    attack: f32,
    release: f32,
    peak_release: f32,
}

struct Band {
    filter: BandPass,
    envelope: f32,
    peak: f32,
}

impl Analyser {
    fn new(sample_rate: f32) -> Self {
        let rate = |secs: f32| 1.0 - (-1.0 / (secs * sample_rate)).exp();
        Self {
            bands: std::array::from_fn(|band| Band {
                filter: BandPass::new(centre_hz(band), sample_rate),
                envelope: 0.0,
                peak: QUIETEST_PEAK,
            }),
            attack: rate(ATTACK_SECS),
            release: rate(RELEASE_SECS),
            peak_release: rate(PEAK_SECS),
        }
    }

    fn push(&mut self, sample: f32) {
        for band in &mut self.bands {
            let loudness = band.filter.push(sample).abs();
            let rate = if loudness > band.envelope {
                self.attack
            } else {
                self.release
            };
            band.envelope += (loudness - band.envelope) * rate;
            band.peak += (QUIETEST_PEAK - band.peak) * self.peak_release;
            band.peak = band.peak.max(band.envelope);
        }
    }

    // Most music loses energy towards the treble, so higher bands are boosted to match.
    fn loudness(&self) -> Levels {
        Levels(std::array::from_fn(|band| {
            self.bands[band].envelope * (band as f32 / BANDS_PER_OCTAVE * TILT_PER_OCTAVE).exp2()
        }))
    }

    // Mastered music sits near its peak, so a steep power spreads the levels out.
    fn levels(&self) -> Levels {
        Levels(std::array::from_fn(|band| {
            let Band { envelope, peak, .. } = self.bands[band];
            (envelope / peak).powi(5)
        }))
    }
}

fn centre_hz(band: usize) -> f32 {
    LOWEST_BAND_HZ * (band as f32 / BANDS_PER_OCTAVE).exp2()
}

/// A biquad one band wide, from the Audio EQ Cookbook.
struct BandPass {
    gain: f32,
    feedback: [f32; 2],
    state: [f32; 2],
}

impl BandPass {
    fn new(centre_hz: f32, sample_rate: f32) -> Self {
        let (sin, cos) = (TAU * centre_hz / sample_rate).sin_cos();
        let alpha = sin * (LN_2 / (2.0 * BANDS_PER_OCTAVE)).sinh();
        let scale = 1.0 / (1.0 + alpha);
        Self {
            gain: alpha * scale,
            feedback: [-2.0 * cos * scale, (1.0 - alpha) * scale],
            state: [0.0; 2],
        }
    }

    fn push(&mut self, sample: f32) -> f32 {
        let output = self.gain * sample + self.state[0];
        self.state[0] = self.state[1] - self.feedback[0] * output;
        self.state[1] = -self.gain * sample - self.feedback[1] * output;
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RATE: f32 = 48_000.0;

    fn play(analyser: &mut Analyser, tones: &[(f32, f32)], secs: f32) -> Levels {
        for i in 0..(secs * SAMPLE_RATE) as usize {
            let time = i as f32 / SAMPLE_RATE;
            let sample = tones
                .iter()
                .map(|(hz, volume)| volume * (TAU * hz * time).sin())
                .sum();
            analyser.push(sample);
        }
        analyser.levels()
    }

    #[test]
    fn each_band_hears_its_own_pitch_best() {
        for band in 0..BANDS {
            let mut analyser = Analyser::new(SAMPLE_RATE);
            play(&mut analyser, &[(centre_hz(band), 0.5)], 1.0);
            let loudest = (0..BANDS)
                .max_by(|&a, &b| {
                    analyser.bands[a]
                        .envelope
                        .total_cmp(&analyser.bands[b].envelope)
                })
                .unwrap();
            assert_eq!(loudest, band);
        }
    }

    #[test]
    fn a_band_can_fade_while_another_holds() {
        let mut analyser = Analyser::new(SAMPLE_RATE);
        play(
            &mut analyser,
            &[(centre_hz(4), 0.3), (centre_hz(18), 0.3)],
            2.0,
        );
        let levels = play(&mut analyser, &[(centre_hz(18), 0.3)], 1.0).0;
        assert!(levels[4] < 0.1 && levels[18] > 0.7, "{levels:?}");
    }

    #[test]
    fn quiet_music_reads_as_strongly_as_loud_music() {
        let loud = play(
            &mut Analyser::new(SAMPLE_RATE),
            &[(centre_hz(10), 0.8)],
            2.0,
        );
        let quiet = play(
            &mut Analyser::new(SAMPLE_RATE),
            &[(centre_hz(10), 0.05)],
            2.0,
        );
        assert!((loud.0[10] - quiet.0[10]).abs() < 0.05);
    }

    #[test]
    fn silence_settles_to_nothing() {
        let mut analyser = Analyser::new(SAMPLE_RATE);
        play(&mut analyser, &[(centre_hz(10), 0.5)], 2.0);
        let silent = play(&mut analyser, &[], 5.0);
        assert!(silent.0.iter().all(|&level| level < 0.01), "{silent:?}");
    }

    #[test]
    fn positions_blend_between_bands() {
        let mut levels = Levels::default();
        levels.0[0] = 1.0;
        levels.0[BANDS - 1] = 0.5;
        let half_a_band = 0.5 / (BANDS - 1) as f32;
        assert_eq!(levels.at(0.0), 1.0);
        assert!((levels.at(half_a_band) - 0.5).abs() < 1e-5);
        assert_eq!(levels.at(1.0), 0.5);
    }
}
