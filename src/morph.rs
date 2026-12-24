use std::f32::consts::{PI, SQRT_2, TAU};
use std::mem::MaybeUninit;

use crate::{fast_math, field::Space, sound::Levels};

const WAVES: usize = 16;
const MAX_HARMONIC: usize = 32;
const HARMONIC_MASK: usize = MAX_HARMONIC - 1;
const ROSETTE_FINE_SEGS: usize = 64;
const ROSETTE_COARSE_SEGS: usize = 256;
const ROSETTE_LUT_SEGS: usize = ROSETTE_FINE_SEGS + ROSETTE_COARSE_SEGS;
const MORPH_SECS: f32 = 6.0;
// Primes share no common beat, so the waves never line up the same way twice in a sitting.
const PERIOD_SECS: [f32; WAVES] = [
    79.0, 73.0, 71.0, 67.0, 61.0, 59.0, 53.0, 47.0, 43.0, 41.0, 37.0, 31.0, 29.0, 23.0, 19.0, 17.0,
];
// Sand needs time to gather before the figure moves on. Must be whole, so turns wrap cleanly.
const PLATE_SLOWDOWN: f32 = 3.0;
const SILENCE: f32 = 1e-3;
const AVERAGE_STRENGTH: f32 = 0.25;
const GOLDEN_ANGLE: f32 = 2.399_963;

/// Vector fields built from waves, one for each pitch, that never stop evolving.
///
/// Sound sets how strong each wave is and how fast it turns. Strengths always add up to the same
/// energy, so sound bends the paths without changing the pace.
pub struct Morph {
    strengths: [f32; WAVES],
    turns: [f32; WAVES],
}

impl Default for Morph {
    fn default() -> Self {
        Self {
            strengths: [AVERAGE_STRENGTH; WAVES],
            turns: std::array::from_fn(|wave| (wave as f32 * 0.618).fract()),
        }
    }
}

impl Morph {
    /// Moves every wave on, and leans towards the current balance of pitches.
    pub fn follow(&mut self, dt: f32, loudness: &Levels) {
        let heard = std::array::from_fn(|wave| loudness.at(wave as f32 / (WAVES - 1) as f32));
        if magnitude(&heard) > SILENCE {
            let heard = normalised(heard);
            let rate = 1.0 - (-dt / MORPH_SECS).exp();
            self.strengths = normalised(std::array::from_fn(|wave| {
                self.strengths[wave] + (heard[wave] - self.strengths[wave]) * rate
            }));
        }
        for (wave, turn) in self.turns.iter_mut().enumerate() {
            let pace = 0.4 + 0.6 * self.strengths[wave] / AVERAGE_STRENGTH;
            *turn = (*turn + dt * pace / PERIOD_SECS[wave]) % PLATE_SLOWDOWN;
        }
    }

    /// Swirls: broad for low pitches, small for high ones. Roughly unit speed.
    pub fn eddies(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        self.shear_waves(x, y, space, |wave, wavelength| {
            let (down, across) = (wave as f32 * GOLDEN_ANGLE).sin_cos();
            (
                (across * space.width / wavelength).round(),
                (down * space.height / wavelength).round(),
            )
        })
    }

    /// Bends in a downward stream: long for low pitches, tight for high ones. Roughly unit speed.
    pub fn meander(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        self.shear_waves(x, y, space, |wave, wavelength| {
            (
                (wave % 3) as f32 - 1.0,
                (space.height / wavelength).round().max(1.0),
            )
        })
    }

    // Each wave pushes along its own crests and repeats exactly across the canvas, so
    // particles never clump.
    fn shear_waves(
        &self,
        x: f32,
        y: f32,
        space: Space,
        repeats: impl Fn(usize, f32) -> (f32, f32),
    ) -> (f32, f32) {
        let mut flow = (0.0, 0.0);
        for (wave, strength) in self.strengths.iter().enumerate() {
            let (across, down) = match repeats(wave, wavelength(wave, 200.0, 26.0)) {
                (0.0, 0.0) => (0.0, 1.0),
                repeats => repeats,
            };
            let (kx, ky) = (across / space.width, down / space.height);
            let length = kx.hypot(ky);
            let drift = self.drift(wave);
            let push = SQRT_2 * strength * ((x * kx + y * ky + drift) * TAU).cos() / length;
            flow.0 += ky * push;
            flow.1 -= kx * push;
        }
        flow
    }

    // Neighbouring waves turn in opposite directions, so the field as a whole goes nowhere.
    fn drift(&self, wave: usize) -> f32 {
        if wave.is_multiple_of(2) {
            self.turns[wave]
        } else {
            -self.turns[wave]
        }
    }

    /// Sand on a vibrating plate: the way to the nearest line that stays still.
    pub fn to_still_line(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        let (height, slope) = self.plate(x, y, space);
        downhill(height, slope)
    }

    /// Sand on round plates, as many as fit, settling into rosettes with six-fold symmetry.
    pub fn to_still_rosette(&self, x: f32, y: f32, space: Space) -> (f32, f32) {
        let from_middle = |position: f32, length: f32, across: f32| {
            let plate = length / (length / across).round().max(1.0);
            (position % plate) - plate / 2.0
        };
        let across = space.width.min(space.height);
        let (x, y) = (
            from_middle(x, space.width, across),
            from_middle(y, space.height, across),
        );
        let distance = x.hypot(y).max(0.5);
        let angle = y.atan2(x);
        let (mut height, mut outward, mut around) = (0.0, 0.0, 0.0);
        for (wave, strength) in self.strengths.iter().enumerate() {
            let strength = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            let k = TAU / wavelength(wave, across, across * 0.3);
            let (sin_out, cos_out) = (k * distance + wave as f32).sin_cos();
            let folds = (wave % 3 * 6) as f32;
            let (sin_around, cos_around) = (folds * angle).sin_cos();
            // Waves with many folds can't reach the middle of a round plate.
            let reach = (k * distance / folds.max(0.1)).powi(2);
            let (calm, calm_slope) = (
                reach / (1.0 + reach),
                2.0 * reach / distance / (1.0 + reach).powi(2),
            );
            height += strength * cos_out * calm * cos_around;
            outward += strength * cos_around * (cos_out * calm_slope - k * sin_out * calm);
            around -= strength * folds * sin_around * cos_out * calm / distance;
        }
        let (out_x, out_y) = (x / distance, y / distance);
        downhill(
            height,
            (
                outward * out_x - around * out_y,
                outward * out_y + around * out_x,
            ),
        )
    }

    /// A point on the curve drawn by four swinging pendulums, from -1 to 1 on each axis.
    pub fn pendulums(&self, along: f32) -> (f32, f32) {
        let swing = |wave: usize, beats: f32| {
            (along * beats + self.turns[wave] * TAU / PLATE_SLOWDOWN).sin()
        };
        (
            0.7 * swing(4, 1.0) + 0.3 * swing(7, 3.0),
            0.7 * swing(9, 2.0) + 0.3 * swing(12, 1.0),
        )
    }

    /// Precomputes frame-invariant data for [`Self::to_still_line`] (`Chladni`).
    pub fn plate_frame(&self, space: Space) -> MorphPlateFrame {
        let inv_w_tau = if space.width > 0.0 {
            TAU / space.width
        } else {
            0.0
        };
        let inv_h_tau = if space.height > 0.0 {
            TAU / space.height
        } else {
            0.0
        };
        let mut max_m = 0usize;
        let mut max_n = 0usize;
        let mut all_in_table = true;
        let mut waves = [PlateWave::default(); WAVES];

        for (wave, &strength) in self.strengths.iter().enumerate() {
            let wl = wavelength(wave, 170.0, 36.0);
            let (down, across) = ((wave as f32 * 0.618).fract() * PI / 2.0).sin_cos();
            let m_f = (across * space.width / wl).round();
            let n_f = (down * space.height / wl).round();
            let kx = (2.0 * m_f) * PI / space.width;
            let ky = (2.0 * n_f) * PI / space.height;
            let amp = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            let m = m_f.max(0.0) as usize;
            let n = n_f.max(0.0) as usize;
            if m < MAX_HARMONIC {
                max_m = max_m.max(m);
            } else {
                all_in_table = false;
            }
            if n < MAX_HARMONIC {
                max_n = max_n.max(n);
            } else {
                all_in_table = false;
            }
            waves[wave] = PlateWave {
                amp,
                amp_kx: amp * kx,
                amp_ky: amp * ky,
                kx,
                ky,
                m: m as u32,
                n: n as u32,
            };
        }

        MorphPlateFrame {
            inv_w_tau,
            inv_h_tau,
            max_m,
            max_n,
            all_in_table,
            waves,
        }
    }

    /// Precomputes frame-invariant data for [`Self::eddies`] (`Eddies`).
    pub fn eddies_frame(&self, space: Space) -> MorphShearFrame {
        self.shear_frame(space, |wave, wl| {
            let (down, across) = (wave as f32 * GOLDEN_ANGLE).sin_cos();
            (
                (across * space.width / wl).round(),
                (down * space.height / wl).round(),
            )
        })
    }

    /// Precomputes frame-invariant data for [`Self::meander`] (`River`).
    pub fn meander_frame(&self, space: Space) -> MorphShearFrame {
        self.shear_frame(space, |wave, wl| {
            (
                (wave % 3) as f32 - 1.0,
                (space.height / wl).round().max(1.0),
            )
        })
    }

    fn shear_frame(
        &self,
        space: Space,
        repeats: impl Fn(usize, f32) -> (f32, f32),
    ) -> MorphShearFrame {
        let inv_w_tau = if space.width > 0.0 {
            TAU / space.width
        } else {
            0.0
        };
        let inv_h_tau = if space.height > 0.0 {
            TAU / space.height
        } else {
            0.0
        };
        let mut max_m = 0usize;
        let mut max_n = 0usize;
        let mut all_in_table = true;
        let mut waves = [ShearWave::default(); WAVES];

        for (wave, &strength) in self.strengths.iter().enumerate() {
            let (across, down) = match repeats(wave, wavelength(wave, 200.0, 26.0)) {
                (0.0, 0.0) => (0.0, 1.0),
                repeats => repeats,
            };
            let (kx, ky) = (across / space.width, down / space.height);
            let length = kx.hypot(ky);
            let scale = SQRT_2 * strength / length;
            let drift_tau = self.drift(wave) * TAU;
            let (s_phi, c_phi) = drift_tau.sin_cos();
            let sign_m = if across < 0.0 { -1.0 } else { 1.0 };
            let sign_n = if down < 0.0 { -1.0 } else { 1.0 };
            let m = across.abs() as usize;
            let n = down.abs() as usize;
            if m < MAX_HARMONIC {
                max_m = max_m.max(m);
            } else {
                all_in_table = false;
            }
            if n < MAX_HARMONIC {
                max_n = max_n.max(n);
            } else {
                all_in_table = false;
            }
            waves[wave] = ShearWave {
                scale_x: ky * scale,
                scale_y: -kx * scale,
                w_cc: c_phi,
                w_ss: -(sign_m * sign_n) * c_phi,
                w_sc: -sign_m * s_phi,
                w_cs: -sign_n * s_phi,
                kx_tau: kx * TAU,
                ky_tau: ky * TAU,
                drift_tau,
                m: m as u32,
                n: n as u32,
            };
        }

        MorphShearFrame {
            inv_w_tau,
            inv_h_tau,
            max_m,
            max_n,
            all_in_table,
            waves,
        }
    }

    /// Precomputes a 1D `sqrt(d)`-indexed cubic Hermite radial LUT for [`Self::to_still_rosette`].
    pub fn rosette_frame(&self, space: Space) -> MorphRosetteFrame {
        let across = space.width.min(space.height);
        let plate_x = space.width / (space.width / across).round().max(1.0);
        let plate_y = space.height / (space.height / across).round().max(1.0);
        let half_plate_x = plate_x * 0.5;
        let half_plate_y = plate_y * 0.5;

        let mut amp = [0.0f64; WAVES];
        let mut k = [0.0f64; WAVES];
        let mut reach_scale = [0.0f64; WAVES];

        for (wave, &strength) in self.strengths.iter().enumerate() {
            let a = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            let kw = TAU / wavelength(wave, across, across * 0.3);
            let folds = (wave % 3 * 6) as f32;
            let r_ratio = kw / folds.max(0.1);
            amp[wave] = f64::from(a);
            k[wave] = f64::from(kw);
            reach_scale[wave] = f64::from(r_ratio) * f64::from(r_ratio);
        }

        // Two uniform-d bands (fine near center where `calm` bends sharply, coarse outside),
        // built via exact f64 complex rotation (only 32 sin_cos total instead of 6,160!).
        let d_max = (half_plate_x * half_plate_x + half_plate_y * half_plate_y)
            .sqrt()
            .max(1.0)
            + 0.25;
        let d_split = (0.5 + 0.06 * across).min(d_max - 0.5).max(1.0);
        let step0 = (f64::from(d_split) - 0.5) / ROSETTE_FINE_SEGS as f64;
        let step1 = (f64::from(d_max) - f64::from(d_split)).max(0.5) / ROSETTE_COARSE_SEGS as f64;

        let mut lut = [RosetteSeg::default(); ROSETTE_LUT_SEGS];
        fill_rosette_band(
            0.5,
            step0,
            ROSETTE_FINE_SEGS,
            &amp,
            &k,
            &reach_scale,
            &mut lut[..ROSETTE_FINE_SEGS],
        );
        fill_rosette_band(
            f64::from(d_split),
            step1,
            ROSETTE_COARSE_SEGS,
            &amp,
            &k,
            &reach_scale,
            &mut lut[ROSETTE_FINE_SEGS..],
        );

        MorphRosetteFrame {
            plate_x,
            plate_y,
            half_plate_x,
            half_plate_y,
            inv_plate_x: if plate_x > 0.0 { 1.0 / plate_x } else { 0.0 },
            inv_plate_y: if plate_y > 0.0 { 1.0 / plate_y } else { 0.0 },
            d_split,
            inv_step0: (1.0 / step0) as f32,
            inv_step1: (1.0 / step1) as f32,
            lut,
        }
    }

    /// Precomputes frame-invariant data for [`Self::pendulums`] (`Harmonograph`).
    pub fn pendulum_frame(&self) -> MorphPendulumFrame {
        let factor = TAU / PLATE_SLOWDOWN;
        let p0 = self.turns[4] * factor;
        let p1 = self.turns[7] * factor;
        let p2 = self.turns[9] * factor;
        let p3 = self.turns[12] * factor;
        let (s0, c0) = p0.sin_cos();
        let (s1, c1) = p1.sin_cos();
        let (s2, c2) = p2.sin_cos();
        let (s3, c3) = p3.sin_cos();
        MorphPendulumFrame {
            phase: [p0, p1, p2, p3],
            x1_sin: 0.7 * c0,
            x1_cos: 0.7 * s0,
            x3_sin: 0.3 * c1,
            x3_cos: 0.3 * s1,
            y2_sin: 0.7 * c2,
            y2_cos: 0.7 * s2,
            y1_sin: 0.3 * c3,
            y1_cos: 0.3 * s3,
        }
    }

    // Even numbers of half waves keep the figure symmetrical.
    fn plate(&self, x: f32, y: f32, space: Space) -> (f32, (f32, f32)) {
        let (mut height, mut slope) = (0.0, (0.0, 0.0));
        for (wave, strength) in self.strengths.iter().enumerate() {
            let wavelength = wavelength(wave, 170.0, 36.0);
            let (down, across) = ((wave as f32 * 0.618).fract() * PI / 2.0).sin_cos();
            let across = 2.0 * (across * space.width / wavelength).round();
            let down = 2.0 * (down * space.height / wavelength).round();
            let (kx, ky) = (across * PI / space.width, down * PI / space.height);
            let ((sin_x, cos_x), (sin_y, cos_y)) = ((x * kx).sin_cos(), (y * ky).sin_cos());
            let strength = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            height += strength * cos_x * cos_y;
            slope.0 -= strength * kx * sin_x * cos_y;
            slope.1 -= strength * ky * cos_x * sin_y;
        }
        (height, slope)
    }
}

#[derive(Clone, Copy, Default)]
struct PlateWave {
    amp: f32,
    amp_kx: f32,
    amp_ky: f32,
    kx: f32,
    ky: f32,
    m: u32,
    n: u32,
}

/// Frame-precomputed Chladni plate evaluator using harmonic rotation recurrence.
pub struct MorphPlateFrame {
    inv_w_tau: f32,
    inv_h_tau: f32,
    max_m: usize,
    max_n: usize,
    all_in_table: bool,
    waves: [PlateWave; WAVES],
}

impl MorphPlateFrame {
    #[inline(always)]
    pub fn to_still_line(&self, x: f32, y: f32) -> (f32, f32) {
        let mut cos_x = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];
        let mut sin_x = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];
        let mut cos_y = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];
        let mut sin_y = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];

        fill_harmonics_uninit(x * self.inv_w_tau, self.max_m, &mut sin_x, &mut cos_x);
        fill_harmonics_uninit(y * self.inv_h_tau, self.max_n, &mut sin_y, &mut cos_y);

        let (mut height, mut slope_x, mut slope_y) = (0.0f32, 0.0f32, 0.0f32);
        if self.all_in_table {
            for w in &self.waves {
                let m = (w.m as usize) & HARMONIC_MASK;
                let n = (w.n as usize) & HARMONIC_MASK;
                // SAFETY: `all_in_table` guarantees `m <= self.max_m < MAX_HARMONIC` and
                // `n <= self.max_n < MAX_HARMONIC`, which `fill_harmonics_uninit` initialized.
                let (cx, sx, cy, sy) = unsafe {
                    (
                        cos_x.get_unchecked(m).assume_init(),
                        sin_x.get_unchecked(m).assume_init(),
                        cos_y.get_unchecked(n).assume_init(),
                        sin_y.get_unchecked(n).assume_init(),
                    )
                };
                height += w.amp * cx * cy;
                slope_x -= w.amp_kx * sx * cy;
                slope_y -= w.amp_ky * cx * sy;
            }
        } else {
            for w in &self.waves {
                let m = w.m as usize;
                let n = w.n as usize;
                let (sx, cx) = if m <= self.max_m && m < MAX_HARMONIC {
                    // SAFETY: `m <= self.max_m < MAX_HARMONIC` was initialized above.
                    unsafe {
                        (
                            sin_x.get_unchecked(m).assume_init(),
                            cos_x.get_unchecked(m).assume_init(),
                        )
                    }
                } else {
                    fast_math::sin_cos(x * w.kx)
                };
                let (sy, cy) = if n <= self.max_n && n < MAX_HARMONIC {
                    // SAFETY: `n <= self.max_n < MAX_HARMONIC` was initialized above.
                    unsafe {
                        (
                            sin_y.get_unchecked(n).assume_init(),
                            cos_y.get_unchecked(n).assume_init(),
                        )
                    }
                } else {
                    fast_math::sin_cos(y * w.ky)
                };
                height += w.amp * cx * cy;
                slope_x -= w.amp_kx * sx * cy;
                slope_y -= w.amp_ky * cx * sy;
            }
        }
        downhill(height, (slope_x, slope_y))
    }

    /// Four-wide SIMD Chladni plate evaluator.
    #[inline(always)]
    pub fn to_still_line_x4(&self, x: [f32; 4], y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        #[cfg(target_arch = "aarch64")]
        if self.all_in_table {
            // SAFETY: NEON is baseline on aarch64 and `all_in_table` guarantees all wave
            // harmonic indices are within `0..=max_m` / `0..=max_n` < `MAX_HARMONIC`.
            return unsafe { self.to_still_line_x4_neon(x, y) };
        }
        let r0 = self.to_still_line(x[0], y[0]);
        let r1 = self.to_still_line(x[1], y[1]);
        let r2 = self.to_still_line(x[2], y[2]);
        let r3 = self.to_still_line(x[3], y[3]);
        ([r0.0, r1.0, r2.0, r3.0], [r0.1, r1.1, r2.1, r3.1])
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn to_still_line_x4_neon(&self, x: [f32; 4], y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        use std::arch::aarch64::*;
        unsafe {
            let mut cos_x = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];
            let mut sin_x = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];
            let mut cos_y = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];
            let mut sin_y = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];

            let vx = vld1q_f32(x.as_ptr());
            let vy = vld1q_f32(y.as_ptr());
            fill_harmonics_neon(
                vmulq_f32(vx, vdupq_n_f32(self.inv_w_tau)),
                self.max_m,
                &mut sin_x,
                &mut cos_x,
            );
            fill_harmonics_neon(
                vmulq_f32(vy, vdupq_n_f32(self.inv_h_tau)),
                self.max_n,
                &mut sin_y,
                &mut cos_y,
            );

            let mut height = vdupq_n_f32(0.0);
            let mut slope_x = vdupq_n_f32(0.0);
            let mut slope_y = vdupq_n_f32(0.0);

            for w in &self.waves {
                let m = (w.m as usize) & HARMONIC_MASK;
                let n = (w.n as usize) & HARMONIC_MASK;
                let cx = cos_x.get_unchecked(m).assume_init();
                let sx = sin_x.get_unchecked(m).assume_init();
                let cy = cos_y.get_unchecked(n).assume_init();
                let sy = sin_y.get_unchecked(n).assume_init();
                height = vfmaq_f32(height, vdupq_n_f32(w.amp), vmulq_f32(cx, cy));
                slope_x = vfmsq_f32(slope_x, vdupq_n_f32(w.amp_kx), vmulq_f32(sx, cy));
                slope_y = vfmsq_f32(slope_y, vdupq_n_f32(w.amp_ky), vmulq_f32(cx, sy));
            }

            let steep = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(2e-4), slope_x, slope_x),
                slope_y,
                slope_y,
            );
            let neg_h_over_steep = vdivq_f32(vnegq_f32(height), steep);
            let dx = vmulq_f32(neg_h_over_steep, slope_x);
            let dy = vmulq_f32(neg_h_over_steep, slope_y);
            let mut out_x = [0.0f32; 4];
            let mut out_y = [0.0f32; 4];
            vst1q_f32(out_x.as_mut_ptr(), dx);
            vst1q_f32(out_y.as_mut_ptr(), dy);
            (out_x, out_y)
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ShearWave {
    scale_x: f32,
    scale_y: f32,
    w_cc: f32,
    w_ss: f32,
    w_sc: f32,
    w_cs: f32,
    kx_tau: f32,
    ky_tau: f32,
    drift_tau: f32,
    m: u32,
    n: u32,
}

/// Frame-precomputed shear-wave evaluator for `Eddies` and `River`.
pub struct MorphShearFrame {
    inv_w_tau: f32,
    inv_h_tau: f32,
    max_m: usize,
    max_n: usize,
    all_in_table: bool,
    waves: [ShearWave; WAVES],
}

impl MorphShearFrame {
    #[inline(always)]
    pub fn eval(&self, x: f32, y: f32) -> (f32, f32) {
        let mut cos_x = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];
        let mut sin_x = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];
        let mut cos_y = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];
        let mut sin_y = [MaybeUninit::<f32>::uninit(); MAX_HARMONIC];

        fill_harmonics_uninit(x * self.inv_w_tau, self.max_m, &mut sin_x, &mut cos_x);
        fill_harmonics_uninit(y * self.inv_h_tau, self.max_n, &mut sin_y, &mut cos_y);

        let (mut fx, mut fy) = (0.0f32, 0.0f32);
        if self.all_in_table {
            for w in &self.waves {
                let m = (w.m as usize) & HARMONIC_MASK;
                let n = (w.n as usize) & HARMONIC_MASK;
                // SAFETY: `all_in_table` guarantees `m <= self.max_m` and `n <= self.max_n`.
                let (cx, sx, cy, sy) = unsafe {
                    (
                        cos_x.get_unchecked(m).assume_init(),
                        sin_x.get_unchecked(m).assume_init(),
                        cos_y.get_unchecked(n).assume_init(),
                        sin_y.get_unchecked(n).assume_init(),
                    )
                };
                let wave_val = (w.w_cc * cx + w.w_sc * sx) * cy + (w.w_cs * cx + w.w_ss * sx) * sy;
                fx += w.scale_x * wave_val;
                fy += w.scale_y * wave_val;
            }
        } else {
            for w in &self.waves {
                let m = w.m as usize;
                let n = w.n as usize;
                let wave_val =
                    if m <= self.max_m && m < MAX_HARMONIC && n <= self.max_n && n < MAX_HARMONIC {
                        // SAFETY: `m <= self.max_m` and `n <= self.max_n` were initialized above.
                        let (cx, sx, cy, sy) = unsafe {
                            (
                                cos_x.get_unchecked(m).assume_init(),
                                sin_x.get_unchecked(m).assume_init(),
                                cos_y.get_unchecked(n).assume_init(),
                                sin_y.get_unchecked(n).assume_init(),
                            )
                        };
                        (w.w_cc * cx + w.w_sc * sx) * cy + (w.w_cs * cx + w.w_ss * sx) * sy
                    } else {
                        fast_math::sin_cos(x * w.kx_tau + y * w.ky_tau + w.drift_tau).1
                    };
                fx += w.scale_x * wave_val;
                fy += w.scale_y * wave_val;
            }
        }
        (fx, fy)
    }

    /// Four-wide SIMD shear-wave evaluator (`Eddies` and `River`).
    #[inline(always)]
    pub fn eval_x4(&self, x: [f32; 4], y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        #[cfg(target_arch = "aarch64")]
        if self.all_in_table {
            // SAFETY: NEON is baseline on aarch64 and `all_in_table` guarantees bounds.
            return unsafe { self.eval_x4_neon(x, y) };
        }
        let r0 = self.eval(x[0], y[0]);
        let r1 = self.eval(x[1], y[1]);
        let r2 = self.eval(x[2], y[2]);
        let r3 = self.eval(x[3], y[3]);
        ([r0.0, r1.0, r2.0, r3.0], [r0.1, r1.1, r2.1, r3.1])
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn eval_x4_neon(&self, x: [f32; 4], y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        use std::arch::aarch64::*;
        unsafe {
            let mut cos_x = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];
            let mut sin_x = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];
            let mut cos_y = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];
            let mut sin_y = [MaybeUninit::<float32x4_t>::uninit(); MAX_HARMONIC];

            let vx = vld1q_f32(x.as_ptr());
            let vy = vld1q_f32(y.as_ptr());
            fill_harmonics_neon(
                vmulq_f32(vx, vdupq_n_f32(self.inv_w_tau)),
                self.max_m,
                &mut sin_x,
                &mut cos_x,
            );
            fill_harmonics_neon(
                vmulq_f32(vy, vdupq_n_f32(self.inv_h_tau)),
                self.max_n,
                &mut sin_y,
                &mut cos_y,
            );

            let mut fx = vdupq_n_f32(0.0);
            let mut fy = vdupq_n_f32(0.0);

            for w in &self.waves {
                let m = (w.m as usize) & HARMONIC_MASK;
                let n = (w.n as usize) & HARMONIC_MASK;
                let cx = cos_x.get_unchecked(m).assume_init();
                let sx = sin_x.get_unchecked(m).assume_init();
                let cy = cos_y.get_unchecked(n).assume_init();
                let sy = sin_y.get_unchecked(n).assume_init();
                let tc = vfmaq_f32(vmulq_f32(vdupq_n_f32(w.w_cc), cx), vdupq_n_f32(w.w_sc), sx);
                let ts = vfmaq_f32(vmulq_f32(vdupq_n_f32(w.w_cs), cx), vdupq_n_f32(w.w_ss), sx);
                let wave_val = vfmaq_f32(vmulq_f32(tc, cy), ts, sy);
                fx = vfmaq_f32(fx, vdupq_n_f32(w.scale_x), wave_val);
                fy = vfmaq_f32(fy, vdupq_n_f32(w.scale_y), wave_val);
            }

            let mut out_x = [0.0f32; 4];
            let mut out_y = [0.0f32; 4];
            vst1q_f32(out_x.as_mut_ptr(), fx);
            vst1q_f32(out_y.as_mut_ptr(), fy);
            (out_x, out_y)
        }
    }
}

/// One 64-byte cache-line-aligned cubic Hermite radial segment across fold groups `0, 1, 2`.
#[repr(align(64))]
#[derive(Clone, Copy, Default)]
struct RosetteSeg {
    h0: [f32; 4],
    m0: [f32; 4],
    b: [f32; 4],
    a: [f32; 4],
}

/// Frame-precomputed rosette evaluator (`Mandala`) using a 2-band uniform-`d` cubic Hermite LUT
/// and 4 complex multiplies for `folds ∈ {0, 6, 12}` (zero per-particle trig!).
pub struct MorphRosetteFrame {
    plate_x: f32,
    plate_y: f32,
    half_plate_x: f32,
    half_plate_y: f32,
    inv_plate_x: f32,
    inv_plate_y: f32,
    d_split: f32,
    inv_step0: f32,
    inv_step1: f32,
    lut: [RosetteSeg; ROSETTE_LUT_SEGS],
}

impl MorphRosetteFrame {
    #[inline(always)]
    pub fn to_still_rosette(&self, x: f32, y: f32) -> (f32, f32) {
        let lx = fast_rem(x, self.plate_x, self.inv_plate_x) - self.half_plate_x;
        let ly = fast_rem(y, self.plate_y, self.inv_plate_y) - self.half_plate_y;

        let raw_d = (lx * lx + ly * ly).sqrt();
        let (distance, inv_d, c1, s1, out_x, out_y) = if raw_d >= 0.5 {
            let inv = 1.0 / raw_d;
            let ux = lx * inv;
            let uy = ly * inv;
            (raw_d, inv, ux, uy, ux, uy)
        } else if raw_d > 0.0 {
            let inv_raw = 1.0 / raw_d;
            (0.5, 2.0, lx * inv_raw, ly * inv_raw, lx * 2.0, ly * 2.0)
        } else {
            (0.5, 2.0, 1.0, 0.0, 0.0, 0.0)
        };

        // 4 complex multiplies for 6*angle and 12*angle (zero atan2, zero angular sin_cos).
        let c2 = c1 * c1 - s1 * s1;
        let s2 = 2.0 * s1 * c1;
        let c3 = c2 * c1 - s2 * s1;
        let s3 = s2 * c1 + c2 * s1;
        let c6 = c3 * c3 - s3 * s3;
        let s6 = 2.0 * s3 * c3;
        let c12 = c6 * c6 - s6 * s6;
        let s12 = 2.0 * s6 * c6;

        let (idx, t, inv_step) = if distance < self.d_split {
            let u = ((distance - 0.5) * self.inv_step0).max(0.0);
            let i = (u as usize).min(ROSETTE_FINE_SEGS - 1);
            (i, (u - i as f32).min(1.0), self.inv_step0)
        } else {
            let u = (distance - self.d_split) * self.inv_step1;
            let i = (u as usize).min(ROSETTE_COARSE_SEGS - 1);
            (
                ROSETTE_FINE_SEGS + i,
                (u - i as f32).min(1.0),
                self.inv_step1,
            )
        };
        let seg = &self.lut[idx];

        let (height, dh_sum, around_num) = eval_rosette_seg(seg, t, c6, c12, s6, s12);
        let outward = dh_sum * inv_step;
        let around = around_num * inv_d;

        downhill(
            height,
            (
                outward * out_x - around * out_y,
                outward * out_y + around * out_x,
            ),
        )
    }

    /// Four-wide SIMD rosette evaluator (`Mandala`).
    #[inline(always)]
    pub fn to_still_rosette_x4(&self, x: [f32; 4], y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { self.to_still_rosette_x4_neon(x, y) }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let r0 = self.to_still_rosette(x[0], y[0]);
            let r1 = self.to_still_rosette(x[1], y[1]);
            let r2 = self.to_still_rosette(x[2], y[2]);
            let r3 = self.to_still_rosette(x[3], y[3]);
            ([r0.0, r1.0, r2.0, r3.0], [r0.1, r1.1, r2.1, r3.1])
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn to_still_rosette_x4_neon(&self, x: [f32; 4], y: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        use std::arch::aarch64::*;
        unsafe {
            let vx = vld1q_f32(x.as_ptr());
            let vy = vld1q_f32(y.as_ptr());
            let zero = vdupq_n_f32(0.0);

            // Fast non-negative modulo when all 4 lanes >= 0 (always true in simulation).
            let any_neg = vmaxvq_u32(vorrq_u32(vcltq_f32(vx, zero), vcltq_f32(vy, zero))) != 0;
            let (lx, ly) = if !any_neg {
                let px = vdupq_n_f32(self.plate_x);
                let py = vdupq_n_f32(self.plate_y);
                let qx = vcvtq_f32_s32(vcvtq_s32_f32(vmulq_f32(vx, vdupq_n_f32(self.inv_plate_x))));
                let qy = vcvtq_f32_s32(vcvtq_s32_f32(vmulq_f32(vy, vdupq_n_f32(self.inv_plate_y))));
                let mut rx = vfmsq_f32(vx, qx, px);
                let mut ry = vfmsq_f32(vy, qy, py);
                rx = vbslq_f32(vcltq_f32(rx, zero), vaddq_f32(rx, px), rx);
                rx = vbslq_f32(vcgeq_f32(rx, px), vsubq_f32(rx, px), rx);
                ry = vbslq_f32(vcltq_f32(ry, zero), vaddq_f32(ry, py), ry);
                ry = vbslq_f32(vcgeq_f32(ry, py), vsubq_f32(ry, py), ry);
                (
                    vsubq_f32(rx, vdupq_n_f32(self.half_plate_x)),
                    vsubq_f32(ry, vdupq_n_f32(self.half_plate_y)),
                )
            } else {
                let lx_arr = [
                    fast_rem(x[0], self.plate_x, self.inv_plate_x) - self.half_plate_x,
                    fast_rem(x[1], self.plate_x, self.inv_plate_x) - self.half_plate_x,
                    fast_rem(x[2], self.plate_x, self.inv_plate_x) - self.half_plate_x,
                    fast_rem(x[3], self.plate_x, self.inv_plate_x) - self.half_plate_x,
                ];
                let ly_arr = [
                    fast_rem(y[0], self.plate_y, self.inv_plate_y) - self.half_plate_y,
                    fast_rem(y[1], self.plate_y, self.inv_plate_y) - self.half_plate_y,
                    fast_rem(y[2], self.plate_y, self.inv_plate_y) - self.half_plate_y,
                    fast_rem(y[3], self.plate_y, self.inv_plate_y) - self.half_plate_y,
                ];
                (vld1q_f32(lx_arr.as_ptr()), vld1q_f32(ly_arr.as_ptr()))
            };

            let raw_d = vsqrtq_f32(vfmaq_f32(vmulq_f32(lx, lx), ly, ly));
            let half = vdupq_n_f32(0.5);
            let one = vdupq_n_f32(1.0);
            let two = vdupq_n_f32(2.0);

            let ge_half = vcgeq_f32(raw_d, half);
            let pos_d = vcgtq_f32(raw_d, zero);
            let distance = vmaxq_f32(raw_d, half);
            let inv_d = vdivq_f32(one, distance);
            let safe_raw = vbslq_f32(pos_d, raw_d, one);
            let inv_raw = vdivq_f32(one, safe_raw);
            let c1 = vbslq_f32(pos_d, vmulq_f32(lx, inv_raw), one);
            let s1 = vbslq_f32(pos_d, vmulq_f32(ly, inv_raw), zero);
            let out_x = vbslq_f32(ge_half, c1, vmulq_f32(lx, two));
            let out_y = vbslq_f32(ge_half, s1, vmulq_f32(ly, two));

            // 4 complex multiplies in 4-wide NEON for 6*angle and 12*angle.
            let c2 = vfmsq_f32(vmulq_f32(c1, c1), s1, s1);
            let s2 = vmulq_f32(two, vmulq_f32(s1, c1));
            let c3 = vfmsq_f32(vmulq_f32(c2, c1), s2, s1);
            let s3 = vfmaq_f32(vmulq_f32(s2, c1), c2, s1);
            let c6 = vfmsq_f32(vmulq_f32(c3, c3), s3, s3);
            let s6 = vmulq_f32(two, vmulq_f32(s3, c3));
            let c12 = vfmsq_f32(vmulq_f32(c6, c6), s6, s6);
            let s12 = vmulq_f32(two, vmulq_f32(s6, c6));

            let in_fine = vcltq_f32(distance, vdupq_n_f32(self.d_split));
            let u0 = vmaxq_f32(
                vmulq_f32(vsubq_f32(distance, half), vdupq_n_f32(self.inv_step0)),
                zero,
            );
            let i0 = vminq_u32(
                vcvtq_u32_f32(u0),
                vdupq_n_u32((ROSETTE_FINE_SEGS - 1) as u32),
            );
            let t0 = vminq_f32(vsubq_f32(u0, vcvtq_f32_u32(i0)), one);

            let u1 = vmaxq_f32(
                vmulq_f32(
                    vsubq_f32(distance, vdupq_n_f32(self.d_split)),
                    vdupq_n_f32(self.inv_step1),
                ),
                zero,
            );
            let i1_local = vminq_u32(
                vcvtq_u32_f32(u1),
                vdupq_n_u32((ROSETTE_COARSE_SEGS - 1) as u32),
            );
            let t1 = vminq_f32(vsubq_f32(u1, vcvtq_f32_u32(i1_local)), one);
            let i1 = vaddq_u32(i1_local, vdupq_n_u32(ROSETTE_FINE_SEGS as u32));

            let idx_v = vbslq_u32(in_fine, i0, i1);
            let t_v = vbslq_f32(in_fine, t0, t1);
            let inv_step_v = vbslq_f32(
                in_fine,
                vdupq_n_f32(self.inv_step0),
                vdupq_n_f32(self.inv_step1),
            );

            let mut idx_arr = [0u32; 4];
            let mut t_arr = [0.0f32; 4];
            let mut c6_arr = [0.0f32; 4];
            let mut c12_arr = [0.0f32; 4];
            let mut s6_arr = [0.0f32; 4];
            let mut s12_arr = [0.0f32; 4];
            vst1q_u32(idx_arr.as_mut_ptr(), idx_v);
            vst1q_f32(t_arr.as_mut_ptr(), t_v);
            vst1q_f32(c6_arr.as_mut_ptr(), c6);
            vst1q_f32(c12_arr.as_mut_ptr(), c12);
            vst1q_f32(s6_arr.as_mut_ptr(), s6);
            vst1q_f32(s12_arr.as_mut_ptr(), s12);

            let mut h_arr = [0.0f32; 4];
            let mut dh_arr = [0.0f32; 4];
            let mut ar_arr = [0.0f32; 4];
            for i in 0..4 {
                let seg = self.lut.get_unchecked(idx_arr[i] as usize);
                let (hi, dhi, ari) =
                    eval_rosette_seg(seg, t_arr[i], c6_arr[i], c12_arr[i], s6_arr[i], s12_arr[i]);
                h_arr[i] = hi;
                dh_arr[i] = dhi;
                ar_arr[i] = ari;
            }

            let height = vld1q_f32(h_arr.as_ptr());
            let dh_sum = vld1q_f32(dh_arr.as_ptr());
            let around_num = vld1q_f32(ar_arr.as_ptr());

            let outward = vmulq_f32(dh_sum, inv_step_v);
            let around = vmulq_f32(around_num, inv_d);

            let slope_x = vfmsq_f32(vmulq_f32(outward, out_x), around, out_y);
            let slope_y = vfmaq_f32(vmulq_f32(outward, out_y), around, out_x);
            let steep = vfmaq_f32(
                vfmaq_f32(vdupq_n_f32(2e-4), slope_x, slope_x),
                slope_y,
                slope_y,
            );
            let neg_h_over_steep = vdivq_f32(vnegq_f32(height), steep);
            let dx = vmulq_f32(neg_h_over_steep, slope_x);
            let dy = vmulq_f32(neg_h_over_steep, slope_y);

            let mut out_dx = [0.0f32; 4];
            let mut out_dy = [0.0f32; 4];
            vst1q_f32(out_dx.as_mut_ptr(), dx);
            vst1q_f32(out_dy.as_mut_ptr(), dy);
            (out_dx, out_dy)
        }
    }
}

fn fill_rosette_band(
    d0: f64,
    step: f64,
    segs: usize,
    amp: &[f64; WAVES],
    k: &[f64; WAVES],
    reach_scale: &[f64; WAVES],
    out: &mut [RosetteSeg],
) {
    // Reorder the 16 waves by fold group `wave % 3` so each group sums cleanly in 2-wide NEON f64:
    // group 0 (6 waves): [0, 3, 6, 9, 12, 15]
    // group 1 (5 waves + 1 zero pad): [1, 4, 7, 10, 13, pad]
    // group 2 (5 waves + 1 zero pad): [2, 5, 8, 11, 14, pad]
    const ORDER: [usize; 18] = [
        0, 3, 6, 9, 12, 15, // group 0 (3 pairs)
        1, 4, 7, 10, 13, 0, // group 1 (3 pairs, last lane padded amp=0)
        2, 5, 8, 11, 14, 0, // group 2 (3 pairs, last lane padded amp=0)
    ];
    let mut g_amp = [0.0f64; 18];
    let mut g_k = [0.0f64; 18];
    let mut g_rs = [0.0f64; 18];
    let mut cs = [0.0f64; 18];
    let mut ss = [0.0f64; 18];
    let mut cd = [0.0f64; 18];
    let mut sd = [0.0f64; 18];

    for (slot, &w) in ORDER.iter().enumerate() {
        if slot == 11 || slot == 17 {
            cd[slot] = 1.0;
            continue;
        }
        g_amp[slot] = amp[w];
        g_k[slot] = k[w];
        g_rs[slot] = reach_scale[w];
        let (s0, c0) = (k[w] * d0 + w as f64).sin_cos();
        let (s_step, c_step) = (k[w] * step).sin_cos();
        ss[slot] = s0;
        cs[slot] = c0;
        sd[slot] = s_step;
        cd[slot] = c_step;
    }

    let mut prev_h = [0.0f64; 3];
    let mut prev_m = [0.0f64; 3];
    for i in 0..=segs {
        let d = d0 + i as f64 * step;
        let inv_d = 1.0 / d;
        let d2 = d * d;
        let mut h = [0.0f64; 3];
        let mut o = [0.0f64; 3];

        #[cfg(target_arch = "aarch64")]
        // SAFETY: All arrays have length 18 (9 pairs of 2 f64s); NEON is baseline on aarch64.
        unsafe {
            use std::arch::aarch64::*;
            let d2_v = vdupq_n_f64(d2);
            let two_inv_d = vdupq_n_f64(2.0 * inv_d);
            let one = vdupq_n_f64(1.0);
            for g in 0..3 {
                let mut hg = vdupq_n_f64(0.0);
                let mut og = vdupq_n_f64(0.0);
                let base = g * 6;
                for pair in 0..3 {
                    let off = base + pair * 2;
                    let a_v = vld1q_f64(g_amp.as_ptr().add(off));
                    let k_v = vld1q_f64(g_k.as_ptr().add(off));
                    let rs_v = vld1q_f64(g_rs.as_ptr().add(off));
                    let c_v = vld1q_f64(cs.as_ptr().add(off));
                    let s_v = vld1q_f64(ss.as_ptr().add(off));
                    let cd_v = vld1q_f64(cd.as_ptr().add(off));
                    let sd_v = vld1q_f64(sd.as_ptr().add(off));

                    let reach = vmulq_f64(rs_v, d2_v);
                    let inv_1p = vdivq_f64(one, vaddq_f64(one, reach));
                    let calm = vmulq_f64(reach, inv_1p);
                    let calm_slope = vmulq_f64(vmulq_f64(calm, inv_1p), two_inv_d);

                    hg = vfmaq_f64(hg, a_v, vmulq_f64(c_v, calm));
                    og = vfmaq_f64(
                        og,
                        a_v,
                        vfmsq_f64(vmulq_f64(c_v, calm_slope), k_v, vmulq_f64(s_v, calm)),
                    );

                    let nc = vfmsq_f64(vmulq_f64(c_v, cd_v), s_v, sd_v);
                    let ns = vfmaq_f64(vmulq_f64(s_v, cd_v), c_v, sd_v);
                    vst1q_f64(cs.as_mut_ptr().add(off), nc);
                    vst1q_f64(ss.as_mut_ptr().add(off), ns);
                }
                h[g] = vaddvq_f64(hg);
                o[g] = vaddvq_f64(og);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for g in 0..3 {
                let base = g * 6;
                for slot in base..base + 6 {
                    let reach = g_rs[slot] * d2;
                    let inv_1p = 1.0 / (1.0 + reach);
                    let calm = reach * inv_1p;
                    let calm_slope = 2.0 * calm * inv_1p * inv_d;
                    let c = cs[slot];
                    let s = ss[slot];
                    h[g] += g_amp[slot] * c * calm;
                    o[g] += g_amp[slot] * (c * calm_slope - g_k[slot] * s * calm);
                    cs[slot] = c * cd[slot] - s * sd[slot];
                    ss[slot] = s * cd[slot] + c * sd[slot];
                }
            }
        }

        let m = [o[0] * step, o[1] * step, o[2] * step];
        if i > 0 {
            let mut seg = RosetteSeg::default();
            for g in 0..3 {
                seg.h0[g] = prev_h[g] as f32;
                seg.m0[g] = prev_m[g] as f32;
                seg.a[g] = (2.0 * (prev_h[g] - h[g]) + prev_m[g] + m[g]) as f32;
                seg.b[g] = (3.0 * (h[g] - prev_h[g]) - 2.0 * prev_m[g] - m[g]) as f32;
            }
            out[i - 1] = seg;
        }
        prev_h = h;
        prev_m = m;
    }
}

#[inline(always)]
fn eval_rosette_seg(
    seg: &RosetteSeg,
    t: f32,
    c6: f32,
    c12: f32,
    s6: f32,
    s12: f32,
) -> (f32, f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: `RosetteSeg` fields are 4-element `f32` arrays; NEON is baseline on aarch64.
        unsafe {
            let tv = vdupq_n_f32(t);
            let a = vld1q_f32(seg.a.as_ptr());
            let b = vld1q_f32(seg.b.as_ptr());
            let m0 = vld1q_f32(seg.m0.as_ptr());
            let h0 = vld1q_f32(seg.h0.as_ptr());

            let h = vfmaq_f32(h0, tv, vfmaq_f32(m0, tv, vfmaq_f32(b, tv, a)));
            let dh = vfmaq_f32(
                m0,
                tv,
                vfmaq_f32(vaddq_f32(b, b), tv, vmulq_f32(vdupq_n_f32(3.0), a)),
            );

            let cos_w = [1.0, c6, c12, 0.0];
            let sin_w = [0.0, -6.0 * s6, -12.0 * s12, 0.0];
            let cw = vld1q_f32(cos_w.as_ptr());
            let sw = vld1q_f32(sin_w.as_ptr());

            let height = vaddvq_f32(vmulq_f32(h, cw));
            let dh_sum = vaddvq_f32(vmulq_f32(dh, cw));
            let around_num = vaddvq_f32(vmulq_f32(h, sw));
            (height, dh_sum, around_num)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let t2 = t * t;
        let h0 = ((seg.a[0] * t + seg.b[0]) * t + seg.m0[0]) * t + seg.h0[0];
        let h1 = ((seg.a[1] * t + seg.b[1]) * t + seg.m0[1]) * t + seg.h0[1];
        let h2 = ((seg.a[2] * t + seg.b[2]) * t + seg.m0[2]) * t + seg.h0[2];
        let dh0 = 3.0 * seg.a[0] * t2 + 2.0 * seg.b[0] * t + seg.m0[0];
        let dh1 = 3.0 * seg.a[1] * t2 + 2.0 * seg.b[1] * t + seg.m0[1];
        let dh2 = 3.0 * seg.a[2] * t2 + 2.0 * seg.b[2] * t + seg.m0[2];
        (
            h0 + h1 * c6 + h2 * c12,
            dh0 + dh1 * c6 + dh2 * c12,
            -6.0 * h1 * s6 - 12.0 * h2 * s12,
        )
    }
}

/// Frame-precomputed pendulum evaluator (`Harmonograph`).
#[derive(Clone, Copy)]
pub struct MorphPendulumFrame {
    phase: [f32; 4],
    x1_sin: f32,
    x1_cos: f32,
    x3_sin: f32,
    x3_cos: f32,
    y2_sin: f32,
    y2_cos: f32,
    y1_sin: f32,
    y1_cos: f32,
}

impl MorphPendulumFrame {
    #[inline(always)]
    pub fn pendulums(&self, along: f32) -> (f32, f32) {
        let (s, _) = fast_math::sin_cos_x4([
            along + self.phase[0],
            along * 3.0 + self.phase[1],
            along * 2.0 + self.phase[2],
            along + self.phase[3],
        ]);
        (0.7 * s[0] + 0.3 * s[1], 0.7 * s[2] + 0.3 * s[3])
    }

    /// Four-wide SIMD pendulum evaluator using a single `sin_cos_x4` across all 4 particles.
    #[inline(always)]
    pub fn pendulums_x4(&self, along: [f32; 4]) -> ([f32; 4], [f32; 4]) {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON is baseline on aarch64.
            unsafe {
                let (s1, c1) = fast_math::neon::sin_cos_neon(vld1q_f32(along.as_ptr()));
                let two = vdupq_n_f32(2.0);
                let s2 = vmulq_f32(two, vmulq_f32(s1, c1));
                let c2 = vfmsq_f32(vmulq_f32(c1, c1), s1, s1);
                let s3 = vfmaq_f32(vmulq_f32(s2, c1), c2, s1);
                let c3 = vfmsq_f32(vmulq_f32(c2, c1), s2, s1);

                let px = vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(
                            vmulq_f32(vdupq_n_f32(self.x1_sin), s1),
                            vdupq_n_f32(self.x1_cos),
                            c1,
                        ),
                        vdupq_n_f32(self.x3_sin),
                        s3,
                    ),
                    vdupq_n_f32(self.x3_cos),
                    c3,
                );
                let py = vfmaq_f32(
                    vfmaq_f32(
                        vfmaq_f32(
                            vmulq_f32(vdupq_n_f32(self.y2_sin), s2),
                            vdupq_n_f32(self.y2_cos),
                            c2,
                        ),
                        vdupq_n_f32(self.y1_sin),
                        s1,
                    ),
                    vdupq_n_f32(self.y1_cos),
                    c1,
                );
                let mut out_x = [0.0f32; 4];
                let mut out_y = [0.0f32; 4];
                vst1q_f32(out_x.as_mut_ptr(), px);
                vst1q_f32(out_y.as_mut_ptr(), py);
                (out_x, out_y)
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let (s1, c1) = fast_math::sin_cos_x4(along);
            let mut out_x = [0.0; 4];
            let mut out_y = [0.0; 4];
            for i in 0..4 {
                let s2 = 2.0 * s1[i] * c1[i];
                let c2 = c1[i] * c1[i] - s1[i] * s1[i];
                let s3 = s2 * c1[i] + c2 * s1[i];
                let c3 = c2 * c1[i] - s2 * s1[i];
                out_x[i] =
                    self.x1_sin * s1[i] + self.x1_cos * c1[i] + self.x3_sin * s3 + self.x3_cos * c3;
                out_y[i] =
                    self.y2_sin * s2 + self.y2_cos * c2 + self.y1_sin * s1[i] + self.y1_cos * c1[i];
            }
            (out_x, out_y)
        }
    }
}

#[inline(always)]
fn fill_harmonics_uninit(
    theta: f32,
    max_k: usize,
    sin_tab: &mut [MaybeUninit<f32>; MAX_HARMONIC],
    cos_tab: &mut [MaybeUninit<f32>; MAX_HARMONIC],
) {
    cos_tab[0].write(1.0);
    sin_tab[0].write(0.0);
    if max_k == 0 {
        return;
    }
    let (s1, c1) = fast_math::sin_cos(theta);
    sin_tab[1].write(s1);
    cos_tab[1].write(c1);
    let limit = max_k.min(HARMONIC_MASK);
    if limit < 2 {
        return;
    }
    let c2 = c1 * c1 - s1 * s1;
    let s2 = 2.0 * s1 * c1;
    cos_tab[2].write(c2);
    sin_tab[2].write(s2);
    if limit < 3 {
        return;
    }
    let mut ce = c2;
    let mut se = s2;
    let mut co = c2 * c1 - s2 * s1;
    let mut so = s2 * c1 + c2 * s1;
    cos_tab[3].write(co);
    sin_tab[3].write(so);

    let mut k = 4;
    while k < limit {
        let next_ce = ce * c2 - se * s2;
        let next_se = se * c2 + ce * s2;
        let next_co = co * c2 - so * s2;
        let next_so = so * c2 + co * s2;
        cos_tab[k].write(next_ce);
        sin_tab[k].write(next_se);
        cos_tab[k + 1].write(next_co);
        sin_tab[k + 1].write(next_so);
        ce = next_ce;
        se = next_se;
        co = next_co;
        so = next_so;
        k += 2;
    }
    if k <= limit {
        cos_tab[k].write(ce * c2 - se * s2);
        sin_tab[k].write(se * c2 + ce * s2);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fill_harmonics_neon(
    theta: std::arch::aarch64::float32x4_t,
    max_k: usize,
    sin_tab: &mut [MaybeUninit<std::arch::aarch64::float32x4_t>; MAX_HARMONIC],
    cos_tab: &mut [MaybeUninit<std::arch::aarch64::float32x4_t>; MAX_HARMONIC],
) {
    use std::arch::aarch64::*;
    unsafe {
        cos_tab.get_unchecked_mut(0).write(vdupq_n_f32(1.0));
        sin_tab.get_unchecked_mut(0).write(vdupq_n_f32(0.0));
        if max_k == 0 {
            return;
        }
        let (s1, c1) = fast_math::neon::sin_cos_neon(theta);
        sin_tab.get_unchecked_mut(1).write(s1);
        cos_tab.get_unchecked_mut(1).write(c1);
        let limit = max_k.min(HARMONIC_MASK);
        if limit < 2 {
            return;
        }
        let c2 = vfmsq_f32(vmulq_f32(c1, c1), s1, s1);
        let s2 = vmulq_f32(vdupq_n_f32(2.0), vmulq_f32(s1, c1));
        cos_tab.get_unchecked_mut(2).write(c2);
        sin_tab.get_unchecked_mut(2).write(s2);
        if limit < 3 {
            return;
        }
        let mut ce = c2;
        let mut se = s2;
        let mut co = vfmsq_f32(vmulq_f32(c2, c1), s2, s1);
        let mut so = vfmaq_f32(vmulq_f32(s2, c1), c2, s1);
        cos_tab.get_unchecked_mut(3).write(co);
        sin_tab.get_unchecked_mut(3).write(so);

        let mut k = 4;
        while k < limit {
            let next_ce = vfmsq_f32(vmulq_f32(ce, c2), se, s2);
            let next_se = vfmaq_f32(vmulq_f32(se, c2), ce, s2);
            let next_co = vfmsq_f32(vmulq_f32(co, c2), so, s2);
            let next_so = vfmaq_f32(vmulq_f32(so, c2), co, s2);
            cos_tab.get_unchecked_mut(k).write(next_ce);
            sin_tab.get_unchecked_mut(k).write(next_se);
            cos_tab.get_unchecked_mut(k + 1).write(next_co);
            sin_tab.get_unchecked_mut(k + 1).write(next_so);
            ce = next_ce;
            se = next_se;
            co = next_co;
            so = next_so;
            k += 2;
        }
        if k <= limit {
            cos_tab
                .get_unchecked_mut(k)
                .write(vfmsq_f32(vmulq_f32(ce, c2), se, s2));
            sin_tab
                .get_unchecked_mut(k)
                .write(vfmaq_f32(vmulq_f32(se, c2), ce, s2));
        }
    }
}

#[inline(always)]
fn fast_rem(position: f32, plate: f32, inv_plate: f32) -> f32 {
    if position >= 0.0 {
        let q = (position * inv_plate) as i32 as f32;
        let mut r = position - q * plate;
        if r < 0.0 {
            r += plate;
        } else if r >= plate {
            r -= plate;
        }
        r
    } else {
        position % plate
    }
}

#[inline(always)]
fn downhill(height: f32, slope: (f32, f32)) -> (f32, f32) {
    let steepness = slope.0 * slope.0 + slope.1 * slope.1 + 2e-4;
    (-height * slope.0 / steepness, -height * slope.1 / steepness)
}

fn wavelength(wave: usize, longest: f32, shortest: f32) -> f32 {
    longest * (shortest / longest).powf(wave as f32 / (WAVES - 1) as f32)
}

fn magnitude(strengths: &[f32; WAVES]) -> f32 {
    strengths.iter().map(|s| s * s).sum::<f32>().sqrt()
}

fn normalised(strengths: [f32; WAVES]) -> [f32; WAVES] {
    let magnitude = magnitude(&strengths);
    strengths.map(|strength| strength / magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::Sound;

    const SPACE: Space = Space {
        width: 100.0,
        height: 240.0,
        time: 3.0,
        clock: 0.0,
    };

    fn after(secs: f32, loudness: Levels) -> Morph {
        let mut morph = Morph::default();
        for _ in 0..(secs * 30.0) as usize {
            morph.follow(1.0 / 30.0, &loudness);
        }
        morph
    }

    fn pace(morph: &Morph) -> f32 {
        let points = (0..100).flat_map(|x| (0..240).map(move |y| (x as f32, y as f32)));
        let energy: f32 = points
            .map(|(x, y)| {
                let (vx, vy) = morph.eddies(x, y, SPACE);
                vx * vx + vy * vy
            })
            .sum();
        (energy / (100.0 * 240.0)).sqrt()
    }

    #[test]
    fn sound_bends_the_field_without_changing_its_pace() {
        let before = Morph::default();
        let after = after(30.0, Sound::idle(40.0).loudness);
        assert_ne!(
            before.eddies(20.0, 50.0, SPACE),
            after.eddies(20.0, 50.0, SPACE)
        );
        for morph in [before, after] {
            let pace = pace(&morph);
            assert!((0.8..1.2).contains(&pace), "{pace}");
        }
    }

    #[test]
    fn a_sudden_change_of_sound_arrives_slowly() {
        let calm = Morph::default().strengths;
        let moved = |secs| {
            let now = after(secs, Sound::idle(40.0).loudness).strengths;
            magnitude(&std::array::from_fn(|wave| now[wave] - calm[wave]))
        };
        assert!(
            moved(0.5) < 0.15 * moved(60.0),
            "{} {}",
            moved(0.5),
            moved(60.0)
        );
    }

    #[test]
    fn steady_sound_never_settles_into_a_still_or_repeating_figure() {
        let steady = Sound::idle(40.0).loudness;
        let mut morph = after(60.0, steady);
        let figure = |morph: &Morph| -> Vec<bool> {
            (0..600)
                .map(|i| ((i % 20) as f32 * 5.0, (i / 20) as f32 * 8.0))
                .map(|(x, y)| morph.plate(x, y, SPACE).0 > 0.0)
                .collect()
        };
        let first = figure(&morph);
        for step in 1..=60 {
            for _ in 0..300 {
                morph.follow(1.0 / 30.0, &steady);
            }
            let changed = figure(&morph)
                .iter()
                .zip(&first)
                .filter(|(now, then)| now != then)
                .count();
            assert!(changed > 30, "after {}s: {changed} of 600", step * 10);
        }
    }

    #[test]
    fn silence_keeps_the_balance_it_last_heard() {
        let silent = after(60.0, Levels::default());
        assert_eq!(silent.strengths, Morph::default().strengths);
    }

    #[test]
    fn frame_evaluators_match_reference_morph_methods() {
        let spaces = [
            Space {
                width: 240.0,
                height: 160.0,
                time: 4.2,
                clock: 0.0,
            },
            Space {
                width: 400.0,
                height: 240.0,
                time: 17.8,
                clock: 0.0,
            },
            Space {
                width: 72.0,
                height: 200.0,
                time: 91.3,
                clock: 0.0,
            },
        ];

        for &space in &spaces {
            let morph = after(15.0 + space.time * 0.2, Sound::idle(space.time).loudness);
            let plate_f = morph.plate_frame(space);
            let eddies_f = morph.eddies_frame(space);
            let meander_f = morph.meander_frame(space);
            let rosette_f = morph.rosette_frame(space);
            let pendulum_f = morph.pendulum_frame();

            let mut max_plate = 0.0f32;
            let mut max_eddies = 0.0f32;
            let mut max_meander = 0.0f32;
            let mut max_rosette = 0.0f32;

            for ix in (0..40).step_by(4) {
                for iy in 0..30 {
                    let xs = [
                        (ix as f32 + 0.37) / 40.0 * space.width,
                        ((ix + 1) as f32 + 0.37) / 40.0 * space.width,
                        ((ix + 2) as f32 + 0.37) / 40.0 * space.width,
                        ((ix + 3) as f32 + 0.37) / 40.0 * space.width,
                    ];
                    let ys = [(iy as f32 + 0.61) / 30.0 * space.height; 4];

                    let (px4, py4) = plate_f.to_still_line_x4(xs, ys);
                    let (ex4, ey4) = eddies_f.eval_x4(xs, ys);
                    let (mx4, my4) = meander_f.eval_x4(xs, ys);
                    let (rx4, ry4) = rosette_f.to_still_rosette_x4(xs, ys);

                    for lane in 0..4 {
                        let (x, y) = (xs[lane], ys[lane]);

                        let (px, py) = plate_f.to_still_line(x, y);
                        let (rpx, rpy) = morph.to_still_line(x, y, space);
                        let p_scale = rpx.abs().max(rpy.abs()).max(1.0);
                        max_plate = max_plate
                            .max((px - rpx).abs() / p_scale)
                            .max((py - rpy).abs() / p_scale)
                            .max((px4[lane] - rpx).abs() / p_scale)
                            .max((py4[lane] - rpy).abs() / p_scale);

                        let (ex, ey) = eddies_f.eval(x, y);
                        let (rex, rey) = morph.eddies(x, y, space);
                        max_eddies = max_eddies
                            .max((ex - rex).abs())
                            .max((ey - rey).abs())
                            .max((ex4[lane] - rex).abs())
                            .max((ey4[lane] - rey).abs());

                        let (mx, my) = meander_f.eval(x, y);
                        let (rmx, rmy) = morph.meander(x, y, space);
                        max_meander = max_meander
                            .max((mx - rmx).abs())
                            .max((my - rmy).abs())
                            .max((mx4[lane] - rmx).abs())
                            .max((my4[lane] - rmy).abs());

                        let (rx, ry) = rosette_f.to_still_rosette(x, y);
                        let (rrx, rry) = morph.to_still_rosette(x, y, space);
                        let r_scale = rrx.abs().max(rry.abs()).max(1.0);
                        max_rosette = max_rosette
                            .max((rx - rrx).abs() / r_scale)
                            .max((ry - rry).abs() / r_scale)
                            .max((rx4[lane] - rrx).abs() / r_scale)
                            .max((ry4[lane] - rry).abs() / r_scale);
                    }
                }
            }

            // Also verify rosette exact center (raw_d < 0.5) edge cases in both scalar and x4.
            let across = space.width.min(space.height);
            let plate_x = space.width / (space.width / across).round().max(1.0);
            let plate_y = space.height / (space.height / across).round().max(1.0);
            let edge_xs = [
                plate_x * 0.5,
                plate_x * 0.5 + 0.1,
                plate_x * 0.5 - 0.3,
                plate_x * 0.5 + 0.49,
            ];
            let edge_ys = [
                plate_y * 0.5,
                plate_y * 0.5 - 0.2,
                plate_y * 0.5 + 0.25,
                plate_y * 0.5,
            ];
            let (rx4, ry4) = rosette_f.to_still_rosette_x4(edge_xs, edge_ys);
            for lane in 0..4 {
                let (rx, ry) = rosette_f.to_still_rosette(edge_xs[lane], edge_ys[lane]);
                let (rrx, rry) = morph.to_still_rosette(edge_xs[lane], edge_ys[lane], space);
                let r_scale = rrx.abs().max(rry.abs()).max(1.0);
                max_rosette = max_rosette
                    .max((rx - rrx).abs() / r_scale)
                    .max((ry - rry).abs() / r_scale)
                    .max((rx4[lane] - rrx).abs() / r_scale)
                    .max((ry4[lane] - rry).abs() / r_scale);
            }

            let mut max_pendulum = 0.0f32;
            let mut max_pendulum_x4 = 0.0f32;
            for i in (0..400).step_by(4) {
                let alongs = [
                    i as f32 * 0.05,
                    (i + 1) as f32 * 0.05,
                    (i + 2) as f32 * 0.05,
                    (i + 3) as f32 * 0.05,
                ];
                let (ax4, ay4) = pendulum_f.pendulums_x4(alongs);
                for lane in 0..4 {
                    let (ax, ay) = pendulum_f.pendulums(alongs[lane]);
                    let (rax, ray) = morph.pendulums(alongs[lane]);
                    max_pendulum = max_pendulum.max((ax - rax).abs()).max((ay - ray).abs());
                    max_pendulum_x4 = max_pendulum_x4
                        .max((ax4[lane] - rax).abs())
                        .max((ay4[lane] - ray).abs());
                }
            }

            // `downhill` divides by `slope^2 + 2e-4`, amplifying ~1e-5 slope rounding near flat
            // extrema; post-`sand_drift` velocities stay well below 2e-5.
            assert!(max_plate < 5e-5, "plate max_err={max_plate}");
            assert!(max_eddies < 1e-5, "eddies max_err={max_eddies}");
            assert!(max_meander < 1e-5, "meander max_err={max_meander}");
            assert!(max_rosette < 1.5e-4, "rosette max_err={max_rosette}");
            assert!(max_pendulum < 1e-6, "pendulum max_err={max_pendulum}");
            assert!(
                max_pendulum_x4 < 5e-6,
                "pendulum_x4 max_err={max_pendulum_x4}"
            );
        }
    }
}
