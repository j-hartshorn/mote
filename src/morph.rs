use std::f32::consts::{PI, SQRT_2, TAU};

use crate::{fast_math, field::Space, sound::Levels};

const WAVES: usize = 16;
const MAX_HARMONIC: usize = 32;
const HARMONIC_MASK: usize = MAX_HARMONIC - 1;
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

    /// Precomputes frame-invariant data for [`Self::to_still_rosette`] (`Mandala`).
    pub fn rosette_frame(&self, space: Space) -> MorphRosetteFrame {
        let across = space.width.min(space.height);
        let plate_x = space.width / (space.width / across).round().max(1.0);
        let plate_y = space.height / (space.height / across).round().max(1.0);

        let mut amp = [[0.0f32; 4]; 4];
        let mut amp_folds = [[0.0f32; 4]; 4];
        let mut k = [[0.0f32; 4]; 4];
        let mut phase = [[0.0f32; 4]; 4];
        let mut reach_scale = [[0.0f32; 4]; 4];

        for (wave, &strength) in self.strengths.iter().enumerate() {
            let chunk = wave >> 2;
            let lane = wave & 3;
            let a = strength * (self.turns[wave] * TAU / PLATE_SLOWDOWN).cos();
            let kw = TAU / wavelength(wave, across, across * 0.3);
            let folds = (wave % 3 * 6) as f32;
            let r_ratio = kw / folds.max(0.1);
            amp[chunk][lane] = a;
            amp_folds[chunk][lane] = a * folds;
            k[chunk][lane] = kw;
            phase[chunk][lane] = wave as f32;
            reach_scale[chunk][lane] = r_ratio * r_ratio;
        }

        MorphRosetteFrame {
            plate_x,
            plate_y,
            half_plate_x: plate_x * 0.5,
            half_plate_y: plate_y * 0.5,
            inv_plate_x: if plate_x > 0.0 { 1.0 / plate_x } else { 0.0 },
            inv_plate_y: if plate_y > 0.0 { 1.0 / plate_y } else { 0.0 },
            amp,
            amp_folds,
            k,
            phase,
            reach_scale,
        }
    }

    /// Precomputes frame-invariant data for [`Self::pendulums`] (`Harmonograph`).
    pub fn pendulum_frame(&self) -> MorphPendulumFrame {
        let factor = TAU / PLATE_SLOWDOWN;
        MorphPendulumFrame {
            phase: [
                self.turns[4] * factor,
                self.turns[7] * factor,
                self.turns[9] * factor,
                self.turns[12] * factor,
            ],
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
        let mut cos_x = [0.0f32; MAX_HARMONIC];
        let mut sin_x = [0.0f32; MAX_HARMONIC];
        let mut cos_y = [0.0f32; MAX_HARMONIC];
        let mut sin_y = [0.0f32; MAX_HARMONIC];

        fill_harmonics(x * self.inv_w_tau, self.max_m, &mut sin_x, &mut cos_x);
        fill_harmonics(y * self.inv_h_tau, self.max_n, &mut sin_y, &mut cos_y);

        let (mut height, mut slope_x, mut slope_y) = (0.0f32, 0.0f32, 0.0f32);
        if self.all_in_table {
            for w in &self.waves {
                let m = (w.m as usize) & HARMONIC_MASK;
                let n = (w.n as usize) & HARMONIC_MASK;
                let cx = cos_x[m];
                let sx = sin_x[m];
                let cy = cos_y[n];
                let sy = sin_y[n];
                height += w.amp * cx * cy;
                slope_x -= w.amp_kx * sx * cy;
                slope_y -= w.amp_ky * cx * sy;
            }
        } else {
            for w in &self.waves {
                let m = w.m as usize;
                let n = w.n as usize;
                let (sx, cx) = if m < MAX_HARMONIC {
                    (sin_x[m], cos_x[m])
                } else {
                    fast_math::sin_cos(x * w.kx)
                };
                let (sy, cy) = if n < MAX_HARMONIC {
                    (sin_y[n], cos_y[n])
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
        let mut cos_x = [0.0f32; MAX_HARMONIC];
        let mut sin_x = [0.0f32; MAX_HARMONIC];
        let mut cos_y = [0.0f32; MAX_HARMONIC];
        let mut sin_y = [0.0f32; MAX_HARMONIC];

        fill_harmonics(x * self.inv_w_tau, self.max_m, &mut sin_x, &mut cos_x);
        fill_harmonics(y * self.inv_h_tau, self.max_n, &mut sin_y, &mut cos_y);

        let (mut fx, mut fy) = (0.0f32, 0.0f32);
        if self.all_in_table {
            for w in &self.waves {
                let m = (w.m as usize) & HARMONIC_MASK;
                let n = (w.n as usize) & HARMONIC_MASK;
                let cx = cos_x[m];
                let sx = sin_x[m];
                let cy = cos_y[n];
                let sy = sin_y[n];
                let wave_val = (w.w_cc * cx + w.w_sc * sx) * cy + (w.w_cs * cx + w.w_ss * sx) * sy;
                fx += w.scale_x * wave_val;
                fy += w.scale_y * wave_val;
            }
        } else {
            for w in &self.waves {
                let m = w.m as usize;
                let n = w.n as usize;
                let wave_val = if m < MAX_HARMONIC && n < MAX_HARMONIC {
                    let cx = cos_x[m];
                    let sx = sin_x[m];
                    let cy = cos_y[n];
                    let sy = sin_y[n];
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
}

/// Frame-precomputed rosette evaluator (`Mandala`) using 4 complex multiplies and `sin_cos_x4`.
pub struct MorphRosetteFrame {
    plate_x: f32,
    plate_y: f32,
    half_plate_x: f32,
    half_plate_y: f32,
    inv_plate_x: f32,
    inv_plate_y: f32,
    amp: [[f32; 4]; 4],
    amp_folds: [[f32; 4]; 4],
    k: [[f32; 4]; 4],
    phase: [[f32; 4]; 4],
    reach_scale: [[f32; 4]; 4],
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

        let cos_around = [
            [1.0, c6, c12, 1.0],
            [c6, c12, 1.0, c6],
            [c12, 1.0, c6, c12],
            [1.0, c6, c12, 1.0],
        ];
        let sin_around = [
            [0.0, s6, s12, 0.0],
            [s6, s12, 0.0, s6],
            [s12, 0.0, s6, s12],
            [0.0, s6, s12, 0.0],
        ];

        let d2 = distance * distance;
        let (mut height, mut outward, mut around_num) = (0.0f32, 0.0f32, 0.0f32);

        for chunk in 0..4 {
            let k = self.k[chunk];
            let p = self.phase[chunk];
            let args = [
                k[0] * distance + p[0],
                k[1] * distance + p[1],
                k[2] * distance + p[2],
                k[3] * distance + p[3],
            ];
            let (sin_out, cos_out) = fast_math::sin_cos_x4(args);
            let a = self.amp[chunk];
            let af = self.amp_folds[chunk];
            let rs = self.reach_scale[chunk];
            let ca = cos_around[chunk];
            let sa = sin_around[chunk];

            for lane in 0..4 {
                let reach = rs[lane] * d2;
                let inv_1p = 1.0 / (1.0 + reach);
                let calm = reach * inv_1p;
                let calm_slope = 2.0 * calm * inv_1p * inv_d;
                let co = cos_out[lane];
                let so = sin_out[lane];
                let c_calm = co * calm;
                height += a[lane] * c_calm * ca[lane];
                outward += a[lane] * ca[lane] * (co * calm_slope - k[lane] * so * calm);
                around_num -= af[lane] * sa[lane] * c_calm;
            }
        }

        let around = around_num * inv_d;
        downhill(
            height,
            (
                outward * out_x - around * out_y,
                outward * out_y + around * out_x,
            ),
        )
    }
}

/// Frame-precomputed pendulum evaluator (`Harmonograph`).
#[derive(Clone, Copy)]
pub struct MorphPendulumFrame {
    phase: [f32; 4],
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
}

#[inline(always)]
fn fill_harmonics(
    theta: f32,
    max_k: usize,
    sin_tab: &mut [f32; MAX_HARMONIC],
    cos_tab: &mut [f32; MAX_HARMONIC],
) {
    cos_tab[0] = 1.0;
    sin_tab[0] = 0.0;
    if max_k == 0 {
        return;
    }
    let (s1, c1) = fast_math::sin_cos(theta);
    sin_tab[1] = s1;
    cos_tab[1] = c1;
    let limit = max_k.min(HARMONIC_MASK);
    let mut c_prev = c1;
    let mut s_prev = s1;
    for k in 2..=limit {
        let c_next = c_prev * c1 - s_prev * s1;
        let s_next = s_prev * c1 + c_prev * s1;
        cos_tab[k] = c_next;
        sin_tab[k] = s_next;
        c_prev = c_next;
        s_prev = s_next;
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
            },
            Space {
                width: 400.0,
                height: 240.0,
                time: 17.8,
            },
            Space {
                width: 72.0,
                height: 200.0,
                time: 91.3,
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

            for ix in 0..40 {
                for iy in 0..30 {
                    let x = (ix as f32 + 0.37) / 40.0 * space.width;
                    let y = (iy as f32 + 0.61) / 30.0 * space.height;

                    let (px, py) = plate_f.to_still_line(x, y);
                    let (rpx, rpy) = morph.to_still_line(x, y, space);
                    let p_scale = rpx.abs().max(rpy.abs()).max(1.0);
                    max_plate = max_plate
                        .max((px - rpx).abs() / p_scale)
                        .max((py - rpy).abs() / p_scale);

                    let (ex, ey) = eddies_f.eval(x, y);
                    let (rex, rey) = morph.eddies(x, y, space);
                    max_eddies = max_eddies.max((ex - rex).abs()).max((ey - rey).abs());

                    let (mx, my) = meander_f.eval(x, y);
                    let (rmx, rmy) = morph.meander(x, y, space);
                    max_meander = max_meander.max((mx - rmx).abs()).max((my - rmy).abs());

                    let (rx, ry) = rosette_f.to_still_rosette(x, y);
                    let (rrx, rry) = morph.to_still_rosette(x, y, space);
                    let r_scale = rrx.abs().max(rry.abs()).max(1.0);
                    max_rosette = max_rosette
                        .max((rx - rrx).abs() / r_scale)
                        .max((ry - rry).abs() / r_scale);
                }
            }

            // Also verify rosette exact center (raw_d < 0.5) edge cases.
            let across = space.width.min(space.height);
            let plate_x = space.width / (space.width / across).round().max(1.0);
            let plate_y = space.height / (space.height / across).round().max(1.0);
            for (dx, dy) in [(0.0, 0.0), (0.1, -0.2), (-0.3, 0.25), (0.49, 0.0)] {
                let x = plate_x * 0.5 + dx;
                let y = plate_y * 0.5 + dy;
                let (rx, ry) = rosette_f.to_still_rosette(x, y);
                let (rrx, rry) = morph.to_still_rosette(x, y, space);
                let r_scale = rrx.abs().max(rry.abs()).max(1.0);
                max_rosette = max_rosette
                    .max((rx - rrx).abs() / r_scale)
                    .max((ry - rry).abs() / r_scale);
            }

            let mut max_pendulum = 0.0f32;
            for i in 0..1000 {
                let along = i as f32 * 0.173;
                let (ax, ay) = pendulum_f.pendulums(along);
                let (rax, ray) = morph.pendulums(along);
                max_pendulum = max_pendulum.max((ax - rax).abs()).max((ay - ray).abs());
            }

            // `downhill` divides by `slope^2 + 2e-4`, amplifying ~1e-6 slope rounding near flat
            // extrema; post-`sand_drift` velocities stay well below 1e-5.
            assert!(max_plate < 5e-5, "plate max_err={max_plate}");
            assert!(max_eddies < 1e-5, "eddies max_err={max_eddies}");
            assert!(max_meander < 1e-5, "meander max_err={max_meander}");
            assert!(max_rosette < 2e-5, "rosette max_err={max_rosette}");
            assert!(max_pendulum < 1e-6, "pendulum max_err={max_pendulum}");
        }
    }
}
