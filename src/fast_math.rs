use std::f32::consts::{FRAC_2_PI, FRAC_PI_2, PI};

// 4-part Cody-Waite split of PI/2 where P1, P2, P3 each have 16 trailing zero mantissa bits,
// so k * P1, k * P2, k * P3 are exact in f32 for all |k| <= 65536 (|x| <= ~102,943).
const PI_2_P1: f32 = f32::from_bits(0x3fc9_0000); // 1.5703125
const PI_2_P2: f32 = f32::from_bits(0x39fd_0000); // 4.8255920410e-4
const PI_2_P3: f32 = f32::from_bits(0x35aa_0000); // 1.2665987015e-6
const PI_2_P4: f32 = f32::from_bits(0x3088_5a30); // 9.9209351845e-10

// 2-part split of ln(2) where LN2_HI has 12 trailing zero mantissa bits (exact for |k| <= 4096).
const LN2_HI: f32 = f32::from_bits(0x3f31_7000); // 6.9311523438e-1
const LN2_LO: f32 = f32::from_bits(0x3805_fdf4); // 3.1946183299e-5
const INV_LN_2: f32 = std::f32::consts::LOG2_E;

/// Fast, branchless `sin_cos(x)` accurate to `< 2e-7` for `|x| <= 1e5`.
#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let k = (x * FRAC_2_PI).round_ties_even();
    let q = k as i32;
    let r = (((x - k * PI_2_P1) - k * PI_2_P2) - k * PI_2_P3) - k * PI_2_P4;
    let s = r * r;

    // Minimax polynomials on [-pi/4, pi/4] (max error < 1e-8).
    let sin_r = r + r * s * (-1.666_666_5e-1 + s * (8.332_748e-3 + s * -1.958_789e-4));
    let cos_r =
        1.0 + s * (-0.5 + s * (4.166_666_4e-2 + s * (-1.388_830_3e-3 + s * 2.454_794_2e-5)));

    let swap = (q & 1) != 0;
    let sin_base = if swap { cos_r } else { sin_r };
    let cos_base = if swap { sin_r } else { cos_r };
    let sin_sign = ((q & 2) as u32) << 30;
    let cos_sign = ((q.wrapping_add(1) & 2) as u32) << 30;
    (
        f32::from_bits(sin_base.to_bits() ^ sin_sign),
        f32::from_bits(cos_base.to_bits() ^ cos_sign),
    )
}

/// Four-wide auto-vectorizable `sin_cos`.
#[inline(always)]
pub fn sin_cos_x4(x: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    let mut s_out = [0.0; 4];
    let mut c_out = [0.0; 4];
    for i in 0..4 {
        let (s, c) = sin_cos(x[i]);
        s_out[i] = s;
        c_out[i] = c;
    }
    (s_out, c_out)
}

/// Fast `atan2(y, x)` accurate to `< 2e-7` across all quadrants and axis edge cases.
#[inline(always)]
pub fn atan2(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let mn = ax.min(ay);
    let mx = ax.max(ay);
    let t = if mx > 0.0 { mn / mx } else { 0.0 };
    let s = t * t;

    // Degree-17 odd Chebyshev minimax polynomial for atan(t) on [0, 1] (max error ~5.5e-8).
    let p = -3.333_332_2e-1
        + s * (1.999_868_1e-1
            + s * (-1.425_704_5e-1
                + s * (1.086_575_9e-1
                    + s * (-8.009_682e-2
                        + s * (4.891_432e-2 + s * (-2.002_674_7e-2 + s * 3.866_739e-3))))));
    let mut r = t + t * s * p;
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    r.copysign(y)
}

/// Fast `exp(x)` accurate to `< 2e-7` relative error across normal `f32` outputs.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    if x < -103.972_08 {
        return 0.0;
    }
    if x > 88.722_84 {
        return f32::INFINITY;
    }
    let k = (x * INV_LN_2).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;

    // Degree-6 minimax polynomial on [-ln(2)/2, ln(2)/2] (max rel error ~1e-8).
    let poly = 1.0
        + r
        + r * r
            * (0.5
                + r * (1.666_657_7e-1
                    + r * (4.166_655_5e-2 + r * (8.363_173e-3 + r * 1.392_617_6e-3))));

    // Split exponent scaling to avoid intermediate overflow at k = 128 and support subnormals.
    let ki = k as i32;
    let k1 = ki >> 1;
    let k2 = ki - k1;
    let scale1 = f32::from_bits(((k1 + 127) as u32) << 23);
    let scale2 = f32::from_bits(((k2 + 127) as u32) << 23);
    (poly * scale1) * scale2
}

/// Fast natural logarithm `ln(x)` accurate to `< 2e-7` for all positive normal `f32` inputs.
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    if x <= 0.0 {
        return if x == 0.0 {
            f32::NEG_INFINITY
        } else {
            f32::NAN
        };
    }
    const OFFSET: u32 = 0x3f80_0000 - 0x3f35_04f3; // aligns mantissa into [sqrt(1/2), sqrt(2)]
    let (b, exp_bias) = if x < f32::MIN_POSITIVE {
        ((x * 16_777_216.0).to_bits(), 127 + 24)
    } else {
        (x.to_bits(), 127)
    };
    let adj = b.wrapping_add(OFFSET);
    let e = ((adj >> 23) as i32) - exp_bias;
    let m = f32::from_bits(((adj & 0x007f_ffff) | 0x3f80_0000).wrapping_sub(OFFSET));

    // u = (m - 1) / (m + 1) in [-0.1716, 0.1716]; s = u^2 <= 0.02944.
    let u = (m - 1.0) / (m + 1.0);
    let s = u * u;
    let poly = u * (2.0 + s * (2.0 / 3.0 + s * (2.0 / 5.0 + s * (2.0 / 7.0 + s * (2.0 / 9.0)))));
    let ef = e as f32;
    ef * LN2_HI + (poly + ef * LN2_LO)
}

/// Fast `acos(x)` accurate to `< 2e-7` for `x` in `[-1, 1]`.
#[inline(always)]
pub fn acos(x: f32) -> f32 {
    let ax = x.abs().min(1.0);
    // Degree-7 Chebyshev minimax polynomial for acos(ax) / sqrt(1 - ax) on [0, 1] (max err ~2.9e-8).
    let p = FRAC_PI_2
        + ax * (-2.145_981_5e-1
            + ax * (8.896_885e-2
                + ax * (-5.011_430_4e-2
                    + ax * (3.072_212_3e-2
                        + ax * (-1.684_105_2e-2 + ax * (6.491_521_4e-3 + ax * -1.211_737_8e-3))))));
    let r = (1.0 - ax).sqrt() * p;
    if x < 0.0 { PI - r } else { r }
}

/// Fast `x.powf(0.7)` for non-negative `x`, accurate to `< 3e-7`.
#[inline(always)]
pub fn pow_0_7(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    exp(0.7 * ln(x))
}

/// Fast `x.powf(0.55)` for non-negative `x`, accurate to `< 3e-7`.
#[inline(always)]
pub fn pow_0_55(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    exp(0.55 * ln(x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const MAX_ERR: f32 = 5e-7;

    #[test]
    fn sin_cos_accuracy_across_domain_and_edges() {
        let mut max_sin_err = 0.0f32;
        let mut max_cos_err = 0.0f32;

        // Dense sweep across [-4*TAU, 4*TAU]
        for i in -20_000..=20_000 {
            let x = i as f32 * (4.0 * TAU / 20_000.0);
            let (s, c) = sin_cos(x);
            let (rs, rc) = x.sin_cos();
            max_sin_err = max_sin_err.max((s - rs).abs());
            max_cos_err = max_cos_err.max((c - rc).abs());
        }

        // Large angles & special points
        let specials = [
            0.0, -0.0, FRAC_PI_2, -FRAC_PI_2, PI, -PI, TAU, -TAU, 100.0, -100.0, 1_000.0, -1_000.0,
            12_345.678, -54_321.25, 99_999.5, -99_999.5,
        ];
        for x in specials {
            let (s, c) = sin_cos(x);
            let (rs, rc) = x.sin_cos();
            max_sin_err = max_sin_err.max((s - rs).abs());
            max_cos_err = max_cos_err.max((c - rc).abs());
        }

        assert!(max_sin_err < MAX_ERR, "sin max_err={max_sin_err}");
        assert!(max_cos_err < MAX_ERR, "cos max_err={max_cos_err}");
    }

    #[test]
    fn sin_cos_x4_matches_scalar_and_std() {
        for i in -500..=500 {
            let base = i as f32 * 0.37;
            let xs = [base, base + 1.1, base - 7.3, base * 3.1];
            let (ss, cs) = sin_cos_x4(xs);
            for lane in 0..4 {
                let (rs, rc) = xs[lane].sin_cos();
                assert!((ss[lane] - rs).abs() < MAX_ERR);
                assert!((cs[lane] - rc).abs() < MAX_ERR);
            }
        }
    }

    #[test]
    fn atan2_accuracy_all_octants_and_edges() {
        let mut max_err = 0.0f32;
        for yi in -100..=100 {
            for xi in -100..=100 {
                let (y, x) = (yi as f32 * 0.13, xi as f32 * 0.17);
                let got = atan2(y, x);
                let expected = y.atan2(x);
                max_err = max_err.max((got - expected).abs());
            }
        }
        let edges = [
            (0.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (-0.0, -1.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (1.0, -1.0),
            (-1.0, -1.0),
            (1e-6, 1.0),
            (1.0, 1e-6),
        ];
        for (y, x) in edges {
            let got = atan2(y, x);
            let expected = y.atan2(x);
            max_err = max_err.max((got - expected).abs());
        }
        assert!(max_err < MAX_ERR, "atan2 max_err={max_err}");
    }

    #[test]
    fn exp_accuracy_and_bounds() {
        let mut max_rel_err = 0.0f32;
        for i in -8000..=8000 {
            let x = i as f32 * 0.01; // [-80, 80]
            let got = exp(x);
            let expected = x.exp();
            let rel = (got - expected).abs() / expected.max(f32::MIN_POSITIVE);
            max_rel_err = max_rel_err.max(rel);
        }
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-120.0), 0.0);
        assert!(exp(100.0).is_infinite());
        // Near f32::MAX (k = 128 boundary)
        let near_max = exp(88.5);
        let expected_max = 88.5_f32.exp();
        assert!((near_max - expected_max).abs() / expected_max < MAX_ERR);
        assert!(max_rel_err < MAX_ERR, "exp max_rel_err={max_rel_err}");
    }

    #[test]
    fn ln_accuracy_and_edges() {
        let mut max_err = 0.0f32;
        // Covers [1e-6, 1e6] logarithmically plus dense [0.0005, 10.0]
        for i in 0..=20_000 {
            let x = 10.0_f32.powf(-6.0 + 12.0 * (i as f32 / 20_000.0));
            let got = ln(x);
            let expected = x.ln();
            let err = (got - expected).abs() / expected.abs().max(1.0);
            max_err = max_err.max(err);
        }
        assert_eq!(ln(1.0), 0.0);
        assert!(ln(0.0).is_infinite() && ln(0.0).is_sign_negative());
        assert!(ln(-1.0).is_nan());
        assert!(max_err < MAX_ERR, "ln max_err={max_err}");
    }

    #[test]
    fn acos_accuracy_and_edges() {
        let mut max_err = 0.0f32;
        for i in -10_000..=10_000 {
            let x = i as f32 / 10_000.0;
            let got = acos(x);
            let expected = x.acos();
            max_err = max_err.max((got - expected).abs());
        }
        assert_eq!(acos(1.0), 0.0);
        assert!((acos(-1.0) - PI).abs() < MAX_ERR);
        assert!((acos(0.0) - FRAC_PI_2).abs() < MAX_ERR);
        assert!(max_err < MAX_ERR, "acos max_err={max_err}");
    }

    #[test]
    fn pow_helpers_accuracy_and_edges() {
        let mut max_err_07 = 0.0f32;
        let mut max_err_055 = 0.0f32;
        for i in 1..=10_000 {
            let x = i as f32 / 10_000.0;
            max_err_07 = max_err_07.max((pow_0_7(x) - x.powf(0.7)).abs());
            max_err_055 = max_err_055.max((pow_0_55(x) - x.powf(0.55)).abs());
        }
        for x in [1e-5_f32, 1e-4, 1e-3, 0.35, 1.0, 2.5, 10.0] {
            let r07 = x.powf(0.7);
            let r055 = x.powf(0.55);
            max_err_07 = max_err_07.max((pow_0_7(x) - r07).abs() / r07.max(1.0));
            max_err_055 = max_err_055.max((pow_0_55(x) - r055).abs() / r055.max(1.0));
        }
        assert_eq!(pow_0_7(0.0), 0.0);
        assert_eq!(pow_0_7(-1.0), 0.0);
        assert_eq!(pow_0_55(0.0), 0.0);
        assert_eq!(pow_0_55(-0.5), 0.0);
        assert!(max_err_07 < MAX_ERR, "pow_0_7 max_err={max_err_07}");
        assert!(max_err_055 < MAX_ERR, "pow_0_55 max_err={max_err_055}");
    }
}
