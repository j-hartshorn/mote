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

/// Four-wide SIMD `sin_cos` (NEON on aarch64, portable scalar fallback elsewhere).
#[inline(always)]
pub fn sin_cos_x4(x: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_f32, vst1q_f32};
        // SAFETY: `x`, `s_out`, and `c_out` are valid 4-element `f32` arrays; NEON is baseline on aarch64.
        unsafe {
            let (s, c) = neon::sin_cos_neon(vld1q_f32(x.as_ptr()));
            let mut s_out = [0.0f32; 4];
            let mut c_out = [0.0f32; 4];
            vst1q_f32(s_out.as_mut_ptr(), s);
            vst1q_f32(c_out.as_mut_ptr(), c);
            (s_out, c_out)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s_out = [0.0; 4];
        let mut c_out = [0.0; 4];
        for i in 0..4 {
            let (s, c) = sin_cos(x[i]);
            s_out[i] = s;
            c_out[i] = c;
        }
        (s_out, c_out)
    }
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

/// Four-wide SIMD `atan2(y, x)` accurate to `< 2e-7` across all quadrants and axis edge cases.
#[inline(always)]
pub fn atan2_x4(y: [f32; 4], x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_f32, vst1q_f32};
        // SAFETY: `y`, `x`, and `out` are valid 4-element `f32` arrays; NEON is baseline on aarch64.
        unsafe {
            let r = neon::atan2_neon(vld1q_f32(y.as_ptr()), vld1q_f32(x.as_ptr()));
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), r);
            out
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        [
            atan2(y[0], x[0]),
            atan2(y[1], x[1]),
            atan2(y[2], x[2]),
            atan2(y[3], x[3]),
        ]
    }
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

/// Four-wide SIMD `exp(x)` accurate to `< 2e-7` relative error across normal `f32` outputs.
#[inline(always)]
pub fn exp_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::{vld1q_f32, vst1q_f32};
        // SAFETY: `x` and `out` are valid 4-element `f32` arrays; NEON is baseline on aarch64.
        unsafe {
            let r = neon::exp_neon(vld1q_f32(x.as_ptr()));
            let mut out = [0.0f32; 4];
            vst1q_f32(out.as_mut_ptr(), r);
            out
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        [exp(x[0]), exp(x[1]), exp(x[2]), exp(x[3])]
    }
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

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[inline(always)]
    pub(crate) unsafe fn sin_cos_neon(x: float32x4_t) -> (float32x4_t, float32x4_t) {
        unsafe {
            let k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(FRAC_2_PI)));
            let q = vcvtq_s32_f32(k);
            let mut r = vfmsq_f32(x, k, vdupq_n_f32(PI_2_P1));
            r = vfmsq_f32(r, k, vdupq_n_f32(PI_2_P2));
            r = vfmsq_f32(r, k, vdupq_n_f32(PI_2_P3));
            r = vfmsq_f32(r, k, vdupq_n_f32(PI_2_P4));
            let s = vmulq_f32(r, r);

            let ps = vfmaq_f32(vdupq_n_f32(8.332_748e-3), s, vdupq_n_f32(-1.958_789e-4));
            let ps = vfmaq_f32(vdupq_n_f32(-1.666_666_5e-1), s, ps);
            let sin_r = vfmaq_f32(r, vmulq_f32(r, s), ps);

            let pc = vfmaq_f32(vdupq_n_f32(-1.388_830_3e-3), s, vdupq_n_f32(2.454_794_2e-5));
            let pc = vfmaq_f32(vdupq_n_f32(4.166_666_4e-2), s, pc);
            let pc = vfmaq_f32(vdupq_n_f32(-0.5), s, pc);
            let cos_r = vfmaq_f32(vdupq_n_f32(1.0), s, pc);

            let one_i = vdupq_n_s32(1);
            let two_i = vdupq_n_s32(2);
            let swap = vtstq_s32(q, one_i);
            let sin_base = vbslq_f32(swap, cos_r, sin_r);
            let cos_base = vbslq_f32(swap, sin_r, cos_r);

            let sin_sign = vshlq_n_u32::<30>(vreinterpretq_u32_s32(vandq_s32(q, two_i)));
            let cos_sign =
                vshlq_n_u32::<30>(vreinterpretq_u32_s32(vandq_s32(vaddq_s32(q, one_i), two_i)));

            (
                vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sin_base), sin_sign)),
                vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cos_base), cos_sign)),
            )
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn atan2_neon(y: float32x4_t, x: float32x4_t) -> float32x4_t {
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let ax = vabsq_f32(x);
            let ay = vabsq_f32(y);
            let mn = vminq_f32(ax, ay);
            let mx = vmaxq_f32(ax, ay);
            let nonzero = vcgtq_f32(mx, zero);
            let t = vbslq_f32(nonzero, vdivq_f32(mn, mx), zero);
            let s = vmulq_f32(t, t);
            let s2 = vmulq_f32(s, s);
            let s4 = vmulq_f32(s2, s2);

            // Estrin's scheme for degree-17 odd minimax polynomial (4 parallel FMA levels).
            let p01 = vfmaq_f32(vdupq_n_f32(-3.333_332_2e-1), s, vdupq_n_f32(1.999_868_1e-1));
            let p23 = vfmaq_f32(vdupq_n_f32(-1.425_704_5e-1), s, vdupq_n_f32(1.086_575_9e-1));
            let p45 = vfmaq_f32(vdupq_n_f32(-8.009_682e-2), s, vdupq_n_f32(4.891_432e-2));
            let p67 = vfmaq_f32(vdupq_n_f32(-2.002_674_7e-2), s, vdupq_n_f32(3.866_739e-3));

            let p03 = vfmaq_f32(p01, s2, p23);
            let p47 = vfmaq_f32(p45, s2, p67);
            let p = vfmaq_f32(p03, s4, p47);

            let mut r = vfmaq_f32(t, vmulq_f32(t, s), p);
            let gt_mask = vcgtq_f32(ay, ax);
            r = vbslq_f32(gt_mask, vsubq_f32(vdupq_n_f32(FRAC_PI_2), r), r);
            let neg_x = vcltq_f32(x, zero);
            r = vbslq_f32(neg_x, vsubq_f32(vdupq_n_f32(PI), r), r);

            // copysign(r, y)
            let sign_mask = vdupq_n_u32(0x8000_0000);
            vbslq_f32(sign_mask, y, r)
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn exp_neon(x: float32x4_t) -> float32x4_t {
        unsafe {
            let lo = vdupq_n_f32(-103.972_08);
            let hi = vdupq_n_f32(88.722_84);
            let under = vcltq_f32(x, lo);
            let over = vcgtq_f32(x, hi);
            let xc = vminq_f32(vmaxq_f32(x, lo), hi);

            let k = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(INV_LN_2)));
            let r = vfmsq_f32(
                vfmsq_f32(xc, k, vdupq_n_f32(LN2_HI)),
                k,
                vdupq_n_f32(LN2_LO),
            );

            let p = vfmaq_f32(vdupq_n_f32(8.363_173e-3), r, vdupq_n_f32(1.392_617_6e-3));
            let p = vfmaq_f32(vdupq_n_f32(4.166_655_5e-2), r, p);
            let p = vfmaq_f32(vdupq_n_f32(1.666_657_7e-1), r, p);
            let p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
            let poly = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0), r), vmulq_f32(r, r), p);

            let ki = vcvtq_s32_f32(k);
            let k1 = vshrq_n_s32::<1>(ki);
            let k2 = vsubq_s32(ki, k1);
            let bias = vdupq_n_s32(127);
            let scale1 = vreinterpretq_f32_u32(vshlq_n_u32::<23>(vreinterpretq_u32_s32(
                vaddq_s32(k1, bias),
            )));
            let scale2 = vreinterpretq_f32_u32(vshlq_n_u32::<23>(vreinterpretq_u32_s32(
                vaddq_s32(k2, bias),
            )));

            let mut res = vmulq_f32(vmulq_f32(poly, scale1), scale2);
            res = vbslq_f32(under, vdupq_n_f32(0.0), res);
            vbslq_f32(over, vdupq_n_f32(f32::INFINITY), res)
        }
    }

    /// Four-wide NEON `ln(x)` for positive normal `x >= f32::MIN_POSITIVE`.
    #[inline(always)]
    pub(crate) unsafe fn ln_pos_neon(x: float32x4_t) -> float32x4_t {
        unsafe {
            let offset = vdupq_n_u32(0x3f80_0000 - 0x3f35_04f3);
            let b = vreinterpretq_u32_f32(x);
            let adj = vaddq_u32(b, offset);
            let e = vsubq_s32(
                vreinterpretq_s32_u32(vshrq_n_u32::<23>(adj)),
                vdupq_n_s32(127),
            );
            let m_bits = vsubq_u32(
                vorrq_u32(
                    vandq_u32(adj, vdupq_n_u32(0x007f_ffff)),
                    vdupq_n_u32(0x3f80_0000),
                ),
                offset,
            );
            let m = vreinterpretq_f32_u32(m_bits);
            let one = vdupq_n_f32(1.0);
            let u = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
            let s = vmulq_f32(u, u);
            let p = vfmaq_f32(vdupq_n_f32(2.0 / 7.0), s, vdupq_n_f32(2.0 / 9.0));
            let p = vfmaq_f32(vdupq_n_f32(2.0 / 5.0), s, p);
            let p = vfmaq_f32(vdupq_n_f32(2.0 / 3.0), s, p);
            let p = vfmaq_f32(vdupq_n_f32(2.0), s, p);
            let poly = vmulq_f32(u, p);
            let ef = vcvtq_f32_s32(e);
            vfmaq_f32(
                vfmaq_f32(poly, ef, vdupq_n_f32(LN2_LO)),
                ef,
                vdupq_n_f32(LN2_HI),
            )
        }
    }

    /// Four-wide NEON `acos(x)` for `x` in `[-1, 1]`.
    #[inline(always)]
    pub(crate) unsafe fn acos_neon(x: float32x4_t) -> float32x4_t {
        unsafe {
            let one = vdupq_n_f32(1.0);
            let ax = vminq_f32(vabsq_f32(x), one);
            let ax2 = vmulq_f32(ax, ax);
            let ax4 = vmulq_f32(ax2, ax2);

            let p01 = vfmaq_f32(vdupq_n_f32(FRAC_PI_2), ax, vdupq_n_f32(-2.145_981_5e-1));
            let p23 = vfmaq_f32(vdupq_n_f32(8.896_885e-2), ax, vdupq_n_f32(-5.011_430_4e-2));
            let p45 = vfmaq_f32(
                vdupq_n_f32(3.072_212_3e-2),
                ax,
                vdupq_n_f32(-1.684_105_2e-2),
            );
            let p67 = vfmaq_f32(
                vdupq_n_f32(6.491_521_4e-3),
                ax,
                vdupq_n_f32(-1.211_737_8e-3),
            );

            let p03 = vfmaq_f32(p01, ax2, p23);
            let p47 = vfmaq_f32(p45, ax2, p67);
            let p = vfmaq_f32(p03, ax4, p47);

            let r = vmulq_f32(vsqrtq_f32(vsubq_f32(one, ax)), p);
            let neg = vcltq_f32(x, vdupq_n_f32(0.0));
            vbslq_f32(neg, vsubq_f32(vdupq_n_f32(PI), r), r)
        }
    }

    /// Four-wide NEON `x.powf(0.55)` for non-negative `x`.
    #[inline(always)]
    pub(crate) unsafe fn pow_0_55_neon(x: float32x4_t) -> float32x4_t {
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let pos = vcgtq_f32(x, zero);
            let safe_x = vmaxq_f32(x, vdupq_n_f32(f32::MIN_POSITIVE));
            let val = exp_neon(vmulq_f32(vdupq_n_f32(0.55), ln_pos_neon(safe_x)));
            vbslq_f32(pos, val, zero)
        }
    }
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

        for i in -20_000..=20_000 {
            let x = i as f32 * (4.0 * TAU / 20_000.0);
            let (s, c) = sin_cos(x);
            let (rs, rc) = x.sin_cos();
            max_sin_err = max_sin_err.max((s - rs).abs());
            max_cos_err = max_cos_err.max((c - rc).abs());
        }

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
    fn atan2_x4_accuracy_and_edges() {
        let mut max_err = 0.0f32;
        for i in -500..=500 {
            let a = i as f32 * 0.09;
            let ys = [a, -a, a + 1.3, 0.0];
            let xs = [a * 0.7 - 2.1, a + 0.5, 0.0, -1.0];
            let got = atan2_x4(ys, xs);
            for lane in 0..4 {
                let expected = ys[lane].atan2(xs[lane]);
                max_err = max_err.max((got[lane] - expected).abs());
            }
        }
        let edge_got = atan2_x4([0.0, -0.0, 1.0, -1.0], [0.0, -1.0, 0.0, 0.0]);
        let edge_exp = [
            0.0_f32.atan2(0.0),
            (-0.0_f32).atan2(-1.0),
            1.0_f32.atan2(0.0),
            (-1.0_f32).atan2(0.0),
        ];
        for lane in 0..4 {
            max_err = max_err.max((edge_got[lane] - edge_exp[lane]).abs());
        }
        assert!(max_err < MAX_ERR, "atan2_x4 max_err={max_err}");
    }

    #[test]
    fn exp_accuracy_and_bounds() {
        let mut max_rel_err = 0.0f32;
        for i in -8000..=8000 {
            let x = i as f32 * 0.01;
            let got = exp(x);
            let expected = x.exp();
            let rel = (got - expected).abs() / expected.max(f32::MIN_POSITIVE);
            max_rel_err = max_rel_err.max(rel);
        }
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-120.0), 0.0);
        assert!(exp(100.0).is_infinite());
        let near_max = exp(88.5);
        let expected_max = 88.5_f32.exp();
        assert!((near_max - expected_max).abs() / expected_max < MAX_ERR);
        assert!(max_rel_err < MAX_ERR, "exp max_rel_err={max_rel_err}");
    }

    #[test]
    fn exp_x4_accuracy_and_bounds() {
        let mut max_rel_err = 0.0f32;
        for i in -2000..=2000 {
            let base = i as f32 * 0.04;
            let xs = [base, base + 0.01, base - 0.02, base * 0.5];
            let got = exp_x4(xs);
            for lane in 0..4 {
                let expected = xs[lane].exp();
                let rel = (got[lane] - expected).abs() / expected.max(f32::MIN_POSITIVE);
                max_rel_err = max_rel_err.max(rel);
            }
        }
        let bounds = exp_x4([0.0, -120.0, 100.0, 88.5]);
        assert_eq!(bounds[0], 1.0);
        assert_eq!(bounds[1], 0.0);
        assert!(bounds[2].is_infinite());
        assert!((bounds[3] - 88.5_f32.exp()).abs() / 88.5_f32.exp() < MAX_ERR);
        assert!(max_rel_err < MAX_ERR, "exp_x4 max_rel_err={max_rel_err}");
    }

    #[test]
    fn ln_accuracy_and_edges() {
        let mut max_err = 0.0f32;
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
