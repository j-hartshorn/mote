use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
};

use crate::palette::{GLOW_LUT_LEN, Palette};

const DOTS_X: usize = 2;
const DOTS_Y: usize = 4;
const VISIBLE: f32 = 0.06;
const DEAD_GLOW: f32 = 1e-6;
// After 11.5 decay time-constants, any sleeping dot (<= VISIBLE = 0.06) is < 6.1e-7 < DEAD_GLOW.
const SLEEP_DEAD_ELAPSED: f32 = 11.5;
const CLOCK_REBASE_THRESHOLD: f32 = 10_000.0;
const ATTACK_SECS: f32 = 0.12;
// Coarse colour steps let the terminal diff skip cells that have barely changed.
const GLOW_STEPS: f32 = 20.0;
const TONE_STEPS: f32 = 32.0;

// Sub-dot index is ((dy & 3) << 1) | (dx & 1), matching row-major 2x4 order.
#[cfg(any(test, not(target_arch = "aarch64")))]
const SUBDOT_BITS: [u8; 8] = [0x01, 0x08, 0x02, 0x10, 0x04, 0x20, 0x40, 0x80];

const fn build_braille_bytes() -> [[u8; 3]; 256] {
    let mut table = [[0u8; 3]; 256];
    let mut i = 0usize;
    while i < 256 {
        // U+2800..=U+28FF UTF-8 encoding: 0xE2, 0xA0 | (mask >> 6), 0x80 | (mask & 0x3F)
        table[i] = [0xE2, 0xA0 | ((i as u8) >> 6), 0x80 | ((i as u8) & 0x3F)];
        i += 1;
    }
    table
}

static BRAILLE_BYTES: [[u8; 3]; 256] = build_braille_bytes();

const fn build_braille_strs() -> [&'static str; 256] {
    let mut table = [""; 256];
    let mut i = 0usize;
    while i < 256 {
        match std::str::from_utf8(&BRAILLE_BYTES[i]) {
            Ok(s) => table[i] = s,
            Err(_) => panic!("invalid braille UTF-8"),
        }
        i += 1;
    }
    table
}

static BRAILLE_STRS: [&str; 256] = build_braille_strs();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct VisibleCell {
    pub index: u32,
    pub mask: u8,
    pub glow_idx: u8,
    pub tone_idx: u8,
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct CellState {
    glow: [f32; 8],
    tone: [f32; 8],
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct CellTarget {
    glow: [f32; 8],
    tone: [f32; 8],
}

/// A grid of glowing dots, eight to a terminal cell, drawn as braille.
#[derive(Default)]
pub struct Canvas {
    cols: usize,
    rows: usize,
    width: usize,
    height: usize,
    width_f: f32,
    height_f: f32,
    decay_clock: f32,
    states: Vec<CellState>,
    targets: Vec<CellTarget>,
    sleep_clock: Vec<f32>,
    // Disjoint cell state bitsets:
    // - active_bits[c] == 1: max(glow) > VISIBLE, up-to-date as of `decay_clock`.
    // - fresh_sleep_bits[c] == 1: 0 < max(glow) <= VISIBLE, exact as of `decay_clock` (elapsed == 0!).
    // - stale_sleep_bits[c] == 1: 0 < max(glow) <= VISIBLE, valid as of `sleep_clock[c]`.
    // - all three 0: dead, `states[c].glow == [0.0; 8]`.
    active_bits: Vec<u64>,
    fresh_sleep_bits: Vec<u64>,
    stale_sleep_bits: Vec<u64>,
    deposited_bits: Vec<u64>,
    visible_cells: Vec<VisibleCell>,
}

impl Canvas {
    pub fn resize(&mut self, columns: u16, rows: u16) {
        self.cols = usize::from(columns);
        self.rows = usize::from(rows);
        self.width = self.cols * DOTS_X;
        self.height = self.rows * DOTS_Y;
        self.width_f = self.width as f32;
        self.height_f = self.height as f32;
        self.decay_clock = 0.0;
        let cell_count = self.cols * self.rows;
        let word_count = cell_count.div_ceil(64);
        self.states = vec![CellState::default(); cell_count];
        self.targets = vec![CellTarget::default(); cell_count];
        self.sleep_clock = vec![0.0; cell_count];
        self.active_bits = vec![0; word_count];
        self.fresh_sleep_bits = vec![0; word_count];
        self.stale_sleep_bits = vec![0; word_count];
        self.deposited_bits = vec![0; word_count];
        self.visible_cells.clear();
        // +2 headroom allows branchless speculative pair writes before advancing `vis_len`.
        self.visible_cells.reserve(cell_count + 2);
    }

    pub fn size(&self) -> (f32, f32) {
        (self.width_f, self.height_f)
    }

    pub fn grid_size(&self) -> (u16, u16) {
        (self.cols as u16, self.rows as u16)
    }

    pub fn visible_cells(&self) -> &[VisibleCell] {
        &self.visible_cells
    }

    #[inline(always)]
    pub fn deposit(&mut self, x: f32, y: f32, glow: f32, tone: f32) {
        if glow <= 0.0 || x < 0.0 || y < 0.0 || x >= self.width_f || y >= self.height_f {
            return;
        }
        let xi = x as usize;
        let yi = y as usize;
        let cell_idx = (yi >> 2) * self.cols + (xi >> 1);
        let sub = ((yi & 3) << 1) | (xi & 1);
        // SAFETY: `self.width <= 131_070` and `self.height <= 262_140` are exact in `f32`,
        // so `0 <= x < width_f` and `0 <= y < height_f` guarantee `xi < cols * 2`,
        // `yi < rows * 4`, `cell_idx < cols * rows == targets.len()`,
        // `(cell_idx >> 6) < deposited_bits.len()`, and `sub < 8`.
        unsafe {
            // A sub-DEAD_GLOW deposit cannot create a living dot (`glow * attack < DEAD_GLOW`)
            // and can only ease tone on an already-visible dot (`active_bits` set).
            if glow < DEAD_GLOW {
                let word = cell_idx >> 6;
                let bit = 1u64 << (cell_idx & 63);
                if (*self.active_bits.get_unchecked(word) & bit) == 0 {
                    return;
                }
            }
            let target = self.targets.get_unchecked_mut(cell_idx);
            let slot = target.glow.get_unchecked_mut(sub);
            if glow > *slot {
                *slot = glow;
                *target.tone.get_unchecked_mut(sub) = tone;
                let word = cell_idx >> 6;
                let bit = 1u64 << (cell_idx & 63);
                *self.deposited_bits.get_unchecked_mut(word) |= bit;
            }
        }
    }

    /// Rebase `decay_clock` periodically (~every 1.5 hours of runtime) so `f32` stays precise.
    #[cold]
    fn rebase_sleep_clock(&mut self) {
        let cur = self.decay_clock;
        for (word_idx, stale_word) in self.stale_sleep_bits.iter_mut().enumerate() {
            let mut rem = *stale_word;
            let base = word_idx << 6;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                let bit = 1u64 << tz;
                rem &= rem - 1;
                let c = base + tz;
                let elapsed = cur - self.sleep_clock[c];
                if elapsed >= SLEEP_DEAD_ELAPSED {
                    self.states[c].glow = [0.0; 8];
                    *stale_word &= !bit;
                } else {
                    self.sleep_clock[c] = -elapsed;
                }
            }
        }
        self.decay_clock = 0.0;
    }

    /// Eases dots towards what was deposited since the last call, and fades the rest.
    pub fn settle(&mut self, dt: f32, trail_secs: f32) {
        if self.decay_clock > CLOCK_REBASE_THRESHOLD {
            self.rebase_sleep_clock();
        }
        let attack = 1.0 - (-dt / ATTACK_SECS).exp();
        let release = (-dt / trail_secs).exp();
        let delta_clock = dt / trail_secs;
        let next_clock = self.decay_clock + delta_clock;
        self.visible_cells.clear();
        let cell_count = self.states.len();
        if cell_count == 0 {
            self.decay_clock = next_clock;
            return;
        }
        self.visible_cells.reserve(cell_count + 2);

        #[cfg(target_arch = "aarch64")]
        // SAFETY: aarch64 always has NEON; all backing buffers have length `cell_count`
        // and `visible_cells` has capacity >= `cell_count + 2`.
        unsafe {
            self.settle_neon(attack, release, delta_clock);
        }

        #[cfg(not(target_arch = "aarch64"))]
        self.settle_scalar(attack, release);

        self.decay_clock = next_clock;
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn settle_neon(&mut self, attack: f32, release: f32, delta_clock: f32) {
        use core::arch::aarch64::*;

        let cell_count = self.states.len();
        debug_assert_eq!(self.targets.len(), cell_count);
        debug_assert_eq!(self.sleep_clock.len(), cell_count);
        debug_assert!(self.visible_cells.capacity() >= cell_count + 2);

        let states_ptr = self.states.as_mut_ptr();
        let targets_ptr = self.targets.as_mut_ptr();
        let sleep_ptr = self.sleep_clock.as_mut_ptr();
        let vis_ptr = self.visible_cells.as_mut_ptr();
        let mut vis_len = 0usize;
        let cur_clock = self.decay_clock;

        #[derive(Clone, Copy)]
        struct NeonConsts {
            attack: float32x4_t,
            release: float32x4_t,
            visible: float32x4_t,
            dead: float32x4_t,
            tiny: float32x4_t,
            zero: float32x4_t,
            bits0: uint32x4_t,
            bits1: uint32x4_t,
            b1248: uint32x4_t,
            steps_pair: float32x4_t,
            max_pair: uint32x4_t,
        }

        // SAFETY: fixed-size local arrays are valid for 16-byte NEON loads.
        let nc = unsafe {
            NeonConsts {
                attack: vdupq_n_f32(attack),
                release: vdupq_n_f32(release),
                visible: vdupq_n_f32(VISIBLE),
                dead: vdupq_n_f32(DEAD_GLOW),
                tiny: vdupq_n_f32(1e-30),
                zero: vdupq_n_f32(0.0),
                bits0: vld1q_u32([0x01u32, 0x08, 0x02, 0x10].as_ptr()),
                bits1: vld1q_u32([0x04u32, 0x20, 0x40, 0x80].as_ptr()),
                b1248: vld1q_u32([1u32, 2, 4, 8].as_ptr()),
                steps_pair: vld1q_f32([GLOW_STEPS, TONE_STEPS, GLOW_STEPS, TONE_STEPS].as_ptr()),
                max_pair: vld1q_u32([20u32, 32, 20, 32].as_ptr()),
            }
        };

        /// Direct guaranteed-visible pair emit with ZERO NEON->GPR lane transfers:
        /// packs `[c0, vp0, c1, vp1]` in NEON and writes both `VisibleCell`s in one 16B store!
        #[inline(always)]
        unsafe fn emit_visible_pair_neon(
            states_ptr: *const CellState,
            c0: usize,
            c1: usize,
            nc: &NeonConsts,
            out: *mut VisibleCell,
        ) {
            // SAFETY: caller guarantees `c0`/`c1` are in-bounds and `out` has 2 writable slots.
            unsafe {
                let st0 = states_ptr.add(c0);
                let st1 = states_ptr.add(c1);
                let gp0 = (*st0).glow.as_ptr();
                let tp0 = (*st0).tone.as_ptr();
                let gp1 = (*st1).glow.as_ptr();
                let tp1 = (*st1).tone.as_ptr();

                let ng0a = vld1q_f32(gp0);
                let ng0b = vld1q_f32(gp0.add(4));
                let t0a = vld1q_f32(tp0);
                let t0b = vld1q_f32(tp0.add(4));

                let ng1a = vld1q_f32(gp1);
                let ng1b = vld1q_f32(gp1.add(4));
                let t1a = vld1q_f32(tp1);
                let t1b = vld1q_f32(tp1.add(4));

                let vis0a = vcgtq_f32(ng0a, nc.visible);
                let vis0b = vcgtq_f32(ng0b, nc.visible);
                let vis1a = vcgtq_f32(ng1a, nc.visible);
                let vis1b = vcgtq_f32(ng1b, nc.visible);

                let m0 = vorrq_u32(vandq_u32(vis0a, nc.bits0), vandq_u32(vis0b, nc.bits1));
                let m1 = vorrq_u32(vandq_u32(vis1a, nc.bits0), vandq_u32(vis1b, nc.bits1));
                let m01 = vpaddq_u32(m0, m1);
                let m_sum = vpaddq_u32(m01, m01);

                let vg0a = vreinterpretq_f32_u32(vandq_u32(vis0a, vreinterpretq_u32_f32(ng0a)));
                let vg0b = vreinterpretq_f32_u32(vandq_u32(vis0b, vreinterpretq_u32_f32(ng0b)));
                let vg1a = vreinterpretq_f32_u32(vandq_u32(vis1a, vreinterpretq_u32_f32(ng1a)));
                let vg1b = vreinterpretq_f32_u32(vandq_u32(vis1b, vreinterpretq_u32_f32(ng1b)));

                let g0 = vaddq_f32(vg0a, vg0b);
                let s0 = vfmaq_f32(vmulq_f32(vg0a, vg0a), vg0b, vg0b);
                let t0 = vfmaq_f32(vmulq_f32(vg0a, t0a), vg0b, t0b);

                let g1 = vaddq_f32(vg1a, vg1b);
                let s1 = vfmaq_f32(vmulq_f32(vg1a, vg1a), vg1b, vg1b);
                let t1 = vfmaq_f32(vmulq_f32(vg1a, t1a), vg1b, t1b);

                let num = vpaddq_f32(vpaddq_f32(s0, t0), vpaddq_f32(s1, t1));
                let den = vpaddq_f32(vpaddq_f32(g0, g0), vpaddq_f32(g1, g1));
                let scaled = vmulq_f32(vdivq_f32(num, den), nc.steps_pair);

                let ceils = vminq_u32(vcvtpq_u32_f32(scaled), nc.max_pair);
                let rounds = vminq_u32(vcvtaq_u32_f32(scaled), nc.max_pair);

                let g01 = vuzp1q_u32(ceils, ceils);
                let t01 = vuzp2q_u32(rounds, rounds);
                let vp01 = vorrq_u32(
                    m_sum,
                    vorrq_u32(vshlq_n_u32::<8>(g01), vshlq_n_u32::<16>(t01)),
                );
                let c01 =
                    vreinterpretq_u32_u64(vdupq_n_u64((c0 as u64) | ((c1 as u64) << 32)));
                vst1q_u32(out.cast::<u32>(), vzip1q_u32(c01, vp01));
            }
        }

        #[inline(always)]
        unsafe fn emit_visible_single_neon(
            states_ptr: *const CellState,
            c: usize,
            nc: &NeonConsts,
            out: *mut VisibleCell,
        ) {
            // SAFETY: caller guarantees `c` is in-bounds and has >= 1 dot > VISIBLE.
            unsafe {
                let st = states_ptr.add(c);
                let gp = (*st).glow.as_ptr();
                let tp = (*st).tone.as_ptr();
                let ng0 = vld1q_f32(gp);
                let ng1 = vld1q_f32(gp.add(4));
                let t0 = vld1q_f32(tp);
                let t1 = vld1q_f32(tp.add(4));

                let vis0 = vcgtq_f32(ng0, nc.visible);
                let vis1 = vcgtq_f32(ng1, nc.visible);
                let mask = vaddvq_u32(vorrq_u32(
                    vandq_u32(vis0, nc.bits0),
                    vandq_u32(vis1, nc.bits1),
                ));

                let vg0 = vreinterpretq_f32_u32(vandq_u32(vis0, vreinterpretq_u32_f32(ng0)));
                let vg1 = vreinterpretq_f32_u32(vandq_u32(vis1, vreinterpretq_u32_f32(ng1)));
                let g = vaddq_f32(vg0, vg1);
                let s = vfmaq_f32(vmulq_f32(vg0, vg0), vg1, vg1);
                let t = vfmaq_f32(vmulq_f32(vg0, t0), vg1, t1);

                let st_v = vpaddq_f32(s, t);
                let num = vpaddq_f32(st_v, st_v);
                let gg = vpaddq_f32(g, g);
                let den = vpaddq_f32(gg, gg);
                let scaled = vmulq_f32(vdivq_f32(num, den), nc.steps_pair);

                let ceils = vminq_u32(vcvtpq_u32_f32(scaled), nc.max_pair);
                let rounds = vminq_u32(vcvtaq_u32_f32(scaled), nc.max_pair);
                let vp =
                    mask | (vgetq_lane_u32::<0>(ceils) << 8) | (vgetq_lane_u32::<1>(rounds) << 16);
                let packed = (c as u64) | (u64::from(vp) << 32);
                out.cast::<u64>().write_unaligned(packed);
            }
        }

        /// Single-pass fused decay + NaN-free speculative emit for pure-decay words (`deposited == 0`).
        #[inline(always)]
        unsafe fn decay_and_emit_pair(
            states_ptr: *mut CellState,
            c0: usize,
            c1: usize,
            nc: &NeonConsts,
            vis_ptr: *mut VisibleCell,
            vis_len: &mut usize,
        ) -> (bool, bool) {
            // SAFETY: caller guarantees `c0`/`c1` are in-bounds and `vis_ptr` has +2 capacity.
            unsafe {
                let st0 = states_ptr.add(c0);
                let st1 = states_ptr.add(c1);
                let gp0 = (*st0).glow.as_mut_ptr();
                let tp0 = (*st0).tone.as_ptr();
                let gp1 = (*st1).glow.as_mut_ptr();
                let tp1 = (*st1).tone.as_ptr();

                let d0a = vmulq_f32(vld1q_f32(gp0), nc.release);
                let d0b = vmulq_f32(vld1q_f32(gp0.add(4)), nc.release);
                let d1a = vmulq_f32(vld1q_f32(gp1), nc.release);
                let d1b = vmulq_f32(vld1q_f32(gp1.add(4)), nc.release);

                let ng0a = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d0a, nc.dead),
                    vreinterpretq_u32_f32(d0a),
                ));
                let ng0b = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d0b, nc.dead),
                    vreinterpretq_u32_f32(d0b),
                ));
                let ng1a = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d1a, nc.dead),
                    vreinterpretq_u32_f32(d1a),
                ));
                let ng1b = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d1b, nc.dead),
                    vreinterpretq_u32_f32(d1b),
                ));

                vst1q_f32(gp0, ng0a);
                vst1q_f32(gp0.add(4), ng0b);
                vst1q_f32(gp1, ng1a);
                vst1q_f32(gp1.add(4), ng1b);

                let t0a = vld1q_f32(tp0);
                let t0b = vld1q_f32(tp0.add(4));
                let t1a = vld1q_f32(tp1);
                let t1b = vld1q_f32(tp1.add(4));

                let vis0a = vcgtq_f32(ng0a, nc.visible);
                let vis0b = vcgtq_f32(ng0b, nc.visible);
                let vis1a = vcgtq_f32(ng1a, nc.visible);
                let vis1b = vcgtq_f32(ng1b, nc.visible);

                let m0 = vorrq_u32(vandq_u32(vis0a, nc.bits0), vandq_u32(vis0b, nc.bits1));
                let m1 = vorrq_u32(vandq_u32(vis1a, nc.bits0), vandq_u32(vis1b, nc.bits1));
                let m01 = vpaddq_u32(m0, m1);
                let m_sum = vpaddq_u32(m01, m01);

                let vg0a = vreinterpretq_f32_u32(vandq_u32(vis0a, vreinterpretq_u32_f32(ng0a)));
                let vg0b = vreinterpretq_f32_u32(vandq_u32(vis0b, vreinterpretq_u32_f32(ng0b)));
                let vg1a = vreinterpretq_f32_u32(vandq_u32(vis1a, vreinterpretq_u32_f32(ng1a)));
                let vg1b = vreinterpretq_f32_u32(vandq_u32(vis1b, vreinterpretq_u32_f32(ng1b)));

                let g0 = vaddq_f32(vg0a, vg0b);
                let s0 = vfmaq_f32(vmulq_f32(vg0a, vg0a), vg0b, vg0b);
                let t0 = vfmaq_f32(vmulq_f32(vg0a, t0a), vg0b, t0b);

                let g1 = vaddq_f32(vg1a, vg1b);
                let s1 = vfmaq_f32(vmulq_f32(vg1a, vg1a), vg1b, vg1b);
                let t1 = vfmaq_f32(vmulq_f32(vg1a, t1a), vg1b, t1b);

                let num = vpaddq_f32(vpaddq_f32(s0, t0), vpaddq_f32(s1, t1));
                // Floor denominator with `tiny` so invisible cells NEVER trigger `0.0/0.0` NaNs!
                let den = vmaxnmq_f32(vpaddq_f32(vpaddq_f32(g0, g0), vpaddq_f32(g1, g1)), nc.tiny);
                let scaled = vmulq_f32(vdivq_f32(num, den), nc.steps_pair);

                let ceils = vminq_u32(vcvtpq_u32_f32(scaled), nc.max_pair);
                let rounds = vminq_u32(vcvtaq_u32_f32(scaled), nc.max_pair);

                let g01 = vuzp1q_u32(ceils, ceils);
                let t01 = vuzp2q_u32(rounds, rounds);
                let vp01 = vorrq_u32(
                    m_sum,
                    vorrq_u32(vshlq_n_u32::<8>(g01), vshlq_n_u32::<16>(t01)),
                );
                let vp0 = vgetq_lane_u32::<0>(vp01);
                let vp1 = vgetq_lane_u32::<1>(vp01);
                let v0 = (vp0 & 0xFF) != 0;
                let v1 = (vp1 & 0xFF) != 0;

                vis_ptr
                    .add(*vis_len)
                    .cast::<u64>()
                    .write_unaligned((c0 as u64) | (u64::from(vp0) << 32));
                *vis_len += usize::from(v0);
                vis_ptr
                    .add(*vis_len)
                    .cast::<u64>()
                    .write_unaligned((c1 as u64) | (u64::from(vp1) << 32));
                *vis_len += usize::from(v1);
                (v0, v1)
            }
        }

        #[inline(always)]
        unsafe fn decay_and_emit_single(
            states_ptr: *mut CellState,
            c: usize,
            nc: &NeonConsts,
            vis_ptr: *mut VisibleCell,
            vis_len: &mut usize,
        ) -> bool {
            // SAFETY: caller guarantees `c` is in-bounds and `vis_ptr` has +1 capacity.
            unsafe {
                let st = states_ptr.add(c);
                let gp = (*st).glow.as_mut_ptr();
                let d0 = vmulq_f32(vld1q_f32(gp), nc.release);
                let d1 = vmulq_f32(vld1q_f32(gp.add(4)), nc.release);
                let ng0 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d0, nc.dead),
                    vreinterpretq_u32_f32(d0),
                ));
                let ng1 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d1, nc.dead),
                    vreinterpretq_u32_f32(d1),
                ));
                vst1q_f32(gp, ng0);
                vst1q_f32(gp.add(4), ng1);
                if vmaxvq_f32(vmaxnmq_f32(ng0, ng1)) > VISIBLE {
                    emit_visible_single_neon(states_ptr, c, nc, vis_ptr.add(*vis_len));
                    *vis_len += 1;
                    true
                } else {
                    false
                }
            }
        }

        #[inline(always)]
        unsafe fn decay_cell_neon(st: *mut CellState, nc: &NeonConsts) -> float32x4_t {
            // SAFETY: caller guarantees `st` points to a valid `CellState`.
            unsafe {
                let gp = (*st).glow.as_mut_ptr();
                let d0 = vmulq_f32(vld1q_f32(gp), nc.release);
                let d1 = vmulq_f32(vld1q_f32(gp.add(4)), nc.release);
                let ng0 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d0, nc.dead),
                    vreinterpretq_u32_f32(d0),
                ));
                let ng1 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(d1, nc.dead),
                    vreinterpretq_u32_f32(d1),
                ));
                vst1q_f32(gp, ng0);
                vst1q_f32(gp.add(4), ng1);
                vmaxnmq_f32(ng0, ng1)
            }
        }

        #[inline(always)]
        unsafe fn deposit_cell_from_glow_neon(
            g0: float32x4_t,
            g1: float32x4_t,
            st: *mut CellState,
            tgt: *mut CellTarget,
            nc: &NeonConsts,
        ) -> float32x4_t {
            // SAFETY: caller guarantees `st` and `tgt` point to valid cell buffers.
            unsafe {
                let gp = (*st).glow.as_mut_ptr();
                let tp = (*st).tone.as_mut_ptr();
                let tgp = (*tgt).glow.as_mut_ptr();
                let ttp = (*tgt).tone.as_ptr();

                let t0 = vld1q_f32(tp);
                let t1 = vld1q_f32(tp.add(4));
                let tg0 = vld1q_f32(tgp);
                let tg1 = vld1q_f32(tgp.add(4));
                let tt0 = vld1q_f32(ttp);
                let tt1 = vld1q_f32(ttp.add(4));

                let eased_t0 = vfmaq_f32(t0, vsubq_f32(tt0, t0), nc.attack);
                let eased_t1 = vfmaq_f32(t1, vsubq_f32(tt1, t1), nc.attack);
                let mid_t0 = vbslq_f32(vcgtq_f32(tg0, nc.zero), eased_t0, t0);
                let mid_t1 = vbslq_f32(vcgtq_f32(tg1, nc.zero), eased_t1, t1);
                let nt0 = vbslq_f32(vcltq_f32(g0, nc.visible), tt0, mid_t0);
                let nt1 = vbslq_f32(vcltq_f32(g1, nc.visible), tt1, mid_t1);

                let rise0 = vfmaq_f32(g0, vsubq_f32(tg0, g0), nc.attack);
                let rise1 = vfmaq_f32(g1, vsubq_f32(tg1, g1), nc.attack);
                let decay0 = vmaxnmq_f32(vmulq_f32(g0, nc.release), tg0);
                let decay1 = vmaxnmq_f32(vmulq_f32(g1, nc.release), tg1);
                let raw0 = vbslq_f32(vcgtq_f32(tg0, g0), rise0, decay0);
                let raw1 = vbslq_f32(vcgtq_f32(tg1, g1), rise1, decay1);
                let ng0 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(raw0, nc.dead),
                    vreinterpretq_u32_f32(raw0),
                ));
                let ng1 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(raw1, nc.dead),
                    vreinterpretq_u32_f32(raw1),
                ));

                vst1q_f32(gp, ng0);
                vst1q_f32(gp.add(4), ng1);
                vst1q_f32(tp, nt0);
                vst1q_f32(tp.add(4), nt1);
                vst1q_f32(tgp, nc.zero);
                vst1q_f32(tgp.add(4), nc.zero);
                vmaxnmq_f32(ng0, ng1)
            }
        }

        #[inline(always)]
        unsafe fn deposit_cell_neon(
            st: *mut CellState,
            tgt: *mut CellTarget,
            nc: &NeonConsts,
        ) -> float32x4_t {
            // SAFETY: caller guarantees `st` and `tgt` point to valid cell buffers.
            unsafe {
                let gp = (*st).glow.as_ptr();
                let g0 = vld1q_f32(gp);
                let g1 = vld1q_f32(gp.add(4));
                deposit_cell_from_glow_neon(g0, g1, st, tgt, nc)
            }
        }

        #[inline(always)]
        unsafe fn deposit_sleep_cell_neon(
            g0: float32x4_t,
            g1: float32x4_t,
            st: *mut CellState,
            tgt: *mut CellTarget,
            nc: &NeonConsts,
        ) -> float32x4_t {
            // SAFETY: caller guarantees `st` and `tgt` point to valid cell buffers.
            unsafe {
                let gp = (*st).glow.as_mut_ptr();
                let tgp = (*tgt).glow.as_mut_ptr();
                let tg0 = vld1q_f32(tgp);
                let tg1 = vld1q_f32(tgp.add(4));

                let rise0 = vfmaq_f32(g0, vsubq_f32(tg0, g0), nc.attack);
                let rise1 = vfmaq_f32(g1, vsubq_f32(tg1, g1), nc.attack);
                let decay0 = vmaxnmq_f32(vmulq_f32(g0, nc.release), tg0);
                let decay1 = vmaxnmq_f32(vmulq_f32(g1, nc.release), tg1);
                let raw0 = vbslq_f32(vcgtq_f32(tg0, g0), rise0, decay0);
                let raw1 = vbslq_f32(vcgtq_f32(tg1, g1), rise1, decay1);
                let ng0 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(raw0, nc.dead),
                    vreinterpretq_u32_f32(raw0),
                ));
                let ng1 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(raw1, nc.dead),
                    vreinterpretq_u32_f32(raw1),
                ));

                vst1q_f32(gp, ng0);
                vst1q_f32(gp.add(4), ng1);
                vst1q_f32(tgp, nc.zero);
                vst1q_f32(tgp.add(4), nc.zero);
                let mv = vmaxnmq_f32(ng0, ng1);
                if vmaxvq_f32(mv) > VISIBLE {
                    let tp = (*st).tone.as_mut_ptr();
                    let ttp = (*tgt).tone.as_ptr();
                    let t0 = vld1q_f32(tp);
                    let t1 = vld1q_f32(tp.add(4));
                    let tt0 = vld1q_f32(ttp);
                    let tt1 = vld1q_f32(ttp.add(4));
                    let eased_t0 = vfmaq_f32(t0, vsubq_f32(tt0, t0), nc.attack);
                    let eased_t1 = vfmaq_f32(t1, vsubq_f32(tt1, t1), nc.attack);
                    let mid_t0 = vbslq_f32(vcgtq_f32(tg0, nc.zero), eased_t0, t0);
                    let mid_t1 = vbslq_f32(vcgtq_f32(tg1, nc.zero), eased_t1, t1);
                    let nt0 = vbslq_f32(vcltq_f32(g0, nc.visible), tt0, mid_t0);
                    let nt1 = vbslq_f32(vcltq_f32(g1, nc.visible), tt1, mid_t1);
                    vst1q_f32(tp, nt0);
                    vst1q_f32(tp.add(4), nt1);
                }
                mv
            }
        }

        #[inline(always)]
        unsafe fn wake_dead_cell_neon(
            st: *mut CellState,
            tgt: *mut CellTarget,
            nc: &NeonConsts,
        ) -> float32x4_t {
            // SAFETY: caller guarantees `st` and `tgt` point to valid cell buffers.
            unsafe {
                let gp = (*st).glow.as_mut_ptr();
                let tp = (*st).tone.as_mut_ptr();
                let tgp = (*tgt).glow.as_mut_ptr();
                let ttp = (*tgt).tone.as_ptr();

                let r0 = vmulq_f32(vld1q_f32(tgp), nc.attack);
                let r1 = vmulq_f32(vld1q_f32(tgp.add(4)), nc.attack);
                let tt0 = vld1q_f32(ttp);
                let tt1 = vld1q_f32(ttp.add(4));

                let ng0 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(r0, nc.dead),
                    vreinterpretq_u32_f32(r0),
                ));
                let ng1 = vreinterpretq_f32_u32(vandq_u32(
                    vcgeq_f32(r1, nc.dead),
                    vreinterpretq_u32_f32(r1),
                ));

                vst1q_f32(gp, ng0);
                vst1q_f32(gp.add(4), ng1);
                vst1q_f32(tp, tt0);
                vst1q_f32(tp.add(4), tt1);
                vst1q_f32(tgp, nc.zero);
                vst1q_f32(tgp.add(4), nc.zero);
                vmaxnmq_f32(ng0, ng1)
            }
        }

        #[inline(always)]
        unsafe fn cell_has_nonzero_glow(st: *const CellState) -> bool {
            // SAFETY: caller guarantees `st` is valid.
            unsafe {
                let gp = (*st).glow.as_ptr();
                vmaxvq_u32(vorrq_u32(
                    vreinterpretq_u32_f32(vld1q_f32(gp)),
                    vreinterpretq_u32_f32(vld1q_f32(gp.add(4))),
                )) != 0
            }
        }

        let words = self.active_bits.len();
        let active_ptr = self.active_bits.as_mut_ptr();
        let fresh_ptr = self.fresh_sleep_bits.as_mut_ptr();
        let stale_ptr = self.stale_sleep_bits.as_mut_ptr();
        let dep_ptr = self.deposited_bits.as_mut_ptr();

        // SAFETY: every set bit corresponds to a valid `cell_idx < cell_count`,
        // and `vis_len <= cell_count`.
        unsafe {
            for word_idx in 0..words {
                let active = *active_ptr.add(word_idx);
                let deposited = *dep_ptr.add(word_idx);
                let fresh_sleep = *fresh_ptr.add(word_idx);
                if (active | deposited | fresh_sleep) == 0 {
                    continue;
                }

                let base = word_idx << 6;
                let mut stale_sleep = *stale_ptr.add(word_idx);
                let touched = active | deposited;
                if touched == 0 {
                    *fresh_ptr.add(word_idx) = 0;
                    stale_sleep |= fresh_sleep;
                    let mut rem = fresh_sleep;
                    while rem != 0 {
                        let tz = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        *sleep_ptr.add(base + tz) = cur_clock;
                    }
                    *stale_ptr.add(word_idx) = stale_sleep;
                    continue;
                }

                *dep_ptr.add(word_idx) = 0;
                let mut next_active = 0u64;
                let mut next_fresh_sleep = 0u64;

                if deposited == 0 {
                    // Case 1: Pure decay word — single fused NaN-free pass, zero Pass 2!
                    if fresh_sleep != 0 {
                        stale_sleep |= fresh_sleep;
                        let mut rem = fresh_sleep;
                        while rem != 0 {
                            let tz = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            *sleep_ptr.add(base + tz) = cur_clock;
                        }
                    }

                    let mut rem = active;
                    while rem != 0 {
                        let tz0 = rem.trailing_zeros() as usize;
                        rem &= rem - 1;
                        if rem != 0 {
                            let tz1 = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let (v0, v1) = decay_and_emit_pair(
                                states_ptr,
                                base + tz0,
                                base + tz1,
                                &nc,
                                vis_ptr,
                                &mut vis_len,
                            );
                            next_active |= (u64::from(v0) << tz0) | (u64::from(v1) << tz1);
                        } else {
                            let v0 = decay_and_emit_single(
                                states_ptr,
                                base + tz0,
                                &nc,
                                vis_ptr,
                                &mut vis_len,
                            );
                            next_active |= u64::from(v0) << tz0;
                        }
                    }

                    let mut went_to_sleep = active & !next_active;
                    while went_to_sleep != 0 {
                        let tz = went_to_sleep.trailing_zeros() as usize;
                        let bit = 1u64 << tz;
                        went_to_sleep &= went_to_sleep - 1;
                        if cell_has_nonzero_glow(states_ptr.add(base + tz)) {
                            next_fresh_sleep |= bit;
                        }
                    }
                } else {
                    // Catch up ONLY stale sleeping cells that were deposited (fresh_sleep has elapsed == 0!).
                    let prev_stale = stale_sleep;
                    let mut wake_stale = deposited & prev_stale;
                    if wake_stale != 0 {
                        stale_sleep &= !wake_stale;
                        while wake_stale != 0 {
                            let tz = wake_stale.trailing_zeros() as usize;
                            wake_stale &= wake_stale - 1;
                            let c = base + tz;
                            let elapsed = cur_clock - *sleep_ptr.add(c);
                            let gp = (*states_ptr.add(c)).glow.as_mut_ptr();
                            if elapsed >= SLEEP_DEAD_ELAPSED {
                                vst1q_f32(gp, nc.zero);
                                vst1q_f32(gp.add(4), nc.zero);
                            } else if elapsed > 0.0 {
                                let factor = vdupq_n_f32(crate::fast_math::exp(-elapsed));
                                let d0 = vmulq_f32(vld1q_f32(gp), factor);
                                let d1 = vmulq_f32(vld1q_f32(gp.add(4)), factor);
                                let g0 = vreinterpretq_f32_u32(vandq_u32(
                                    vcgeq_f32(d0, nc.dead),
                                    vreinterpretq_u32_f32(d0),
                                ));
                                let g1 = vreinterpretq_f32_u32(vandq_u32(
                                    vcgeq_f32(d1, nc.dead),
                                    vreinterpretq_u32_f32(d1),
                                ));
                                vst1q_f32(gp, g0);
                                vst1q_f32(gp.add(4), g1);
                            }
                        }
                    }

                    let dep_count = deposited.count_ones();
                    let decay_only = active & !deposited;

                    if base + 64 <= cell_count && dep_count >= 28 {
                        // Case 2: Dense deposited word (`Halo`, `Waterfall`, `Ripples`, `d=5`)!
                        let mut alive_mask = 0u64;
                        if active == 0 {
                            // Sleeping-only dense word: flat 4-cell glow-only NEON!
                            for k in 0..16 {
                                let c = base + (k << 2);
                                let st0 = states_ptr.add(c);
                                let st1 = states_ptr.add(c + 1);
                                let st2 = states_ptr.add(c + 2);
                                let st3 = states_ptr.add(c + 3);
                                let mv0 = deposit_sleep_cell_neon(
                                    vld1q_f32((*st0).glow.as_ptr()),
                                    vld1q_f32((*st0).glow.as_ptr().add(4)),
                                    st0,
                                    targets_ptr.add(c),
                                    &nc,
                                );
                                let mv1 = deposit_sleep_cell_neon(
                                    vld1q_f32((*st1).glow.as_ptr()),
                                    vld1q_f32((*st1).glow.as_ptr().add(4)),
                                    st1,
                                    targets_ptr.add(c + 1),
                                    &nc,
                                );
                                let mv2 = deposit_sleep_cell_neon(
                                    vld1q_f32((*st2).glow.as_ptr()),
                                    vld1q_f32((*st2).glow.as_ptr().add(4)),
                                    st2,
                                    targets_ptr.add(c + 2),
                                    &nc,
                                );
                                let mv3 = deposit_sleep_cell_neon(
                                    vld1q_f32((*st3).glow.as_ptr()),
                                    vld1q_f32((*st3).glow.as_ptr().add(4)),
                                    st3,
                                    targets_ptr.add(c + 3),
                                    &nc,
                                );
                                let m0123 =
                                    vpmaxnmq_f32(vpmaxnmq_f32(mv0, mv1), vpmaxnmq_f32(mv2, mv3));
                                let shift = k << 2;
                                alive_mask |=
                                    (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.zero), nc.b1248))
                                        as u64)
                                        << shift;
                                next_active |=
                                    (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.visible), nc.b1248))
                                        as u64)
                                        << shift;
                            }
                        } else {
                            for k in 0..16 {
                                let c = base + (k << 2);
                                let mv0 =
                                    deposit_cell_neon(states_ptr.add(c), targets_ptr.add(c), &nc);
                                let mv1 = deposit_cell_neon(
                                    states_ptr.add(c + 1),
                                    targets_ptr.add(c + 1),
                                    &nc,
                                );
                                let mv2 = deposit_cell_neon(
                                    states_ptr.add(c + 2),
                                    targets_ptr.add(c + 2),
                                    &nc,
                                );
                                let mv3 = deposit_cell_neon(
                                    states_ptr.add(c + 3),
                                    targets_ptr.add(c + 3),
                                    &nc,
                                );
                                let m0123 =
                                    vpmaxnmq_f32(vpmaxnmq_f32(mv0, mv1), vpmaxnmq_f32(mv2, mv3));
                                let shift = k << 2;
                                alive_mask |=
                                    (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.zero), nc.b1248))
                                        as u64)
                                        << shift;
                                next_active |=
                                    (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.visible), nc.b1248))
                                        as u64)
                                        << shift;
                            }
                        }

                        let mut untouched_stale = stale_sleep & alive_mask;
                        stale_sleep &= alive_mask;
                        while untouched_stale != 0 {
                            let tz = untouched_stale.trailing_zeros() as usize;
                            untouched_stale &= untouched_stale - 1;
                            *sleep_ptr.add(base + tz) += delta_clock;
                        }
                        next_fresh_sleep = alive_mask & !next_active & !stale_sleep;

                        // Pass 2: Emit guaranteed-visible cells in strictly ascending order!
                        if next_active == u64::MAX {
                            for k in 0..32 {
                                let c0 = base + (k << 1);
                                emit_visible_pair_neon(
                                    states_ptr,
                                    c0,
                                    c0 + 1,
                                    &nc,
                                    vis_ptr.add(vis_len),
                                );
                                vis_len += 2;
                            }
                        } else {
                            let mut vis_mask = next_active;
                            while vis_mask != 0 {
                                let tz0 = vis_mask.trailing_zeros() as usize;
                                vis_mask &= vis_mask - 1;
                                let c0 = base + tz0;
                                if vis_mask != 0 {
                                    let tz1 = vis_mask.trailing_zeros() as usize;
                                    vis_mask &= vis_mask - 1;
                                    emit_visible_pair_neon(
                                        states_ptr,
                                        c0,
                                        base + tz1,
                                        &nc,
                                        vis_ptr.add(vis_len),
                                    );
                                    vis_len += 2;
                                } else {
                                    emit_visible_single_neon(
                                        states_ptr,
                                        c0,
                                        &nc,
                                        vis_ptr.add(vis_len),
                                    );
                                    vis_len += 1;
                                }
                            }
                        }
                    } else {
                        // Case 3: Lean 2-wide mixed word (`Flow`, `Breathe`, `Rain`, `Orbit`,
                        // `Chladni`, `Mandala`, etc.) — touches ONLY live/deposited cells (zero
                        // wasted decay on dead/sleeping cells, zero stale_sleep clock updates!).
                        let untouched_fresh = fresh_sleep & !deposited;
                        if untouched_fresh != 0 {
                            stale_sleep |= untouched_fresh;
                            let mut rem = untouched_fresh;
                            while rem != 0 {
                                let tz = rem.trailing_zeros() as usize;
                                rem &= rem - 1;
                                *sleep_ptr.add(base + tz) = cur_clock;
                            }
                        }

                        // Pure-decay awake cells: 2-wide NEON!
                        let mut decay_rem = decay_only;
                        while decay_rem != 0 {
                            let tz0 = decay_rem.trailing_zeros() as usize;
                            decay_rem &= decay_rem - 1;
                            if decay_rem != 0 {
                                let tz1 = decay_rem.trailing_zeros() as usize;
                                decay_rem &= decay_rem - 1;
                                let m0 = vmaxvq_f32(decay_cell_neon(states_ptr.add(base + tz0), &nc));
                                let m1 = vmaxvq_f32(decay_cell_neon(states_ptr.add(base + tz1), &nc));
                                next_active |= (u64::from(m0 > VISIBLE) << tz0)
                                    | (u64::from(m1 > VISIBLE) << tz1);
                                next_fresh_sleep |= (u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0)
                                    | (u64::from(m1 > 0.0 && m1 <= VISIBLE) << tz1);
                            } else {
                                let m0 = vmaxvq_f32(decay_cell_neon(states_ptr.add(base + tz0), &nc));
                                next_active |= u64::from(m0 > VISIBLE) << tz0;
                                next_fresh_sleep |= u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0;
                            }
                        }

                        // Dead cells woken by deposit: zero `states` read!
                        let mut wake_dead = deposited & !active & !fresh_sleep & !prev_stale;
                        while wake_dead != 0 {
                            let tz0 = wake_dead.trailing_zeros() as usize;
                            wake_dead &= wake_dead - 1;
                            if wake_dead != 0 {
                                let tz1 = wake_dead.trailing_zeros() as usize;
                                wake_dead &= wake_dead - 1;
                                let m0 = vmaxvq_f32(wake_dead_cell_neon(
                                    states_ptr.add(base + tz0),
                                    targets_ptr.add(base + tz0),
                                    &nc,
                                ));
                                let m1 = vmaxvq_f32(wake_dead_cell_neon(
                                    states_ptr.add(base + tz1),
                                    targets_ptr.add(base + tz1),
                                    &nc,
                                ));
                                next_active |= (u64::from(m0 > VISIBLE) << tz0)
                                    | (u64::from(m1 > VISIBLE) << tz1);
                                next_fresh_sleep |= (u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0)
                                    | (u64::from(m1 > 0.0 && m1 <= VISIBLE) << tz1);
                            } else {
                                let m0 = vmaxvq_f32(wake_dead_cell_neon(
                                    states_ptr.add(base + tz0),
                                    targets_ptr.add(base + tz0),
                                    &nc,
                                ));
                                next_active |= u64::from(m0 > VISIBLE) << tz0;
                                next_fresh_sleep |= u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0;
                            }
                        }

                        // Sleeping cells woken by deposit: glow-only unless > VISIBLE!
                        let mut sleep_dep = deposited & (fresh_sleep | prev_stale);
                        while sleep_dep != 0 {
                            let tz0 = sleep_dep.trailing_zeros() as usize;
                            sleep_dep &= sleep_dep - 1;
                            if sleep_dep != 0 {
                                let tz1 = sleep_dep.trailing_zeros() as usize;
                                sleep_dep &= sleep_dep - 1;
                                let st0 = states_ptr.add(base + tz0);
                                let st1 = states_ptr.add(base + tz1);
                                let m0 = vmaxvq_f32(deposit_sleep_cell_neon(
                                    vld1q_f32((*st0).glow.as_ptr()),
                                    vld1q_f32((*st0).glow.as_ptr().add(4)),
                                    st0,
                                    targets_ptr.add(base + tz0),
                                    &nc,
                                ));
                                let m1 = vmaxvq_f32(deposit_sleep_cell_neon(
                                    vld1q_f32((*st1).glow.as_ptr()),
                                    vld1q_f32((*st1).glow.as_ptr().add(4)),
                                    st1,
                                    targets_ptr.add(base + tz1),
                                    &nc,
                                ));
                                next_active |= (u64::from(m0 > VISIBLE) << tz0)
                                    | (u64::from(m1 > VISIBLE) << tz1);
                                next_fresh_sleep |= (u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0)
                                    | (u64::from(m1 > 0.0 && m1 <= VISIBLE) << tz1);
                            } else {
                                let st0 = states_ptr.add(base + tz0);
                                let m0 = vmaxvq_f32(deposit_sleep_cell_neon(
                                    vld1q_f32((*st0).glow.as_ptr()),
                                    vld1q_f32((*st0).glow.as_ptr().add(4)),
                                    st0,
                                    targets_ptr.add(base + tz0),
                                    &nc,
                                ));
                                next_active |= u64::from(m0 > VISIBLE) << tz0;
                                next_fresh_sleep |= u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0;
                            }
                        }

                        // Awake cells receiving a deposit.
                        let mut awake_dep = deposited & active;
                        while awake_dep != 0 {
                            let tz0 = awake_dep.trailing_zeros() as usize;
                            awake_dep &= awake_dep - 1;
                            if awake_dep != 0 {
                                let tz1 = awake_dep.trailing_zeros() as usize;
                                awake_dep &= awake_dep - 1;
                                let m0 = vmaxvq_f32(deposit_cell_neon(
                                    states_ptr.add(base + tz0),
                                    targets_ptr.add(base + tz0),
                                    &nc,
                                ));
                                let m1 = vmaxvq_f32(deposit_cell_neon(
                                    states_ptr.add(base + tz1),
                                    targets_ptr.add(base + tz1),
                                    &nc,
                                ));
                                next_active |= (u64::from(m0 > VISIBLE) << tz0)
                                    | (u64::from(m1 > VISIBLE) << tz1);
                                next_fresh_sleep |= (u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0)
                                    | (u64::from(m1 > 0.0 && m1 <= VISIBLE) << tz1);
                            } else {
                                let m0 = vmaxvq_f32(deposit_cell_neon(
                                    states_ptr.add(base + tz0),
                                    targets_ptr.add(base + tz0),
                                    &nc,
                                ));
                                next_active |= u64::from(m0 > VISIBLE) << tz0;
                                next_fresh_sleep |= u64::from(m0 > 0.0 && m0 <= VISIBLE) << tz0;
                            }
                        }

                        // Pass 2: Emit guaranteed-visible cells in strictly ascending order!
                        let mut vis_mask = next_active;
                        while vis_mask != 0 {
                            let tz0 = vis_mask.trailing_zeros() as usize;
                            vis_mask &= vis_mask - 1;
                            let c0 = base + tz0;
                            if vis_mask != 0 {
                                let tz1 = vis_mask.trailing_zeros() as usize;
                                vis_mask &= vis_mask - 1;
                                emit_visible_pair_neon(
                                    states_ptr,
                                    c0,
                                    base + tz1,
                                    &nc,
                                    vis_ptr.add(vis_len),
                                );
                                vis_len += 2;
                            } else {
                                emit_visible_single_neon(
                                    states_ptr,
                                    c0,
                                    &nc,
                                    vis_ptr.add(vis_len),
                                );
                                vis_len += 1;
                            }
                        }
                    }
                }

                *fresh_ptr.add(word_idx) = next_fresh_sleep;
                *stale_ptr.add(word_idx) = stale_sleep;
                *active_ptr.add(word_idx) = next_active;
            }

            self.visible_cells.set_len(vis_len);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn settle_scalar(&mut self, attack: f32, release: f32) {
        let states = &mut self.states;
        let targets = &mut self.targets;
        let sleep_clock = &mut self.sleep_clock;
        let visible_cells = &mut self.visible_cells;
        let cur_clock = self.decay_clock;

        for word_idx in 0..self.active_bits.len() {
            let active = self.active_bits[word_idx];
            let deposited = self.deposited_bits[word_idx];
            let fresh_sleep = self.fresh_sleep_bits[word_idx];
            if (active | deposited | fresh_sleep) == 0 {
                continue;
            }

            let base = word_idx << 6;
            let mut stale_sleep = self.stale_sleep_bits[word_idx];
            let touched = active | deposited;
            if touched == 0 {
                self.fresh_sleep_bits[word_idx] = 0;
                stale_sleep |= fresh_sleep;
                let mut rem = fresh_sleep;
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    sleep_clock[base + tz] = cur_clock;
                }
                self.stale_sleep_bits[word_idx] = stale_sleep;
                continue;
            }

            self.deposited_bits[word_idx] = 0;
            let untouched_fresh = fresh_sleep & !deposited;
            if untouched_fresh != 0 {
                stale_sleep |= untouched_fresh;
                let mut rem = untouched_fresh;
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    sleep_clock[base + tz] = cur_clock;
                }
            }

            let mut wake_stale = deposited & stale_sleep;
            if wake_stale != 0 {
                stale_sleep &= !wake_stale;
                while wake_stale != 0 {
                    let tz = wake_stale.trailing_zeros() as usize;
                    wake_stale &= wake_stale - 1;
                    let c = base + tz;
                    let elapsed = cur_clock - sleep_clock[c];
                    if elapsed >= SLEEP_DEAD_ELAPSED {
                        states[c].glow = [0.0; 8];
                    } else if elapsed > 0.0 {
                        let factor = crate::fast_math::exp(-elapsed);
                        for g in &mut states[c].glow {
                            let v = *g * factor;
                            *g = if v < DEAD_GLOW { 0.0 } else { v };
                        }
                    }
                }
            }

            let mut next_active = 0u64;
            let mut next_fresh_sleep = 0u64;
            let mut rem = touched;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                let bit = 1u64 << tz;
                rem &= rem - 1;
                let c = base + tz;

                let st = &mut states[c];
                let mut max_g = 0.0f32;
                if (deposited & bit) == 0 {
                    for ng in &mut st.glow {
                        let mut v = *ng * release;
                        if v < DEAD_GLOW {
                            v = 0.0;
                        }
                        *ng = v;
                        if v > max_g {
                            max_g = v;
                        }
                    }
                } else {
                    let tgt = &mut targets[c];
                    for i in 0..8 {
                        let gi = st.glow[i];
                        let ti = st.tone[i];
                        let tgi = tgt.glow[i];
                        let tti = tgt.tone[i];

                        let eased_t = if tgi > 0.0 {
                            ti + (tti - ti) * attack
                        } else {
                            ti
                        };
                        st.tone[i] = if gi < VISIBLE { tti } else { eased_t };

                        let rise = gi + (tgi - gi) * attack;
                        let decay = (gi * release).max(tgi);
                        let mut ng = if tgi > gi { rise } else { decay };
                        if ng < DEAD_GLOW {
                            ng = 0.0;
                        }
                        st.glow[i] = ng;
                        if ng > max_g {
                            max_g = ng;
                        }
                    }
                    tgt.glow = [0.0; 8];
                }

                if max_g > VISIBLE {
                    next_active |= bit;
                    push_visible_cell(&st.glow, &st.tone, c as u32, visible_cells);
                } else if max_g > 0.0 {
                    next_fresh_sleep |= bit;
                }
            }

            self.fresh_sleep_bits[word_idx] = next_fresh_sleep;
            self.stale_sleep_bits[word_idx] = stale_sleep;
            self.active_bits[word_idx] = next_active;
        }
    }

    pub fn draw(&self, palette: Palette, area: Rect, buffer: &mut Buffer) {
        let colour_lut = palette.colour_lut();
        if area == buffer.area
            && usize::from(area.width) == self.cols
            && usize::from(area.height) == self.rows
        {
            let content = &mut buffer.content;
            assert!(content.len() >= self.cols * self.rows);
            for &vc in &self.visible_cells {
                let idx = vc.index as usize;
                let lut_idx = usize::from(vc.tone_idx) * GLOW_LUT_LEN + usize::from(vc.glow_idx);
                // SAFETY: `vc.index < self.cols * self.rows <= content.len()` and
                // `vc.tone_idx <= 32`, `vc.glow_idx <= 20` so `lut_idx < 693`.
                unsafe {
                    let colour = *colour_lut.get_unchecked(lut_idx);
                    let cell = content.get_unchecked_mut(idx);
                    cell.set_symbol(BRAILLE_STRS.get_unchecked(usize::from(vc.mask)));
                    cell.fg = colour;
                }
            }
            return;
        }

        if self.cols == 0 || area.is_empty() {
            return;
        }
        for &vc in &self.visible_cells {
            let idx = vc.index as usize;
            let row = (idx / self.cols) as u16;
            let col = (idx % self.cols) as u16;
            if col < area.width && row < area.height {
                let position = Position::new(area.x + col, area.y + row);
                if let Some(cell) = buffer.cell_mut(position) {
                    let colour = colour_lut
                        [usize::from(vc.tone_idx) * GLOW_LUT_LEN + usize::from(vc.glow_idx)];
                    cell.set_symbol(BRAILLE_STRS[usize::from(vc.mask)]);
                    cell.fg = colour;
                }
            }
        }
    }

    #[cfg(test)]
    fn cell(&self, column: usize, row: usize) -> Option<(char, f32, f32)> {
        if column >= self.cols || row >= self.rows {
            return None;
        }
        let cell_idx = row * self.cols + column;
        let word = cell_idx >> 6;
        let bit = 1u64 << (cell_idx & 63);
        let factor = if (self.stale_sleep_bits[word] & bit) != 0 {
            let elapsed = self.decay_clock - self.sleep_clock[cell_idx];
            if elapsed >= SLEEP_DEAD_ELAPSED {
                0.0
            } else if elapsed > 0.0 {
                crate::fast_math::exp(-elapsed)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let st = &self.states[cell_idx];
        let mut mask = 0u8;
        let (mut glow, mut squares, mut tone) = (0.0f32, 0.0f32, 0.0f32);
        for (i, &bit_val) in SUBDOT_BITS.iter().enumerate() {
            let mut gi = st.glow[i] * factor;
            if gi < DEAD_GLOW {
                gi = 0.0;
            }
            if gi > VISIBLE {
                mask |= bit_val;
                glow += gi;
                squares += gi * gi;
                tone += gi * st.tone[i];
            }
        }
        (mask != 0).then(|| {
            let symbol = char::from_u32(0x2800 + u32::from(mask)).expect("braille block");
            // Averages favour the brighter dots, without jumping as the brightest one changes.
            (symbol, squares / glow, tone / glow)
        })
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn push_visible_cell(
    glow: &[f32; 8],
    tone: &[f32; 8],
    cell_idx: u32,
    visible_cells: &mut Vec<VisibleCell>,
) {
    let mut mask = 0u8;
    let mut sum_glow = 0.0f32;
    let mut sum_squares = 0.0f32;
    let mut sum_tone = 0.0f32;
    for (i, &bit) in SUBDOT_BITS.iter().enumerate() {
        let g = glow[i];
        if g > VISIBLE {
            mask |= bit;
            sum_glow += g;
            sum_squares += g * g;
            sum_tone += g * tone[i];
        }
    }
    if mask != 0 {
        let avg_glow = sum_squares / sum_glow;
        let avg_tone = sum_tone / sum_glow;
        let glow_idx = ((avg_glow * GLOW_STEPS).ceil() as u8).min(20);
        let tone_idx = ((avg_tone * TONE_STEPS).round() as u8).min(32);
        visible_cells.push(VisibleCell {
            index: cell_idx,
            mask,
            glow_idx,
            tone_idx,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas() -> Canvas {
        let mut canvas = Canvas::default();
        canvas.resize(3, 2);
        canvas
    }

    fn symbols(canvas: &Canvas) -> Vec<Option<char>> {
        (0..2)
            .flat_map(|row| (0..3).map(move |column| (column, row)))
            .map(|(column, row)| canvas.cell(column, row).map(|cell| cell.0))
            .collect()
    }

    #[test]
    fn dots_map_to_braille_positions() {
        let mut canvas = canvas();
        canvas.deposit(0.0, 0.0, 1.0, 0.0);
        canvas.deposit(5.9, 7.9, 1.0, 0.0);
        canvas.settle(1.0, 1.0);
        assert_eq!(
            symbols(&canvas),
            [Some('⠁'), None, None, None, None, Some('⢀')]
        );
    }

    #[test]
    fn deposits_outside_the_canvas_are_ignored() {
        let mut canvas = canvas();
        for (x, y) in [(-0.1, 0.0), (0.0, -0.1), (6.0, 0.0), (0.0, 8.0)] {
            canvas.deposit(x, y, 1.0, 0.0);
        }
        canvas.settle(1.0, 1.0);
        assert!(symbols(&canvas).iter().all(Option::is_none));
    }

    #[test]
    fn dots_ease_in_then_fade_out() {
        let mut canvas = canvas();
        canvas.deposit(0.0, 0.0, 1.0, 0.0);
        canvas.settle(0.03, 1.0);
        let early = canvas.cell(0, 0).unwrap().1;
        canvas.deposit(0.0, 0.0, 1.0, 0.0);
        canvas.settle(0.03, 1.0);
        let later = canvas.cell(0, 0).unwrap().1;
        assert!(early < later && later < 1.0);

        canvas.settle(5.0, 1.0);
        assert!(canvas.cell(0, 0).is_none());
    }

    #[test]
    fn visible_cells_and_grid_size_match_drawn_buffer() {
        let mut canvas = Canvas::default();
        canvas.resize(70, 3); // crosses 64-cell bitset word boundary
        assert_eq!(canvas.grid_size(), (70, 3));
        assert!(canvas.visible_cells().is_empty());

        canvas.deposit(0.0, 0.0, 1.0, 0.25);
        canvas.deposit(130.0, 8.0, 0.8, 0.75); // col 65, row 2 -> cell 2*70+65 = 205
        canvas.deposit(4.0, 0.0, 0.0, 0.5); // zero glow ignored
        canvas.settle(1.0, 1.0);

        let vis = canvas.visible_cells();
        assert_eq!(vis.len(), 2);
        assert!(vis[0].index < vis[1].index);
        assert_eq!(vis[0].index, 0);
        assert_eq!(vis[0].mask, 0x01);
        assert_eq!(vis[1].index, 2 * 70 + 65);
        assert_eq!(vis[1].mask, 0x01);

        // Clipped / offset sub-area draw matches full-area draw on the intersection.
        let full_area = Rect::new(0, 0, 70, 3);
        let mut full_buf = Buffer::empty(full_area);
        canvas.draw(Palette::Aurora, full_area, &mut full_buf);

        let mut offset_buf = Buffer::empty(Rect::new(0, 0, 80, 10));
        let sub_area = Rect::new(5, 2, 70, 3);
        canvas.draw(Palette::Aurora, sub_area, &mut offset_buf);
        assert_eq!(offset_buf[(5, 2)], full_buf[(0, 0)]);
        assert_eq!(offset_buf[(5 + 65, 2 + 2)], full_buf[(65, 2)]);

        // Resize clears visible_cells cleanly, and resizing up reserves full capacity.
        canvas.resize(60, 24);
        assert_eq!(canvas.grid_size(), (60, 24));
        assert!(canvas.visible_cells().is_empty());

        canvas.resize(72, 28);
        assert_eq!(canvas.grid_size(), (72, 28));
        assert!(canvas.visible_cells.capacity() >= 72 * 28 + 2);
        for row in 0..28 {
            for col in 0..72 {
                canvas.deposit((col * 2) as f32, (row * 4) as f32, 1.0, 0.5);
            }
        }
        canvas.settle(1.0, 1.0);
        assert_eq!(canvas.visible_cells().len(), 72 * 28);
    }

    #[test]
    fn lazy_sleep_wakeup_matches_eager_decay() {
        // Verify exact mathematical equivalence of lazy sleep + wakeup across changing trail_secs.
        let dt = 1.0 / 30.0;
        let mut canvas = Canvas::default();
        canvas.resize(2, 1);

        let attack = 1.0 - (-dt / ATTACK_SECS).exp();
        canvas.deposit(0.0, 0.0, 0.5, 0.25);
        canvas.settle(dt, 0.3);
        let mut expected_g = 0.5 * attack;
        for _ in 0..25 {
            canvas.settle(dt, 0.3);
            expected_g *= (-dt / 0.3_f32).exp();
        }
        assert!(expected_g < VISIBLE && expected_g > DEAD_GLOW);
        assert!(canvas.visible_cells().is_empty());

        // Switch trail_secs while sleeping.
        for _ in 0..10 {
            canvas.settle(dt, 0.9);
            expected_g *= (-dt / 0.9_f32).exp();
        }

        // Wake up with a deposit and check glow matches eager simulation within < 1e-6.
        canvas.deposit(0.0, 0.0, 0.8, 0.75);
        canvas.settle(dt, 0.6);
        expected_g += (0.8 - expected_g) * attack;
        let (_, actual_g, actual_t) = canvas.cell(0, 0).expect("woken dot should be visible");
        assert!(
            (actual_g - expected_g).abs() < 1e-6,
            "expected {expected_g}, got {actual_g}"
        );
        assert_eq!(actual_t, 0.75);
    }
}
