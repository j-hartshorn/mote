use ratatui::{
    buffer::Buffer,
    layout::{Position, Rect},
};

use crate::palette::{GLOW_LUT_LEN, Palette};

const DOTS_X: usize = 2;
const DOTS_Y: usize = 4;
const VISIBLE: f32 = 0.06;
const DEAD_GLOW: f32 = 1e-6;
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
pub struct VisibleCell {
    pub index: u32,
    pub mask: u8,
    pub glow_idx: u8,
    pub tone_idx: u8,
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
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
    glows: Vec<[f32; 8]>,
    tones: Vec<[f32; 8]>,
    targets: Vec<CellTarget>,
    active_bits: Vec<u64>,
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
        let cell_count = self.cols * self.rows;
        let word_count = cell_count.div_ceil(64);
        self.glows = vec![[0.0; 8]; cell_count];
        self.tones = vec![[0.0; 8]; cell_count];
        self.targets = vec![CellTarget::default(); cell_count];
        self.active_bits = vec![0; word_count];
        self.deposited_bits = vec![0; word_count];
        self.visible_cells.clear();
        self.visible_cells.reserve(cell_count);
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

    #[inline]
    pub fn deposit(&mut self, x: f32, y: f32, glow: f32, tone: f32) {
        if glow <= 0.0 || x < 0.0 || y < 0.0 || x >= self.width_f || y >= self.height_f {
            return;
        }
        let xi = x as usize;
        let yi = y as usize;
        let cell_idx = (yi >> 2) * self.cols + (xi >> 1);
        let sub = ((yi & 3) << 1) | (xi & 1);
        let target = &mut self.targets[cell_idx];
        if glow > target.glow[sub] {
            target.glow[sub] = glow;
            target.tone[sub] = tone;
            let word = cell_idx >> 6;
            let bit = 1u64 << (cell_idx & 63);
            self.active_bits[word] |= bit;
            self.deposited_bits[word] |= bit;
        }
    }

    /// Eases dots towards what was deposited since the last call, and fades the rest.
    pub fn settle(&mut self, dt: f32, trail_secs: f32) {
        let attack = 1.0 - (-dt / ATTACK_SECS).exp();
        let release = (-dt / trail_secs).exp();
        self.visible_cells.clear();
        let cell_count = self.glows.len();
        if cell_count == 0 {
            return;
        }
        self.visible_cells.reserve(cell_count);

        #[cfg(target_arch = "aarch64")]
        // SAFETY: aarch64 always has NEON; all pointers are in-bounds for `cell_count`
        // (verified by assertions below) and `visible_cells` has capacity >= `cell_count`.
        unsafe {
            self.settle_neon(attack, release);
        }

        #[cfg(not(target_arch = "aarch64"))]
        self.settle_scalar(attack, release);
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn settle_neon(&mut self, attack: f32, release: f32) {
        use core::arch::aarch64::*;

        let cell_count = self.glows.len();
        debug_assert_eq!(self.tones.len(), cell_count);
        debug_assert_eq!(self.targets.len(), cell_count);
        debug_assert!(self.visible_cells.capacity() >= cell_count);

        let glows_ptr = self.glows.as_mut_ptr();
        let tones_ptr = self.tones.as_mut_ptr();
        let targets_ptr = self.targets.as_mut_ptr();
        let vis_ptr = self.visible_cells.as_mut_ptr();
        let mut vis_len = 0usize;

        #[derive(Clone, Copy)]
        struct NeonConsts {
            attack: float32x4_t,
            release: float32x4_t,
            visible: float32x4_t,
            dead: float32x4_t,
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
                zero: vdupq_n_f32(0.0),
                bits0: vld1q_u32([0x01u32, 0x08, 0x02, 0x10].as_ptr()),
                bits1: vld1q_u32([0x04u32, 0x20, 0x40, 0x80].as_ptr()),
                b1248: vld1q_u32([1u32, 2, 4, 8].as_ptr()),
                steps_pair: vld1q_f32([GLOW_STEPS, TONE_STEPS, GLOW_STEPS, TONE_STEPS].as_ptr()),
                max_pair: vld1q_u32([20u32, 32, 20, 32].as_ptr()),
            }
        };

        #[inline(always)]
        unsafe fn sum_cell_seq_neon(
            vg0: float32x4_t,
            vg1: float32x4_t,
            t0: float32x4_t,
            t1: float32x4_t,
            v_zero: float32x4_t,
        ) -> float32x4_t {
            // Exact sequential 0..8 accumulation in [sum_g, sum_sq, sum_tone, 0.0]
            // using two 4x3 NEON transposes (15 NEON instructions, zero scalar extracts).
            // SAFETY: caller guarantees NEON is enabled.
            unsafe {
                let sq0 = vmulq_f32(vg0, vg0);
                let gt0 = vmulq_f32(vg0, t0);
                let a01 = vtrn1q_f32(vg0, sq0);
                let a23 = vtrn2q_f32(vg0, sq0);
                let b01 = vtrn1q_f32(gt0, v_zero);
                let b23 = vtrn2q_f32(gt0, v_zero);
                let r0 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(a01),
                    vreinterpretq_f64_f32(b01),
                ));
                let r1 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(a23),
                    vreinterpretq_f64_f32(b23),
                ));
                let r2 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(a01),
                    vreinterpretq_f64_f32(b01),
                ));
                let r3 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(a23),
                    vreinterpretq_f64_f32(b23),
                ));

                let sq1 = vmulq_f32(vg1, vg1);
                let gt1 = vmulq_f32(vg1, t1);
                let c01 = vtrn1q_f32(vg1, sq1);
                let c23 = vtrn2q_f32(vg1, sq1);
                let d01 = vtrn1q_f32(gt1, v_zero);
                let d23 = vtrn2q_f32(gt1, v_zero);
                let r4 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(c01),
                    vreinterpretq_f64_f32(d01),
                ));
                let r5 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(c23),
                    vreinterpretq_f64_f32(d23),
                ));
                let r6 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(c01),
                    vreinterpretq_f64_f32(d01),
                ));
                let r7 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(c23),
                    vreinterpretq_f64_f32(d23),
                ));

                let acc = vaddq_f32(r0, r1);
                let acc = vaddq_f32(acc, r2);
                let acc = vaddq_f32(acc, r3);
                let acc = vaddq_f32(acc, r4);
                let acc = vaddq_f32(acc, r5);
                let acc = vaddq_f32(acc, r6);
                vaddq_f32(acc, r7)
            }
        }

        #[inline(always)]
        unsafe fn emit_visible_pair_neon(
            glows_ptr: *const [f32; 8],
            tones_ptr: *const [f32; 8],
            c0: usize,
            c1: usize,
            nc: &NeonConsts,
            out: *mut VisibleCell,
        ) {
            // SAFETY: caller guarantees `c0`/`c1` are in-bounds and `out` has 2 writable slots.
            unsafe {
                let gp0 = (*glows_ptr.add(c0)).as_ptr();
                let tp0 = (*tones_ptr.add(c0)).as_ptr();
                let gp1 = (*glows_ptr.add(c1)).as_ptr();
                let tp1 = (*tones_ptr.add(c1)).as_ptr();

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

                let mask0 = vaddvq_u32(vorrq_u32(
                    vandq_u32(vis0a, nc.bits0),
                    vandq_u32(vis0b, nc.bits1),
                )) as u8;
                let mask1 = vaddvq_u32(vorrq_u32(
                    vandq_u32(vis1a, nc.bits0),
                    vandq_u32(vis1b, nc.bits1),
                )) as u8;

                let vg0a = vreinterpretq_f32_u32(vandq_u32(vis0a, vreinterpretq_u32_f32(ng0a)));
                let vg0b = vreinterpretq_f32_u32(vandq_u32(vis0b, vreinterpretq_u32_f32(ng0b)));
                let vg1a = vreinterpretq_f32_u32(vandq_u32(vis1a, vreinterpretq_u32_f32(ng1a)));
                let vg1b = vreinterpretq_f32_u32(vandq_u32(vis1b, vreinterpretq_u32_f32(ng1b)));

                let acc0 = sum_cell_seq_neon(vg0a, vg0b, t0a, t0b, nc.zero);
                let acc1 = sum_cell_seq_neon(vg1a, vg1b, t1a, t1b, nc.zero);

                let st0 = vextq_f32::<1>(acc0, acc0);
                let st1 = vextq_f32::<1>(acc1, acc1);
                let num = vcombine_f32(vget_low_f32(st0), vget_low_f32(st1));
                let den = vcombine_f32(vdup_laneq_f32::<0>(acc0), vdup_laneq_f32::<0>(acc1));
                let scaled = vmulq_f32(vdivq_f32(num, den), nc.steps_pair);

                let ceils = vminq_u32(vcvtq_u32_f32(vrndpq_f32(scaled)), nc.max_pair);
                let rounds = vminq_u32(vcvtq_u32_f32(vrndaq_f32(scaled)), nc.max_pair);

                out.write(VisibleCell {
                    index: c0 as u32,
                    mask: mask0,
                    glow_idx: vgetq_lane_u32::<0>(ceils) as u8,
                    tone_idx: vgetq_lane_u32::<1>(rounds) as u8,
                });
                out.add(1).write(VisibleCell {
                    index: c1 as u32,
                    mask: mask1,
                    glow_idx: vgetq_lane_u32::<2>(ceils) as u8,
                    tone_idx: vgetq_lane_u32::<3>(rounds) as u8,
                });
            }
        }

        #[inline(always)]
        unsafe fn emit_visible_single_neon(
            glows_ptr: *const [f32; 8],
            tones_ptr: *const [f32; 8],
            c: usize,
            nc: &NeonConsts,
            out: *mut VisibleCell,
        ) {
            // SAFETY: caller guarantees `c` is in-bounds and `out` is writable.
            unsafe {
                let gp = (*glows_ptr.add(c)).as_ptr();
                let tp = (*tones_ptr.add(c)).as_ptr();
                let ng0 = vld1q_f32(gp);
                let ng1 = vld1q_f32(gp.add(4));
                let t0 = vld1q_f32(tp);
                let t1 = vld1q_f32(tp.add(4));

                let vis0 = vcgtq_f32(ng0, nc.visible);
                let vis1 = vcgtq_f32(ng1, nc.visible);
                let mask = vaddvq_u32(vorrq_u32(
                    vandq_u32(vis0, nc.bits0),
                    vandq_u32(vis1, nc.bits1),
                )) as u8;
                let vg0 = vreinterpretq_f32_u32(vandq_u32(vis0, vreinterpretq_u32_f32(ng0)));
                let vg1 = vreinterpretq_f32_u32(vandq_u32(vis1, vreinterpretq_u32_f32(ng1)));

                let acc = sum_cell_seq_neon(vg0, vg1, t0, t1, nc.zero);
                let num = vextq_f32::<1>(acc, acc);
                let den = vdupq_laneq_f32::<0>(acc);
                let scaled = vmulq_f32(vdivq_f32(num, den), nc.steps_pair);

                let ceils = vminq_u32(vcvtq_u32_f32(vrndpq_f32(scaled)), nc.max_pair);
                let rounds = vminq_u32(vcvtq_u32_f32(vrndaq_f32(scaled)), nc.max_pair);
                out.write(VisibleCell {
                    index: c as u32,
                    mask,
                    glow_idx: vgetq_lane_u32::<0>(ceils) as u8,
                    tone_idx: vgetq_lane_u32::<1>(rounds) as u8,
                });
            }
        }

        #[inline(always)]
        unsafe fn deposit_cell_from_glow_neon(
            g0: float32x4_t,
            g1: float32x4_t,
            gp: *mut f32,
            tp: *mut f32,
            tgt: *mut CellTarget,
            nc: &NeonConsts,
        ) -> float32x4_t {
            // SAFETY: caller guarantees `gp`, `tp`, and `tgt` point to valid cell buffers.
            unsafe {
                let tgp = (*tgt).glow.as_mut_ptr();
                let ttp = (*tgt).tone.as_ptr();

                let t0 = vld1q_f32(tp);
                let t1 = vld1q_f32(tp.add(4));
                let tg0 = vld1q_f32(tgp);
                let tg1 = vld1q_f32(tgp.add(4));
                let tt0 = vld1q_f32(ttp);
                let tt1 = vld1q_f32(ttp.add(4));

                let eased_t0 = vaddq_f32(t0, vmulq_f32(vsubq_f32(tt0, t0), nc.attack));
                let eased_t1 = vaddq_f32(t1, vmulq_f32(vsubq_f32(tt1, t1), nc.attack));
                let mid_t0 = vbslq_f32(vcgtq_f32(tg0, nc.zero), eased_t0, t0);
                let mid_t1 = vbslq_f32(vcgtq_f32(tg1, nc.zero), eased_t1, t1);
                let nt0 = vbslq_f32(vcltq_f32(g0, nc.visible), tt0, mid_t0);
                let nt1 = vbslq_f32(vcltq_f32(g1, nc.visible), tt1, mid_t1);

                let rise0 = vaddq_f32(g0, vmulq_f32(vsubq_f32(tg0, g0), nc.attack));
                let rise1 = vaddq_f32(g1, vmulq_f32(vsubq_f32(tg1, g1), nc.attack));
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

                vst1q_f32(tp, nt0);
                vst1q_f32(tp.add(4), nt1);
                vst1q_f32(gp, ng0);
                vst1q_f32(gp.add(4), ng1);
                vst1q_f32(tgp, nc.zero);
                vst1q_f32(tgp.add(4), nc.zero);
                vmaxnmq_f32(ng0, ng1)
            }
        }

        #[inline(always)]
        unsafe fn decay_cell_neon(gp: *mut f32, nc: &NeonConsts) -> float32x4_t {
            // SAFETY: caller guarantees `gp` points to 8 valid `f32`s.
            unsafe {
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
        unsafe fn deposit_cell_neon(
            gp: *mut f32,
            tp: *mut f32,
            tgt: *mut CellTarget,
            nc: &NeonConsts,
        ) -> float32x4_t {
            // SAFETY: caller guarantees `gp`, `tp`, and `tgt` point to valid cell buffers.
            unsafe {
                let g0 = vld1q_f32(gp);
                let g1 = vld1q_f32(gp.add(4));
                deposit_cell_from_glow_neon(g0, g1, gp, tp, tgt, nc)
            }
        }

        let words = self.active_bits.len();
        let active_ptr = self.active_bits.as_mut_ptr();
        let dep_ptr = self.deposited_bits.as_mut_ptr();

        let mut saved_glows = [core::mem::MaybeUninit::<[f32; 8]>::uninit(); 24];
        let mut saved_tz = [core::mem::MaybeUninit::<u8>::uninit(); 24];

        // SAFETY: every set bit in `active_bits` / `deposited_bits` corresponds to a valid
        // `cell_idx < cell_count`, and `vis_len <= cell_count <= visible_cells.capacity()`.
        unsafe {
            for word_idx in 0..words {
                let active = *active_ptr.add(word_idx);
                if active == 0 {
                    continue;
                }
                let deposited = *dep_ptr.add(word_idx);
                *dep_ptr.add(word_idx) = 0;

                let base = word_idx << 6;
                let mut alive_mask = 0u64;
                let mut vis_mask = 0u64;

                let dep_count = deposited.count_ones();
                let decay_only = active & !deposited;
                let decay_count = decay_only.count_ones();

                if deposited == 0 {
                    if base + 64 <= cell_count && active.count_ones() >= 20 {
                        // Dense pure-decay block: 4 cells per iteration, 100% branchless.
                        for k in 0..16 {
                            let c = base + (k << 2);
                            let mv0 = decay_cell_neon((*glows_ptr.add(c)).as_mut_ptr(), &nc);
                            let mv1 = decay_cell_neon((*glows_ptr.add(c + 1)).as_mut_ptr(), &nc);
                            let mv2 = decay_cell_neon((*glows_ptr.add(c + 2)).as_mut_ptr(), &nc);
                            let mv3 = decay_cell_neon((*glows_ptr.add(c + 3)).as_mut_ptr(), &nc);
                            let m0123 = vpmaxnmq_f32(vpmaxnmq_f32(mv0, mv1), vpmaxnmq_f32(mv2, mv3));
                            let shift = k << 2;
                            alive_mask |=
                                (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.zero), nc.b1248)) as u64)
                                    << shift;
                            vis_mask |=
                                (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.visible), nc.b1248))
                                    as u64)
                                    << shift;
                        }
                    } else {
                        let mut rem = active;
                        while rem != 0 {
                            let tz0 = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            if rem != 0 {
                                let tz1 = rem.trailing_zeros() as usize;
                                rem &= rem - 1;
                                let mv0 =
                                    decay_cell_neon((*glows_ptr.add(base + tz0)).as_mut_ptr(), &nc);
                                let mv1 =
                                    decay_cell_neon((*glows_ptr.add(base + tz1)).as_mut_ptr(), &nc);
                                let m0 = vmaxvq_f32(mv0);
                                let m1 = vmaxvq_f32(mv1);
                                alive_mask |=
                                    (u64::from(m0 > 0.0) << tz0) | (u64::from(m1 > 0.0) << tz1);
                                vis_mask |= (u64::from(m0 > VISIBLE) << tz0)
                                    | (u64::from(m1 > VISIBLE) << tz1);
                            } else {
                                let mv =
                                    decay_cell_neon((*glows_ptr.add(base + tz0)).as_mut_ptr(), &nc);
                                let max_g = vmaxvq_f32(mv);
                                alive_mask |= u64::from(max_g > 0.0) << tz0;
                                vis_mask |= u64::from(max_g > VISIBLE) << tz0;
                            }
                        }
                    }
                } else if base + 64 <= cell_count && dep_count > 24 {
                    // Dense deposited block: flat 4-cell branchless NEON pass.
                    for k in 0..16 {
                        let c = base + (k << 2);
                        let mv0 = deposit_cell_neon(
                            (*glows_ptr.add(c)).as_mut_ptr(),
                            (*tones_ptr.add(c)).as_mut_ptr(),
                            targets_ptr.add(c),
                            &nc,
                        );
                        let mv1 = deposit_cell_neon(
                            (*glows_ptr.add(c + 1)).as_mut_ptr(),
                            (*tones_ptr.add(c + 1)).as_mut_ptr(),
                            targets_ptr.add(c + 1),
                            &nc,
                        );
                        let mv2 = deposit_cell_neon(
                            (*glows_ptr.add(c + 2)).as_mut_ptr(),
                            (*tones_ptr.add(c + 2)).as_mut_ptr(),
                            targets_ptr.add(c + 2),
                            &nc,
                        );
                        let mv3 = deposit_cell_neon(
                            (*glows_ptr.add(c + 3)).as_mut_ptr(),
                            (*tones_ptr.add(c + 3)).as_mut_ptr(),
                            targets_ptr.add(c + 3),
                            &nc,
                        );
                        let m0123 = vpmaxnmq_f32(vpmaxnmq_f32(mv0, mv1), vpmaxnmq_f32(mv2, mv3));
                        let shift = k << 2;
                        alive_mask |=
                            (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.zero), nc.b1248)) as u64)
                                << shift;
                        vis_mask |=
                            (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.visible), nc.b1248)) as u64)
                                << shift;
                    }
                } else if base + 64 <= cell_count && decay_count >= 20 {
                    // Mixed block with many decaying cells and <= 24 deposited cells:
                    // save pre-decay glows for the few deposited cells, blast all 64 with
                    // flat 4-cell decay_cell_neon (glows-only!), then apply deposited cells.
                    let mut n_saved = 0usize;
                    let mut dep_rem = deposited;
                    while dep_rem != 0 {
                        let tz = dep_rem.trailing_zeros() as usize;
                        dep_rem &= dep_rem - 1;
                        saved_glows
                            .get_unchecked_mut(n_saved)
                            .write(*glows_ptr.add(base + tz));
                        saved_tz.get_unchecked_mut(n_saved).write(tz as u8);
                        n_saved += 1;
                    }

                    for k in 0..16 {
                        let c = base + (k << 2);
                        let mv0 = decay_cell_neon((*glows_ptr.add(c)).as_mut_ptr(), &nc);
                        let mv1 = decay_cell_neon((*glows_ptr.add(c + 1)).as_mut_ptr(), &nc);
                        let mv2 = decay_cell_neon((*glows_ptr.add(c + 2)).as_mut_ptr(), &nc);
                        let mv3 = decay_cell_neon((*glows_ptr.add(c + 3)).as_mut_ptr(), &nc);
                        let m0123 = vpmaxnmq_f32(vpmaxnmq_f32(mv0, mv1), vpmaxnmq_f32(mv2, mv3));
                        let shift = k << 2;
                        alive_mask |=
                            (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.zero), nc.b1248)) as u64)
                                << shift;
                        vis_mask |=
                            (vaddvq_u32(vandq_u32(vcgtq_f32(m0123, nc.visible), nc.b1248)) as u64)
                                << shift;
                    }

                    alive_mask &= !deposited;
                    vis_mask &= !deposited;

                    for i in 0..n_saved {
                        let tz = usize::from(saved_tz.get_unchecked(i).assume_init());
                        let cell_idx = base + tz;
                        let sp = saved_glows.get_unchecked(i).as_ptr().cast::<f32>();
                        let g0 = vld1q_f32(sp);
                        let g1 = vld1q_f32(sp.add(4));
                        let mv = deposit_cell_from_glow_neon(
                            g0,
                            g1,
                            (*glows_ptr.add(cell_idx)).as_mut_ptr(),
                            (*tones_ptr.add(cell_idx)).as_mut_ptr(),
                            targets_ptr.add(cell_idx),
                            &nc,
                        );
                        let max_g = vmaxvq_f32(mv);
                        alive_mask |= u64::from(max_g > 0.0) << tz;
                        vis_mask |= u64::from(max_g > VISIBLE) << tz;
                    }
                } else {
                    // Sparse mixed block: separate branchless decay-only and deposited loops.
                    let mut decay_rem = decay_only;
                    while decay_rem != 0 {
                        let tz0 = decay_rem.trailing_zeros() as usize;
                        decay_rem &= decay_rem - 1;
                        if decay_rem != 0 {
                            let tz1 = decay_rem.trailing_zeros() as usize;
                            decay_rem &= decay_rem - 1;
                            let mv0 =
                                decay_cell_neon((*glows_ptr.add(base + tz0)).as_mut_ptr(), &nc);
                            let mv1 =
                                decay_cell_neon((*glows_ptr.add(base + tz1)).as_mut_ptr(), &nc);
                            let m0 = vmaxvq_f32(mv0);
                            let m1 = vmaxvq_f32(mv1);
                            alive_mask |=
                                (u64::from(m0 > 0.0) << tz0) | (u64::from(m1 > 0.0) << tz1);
                            vis_mask |= (u64::from(m0 > VISIBLE) << tz0)
                                | (u64::from(m1 > VISIBLE) << tz1);
                        } else {
                            let mv =
                                decay_cell_neon((*glows_ptr.add(base + tz0)).as_mut_ptr(), &nc);
                            let max_g = vmaxvq_f32(mv);
                            alive_mask |= u64::from(max_g > 0.0) << tz0;
                            vis_mask |= u64::from(max_g > VISIBLE) << tz0;
                        }
                    }

                    let mut dep_rem = deposited;
                    while dep_rem != 0 {
                        let tz = dep_rem.trailing_zeros() as usize;
                        dep_rem &= dep_rem - 1;
                        let cell_idx = base + tz;
                        let mv = deposit_cell_neon(
                            (*glows_ptr.add(cell_idx)).as_mut_ptr(),
                            (*tones_ptr.add(cell_idx)).as_mut_ptr(),
                            targets_ptr.add(cell_idx),
                            &nc,
                        );
                        let max_g = vmaxvq_f32(mv);
                        alive_mask |= u64::from(max_g > 0.0) << tz;
                        vis_mask |= u64::from(max_g > VISIBLE) << tz;
                    }
                }

                *active_ptr.add(word_idx) = alive_mask;

                // Emit guaranteed-visible cells in strictly ascending row-major order.
                // glows[base..base+64] is hot in L1 cache from the pass right above.
                if vis_mask == u64::MAX {
                    for k in 0..32 {
                        let c0 = base + (k << 1);
                        emit_visible_pair_neon(
                            glows_ptr,
                            tones_ptr,
                            c0,
                            c0 + 1,
                            &nc,
                            vis_ptr.add(vis_len),
                        );
                        vis_len += 2;
                    }
                } else {
                    while vis_mask != 0 {
                        let tz0 = vis_mask.trailing_zeros() as usize;
                        vis_mask &= vis_mask - 1;
                        let c0 = base + tz0;
                        if vis_mask != 0 {
                            let tz1 = vis_mask.trailing_zeros() as usize;
                            vis_mask &= vis_mask - 1;
                            emit_visible_pair_neon(
                                glows_ptr,
                                tones_ptr,
                                c0,
                                base + tz1,
                                &nc,
                                vis_ptr.add(vis_len),
                            );
                            vis_len += 2;
                        } else {
                            emit_visible_single_neon(
                                glows_ptr,
                                tones_ptr,
                                c0,
                                &nc,
                                vis_ptr.add(vis_len),
                            );
                            vis_len += 1;
                        }
                    }
                }
            }

            self.visible_cells.set_len(vis_len);
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn settle_scalar(&mut self, attack: f32, release: f32) {
        let glows = &mut self.glows;
        let tones = &mut self.tones;
        let targets = &mut self.targets;
        let visible_cells = &mut self.visible_cells;

        for (word_idx, (active_word, deposited_word)) in self
            .active_bits
            .iter_mut()
            .zip(self.deposited_bits.iter_mut())
            .enumerate()
        {
            let active = *active_word;
            if active == 0 {
                continue;
            }
            let deposited = *deposited_word;
            *deposited_word = 0;

            let base = word_idx << 6;
            let mut alive_mask = 0u64;
            let mut vis_mask = 0u64;

            let mut decay_rem = active & !deposited;
            while decay_rem != 0 {
                let tz = decay_rem.trailing_zeros() as usize;
                decay_rem &= decay_rem - 1;
                let cell_idx = base + tz;

                let g = &mut glows[cell_idx];
                let mut max_g = 0.0f32;
                for ng in g.iter_mut() {
                    let mut v = *ng * release;
                    if v < DEAD_GLOW {
                        v = 0.0;
                    }
                    *ng = v;
                    if v > max_g {
                        max_g = v;
                    }
                }
                alive_mask |= u64::from(max_g > 0.0) << tz;
                vis_mask |= u64::from(max_g > VISIBLE) << tz;
            }

            let mut dep_rem = deposited;
            while dep_rem != 0 {
                let tz = dep_rem.trailing_zeros() as usize;
                dep_rem &= dep_rem - 1;
                let cell_idx = base + tz;

                let g = &mut glows[cell_idx];
                let t = &mut tones[cell_idx];
                let tgt = &mut targets[cell_idx];

                let mut max_g = 0.0f32;
                for i in 0..8 {
                    let gi = g[i];
                    let ti = t[i];
                    let tgi = tgt.glow[i];
                    let tti = tgt.tone[i];

                    let eased_t = if tgi > 0.0 {
                        ti + (tti - ti) * attack
                    } else {
                        ti
                    };
                    t[i] = if gi < VISIBLE { tti } else { eased_t };

                    let rise = gi + (tgi - gi) * attack;
                    let decay = (gi * release).max(tgi);
                    let mut ng = if tgi > gi { rise } else { decay };
                    if ng < DEAD_GLOW {
                        ng = 0.0;
                    }
                    g[i] = ng;
                    if ng > max_g {
                        max_g = ng;
                    }
                }
                tgt.glow = [0.0; 8];

                alive_mask |= u64::from(max_g > 0.0) << tz;
                vis_mask |= u64::from(max_g > VISIBLE) << tz;
            }

            *active_word = alive_mask;

            while vis_mask != 0 {
                let tz = vis_mask.trailing_zeros() as usize;
                vis_mask &= vis_mask - 1;
                let cell_idx = base + tz;
                push_visible_cell(
                    &glows[cell_idx],
                    &tones[cell_idx],
                    cell_idx as u32,
                    visible_cells,
                );
            }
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
        let g = &self.glows[cell_idx];
        let t = &self.tones[cell_idx];
        let mut mask = 0u8;
        let (mut glow, mut squares, mut tone) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..8 {
            if g[i] > VISIBLE {
                mask |= SUBDOT_BITS[i];
                glow += g[i];
                squares += g[i] * g[i];
                tone += g[i] * t[i];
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
    for i in 0..8 {
        let g = glow[i];
        let vis = g > VISIBLE;
        mask |= if vis { SUBDOT_BITS[i] } else { 0 };
        let vg = if vis { g } else { 0.0 };
        sum_glow += vg;
        sum_squares += vg * vg;
        sum_tone += vg * tone[i];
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
        assert!(canvas.visible_cells.capacity() >= 72 * 28);
        for row in 0..28 {
            for col in 0..72 {
                canvas.deposit((col * 2) as f32, (row * 4) as f32, 1.0, 0.5);
            }
        }
        canvas.settle(1.0, 1.0);
        assert_eq!(canvas.visible_cells().len(), 72 * 28);
    }
}
