// Copyright (C) 2026 Yasvara OS Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! AArch64 NEON FMA polyphase FIR resampling kernels for `f32` audio & `f32` coefficients.
//!
//! Mirrors AOSP `AudioResamplerFirProcess.h`, `AudioResamplerFirProcessNeon.h`, and the
//! float32 processing path of `AudioResamplerDyn.cpp`:
//! - Direct / locked polyphase (`ProcessL`, `interpolate == false`)
//! - Linearly interpolated polyphase (`Process`, `interpolate == true`)
//! - Channel layouts:
//!   - 1-channel (mono -> stereo output with `vol_l`, `vol_r`)
//!   - 2-channel (stereo -> stereo output with `vol_l`, `vol_r`)
//!   - N-channel (3..8+ channels -> N-channel output with `vol_l`)
//! - Accumulating output semantics (`out[c] += ...`), matching `AudioResamplerDyn`.
//! - Portable scalar fallback on non-AArch64 targets for host unit testing.

/// Scale factor converting the 32-bit left-aligned fractional phase bits to `[0.0, 1.0)`.
const PHASE_LERP_SCALE: f32 = 1.0 / 4294967296.0; // 1.0 / (65536.0 * 65536.0)

/// Compute the `[0.0, 1.0)` linear interpolation factor from `phase_frac` and `phase_shift`.
#[inline(always)]
fn compute_lerp_p(phase_frac: u32, phase_shift: u32) -> f32 {
    if phase_shift == 0 || phase_shift >= 32 {
        0.0
    } else {
        (phase_frac.wrapping_shl(32 - phase_shift)) as f32 * PHASE_LERP_SCALE
    }
}

// ============================================================================
// AArch64 NEON FMA Implementation (Cortex-A720 + Cortex-X4, ARMv9.2)
// ============================================================================
#[cfg(target_arch = "aarch64")]
mod arch {
    use core::arch::aarch64::{
        float32x2_t, float32x4_t, vaddq_f32, vaddvq_f32, vdup_n_f32, vdupq_n_f32, vextq_f32,
        vfma_laneq_f32, vfma_n_f32, vfmaq_f32, vfmaq_laneq_f32, vfmaq_n_f32, vld1_f32, vld1q_f32,
        vld2q_f32, vrev64q_f32, vsubq_f32, vst1_f32, vst1q_f32,
    };

    /// Reverse all 4 lanes of a `float32x4_t`: `[a, b, c, d]` -> `[d, c, b, a]`.
    #[inline(always)]
    unsafe fn vrev128q_f32(v: float32x4_t) -> float32x4_t {
        let rev64 = vrev64q_f32(v);
        vextq_f32::<2>(rev64, rev64)
    }

    /// Load and optionally interpolate 4 positive/negative coefficients.
    #[inline(always)]
    unsafe fn load_coefs_4<const INTERP: bool>(
        cp: *const f32,
        cn: *const f32,
        cp1: *const f32,
        cn1: *const f32,
        lerp_p: f32,
    ) -> (float32x4_t, float32x4_t) {
        let mut c_p = vld1q_f32(cp);
        let mut c_n = vld1q_f32(cn);
        if INTERP {
            let c_p1 = vld1q_f32(cp1);
            let c_n1 = vld1q_f32(cn1);
            // Positive: cp + lerp_p * (cp1 - cp)
            c_p = vfmaq_n_f32(c_p, vsubq_f32(c_p1, c_p), lerp_p);
            // Negative: cn1 + lerp_p * (cn - cn1)
            c_n = vfmaq_n_f32(c_n1, vsubq_f32(c_n, c_n1), lerp_p);
        }
        (c_p, c_n)
    }

    /// 1-channel (mono -> stereo) NEON FMA FIR kernel.
    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn process_ch1<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        mut coefs_p: *const f32,
        mut coefs_n: *const f32,
        mut coefs_p1: *const f32,
        mut coefs_n1: *const f32,
        mut s_p: *const f32,
        mut s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
        vol_r: f32,
    ) {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut rem = half_num_coefs;

        // Main unrolled 8-tap loop (2 independent FMA chains to hide latency).
        while rem >= 8 {
            let (cp0, cn0) = load_coefs_4::<INTERP>(coefs_p, coefs_n, coefs_p1, coefs_n1, lerp_p);
            let (cp1, cn1) = load_coefs_4::<INTERP>(
                coefs_p.add(4),
                coefs_n.add(4),
                coefs_p1.add(4),
                coefs_n1.add(4),
                lerp_p,
            );
            coefs_p = coefs_p.add(8);
            coefs_n = coefs_n.add(8);
            if INTERP {
                coefs_p1 = coefs_p1.add(8);
                coefs_n1 = coefs_n1.add(8);
            }

            // s_p points to sample 0; samples 0..-7 reside at [s_p - 7 .. s_p].
            // sp_hi = [s[-3], s[-2], s[-1], s[0]] -> rev -> [s[0], s[-1], s[-2], s[-3]]
            // sp_lo = [s[-7], s[-6], s[-5], s[-4]] -> rev -> [s[-4], s[-5], s[-6], s[-7]]
            let sp_lo = vrev128q_f32(vld1q_f32(s_p.sub(7)));
            let sp_hi = vrev128q_f32(vld1q_f32(s_p.sub(3)));
            let sn_lo = vld1q_f32(s_n);
            let sn_hi = vld1q_f32(s_n.add(4));
            s_p = s_p.sub(8);
            s_n = s_n.add(8);

            acc0 = vfmaq_f32(acc0, sp_hi, cp0);
            acc1 = vfmaq_f32(acc1, sp_lo, cp1);
            acc0 = vfmaq_f32(acc0, sn_lo, cn0);
            acc1 = vfmaq_f32(acc1, sn_hi, cn1);

            rem -= 8;
        }

        // 4-tap remainder.
        if rem >= 4 {
            let (cp0, cn0) = load_coefs_4::<INTERP>(coefs_p, coefs_n, coefs_p1, coefs_n1, lerp_p);
            coefs_p = coefs_p.add(4);
            coefs_n = coefs_n.add(4);
            if INTERP {
                coefs_p1 = coefs_p1.add(4);
                coefs_n1 = coefs_n1.add(4);
            }

            let sp = vrev128q_f32(vld1q_f32(s_p.sub(3)));
            let sn = vld1q_f32(s_n);
            s_p = s_p.sub(4);
            s_n = s_n.add(4);

            acc0 = vfmaq_f32(acc0, sp, cp0);
            acc1 = vfmaq_f32(acc1, sn, cn0);
            rem -= 4;
        }

        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));

        // Scalar tail (0..3 taps).
        for _ in 0..rem {
            let cp = if INTERP {
                let c0 = *coefs_p;
                let c1 = *coefs_p1;
                coefs_p1 = coefs_p1.add(1);
                lerp_p.mul_add(c1 - c0, c0)
            } else {
                *coefs_p
            };
            let cn = if INTERP {
                let c0 = *coefs_n;
                let c1 = *coefs_n1;
                coefs_n1 = coefs_n1.add(1);
                lerp_p.mul_add(c0 - c1, c1)
            } else {
                *coefs_n
            };
            coefs_p = coefs_p.add(1);
            coefs_n = coefs_n.add(1);

            sum = (*s_p).mul_add(cp, sum);
            sum = (*s_n).mul_add(cn, sum);
            s_p = s_p.sub(1);
            s_n = s_n.add(1);
        }

        // Mono -> Stereo accumulation with vol_l, vol_r.
        *out = sum.mul_add(vol_l, *out);
        *out.add(1) = sum.mul_add(vol_r, *out.add(1));
    }

    /// 2-channel (stereo -> stereo) NEON FMA FIR kernel.
    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn process_ch2<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        mut coefs_p: *const f32,
        mut coefs_n: *const f32,
        mut coefs_p1: *const f32,
        mut coefs_n1: *const f32,
        mut s_p: *const f32,
        mut s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
        vol_r: f32,
    ) {
        let mut acc_l0 = vdupq_n_f32(0.0);
        let mut acc_l1 = vdupq_n_f32(0.0);
        let mut acc_r0 = vdupq_n_f32(0.0);
        let mut acc_r1 = vdupq_n_f32(0.0);
        let mut rem = half_num_coefs;

        // Main unrolled 8-frame (16-float) loop using vld2q_f32 deinterleaving.
        while rem >= 8 {
            let (cp0, cn0) = load_coefs_4::<INTERP>(coefs_p, coefs_n, coefs_p1, coefs_n1, lerp_p);
            let (cp1, cn1) = load_coefs_4::<INTERP>(
                coefs_p.add(4),
                coefs_n.add(4),
                coefs_p1.add(4),
                coefs_n1.add(4),
                lerp_p,
            );
            coefs_p = coefs_p.add(8);
            coefs_n = coefs_n.add(8);
            if INTERP {
                coefs_p1 = coefs_p1.add(8);
                coefs_n1 = coefs_n1.add(8);
            }

            // Positive side: 8 stereo frames [s[-7]..s[0]] live at [s_p - 14 .. s_p + 1].
            let sp_lo = vld2q_f32(s_p.sub(14));
            let sp_hi = vld2q_f32(s_p.sub(6));
            let sn_lo = vld2q_f32(s_n);
            let sn_hi = vld2q_f32(s_n.add(8));
            s_p = s_p.sub(16);
            s_n = s_n.add(16);

            let sp_l_hi = vrev128q_f32(sp_hi.0);
            let sp_r_hi = vrev128q_f32(sp_hi.1);
            let sp_l_lo = vrev128q_f32(sp_lo.0);
            let sp_r_lo = vrev128q_f32(sp_lo.1);

            acc_l0 = vfmaq_f32(acc_l0, sn_lo.0, cn0);
            acc_l1 = vfmaq_f32(acc_l1, sn_hi.0, cn1);
            acc_r0 = vfmaq_f32(acc_r0, sn_lo.1, cn0);
            acc_r1 = vfmaq_f32(acc_r1, sn_hi.1, cn1);

            acc_l0 = vfmaq_f32(acc_l0, sp_l_hi, cp0);
            acc_l1 = vfmaq_f32(acc_l1, sp_l_lo, cp1);
            acc_r0 = vfmaq_f32(acc_r0, sp_r_hi, cp0);
            acc_r1 = vfmaq_f32(acc_r1, sp_r_lo, cp1);

            rem -= 8;
        }

        // 4-frame remainder.
        if rem >= 4 {
            let (cp0, cn0) = load_coefs_4::<INTERP>(coefs_p, coefs_n, coefs_p1, coefs_n1, lerp_p);
            coefs_p = coefs_p.add(4);
            coefs_n = coefs_n.add(4);
            if INTERP {
                coefs_p1 = coefs_p1.add(4);
                coefs_n1 = coefs_n1.add(4);
            }

            let sp = vld2q_f32(s_p.sub(6));
            let sn = vld2q_f32(s_n);
            s_p = s_p.sub(8);
            s_n = s_n.add(8);

            acc_l0 = vfmaq_f32(acc_l0, vrev128q_f32(sp.0), cp0);
            acc_r0 = vfmaq_f32(acc_r0, vrev128q_f32(sp.1), cp0);
            acc_l1 = vfmaq_f32(acc_l1, sn.0, cn0);
            acc_r1 = vfmaq_f32(acc_r1, sn.1, cn0);
            rem -= 4;
        }

        let mut sum_l = vaddvq_f32(vaddq_f32(acc_l0, acc_l1));
        let mut sum_r = vaddvq_f32(vaddq_f32(acc_r0, acc_r1));

        // Scalar tail (0..3 frames).
        for _ in 0..rem {
            let cp = if INTERP {
                let c0 = *coefs_p;
                let c1 = *coefs_p1;
                coefs_p1 = coefs_p1.add(1);
                lerp_p.mul_add(c1 - c0, c0)
            } else {
                *coefs_p
            };
            let cn = if INTERP {
                let c0 = *coefs_n;
                let c1 = *coefs_n1;
                coefs_n1 = coefs_n1.add(1);
                lerp_p.mul_add(c0 - c1, c1)
            } else {
                *coefs_n
            };
            coefs_p = coefs_p.add(1);
            coefs_n = coefs_n.add(1);

            sum_l = (*s_p).mul_add(cp, sum_l);
            sum_r = (*s_p.add(1)).mul_add(cp, sum_r);
            sum_l = (*s_n).mul_add(cn, sum_l);
            sum_r = (*s_n.add(1)).mul_add(cn, sum_r);
            s_p = s_p.sub(2);
            s_n = s_n.add(2);
        }

        *out = sum_l.mul_add(vol_l, *out);
        *out.add(1) = sum_r.mul_add(vol_r, *out.add(1));
    }

    /// Specialized 4-channel (quad) NEON FMA FIR kernel using `vfmaq_laneq_f32`.
    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn process_ch4<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        mut coefs_p: *const f32,
        mut coefs_n: *const f32,
        mut coefs_p1: *const f32,
        mut coefs_n1: *const f32,
        mut s_p: *const f32,
        mut s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
    ) {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut rem = half_num_coefs;

        while rem >= 4 {
            let (cp, cn) = load_coefs_4::<INTERP>(coefs_p, coefs_n, coefs_p1, coefs_n1, lerp_p);
            coefs_p = coefs_p.add(4);
            coefs_n = coefs_n.add(4);
            if INTERP {
                coefs_p1 = coefs_p1.add(4);
                coefs_n1 = coefs_n1.add(4);
            }

            acc0 = vfmaq_laneq_f32::<0>(acc0, vld1q_f32(s_p), cp);
            acc1 = vfmaq_laneq_f32::<1>(acc1, vld1q_f32(s_p.sub(4)), cp);
            acc0 = vfmaq_laneq_f32::<2>(acc0, vld1q_f32(s_p.sub(8)), cp);
            acc1 = vfmaq_laneq_f32::<3>(acc1, vld1q_f32(s_p.sub(12)), cp);
            s_p = s_p.sub(16);

            acc0 = vfmaq_laneq_f32::<0>(acc0, vld1q_f32(s_n), cn);
            acc1 = vfmaq_laneq_f32::<1>(acc1, vld1q_f32(s_n.add(4)), cn);
            acc0 = vfmaq_laneq_f32::<2>(acc0, vld1q_f32(s_n.add(8)), cn);
            acc1 = vfmaq_laneq_f32::<3>(acc1, vld1q_f32(s_n.add(12)), cn);
            s_n = s_n.add(16);

            rem -= 4;
        }

        let mut acc = vaddq_f32(acc0, acc1);
        for _ in 0..rem {
            let cp = if INTERP {
                let c0 = *coefs_p;
                let c1 = *coefs_p1;
                coefs_p1 = coefs_p1.add(1);
                lerp_p.mul_add(c1 - c0, c0)
            } else {
                *coefs_p
            };
            let cn = if INTERP {
                let c0 = *coefs_n;
                let c1 = *coefs_n1;
                coefs_n1 = coefs_n1.add(1);
                lerp_p.mul_add(c0 - c1, c1)
            } else {
                *coefs_n
            };
            coefs_p = coefs_p.add(1);
            coefs_n = coefs_n.add(1);

            acc = vfmaq_n_f32(acc, vld1q_f32(s_p), cp);
            acc = vfmaq_n_f32(acc, vld1q_f32(s_n), cn);
            s_p = s_p.sub(4);
            s_n = s_n.add(4);
        }

        let prev = vld1q_f32(out);
        vst1q_f32(out, vfmaq_n_f32(prev, acc, vol_l));
    }

    /// Specialized 6-channel (5.1 surround) NEON FMA FIR kernel (`float32x4_t` + `float32x2_t`).
    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn process_ch6<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        mut coefs_p: *const f32,
        mut coefs_n: *const f32,
        mut coefs_p1: *const f32,
        mut coefs_n1: *const f32,
        mut s_p: *const f32,
        mut s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
    ) {
        let mut acc_lo: float32x4_t = vdupq_n_f32(0.0);
        let mut acc_hi: float32x2_t = vdup_n_f32(0.0);
        let mut rem = half_num_coefs;

        while rem >= 4 {
            let (cp, cn) = load_coefs_4::<INTERP>(coefs_p, coefs_n, coefs_p1, coefs_n1, lerp_p);
            coefs_p = coefs_p.add(4);
            coefs_n = coefs_n.add(4);
            if INTERP {
                coefs_p1 = coefs_p1.add(4);
                coefs_n1 = coefs_n1.add(4);
            }

            // Positive 4 frames (stride 6)
            acc_lo = vfmaq_laneq_f32::<0>(acc_lo, vld1q_f32(s_p), cp);
            acc_hi = vfma_laneq_f32::<0>(acc_hi, vld1_f32(s_p.add(4)), cp);
            acc_lo = vfmaq_laneq_f32::<1>(acc_lo, vld1q_f32(s_p.sub(6)), cp);
            acc_hi = vfma_laneq_f32::<1>(acc_hi, vld1_f32(s_p.sub(2)), cp);
            acc_lo = vfmaq_laneq_f32::<2>(acc_lo, vld1q_f32(s_p.sub(12)), cp);
            acc_hi = vfma_laneq_f32::<2>(acc_hi, vld1_f32(s_p.sub(8)), cp);
            acc_lo = vfmaq_laneq_f32::<3>(acc_lo, vld1q_f32(s_p.sub(18)), cp);
            acc_hi = vfma_laneq_f32::<3>(acc_hi, vld1_f32(s_p.sub(14)), cp);
            s_p = s_p.sub(24);

            // Negative 4 frames (stride 6)
            acc_lo = vfmaq_laneq_f32::<0>(acc_lo, vld1q_f32(s_n), cn);
            acc_hi = vfma_laneq_f32::<0>(acc_hi, vld1_f32(s_n.add(4)), cn);
            acc_lo = vfmaq_laneq_f32::<1>(acc_lo, vld1q_f32(s_n.add(6)), cn);
            acc_hi = vfma_laneq_f32::<1>(acc_hi, vld1_f32(s_n.add(10)), cn);
            acc_lo = vfmaq_laneq_f32::<2>(acc_lo, vld1q_f32(s_n.add(12)), cn);
            acc_hi = vfma_laneq_f32::<2>(acc_hi, vld1_f32(s_n.add(16)), cn);
            acc_lo = vfmaq_laneq_f32::<3>(acc_lo, vld1q_f32(s_n.add(18)), cn);
            acc_hi = vfma_laneq_f32::<3>(acc_hi, vld1_f32(s_n.add(22)), cn);
            s_n = s_n.add(24);

            rem -= 4;
        }

        for _ in 0..rem {
            let cp = if INTERP {
                let c0 = *coefs_p;
                let c1 = *coefs_p1;
                coefs_p1 = coefs_p1.add(1);
                lerp_p.mul_add(c1 - c0, c0)
            } else {
                *coefs_p
            };
            let cn = if INTERP {
                let c0 = *coefs_n;
                let c1 = *coefs_n1;
                coefs_n1 = coefs_n1.add(1);
                lerp_p.mul_add(c0 - c1, c1)
            } else {
                *coefs_n
            };
            coefs_p = coefs_p.add(1);
            coefs_n = coefs_n.add(1);

            acc_lo = vfmaq_n_f32(acc_lo, vld1q_f32(s_p), cp);
            acc_hi = vfma_n_f32(acc_hi, vld1_f32(s_p.add(4)), cp);
            acc_lo = vfmaq_n_f32(acc_lo, vld1q_f32(s_n), cn);
            acc_hi = vfma_n_f32(acc_hi, vld1_f32(s_n.add(4)), cn);
            s_p = s_p.sub(6);
            s_n = s_n.add(6);
        }

        vst1q_f32(out, vfmaq_n_f32(vld1q_f32(out), acc_lo, vol_l));
        vst1_f32(out.add(4), vfma_n_f32(vld1_f32(out.add(4)), acc_hi, vol_l));
    }

    /// General N-channel (3..8+ channels) NEON FMA FIR kernel.
    ///
    /// Loops over 4-channel vector strips in the outer loop so accumulators stay in
    /// NEON registers across all `half_num_coefs` taps without stack spilling or heap allocation.
    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn process_ch_n<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        coefs_p: *const f32,
        coefs_n: *const f32,
        coefs_p1: *const f32,
        coefs_n1: *const f32,
        s_p: *const f32,
        s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
        channels: usize,
    ) {
        if channels == 4 {
            process_ch4::<INTERP>(
                out,
                half_num_coefs,
                coefs_p,
                coefs_n,
                coefs_p1,
                coefs_n1,
                s_p,
                s_n,
                lerp_p,
                vol_l,
            );
            return;
        }
        if channels == 6 {
            process_ch6::<INTERP>(
                out,
                half_num_coefs,
                coefs_p,
                coefs_n,
                coefs_p1,
                coefs_n1,
                s_p,
                s_n,
                lerp_p,
                vol_l,
            );
            return;
        }

        let mut ch = 0usize;

        // Process 4 channels at a time in NEON registers.
        while ch + 4 <= channels {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut cp_ptr = coefs_p;
            let mut cn_ptr = coefs_n;
            let mut cp1_ptr = coefs_p1;
            let mut cn1_ptr = coefs_n1;
            let mut sp_ptr = s_p.add(ch);
            let mut sn_ptr = s_n.add(ch);
            let mut rem = half_num_coefs;

            while rem >= 4 {
                let (cp, cn) =
                    load_coefs_4::<INTERP>(cp_ptr, cn_ptr, cp1_ptr, cn1_ptr, lerp_p);
                cp_ptr = cp_ptr.add(4);
                cn_ptr = cn_ptr.add(4);
                if INTERP {
                    cp1_ptr = cp1_ptr.add(4);
                    cn1_ptr = cn1_ptr.add(4);
                }

                acc0 = vfmaq_laneq_f32::<0>(acc0, vld1q_f32(sp_ptr), cp);
                acc1 = vfmaq_laneq_f32::<1>(acc1, vld1q_f32(sp_ptr.sub(channels)), cp);
                acc0 = vfmaq_laneq_f32::<2>(acc0, vld1q_f32(sp_ptr.sub(channels * 2)), cp);
                acc1 = vfmaq_laneq_f32::<3>(acc1, vld1q_f32(sp_ptr.sub(channels * 3)), cp);
                sp_ptr = sp_ptr.sub(channels * 4);

                acc0 = vfmaq_laneq_f32::<0>(acc0, vld1q_f32(sn_ptr), cn);
                acc1 = vfmaq_laneq_f32::<1>(acc1, vld1q_f32(sn_ptr.add(channels)), cn);
                acc0 = vfmaq_laneq_f32::<2>(acc0, vld1q_f32(sn_ptr.add(channels * 2)), cn);
                acc1 = vfmaq_laneq_f32::<3>(acc1, vld1q_f32(sn_ptr.add(channels * 3)), cn);
                sn_ptr = sn_ptr.add(channels * 4);

                rem -= 4;
            }

            let mut acc = vaddq_f32(acc0, acc1);
            for _ in 0..rem {
                let cp = if INTERP {
                    let c0 = *cp_ptr;
                    let c1 = *cp1_ptr;
                    cp1_ptr = cp1_ptr.add(1);
                    lerp_p.mul_add(c1 - c0, c0)
                } else {
                    *cp_ptr
                };
                let cn = if INTERP {
                    let c0 = *cn_ptr;
                    let c1 = *cn1_ptr;
                    cn1_ptr = cn1_ptr.add(1);
                    lerp_p.mul_add(c0 - c1, c1)
                } else {
                    *cn_ptr
                };
                cp_ptr = cp_ptr.add(1);
                cn_ptr = cn_ptr.add(1);

                acc = vfmaq_n_f32(acc, vld1q_f32(sp_ptr), cp);
                acc = vfmaq_n_f32(acc, vld1q_f32(sn_ptr), cn);
                sp_ptr = sp_ptr.sub(channels);
                sn_ptr = sn_ptr.add(channels);
            }

            let out_ptr = out.add(ch);
            vst1q_f32(out_ptr, vfmaq_n_f32(vld1q_f32(out_ptr), acc, vol_l));
            ch += 4;
        }

        // Process 2 remaining channels with 64-bit NEON if available.
        if ch + 2 <= channels {
            let mut acc = vdup_n_f32(0.0);
            let mut cp_ptr = coefs_p;
            let mut cn_ptr = coefs_n;
            let mut cp1_ptr = coefs_p1;
            let mut cn1_ptr = coefs_n1;
            let mut sp_ptr = s_p.add(ch);
            let mut sn_ptr = s_n.add(ch);

            for _ in 0..half_num_coefs {
                let cp = if INTERP {
                    let c0 = *cp_ptr;
                    let c1 = *cp1_ptr;
                    cp1_ptr = cp1_ptr.add(1);
                    lerp_p.mul_add(c1 - c0, c0)
                } else {
                    *cp_ptr
                };
                let cn = if INTERP {
                    let c0 = *cn_ptr;
                    let c1 = *cn1_ptr;
                    cn1_ptr = cn1_ptr.add(1);
                    lerp_p.mul_add(c0 - c1, c1)
                } else {
                    *cn_ptr
                };
                cp_ptr = cp_ptr.add(1);
                cn_ptr = cn_ptr.add(1);

                acc = vfma_n_f32(acc, vld1_f32(sp_ptr), cp);
                acc = vfma_n_f32(acc, vld1_f32(sn_ptr), cn);
                sp_ptr = sp_ptr.sub(channels);
                sn_ptr = sn_ptr.add(channels);
            }

            let out_ptr = out.add(ch);
            vst1_f32(out_ptr, vfma_n_f32(vld1_f32(out_ptr), acc, vol_l));
            ch += 2;
        }

        // Final single odd channel (if channels is odd).
        if ch < channels {
            let mut acc = 0.0f32;
            let mut cp_ptr = coefs_p;
            let mut cn_ptr = coefs_n;
            let mut cp1_ptr = coefs_p1;
            let mut cn1_ptr = coefs_n1;
            let mut sp_ptr = s_p.add(ch);
            let mut sn_ptr = s_n.add(ch);

            for _ in 0..half_num_coefs {
                let cp = if INTERP {
                    let c0 = *cp_ptr;
                    let c1 = *cp1_ptr;
                    cp1_ptr = cp1_ptr.add(1);
                    lerp_p.mul_add(c1 - c0, c0)
                } else {
                    *cp_ptr
                };
                let cn = if INTERP {
                    let c0 = *cn_ptr;
                    let c1 = *cn1_ptr;
                    cn1_ptr = cn1_ptr.add(1);
                    lerp_p.mul_add(c0 - c1, c1)
                } else {
                    *cn_ptr
                };
                cp_ptr = cp_ptr.add(1);
                cn_ptr = cn_ptr.add(1);

                acc = (*sp_ptr).mul_add(cp, acc);
                acc = (*sn_ptr).mul_add(cn, acc);
                sp_ptr = sp_ptr.sub(channels);
                sn_ptr = sn_ptr.add(channels);
            }

            let out_ptr = out.add(ch);
            *out_ptr = acc.mul_add(vol_l, *out_ptr);
        }
    }
}

// ============================================================================
// Portable Scalar Fallback (Host Tests / Non-AArch64 Targets)
// ============================================================================
#[cfg(not(target_arch = "aarch64"))]
mod arch {
    /// 1-channel (mono -> stereo) scalar FIR kernel.
    #[inline(always)]
    pub unsafe fn process_ch1<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        mut coefs_p: *const f32,
        mut coefs_n: *const f32,
        mut coefs_p1: *const f32,
        mut coefs_n1: *const f32,
        mut s_p: *const f32,
        mut s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
        vol_r: f32,
    ) {
        let mut acc = 0.0f32;
        for _ in 0..half_num_coefs {
            let cp = if INTERP {
                let c0 = *coefs_p;
                let c1 = *coefs_p1;
                coefs_p1 = coefs_p1.add(1);
                lerp_p.mul_add(c1 - c0, c0)
            } else {
                *coefs_p
            };
            let cn = if INTERP {
                let c0 = *coefs_n;
                let c1 = *coefs_n1;
                coefs_n1 = coefs_n1.add(1);
                lerp_p.mul_add(c0 - c1, c1)
            } else {
                *coefs_n
            };
            coefs_p = coefs_p.add(1);
            coefs_n = coefs_n.add(1);

            acc = (*s_p).mul_add(cp, acc);
            acc = (*s_n).mul_add(cn, acc);
            s_p = s_p.sub(1);
            s_n = s_n.add(1);
        }

        *out = acc.mul_add(vol_l, *out);
        *out.add(1) = acc.mul_add(vol_r, *out.add(1));
    }

    /// 2-channel (stereo -> stereo) scalar FIR kernel.
    #[inline(always)]
    pub unsafe fn process_ch2<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        mut coefs_p: *const f32,
        mut coefs_n: *const f32,
        mut coefs_p1: *const f32,
        mut coefs_n1: *const f32,
        mut s_p: *const f32,
        mut s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
        vol_r: f32,
    ) {
        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for _ in 0..half_num_coefs {
            let cp = if INTERP {
                let c0 = *coefs_p;
                let c1 = *coefs_p1;
                coefs_p1 = coefs_p1.add(1);
                lerp_p.mul_add(c1 - c0, c0)
            } else {
                *coefs_p
            };
            let cn = if INTERP {
                let c0 = *coefs_n;
                let c1 = *coefs_n1;
                coefs_n1 = coefs_n1.add(1);
                lerp_p.mul_add(c0 - c1, c1)
            } else {
                *coefs_n
            };
            coefs_p = coefs_p.add(1);
            coefs_n = coefs_n.add(1);

            acc_l = (*s_p).mul_add(cp, acc_l);
            acc_r = (*s_p.add(1)).mul_add(cp, acc_r);
            acc_l = (*s_n).mul_add(cn, acc_l);
            acc_r = (*s_n.add(1)).mul_add(cn, acc_r);
            s_p = s_p.sub(2);
            s_n = s_n.add(2);
        }

        *out = acc_l.mul_add(vol_l, *out);
        *out.add(1) = acc_r.mul_add(vol_r, *out.add(1));
    }

    /// N-channel (3..8+ channels) scalar FIR kernel.
    #[inline(always)]
    pub unsafe fn process_ch_n<const INTERP: bool>(
        out: *mut f32,
        half_num_coefs: usize,
        coefs_p: *const f32,
        coefs_n: *const f32,
        coefs_p1: *const f32,
        coefs_n1: *const f32,
        s_p: *const f32,
        s_n: *const f32,
        lerp_p: f32,
        vol_l: f32,
        channels: usize,
    ) {
        for ch in 0..channels {
            let mut acc = 0.0f32;
            let mut cp_ptr = coefs_p;
            let mut cn_ptr = coefs_n;
            let mut cp1_ptr = coefs_p1;
            let mut cn1_ptr = coefs_n1;
            let mut sp_ptr = s_p.add(ch);
            let mut sn_ptr = s_n.add(ch);

            for _ in 0..half_num_coefs {
                let cp = if INTERP {
                    let c0 = *cp_ptr;
                    let c1 = *cp1_ptr;
                    cp1_ptr = cp1_ptr.add(1);
                    lerp_p.mul_add(c1 - c0, c0)
                } else {
                    *cp_ptr
                };
                let cn = if INTERP {
                    let c0 = *cn_ptr;
                    let c1 = *cn1_ptr;
                    cn1_ptr = cn1_ptr.add(1);
                    lerp_p.mul_add(c0 - c1, c1)
                } else {
                    *cn_ptr
                };
                cp_ptr = cp_ptr.add(1);
                cn_ptr = cn_ptr.add(1);

                acc = (*sp_ptr).mul_add(cp, acc);
                acc = (*sn_ptr).mul_add(cn, acc);
                sp_ptr = sp_ptr.sub(channels);
                sn_ptr = sn_ptr.add(channels);
            }

            let out_ptr = out.add(ch);
            *out_ptr = acc.mul_add(vol_l, *out_ptr);
        }
    }
}

// ============================================================================
// Internal Polyphase Frame & Block Dispatchers
// ============================================================================

#[inline(always)]
unsafe fn fir_frame_impl<const INTERP: bool>(
    impulse: *const f32,
    half_num_coefs: usize,
    phase_wrap: u32,
    phase_frac: u32,
    phase_shift: u32,
    coefs: *const f32,
    out: *mut f32,
    vol_l: f32,
    vol_r: f32,
    channels: usize,
) {
    let index_p = (phase_frac >> phase_shift) as usize;
    let index_n = if INTERP {
        // One's complement index for interpolated negative half, matching AudioResamplerFirProcess.h
        (phase_wrap.wrapping_sub(phase_frac).wrapping_sub(1) >> phase_shift) as usize
    } else {
        (phase_wrap.wrapping_sub(phase_frac) >> phase_shift) as usize
    };

    let coefs_p = coefs.add(index_p * half_num_coefs);
    let coefs_n = coefs.add(index_n * half_num_coefs);
    let coefs_p1 = if INTERP {
        coefs_p.add(half_num_coefs)
    } else {
        coefs_p
    };
    let coefs_n1 = if INTERP {
        coefs_n.add(half_num_coefs)
    } else {
        coefs_n
    };
    let lerp_p = if INTERP {
        compute_lerp_p(phase_frac, phase_shift)
    } else {
        0.0
    };

    let s_p = impulse;
    let s_n = impulse.add(channels);

    match channels {
        1 => arch::process_ch1::<INTERP>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p1,
            coefs_n1,
            s_p,
            s_n,
            lerp_p,
            vol_l,
            vol_r,
        ),
        2 => arch::process_ch2::<INTERP>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p1,
            coefs_n1,
            s_p,
            s_n,
            lerp_p,
            vol_l,
            vol_r,
        ),
        _ => arch::process_ch_n::<INTERP>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p1,
            coefs_n1,
            s_p,
            s_n,
            lerp_p,
            vol_l,
            channels,
        ),
    }
}

#[inline(always)]
unsafe fn fir_block_loop<const INTERP: bool>(
    mut cur_impulse: *const f32,
    half_num_coefs: usize,
    phase_wrap: u32,
    mut cur_phase: u32,
    phase_inc: u32,
    phase_shift: u32,
    coefs: *const f32,
    mut cur_out: *mut f32,
    out_frames: usize,
    vol_l: f32,
    vol_r: f32,
    channels: usize,
) -> (u32, usize) {
    let out_channels = if channels < 2 { 2 } else { channels };
    let wrap64 = phase_wrap as u64;
    let inc64 = phase_inc as u64;
    let mut consumed: usize = 0;

    // Normalize initial phase if caller passed phase_frac >= phase_wrap.
    if cur_phase >= phase_wrap {
        let adv = (cur_phase / phase_wrap) as usize;
        cur_phase %= phase_wrap;
        cur_impulse = cur_impulse.add(adv * channels);
        consumed += adv;
    }

    for _ in 0..out_frames {
        fir_frame_impl::<INTERP>(
            cur_impulse,
            half_num_coefs,
            phase_wrap,
            cur_phase,
            phase_shift,
            coefs,
            cur_out,
            vol_l,
            vol_r,
            channels,
        );

        cur_out = cur_out.add(out_channels);

        let mut next_p = cur_phase as u64 + inc64;
        if next_p >= wrap64 {
            next_p -= wrap64;
            let mut adv: usize = 1;
            if next_p >= wrap64 {
                let extra = (next_p / wrap64) as usize;
                next_p %= wrap64;
                adv += extra;
            }
            cur_impulse = cur_impulse.add(adv * channels);
            consumed += adv;
        }
        cur_phase = next_p as u32;
    }

    (cur_phase, consumed)
}

// ============================================================================
// C FFI Exports
// ============================================================================

/// Resample a block of `out_frames` output frames using the polyphase FIR filter bank.
///
/// Accumulates (`+=`) into `out` (stereo stride for `channels == 1` or `2`, `channels` stride
/// for `channels >= 3`), matching `AudioResamplerDyn<float, float, float>::resample`.
///
/// # Safety
/// - `impulse` must point to a valid sample buffer containing at least `half_num_coefs - 1`
///   frames before `impulse` and `half_num_coefs + consumed_frames` frames after `impulse`.
/// - `coefs` must contain `(num_phases + 1) * half_num_coefs` floats where
///   `num_phases = phase_wrap >> phase_shift`.
/// - `out` must have space for `out_frames * max(2, channels)` floats.
/// - `out_phase_frac` and `out_consumed_frames` may be null or valid writable pointers.
///
/// Returns the number of output frames written (`out_frames` on success, `0` on invalid args).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fir_process_f32_block(
    impulse: *const f32,
    half_num_coefs: usize,
    phase_wrap: u32,
    phase_frac: u32,
    phase_inc: u32,
    phase_shift: u32,
    coefs: *const f32,
    out: *mut f32,
    out_frames: usize,
    vol_l: f32,
    vol_r: f32,
    channels: usize,
    interpolate: bool,
    out_phase_frac: *mut u32,
    out_consumed_frames: *mut usize,
) -> usize {
    if out_frames == 0 {
        if !out_phase_frac.is_null() {
            *out_phase_frac = phase_frac;
        }
        if !out_consumed_frames.is_null() {
            *out_consumed_frames = 0;
        }
        return 0;
    }

    if impulse.is_null()
        || coefs.is_null()
        || out.is_null()
        || half_num_coefs == 0
        || phase_wrap == 0
        || channels == 0
    {
        return 0;
    }

    let (new_phase, consumed) = if interpolate {
        fir_block_loop::<true>(
            impulse,
            half_num_coefs,
            phase_wrap,
            phase_frac,
            phase_inc,
            phase_shift,
            coefs,
            out,
            out_frames,
            vol_l,
            vol_r,
            channels,
        )
    } else {
        fir_block_loop::<false>(
            impulse,
            half_num_coefs,
            phase_wrap,
            phase_frac,
            phase_inc,
            phase_shift,
            coefs,
            out,
            out_frames,
            vol_l,
            vol_r,
            channels,
        )
    };

    if !out_phase_frac.is_null() {
        *out_phase_frac = new_phase;
    }
    if !out_consumed_frames.is_null() {
        *out_consumed_frames = consumed;
    }

    out_frames
}

/// Compute a single polyphase FIR output frame from `impulse` and phase state
/// (`fir<CHANNELS, LOCKED>` equivalent). Accumulates into `out`.
///
/// # Safety
/// Same memory preconditions as [`fir_process_f32_block`] for a single output frame
/// (`phase_frac < phase_wrap`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fir_process_f32_frame(
    impulse: *const f32,
    half_num_coefs: usize,
    phase_wrap: u32,
    phase_frac: u32,
    phase_shift: u32,
    coefs: *const f32,
    out: *mut f32,
    vol_l: f32,
    vol_r: f32,
    channels: usize,
    interpolate: bool,
) {
    if impulse.is_null()
        || coefs.is_null()
        || out.is_null()
        || half_num_coefs == 0
        || phase_wrap == 0
        || channels == 0
    {
        return;
    }

    if interpolate {
        fir_frame_impl::<true>(
            impulse,
            half_num_coefs,
            phase_wrap,
            phase_frac,
            phase_shift,
            coefs,
            out,
            vol_l,
            vol_r,
            channels,
        );
    } else {
        fir_frame_impl::<false>(
            impulse,
            half_num_coefs,
            phase_wrap,
            phase_frac,
            phase_shift,
            coefs,
            out,
            vol_l,
            vol_r,
            channels,
        );
    }
}

/// Direct / locked-phase single-frame FIR kernel (`ProcessL` equivalent).
/// Accumulates into `out`.
///
/// # Safety
/// - `coefs_p`, `coefs_n` must point to at least `half_num_coefs` floats.
/// - `s_p` must have `half_num_coefs - 1` frames valid before it; `s_n` must have
///   `half_num_coefs` frames valid starting at `s_n`.
/// - `out` must have space for `max(2, channels)` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fir_process_l_f32(
    out: *mut f32,
    half_num_coefs: usize,
    coefs_p: *const f32,
    coefs_n: *const f32,
    s_p: *const f32,
    s_n: *const f32,
    vol_l: f32,
    vol_r: f32,
    channels: usize,
) {
    if out.is_null()
        || coefs_p.is_null()
        || coefs_n.is_null()
        || s_p.is_null()
        || s_n.is_null()
        || half_num_coefs == 0
        || channels == 0
    {
        return;
    }

    match channels {
        1 => arch::process_ch1::<false>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p,
            coefs_n,
            s_p,
            s_n,
            0.0,
            vol_l,
            vol_r,
        ),
        2 => arch::process_ch2::<false>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p,
            coefs_n,
            s_p,
            s_n,
            0.0,
            vol_l,
            vol_r,
        ),
        _ => arch::process_ch_n::<false>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p,
            coefs_n,
            s_p,
            s_n,
            0.0,
            vol_l,
            channels,
        ),
    }
}

/// Interpolated-phase single-frame FIR kernel (`Process` equivalent).
/// Accumulates into `out`.
///
/// # Safety
/// - `coefs_p`, `coefs_n`, `coefs_p1`, `coefs_n1` must each point to at least
///   `half_num_coefs` floats.
/// - `s_p` must have `half_num_coefs - 1` frames valid before it; `s_n` must have
///   `half_num_coefs` frames valid starting at `s_n`.
/// - `out` must have space for `max(2, channels)` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fir_process_f32(
    out: *mut f32,
    half_num_coefs: usize,
    coefs_p: *const f32,
    coefs_n: *const f32,
    coefs_p1: *const f32,
    coefs_n1: *const f32,
    s_p: *const f32,
    s_n: *const f32,
    lerp_p: f32,
    vol_l: f32,
    vol_r: f32,
    channels: usize,
) {
    if out.is_null()
        || coefs_p.is_null()
        || coefs_n.is_null()
        || coefs_p1.is_null()
        || coefs_n1.is_null()
        || s_p.is_null()
        || s_n.is_null()
        || half_num_coefs == 0
        || channels == 0
    {
        return;
    }

    match channels {
        1 => arch::process_ch1::<true>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p1,
            coefs_n1,
            s_p,
            s_n,
            lerp_p,
            vol_l,
            vol_r,
        ),
        2 => arch::process_ch2::<true>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p1,
            coefs_n1,
            s_p,
            s_n,
            lerp_p,
            vol_l,
            vol_r,
        ),
        _ => arch::process_ch_n::<true>(
            out,
            half_num_coefs,
            coefs_p,
            coefs_n,
            coefs_p1,
            coefs_n1,
            s_p,
            s_n,
            lerp_p,
            vol_l,
            channels,
        ),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Modified Bessel function of the first kind, order 0: I0(x).
    fn bessel_i0(x: f64) -> f64 {
        let mut sum = 1.0;
        let mut term = 1.0;
        let half_x = 0.5 * x;
        for k in 1..=30 {
            term *= (half_x / k as f64) * (half_x / k as f64);
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        sum
    }

    /// Kaiser beta parameter for a given stopband attenuation in dB.
    fn kaiser_beta(atten_db: f64) -> f64 {
        if atten_db > 50.0 {
            0.1102 * (atten_db - 8.7)
        } else if atten_db >= 21.0 {
            0.5842 * (atten_db - 21.0).powf(0.4) + 0.07886 * (atten_db - 21.0)
        } else {
            0.0
        }
    }

    /// Generate an AOSP-compatible polyphase Kaiser-windowed sinc filter bank.
    ///
    /// Layout: `(num_phases + 1) * half_num_coefs` floats where
    /// `coefs[p * half_num_coefs + i] = h(i + p / num_phases)`.
    /// Normalized for unity DC gain at each polyphase.
    fn build_kaiser_polyphase_bank(
        num_phases: usize,
        half_num_coefs: usize,
        cutoff_norm: f64, // 0.5 for upsampling, < 0.5 * out_sr / in_sr for downsampling
        atten_db: f64,
    ) -> Vec<f32> {
        let beta = kaiser_beta(atten_db);
        let inv_i0_beta = 1.0 / bessel_i0(beta);
        let half_len = half_num_coefs as f64;
        let mut coefs = vec![0.0f64; (num_phases + 1) * half_num_coefs];

        for p in 0..=num_phases {
            let frac = p as f64 / num_phases as f64;
            for i in 0..half_num_coefs {
                let x = i as f64 + frac;
                if x >= half_len {
                    coefs[p * half_num_coefs + i] = 0.0;
                    continue;
                }
                let r = x / half_len;
                let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) * inv_i0_beta;
                let sinc = if x == 0.0 {
                    2.0 * cutoff_norm
                } else {
                    let arg = 2.0 * PI * cutoff_norm * x;
                    arg.sin() / (PI * x)
                };
                coefs[p * half_num_coefs + i] = sinc * win;
            }
        }

        // Normalize each complementary polyphase pair (p, L - p) to exact unity DC gain.
        let mut out = vec![0.0f32; (num_phases + 1) * half_num_coefs];
        for p in 0..=num_phases {
            let q = num_phases - p;
            let mut dc_sum = 0.0;
            for i in 0..half_num_coefs {
                dc_sum += coefs[p * half_num_coefs + i] + coefs[q * half_num_coefs + i];
            }
            let scale = if dc_sum.abs() > 1e-12 { 1.0 / dc_sum } else { 1.0 };
            for i in 0..half_num_coefs {
                out[p * half_num_coefs + i] = (coefs[p * half_num_coefs + i] * scale) as f32;
            }
        }
        out
    }

    /// Compute `(phase_shift, phase_wrap, phase_inc)` matching `AudioResamplerDyn::Constants::set`.
    fn compute_phase_params(
        num_phases: usize,
        in_sr: u32,
        out_sr: u32,
    ) -> (u32, u32, u32) {
        const K_NUM_PHASE_BITS: u32 = 30;
        let lscale = if in_sr / out_sr < 2 {
            num_phases - 1
        } else {
            ((num_phases as u64) * (in_sr as u64) / (out_sr as u64)) as usize
        };
        let mut bits = 0u32;
        let mut v = lscale;
        while v != 0 {
            bits += 1;
            v >>= 1;
        }
        let phase_shift = K_NUM_PHASE_BITS - bits;
        let phase_wrap = (num_phases as u32) << phase_shift;
        let phase_inc = ((phase_wrap as u64) * (in_sr as u64) / (out_sr as u64)) as u32;
        (phase_shift, phase_wrap, phase_inc)
    }

    #[test]
    fn test_dc_preservation_all_channels_and_modes() {
        let half_num_coefs = 16;

        // Locked mode uses L=160 (exact 44100/48000 = 147/160 ratio -> zero fractional phase bits);
        // interpolated mode uses L=127 (fractional phase interpolation active).
        for &(num_phases, interpolate) in &[(160usize, false), (127usize, true)] {
            let coefs = build_kaiser_polyphase_bank(num_phases, half_num_coefs, 0.45, 90.0);
            let (phase_shift, phase_wrap, phase_inc) =
                compute_phase_params(num_phases, 44100, 48000);

            for &channels in &[1usize, 2, 4, 6, 8] {
                let out_frames = 64usize;
                let total_in_frames = half_num_coefs * 2 + out_frames + 16;
                let mut input = vec![0.0f32; total_in_frames * channels];
                let dc_vals: Vec<f32> = (0..channels)
                    .map(|c| 0.2 + 0.1 * c as f32)
                    .collect();

                for f in 0..total_in_frames {
                    for c in 0..channels {
                        input[f * channels + c] = dc_vals[c];
                    }
                }

                let out_channels = channels.max(2);
                let mut out = vec![0.0f32; out_frames * out_channels];
                let vol_l = 0.75f32;
                let vol_r = 0.35f32;

                let mut out_phase = 0u32;
                let mut consumed = 0usize;
                let written = unsafe {
                    fir_process_f32_block(
                        input.as_ptr().add(half_num_coefs * channels),
                        half_num_coefs,
                        phase_wrap,
                        0,
                        phase_inc,
                        phase_shift,
                        coefs.as_ptr(),
                        out.as_mut_ptr(),
                        out_frames,
                        vol_l,
                        vol_r,
                        channels,
                        interpolate,
                        &mut out_phase,
                        &mut consumed,
                    )
                };

                assert_eq!(written, out_frames);
                assert!(out_phase < phase_wrap);

                for f in 0..out_frames {
                    if channels == 1 {
                        let exp_l = dc_vals[0] * vol_l;
                        let exp_r = dc_vals[0] * vol_r;
                        assert!(
                            (out[f * 2] - exp_l).abs() < 1e-4,
                            "ch1 L mismatch (interp={interpolate}): got {}, exp {}",
                            out[f * 2],
                            exp_l
                        );
                        assert!(
                            (out[f * 2 + 1] - exp_r).abs() < 1e-4,
                            "ch1 R mismatch (interp={interpolate}): got {}, exp {}",
                            out[f * 2 + 1],
                            exp_r
                        );
                    } else if channels == 2 {
                        let exp_l = dc_vals[0] * vol_l;
                        let exp_r = dc_vals[1] * vol_r;
                        assert!(
                            (out[f * 2] - exp_l).abs() < 1e-4,
                            "ch2 L mismatch (interp={interpolate})"
                        );
                        assert!(
                            (out[f * 2 + 1] - exp_r).abs() < 1e-4,
                            "ch2 R mismatch (interp={interpolate})"
                        );
                    } else {
                        for c in 0..channels {
                            let exp = dc_vals[c] * vol_l;
                            assert!(
                                (out[f * channels + c] - exp).abs() < 1e-4,
                                "ch{channels}[{c}] mismatch (interp={interpolate}): got {}, exp {}",
                                out[f * channels + c],
                                exp
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_sine_44100_to_48000_upsample() {
        let in_sr = 44100u32;
        let out_sr = 48000u32;
        let freq_hz = 1000.0f64;
        let half_num_coefs = 32usize;
        let out_frames = 480usize;

        // Test both locked (L=160, exact ratio 44100/48000 = 147/160) and interpolated (L=127).
        for &(num_phases, interpolate) in &[(160usize, false), (127usize, true)] {
            let coefs = build_kaiser_polyphase_bank(num_phases, half_num_coefs, 0.46, 96.0);
            let (phase_shift, phase_wrap, phase_inc) =
                compute_phase_params(num_phases, in_sr, out_sr);

            let total_in_frames = half_num_coefs * 2 + out_frames + 32;
            let mut input = vec![0.0f32; total_in_frames * 2];
            for f in 0..total_in_frames {
                let t = (f as f64 - half_num_coefs as f64) / in_sr as f64;
                input[f * 2] = (2.0 * PI * freq_hz * t).sin() as f32;
                input[f * 2 + 1] = (2.0 * PI * (freq_hz * 1.5) * t).cos() as f32;
            }

            let mut out = vec![0.0f32; out_frames * 2];
            let mut out_phase = 0u32;
            let mut consumed = 0usize;

            let written = unsafe {
                fir_process_f32_block(
                    input.as_ptr().add(half_num_coefs * 2),
                    half_num_coefs,
                    phase_wrap,
                    0,
                    phase_inc,
                    phase_shift,
                    coefs.as_ptr(),
                    out.as_mut_ptr(),
                    out_frames,
                    1.0,
                    1.0,
                    2,
                    interpolate,
                    &mut out_phase,
                    &mut consumed,
                )
            };
            assert_eq!(written, out_frames);

            let mut max_err_l = 0.0f64;
            let mut max_err_r = 0.0f64;
            let mut sig_pow = 0.0f64;
            let mut err_pow = 0.0f64;

            for f in 0..out_frames {
                let t = f as f64 / out_sr as f64;
                let ref_l = (2.0 * PI * freq_hz * t).sin();
                let ref_r = (2.0 * PI * (freq_hz * 1.5) * t).cos();
                let el = (out[f * 2] as f64 - ref_l).abs();
                let er = (out[f * 2 + 1] as f64 - ref_r).abs();
                max_err_l = max_err_l.max(el);
                max_err_r = max_err_r.max(er);
                sig_pow += ref_l * ref_l + ref_r * ref_r;
                err_pow += el * el + er * er;
            }

            let snr_db = 10.0 * (sig_pow / err_pow.max(1e-20)).log10();
            assert!(
                max_err_l < 1e-3 && max_err_r < 1e-3,
                "44.1k->48k (L={num_phases}, interp={interpolate}) max err too high: L={max_err_l}, R={max_err_r}"
            );
            assert!(
                snr_db > 70.0,
                "44.1k->48k (L={num_phases}, interp={interpolate}) SNR too low: {snr_db:.2} dB"
            );
        }
    }

    #[test]
    fn test_sine_48000_to_44100_downsample() {
        let in_sr = 48000u32;
        let out_sr = 44100u32;
        let freq_hz = 1000.0f64;
        let half_num_coefs = 32usize;
        let out_frames = 441usize;

        // Test both locked (L=147, exact ratio 48000/44100 = 160/147) and interpolated (L=127).
        for &(num_phases, interpolate) in &[(147usize, false), (127usize, true)] {
            let cutoff = 0.45 * (out_sr as f64 / in_sr as f64);
            let coefs = build_kaiser_polyphase_bank(num_phases, half_num_coefs, cutoff, 96.0);
            let (phase_shift, phase_wrap, phase_inc) =
                compute_phase_params(num_phases, in_sr, out_sr);

            let total_in_frames = half_num_coefs * 2 + (out_frames * 2) + 32;
            let mut input = vec![0.0f32; total_in_frames];
            for f in 0..total_in_frames {
                let t = (f as f64 - half_num_coefs as f64) / in_sr as f64;
                input[f] = (2.0 * PI * freq_hz * t).sin() as f32;
            }

            let mut out = vec![0.0f32; out_frames * 2];
            let mut out_phase = 0u32;
            let mut consumed = 0usize;

            let written = unsafe {
                fir_process_f32_block(
                    input.as_ptr().add(half_num_coefs),
                    half_num_coefs,
                    phase_wrap,
                    0,
                    phase_inc,
                    phase_shift,
                    coefs.as_ptr(),
                    out.as_mut_ptr(),
                    out_frames,
                    1.0,
                    0.5,
                    1,
                    interpolate,
                    &mut out_phase,
                    &mut consumed,
                )
            };
            assert_eq!(written, out_frames);

            let mut max_err = 0.0f64;
            let mut sig_pow = 0.0f64;
            let mut err_pow = 0.0f64;

            for f in 0..out_frames {
                let t = f as f64 / out_sr as f64;
                let ref_s = (2.0 * PI * freq_hz * t).sin();
                let el = (out[f * 2] as f64 - ref_s).abs();
                let er = (out[f * 2 + 1] as f64 - ref_s * 0.5).abs();
                max_err = max_err.max(el).max(er);
                sig_pow += ref_s * ref_s;
                err_pow += el * el;
            }

            let snr_db = 10.0 * (sig_pow / err_pow.max(1e-20)).log10();
            assert!(
                max_err < 1e-3,
                "48k->44.1k (L={num_phases}, interp={interpolate}) max err too high: {max_err}"
            );
            assert!(
                snr_db > 70.0,
                "48k->44.1k (L={num_phases}, interp={interpolate}) SNR too low: {snr_db:.2} dB"
            );
        }
    }

    #[test]
    fn test_phase_wraparound_and_multi_frame_advance() {
        let num_phases = 128usize;
        let half_num_coefs = 8usize;
        let coefs = build_kaiser_polyphase_bank(num_phases, half_num_coefs, 0.2, 80.0);

        // 192 kHz -> 44.1 kHz (>4x downsampling, multiple input frames consumed per output frame).
        let (phase_shift, phase_wrap, phase_inc) = compute_phase_params(num_phases, 192000, 44100);
        let init_phase = phase_wrap - 1; // Start 1 tick below wraparound boundary.
        let out_frames = 100usize;
        let expected_total = init_phase as u64 + (phase_inc as u64) * (out_frames as u64);
        let expected_consumed = (expected_total / phase_wrap as u64) as usize;
        let expected_phase = (expected_total % phase_wrap as u64) as u32;

        let total_in_frames = half_num_coefs * 2 + expected_consumed + 16;
        let input = vec![1.0f32; total_in_frames * 2];
        let mut out = vec![0.0f32; out_frames * 2];
        let mut out_phase = 0u32;
        let mut consumed = 0usize;

        let written = unsafe {
            fir_process_f32_block(
                input.as_ptr().add(half_num_coefs * 2),
                half_num_coefs,
                phase_wrap,
                init_phase,
                phase_inc,
                phase_shift,
                coefs.as_ptr(),
                out.as_mut_ptr(),
                out_frames,
                1.0,
                1.0,
                2,
                true,
                &mut out_phase,
                &mut consumed,
            )
        };

        assert_eq!(written, out_frames);
        assert_eq!(consumed, expected_consumed);
        assert_eq!(out_phase, expected_phase);
        assert!(out_phase < phase_wrap);
        for &s in &out {
            assert!((s - 1.0).abs() < 1e-4, "DC drift during wraparound: {s}");
        }
    }

    #[test]
    fn test_multichannel_1_2_4_6_independence_and_accumulation() {
        let in_sr = 44100u32;
        let out_sr = 48000u32;
        let num_phases = 127usize;
        let half_num_coefs = 16usize;
        let coefs = build_kaiser_polyphase_bank(num_phases, half_num_coefs, 0.45, 90.0);
        let (phase_shift, phase_wrap, phase_inc) = compute_phase_params(num_phases, in_sr, out_sr);

        for &channels in &[1usize, 2, 4, 6] {
            let out_frames = 128usize;
            let total_in_frames = half_num_coefs * 2 + out_frames + 16;
            let mut input = vec![0.0f32; total_in_frames * channels];

            // Distinct frequency per channel to verify zero channel cross-talk.
            for f in 0..total_in_frames {
                let t = (f as f64 - half_num_coefs as f64) / in_sr as f64;
                for c in 0..channels {
                    let freq = 400.0 + 300.0 * c as f64;
                    input[f * channels + c] = (2.0 * PI * freq * t).sin() as f32;
                }
            }

            let out_channels = channels.max(2);
            let bias = 0.25f32;
            let mut out = vec![bias; out_frames * out_channels];
            let vol_l = 0.8f32;
            let vol_r = 0.4f32;
            let mut out_phase = 0u32;
            let mut consumed = 0usize;

            let written = unsafe {
                fir_process_f32_block(
                    input.as_ptr().add(half_num_coefs * channels),
                    half_num_coefs,
                    phase_wrap,
                    0,
                    phase_inc,
                    phase_shift,
                    coefs.as_ptr(),
                    out.as_mut_ptr(),
                    out_frames,
                    vol_l,
                    vol_r,
                    channels,
                    true,
                    &mut out_phase,
                    &mut consumed,
                )
            };
            assert_eq!(written, out_frames);

            for f in 0..out_frames {
                let t = f as f64 / out_sr as f64;
                if channels == 1 {
                    let ref0 = (2.0 * PI * 400.0 * t).sin() as f32;
                    assert!((out[f * 2] - (bias + ref0 * vol_l)).abs() < 2e-3);
                    assert!((out[f * 2 + 1] - (bias + ref0 * vol_r)).abs() < 2e-3);
                } else if channels == 2 {
                    let ref0 = (2.0 * PI * 400.0 * t).sin() as f32;
                    let ref1 = (2.0 * PI * 700.0 * t).sin() as f32;
                    assert!((out[f * 2] - (bias + ref0 * vol_l)).abs() < 2e-3);
                    assert!((out[f * 2 + 1] - (bias + ref1 * vol_r)).abs() < 2e-3);
                } else {
                    for c in 0..channels {
                        let freq = 400.0 + 300.0 * c as f64;
                        let ref_c = (2.0 * PI * freq * t).sin() as f32;
                        assert!(
                            (out[f * channels + c] - (bias + ref_c * vol_l)).abs() < 2e-3,
                            "ch{channels}[{c}] frame {f} mismatch"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_direct_frame_and_process_l_equivalence() {
        let num_phases = 16usize;
        let half_num_coefs = 10usize; // Non-multiple-of-8 to exercise remainder + scalar tail.
        let coefs = build_kaiser_polyphase_bank(num_phases, half_num_coefs, 0.45, 80.0);
        let (phase_shift, phase_wrap, _) = compute_phase_params(num_phases, 48000, 48000);

        let channels = 6usize;
        let total_in_frames = half_num_coefs * 2 + 4;
        let input: Vec<f32> = (0..total_in_frames * channels)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let impulse = unsafe { input.as_ptr().add(half_num_coefs * channels) };

        // Locked equivalence: fir_process_f32_frame(..., false) == fir_process_l_f32(...)
        let phase_idx = 5u32;
        let phase_frac = phase_idx << phase_shift;
        let mut out_frame = vec![0.0f32; channels];
        let mut out_direct = vec![0.0f32; channels];
        let index_n = ((phase_wrap - phase_frac) >> phase_shift) as usize;

        unsafe {
            fir_process_f32_frame(
                impulse,
                half_num_coefs,
                phase_wrap,
                phase_frac,
                phase_shift,
                coefs.as_ptr(),
                out_frame.as_mut_ptr(),
                0.9,
                0.5,
                channels,
                false,
            );
            fir_process_l_f32(
                out_direct.as_mut_ptr(),
                half_num_coefs,
                coefs.as_ptr().add(phase_idx as usize * half_num_coefs),
                coefs.as_ptr().add(index_n * half_num_coefs),
                impulse,
                impulse.add(channels),
                0.9,
                0.5,
                channels,
            );
        }

        for c in 0..channels {
            assert!((out_frame[c] - out_direct[c]).abs() < 1e-6);
        }
    }
}
