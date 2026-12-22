// Copyright (C) 2026 Yasvara OS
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

//! Polyphase FIR audio resampler kernel for `i16` input -> `i32` (Q4.27) stereo output
//! with `i16` (Q15) symmetric filter coefficients.
//!
//! Matches AOSP `AudioResamplerFirProcess.h` / `AudioResamplerFirProcessNeon.h` fixed-point
//! semantics:
//! - Input samples: `i16` (1-channel mono or 2-channel interleaved stereo).
//! - Filter bank: `(phases + 1) * half_num_coefs` `i16` Q15 coefficients (odd-length symmetric).
//! - Volume gains `vol_l`, `vol_r`: `i32` in U4.28 / S3.28 format (unity gain `1.0 = 1 << 28`).
//! - Output buffer: interleaved stereo `i32` in Q4.27 format (`[L, R]` per output frame),
//!   accumulated (mixed) into `out` via saturating addition (`vqadd_s32` / `saturating_add`).
//!   For mono input (`channels == 1`), the filtered mono sample is panned to both L and R using
//!   `vol_l` and `vol_r`.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    int16x8_t, int32x4_t, vaddq_s16, vaddvq_s32, vdupq_n_s16, vdupq_n_s32, vget_high_s16,
    vget_low_s16, vld1_s32, vld1q_s16, vld2q_s16, vmlal_s16, vqadd_s32, vqrdmulh_s32,
    vqrdmulhq_s16, vrev64q_s16, vst1_s32, vsubq_s16,
};

/// Signed saturating rounding doubling multiply high for `i16` (`SQRDMULH` / `vqrdmulhq_s16`).
///
/// Computes `clamp(((a * b * 2) + 2^15) >> 16, i16::MIN, i16::MAX)`.
#[inline(always)]
fn qrdmulh_s16(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        return i16::MAX;
    }
    let prod = (a as i32) * (b as i32);
    (((prod << 1) + (1i32 << 15)) >> 16) as i16
}

/// Signed saturating rounding doubling multiply high for `i32` (`SQRDMULH` / `vqrdmulh_s32`).
///
/// Computes `clamp(((a * b * 2) + 2^31) >> 32, i32::MIN, i32::MAX)`.
/// With `a` in Q1.30 (sum of `i16 * Q15`) and `b` in U4.28 (`1.0 = 1 << 28`),
/// the result is in Q4.27 (`1.0 = 1 << 27`).
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn qrdmulh_s32(a: i32, b: i32) -> i32 {
    if a == i32::MIN && b == i32::MIN {
        return i32::MAX;
    }
    let prod = (a as i64) * (b as i64);
    (((prod << 1) + (1i64 << 31)) >> 32) as i32
}

/// Computes the 15-bit Q15 interpolation fraction `lerp_p` in `[0, 32767]` from `phase` and `shift`.
#[inline(always)]
fn compute_lerp_p(phase: u32, shift: u32) -> i16 {
    if shift == 0 {
        0
    } else {
        (phase.wrapping_shl(32 - shift) >> 17) as i16
    }
}

/// Safe right-shift for `u32` handling `shift == 32`.
#[inline(always)]
fn phase_index(val: u32, shift: u32) -> usize {
    if shift >= 32 {
        0
    } else {
        (val >> shift) as usize
    }
}

// ============================================================================
// AArch64 NEON Kernels (`vmlal_s16` / `vqrdmulh_s32` / `vaddvq_s32`)
// ============================================================================

/// AArch64 NEON direct (locked-phase, `processL`) FIR kernel for mono or stereo `i16`.
///
/// # Safety
/// - `out` must point to at least 2 writable `i32` elements.
/// - `coefs_p` and `coefs_n` must each point to at least `half_num_coefs` readable `i16` elements.
/// - `impulse` must have at least `(half_num_coefs - 1) * CHANNELS` readable `i16` elements before it
///   and `(half_num_coefs + 1) * CHANNELS` readable `i16` elements starting at `impulse`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fir_frame_direct_neon<const CHANNELS: usize>(
    out: *mut i32,
    impulse: *const i16,
    coefs_p: *const i16,
    coefs_n: *const i16,
    half_num_coefs: usize,
    vol_l: i32,
    vol_r: i32,
) {
    let chunks = half_num_coefs / 8;
    let mut accum_l: int32x4_t = vdupq_n_s32(0);
    let mut accum_r: int32x4_t = vdupq_n_s32(0);

    for chunk in 0..chunks {
        let idx = chunk * 8;
        let pos_coef: int16x8_t = vld1q_s16(coefs_p.add(idx));
        let neg_coef: int16x8_t = vld1q_s16(coefs_n.add(idx));

        let s_p = impulse.sub((idx + 7) * CHANNELS);
        let s_n = impulse.add((idx + 1) * CHANNELS);

        if CHANNELS == 1 {
            let pos_samp = vrev64q_s16(vld1q_s16(s_p));
            let neg_samp = vld1q_s16(s_n);

            accum_l = vmlal_s16(accum_l, vget_low_s16(pos_samp), vget_high_s16(pos_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(pos_samp), vget_low_s16(pos_coef));
            accum_l = vmlal_s16(accum_l, vget_low_s16(neg_samp), vget_low_s16(neg_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(neg_samp), vget_high_s16(neg_coef));
        } else {
            let pos_pair = vld2q_s16(s_p);
            let neg_pair = vld2q_s16(s_n);
            let pos_l = vrev64q_s16(pos_pair.0);
            let pos_r = vrev64q_s16(pos_pair.1);

            accum_l = vmlal_s16(accum_l, vget_low_s16(pos_l), vget_high_s16(pos_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(pos_l), vget_low_s16(pos_coef));
            accum_r = vmlal_s16(accum_r, vget_low_s16(pos_r), vget_high_s16(pos_coef));
            accum_r = vmlal_s16(accum_r, vget_high_s16(pos_r), vget_low_s16(pos_coef));

            accum_l = vmlal_s16(accum_l, vget_low_s16(neg_pair.0), vget_low_s16(neg_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(neg_pair.0), vget_high_s16(neg_coef));
            accum_r = vmlal_s16(accum_r, vget_low_s16(neg_pair.1), vget_low_s16(neg_coef));
            accum_r = vmlal_s16(accum_r, vget_high_s16(neg_pair.1), vget_high_s16(neg_coef));
        }
    }

    let mut sum_l: i32 = vaddvq_s32(accum_l);
    let mut sum_r: i32 = if CHANNELS == 2 {
        vaddvq_s32(accum_r)
    } else {
        0
    };

    // Scalar tail for half_num_coefs not divisible by 8.
    for i in (chunks * 8)..half_num_coefs {
        let cp = *coefs_p.add(i) as i32;
        let cn = *coefs_n.add(i) as i32;
        let sp = impulse.sub(i * CHANNELS);
        let sn = impulse.add((i + 1) * CHANNELS);

        sum_l = sum_l.wrapping_add((*sp as i32) * cp + (*sn as i32) * cn);
        if CHANNELS == 2 {
            sum_r = sum_r.wrapping_add((*sp.add(1) as i32) * cp + (*sn.add(1) as i32) * cn);
        }
    }

    if CHANNELS == 1 {
        sum_r = sum_l;
    }

    let sums = [sum_l, sum_r];
    let vols = [vol_l, vol_r];
    let out_accum = vqrdmulh_s32(vld1_s32(sums.as_ptr()), vld1_s32(vols.as_ptr()));
    let out_samp = vqadd_s32(vld1_s32(out), out_accum);
    vst1_s32(out, out_samp);
}

/// AArch64 NEON interpolated (`process`) FIR kernel for mono or stereo `i16`.
///
/// # Safety
/// Same preconditions as [`fir_frame_direct_neon`], plus `coefs_p1` and `coefs_n1` must each
/// point to at least `half_num_coefs` readable `i16` elements.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fir_frame_interp_neon<const CHANNELS: usize>(
    out: *mut i32,
    impulse: *const i16,
    coefs_p: *const i16,
    coefs_n: *const i16,
    coefs_p1: *const i16,
    coefs_n1: *const i16,
    half_num_coefs: usize,
    lerp_p: i16,
    vol_l: i32,
    vol_r: i32,
) {
    let chunks = half_num_coefs / 8;
    let interp_v: int16x8_t = vdupq_n_s16(lerp_p);
    let mut accum_l: int32x4_t = vdupq_n_s32(0);
    let mut accum_r: int32x4_t = vdupq_n_s32(0);

    for chunk in 0..chunks {
        let idx = chunk * 8;
        let mut pos_coef = vld1q_s16(coefs_p.add(idx));
        let mut neg_coef = vld1q_s16(coefs_n.add(idx));
        let mut pos_coef1 = vld1q_s16(coefs_p1.add(idx));
        let neg_coef1 = vld1q_s16(coefs_n1.add(idx));

        // Interpolate coefficients in Q15:
        //   pos = coefsP  + qrdmulh(coefsP1 - coefsP,  lerpP)
        //   neg = coefsN1 + qrdmulh(coefsN  - coefsN1, lerpP)
        pos_coef1 = vsubq_s16(pos_coef1, pos_coef);
        neg_coef = vsubq_s16(neg_coef, neg_coef1);

        pos_coef1 = vqrdmulhq_s16(pos_coef1, interp_v);
        neg_coef = vqrdmulhq_s16(neg_coef, interp_v);

        pos_coef = vaddq_s16(pos_coef, pos_coef1);
        neg_coef = vaddq_s16(neg_coef, neg_coef1);

        let s_p = impulse.sub((idx + 7) * CHANNELS);
        let s_n = impulse.add((idx + 1) * CHANNELS);

        if CHANNELS == 1 {
            let pos_samp = vrev64q_s16(vld1q_s16(s_p));
            let neg_samp = vld1q_s16(s_n);

            accum_l = vmlal_s16(accum_l, vget_low_s16(pos_samp), vget_high_s16(pos_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(pos_samp), vget_low_s16(pos_coef));
            accum_l = vmlal_s16(accum_l, vget_low_s16(neg_samp), vget_low_s16(neg_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(neg_samp), vget_high_s16(neg_coef));
        } else {
            let pos_pair = vld2q_s16(s_p);
            let neg_pair = vld2q_s16(s_n);
            let pos_l = vrev64q_s16(pos_pair.0);
            let pos_r = vrev64q_s16(pos_pair.1);

            accum_l = vmlal_s16(accum_l, vget_low_s16(pos_l), vget_high_s16(pos_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(pos_l), vget_low_s16(pos_coef));
            accum_r = vmlal_s16(accum_r, vget_low_s16(pos_r), vget_high_s16(pos_coef));
            accum_r = vmlal_s16(accum_r, vget_high_s16(pos_r), vget_low_s16(pos_coef));

            accum_l = vmlal_s16(accum_l, vget_low_s16(neg_pair.0), vget_low_s16(neg_coef));
            accum_l = vmlal_s16(accum_l, vget_high_s16(neg_pair.0), vget_high_s16(neg_coef));
            accum_r = vmlal_s16(accum_r, vget_low_s16(neg_pair.1), vget_low_s16(neg_coef));
            accum_r = vmlal_s16(accum_r, vget_high_s16(neg_pair.1), vget_high_s16(neg_coef));
        }
    }

    let mut sum_l: i32 = vaddvq_s32(accum_l);
    let mut sum_r: i32 = if CHANNELS == 2 {
        vaddvq_s32(accum_r)
    } else {
        0
    };

    // Scalar tail for half_num_coefs not divisible by 8.
    for i in (chunks * 8)..half_num_coefs {
        let cp0 = *coefs_p.add(i);
        let cp1 = *coefs_p1.add(i);
        let cn0 = *coefs_n.add(i);
        let cn1 = *coefs_n1.add(i);

        let cp = cp0.wrapping_add(qrdmulh_s16(cp1.wrapping_sub(cp0), lerp_p)) as i32;
        let cn = cn1.wrapping_add(qrdmulh_s16(cn0.wrapping_sub(cn1), lerp_p)) as i32;

        let sp = impulse.sub(i * CHANNELS);
        let sn = impulse.add((i + 1) * CHANNELS);

        sum_l = sum_l.wrapping_add((*sp as i32) * cp + (*sn as i32) * cn);
        if CHANNELS == 2 {
            sum_r = sum_r.wrapping_add((*sp.add(1) as i32) * cp + (*sn.add(1) as i32) * cn);
        }
    }

    if CHANNELS == 1 {
        sum_r = sum_l;
    }

    let sums = [sum_l, sum_r];
    let vols = [vol_l, vol_r];
    let out_accum = vqrdmulh_s32(vld1_s32(sums.as_ptr()), vld1_s32(vols.as_ptr()));
    let out_samp = vqadd_s32(vld1_s32(out), out_accum);
    vst1_s32(out, out_samp);
}

// ============================================================================
// Portable Scalar Fallback (`#[cfg(not(target_arch = "aarch64"))]`)
// ============================================================================

/// Portable bit-exact scalar direct (locked-phase, `processL`) FIR kernel.
#[cfg(not(target_arch = "aarch64"))]
unsafe fn fir_frame_direct_scalar<const CHANNELS: usize>(
    out: *mut i32,
    impulse: *const i16,
    coefs_p: *const i16,
    coefs_n: *const i16,
    half_num_coefs: usize,
    vol_l: i32,
    vol_r: i32,
) {
    let mut sum_l: i32 = 0;
    let mut sum_r: i32 = 0;

    for i in 0..half_num_coefs {
        let cp = *coefs_p.add(i) as i32;
        let cn = *coefs_n.add(i) as i32;
        let sp = impulse.sub(i * CHANNELS);
        let sn = impulse.add((i + 1) * CHANNELS);

        sum_l = sum_l.wrapping_add((*sp as i32) * cp);
        sum_l = sum_l.wrapping_add((*sn as i32) * cn);

        if CHANNELS == 2 {
            sum_r = sum_r.wrapping_add((*sp.add(1) as i32) * cp);
            sum_r = sum_r.wrapping_add((*sn.add(1) as i32) * cn);
        }
    }

    if CHANNELS == 1 {
        sum_r = sum_l;
    }

    let scaled_l = qrdmulh_s32(sum_l, vol_l);
    let scaled_r = qrdmulh_s32(sum_r, vol_r);

    *out = (*out).saturating_add(scaled_l);
    *out.add(1) = (*out.add(1)).saturating_add(scaled_r);
}

/// Portable bit-exact scalar interpolated (`process`) FIR kernel.
#[cfg(not(target_arch = "aarch64"))]
unsafe fn fir_frame_interp_scalar<const CHANNELS: usize>(
    out: *mut i32,
    impulse: *const i16,
    coefs_p: *const i16,
    coefs_n: *const i16,
    coefs_p1: *const i16,
    coefs_n1: *const i16,
    half_num_coefs: usize,
    lerp_p: i16,
    vol_l: i32,
    vol_r: i32,
) {
    let mut sum_l: i32 = 0;
    let mut sum_r: i32 = 0;

    for i in 0..half_num_coefs {
        let cp0 = *coefs_p.add(i);
        let cp1 = *coefs_p1.add(i);
        let cn0 = *coefs_n.add(i);
        let cn1 = *coefs_n1.add(i);

        let cp = cp0.wrapping_add(qrdmulh_s16(cp1.wrapping_sub(cp0), lerp_p)) as i32;
        let cn = cn1.wrapping_add(qrdmulh_s16(cn0.wrapping_sub(cn1), lerp_p)) as i32;

        let sp = impulse.sub(i * CHANNELS);
        let sn = impulse.add((i + 1) * CHANNELS);

        sum_l = sum_l.wrapping_add((*sp as i32) * cp);
        sum_l = sum_l.wrapping_add((*sn as i32) * cn);

        if CHANNELS == 2 {
            sum_r = sum_r.wrapping_add((*sp.add(1) as i32) * cp);
            sum_r = sum_r.wrapping_add((*sn.add(1) as i32) * cn);
        }
    }

    if CHANNELS == 1 {
        sum_r = sum_l;
    }

    let scaled_l = qrdmulh_s32(sum_l, vol_l);
    let scaled_r = qrdmulh_s32(sum_r, vol_r);

    *out = (*out).saturating_add(scaled_l);
    *out.add(1) = (*out.add(1)).saturating_add(scaled_r);
}

// ============================================================================
// Architecture Dispatch Helpers
// ============================================================================

#[inline(always)]
unsafe fn fir_frame_direct<const CHANNELS: usize>(
    out: *mut i32,
    impulse: *const i16,
    coefs: *const i16,
    half_num_coefs: usize,
    phase: u32,
    phase_wrap: u32,
    shift: u32,
    vol_l: i32,
    vol_r: i32,
) {
    let index_p = phase_index(phase, shift);
    let index_n = phase_index(phase_wrap.wrapping_sub(phase), shift);
    let coefs_p = coefs.add(index_p * half_num_coefs);
    let coefs_n = coefs.add(index_n * half_num_coefs);

    #[cfg(target_arch = "aarch64")]
    fir_frame_direct_neon::<CHANNELS>(out, impulse, coefs_p, coefs_n, half_num_coefs, vol_l, vol_r);

    #[cfg(not(target_arch = "aarch64"))]
    fir_frame_direct_scalar::<CHANNELS>(
        out,
        impulse,
        coefs_p,
        coefs_n,
        half_num_coefs,
        vol_l,
        vol_r,
    );
}

#[inline(always)]
unsafe fn fir_frame_interp<const CHANNELS: usize>(
    out: *mut i32,
    impulse: *const i16,
    coefs: *const i16,
    half_num_coefs: usize,
    phase: u32,
    phase_wrap: u32,
    shift: u32,
    vol_l: i32,
    vol_r: i32,
) {
    let index_p = phase_index(phase, shift);
    let index_n = phase_index(phase_wrap.wrapping_sub(phase).wrapping_sub(1), shift);
    let coefs_p = coefs.add(index_p * half_num_coefs);
    let coefs_n = coefs.add(index_n * half_num_coefs);
    let coefs_p1 = coefs_p.add(half_num_coefs);
    let coefs_n1 = coefs_n.add(half_num_coefs);
    let lerp_p = compute_lerp_p(phase, shift);

    #[cfg(target_arch = "aarch64")]
    fir_frame_interp_neon::<CHANNELS>(
        out,
        impulse,
        coefs_p,
        coefs_n,
        coefs_p1,
        coefs_n1,
        half_num_coefs,
        lerp_p,
        vol_l,
        vol_r,
    );

    #[cfg(not(target_arch = "aarch64"))]
    fir_frame_interp_scalar::<CHANNELS>(
        out,
        impulse,
        coefs_p,
        coefs_n,
        coefs_p1,
        coefs_n1,
        half_num_coefs,
        lerp_p,
        vol_l,
        vol_r,
    );
}

/// Core batch loop specialized by `CHANNELS` (1 or 2) and `INTERPOLATE`.
unsafe fn fir_process_loop<const CHANNELS: usize, const INTERPOLATE: bool>(
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    coefs: *const i16,
    half_num_coefs: usize,
    shift: u32,
    phase_wrap: u32,
    phase_inc: u32,
    phase_in_out: *mut u32,
    in_consumed_out: *mut usize,
    vol_l: i32,
    vol_r: i32,
) -> usize {
    let initial_pos = half_num_coefs - 1;
    let max_pos_exclusive = in_frames - half_num_coefs;

    let mut phase = *phase_in_out;
    let mut pos = initial_pos;

    if phase >= phase_wrap {
        let advance = (phase / phase_wrap) as usize;
        pos = pos.saturating_add(advance);
        phase %= phase_wrap;
    }

    let mut produced: usize = 0;
    let wrap_u64 = phase_wrap as u64;
    let inc_u64 = phase_inc as u64;

    while produced < out_frames && pos < max_pos_exclusive {
        let out_ptr = out.add(produced * 2);
        let impulse_ptr = inp.add(pos * CHANNELS);

        if INTERPOLATE {
            fir_frame_interp::<CHANNELS>(
                out_ptr,
                impulse_ptr,
                coefs,
                half_num_coefs,
                phase,
                phase_wrap,
                shift,
                vol_l,
                vol_r,
            );
        } else {
            fir_frame_direct::<CHANNELS>(
                out_ptr,
                impulse_ptr,
                coefs,
                half_num_coefs,
                phase,
                phase_wrap,
                shift,
                vol_l,
                vol_r,
            );
        }

        produced += 1;

        let next_phase = (phase as u64) + inc_u64;
        let step = (next_phase / wrap_u64) as usize;
        phase = (next_phase % wrap_u64) as u32;
        pos = pos.saturating_add(step);
    }

    *phase_in_out = phase;
    if !in_consumed_out.is_null() {
        *in_consumed_out = pos.saturating_sub(initial_pos);
    }
    produced
}

// ============================================================================
// C FFI Exports
// ============================================================================

/// Polyphase FIR resampler for `i16` input -> `i32` (Q4.27) stereo output with `i16` Q15
/// coefficients.
///
/// Accumulates (mixes) up to `out_frames` stereo `i32` frames into `out` using saturating
/// addition, advancing `*phase_in_out` by `phase_inc` modulo `phase_wrap` per output frame.
///
/// `inp` must contain `in_frames` contiguous frames (`in_frames * channels` `i16` samples);
/// the first impulse is centered at frame `half_num_coefs - 1` and processing stops once the
/// impulse position reaches `in_frames - half_num_coefs` (requiring `in_frames >= 2 * half_num_coefs`).
///
/// Returns the number of stereo output frames produced and updates `*phase_in_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_fir_process_i16(
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    coefs: *const i16,
    half_num_coefs: usize,
    shift: u32,
    phase_wrap: u32,
    phase_inc: u32,
    phase_in_out: *mut u32,
    channels: usize,
    vol_l: i32,
    vol_r: i32,
    interpolate: bool,
) -> usize {
    ap_rs_fir_process_i16_ex(
        out,
        out_frames,
        inp,
        in_frames,
        coefs,
        half_num_coefs,
        shift,
        phase_wrap,
        phase_inc,
        phase_in_out,
        core::ptr::null_mut(),
        channels,
        vol_l,
        vol_r,
        interpolate,
    )
}

/// Extended variant of [`ap_rs_fir_process_i16`] that additionally writes the number of
/// consumed input frames to `*in_consumed_out` (when non-null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_fir_process_i16_ex(
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    coefs: *const i16,
    half_num_coefs: usize,
    shift: u32,
    phase_wrap: u32,
    phase_inc: u32,
    phase_in_out: *mut u32,
    in_consumed_out: *mut usize,
    channels: usize,
    vol_l: i32,
    vol_r: i32,
    interpolate: bool,
) -> usize {
    if !in_consumed_out.is_null() {
        *in_consumed_out = 0;
    }
    if out.is_null()
        || inp.is_null()
        || coefs.is_null()
        || phase_in_out.is_null()
        || out_frames == 0
        || half_num_coefs == 0
        || phase_wrap == 0
        || shift > 32
    {
        return 0;
    }
    let min_in_frames = match half_num_coefs.checked_mul(2) {
        Some(v) => v,
        None => return 0,
    };
    if in_frames < min_in_frames {
        return 0;
    }

    match (channels, interpolate) {
        (1, false) => fir_process_loop::<1, false>(
            out,
            out_frames,
            inp,
            in_frames,
            coefs,
            half_num_coefs,
            shift,
            phase_wrap,
            phase_inc,
            phase_in_out,
            in_consumed_out,
            vol_l,
            vol_r,
        ),
        (1, true) => fir_process_loop::<1, true>(
            out,
            out_frames,
            inp,
            in_frames,
            coefs,
            half_num_coefs,
            shift,
            phase_wrap,
            phase_inc,
            phase_in_out,
            in_consumed_out,
            vol_l,
            vol_r,
        ),
        (2, false) => fir_process_loop::<2, false>(
            out,
            out_frames,
            inp,
            in_frames,
            coefs,
            half_num_coefs,
            shift,
            phase_wrap,
            phase_inc,
            phase_in_out,
            in_consumed_out,
            vol_l,
            vol_r,
        ),
        (2, true) => fir_process_loop::<2, true>(
            out,
            out_frames,
            inp,
            in_frames,
            coefs,
            half_num_coefs,
            shift,
            phase_wrap,
            phase_inc,
            phase_in_out,
            in_consumed_out,
            vol_l,
            vol_r,
        ),
        _ => 0,
    }
}

/// Computes a single stereo Q4.27 output frame (accumulated into `out[0..2]`) from an
/// impulse-centered sample pointer, matching `AudioResamplerFirProcess.h::fir()`.
///
/// # Safety
/// `impulse` must have `half_num_coefs - 1` readable frames before it and `half_num_coefs`
/// readable frames after it (`impulse[-(half_num_coefs-1)*channels ..= half_num_coefs*channels]`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_fir_frame_i16(
    out: *mut i32,
    impulse: *const i16,
    coefs: *const i16,
    half_num_coefs: usize,
    phase: u32,
    phase_wrap: u32,
    shift: u32,
    channels: usize,
    vol_l: i32,
    vol_r: i32,
    interpolate: bool,
) {
    if out.is_null()
        || impulse.is_null()
        || coefs.is_null()
        || half_num_coefs == 0
        || phase_wrap == 0
        || shift > 32
    {
        return;
    }
    let phase = phase % phase_wrap;
    match (channels, interpolate) {
        (1, false) => fir_frame_direct::<1>(
            out,
            impulse,
            coefs,
            half_num_coefs,
            phase,
            phase_wrap,
            shift,
            vol_l,
            vol_r,
        ),
        (1, true) => fir_frame_interp::<1>(
            out,
            impulse,
            coefs,
            half_num_coefs,
            phase,
            phase_wrap,
            shift,
            vol_l,
            vol_r,
        ),
        (2, false) => fir_frame_direct::<2>(
            out,
            impulse,
            coefs,
            half_num_coefs,
            phase,
            phase_wrap,
            shift,
            vol_l,
            vol_r,
        ),
        (2, true) => fir_frame_interp::<2>(
            out,
            impulse,
            coefs,
            half_num_coefs,
            phase,
            phase_wrap,
            shift,
            vol_l,
            vol_r,
        ),
        _ => {}
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Unity volume gain in U4.28 (`1.0 == 1 << 28`).
    const UNITY_VOL: i32 = 1 << 28;

    /// Builds a simple symmetric DC-normalized polyphase filter bank where every phase
    /// sums to `32768` (1.0 in Q15) across the positive + negative halves:
    ///   - Phase 0 has `coefs[0][0] = 32767` (unit impulse at tap 0, ~1.0 Q15) and 0 elsewhere.
    ///   - Phase `L` has `coefs[L][0] = 0` (so at phase 0, positive tap 0 = 32767 and negative = 0).
    ///   - Intermediate phases linearly ramp tap 0 from `32767` down to `0` so
    ///     `coefsP[0] + coefsN[0] == 32767` for all phases (linear interpolation filter).
    fn make_linear_interp_bank(phases: usize, half_num_coefs: usize) -> Vec<i16> {
        let mut bank = vec![0i16; (phases + 1) * half_num_coefs];
        for p in 0..=phases {
            // Tap 0 weight = (phases - p) / phases * 32767
            let w = (((phases - p) as i64 * 32767) + (phases as i64 / 2)) / (phases as i64);
            bank[p * half_num_coefs] = w as i16;
        }
        bank
    }

    /// Builds a uniform boxcar filter across all `2 * half_num_coefs` taps whose total sum
    /// equals `32768` (`1.0` in Q15) for every phase (valid for `half_num_coefs == 8` -> 16 taps,
    /// each tap = `2048`).
    fn make_boxcar_bank(phases: usize, half_num_coefs: usize) -> Vec<i16> {
        let total_taps = (2 * half_num_coefs) as i32;
        let tap_val = (32768 / total_taps) as i16;
        vec![tap_val; (phases + 1) * half_num_coefs]
    }

    #[test]
    fn test_fixed_point_dc_scaling_mono_direct() {
        // 16-tap boxcar filter (half_num_coefs = 8), each tap = 2048 -> sum = 32768 (exact 1.0 Q15).
        // Constant DC input = 10000 -> dot product = 10000 * 32768 = 10000 << 15.
        // With unity volume (1 << 28) -> Q4.27 output = 10000 << 12 = 40_960_000.
        let phases = 8usize;
        let shift = 20u32;
        let phase_wrap = (phases as u32) << shift;
        let half_num_coefs = 8usize;
        let coefs = make_boxcar_bank(phases, half_num_coefs);

        let dc: i16 = 10_000;
        let inp = vec![dc; 32];
        let mut out = vec![0i32; 8 * 2];
        let mut phase = 0u32;
        let mut consumed = 0usize;

        let produced = unsafe {
            ap_rs_fir_process_i16_ex(
                out.as_mut_ptr(),
                8,
                inp.as_ptr(),
                inp.len(),
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_wrap, // 1:1 rate
                &mut phase,
                &mut consumed,
                1,
                UNITY_VOL,
                UNITY_VOL / 2,
                false,
            )
        };

        assert_eq!(produced, 8);
        assert_eq!(consumed, 8);
        assert_eq!(phase, 0);

        let expected_l = (dc as i32) << 12;
        let expected_r = (dc as i32) << 11;
        for f in 0..produced {
            assert_eq!(out[f * 2], expected_l, "frame {f} L mismatch");
            assert_eq!(out[f * 2 + 1], expected_r, "frame {f} R mismatch");
        }
    }

    #[test]
    fn test_stereo_channel_separation_and_direct_mode() {
        let phases = 16usize;
        let shift = 16u32;
        let phase_wrap = (phases as u32) << shift;
        let half_num_coefs = 8usize;
        let coefs = make_boxcar_bank(phases, half_num_coefs);

        let in_frames = 32usize;
        let mut inp = vec![0i16; in_frames * 2];
        for f in 0..in_frames {
            inp[f * 2] = 12_000; // Left DC
            inp[f * 2 + 1] = -8_000; // Right DC
        }

        let mut out = vec![0i32; 6 * 2];
        let mut phase = 0u32;

        let produced = unsafe {
            ap_rs_fir_process_i16(
                out.as_mut_ptr(),
                6,
                inp.as_ptr(),
                in_frames,
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_wrap,
                &mut phase,
                2,
                UNITY_VOL,
                UNITY_VOL,
                false,
            )
        };

        assert_eq!(produced, 6);
        for f in 0..produced {
            assert_eq!(out[f * 2], 12_000 << 12);
            assert_eq!(out[f * 2 + 1], -8_000 << 12);
        }
    }

    #[test]
    fn test_interpolated_mode_mono_and_stereo_ramp() {
        // Linear ramp input: x[n] = n * 100 (L), -n * 50 (R).
        // Using a linear-interpolation polyphase bank (L = 8 phases) at fractional phase 0.5
        // between polyphase indices (e.g., 2.5 / 8 = 0.3125 of a sample).
        let phases = 8usize;
        let shift = 20u32;
        let phase_wrap = (phases as u32) << shift;
        let half_num_coefs = 8usize;
        let coefs = make_linear_interp_bank(phases, half_num_coefs);

        // Build stereo ramp of 40 frames
        let in_frames = 40usize;
        let mut inp_stereo = vec![0i16; in_frames * 2];
        let mut inp_mono = vec![0i16; in_frames];
        for f in 0..in_frames {
            let l = (f as i16) * 100;
            let r = -(f as i16) * 50;
            inp_stereo[f * 2] = l;
            inp_stereo[f * 2 + 1] = r;
            inp_mono[f] = l;
        }

        // Non-integer phase increment: 1.5 input frames per output frame, starting at 0.3125 frame.
        let start_phase = (2u32 << shift) + (1u32 << (shift - 1)); // 2.5 / 8 = 0.3125
        let phase_inc = phase_wrap + (phase_wrap / 2); // 1.5x downsample

        let mut out_stereo = vec![0i32; 8 * 2];
        let mut phase_s = start_phase;
        let prod_s = unsafe {
            ap_rs_fir_process_i16(
                out_stereo.as_mut_ptr(),
                8,
                inp_stereo.as_ptr(),
                in_frames,
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_inc,
                &mut phase_s,
                2,
                UNITY_VOL,
                UNITY_VOL,
                true,
            )
        };

        let mut out_mono = vec![0i32; 8 * 2];
        let mut phase_m = start_phase;
        let prod_m = unsafe {
            ap_rs_fir_process_i16(
                out_mono.as_mut_ptr(),
                8,
                inp_mono.as_ptr(),
                in_frames,
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_inc,
                &mut phase_m,
                1,
                UNITY_VOL,
                UNITY_VOL,
                true,
            )
        };

        assert_eq!(prod_s, 8);
        assert_eq!(prod_m, 8);
        assert_eq!(phase_s, phase_m);

        // Verify interpolated value accuracy against ideal continuous ramp:
        // At output frame k, sample position t = (half_num_coefs - 1) + 0.3125 + 1.5 * k.
        // Ideal L(t) = t * 100, scaled to Q4.27 (* 4096) with 32767/32768 bank scale.
        for k in 0..8 {
            let t = (half_num_coefs - 1) as f64 + 0.3125 + 1.5 * (k as f64);
            let ideal_l = (t * 100.0 * (32767.0 / 32768.0) * 4096.0).round() as i32;
            let ideal_r = (-t * 50.0 * (32767.0 / 32768.0) * 4096.0).round() as i32;

            assert!(
                (out_stereo[k * 2] - ideal_l).abs() <= 4096,
                "frame {k} stereo L={} ideal={}",
                out_stereo[k * 2],
                ideal_l
            );
            assert!(
                (out_stereo[k * 2 + 1] - ideal_r).abs() <= 4096,
                "frame {k} stereo R={} ideal={}",
                out_stereo[k * 2 + 1],
                ideal_r
            );
            // Mono L and R must match stereo L when both volumes are UNITY_VOL.
            assert_eq!(out_mono[k * 2], out_stereo[k * 2]);
            assert_eq!(out_mono[k * 2 + 1], out_stereo[k * 2]);
        }
    }

    #[test]
    fn test_saturation_safety_and_mix_accumulation() {
        let phases = 4usize;
        let shift = 20u32;
        let phase_wrap = (phases as u32) << shift;
        let half_num_coefs = 8usize;
        let coefs = make_boxcar_bank(phases, half_num_coefs);

        // Full-scale positive & negative i16 inputs
        let in_frames = 20usize;
        let mut inp = vec![0i16; in_frames * 2];
        for f in 0..in_frames {
            inp[f * 2] = i16::MAX;
            inp[f * 2 + 1] = i16::MIN;
        }

        // Pre-seed output near i32::MAX / i32::MIN to verify saturating accumulation (no wrap!).
        let mut out = vec![i32::MAX - 100, i32::MIN + 100, 0, 0];
        let mut phase = 0u32;

        let produced = unsafe {
            ap_rs_fir_process_i16(
                out.as_mut_ptr(),
                2,
                inp.as_ptr(),
                in_frames,
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_wrap,
                &mut phase,
                2,
                UNITY_VOL,
                UNITY_VOL,
                false,
            )
        };

        assert_eq!(produced, 2);
        // Frame 0 must saturate cleanly rather than wrapping around.
        assert_eq!(out[0], i32::MAX);
        assert_eq!(out[1], i32::MIN);
        // Frame 1 started at 0: exact Q4.27 full-scale values.
        assert_eq!(out[2], (i16::MAX as i32) << 12);
        assert_eq!(out[3], (i16::MIN as i32) << 12);
    }

    #[test]
    fn test_non_multiple_of_8_half_num_coefs_and_edge_guards() {
        // Verify scalar tail path (half_num_coefs = 10 = 8 + 2).
        let phases = 4usize;
        let shift = 20u32;
        let phase_wrap = (phases as u32) << shift;
        let half_num_coefs = 10usize;
        // Single impulse at tap 0 = 16384 (0.5 Q15) for phase 0, 0 elsewhere.
        let mut coefs = vec![0i16; (phases + 1) * half_num_coefs];
        coefs[0] = 16384; // phase 0, tap 0

        let inp = vec![4000i16; 30];
        let mut out = vec![0i32; 2 * 2];
        let mut phase = 0u32;

        let produced = unsafe {
            ap_rs_fir_process_i16(
                out.as_mut_ptr(),
                2,
                inp.as_ptr(),
                inp.len(),
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_wrap,
                &mut phase,
                1,
                UNITY_VOL,
                UNITY_VOL,
                false,
            )
        };

        assert_eq!(produced, 2);
        // 4000 * 0.5 in Q4.27 = 2000 << 12
        assert_eq!(out[0], 2000 << 12);
        assert_eq!(out[1], 2000 << 12);

        // Edge guard: too few input frames (< 2 * half_num_coefs) returns 0 safely.
        let prod_short = unsafe {
            ap_rs_fir_process_i16(
                out.as_mut_ptr(),
                2,
                inp.as_ptr(),
                2 * half_num_coefs - 1,
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_wrap,
                &mut phase,
                1,
                UNITY_VOL,
                UNITY_VOL,
                false,
            )
        };
        assert_eq!(prod_short, 0);

        // Edge guard: unsupported channel count (e.g. 3) returns 0 safely.
        let prod_bad_ch = unsafe {
            ap_rs_fir_process_i16(
                out.as_mut_ptr(),
                2,
                inp.as_ptr(),
                inp.len(),
                coefs.as_ptr(),
                half_num_coefs,
                shift,
                phase_wrap,
                phase_wrap,
                &mut phase,
                3,
                UNITY_VOL,
                UNITY_VOL,
                false,
            )
        };
        assert_eq!(prod_bad_ch, 0);
    }

    #[test]
    fn test_single_frame_ffi_entry() {
        let phases = 8usize;
        let shift = 20u32;
        let phase_wrap = (phases as u32) << shift;
        let half_num_coefs = 8usize;
        let coefs = make_boxcar_bank(phases, half_num_coefs);

        let inp = vec![6000i16; 24];
        let mut out = [0i32; 2];

        unsafe {
            ap_rs_fir_frame_i16(
                out.as_mut_ptr(),
                inp.as_ptr().add(half_num_coefs - 1),
                coefs.as_ptr(),
                half_num_coefs,
                0,
                phase_wrap,
                shift,
                1,
                UNITY_VOL,
                -UNITY_VOL, // phase-inverted right channel
                false,
            );
        }

        assert_eq!(out[0], 6000 << 12);
        assert_eq!(out[1], -(6000 << 12));
    }
}
