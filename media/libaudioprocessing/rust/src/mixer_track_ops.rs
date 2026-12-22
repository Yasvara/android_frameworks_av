// Copyright 2026 Yasvara OS
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! AArch64 NEON-accelerated track-level audio mixer kernels for `libaudioprocessing`
//! (with bit-exact portable scalar fallbacks for host testing and non-AArch64 builds).
//!
//! Targets ARMv9.2 NEON (Snapdragon 8s Gen 4 / SM8735, Cortex-A720 + Cortex-X4).

#![allow(clippy::missing_safety_doc)]

/// Unity gain in U4.12 fixed point (`AudioMixerBase::UNITY_GAIN_INT`).
const UNITY_GAIN_U4_12: i32 = 0x1000;

// ---------------------------------------------------------------------------
// 1. Single active 16-bit stereo track without resampling
// ---------------------------------------------------------------------------

/// Clamp an `i32` sample to signed 16-bit PCM `[-32768, 32767]`.
#[inline(always)]
fn clamp_i16(x: i32) -> i16 {
    if x > i16::MAX as i32 {
        i16::MAX
    } else if x < i16::MIN as i32 {
        i16::MIN
    } else {
        x as i16
    }
}

/// Scalar reference implementation for `ap_rs_one_track_i16_stereo_no_resample`.
///
/// Volume parameters `vol_l`, `vol_r`, `inc_l`, `inc_r` use AOSP's U4.28 fixed-point
/// representation (`AudioMixerBase::TrackBase::prevVolume` / `volumeInc`):
/// - Effective U4.12 gain per frame is `(vol >> 16) as i16` (`0x1000` == unity).
/// - Output sample is `clamp16((sample as i32 * gain_u4_12) >> 12)`.
/// - Volume advances by `inc_l` / `inc_r` after each frame.
#[inline]
unsafe fn one_track_i16_stereo_no_resample_scalar(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    mut vol_l: i32,
    mut vol_r: i32,
    inc_l: i32,
    inc_r: i32,
) {
    for i in 0..frame_count {
        let vl_q12 = (vol_l >> 16) as i16 as i32;
        let vr_q12 = (vol_r >> 16) as i16 as i32;
        let sl = *inp.add(i * 2) as i32;
        let sr = *inp.add(i * 2 + 1) as i32;

        *out.add(i * 2) = clamp_i16(sl.wrapping_mul(vl_q12) >> 12);
        *out.add(i * 2 + 1) = clamp_i16(sr.wrapping_mul(vr_q12) >> 12);

        vol_l = vol_l.wrapping_add(inc_l);
        vol_r = vol_r.wrapping_add(inc_r);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn one_track_i16_stereo_no_resample_neon(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    inc_l: i32,
    inc_r: i32,
) {
    use core::arch::aarch64::*;

    if inc_l == 0 && inc_r == 0 {
        let vl_q12 = (vol_l >> 16) as i16;
        let vr_q12 = (vol_r >> 16) as i16;

        // Fast path: exact unity gain on both channels -> copy.
        if vl_q12 as i32 == UNITY_GAIN_U4_12 && vr_q12 as i32 == UNITY_GAIN_U4_12 {
            core::ptr::copy(inp, out, frame_count * 2);
            return;
        }
        // Fast path: muted on both channels -> zero.
        if vl_q12 == 0 && vr_q12 == 0 {
            core::ptr::write_bytes(out, 0, frame_count * 2);
            return;
        }

        let v_vl = vdup_n_s16(vl_q12);
        let v_vr = vdup_n_s16(vr_q12);

        let mut i = 0usize;
        // Process 8 stereo frames (16 i16 samples) per iteration.
        while i + 8 <= frame_count {
            let in_lr = vld2q_s16(inp.add(i * 2));
            let l_lo = vmull_s16(vget_low_s16(in_lr.0), v_vl);
            let l_hi = vmull_s16(vget_high_s16(in_lr.0), v_vl);
            let r_lo = vmull_s16(vget_low_s16(in_lr.1), v_vr);
            let r_hi = vmull_s16(vget_high_s16(in_lr.1), v_vr);

            let out_l = vcombine_s16(vqshrn_n_s32::<12>(l_lo), vqshrn_n_s32::<12>(l_hi));
            let out_r = vcombine_s16(vqshrn_n_s32::<12>(r_lo), vqshrn_n_s32::<12>(r_hi));
            vst2q_s16(out.add(i * 2), int16x8x2_t(out_l, out_r));
            i += 8;
        }

        // Process 4 stereo frames if remaining.
        if i + 4 <= frame_count {
            let in_lr = vld2_s16(inp.add(i * 2));
            let prod_l = vmull_s16(in_lr.0, v_vl);
            let prod_r = vmull_s16(in_lr.1, v_vr);
            let out_l = vqshrn_n_s32::<12>(prod_l);
            let out_r = vqshrn_n_s32::<12>(prod_r);
            vst2_s16(out.add(i * 2), int16x4x2_t(out_l, out_r));
            i += 4;
        }

        if i < frame_count {
            one_track_i16_stereo_no_resample_scalar(
                out.add(i * 2),
                inp.add(i * 2),
                frame_count - i,
                vol_l,
                vol_r,
                0,
                0,
            );
        }
        return;
    }

    // Ramping path: process 4 stereo frames per iteration.
    let init_l: [i32; 4] = [
        vol_l,
        vol_l.wrapping_add(inc_l),
        vol_l.wrapping_add(inc_l.wrapping_mul(2)),
        vol_l.wrapping_add(inc_l.wrapping_mul(3)),
    ];
    let init_r: [i32; 4] = [
        vol_r,
        vol_r.wrapping_add(inc_r),
        vol_r.wrapping_add(inc_r.wrapping_mul(2)),
        vol_r.wrapping_add(inc_r.wrapping_mul(3)),
    ];

    let mut v_vol_l = vld1q_s32(init_l.as_ptr());
    let mut v_vol_r = vld1q_s32(init_r.as_ptr());
    let v_step_l = vdupq_n_s32(inc_l.wrapping_mul(4));
    let v_step_r = vdupq_n_s32(inc_r.wrapping_mul(4));

    let mut i = 0usize;
    while i + 4 <= frame_count {
        let in_lr = vld2_s16(inp.add(i * 2));
        let vl_q12 = vshrn_n_s32::<16>(v_vol_l);
        let vr_q12 = vshrn_n_s32::<16>(v_vol_r);

        let prod_l = vmull_s16(in_lr.0, vl_q12);
        let prod_r = vmull_s16(in_lr.1, vr_q12);

        let out_l = vqshrn_n_s32::<12>(prod_l);
        let out_r = vqshrn_n_s32::<12>(prod_r);
        vst2_s16(out.add(i * 2), int16x4x2_t(out_l, out_r));

        v_vol_l = vaddq_s32(v_vol_l, v_step_l);
        v_vol_r = vaddq_s32(v_vol_r, v_step_r);
        i += 4;
    }

    if i < frame_count {
        let rem_vol_l = vol_l.wrapping_add(inc_l.wrapping_mul(i as i32));
        let rem_vol_r = vol_r.wrapping_add(inc_r.wrapping_mul(i as i32));
        one_track_i16_stereo_no_resample_scalar(
            out.add(i * 2),
            inp.add(i * 2),
            frame_count - i,
            rem_vol_l,
            rem_vol_r,
            inc_l,
            inc_r,
        );
    }
}

/// Fast-path single active 16-bit stereo track mixer without resampling.
///
/// Supports both constant gain (`inc_l == 0 && inc_r == 0`, with unity-copy and
/// mute-zero fast paths) and per-frame linear volume ramping in U4.28 fixed point
/// (`vol_l`, `vol_r`, `inc_l`, `inc_r`), with signed 16-bit saturation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_one_track_i16_stereo_no_resample(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    inc_l: i32,
    inc_r: i32,
) {
    if out.is_null() || inp.is_null() || frame_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        one_track_i16_stereo_no_resample_neon(out, inp, frame_count, vol_l, vol_r, inc_l, inc_r);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if inc_l == 0 && inc_r == 0 {
            let vl_q12 = (vol_l >> 16) as i16;
            let vr_q12 = (vol_r >> 16) as i16;
            if vl_q12 as i32 == UNITY_GAIN_U4_12 && vr_q12 as i32 == UNITY_GAIN_U4_12 {
                core::ptr::copy(inp, out, frame_count * 2);
                return;
            }
            if vl_q12 == 0 && vr_q12 == 0 {
                core::ptr::write_bytes(out, 0, frame_count * 2);
                return;
            }
        }
        one_track_i16_stereo_no_resample_scalar(out, inp, frame_count, vol_l, vol_r, inc_l, inc_r);
    }
}

// ---------------------------------------------------------------------------
// 2. Haptic f32 scaling & amplitude clamping
// ---------------------------------------------------------------------------

/// Compute the effective symmetric clamp bound matching `ExternalVibrationUtils.cpp`:
/// `clipHapticData` only tightens below `1.0` when `0.0 < max_amplitude < 1.0`.
#[inline(always)]
fn effective_haptic_limit(max_amplitude: f32) -> f32 {
    if max_amplitude.is_nan() || max_amplitude <= 0.0 || max_amplitude >= 1.0 {
        1.0
    } else {
        max_amplitude
    }
}

/// Clamp `x` to `[-limit, limit]`, sanitizing `NaN` to `0.0` so corrupt haptic
/// samples never slam to `±limit` or propagate `NaN` downstream.
#[inline(always)]
fn clamp_f32_num(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else {
        x.min(hi).max(lo)
    }
}

/// Scalar reference implementation for `ap_rs_scale_haptic_f32`.
///
/// Matches AOSP `os::scaleHapticData` (`ExternalVibrationUtils.cpp`):
/// - `scale <= 0.0` or `scale.is_nan()`: mutes (`0.0`).
/// - `0.0 < scale <= 1.0`: linear `clamp(x * scale, -limit, limit)`.
/// - `scale > 1.0`: soft scale-up `clamp((x * scale) / (1.0 + (scale - 1.0) * x * x), -limit, limit)`.
#[inline]
unsafe fn scale_haptic_f32_scalar(
    dst: *mut f32,
    src: *const f32,
    sample_count: usize,
    scale: f32,
    limit: f32,
) {
    let neg_limit = -limit;
    if scale <= 1.0 {
        for i in 0..sample_count {
            let v = (*src.add(i)) * scale;
            *dst.add(i) = clamp_f32_num(v, neg_limit, limit);
        }
    } else {
        let scale_m1 = scale - 1.0;
        for i in 0..sample_count {
            let x = *src.add(i);
            let denom = scale_m1.mul_add(x * x, 1.0);
            let v = (x * scale) / denom;
            *dst.add(i) = clamp_f32_num(v, neg_limit, limit);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_haptic_f32_neon(
    dst: *mut f32,
    src: *const f32,
    sample_count: usize,
    scale: f32,
    limit: f32,
) {
    use core::arch::aarch64::*;

    let v_scale = vdupq_n_f32(scale);
    let v_hi = vdupq_n_f32(limit);
    let v_lo = vnegq_f32(v_hi);
    let v_zero = vdupq_n_f32(0.0);

    #[inline(always)]
    unsafe fn sanitize_and_clamp(
        raw: float32x4_t,
        v_lo: float32x4_t,
        v_hi: float32x4_t,
        v_zero: float32x4_t,
    ) -> float32x4_t {
        let clean = vbslq_f32(vceqq_f32(raw, raw), raw, v_zero);
        vmaxnmq_f32(vminnmq_f32(clean, v_hi), v_lo)
    }

    let mut i = 0usize;
    if scale <= 1.0 {
        // 8 samples per iteration (2x4 f32) for dual-issue NEON throughput.
        while i + 8 <= sample_count {
            let x0 = vld1q_f32(src.add(i));
            let x1 = vld1q_f32(src.add(i + 4));
            let y0 = sanitize_and_clamp(vmulq_f32(x0, v_scale), v_lo, v_hi, v_zero);
            let y1 = sanitize_and_clamp(vmulq_f32(x1, v_scale), v_lo, v_hi, v_zero);
            vst1q_f32(dst.add(i), y0);
            vst1q_f32(dst.add(i + 4), y1);
            i += 8;
        }
        while i + 4 <= sample_count {
            let x = vld1q_f32(src.add(i));
            let y = sanitize_and_clamp(vmulq_f32(x, v_scale), v_lo, v_hi, v_zero);
            vst1q_f32(dst.add(i), y);
            i += 4;
        }
    } else {
        // Soft scale-up: (x * scale) / fma(scale - 1.0, x * x, 1.0), then sanitize & clamp.
        let v_one = vdupq_n_f32(1.0);
        let v_scale_m1 = vdupq_n_f32(scale - 1.0);

        while i + 8 <= sample_count {
            let x0 = vld1q_f32(src.add(i));
            let x1 = vld1q_f32(src.add(i + 4));

            let num0 = vmulq_f32(x0, v_scale);
            let num1 = vmulq_f32(x1, v_scale);
            let den0 = vfmaq_f32(v_one, v_scale_m1, vmulq_f32(x0, x0));
            let den1 = vfmaq_f32(v_one, v_scale_m1, vmulq_f32(x1, x1));

            let y0 = sanitize_and_clamp(vdivq_f32(num0, den0), v_lo, v_hi, v_zero);
            let y1 = sanitize_and_clamp(vdivq_f32(num1, den1), v_lo, v_hi, v_zero);

            vst1q_f32(dst.add(i), y0);
            vst1q_f32(dst.add(i + 4), y1);
            i += 8;
        }
        while i + 4 <= sample_count {
            let x = vld1q_f32(src.add(i));
            let num = vmulq_f32(x, v_scale);
            let den = vfmaq_f32(v_one, v_scale_m1, vmulq_f32(x, x));
            let y = sanitize_and_clamp(vdivq_f32(num, den), v_lo, v_hi, v_zero);
            vst1q_f32(dst.add(i), y);
            i += 4;
        }
    }

    if i < sample_count {
        scale_haptic_f32_scalar(dst.add(i), src.add(i), sample_count - i, scale, limit);
    }
}

/// NEON-accelerated haptic channel scaling and amplitude clamping.
///
/// Safe for both in-place (`dst == src`) and out-of-place non-overlapping buffers.
/// Consistent with `android::os::scaleHapticData` (`VibrationEffect.scale`):
/// - `scale <= 0.0` (or NaN) zeroes `dst`.
/// - `0.0 < scale <= 1.0` applies linear gain `x * scale` clamped to `[-limit, limit]`.
/// - `scale > 1.0` applies `x * scale / fma(scale - 1, x^2, 1)` clamped to `[-limit, limit]`.
/// - `limit` is `max_amplitude` when `0.0 < max_amplitude < 1.0`, else `1.0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_scale_haptic_f32(
    dst: *mut f32,
    src: *const f32,
    sample_count: usize,
    scale: f32,
    max_amplitude: f32,
) {
    if dst.is_null() || src.is_null() || sample_count == 0 {
        return;
    }

    if scale.is_nan() || scale <= 0.0 {
        ap_rs_zero_f32(dst, sample_count);
        return;
    }

    let limit = effective_haptic_limit(max_amplitude);

    #[cfg(target_arch = "aarch64")]
    {
        scale_haptic_f32_neon(dst, src, sample_count, scale, limit);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scale_haptic_f32_scalar(dst, src, sample_count, scale, limit);
    }
}

// ---------------------------------------------------------------------------
// 3. Fast buffer zeroing (f32 and i32)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn zero_f32_neon(buf: *mut f32, sample_count: usize) {
    use core::arch::aarch64::*;

    let z = vdupq_n_f32(0.0);
    let mut i = 0usize;

    // 16 f32 (64 bytes = 1 cache line) per iteration.
    while i + 16 <= sample_count {
        vst1q_f32(buf.add(i), z);
        vst1q_f32(buf.add(i + 4), z);
        vst1q_f32(buf.add(i + 8), z);
        vst1q_f32(buf.add(i + 12), z);
        i += 16;
    }
    while i + 4 <= sample_count {
        vst1q_f32(buf.add(i), z);
        i += 4;
    }
    while i < sample_count {
        *buf.add(i) = 0.0;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn zero_i32_neon(buf: *mut i32, sample_count: usize) {
    use core::arch::aarch64::*;

    let z = vdupq_n_s32(0);
    let mut i = 0usize;

    // 16 i32 (64 bytes = 1 cache line) per iteration.
    while i + 16 <= sample_count {
        vst1q_s32(buf.add(i), z);
        vst1q_s32(buf.add(i + 4), z);
        vst1q_s32(buf.add(i + 8), z);
        vst1q_s32(buf.add(i + 12), z);
        i += 16;
    }
    while i + 4 <= sample_count {
        vst1q_s32(buf.add(i), z);
        i += 4;
    }
    while i < sample_count {
        *buf.add(i) = 0;
        i += 1;
    }
}

/// Zero `sample_count` `f32` samples in `buf` using cache-line-unrolled NEON stores.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_zero_f32(buf: *mut f32, sample_count: usize) {
    if buf.is_null() || sample_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        zero_f32_neon(buf, sample_count);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        core::ptr::write_bytes(buf, 0, sample_count);
    }
}

/// Zero `sample_count` `i32` samples in `buf` using cache-line-unrolled NEON stores.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_zero_i32(buf: *mut i32, sample_count: usize) {
    if buf.is_null() || sample_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        zero_i32_neon(buf, sample_count);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        core::ptr::write_bytes(buf, 0, sample_count);
    }
}

// ---------------------------------------------------------------------------
// 4. Stereo f32 interleave & deinterleave
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn interleave_stereo_f32_neon(
    dst: *mut f32,
    left: *const f32,
    right: *const f32,
    frame_count: usize,
) {
    use core::arch::aarch64::*;

    let mut i = 0usize;
    // 8 stereo frames (64 bytes output) per iteration.
    while i + 8 <= frame_count {
        let l0 = vld1q_f32(left.add(i));
        let r0 = vld1q_f32(right.add(i));
        let l1 = vld1q_f32(left.add(i + 4));
        let r1 = vld1q_f32(right.add(i + 4));
        vst2q_f32(dst.add(i * 2), float32x4x2_t(l0, r0));
        vst2q_f32(dst.add((i + 4) * 2), float32x4x2_t(l1, r1));
        i += 8;
    }
    while i + 4 <= frame_count {
        let l = vld1q_f32(left.add(i));
        let r = vld1q_f32(right.add(i));
        vst2q_f32(dst.add(i * 2), float32x4x2_t(l, r));
        i += 4;
    }
    while i < frame_count {
        *dst.add(i * 2) = *left.add(i);
        *dst.add(i * 2 + 1) = *right.add(i);
        i += 1;
    }
}

/// Interleave planar `left[0..frame_count]` and `right[0..frame_count]` into
/// stereo `dst[0..2*frame_count]` (`L0, R0, L1, R1, ...`) using NEON `vst2q_f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_interleave_stereo_f32(
    dst: *mut f32,
    left: *const f32,
    right: *const f32,
    frame_count: usize,
) {
    if dst.is_null() || left.is_null() || right.is_null() || frame_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        interleave_stereo_f32_neon(dst, left, right, frame_count);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..frame_count {
            *dst.add(i * 2) = *left.add(i);
            *dst.add(i * 2 + 1) = *right.add(i);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn deinterleave_stereo_f32_neon(
    left: *mut f32,
    right: *mut f32,
    src: *const f32,
    frame_count: usize,
) {
    use core::arch::aarch64::*;

    let mut i = 0usize;
    // 8 stereo frames (64 bytes input) per iteration.
    while i + 8 <= frame_count {
        let lr0 = vld2q_f32(src.add(i * 2));
        let lr1 = vld2q_f32(src.add((i + 4) * 2));
        vst1q_f32(left.add(i), lr0.0);
        vst1q_f32(right.add(i), lr0.1);
        vst1q_f32(left.add(i + 4), lr1.0);
        vst1q_f32(right.add(i + 4), lr1.1);
        i += 8;
    }
    while i + 4 <= frame_count {
        let lr = vld2q_f32(src.add(i * 2));
        vst1q_f32(left.add(i), lr.0);
        vst1q_f32(right.add(i), lr.1);
        i += 4;
    }
    while i < frame_count {
        *left.add(i) = *src.add(i * 2);
        *right.add(i) = *src.add(i * 2 + 1);
        i += 1;
    }
}

/// Deinterleave stereo `src[0..2*frame_count]` (`L0, R0, L1, R1, ...`) into
/// planar `left[0..frame_count]` and `right[0..frame_count]` using NEON `vld2q_f32`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_deinterleave_stereo_f32(
    left: *mut f32,
    right: *mut f32,
    src: *const f32,
    frame_count: usize,
) {
    if left.is_null() || right.is_null() || src.is_null() || frame_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        deinterleave_stereo_f32_neon(left, right, src, frame_count);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..frame_count {
            *left.add(i) = *src.add(i * 2);
            *right.add(i) = *src.add(i * 2 + 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const UNITY_U4_28: i32 = UNITY_GAIN_U4_12 << 16;

    #[test]
    fn test_one_track_i16_unity_and_mute_and_null() {
        let inp: Vec<i16> = (0..34)
            .map(|i| ((i as i32 * 1973) - 32000).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
            .collect();
        let frames = inp.len() / 2;

        // Unity gain copy.
        let mut out = vec![0i16; inp.len()];
        unsafe {
            ap_rs_one_track_i16_stereo_no_resample(
                out.as_mut_ptr(),
                inp.as_ptr(),
                frames,
                UNITY_U4_28,
                UNITY_U4_28,
                0,
                0,
            );
        }
        assert_eq!(out, inp);

        // Mute zeroing.
        unsafe {
            ap_rs_one_track_i16_stereo_no_resample(
                out.as_mut_ptr(),
                inp.as_ptr(),
                frames,
                0,
                0,
                0,
                0,
            );
        }
        assert!(out.iter().all(|&s| s == 0));

        // Null pointers and zero frame count must not crash.
        unsafe {
            ap_rs_one_track_i16_stereo_no_resample(
                core::ptr::null_mut(),
                inp.as_ptr(),
                frames,
                UNITY_U4_28,
                UNITY_U4_28,
                0,
                0,
            );
            ap_rs_one_track_i16_stereo_no_resample(
                out.as_mut_ptr(),
                core::ptr::null(),
                frames,
                UNITY_U4_28,
                UNITY_U4_28,
                0,
                0,
            );
            ap_rs_one_track_i16_stereo_no_resample(
                out.as_mut_ptr(),
                inp.as_ptr(),
                0,
                UNITY_U4_28,
                UNITY_U4_28,
                0,
                0,
            );
        }
    }

    #[test]
    fn test_one_track_i16_constant_gain_and_saturation() {
        // Test across non-multiple-of-8 frame counts (0..=25) including boosted gain (> unity).
        let vol_l = (0x0800 << 16) as i32; // 0.5x
        let vol_r = (0x2000 << 16) as i32; // 2.0x (forces saturation on large samples)

        for frames in 0..=25usize {
            let mut inp = Vec::with_capacity(frames * 2);
            for f in 0..frames {
                let l = if f % 3 == 0 {
                    i16::MIN
                } else if f % 3 == 1 {
                    i16::MAX
                } else {
                    (f as i16).wrapping_mul(1234)
                };
                let r = if f % 2 == 0 { 24000 } else { -24000 };
                inp.push(l);
                inp.push(r);
            }

            let mut actual = vec![0i16; frames * 2];
            let mut expected = vec![0i16; frames * 2];
            unsafe {
                ap_rs_one_track_i16_stereo_no_resample(
                    actual.as_mut_ptr(),
                    inp.as_ptr(),
                    frames,
                    vol_l,
                    vol_r,
                    0,
                    0,
                );
                one_track_i16_stereo_no_resample_scalar(
                    expected.as_mut_ptr(),
                    inp.as_ptr(),
                    frames,
                    vol_l,
                    vol_r,
                    0,
                    0,
                );
            }
            assert_eq!(actual, expected, "mismatch at frames={frames}");
            if frames > 0 {
                // Verify saturation on boosted right channel: 24000 * 2 -> clamped to 32767.
                assert_eq!(actual[1], i16::MAX);
            }
        }
    }

    #[test]
    fn test_one_track_i16_volume_ramp() {
        for frames in [1usize, 3, 4, 5, 7, 8, 13, 32, 67] {
            let inp: Vec<i16> = (0..frames * 2)
                .map(|i| (((i as i32 * 4099) % 65536) - 32768) as i16)
                .collect();
            let vol_l = 0;
            let vol_r = UNITY_U4_28;
            let inc_l = UNITY_U4_28 / (frames as i32);
            let inc_r = -(UNITY_U4_28 / (frames as i32));

            let mut actual = vec![0i16; frames * 2];
            let mut expected = vec![0i16; frames * 2];
            unsafe {
                ap_rs_one_track_i16_stereo_no_resample(
                    actual.as_mut_ptr(),
                    inp.as_ptr(),
                    frames,
                    vol_l,
                    vol_r,
                    inc_l,
                    inc_r,
                );
                one_track_i16_stereo_no_resample_scalar(
                    expected.as_mut_ptr(),
                    inp.as_ptr(),
                    frames,
                    vol_l,
                    vol_r,
                    inc_l,
                    inc_r,
                );
            }
            assert_eq!(actual, expected, "ramp mismatch at frames={frames}");
        }
    }

    #[test]
    fn test_scale_haptic_f32_linear_and_soft_scale_up_and_clamp() {
        let src: Vec<f32> = (-11..=11).map(|i| i as f32 * 0.1).collect();
        let n = src.len();

        // Mute (scale == 0.0).
        let mut dst = vec![1.0f32; n];
        unsafe {
            ap_rs_scale_haptic_f32(dst.as_mut_ptr(), src.as_ptr(), n, 0.0, 0.8);
        }
        assert!(dst.iter().all(|&v| v == 0.0));

        // Linear scale down (scale = 0.5, max_amplitude = 0.35).
        let mut expected = vec![0.0f32; n];
        unsafe {
            ap_rs_scale_haptic_f32(dst.as_mut_ptr(), src.as_ptr(), n, 0.5, 0.35);
            scale_haptic_f32_scalar(expected.as_mut_ptr(), src.as_ptr(), n, 0.5, 0.35);
        }
        for (a, e) in dst.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-6, "linear mismatch: {a} vs {e}");
            assert!(a.abs() <= 0.35 + 1e-6);
        }

        // Soft scale-up (scale = 1.96, max_amplitude = NAN -> clamp to 1.0), in-place.
        let mut inplace = src.clone();
        unsafe {
            ap_rs_scale_haptic_f32(inplace.as_mut_ptr(), inplace.as_ptr(), n, 1.96, f32::NAN);
            scale_haptic_f32_scalar(expected.as_mut_ptr(), src.as_ptr(), n, 1.96, 1.0);
        }
        for (a, e) in inplace.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-6, "scale-up mismatch: {a} vs {e}");
            assert!(a.abs() <= 1.0 + 1e-6);
        }

        // Soft scale-up with explicit max_amplitude < 1.0.
        unsafe {
            ap_rs_scale_haptic_f32(dst.as_mut_ptr(), src.as_ptr(), n, 2.5, 0.6);
            scale_haptic_f32_scalar(expected.as_mut_ptr(), src.as_ptr(), n, 2.5, 0.6);
        }
        for (a, e) in dst.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-6, "scale-up clamp mismatch: {a} vs {e}");
            assert!(a.abs() <= 0.6 + 1e-6);
        }
    }

    #[test]
    fn test_zero_f32_and_zero_i32() {
        for len in [0usize, 1, 3, 4, 7, 15, 16, 17, 31, 32, 65] {
            let mut fbuf = vec![1.25f32; len + 2];
            let mut ibuf = vec![0x5A5A_5A5Ai32; len + 2];
            unsafe {
                ap_rs_zero_f32(fbuf.as_mut_ptr(), len);
                ap_rs_zero_i32(ibuf.as_mut_ptr(), len);
            }
            assert!(fbuf[..len].iter().all(|&v| v == 0.0));
            assert_eq!(fbuf[len], 1.25);
            assert_eq!(fbuf[len + 1], 1.25);

            assert!(ibuf[..len].iter().all(|&v| v == 0));
            assert_eq!(ibuf[len], 0x5A5A_5A5A);
            assert_eq!(ibuf[len + 1], 0x5A5A_5A5A);
        }

        // Null pointer safety.
        unsafe {
            ap_rs_zero_f32(core::ptr::null_mut(), 16);
            ap_rs_zero_i32(core::ptr::null_mut(), 16);
        }
    }

    #[test]
    fn test_interleave_and_deinterleave_stereo_f32_roundtrip() {
        for frames in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 33] {
            let left: Vec<f32> = (0..frames).map(|i| (i as f32) * 0.25 + 1.0).collect();
            let right: Vec<f32> = (0..frames).map(|i| -((i as f32) * 0.5 + 2.0)).collect();
            let mut interleaved = vec![f32::NAN; frames * 2];

            unsafe {
                ap_rs_interleave_stereo_f32(
                    interleaved.as_mut_ptr(),
                    left.as_ptr(),
                    right.as_ptr(),
                    frames,
                );
            }
            for i in 0..frames {
                assert_eq!(interleaved[i * 2], left[i]);
                assert_eq!(interleaved[i * 2 + 1], right[i]);
            }

            let mut out_l = vec![f32::NAN; frames];
            let mut out_r = vec![f32::NAN; frames];
            unsafe {
                ap_rs_deinterleave_stereo_f32(
                    out_l.as_mut_ptr(),
                    out_r.as_mut_ptr(),
                    interleaved.as_ptr(),
                    frames,
                );
            }
            assert_eq!(out_l, left);
            assert_eq!(out_r, right);
        }

        // Null pointer safety.
        unsafe {
            ap_rs_interleave_stereo_f32(
                core::ptr::null_mut(),
                core::ptr::null(),
                core::ptr::null(),
                8,
            );
            ap_rs_deinterleave_stereo_f32(
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null(),
                8,
            );
        }
    }

    #[test]
    fn test_scale_haptic_f32_nan_and_inf_sanitization() {
        let input = [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5,
            -0.5,
            2.0,
            -2.0,
            f32::NAN,
        ];
        let limit = 0.8f32;

        // Linear path (scale <= 1.0)
        let mut out_lin = [99.0f32; 9];
        unsafe {
            ap_rs_scale_haptic_f32(out_lin.as_mut_ptr(), input.as_ptr(), input.len(), 0.5, limit);
        }
        assert_eq!(out_lin[0], 0.0);
        assert_eq!(out_lin[1], 0.0);
        assert_eq!(out_lin[2], limit);
        assert_eq!(out_lin[3], -limit);
        assert!((out_lin[4] - 0.25).abs() < 1e-6);
        assert!((out_lin[5] + 0.25).abs() < 1e-6);
        assert_eq!(out_lin[6], limit);
        assert_eq!(out_lin[7], -limit);
        assert_eq!(out_lin[8], 0.0);
        assert!(out_lin.iter().all(|v| v.is_finite()));

        // Soft scale-up path (scale > 1.0): Inf / Inf -> NaN must sanitize to 0.0
        let mut out_up = [99.0f32; 9];
        unsafe {
            ap_rs_scale_haptic_f32(out_up.as_mut_ptr(), input.as_ptr(), input.len(), 2.0, limit);
        }
        assert_eq!(out_up[0], 0.0);
        assert_eq!(out_up[1], 0.0);
        assert_eq!(out_up[2], 0.0);
        assert_eq!(out_up[3], 0.0);
        assert_eq!(out_up[8], 0.0);
        assert!(out_up.iter().all(|v| v.is_finite() && v.abs() <= limit + 1e-6));
    }
}
