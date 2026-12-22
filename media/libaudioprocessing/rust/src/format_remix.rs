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

//! AArch64 NEON-accelerated audio format conversion, clamping, channel adjustment,
//! and matrix remixing kernels for `libaudioprocessing` (`BufferProviders` and
//! `RecordBufferConverter`), with portable scalar fallbacks for host testing.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
use core::ptr;

const SCALE_I16_TO_F32: f32 = 1.0 / 32768.0;
const SCALE_F32_TO_I16: f32 = 32768.0;
const I16_MIN_F32: f32 = -32768.0;
const I16_MAX_F32: f32 = 32767.0;

const SCALE_I32_TO_F32: f32 = 1.0 / 2147483648.0;
#[cfg(target_arch = "aarch64")]
const SCALE_F32_TO_I32: f32 = 2147483648.0;

// ============================================================================
// Scalar helpers (used for tails, non-AArch64 hosts, and cross-checks)
// ============================================================================

#[inline(always)]
fn clamp_f32_scalar(v: f32, neg_lim: f32, pos_lim: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else if v > pos_lim {
        pos_lim
    } else if v < neg_lim {
        neg_lim
    } else {
        v
    }
}

#[inline(always)]
fn f32_to_i16_scalar(v: f32) -> i16 {
    if v.is_nan() {
        return 0;
    }
    let scaled = v * SCALE_F32_TO_I16;
    let clamped = if scaled > I16_MAX_F32 {
        I16_MAX_F32
    } else if scaled < I16_MIN_F32 {
        I16_MIN_F32
    } else {
        scaled
    };
    let rounded = if clamped >= 0.0 {
        (clamped + 0.5) as i32
    } else {
        (clamped - 0.5) as i32
    };
    rounded as i16
}

#[inline(always)]
fn f32_to_i32_scalar(v: f32) -> i32 {
    if v.is_nan() {
        0
    } else if v >= 1.0 {
        i32::MAX
    } else if v <= -1.0 {
        i32::MIN
    } else {
        let scaled = (v as f64) * 2147483648.0;
        let rounded = if scaled >= 0.0 {
            scaled + 0.5
        } else {
            scaled - 0.5
        };
        rounded as i32
    }
}

#[inline(always)]
fn buffers_overlap<T>(dst: *const T, dst_len: usize, src: *const T, src_len: usize) -> bool {
    let d_start = dst as usize;
    let s_start = src as usize;
    let d_end = d_start.saturating_add(dst_len.saturating_mul(core::mem::size_of::<T>()));
    let s_end = s_start.saturating_add(src_len.saturating_mul(core::mem::size_of::<T>()));
    d_start < s_end && s_start < d_end
}

// ============================================================================
// 1. In-place f32 clamping (ClampFloatBufferProvider)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn clamp_f32_inplace_neon(buf: *mut f32, sample_count: usize, pos_lim: f32) {
    let neg_lim = -pos_lim;
    let v_pos = vdupq_n_f32(pos_lim);
    let v_neg = vdupq_n_f32(neg_lim);

    let mut i = 0usize;
    let unroll_end = sample_count & !15usize;
    while i < unroll_end {
        let p0 = buf.add(i);
        let p1 = buf.add(i + 4);
        let p2 = buf.add(i + 8);
        let p3 = buf.add(i + 12);

        let v0 = vld1q_f32(p0);
        let v1 = vld1q_f32(p1);
        let v2 = vld1q_f32(p2);
        let v3 = vld1q_f32(p3);

        // vmaxq_f32 / vminq_f32 clamp finite & +/-Inf; masking with (v == v) turns NaN into 0.0f.
        let m0 = vceqq_f32(v0, v0);
        let m1 = vceqq_f32(v1, v1);
        let m2 = vceqq_f32(v2, v2);
        let m3 = vceqq_f32(v3, v3);

        let c0 = vminq_f32(vmaxq_f32(v0, v_neg), v_pos);
        let c1 = vminq_f32(vmaxq_f32(v1, v_neg), v_pos);
        let c2 = vminq_f32(vmaxq_f32(v2, v_neg), v_pos);
        let c3 = vminq_f32(vmaxq_f32(v3, v_neg), v_pos);

        let r0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c0), m0));
        let r1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c1), m1));
        let r2 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c2), m2));
        let r3 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c3), m3));

        vst1q_f32(p0, r0);
        vst1q_f32(p1, r1);
        vst1q_f32(p2, r2);
        vst1q_f32(p3, r3);
        i += 16;
    }

    let vec_end = sample_count & !3usize;
    while i < vec_end {
        let p = buf.add(i);
        let v = vld1q_f32(p);
        let m = vceqq_f32(v, v);
        let c = vminq_f32(vmaxq_f32(v, v_neg), v_pos);
        let r = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c), m));
        vst1q_f32(p, r);
        i += 4;
    }

    while i < sample_count {
        let p = buf.add(i);
        *p = clamp_f32_scalar(*p, neg_lim, pos_lim);
        i += 1;
    }
}

/// Clamps `sample_count` IEEE-754 `f32` samples in-place to `[-limit, +limit]`.
/// NaN samples are replaced with `0.0`, and `±Inf` are clamped to `±limit`.
/// If `limit` is NaN or negative, samples are clamped to `0.0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_clamp_f32_inplace(
    buf: *mut f32,
    sample_count: usize,
    limit: f32,
) {
    if buf.is_null() || sample_count == 0 {
        return;
    }
    let pos_lim = if limit.is_nan() || limit < 0.0 {
        0.0
    } else {
        limit
    };

    #[cfg(target_arch = "aarch64")]
    unsafe {
        clamp_f32_inplace_neon(buf, sample_count, pos_lim);
    }

    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        let neg_lim = -pos_lim;
        for i in 0..sample_count {
            let p = buf.add(i);
            *p = clamp_f32_scalar(*p, neg_lim, pos_lim);
        }
    }
}

// ============================================================================
// 2. Channel adjustment for f32 (AdjustChannelsBufferProvider / RecordBufferConverter)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn adjust_channels_f32_mono_to_stereo_neon(
    dst: *mut f32,
    src: *const f32,
    frame_count: usize,
) {
    let mut f = 0usize;
    let unroll_end = frame_count & !7usize;
    while f < unroll_end {
        let v0 = vld1q_f32(src.add(f));
        let v1 = vld1q_f32(src.add(f + 4));
        vst2q_f32(dst.add(f * 2), float32x4x2_t(v0, v0));
        vst2q_f32(dst.add((f + 4) * 2), float32x4x2_t(v1, v1));
        f += 8;
    }
    let vec_end = frame_count & !3usize;
    while f < vec_end {
        let v = vld1q_f32(src.add(f));
        vst2q_f32(dst.add(f * 2), float32x4x2_t(v, v));
        f += 4;
    }
    while f < frame_count {
        let s = *src.add(f);
        *dst.add(f * 2) = s;
        *dst.add(f * 2 + 1) = s;
        f += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn adjust_channels_f32_stereo_to_mono_neon(
    dst: *mut f32,
    src: *const f32,
    frame_count: usize,
) {
    let half = vdupq_n_f32(0.5);
    let mut f = 0usize;
    let unroll_end = frame_count & !7usize;
    while f < unroll_end {
        let lr0 = vld2q_f32(src.add(f * 2));
        let lr1 = vld2q_f32(src.add((f + 4) * 2));
        let avg0 = vmulq_f32(vaddq_f32(lr0.0, lr0.1), half);
        let avg1 = vmulq_f32(vaddq_f32(lr1.0, lr1.1), half);
        vst1q_f32(dst.add(f), avg0);
        vst1q_f32(dst.add(f + 4), avg1);
        f += 8;
    }
    let vec_end = frame_count & !3usize;
    while f < vec_end {
        let lr = vld2q_f32(src.add(f * 2));
        let avg = vmulq_f32(vaddq_f32(lr.0, lr.1), half);
        vst1q_f32(dst.add(f), avg);
        f += 4;
    }
    while f < frame_count {
        let l = *src.add(f * 2);
        let r = *src.add(f * 2 + 1);
        *dst.add(f) = (l + r) * 0.5;
        f += 1;
    }
}

/// Adjusts interleaved `f32` audio frames from `src_ch` to `dst_ch` channels:
/// - `src_ch == dst_ch`: copies frames directly.
/// - `src_ch == 1 && dst_ch >= 2`: duplicates mono sample to channels 0 & 1 and zero-fills `2..dst_ch`.
/// - `src_ch >= 2 && dst_ch == 1`: downmixes channels 0 & 1 via `(ch0 + ch1) * 0.5`.
/// - `dst_ch < src_ch` (`dst_ch >= 2`): keeps the first `dst_ch` channels per frame.
/// - `dst_ch > src_ch` (`src_ch >= 2`): copies `src_ch` channels and zero-fills trailing channels.
///
/// Safe for non-overlapping buffers and in-place (`dst == src`) calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_adjust_channels_f32(
    dst: *mut f32,
    dst_ch: usize,
    src: *const f32,
    src_ch: usize,
    frame_count: usize,
) {
    if dst.is_null() || src.is_null() || dst_ch == 0 || src_ch == 0 || frame_count == 0 {
        return;
    }

    if dst_ch == src_ch {
        unsafe {
            ptr::copy(src, dst, frame_count * src_ch);
        }
        return;
    }

    let overlap = buffers_overlap(dst, frame_count * dst_ch, src, frame_count * src_ch);

    if src_ch == 1 && dst_ch == 2 {
        if !overlap {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                adjust_channels_f32_mono_to_stereo_neon(dst, src, frame_count);
                return;
            }
            #[cfg(not(target_arch = "aarch64"))]
            unsafe {
                for f in 0..frame_count {
                    let s = *src.add(f);
                    *dst.add(f * 2) = s;
                    *dst.add(f * 2 + 1) = s;
                }
                return;
            }
        }
        // In-place / overlapping expansion: iterate backwards.
        unsafe {
            for f in (0..frame_count).rev() {
                let s = *src.add(f);
                *dst.add(f * 2 + 1) = s;
                *dst.add(f * 2) = s;
            }
        }
        return;
    }

    if src_ch == 2 && dst_ch == 1 {
        // Contracting: forward iteration is safe both out-of-place and when dst == src.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            adjust_channels_f32_stereo_to_mono_neon(dst, src, frame_count);
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            for f in 0..frame_count {
                let l = *src.add(f * 2);
                let r = *src.add(f * 2 + 1);
                *dst.add(f) = (l + r) * 0.5;
            }
            return;
        }
    }

    if src_ch == 1 && dst_ch > 2 {
        unsafe {
            if overlap {
                for f in (0..frame_count).rev() {
                    let s = *src.add(f);
                    let d = dst.add(f * dst_ch);
                    for c in 2..dst_ch {
                        *d.add(c) = 0.0;
                    }
                    *d.add(1) = s;
                    *d.add(0) = s;
                }
            } else {
                for f in 0..frame_count {
                    let s = *src.add(f);
                    let d = dst.add(f * dst_ch);
                    *d.add(0) = s;
                    *d.add(1) = s;
                    for c in 2..dst_ch {
                        *d.add(c) = 0.0;
                    }
                }
            }
        }
        return;
    }

    if src_ch > 2 && dst_ch == 1 {
        unsafe {
            for f in 0..frame_count {
                let s = src.add(f * src_ch);
                *dst.add(f) = (*s.add(0) + *s.add(1)) * 0.5;
            }
        }
        return;
    }

    if dst_ch < src_ch {
        unsafe {
            for f in 0..frame_count {
                let s = src.add(f * src_ch);
                let d = dst.add(f * dst_ch);
                for c in 0..dst_ch {
                    *d.add(c) = *s.add(c);
                }
            }
        }
    } else {
        unsafe {
            if overlap {
                for f in (0..frame_count).rev() {
                    let s = src.add(f * src_ch);
                    let d = dst.add(f * dst_ch);
                    for c in (src_ch..dst_ch).rev() {
                        *d.add(c) = 0.0;
                    }
                    for c in (0..src_ch).rev() {
                        *d.add(c) = *s.add(c);
                    }
                }
            } else {
                for f in 0..frame_count {
                    let s = src.add(f * src_ch);
                    let d = dst.add(f * dst_ch);
                    for c in 0..src_ch {
                        *d.add(c) = *s.add(c);
                    }
                    for c in src_ch..dst_ch {
                        *d.add(c) = 0.0;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Channel adjustment for i16
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn adjust_channels_i16_mono_to_stereo_neon(
    dst: *mut i16,
    src: *const i16,
    frame_count: usize,
) {
    let mut f = 0usize;
    let unroll_end = frame_count & !15usize;
    while f < unroll_end {
        let v0 = vld1q_s16(src.add(f));
        let v1 = vld1q_s16(src.add(f + 8));
        vst2q_s16(dst.add(f * 2), int16x8x2_t(v0, v0));
        vst2q_s16(dst.add((f + 8) * 2), int16x8x2_t(v1, v1));
        f += 16;
    }
    let vec_end = frame_count & !7usize;
    while f < vec_end {
        let v = vld1q_s16(src.add(f));
        vst2q_s16(dst.add(f * 2), int16x8x2_t(v, v));
        f += 8;
    }
    while f < frame_count {
        let s = *src.add(f);
        *dst.add(f * 2) = s;
        *dst.add(f * 2 + 1) = s;
        f += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn adjust_channels_i16_stereo_to_mono_neon(
    dst: *mut i16,
    src: *const i16,
    frame_count: usize,
) {
    let mut f = 0usize;
    let unroll_end = frame_count & !15usize;
    while f < unroll_end {
        let lr0 = vld2q_s16(src.add(f * 2));
        let lr1 = vld2q_s16(src.add((f + 8) * 2));
        let avg0 = vhaddq_s16(lr0.0, lr0.1);
        let avg1 = vhaddq_s16(lr1.0, lr1.1);
        vst1q_s16(dst.add(f), avg0);
        vst1q_s16(dst.add(f + 8), avg1);
        f += 16;
    }
    let vec_end = frame_count & !7usize;
    while f < vec_end {
        let lr = vld2q_s16(src.add(f * 2));
        let avg = vhaddq_s16(lr.0, lr.1);
        vst1q_s16(dst.add(f), avg);
        f += 8;
    }
    while f < frame_count {
        let l = *src.add(f * 2) as i32;
        let r = *src.add(f * 2 + 1) as i32;
        *dst.add(f) = ((l + r) >> 1) as i16;
        f += 1;
    }
}

/// Adjusts interleaved `i16` audio frames from `src_ch` to `dst_ch` channels:
/// - `src_ch == dst_ch`: copies frames directly.
/// - `src_ch == 1 && dst_ch >= 2`: duplicates mono sample to channels 0 & 1 and zero-fills `2..dst_ch`.
/// - `src_ch >= 2 && dst_ch == 1`: downmixes channels 0 & 1 via overflow-safe `(ch0 + ch1) >> 1`.
/// - `dst_ch < src_ch` (`dst_ch >= 2`): keeps the first `dst_ch` channels per frame.
/// - `dst_ch > src_ch` (`src_ch >= 2`): copies `src_ch` channels and zero-fills trailing channels.
///
/// Safe for non-overlapping buffers and in-place (`dst == src`) calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_adjust_channels_i16(
    dst: *mut i16,
    dst_ch: usize,
    src: *const i16,
    src_ch: usize,
    frame_count: usize,
) {
    if dst.is_null() || src.is_null() || dst_ch == 0 || src_ch == 0 || frame_count == 0 {
        return;
    }

    if dst_ch == src_ch {
        unsafe {
            ptr::copy(src, dst, frame_count * src_ch);
        }
        return;
    }

    let overlap = buffers_overlap(dst, frame_count * dst_ch, src, frame_count * src_ch);

    if src_ch == 1 && dst_ch == 2 {
        if !overlap {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                adjust_channels_i16_mono_to_stereo_neon(dst, src, frame_count);
                return;
            }
            #[cfg(not(target_arch = "aarch64"))]
            unsafe {
                for f in 0..frame_count {
                    let s = *src.add(f);
                    *dst.add(f * 2) = s;
                    *dst.add(f * 2 + 1) = s;
                }
                return;
            }
        }
        unsafe {
            for f in (0..frame_count).rev() {
                let s = *src.add(f);
                *dst.add(f * 2 + 1) = s;
                *dst.add(f * 2) = s;
            }
        }
        return;
    }

    if src_ch == 2 && dst_ch == 1 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            adjust_channels_i16_stereo_to_mono_neon(dst, src, frame_count);
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            for f in 0..frame_count {
                let l = *src.add(f * 2) as i32;
                let r = *src.add(f * 2 + 1) as i32;
                *dst.add(f) = ((l + r) >> 1) as i16;
            }
            return;
        }
    }

    if src_ch == 1 && dst_ch > 2 {
        unsafe {
            if overlap {
                for f in (0..frame_count).rev() {
                    let s = *src.add(f);
                    let d = dst.add(f * dst_ch);
                    for c in 2..dst_ch {
                        *d.add(c) = 0;
                    }
                    *d.add(1) = s;
                    *d.add(0) = s;
                }
            } else {
                for f in 0..frame_count {
                    let s = *src.add(f);
                    let d = dst.add(f * dst_ch);
                    *d.add(0) = s;
                    *d.add(1) = s;
                    for c in 2..dst_ch {
                        *d.add(c) = 0;
                    }
                }
            }
        }
        return;
    }

    if src_ch > 2 && dst_ch == 1 {
        unsafe {
            for f in 0..frame_count {
                let s = src.add(f * src_ch);
                let l = *s.add(0) as i32;
                let r = *s.add(1) as i32;
                *dst.add(f) = ((l + r) >> 1) as i16;
            }
        }
        return;
    }

    if dst_ch < src_ch {
        unsafe {
            for f in 0..frame_count {
                let s = src.add(f * src_ch);
                let d = dst.add(f * dst_ch);
                for c in 0..dst_ch {
                    *d.add(c) = *s.add(c);
                }
            }
        }
    } else {
        unsafe {
            if overlap {
                for f in (0..frame_count).rev() {
                    let s = src.add(f * src_ch);
                    let d = dst.add(f * dst_ch);
                    for c in (src_ch..dst_ch).rev() {
                        *d.add(c) = 0;
                    }
                    for c in (0..src_ch).rev() {
                        *d.add(c) = *s.add(c);
                    }
                }
            } else {
                for f in 0..frame_count {
                    let s = src.add(f * src_ch);
                    let d = dst.add(f * dst_ch);
                    for c in 0..src_ch {
                        *d.add(c) = *s.add(c);
                    }
                    for c in src_ch..dst_ch {
                        *d.add(c) = 0;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. PCM i16 -> f32 conversion
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_i16_to_f32_neon(dst: *mut f32, src: *const i16, sample_count: usize) {
    let mut i = 0usize;
    let unroll_end = sample_count & !15usize;
    while i < unroll_end {
        let s0 = vld1q_s16(src.add(i));
        let s1 = vld1q_s16(src.add(i + 8));

        let f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), SCALE_I16_TO_F32);
        let f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), SCALE_I16_TO_F32);
        let f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), SCALE_I16_TO_F32);
        let f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), SCALE_I16_TO_F32);

        vst1q_f32(dst.add(i), f0);
        vst1q_f32(dst.add(i + 4), f1);
        vst1q_f32(dst.add(i + 8), f2);
        vst1q_f32(dst.add(i + 12), f3);
        i += 16;
    }

    let vec8_end = sample_count & !7usize;
    while i < vec8_end {
        let s = vld1q_s16(src.add(i));
        let lo = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s))), SCALE_I16_TO_F32);
        let hi = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s))), SCALE_I16_TO_F32);
        vst1q_f32(dst.add(i), lo);
        vst1q_f32(dst.add(i + 4), hi);
        i += 8;
    }

    if i + 4 <= sample_count {
        let s = vld1_s16(src.add(i));
        let f = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(s)), SCALE_I16_TO_F32);
        vst1q_f32(dst.add(i), f);
        i += 4;
    }

    while i < sample_count {
        *dst.add(i) = (*src.add(i) as f32) * SCALE_I16_TO_F32;
        i += 1;
    }
}

/// Converts `sample_count` signed 16-bit Q0.15 samples to `f32` in `[-1.0, 1.0)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_convert_i16_to_f32(
    dst: *mut f32,
    src: *const i16,
    sample_count: usize,
) {
    if dst.is_null() || src.is_null() || sample_count == 0 {
        return;
    }

    // Handle in-place expansion safely by iterating backwards if buffers alias.
    if (dst as usize) == (src as usize) {
        unsafe {
            for i in (0..sample_count).rev() {
                *dst.add(i) = (*src.add(i) as f32) * SCALE_I16_TO_F32;
            }
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        convert_i16_to_f32_neon(dst, src, sample_count);
    }

    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..sample_count {
            *dst.add(i) = (*src.add(i) as f32) * SCALE_I16_TO_F32;
        }
    }
}

// ============================================================================
// 5. PCM f32 -> i16 conversion
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_f32_to_i16_neon(dst: *mut i16, src: *const f32, sample_count: usize) {
    let v_scale = vdupq_n_f32(SCALE_F32_TO_I16);
    let v_min = vdupq_n_f32(I16_MIN_F32);
    let v_max = vdupq_n_f32(I16_MAX_F32);

    let mut i = 0usize;
    let unroll_end = sample_count & !15usize;
    while i < unroll_end {
        let f0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i)), v_scale), v_min), v_max);
        let f1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i + 4)), v_scale), v_min), v_max);
        let f2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i + 8)), v_scale), v_min), v_max);
        let f3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i + 12)), v_scale), v_min), v_max);

        // vcvtaq_s32_f32 rounds to nearest (ties away from zero) and maps NaN -> 0.
        let s0 = vcombine_s16(
            vqmovn_s32(vcvtaq_s32_f32(f0)),
            vqmovn_s32(vcvtaq_s32_f32(f1)),
        );
        let s1 = vcombine_s16(
            vqmovn_s32(vcvtaq_s32_f32(f2)),
            vqmovn_s32(vcvtaq_s32_f32(f3)),
        );

        vst1q_s16(dst.add(i), s0);
        vst1q_s16(dst.add(i + 8), s1);
        i += 16;
    }

    let vec8_end = sample_count & !7usize;
    while i < vec8_end {
        let f0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i)), v_scale), v_min), v_max);
        let f1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i + 4)), v_scale), v_min), v_max);
        let s = vcombine_s16(
            vqmovn_s32(vcvtaq_s32_f32(f0)),
            vqmovn_s32(vcvtaq_s32_f32(f1)),
        );
        vst1q_s16(dst.add(i), s);
        i += 8;
    }

    if i + 4 <= sample_count {
        let f = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src.add(i)), v_scale), v_min), v_max);
        let s = vqmovn_s32(vcvtaq_s32_f32(f));
        vst1_s16(dst.add(i), s);
        i += 4;
    }

    while i < sample_count {
        *dst.add(i) = f32_to_i16_scalar(*src.add(i));
        i += 1;
    }
}

/// Converts `sample_count` `f32` samples to signed 16-bit Q0.15 with clamping to
/// `[-32768, 32767]`, round-to-nearest (ties away from zero), and `NaN -> 0`.
/// Safe when `dst == src` (shrinking in-place).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_convert_f32_to_i16(
    dst: *mut i16,
    src: *const f32,
    sample_count: usize,
) {
    if dst.is_null() || src.is_null() || sample_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        convert_f32_to_i16_neon(dst, src, sample_count);
    }

    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..sample_count {
            *dst.add(i) = f32_to_i16_scalar(*src.add(i));
        }
    }
}

// ============================================================================
// 6. PCM i32 -> f32 conversion
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_i32_to_f32_neon(dst: *mut f32, src: *const i32, sample_count: usize) {
    let mut i = 0usize;
    let unroll_end = sample_count & !15usize;
    while i < unroll_end {
        let f0 = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(src.add(i))), SCALE_I32_TO_F32);
        let f1 = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(src.add(i + 4))), SCALE_I32_TO_F32);
        let f2 = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(src.add(i + 8))), SCALE_I32_TO_F32);
        let f3 = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(src.add(i + 12))), SCALE_I32_TO_F32);

        vst1q_f32(dst.add(i), f0);
        vst1q_f32(dst.add(i + 4), f1);
        vst1q_f32(dst.add(i + 8), f2);
        vst1q_f32(dst.add(i + 12), f3);
        i += 16;
    }

    let vec_end = sample_count & !3usize;
    while i < vec_end {
        let f = vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(src.add(i))), SCALE_I32_TO_F32);
        vst1q_f32(dst.add(i), f);
        i += 4;
    }

    while i < sample_count {
        *dst.add(i) = (*src.add(i) as f32) * SCALE_I32_TO_F32;
        i += 1;
    }
}

/// Converts `sample_count` signed 32-bit Q0.31 samples to `f32` in `[-1.0, 1.0]`.
/// Safe for in-place (`dst == src`) conversion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_convert_i32_to_f32(
    dst: *mut f32,
    src: *const i32,
    sample_count: usize,
) {
    if dst.is_null() || src.is_null() || sample_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        convert_i32_to_f32_neon(dst, src, sample_count);
    }

    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..sample_count {
            *dst.add(i) = (*src.add(i) as f32) * SCALE_I32_TO_F32;
        }
    }
}

// ============================================================================
// 7. PCM f32 -> i32 conversion
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_f32_to_i32_neon(dst: *mut i32, src: *const f32, sample_count: usize) {
    let mut i = 0usize;
    let unroll_end = sample_count & !15usize;
    while i < unroll_end {
        // On AArch64, FCVTAS saturates >= 2^31 (+Inf) to i32::MAX, <= -2^31 (-Inf) to i32::MIN,
        // rounds ties away from zero, and maps NaN -> 0.
        let s0 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(src.add(i)), SCALE_F32_TO_I32));
        let s1 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(src.add(i + 4)), SCALE_F32_TO_I32));
        let s2 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(src.add(i + 8)), SCALE_F32_TO_I32));
        let s3 = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(src.add(i + 12)), SCALE_F32_TO_I32));

        vst1q_s32(dst.add(i), s0);
        vst1q_s32(dst.add(i + 4), s1);
        vst1q_s32(dst.add(i + 8), s2);
        vst1q_s32(dst.add(i + 12), s3);
        i += 16;
    }

    let vec_end = sample_count & !3usize;
    while i < vec_end {
        let s = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(src.add(i)), SCALE_F32_TO_I32));
        vst1q_s32(dst.add(i), s);
        i += 4;
    }

    while i < sample_count {
        *dst.add(i) = f32_to_i32_scalar(*src.add(i));
        i += 1;
    }
}

/// Converts `sample_count` `f32` samples to signed 32-bit Q0.31 with saturation to
/// `[i32::MIN, i32::MAX]`, round-to-nearest (ties away from zero), and `NaN -> 0`.
/// Safe for in-place (`dst == src`) conversion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_convert_f32_to_i32(
    dst: *mut i32,
    src: *const f32,
    sample_count: usize,
) {
    if dst.is_null() || src.is_null() || sample_count == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        convert_f32_to_i32_neon(dst, src, sample_count);
    }

    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..sample_count {
            *dst.add(i) = f32_to_i32_scalar(*src.add(i));
        }
    }
}

// ============================================================================
// 8. Row-major channel remix matrix (dst_ch x src_ch) via NEON FMA
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn remix_matrix_2x2_neon(
    dst: *mut f32,
    src: *const f32,
    matrix: *const f32,
    frame_count: usize,
) {
    let m00 = *matrix.add(0);
    let m01 = *matrix.add(1);
    let m10 = *matrix.add(2);
    let m11 = *matrix.add(3);

    let mut f = 0usize;
    let vec_end = frame_count & !3usize;
    while f < vec_end {
        let s = vld2q_f32(src.add(f * 2));
        let o0 = vfmaq_n_f32(vmulq_n_f32(s.0, m00), s.1, m01);
        let o1 = vfmaq_n_f32(vmulq_n_f32(s.0, m10), s.1, m11);
        vst2q_f32(dst.add(f * 2), float32x4x2_t(o0, o1));
        f += 4;
    }
    while f < frame_count {
        let l = *src.add(f * 2);
        let r = *src.add(f * 2 + 1);
        *dst.add(f * 2) = m00 * l + m01 * r;
        *dst.add(f * 2 + 1) = m10 * l + m11 * r;
        f += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn remix_matrix_1x2_neon(
    dst: *mut f32,
    src: *const f32,
    matrix: *const f32,
    frame_count: usize,
) {
    let m00 = *matrix.add(0);
    let m01 = *matrix.add(1);

    let mut f = 0usize;
    let vec_end = frame_count & !3usize;
    while f < vec_end {
        let s = vld2q_f32(src.add(f * 2));
        let o0 = vfmaq_n_f32(vmulq_n_f32(s.0, m00), s.1, m01);
        vst1q_f32(dst.add(f), o0);
        f += 4;
    }
    while f < frame_count {
        let l = *src.add(f * 2);
        let r = *src.add(f * 2 + 1);
        *dst.add(f) = m00 * l + m01 * r;
        f += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn remix_matrix_2x1_neon(
    dst: *mut f32,
    src: *const f32,
    matrix: *const f32,
    frame_count: usize,
) {
    let m00 = *matrix.add(0);
    let m10 = *matrix.add(1);

    let mut f = 0usize;
    let vec_end = frame_count & !3usize;
    while f < vec_end {
        let s = vld1q_f32(src.add(f));
        let o0 = vmulq_n_f32(s, m00);
        let o1 = vmulq_n_f32(s, m10);
        vst2q_f32(dst.add(f * 2), float32x4x2_t(o0, o1));
        f += 4;
    }
    while f < frame_count {
        let s = *src.add(f);
        *dst.add(f * 2) = m00 * s;
        *dst.add(f * 2 + 1) = m10 * s;
        f += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    let mut acc = vdupq_n_f32(0.0);
    let mut k = 0usize;
    let vec_end = len & !3usize;
    while k < vec_end {
        let va = vld1q_f32(a.add(k));
        let vb = vld1q_f32(b.add(k));
        acc = vfmaq_f32(acc, va, vb);
        k += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while k < len {
        sum += *a.add(k) * *b.add(k);
        k += 1;
    }
    sum
}

/// Applies a row-major `dst_ch x src_ch` channel remix matrix to `frame_count` interleaved
/// `f32` frames:
/// `dst[f * dst_ch + o] = sum_{i=0..src_ch} matrix[o * src_ch + i] * src[f * src_ch + i]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_remix_matrix_f32(
    dst: *mut f32,
    dst_ch: usize,
    src: *const f32,
    src_ch: usize,
    matrix: *const f32,
    frame_count: usize,
) {
    if dst.is_null()
        || src.is_null()
        || matrix.is_null()
        || dst_ch == 0
        || src_ch == 0
        || frame_count == 0
    {
        return;
    }

    let overlap = buffers_overlap(dst, frame_count * dst_ch, src, frame_count * src_ch);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        if dst_ch == 2 && src_ch == 2 {
            // Safe even when dst == src because 4 frames are loaded before storing.
            if !overlap || (dst as usize) == (src as usize) {
                remix_matrix_2x2_neon(dst, src, matrix, frame_count);
                return;
            }
        } else if dst_ch == 1 && src_ch == 2 {
            if !overlap || (dst as usize) == (src as usize) {
                remix_matrix_1x2_neon(dst, src, matrix, frame_count);
                return;
            }
        } else if dst_ch == 2 && src_ch == 1 && !overlap {
            remix_matrix_2x1_neon(dst, src, matrix, frame_count);
            return;
        }
    }

    if !overlap {
        unsafe {
            for f in 0..frame_count {
                let s_frame = src.add(f * src_ch);
                let d_frame = dst.add(f * dst_ch);
                for o in 0..dst_ch {
                    let row = matrix.add(o * src_ch);
                    #[cfg(target_arch = "aarch64")]
                    let sum = dot_f32_neon(row, s_frame, src_ch);
                    #[cfg(not(target_arch = "aarch64"))]
                    let sum = {
                        let mut acc = 0.0f32;
                        for i in 0..src_ch {
                            acc += *row.add(i) * *s_frame.add(i);
                        }
                        acc
                    };
                    *d_frame.add(o) = sum;
                }
            }
        }
    } else {
        // In-place / overlapping fallback (supports dst_ch <= 32 on stack).
        const MAX_STACK_CH: usize = 32;
        if dst_ch <= MAX_STACK_CH {
            let mut tmp = [0.0f32; MAX_STACK_CH];
            unsafe {
                if dst_ch > src_ch {
                    for f in (0..frame_count).rev() {
                        let s_frame = src.add(f * src_ch);
                        for o in 0..dst_ch {
                            let row = matrix.add(o * src_ch);
                            let mut acc = 0.0f32;
                            for i in 0..src_ch {
                                acc += *row.add(i) * *s_frame.add(i);
                            }
                            tmp[o] = acc;
                        }
                        ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(f * dst_ch), dst_ch);
                    }
                } else {
                    for f in 0..frame_count {
                        let s_frame = src.add(f * src_ch);
                        for o in 0..dst_ch {
                            let row = matrix.add(o * src_ch);
                            let mut acc = 0.0f32;
                            for i in 0..src_ch {
                                acc += *row.add(i) * *s_frame.add(i);
                            }
                            tmp[o] = acc;
                        }
                        ptr::copy_nonoverlapping(tmp.as_ptr(), dst.add(f * dst_ch), dst_ch);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_near(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "actual={actual} expected={expected} tol={tol}"
        );
    }

    #[test]
    fn test_clamp_f32_inplace_edges_nan_inf_and_tails() {
        for &len in &[0usize, 1, 3, 4, 5, 7, 8, 15, 16, 17, 31, 35] {
            let mut buf = vec![0.0f32; len];
            for (idx, v) in buf.iter_mut().enumerate() {
                *v = match idx % 7 {
                    0 => -2.5,
                    1 => -1.0,
                    2 => 0.25,
                    3 => 1.0,
                    4 => 3.75,
                    5 => f32::NAN,
                    _ => if idx % 2 == 0 { f32::INFINITY } else { f32::NEG_INFINITY },
                };
            }

            let limit = 1.0f32;
            unsafe {
                ap_rs_clamp_f32_inplace(buf.as_mut_ptr(), len, limit);
            }

            for (idx, &v) in buf.iter().enumerate() {
                assert!(!v.is_nan(), "NaN remained at index {idx}");
                let expected = match idx % 7 {
                    0 => -limit,
                    1 => -limit,
                    2 => 0.25,
                    3 => limit,
                    4 => limit,
                    5 => 0.0,
                    _ => if idx % 2 == 0 { limit } else { -limit },
                };
                assert_eq!(v, expected, "mismatch at len={len} idx={idx}");
            }
        }

        // Non-unit headroom limit & negative/NaN limit guards.
        let mut headroom = [-5.0f32, -2.0, 0.5, 2.0, 5.0, f32::NAN, f32::INFINITY];
        unsafe {
            ap_rs_clamp_f32_inplace(headroom.as_mut_ptr(), headroom.len(), 3.1622777);
        }
        assert_eq!(headroom[0], -3.1622777);
        assert_eq!(headroom[1], -2.0);
        assert_eq!(headroom[2], 0.5);
        assert_eq!(headroom[3], 2.0);
        assert_eq!(headroom[4], 3.1622777);
        assert_eq!(headroom[5], 0.0);
        assert_eq!(headroom[6], 3.1622777);

        let mut bad_lim = [0.5f32, -0.5, 1.0];
        unsafe {
            ap_rs_clamp_f32_inplace(bad_lim.as_mut_ptr(), bad_lim.len(), f32::NAN);
        }
        assert_eq!(bad_lim, [0.0, 0.0, 0.0]);

        // Null pointer safety.
        unsafe {
            ap_rs_clamp_f32_inplace(ptr::null_mut(), 16, 1.0);
        }
    }

    #[test]
    fn test_adjust_channels_f32_upmix_downmix_and_general() {
        // Mono -> Stereo (non-multiple of 4/8: 13 frames)
        let frames = 13usize;
        let mono: Vec<f32> = (0..frames).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let mut stereo = vec![0.0f32; frames * 2];
        unsafe {
            ap_rs_adjust_channels_f32(stereo.as_mut_ptr(), 2, mono.as_ptr(), 1, frames);
        }
        for f in 0..frames {
            assert_eq!(stereo[f * 2], mono[f]);
            assert_eq!(stereo[f * 2 + 1], mono[f]);
        }

        // Stereo -> Mono (downmix average, 13 frames)
        let src_stereo: Vec<f32> = (0..frames * 2).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let mut out_mono = vec![0.0f32; frames];
        unsafe {
            ap_rs_adjust_channels_f32(out_mono.as_mut_ptr(), 1, src_stereo.as_ptr(), 2, frames);
        }
        for f in 0..frames {
            let expected = (src_stereo[f * 2] + src_stereo[f * 2 + 1]) * 0.5;
            assert_f32_near(out_mono[f], expected, 1e-6);
        }

        // Mono -> 4ch (dup 0,1; zero 2,3)
        let mut quad = vec![-9.0f32; frames * 4];
        unsafe {
            ap_rs_adjust_channels_f32(quad.as_mut_ptr(), 4, mono.as_ptr(), 1, frames);
        }
        for f in 0..frames {
            assert_eq!(quad[f * 4], mono[f]);
            assert_eq!(quad[f * 4 + 1], mono[f]);
            assert_eq!(quad[f * 4 + 2], 0.0);
            assert_eq!(quad[f * 4 + 3], 0.0);
        }

        // 4ch -> 2ch (keep first 2)
        let mut back_stereo = vec![0.0f32; frames * 2];
        let src_quad: Vec<f32> = (0..frames * 4).map(|i| i as f32).collect();
        unsafe {
            ap_rs_adjust_channels_f32(back_stereo.as_mut_ptr(), 2, src_quad.as_ptr(), 4, frames);
        }
        for f in 0..frames {
            assert_eq!(back_stereo[f * 2], src_quad[f * 4]);
            assert_eq!(back_stereo[f * 2 + 1], src_quad[f * 4 + 1]);
        }

        // 2ch -> 4ch in-place expansion
        let mut inplace = vec![0.0f32; 5 * 4];
        for i in 0..10 {
            inplace[i] = (i + 1) as f32;
        }
        unsafe {
            ap_rs_adjust_channels_f32(inplace.as_mut_ptr(), 4, inplace.as_ptr(), 2, 5);
        }
        for f in 0..5 {
            assert_eq!(inplace[f * 4], (f * 2 + 1) as f32);
            assert_eq!(inplace[f * 4 + 1], (f * 2 + 2) as f32);
            assert_eq!(inplace[f * 4 + 2], 0.0);
            assert_eq!(inplace[f * 4 + 3], 0.0);
        }
    }

    #[test]
    fn test_adjust_channels_i16_upmix_downmix_and_overflow() {
        let frames = 19usize; // non-multiple of 8/16
        let mono: Vec<i16> = (0..frames).map(|i| (i as i16) * 1000 - 9000).collect();
        let mut stereo = vec![0i16; frames * 2];
        unsafe {
            ap_rs_adjust_channels_i16(stereo.as_mut_ptr(), 2, mono.as_ptr(), 1, frames);
        }
        for f in 0..frames {
            assert_eq!(stereo[f * 2], mono[f]);
            assert_eq!(stereo[f * 2 + 1], mono[f]);
        }

        // Stereo -> Mono including extreme i16 values (no overflow)
        let mut src_stereo = vec![0i16; frames * 2];
        src_stereo[0] = i16::MAX;
        src_stereo[1] = i16::MAX;
        src_stereo[2] = i16::MIN;
        src_stereo[3] = i16::MIN;
        src_stereo[4] = i16::MAX;
        src_stereo[5] = i16::MIN;
        for f in 3..frames {
            src_stereo[f * 2] = (f as i16) * 500;
            src_stereo[f * 2 + 1] = -(f as i16) * 100;
        }
        let mut out_mono = vec![0i16; frames];
        unsafe {
            ap_rs_adjust_channels_i16(out_mono.as_mut_ptr(), 1, src_stereo.as_ptr(), 2, frames);
        }
        assert_eq!(out_mono[0], i16::MAX);
        assert_eq!(out_mono[1], i16::MIN);
        assert_eq!(out_mono[2], -1); // (32767 + -32768) >> 1 == -1
        for f in 3..frames {
            let expected = ((src_stereo[f * 2] as i32 + src_stereo[f * 2 + 1] as i32) >> 1) as i16;
            assert_eq!(out_mono[f], expected);
        }

        // In-place mono -> stereo
        let mut inplace = vec![0i16; 9 * 2];
        for i in 0..9 {
            inplace[i] = (i as i16 + 1) * 111;
        }
        unsafe {
            ap_rs_adjust_channels_i16(inplace.as_mut_ptr(), 2, inplace.as_ptr(), 1, 9);
        }
        for f in 0..9 {
            let v = (f as i16 + 1) * 111;
            assert_eq!(inplace[f * 2], v);
            assert_eq!(inplace[f * 2 + 1], v);
        }
    }

    #[test]
    fn test_convert_i16_f32_roundtrip_and_clamping() {
        for &len in &[0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 23] {
            let src_i16: Vec<i16> = (0..len)
                .map(|i| match i % 5 {
                    0 => i16::MIN,
                    1 => -16384,
                    2 => 0,
                    3 => 16384,
                    _ => i16::MAX,
                })
                .collect();
            let mut mid_f32 = vec![0.0f32; len];
            let mut back_i16 = vec![0i16; len];
            unsafe {
                ap_rs_convert_i16_to_f32(mid_f32.as_mut_ptr(), src_i16.as_ptr(), len);
                ap_rs_convert_f32_to_i16(back_i16.as_mut_ptr(), mid_f32.as_ptr(), len);
            }
            for i in 0..len {
                assert_eq!(mid_f32[i], (src_i16[i] as f32) / 32768.0);
                assert_eq!(back_i16[i], src_i16[i], "roundtrip failed at len={len} i={i}");
            }
        }

        // Extreme f32 -> i16 clamping, rounding, NaN, Inf
        let src = [
            -2.0f32,
            -1.0,
            -0.5 / 32768.0,
            0.0,
            0.5 / 32768.0,
            1.0,
            2.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5,
        ];
        let mut dst = [0i16; 11];
        unsafe {
            ap_rs_convert_f32_to_i16(dst.as_mut_ptr(), src.as_ptr(), src.len());
        }
        assert_eq!(
            dst,
            [
                i16::MIN,
                i16::MIN,
                -1,
                0,
                1,
                i16::MAX,
                i16::MAX,
                0,
                i16::MAX,
                i16::MIN,
                16384
            ]
        );
    }

    #[test]
    fn test_convert_i32_f32_and_clamping() {
        let src_i32 = [
            i32::MIN,
            -1_073_741_824, // -0.5
            0,
            1_073_741_824, // +0.5
            i32::MAX,
            123_456_768,
            -536_870_912, // -0.25
        ];
        let mut mid_f32 = [0.0f32; 7];
        unsafe {
            ap_rs_convert_i32_to_f32(mid_f32.as_mut_ptr(), src_i32.as_ptr(), src_i32.len());
        }
        assert_eq!(mid_f32[0], -1.0);
        assert_eq!(mid_f32[1], -0.5);
        assert_eq!(mid_f32[2], 0.0);
        assert_eq!(mid_f32[3], 0.5);
        assert_f32_near(mid_f32[4], 1.0, 1e-7);
        assert_eq!(mid_f32[6], -0.25);

        // f32 -> i32 with non-multiple-of-4 length (9)
        let src_f32 = [
            -2.0f32,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            3.0,
            f32::NAN,
            f32::INFINITY,
        ];
        let mut out_i32 = [0i32; 9];
        unsafe {
            ap_rs_convert_f32_to_i32(out_i32.as_mut_ptr(), src_f32.as_ptr(), src_f32.len());
        }
        assert_eq!(out_i32[0], i32::MIN);
        assert_eq!(out_i32[1], i32::MIN);
        assert_eq!(out_i32[2], -1_073_741_824);
        assert_eq!(out_i32[3], 0);
        assert_eq!(out_i32[4], 1_073_741_824);
        assert_eq!(out_i32[5], i32::MAX);
        assert_eq!(out_i32[6], i32::MAX);
        assert_eq!(out_i32[7], 0);
        assert_eq!(out_i32[8], i32::MAX);
    }

    #[test]
    fn test_remix_matrix_f32_stereo_and_surround_downmix() {
        // 1) 2x2 stereo swap + gain (7 frames, non-multiple of 4)
        let frames = 7usize;
        let src2: Vec<f32> = (0..frames * 2).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let mat2x2 = [
            0.25f32, 0.75, // out0 = 0.25*L + 0.75*R
            1.0, -0.5,     // out1 = 1.00*L - 0.50*R
        ];
        let mut dst2 = vec![0.0f32; frames * 2];
        unsafe {
            ap_rs_remix_matrix_f32(dst2.as_mut_ptr(), 2, src2.as_ptr(), 2, mat2x2.as_ptr(), frames);
        }
        for f in 0..frames {
            let l = src2[f * 2];
            let r = src2[f * 2 + 1];
            assert_f32_near(dst2[f * 2], 0.25 * l + 0.75 * r, 1e-6);
            assert_f32_near(dst2[f * 2 + 1], 1.0 * l - 0.5 * r, 1e-6);
        }

        // 2) 5.1 (6ch: FL, FR, FC, LFE, BL, BR) -> Stereo (2ch) ITU-R downmix
        let c_gain = 0.70710677f32;
        let mat_51_to_2: [f32; 12] = [
            1.0, 0.0, c_gain, 0.0, c_gain, 0.0, // L_out
            0.0, 1.0, c_gain, 0.0, 0.0, c_gain, // R_out
        ];
        let frames_51 = 5usize;
        let src_51: Vec<f32> = (0..frames_51 * 6)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let mut dst_st = vec![0.0f32; frames_51 * 2];
        unsafe {
            ap_rs_remix_matrix_f32(
                dst_st.as_mut_ptr(),
                2,
                src_51.as_ptr(),
                6,
                mat_51_to_2.as_ptr(),
                frames_51,
            );
        }
        for f in 0..frames_51 {
            let s = &src_51[f * 6..(f + 1) * 6];
            let exp_l = s[0] + c_gain * s[2] + c_gain * s[4];
            let exp_r = s[1] + c_gain * s[2] + c_gain * s[5];
            assert_f32_near(dst_st[f * 2], exp_l, 1e-5);
            assert_f32_near(dst_st[f * 2 + 1], exp_r, 1e-5);
        }

        // 3) 2x2 in-place remix
        let mut inplace = src2.clone();
        unsafe {
            ap_rs_remix_matrix_f32(
                inplace.as_mut_ptr(),
                2,
                inplace.as_ptr(),
                2,
                mat2x2.as_ptr(),
                frames,
            );
        }
        for i in 0..dst2.len() {
            assert_f32_near(inplace[i], dst2[i], 1e-6);
        }
    }
}
