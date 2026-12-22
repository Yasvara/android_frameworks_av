// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Rust Edition 2024 + baseline AArch64 NEON128 hotpaths for vendor audio effects
//! (libldnhncr, libhapticgenerator, libvisualizer, libdynproc).
//!
//! All kernels are zero-allocation and realtime-safe (`SCHED_FIFO`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

const K_MIN_LOG_ABS_VALUE: f32 =
    0.032_767_f32;
const K_FIXED_POINT_LIMIT: f32 = 32767.0_f32;
const LN_2: f32 = core::f32::consts::LN_2;

/// Bit-exact port of `le_fx::math::fast_log2` without type-punning UB.
#[inline]
fn fast_log2(val: f32) -> f32 {
    let mut x = val.to_bits() as i32;
    let log_2 = ((x >> 23) & 255) - 128;
    x &= !(255 << 23);
    x += 127 << 23;
    let m = f32::from_bits(x as u32);
    let poly = ((-1.0_f32 / 3.0_f32) * m + 2.0_f32) * m - (2.0_f32 / 3.0_f32);
    poly + (log_2 as f32)
}

#[inline]
fn fast_log(val: f32) -> f32 {
    fast_log2(val) * LN_2
}

/// `dst[i] += src[i]` for `i in 0..count` (NEON128 8 floats/iter).
///
/// # Safety
/// - If `count > 0`, `dst` must be writable and `src` readable for `count` `f32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_accumulate_f32(dst: *mut f32, src: *const f32, count: usize) {
    if dst.is_null() || src.is_null() || count == 0 {
        return;
    }
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Loop conditions guarantee 8 / 4 readable and writable floats.
        unsafe {
            while i + 8 <= count {
                let d0 = vld1q_f32(dst.add(i));
                let s0 = vld1q_f32(src.add(i));
                let d1 = vld1q_f32(dst.add(i + 4));
                let s1 = vld1q_f32(src.add(i + 4));
                vst1q_f32(dst.add(i), vaddq_f32(d0, s0));
                vst1q_f32(dst.add(i + 4), vaddq_f32(d1, s1));
                i += 8;
            }
            while i + 4 <= count {
                let d0 = vld1q_f32(dst.add(i));
                let s0 = vld1q_f32(src.add(i));
                vst1q_f32(dst.add(i), vaddq_f32(d0, s0));
                i += 4;
            }
        }
    }
    while i < count {
        // SAFETY: `i < count` within caller-guaranteed bounds.
        unsafe {
            *dst.add(i) += *src.add(i);
        }
        i += 1;
    }
}

/// LoudnessEnhancer adaptive DRC in-place compressor.
///
/// # Safety
/// - `buffer` must be valid for reads and writes of `frame_count * channel_count` `f32` elements.
/// - `state` and `compressor_gain` must be valid, non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_drc_compress_f32(
    buffer: *mut f32,
    frame_count: usize,
    channel_count: usize,
    input_amp: f32,
    inverse_scale: f32,
    knee_threshold: f32,
    alpha_attack: f32,
    alpha_release: f32,
    slope: f32,
    state: *mut f32,
    compressor_gain: *mut f32,
) {
    if buffer.is_null()
        || state.is_null()
        || compressor_gain.is_null()
        || frame_count == 0
        || channel_count == 0
    {
        return;
    }

    // SAFETY: Caller guarantees `state` and `compressor_gain` are valid writable pointers.
    let mut st = unsafe { *state };
    // SAFETY: Checked above.
    let mut gain = unsafe { *compressor_gain };

    #[inline(always)]
    fn step_envelope(
        max_abs_x: f32,
        knee_threshold: f32,
        alpha_attack: f32,
        alpha_release: f32,
        slope: f32,
        st: &mut f32,
        gain: &mut f32,
    ) -> f32 {
        let clamped_in = if max_abs_x > K_MIN_LOG_ABS_VALUE {
            max_abs_x
        } else {
            K_MIN_LOG_ABS_VALUE
        };
        let max_abs_x_db = fast_log(clamped_in);
        let overshoot = max_abs_x_db - knee_threshold;
        let rect = if overshoot > 0.0 { overshoot } else { 0.0 };
        let cv = rect * slope;
        let prev_state = *st;
        let alpha = if cv <= prev_state {
            alpha_attack
        } else {
            alpha_release
        };
        *st = alpha * prev_state + (1.0 - alpha) * cv;
        *gain *= (*st - prev_state).exp();
        *gain
    }

    if channel_count == 2 {
        // Stereo fast-path (dominates Android media playback).
        for f in 0..frame_count {
            let base = f * 2;
            // SAFETY: `base + 1 < frame_count * 2`.
            unsafe {
                let v0 = *buffer.add(base) * input_amp;
                let v1 = *buffer.add(base + 1) * input_amp;
                let max_abs_x = v0.abs().max(v1.abs());
                let g = step_envelope(
                    max_abs_x,
                    knee_threshold,
                    alpha_attack,
                    alpha_release,
                    slope,
                    &mut st,
                    &mut gain,
                );
                *buffer.add(base) =
                    (v0 * g).clamp(-K_FIXED_POINT_LIMIT, K_FIXED_POINT_LIMIT) * inverse_scale;
                *buffer.add(base + 1) =
                    (v1 * g).clamp(-K_FIXED_POINT_LIMIT, K_FIXED_POINT_LIMIT) * inverse_scale;
            }
        }
    } else if channel_count == 1 {
        for f in 0..frame_count {
            // SAFETY: `f < frame_count`.
            unsafe {
                let v0 = *buffer.add(f) * input_amp;
                let g = step_envelope(
                    v0.abs(),
                    knee_threshold,
                    alpha_attack,
                    alpha_release,
                    slope,
                    &mut st,
                    &mut gain,
                );
                *buffer.add(f) =
                    (v0 * g).clamp(-K_FIXED_POINT_LIMIT, K_FIXED_POINT_LIMIT) * inverse_scale;
            }
        }
    } else {
        // General multichannel path (NEON128 per frame when channel_count >= 4).
        for f in 0..frame_count {
            let frame_ptr = {
                // SAFETY: `f * channel_count` is within `frame_count * channel_count`.
                unsafe { buffer.add(f * channel_count) }
            };
            let mut c = 0usize;
            #[cfg(target_arch = "aarch64")]
            let mut max_abs_x = {
                // SAFETY: `c + 4 <= channel_count` within frame bounds.
                unsafe {
                    let vamp = vdupq_n_f32(input_amp);
                    let mut vmax = vdupq_n_f32(0.0);
                    while c + 4 <= channel_count {
                        let v = vmulq_f32(vld1q_f32(frame_ptr.add(c)), vamp);
                        vst1q_f32(frame_ptr.add(c), v);
                        vmax = vmaxq_f32(vmax, vabsq_f32(v));
                        c += 4;
                    }
                    vmaxvq_f32(vmax)
                }
            };
            #[cfg(not(target_arch = "aarch64"))]
            let mut max_abs_x = 0.0_f32;
            while c < channel_count {
                // SAFETY: `c < channel_count`.
                unsafe {
                    let v = *frame_ptr.add(c) * input_amp;
                    *frame_ptr.add(c) = v;
                    max_abs_x = max_abs_x.max(v.abs());
                }
                c += 1;
            }

            let g = step_envelope(
                max_abs_x,
                knee_threshold,
                alpha_attack,
                alpha_release,
                slope,
                &mut st,
                &mut gain,
            );

            let mut c2 = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: `c2 + 4 <= channel_count` within frame bounds.
                unsafe {
                    let vg = vdupq_n_f32(g);
                    let vinv = vdupq_n_f32(inverse_scale);
                    let vmin = vdupq_n_f32(-K_FIXED_POINT_LIMIT);
                    let vmax = vdupq_n_f32(K_FIXED_POINT_LIMIT);
                    while c2 + 4 <= channel_count {
                        let x = vmulq_f32(vld1q_f32(frame_ptr.add(c2)), vg);
                        let cl = vminq_f32(vmaxq_f32(x, vmin), vmax);
                        vst1q_f32(frame_ptr.add(c2), vmulq_f32(cl, vinv));
                        c2 += 4;
                    }
                }
            }
            while c2 < channel_count {
                // SAFETY: `c2 < channel_count`.
                unsafe {
                    let x = *frame_ptr.add(c2) * g;
                    *frame_ptr.add(c2) =
                        x.clamp(-K_FIXED_POINT_LIMIT, K_FIXED_POINT_LIMIT) * inverse_scale;
                }
                c2 += 1;
            }
        }
    }

    // SAFETY: Caller guarantees `state` and `compressor_gain` are valid writable pointers.
    unsafe {
        *state = st;
        *compressor_gain = gain;
    }
}

/// HapticGenerator `Ramp::process`: `out[i] = max(in[i], 0.0f)` (NEON128 8 floats/iter).
///
/// # Safety
/// - If `sample_count > 0`, `out` must be writable and `input` readable for `sample_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_hg_ramp_f32(out: *mut f32, input: *const f32, sample_count: usize) {
    if out.is_null() || input.is_null() || sample_count == 0 {
        return;
    }
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Loop bounds guarantee 8 / 4 readable & writable floats.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            while i + 8 <= sample_count {
                let a = vld1q_f32(input.add(i));
                let b = vld1q_f32(input.add(i + 4));
                vst1q_f32(out.add(i), vmaxq_f32(a, zero));
                vst1q_f32(out.add(i + 4), vmaxq_f32(b, zero));
                i += 8;
            }
            while i + 4 <= sample_count {
                let a = vld1q_f32(input.add(i));
                vst1q_f32(out.add(i), vmaxq_f32(a, zero));
                i += 4;
            }
        }
    }
    while i < sample_count {
        // SAFETY: `i < sample_count`.
        unsafe {
            let v = *input.add(i);
            *out.add(i) = if v >= 0.0 { v } else { 0.0 };
        }
        i += 1;
    }
}

/// HapticGenerator `SlowEnvelope` abs stage: `out[i] = |input[i]|` (NEON128 8 floats/iter).
///
/// # Safety
/// - If `sample_count > 0`, `out` must be writable and `input` readable for `sample_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_hg_abs_f32(out: *mut f32, input: *const f32, sample_count: usize) {
    if out.is_null() || input.is_null() || sample_count == 0 {
        return;
    }
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Loop bounds guarantee 8 / 4 readable & writable floats.
        unsafe {
            while i + 8 <= sample_count {
                let a = vld1q_f32(input.add(i));
                let b = vld1q_f32(input.add(i + 4));
                vst1q_f32(out.add(i), vabsq_f32(a));
                vst1q_f32(out.add(i + 4), vabsq_f32(b));
                i += 8;
            }
            while i + 4 <= sample_count {
                vst1q_f32(out.add(i), vabsq_f32(vld1q_f32(input.add(i))));
                i += 4;
            }
        }
    }
    while i < sample_count {
        // SAFETY: `i < sample_count`.
        unsafe {
            *out.add(i) = (*input.add(i)).abs();
        }
        i += 1;
    }
}

/// HapticGenerator `Distortion` coring stage: `x = input_gain * in[i]; out[i] = x^3 / (thresh + x^2)`.
///
/// # Safety
/// - If `sample_count > 0`, `out` must be writable and `input` readable for `sample_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_hg_distortion_coring_f32(
    out: *mut f32,
    input: *const f32,
    sample_count: usize,
    input_gain: f32,
    cube_threshold: f32,
) {
    if out.is_null() || input.is_null() || sample_count == 0 {
        return;
    }
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Loop bounds guarantee 4 readable & writable floats per iteration.
        unsafe {
            let vgain = vdupq_n_f32(input_gain);
            let vthresh = vdupq_n_f32(cube_threshold);
            while i + 4 <= sample_count {
                let x = vmulq_f32(vld1q_f32(input.add(i)), vgain);
                let x2 = vmulq_f32(x, x);
                let x3 = vmulq_f32(x2, x);
                let denom = vaddq_f32(vthresh, x2);
                vst1q_f32(out.add(i), vdivq_f32(x3, denom));
                i += 4;
            }
        }
    }
    while i < sample_count {
        // SAFETY: `i < sample_count`.
        unsafe {
            let x = input_gain * *input.add(i);
            let x2 = x * x;
            *out.add(i) = (x2 * x) / (cube_threshold + x2);
        }
        i += 1;
    }
}

/// HapticGenerator `Distortion` soft limiter in-place: `buf[i] = output_gain * x / (1 + |x|)`.
///
/// # Safety
/// - If `sample_count > 0`, `buf` must be readable and writable for `sample_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_hg_distortion_limiter_f32(
    buf: *mut f32,
    sample_count: usize,
    output_gain: f32,
) {
    if buf.is_null() || sample_count == 0 {
        return;
    }
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Loop bounds guarantee 4 readable & writable floats per iteration.
        unsafe {
            let vgain = vdupq_n_f32(output_gain);
            let vone = vdupq_n_f32(1.0);
            while i + 4 <= sample_count {
                let x = vld1q_f32(buf.add(i));
                let num = vmulq_f32(vgain, x);
                let denom = vaddq_f32(vone, vabsq_f32(x));
                vst1q_f32(buf.add(i), vdivq_f32(num, denom));
                i += 4;
            }
        }
    }
    while i < sample_count {
        // SAFETY: `i < sample_count`.
        unsafe {
            let x = *buf.add(i);
            *buf.add(i) = (output_gain * x) / (1.0 + x.abs());
        }
        i += 1;
    }
}

/// Visualizer fused peak (`max |x|`) and RMS squared accumulator (`sum x^2`) in one NEON128 pass.
///
/// # Safety
/// - If `sample_len > 0`, `input` must be readable for `sample_len` floats.
/// - `out_max_abs` and `out_rms_sq_acc` must be valid, non-null writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_vis_peak_rms_sq_f32(
    input: *const f32,
    sample_len: usize,
    out_max_abs: *mut f32,
    out_rms_sq_acc: *mut f32,
) {
    if out_max_abs.is_null() || out_rms_sq_acc.is_null() {
        return;
    }
    if input.is_null() || sample_len == 0 {
        // SAFETY: Output pointers verified non-null above.
        unsafe {
            *out_max_abs = 0.0;
            *out_rms_sq_acc = 0.0;
        }
        return;
    }

    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    let (mut max_abs, mut rms_sq) = {
        // SAFETY: Loop bounds guarantee 8 / 4 readable floats.
        unsafe {
            let mut vmax0 = vdupq_n_f32(0.0);
            let mut vmax1 = vdupq_n_f32(0.0);
            let mut vsum0 = vdupq_n_f32(0.0);
            let mut vsum1 = vdupq_n_f32(0.0);
            while i + 8 <= sample_len {
                let a = vld1q_f32(input.add(i));
                let b = vld1q_f32(input.add(i + 4));
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(a));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(b));
                vsum0 = vfmaq_f32(vsum0, a, a);
                vsum1 = vfmaq_f32(vsum1, b, b);
                i += 8;
            }
            vmax0 = vmaxq_f32(vmax0, vmax1);
            vsum0 = vaddq_f32(vsum0, vsum1);
            if i + 4 <= sample_len {
                let a = vld1q_f32(input.add(i));
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(a));
                vsum0 = vfmaq_f32(vsum0, a, a);
                i += 4;
            }
            (vmaxvq_f32(vmax0), vaddvq_f32(vsum0))
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    let (mut max_abs, mut rms_sq) = (0.0_f32, 0.0_f32);

    while i < sample_len {
        // SAFETY: `i < sample_len`.
        unsafe {
            let v = *input.add(i);
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            rms_sq += v * v;
        }
        i += 1;
    }

    // SAFETY: Output pointers verified non-null above.
    unsafe {
        *out_max_abs = max_abs;
        *out_rms_sq_acc = rms_sq;
    }
}

/// DynamicsProcessing EqPre/EqPost: scale interleaved `[re, im]` complex bins by per-bin factors.
///
/// # Safety
/// - `complex_interleaved` must be readable/writable for `2 * bin_count` floats.
/// - `factors` must be readable for `bin_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_dp_complex_scale_vec_f32(
    complex_interleaved: *mut f32,
    factors: *const f32,
    bin_count: usize,
) {
    if complex_interleaved.is_null() || factors.is_null() || bin_count == 0 {
        return;
    }
    let mut k = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `k + 4 <= bin_count` guarantees 4 factor floats and 8 complex floats.
        unsafe {
            while k + 4 <= bin_count {
                let f = vld1q_f32(factors.add(k));
                let f_lo = vzip1q_f32(f, f);
                let f_hi = vzip2q_f32(f, f);
                let c0 = vld1q_f32(complex_interleaved.add(k * 2));
                let c1 = vld1q_f32(complex_interleaved.add(k * 2 + 4));
                vst1q_f32(complex_interleaved.add(k * 2), vmulq_f32(c0, f_lo));
                vst1q_f32(complex_interleaved.add(k * 2 + 4), vmulq_f32(c1, f_hi));
                k += 4;
            }
        }
    }
    while k < bin_count {
        // SAFETY: `k < bin_count`.
        unsafe {
            let fk = *factors.add(k);
            *complex_interleaved.add(k * 2) *= fk;
            *complex_interleaved.add(k * 2 + 1) *= fk;
        }
        k += 1;
    }
}

/// DynamicsProcessing MBC/Limiter: scale interleaved `[re, im]` complex bins by a scalar factor.
///
/// # Safety
/// - `complex_interleaved` must be readable/writable for `2 * bin_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_dp_complex_scale_scalar_f32(
    complex_interleaved: *mut f32,
    bin_count: usize,
    factor: f32,
) {
    if complex_interleaved.is_null() || bin_count == 0 {
        return;
    }
    let n = bin_count * 2;
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Loop bounds guarantee 8 / 4 readable & writable floats.
        unsafe {
            let vf = vdupq_n_f32(factor);
            while i + 8 <= n {
                let a = vld1q_f32(complex_interleaved.add(i));
                let b = vld1q_f32(complex_interleaved.add(i + 4));
                vst1q_f32(complex_interleaved.add(i), vmulq_f32(a, vf));
                vst1q_f32(complex_interleaved.add(i + 4), vmulq_f32(b, vf));
                i += 8;
            }
            while i + 4 <= n {
                let a = vld1q_f32(complex_interleaved.add(i));
                vst1q_f32(complex_interleaved.add(i), vmulq_f32(a, vf));
                i += 4;
            }
        }
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *complex_interleaved.add(i) *= factor;
        }
        i += 1;
    }
}

/// DynamicsProcessing MBC/Limiter: sum of `std::norm(c) = re^2 + im^2` over `bin_count` bins.
///
/// # Safety
/// - `complex_interleaved` must be readable for `2 * bin_count` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fx_rs_dp_complex_energy_sum_f32(
    complex_interleaved: *const f32,
    bin_count: usize,
) -> f32 {
    if complex_interleaved.is_null() || bin_count == 0 {
        return 0.0;
    }
    let n = bin_count * 2;
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    let mut sum = {
        // SAFETY: Loop bounds guarantee 8 / 4 readable floats.
        unsafe {
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            while i + 8 <= n {
                let a = vld1q_f32(complex_interleaved.add(i));
                let b = vld1q_f32(complex_interleaved.add(i + 4));
                acc0 = vfmaq_f32(acc0, a, a);
                acc1 = vfmaq_f32(acc1, b, b);
                i += 8;
            }
            acc0 = vaddq_f32(acc0, acc1);
            if i + 4 <= n {
                let a = vld1q_f32(complex_interleaved.add(i));
                acc0 = vfmaq_f32(acc0, a, a);
                i += 4;
            }
            vaddvq_f32(acc0)
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    let mut sum = 0.0_f32;
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let v = *complex_interleaved.add(i);
            sum += v * v;
        }
        i += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_accumulate_and_vis() {
        let mut dst = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let src = [-1.0f32, 0.5, -2.5, 1.0, 0.0, -3.0, 2.0, -4.0, 1.5];
        // SAFETY: Valid stack arrays.
        unsafe {
            fx_rs_accumulate_f32(dst.as_mut_ptr(), src.as_ptr(), dst.len());
        }
        assert!((dst[0] - 0.0).abs() < 1e-6);
        assert!((dst[8] - 10.5).abs() < 1e-6);

        let mut peak = 0.0;
        let mut rms_sq = 0.0;
        // SAFETY: Valid stack arrays.
        unsafe {
            fx_rs_vis_peak_rms_sq_f32(src.as_ptr(), src.len(), &mut peak, &mut rms_sq);
        }
        assert!((peak - 4.0).abs() < 1e-6);
        let expected_sq: f32 = src.iter().map(|x| x * x).sum();
        assert!((rms_sq - expected_sq).abs() < 1e-5);
    }

    #[test]
    fn test_haptic_and_dp_kernels() {
        let inp = [-2.0f32, -0.5, 0.0, 0.5, 1.0, 2.0, -1.0, 3.0, 0.25];
        let mut out = [0.0f32; 9];
        // SAFETY: Valid stack arrays.
        unsafe {
            fx_rs_hg_ramp_f32(out.as_mut_ptr(), inp.as_ptr(), inp.len());
        }
        assert_eq!(out[0], 0.0);
        assert_eq!(out[7], 3.0);

        // SAFETY: Valid stack arrays.
        unsafe {
            fx_rs_hg_distortion_coring_f32(out.as_mut_ptr(), inp.as_ptr(), inp.len(), 2.0, 0.1);
            fx_rs_hg_distortion_limiter_f32(out.as_mut_ptr(), out.len(), 0.5);
        }
        assert!(out[7].is_finite() && out[7] > 0.0);

        let mut cplx = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let fac = [2.0f32, 0.5, 1.0, 0.25, 3.0];
        // SAFETY: Valid stack arrays.
        unsafe {
            fx_rs_dp_complex_scale_vec_f32(cplx.as_mut_ptr(), fac.as_ptr(), 5);
            assert!((cplx[0] - 2.0).abs() < 1e-6);
            assert!((cplx[1] - 4.0).abs() < 1e-6);
            assert!((cplx[8] - 27.0).abs() < 1e-6);
            assert!((cplx[9] - 30.0).abs() < 1e-6);
            let e = fx_rs_dp_complex_energy_sum_f32(cplx.as_ptr(), 5);
            let expected_e: f32 = cplx.iter().map(|x| x * x).sum();
            assert!((e - expected_e).abs() < 1e-3);
        }
    }
}
