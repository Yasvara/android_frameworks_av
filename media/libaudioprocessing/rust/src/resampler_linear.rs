// Copyright (C) 2026 Yasvara OS
// Based on AOSP AudioResamplerOrder1 (Copyright (C) 2007 The Android Open Source Project)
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

//! First-order (linear) fixed-point PCM-16 audio resampler matching AOSP
//! `AudioResamplerOrder1` (`resampleMono16`, `resampleStereo16`).
//!
//! Input samples are 16-bit signed PCM (`i16`), mono or stereo interleaved.
//! Output samples are accumulated (`+=`) as stereo interleaved Q4.27 `i32`
//! pairs scaled by U4.12 left/right volume gains (`vol_l`, `vol_r`).

use core::slice;

/// Number of bits for the fixed-point phase fraction (allows up to ~2x–3.99x downsampling).
pub const K_NUM_PHASE_BITS: u32 = 30;

/// Bitmask for the 30-bit phase fraction (`0x3FFF_FFFF`).
pub const K_PHASE_MASK: u32 = (1u32 << K_NUM_PHASE_BITS) - 1;

/// Multiplier used to compute the fixed-point phase increment (`2^30`).
pub const K_PHASE_MULTIPLIER: f64 = (1u64 << K_NUM_PHASE_BITS) as f64;

/// Number of bits used in interpolation multiply (15 bits avoids `i32` overflow).
pub const K_NUM_INTERP_BITS: u32 = 15;

/// Right-shift applied to the 30-bit phase fraction before interpolation (`30 - 15 = 15`).
pub const K_PRE_INTERP_SHIFT: u32 = K_NUM_PHASE_BITS - K_NUM_INTERP_BITS;

/// Unity gain in float format.
pub const UNITY_GAIN_FLOAT: f32 = 1.0;

/// Unity gain in U4.12 fixed-point format (`1 << 12 = 4096`).
pub const UNITY_GAIN_U4_12: i32 = 1 << 12;

/// Persistent previous-sample state carried across input buffer boundaries for
/// `AudioResamplerOrder1`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApLinearState {
    /// Previous left (or mono) sample (`mX0L`).
    pub x0_l: i32,
    /// Previous right sample (`mX0R`, unused for mono).
    pub x0_r: i32,
}

impl ApLinearState {
    /// Creates a zero-initialized linear resampler state.
    #[inline]
    pub const fn new() -> Self {
        Self { x0_l: 0, x0_r: 0 }
    }

    /// Resets cached boundary samples to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.x0_l = 0;
        self.x0_r = 0;
    }
}

/// Exact AOSP `AudioResamplerOrder1::Interp`:
/// `x0 + (((x1 - x0) * (int32_t)(f >> kPreInterpShift)) >> kNumInterpBits)`.
///
/// Masks `f` with `K_PHASE_MASK` so the shifted fraction is guaranteed to be in `0..=32767`,
/// avoiding signed 32-bit overflow for all `i16`-range inputs.
#[inline(always)]
pub fn interp(x0: i32, x1: i32, f: u32) -> i32 {
    let frac = ((f & K_PHASE_MASK) >> K_PRE_INTERP_SHIFT) as i32;
    x0.wrapping_add((x1.wrapping_sub(x0).wrapping_mul(frac)) >> K_NUM_INTERP_BITS)
}

/// Exact AOSP `AudioResamplerOrder1::Advance`:
/// advances `frac` by `inc`, adds the integer carry (`>> 30`) to `index`,
/// and masks `frac` back to 30 bits.
#[inline(always)]
pub fn advance(index: &mut usize, frac: &mut u32, inc: u32) {
    let next = (*frac as u64) + (inc as u64);
    *index += (next >> K_NUM_PHASE_BITS) as usize;
    *frac = (next as u32) & K_PHASE_MASK;
}

/// Computes the fixed-point phase increment matching `AudioResampler::setSampleRate`:
/// `(uint32_t)((kPhaseMultiplier * inSampleRate) / outSampleRate)`.
#[inline]
pub fn phase_increment(in_sample_rate: i32, out_sample_rate: i32) -> u32 {
    if in_sample_rate <= 0 || out_sample_rate <= 0 {
        return 0;
    }
    ((K_PHASE_MULTIPLIER * (in_sample_rate as f64)) / (out_sample_rate as f64)) as u32
}

/// Clamps float volume to `[0.0, 1.0]`, mapping `NaN` and negative values to `0.0`,
/// matching `AudioResampler::clampFloatVol`.
#[inline]
pub fn clamp_float_vol(volume: f32) -> f32 {
    if volume > UNITY_GAIN_FLOAT {
        UNITY_GAIN_FLOAT
    } else if volume >= 0.0 {
        volume
    } else {
        0.0
    }
}

/// Converts a float gain to U4.12 fixed-point (`0..=4096`), matching `u4_12_from_float(clampFloatVol(v))`.
#[inline]
pub fn volume_u4_12_from_float(volume: f32) -> i32 {
    (clamp_float_vol(volume) * (UNITY_GAIN_U4_12 as f32)) as i32
}

/// Upper bound on input frames required to generate `out_frames`, matching
/// `AudioResampler::getInFrameCountRequired`.
#[inline]
pub fn in_frames_required(out_frames: usize, in_sample_rate: i32, out_sample_rate: i32) -> usize {
    if out_frames == 0 || in_sample_rate <= 0 || out_sample_rate <= 0 {
        return 0;
    }
    let out_sr = out_sample_rate as u64;
    let num = (out_frames as u64)
        .saturating_mul(in_sample_rate as u64)
        .saturating_add(out_sr - 1);
    (num / out_sr) as usize
}

/// Resamples mono `i16` input into stereo interleaved Q4.27 `i32` output (accumulating `+=`).
///
/// Returns `(out_frames_produced, consumed_in_frames)`.
/// When `consumed_in_frames >= in_frames`, `st.x0_l` is updated to the last input sample
/// and `consumed_in_frames - in_frames` represents any integer phase overshoot into the next buffer.
#[inline]
pub fn resample_mono16(
    st: &mut ApLinearState,
    out: &mut [i32],
    out_frames: usize,
    inp: &[i16],
    in_frames: usize,
    phase: &mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
) -> (usize, usize) {
    let out_frames = out_frames.min(out.len() / 2);
    let in_frames = in_frames.min(inp.len());
    if out_frames == 0 || in_frames == 0 {
        return (0, 0);
    }

    let out_samples = out_frames * 2;
    let mut out_idx: usize = 0;
    let mut in_idx: usize = 0;
    let mut phase_frac: u32 = *phase & K_PHASE_MASK;
    let x0_l = st.x0_l;

    // Boundary case: interpolate between cached state `x0_l` and `inp[0]`.
    // SAFETY: `in_frames > 0` so index `0` is in bounds; `out_idx + 1 < out_samples <= out.len()`.
    let in0 = unsafe { *inp.get_unchecked(0) } as i32;
    while out_idx < out_samples && in_idx == 0 {
        let sample = interp(x0_l, in0, phase_frac);
        unsafe {
            let l = out.get_unchecked_mut(out_idx);
            *l = (*l).wrapping_add(vol_l.wrapping_mul(sample));
            let r = out.get_unchecked_mut(out_idx + 1);
            *r = (*r).wrapping_add(vol_r.wrapping_mul(sample));
        }
        out_idx += 2;
        advance(&mut in_idx, &mut phase_frac, phase_inc);
    }

    // General case: `in_idx >= 1` and `in_idx < in_frames`.
    // SAFETY: `1 <= in_idx < in_frames <= inp.len()`, `out_idx + 1 < out_samples <= out.len()`.
    while out_idx < out_samples && in_idx < in_frames {
        let (s0, s1) = unsafe {
            (
                *inp.get_unchecked(in_idx - 1) as i32,
                *inp.get_unchecked(in_idx) as i32,
            )
        };
        let sample = interp(s0, s1, phase_frac);
        unsafe {
            let l = out.get_unchecked_mut(out_idx);
            *l = (*l).wrapping_add(vol_l.wrapping_mul(sample));
            let r = out.get_unchecked_mut(out_idx + 1);
            *r = (*r).wrapping_add(vol_r.wrapping_mul(sample));
        }
        out_idx += 2;
        advance(&mut in_idx, &mut phase_frac, phase_inc);
    }

    if in_idx > 0 {
        let last_idx = in_idx.min(in_frames) - 1;
        // SAFETY: `last_idx < in_frames <= inp.len()`.
        st.x0_l = unsafe { *inp.get_unchecked(last_idx) } as i32;
    }

    *phase = phase_frac;
    (out_idx / 2, in_idx)
}

/// Resamples stereo interleaved `i16` input into stereo interleaved Q4.27 `i32` output
/// (accumulating `+=`).
///
/// Returns `(out_frames_produced, consumed_in_frames)`.
/// When `consumed_in_frames >= in_frames`, `st.x0_l` and `st.x0_r` are updated to the last
/// input stereo frame and `consumed_in_frames - in_frames` represents any integer phase
/// overshoot into the next buffer.
#[inline]
pub fn resample_stereo16(
    st: &mut ApLinearState,
    out: &mut [i32],
    out_frames: usize,
    inp: &[i16],
    in_frames: usize,
    phase: &mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
) -> (usize, usize) {
    let out_frames = out_frames.min(out.len() / 2);
    let in_frames = in_frames.min(inp.len() / 2);
    if out_frames == 0 || in_frames == 0 {
        return (0, 0);
    }

    let out_samples = out_frames * 2;
    let mut out_idx: usize = 0;
    let mut in_idx: usize = 0;
    let mut phase_frac: u32 = *phase & K_PHASE_MASK;
    let x0_l = st.x0_l;
    let x0_r = st.x0_r;

    // Boundary case: interpolate between cached state `(x0_l, x0_r)` and `(inp[0], inp[1])`.
    // SAFETY: `in_frames > 0` so indices `0, 1` are in bounds; `out_idx + 1 < out_samples <= out.len()`.
    let (in0_l, in0_r) = unsafe {
        (
            *inp.get_unchecked(0) as i32,
            *inp.get_unchecked(1) as i32,
        )
    };
    while out_idx < out_samples && in_idx == 0 {
        let sample_l = interp(x0_l, in0_l, phase_frac);
        let sample_r = interp(x0_r, in0_r, phase_frac);
        unsafe {
            let l = out.get_unchecked_mut(out_idx);
            *l = (*l).wrapping_add(vol_l.wrapping_mul(sample_l));
            let r = out.get_unchecked_mut(out_idx + 1);
            *r = (*r).wrapping_add(vol_r.wrapping_mul(sample_r));
        }
        out_idx += 2;
        advance(&mut in_idx, &mut phase_frac, phase_inc);
    }

    // General case: `in_idx >= 1` and `in_idx < in_frames`.
    // SAFETY: `1 <= in_idx < in_frames` so `in_idx * 2 - 2 ..= in_idx * 2 + 1 < in_frames * 2 <= inp.len()`.
    while out_idx < out_samples && in_idx < in_frames {
        let base = in_idx * 2;
        let (s0_l, s0_r, s1_l, s1_r) = unsafe {
            (
                *inp.get_unchecked(base - 2) as i32,
                *inp.get_unchecked(base - 1) as i32,
                *inp.get_unchecked(base) as i32,
                *inp.get_unchecked(base + 1) as i32,
            )
        };
        let sample_l = interp(s0_l, s1_l, phase_frac);
        let sample_r = interp(s0_r, s1_r, phase_frac);
        unsafe {
            let l = out.get_unchecked_mut(out_idx);
            *l = (*l).wrapping_add(vol_l.wrapping_mul(sample_l));
            let r = out.get_unchecked_mut(out_idx + 1);
            *r = (*r).wrapping_add(vol_r.wrapping_mul(sample_r));
        }
        out_idx += 2;
        advance(&mut in_idx, &mut phase_frac, phase_inc);
    }

    if in_idx > 0 {
        let last_base = (in_idx.min(in_frames) - 1) * 2;
        // SAFETY: `last_base + 1 < in_frames * 2 <= inp.len()`.
        unsafe {
            st.x0_l = *inp.get_unchecked(last_base) as i32;
            st.x0_r = *inp.get_unchecked(last_base + 1) as i32;
        }
    }

    *phase = phase_frac;
    (out_idx / 2, in_idx)
}

/// C-ABI entry point for mono 16-bit PCM linear resampling (`AudioResamplerOrder1::resampleMono16`).
///
/// Accumulates `out_frames` stereo interleaved Q4.27 `i32` frames into `out` (`out_frames * 2`
/// elements). Writes the consumed input frame count to `consumed_in` (if non-null) and updates
/// `*phase_in_out` and `*st`. Returns the number of output frames produced.
///
/// # Safety
/// - `st` and `phase_in_out` must be valid, aligned, non-null pointers.
/// - If `out_frames > 0`, `out` must point to at least `out_frames * 2` writable `i32` values.
/// - If `in_frames > 0`, `inp` must point to at least `in_frames` readable `i16` values.
/// - If `consumed_in` is non-null, it must be valid and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_linear_resample_mono16(
    st: *mut ApLinearState,
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    phase_in_out: *mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
    consumed_in: *mut usize,
) -> usize {
    if st.is_null() || phase_in_out.is_null() {
        if !consumed_in.is_null() {
            unsafe { *consumed_in = 0 };
        }
        return 0;
    }
    if out_frames == 0 || in_frames == 0 || out.is_null() || inp.is_null() {
        if !consumed_in.is_null() {
            unsafe { *consumed_in = 0 };
        }
        return 0;
    }

    let Some(out_len) = out_frames.checked_mul(2) else {
        if !consumed_in.is_null() {
            unsafe { *consumed_in = 0 };
        }
        return 0;
    };

    // SAFETY: Caller guarantees valid buffers for `out_len` and `in_frames`.
    let (st_ref, out_slice, in_slice, phase_ref) = unsafe {
        (
            &mut *st,
            slice::from_raw_parts_mut(out, out_len),
            slice::from_raw_parts(inp, in_frames),
            &mut *phase_in_out,
        )
    };

    let (produced, consumed) = resample_mono16(
        st_ref,
        out_slice,
        out_frames,
        in_slice,
        in_frames,
        phase_ref,
        phase_inc,
        vol_l,
        vol_r,
    );

    if !consumed_in.is_null() {
        unsafe { *consumed_in = consumed };
    }
    produced
}

/// C-ABI entry point for stereo 16-bit PCM linear resampling (`AudioResamplerOrder1::resampleStereo16`).
///
/// Accumulates `out_frames` stereo interleaved Q4.27 `i32` frames into `out` (`out_frames * 2`
/// elements). Writes the consumed input frame count to `consumed_in` (if non-null) and updates
/// `*phase_in_out` and `*st`. Returns the number of output frames produced.
///
/// # Safety
/// - `st` and `phase_in_out` must be valid, aligned, non-null pointers.
/// - If `out_frames > 0`, `out` must point to at least `out_frames * 2` writable `i32` values.
/// - If `in_frames > 0`, `inp` must point to at least `in_frames * 2` readable `i16` values.
/// - If `consumed_in` is non-null, it must be valid and writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_linear_resample_stereo16(
    st: *mut ApLinearState,
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    phase_in_out: *mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
    consumed_in: *mut usize,
) -> usize {
    if st.is_null() || phase_in_out.is_null() {
        if !consumed_in.is_null() {
            unsafe { *consumed_in = 0 };
        }
        return 0;
    }
    if out_frames == 0 || in_frames == 0 || out.is_null() || inp.is_null() {
        if !consumed_in.is_null() {
            unsafe { *consumed_in = 0 };
        }
        return 0;
    }

    let (Some(out_len), Some(in_len)) = (out_frames.checked_mul(2), in_frames.checked_mul(2)) else {
        if !consumed_in.is_null() {
            unsafe { *consumed_in = 0 };
        }
        return 0;
    };

    // SAFETY: Caller guarantees valid buffers for `out_len` and `in_len`.
    let (st_ref, out_slice, in_slice, phase_ref) = unsafe {
        (
            &mut *st,
            slice::from_raw_parts_mut(out, out_len),
            slice::from_raw_parts(inp, in_len),
            &mut *phase_in_out,
        )
    };

    let (produced, consumed) = resample_stereo16(
        st_ref,
        out_slice,
        out_frames,
        in_slice,
        in_frames,
        phase_ref,
        phase_inc,
        vol_l,
        vol_r,
    );

    if !consumed_in.is_null() {
        unsafe { *consumed_in = consumed };
    }
    produced
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHASE_HALF: u32 = 1u32 << (K_NUM_PHASE_BITS - 1); // 0.5x
    const PHASE_ONE: u32 = 1u32 << K_NUM_PHASE_BITS; // 1.0x
    const PHASE_TWO: u32 = 1u32 << (K_NUM_PHASE_BITS + 1); // 2.0x

    #[test]
    fn test_interp_exact_aosp_formula() {
        // f = 0 -> x0
        assert_eq!(interp(100, 500, 0), 100);
        // f = 0.5 -> midpoint
        assert_eq!(interp(100, 500, PHASE_HALF), 300);
        assert_eq!(interp(-1000, 1000, PHASE_HALF), 0);
        // f = max (32767 / 32768)
        assert_eq!(interp(0, 32768, K_PHASE_MASK), 32767);
        // Extreme i16 swings must not overflow
        assert_eq!(interp(i16::MIN as i32, i16::MAX as i32, 0), -32768);
        assert_eq!(interp(i16::MIN as i32, i16::MAX as i32, PHASE_HALF), -1);
        assert_eq!(
            interp(i16::MIN as i32, i16::MAX as i32, K_PHASE_MASK),
            32765
        );
        assert_eq!(
            interp(i16::MAX as i32, i16::MIN as i32, K_PHASE_MASK),
            -32767
        );
        // Negative delta rounds toward -inf via arithmetic shift (matching C++ >> 15)
        assert_eq!(interp(10, 9, PHASE_HALF), 9);
    }

    #[test]
    fn test_phase_and_volume_helpers() {
        assert_eq!(phase_increment(48_000, 48_000), PHASE_ONE);
        assert_eq!(phase_increment(24_000, 48_000), PHASE_HALF);
        assert_eq!(phase_increment(96_000, 48_000), PHASE_TWO);
        assert_eq!(phase_increment(0, 48_000), 0);
        assert_eq!(phase_increment(48_000, 0), 0);

        assert_eq!(clamp_float_vol(-0.5), 0.0);
        assert_eq!(clamp_float_vol(f32::NAN), 0.0);
        assert_eq!(clamp_float_vol(0.5), 0.5);
        assert_eq!(clamp_float_vol(2.5), 1.0);
        assert_eq!(volume_u4_12_from_float(1.0), UNITY_GAIN_U4_12);
        assert_eq!(volume_u4_12_from_float(0.5), 2048);
        assert_eq!(volume_u4_12_from_float(-1.0), 0);

        assert_eq!(in_frames_required(100, 44_100, 48_000), 92);
        assert_eq!(in_frames_required(100, 48_000, 48_000), 100);
        assert_eq!(in_frames_required(100, 96_000, 48_000), 200);
    }

    #[test]
    fn test_mono16_ratio_1_0x_and_accumulate() {
        let mut st = ApLinearState { x0_l: 10, x0_r: 0 };
        let inp: [i16; 4] = [20, 30, 40, 50];
        let mut out: [i32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut phase: u32 = 0;
        let mut consumed: usize = 0;

        let produced = unsafe {
            ap_rs_linear_resample_mono16(
                &mut st,
                out.as_mut_ptr(),
                4,
                inp.as_ptr(),
                inp.len(),
                &mut phase,
                PHASE_ONE,
                2,
                3,
                &mut consumed,
            )
        };

        assert_eq!(produced, 4);
        assert_eq!(consumed, 4);
        assert_eq!(phase, 0);
        // At phase=0, interp(x0, x1, 0) == x0: outputs are [10, 20, 30, 40]
        assert_eq!(
            out,
            [
                1 + 2 * 10,
                2 + 3 * 10,
                3 + 2 * 20,
                4 + 3 * 20,
                5 + 2 * 30,
                6 + 3 * 30,
                7 + 2 * 40,
                8 + 3 * 40,
            ]
        );
        // Saved x0_l is last input sample (50) for next chunk
        assert_eq!(st.x0_l, 50);
    }

    #[test]
    fn test_mono16_ratio_0_5x_upsample() {
        let mut st = ApLinearState { x0_l: 0, x0_r: 0 };
        let inp: [i16; 3] = [100, 200, 300];
        let mut out = [0i32; 12]; // 6 stereo frames
        let mut phase: u32 = 0;
        let mut consumed: usize = 0;

        let produced = unsafe {
            ap_rs_linear_resample_mono16(
                &mut st,
                out.as_mut_ptr(),
                6,
                inp.as_ptr(),
                inp.len(),
                &mut phase,
                PHASE_HALF,
                1,
                1,
                &mut consumed,
            )
        };

        // Sequence of (in_idx, phase):
        // (0, 0.0)->0, (0, 0.5)->50, (1, 0.0)->100, (1, 0.5)->150, (2, 0.0)->200, (2, 0.5)->250
        assert_eq!(produced, 6);
        assert_eq!(consumed, 3);
        assert_eq!(phase, 0);
        assert_eq!(
            out,
            [0, 0, 50, 50, 100, 100, 150, 150, 200, 200, 250, 250]
        );
        assert_eq!(st.x0_l, 300);
    }

    #[test]
    fn test_mono16_ratio_2_0x_downsample() {
        let mut st = ApLinearState { x0_l: 10, x0_r: 0 };
        let inp: [i16; 6] = [20, 30, 40, 50, 60, 70];
        let mut out = [0i32; 8]; // 4 frames capacity, only 3 available
        let mut phase: u32 = 0;
        let mut consumed: usize = 0;

        let produced = unsafe {
            ap_rs_linear_resample_mono16(
                &mut st,
                out.as_mut_ptr(),
                4,
                inp.as_ptr(),
                inp.len(),
                &mut phase,
                PHASE_TWO,
                1,
                2,
                &mut consumed,
            )
        };

        // in_idx=0 -> interp(10, 20, 0)=10 -> in_idx=2
        // in_idx=2 -> interp(30, 40, 0)=30 -> in_idx=4
        // in_idx=4 -> interp(50, 60, 0)=50 -> in_idx=6 (exhausted)
        assert_eq!(produced, 3);
        assert_eq!(consumed, 6);
        assert_eq!(phase, 0);
        assert_eq!(out, [10, 20, 30, 60, 50, 100, 0, 0]);
        assert_eq!(st.x0_l, 70);
    }

    #[test]
    fn test_stereo16_ratios_0_5x_1_0x_2_0x() {
        // 0.5x upsampling on stereo
        {
            let mut st = ApLinearState { x0_l: 0, x0_r: 1000 };
            let inp: [i16; 4] = [100, 800, 200, 600]; // 2 stereo frames
            let mut out = [0i32; 8]; // 4 stereo frames
            let mut phase: u32 = 0;
            let mut consumed: usize = 0;

            let produced = unsafe {
                ap_rs_linear_resample_stereo16(
                    &mut st,
                    out.as_mut_ptr(),
                    4,
                    inp.as_ptr(),
                    2,
                    &mut phase,
                    PHASE_HALF,
                    1,
                    1,
                    &mut consumed,
                )
            };

            assert_eq!(produced, 4);
            assert_eq!(consumed, 2);
            assert_eq!(phase, 0);
            assert_eq!(out, [0, 1000, 50, 900, 100, 800, 150, 700]);
            assert_eq!(st, ApLinearState { x0_l: 200, x0_r: 600 });
        }

        // 1.0x unity rate with half-sample initial phase offset
        {
            let mut st = ApLinearState { x0_l: 100, x0_r: -100 };
            let inp: [i16; 6] = [200, -200, 400, -400, 600, -600]; // 3 stereo frames
            let mut out = [0i32; 6];
            let mut phase: u32 = PHASE_HALF;
            let mut consumed: usize = 0;

            let produced = unsafe {
                ap_rs_linear_resample_stereo16(
                    &mut st,
                    out.as_mut_ptr(),
                    3,
                    inp.as_ptr(),
                    3,
                    &mut phase,
                    PHASE_ONE,
                    2,
                    3,
                    &mut consumed,
                )
            };

            assert_eq!(produced, 3);
            assert_eq!(consumed, 3);
            assert_eq!(phase, PHASE_HALF);
            // Midpoints: (150, -150), (300, -300), (500, -500)
            assert_eq!(out, [300, -450, 600, -900, 1000, -1500]);
            assert_eq!(st, ApLinearState { x0_l: 600, x0_r: -600 });
        }

        // 2.0x downsampling with overshoot (odd input frames = 5 -> consumed = 6)
        {
            let mut st = ApLinearState { x0_l: 0, x0_r: 0 };
            let inp: [i16; 10] = [10, -10, 20, -20, 30, -30, 40, -40, 50, -50]; // 5 frames
            let mut out = [0i32; 8];
            let mut phase: u32 = 0;
            let mut consumed: usize = 0;

            let produced = unsafe {
                ap_rs_linear_resample_stereo16(
                    &mut st,
                    out.as_mut_ptr(),
                    4,
                    inp.as_ptr(),
                    5,
                    &mut phase,
                    PHASE_TWO,
                    1,
                    1,
                    &mut consumed,
                )
            };

            // in_idx: 0 -> (0,0), 2 -> (20,-20), 4 -> (40,-40), next in_idx=6 >= 5
            assert_eq!(produced, 3);
            assert_eq!(consumed, 6);
            assert_eq!(out, [0, 0, 20, -20, 40, -40, 0, 0]);
            assert_eq!(st, ApLinearState { x0_l: 50, x0_r: -50 });
        }
    }

    #[test]
    fn test_chunked_streaming_matches_single_pass() {
        // Non-integer ratio (44.1kHz -> 48kHz) split across multiple chunks must match single pass.
        let inc = phase_increment(44_100, 48_000);
        let inp: [i16; 32] = [
            0, 1000, 2000, 3500, 5000, 6200, 7100, 7800, 8000, 7500, 6500, 5000, 3000, 1000,
            -1000, -3000, -5000, -6800, -7900, -8000, -7200, -5800, -4000, -2000, 0, 1500, 3000,
            4200, 5100, 5800, 6000, 5500,
        ];

        // Single pass
        let mut st_full = ApLinearState::new();
        let mut out_full = [0i32; 64]; // 32 output frames
        let mut phase_full: u32 = 0;
        let mut consumed_full: usize = 0;
        let prod_full = unsafe {
            ap_rs_linear_resample_mono16(
                &mut st_full,
                out_full.as_mut_ptr(),
                32,
                inp.as_ptr(),
                inp.len(),
                &mut phase_full,
                inc,
                UNITY_GAIN_U4_12,
                UNITY_GAIN_U4_12,
                &mut consumed_full,
            )
        };

        // Chunked pass (small output chunks of 5 frames at a time)
        let mut st_chunk = ApLinearState::new();
        let mut out_chunk = [0i32; 64];
        let mut phase_chunk: u32 = 0;
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        while out_pos < prod_full && in_pos < inp.len() {
            let want = (prod_full - out_pos).min(5);
            let mut c = 0usize;
            let p = unsafe {
                ap_rs_linear_resample_mono16(
                    &mut st_chunk,
                    out_chunk.as_mut_ptr().add(out_pos * 2),
                    want,
                    inp.as_ptr().add(in_pos),
                    inp.len() - in_pos,
                    &mut phase_chunk,
                    inc,
                    UNITY_GAIN_U4_12,
                    UNITY_GAIN_U4_12,
                    &mut c,
                )
            };
            assert!(p > 0);
            out_pos += p;
            in_pos += c;
        }

        assert_eq!(out_pos, prod_full);
        assert_eq!(in_pos, consumed_full);
        assert_eq!(phase_chunk, phase_full);
        assert_eq!(st_chunk, st_full);
        assert_eq!(out_chunk[..prod_full * 2], out_full[..prod_full * 2]);
    }

    #[test]
    fn test_boundary_and_null_safety() {
        let mut st = ApLinearState { x0_l: 42, x0_r: -42 };
        let inp: [i16; 2] = [100, -100];
        let mut out = [0i32; 4];
        let mut phase: u32 = 0;
        let mut consumed: usize = 99;

        // Zero out_frames
        let p = unsafe {
            ap_rs_linear_resample_mono16(
                &mut st,
                out.as_mut_ptr(),
                0,
                inp.as_ptr(),
                2,
                &mut phase,
                PHASE_ONE,
                1,
                1,
                &mut consumed,
            )
        };
        assert_eq!(p, 0);
        assert_eq!(consumed, 0);
        assert_eq!(st.x0_l, 42);

        // Zero in_frames
        consumed = 99;
        let p = unsafe {
            ap_rs_linear_resample_stereo16(
                &mut st,
                out.as_mut_ptr(),
                2,
                inp.as_ptr(),
                0,
                &mut phase,
                PHASE_ONE,
                1,
                1,
                &mut consumed,
            )
        };
        assert_eq!(p, 0);
        assert_eq!(consumed, 0);
        assert_eq!(st.x0_r, -42);

        // Null state / phase / out / inp
        consumed = 99;
        let p = unsafe {
            ap_rs_linear_resample_mono16(
                core::ptr::null_mut(),
                out.as_mut_ptr(),
                2,
                inp.as_ptr(),
                2,
                &mut phase,
                PHASE_ONE,
                1,
                1,
                &mut consumed,
            )
        };
        assert_eq!(p, 0);
        assert_eq!(consumed, 0);

        // Zero phase_inc must terminate at out_frames without consuming input or mutating state
        let mut out_zero_inc = [0i32; 6];
        let p = unsafe {
            ap_rs_linear_resample_mono16(
                &mut st,
                out_zero_inc.as_mut_ptr(),
                3,
                inp.as_ptr(),
                1,
                &mut phase,
                0,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(p, 3);
        assert_eq!(out_zero_inc, [42, 42, 42, 42, 42, 42]);
        assert_eq!(st.x0_l, 42);
    }
}
