// Copyright (C) 2026 The Yasvara OS Project
// Based on Android Open Source Project AudioResamplerCubic (Copyright (C) 2007 AOSP)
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

//! Catmull-Rom cubic audio resampler (`AudioResamplerCubic`) in Rust.
//!
//! Preserves exact AOSP fixed-point arithmetic:
//! - 30-bit fractional phase (`NUM_PHASE_BITS = 30`, `PHASE_MASK = 0x3FFF_FFFF`)
//! - 14-bit interpolation multiply (`NUM_INTERP_BITS = 14`, `PRE_INTERP_SHIFT = 16`)
//! - 4-point Catmull-Rom spline coefficients `(a, b, c)` over `(y0, y1, y2, y3)`
//! - Accumulating `i16` -> stereo-interleaved `i32` (Q4.27) mono and stereo loops

/// Number of bits for the fractional phase accumulator (matches `AudioResampler::kNumPhaseBits`).
pub const NUM_PHASE_BITS: u32 = 30;

/// Bitmask for the fractional phase (matches `AudioResampler::kPhaseMask`).
pub const PHASE_MASK: u32 = (1u32 << NUM_PHASE_BITS) - 1;

/// Number of bits used in the interpolation multiply to avoid 32-bit overflow
/// (matches `AudioResamplerCubic::kNumInterpBits`).
pub const NUM_INTERP_BITS: u32 = 14;

/// Right-shift applied to the 30-bit phase fraction before cubic evaluation
/// (matches `AudioResamplerCubic::kPreInterpShift`).
pub const PRE_INTERP_SHIFT: u32 = NUM_PHASE_BITS - NUM_INTERP_BITS;

/// Per-channel Catmull-Rom cubic interpolation state (C ABI compatible).
///
/// Field layout mirrors `AudioResamplerCubic::state` in `AudioResamplerCubic.h`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ApCubicChannelState {
    pub a: i32,
    pub b: i32,
    pub c: i32,
    pub y0: i32,
    pub y1: i32,
    pub y2: i32,
    pub y3: i32,
}

/// Rust-idiomatic alias matching AOSP's `AudioResamplerCubic::state`.
pub type State = ApCubicChannelState;

impl ApCubicChannelState {
    /// Creates a zero-initialized channel state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            a: 0,
            b: 0,
            c: 0,
            y0: 0,
            y1: 0,
            y2: 0,
            y3: 0,
        }
    }

    /// Resets all polynomial coefficients and sample history to zero
    /// (matches `AudioResamplerCubic::init`).
    #[inline]
    pub fn init(&mut self) {
        *self = Self::new();
    }

    /// Shifts a new `i16` sample into the 4-tap window and recomputes
    /// the Catmull-Rom cubic coefficients `(a, b, c)` using exact AOSP
    /// fixed-point arithmetic (matches `AudioResamplerCubic::advance`).
    #[inline(always)]
    pub fn advance(&mut self, inp: i16) {
        self.y0 = self.y1;
        self.y1 = self.y2;
        self.y2 = self.y3;
        self.y3 = inp as i32;
        self.a = (3i32
            .wrapping_mul(self.y1.wrapping_sub(self.y2))
            .wrapping_sub(self.y0)
            .wrapping_add(self.y3))
            >> 1;
        self.b = (self.y2.wrapping_shl(1))
            .wrapping_add(self.y0)
            .wrapping_sub((5i32.wrapping_mul(self.y1).wrapping_add(self.y3)) >> 1);
        self.c = self.y2.wrapping_sub(self.y0) >> 1;
    }

    /// Evaluates the Catmull-Rom cubic polynomial at Q14 fractional offset `x`
    /// (`0 <= x < 16384`) using Horner's form with 14-bit arithmetic right shifts
    /// (matches `AudioResamplerCubic::interp`).
    #[inline(always)]
    pub fn interp(&self, x: i32) -> i32 {
        let t0 = (self.a.wrapping_mul(x) >> NUM_INTERP_BITS).wrapping_add(self.b);
        let t1 = (t0.wrapping_mul(x) >> NUM_INTERP_BITS).wrapping_add(self.c);
        let t2 = t1.wrapping_mul(x) >> NUM_INTERP_BITS;
        t2.wrapping_add(self.y1)
    }
}

/// Resamples mono `i16` input into stereo-interleaved `i32` output (accumulating `+=`).
///
/// Returns `(produced_out_frames, consumed_in_frames)`.
///
/// Any unconsumed integer phase carry when `inp` is exhausted is preserved in the
/// upper bits (`phase >> NUM_PHASE_BITS`) of `*phase_in_out` so chunked calls across
/// buffer boundaries remain bit-exact with a single contiguous buffer.
pub fn resample_mono16(
    st: &mut State,
    out: &mut [i32],
    out_frames: usize,
    inp: &[i16],
    phase_in_out: &mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
) -> (usize, usize) {
    let max_out_frames = out_frames.min(out.len() / 2);
    if max_out_frames == 0 {
        return (0, 0);
    }

    let in_frames = inp.len();
    let mut in_idx: usize = 0;
    let mut frames_out: usize = 0;
    let mut phase: u32 = *phase_in_out;

    // Drain any pending sample advances carried over from a previous buffer boundary.
    let mut pending = (phase >> NUM_PHASE_BITS) as usize;
    phase &= PHASE_MASK;
    while pending > 0 {
        if in_idx >= in_frames {
            *phase_in_out = ((pending.min(3) as u32) << NUM_PHASE_BITS) | phase;
            return (0, in_idx);
        }
        st.advance(inp[in_idx]);
        in_idx += 1;
        pending -= 1;
    }

    while frames_out < max_out_frames {
        let x = (phase >> PRE_INTERP_SHIFT) as i32;
        let sample = st.interp(x);
        let out_base = frames_out * 2;
        out[out_base] = out[out_base].wrapping_add(vol_l.wrapping_mul(sample));
        out[out_base + 1] = out[out_base + 1].wrapping_add(vol_r.wrapping_mul(sample));
        frames_out += 1;

        let next_phase = (phase as u64).wrapping_add(phase_inc as u64);
        let mut index_inc = (next_phase >> NUM_PHASE_BITS) as usize;
        phase = (next_phase as u32) & PHASE_MASK;

        while index_inc > 0 {
            if in_idx >= in_frames {
                *phase_in_out = ((index_inc.min(3) as u32) << NUM_PHASE_BITS) | phase;
                return (frames_out, in_idx);
            }
            st.advance(inp[in_idx]);
            in_idx += 1;
            index_inc -= 1;
        }
    }

    *phase_in_out = phase;
    (frames_out, in_idx)
}

/// Resamples stereo-interleaved `i16` input into stereo-interleaved `i32` output
/// (accumulating `+=`).
///
/// Returns `(produced_out_frames, consumed_in_frames)`.
///
/// Any unconsumed integer phase carry when `inp` is exhausted is preserved in the
/// upper bits (`phase >> NUM_PHASE_BITS`) of `*phase_in_out` so chunked calls across
/// buffer boundaries remain bit-exact with a single contiguous buffer.
pub fn resample_stereo16(
    st_l: &mut State,
    st_r: &mut State,
    out: &mut [i32],
    out_frames: usize,
    inp: &[i16],
    phase_in_out: &mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
) -> (usize, usize) {
    let max_out_frames = out_frames.min(out.len() / 2);
    if max_out_frames == 0 {
        return (0, 0);
    }

    let in_frames = inp.len() / 2;
    let mut in_idx: usize = 0;
    let mut frames_out: usize = 0;
    let mut phase: u32 = *phase_in_out;

    // Drain any pending sample advances carried over from a previous buffer boundary.
    let mut pending = (phase >> NUM_PHASE_BITS) as usize;
    phase &= PHASE_MASK;
    while pending > 0 {
        if in_idx >= in_frames {
            *phase_in_out = ((pending.min(3) as u32) << NUM_PHASE_BITS) | phase;
            return (0, in_idx);
        }
        let in_base = in_idx * 2;
        st_l.advance(inp[in_base]);
        st_r.advance(inp[in_base + 1]);
        in_idx += 1;
        pending -= 1;
    }

    while frames_out < max_out_frames {
        let x = (phase >> PRE_INTERP_SHIFT) as i32;
        let out_base = frames_out * 2;
        out[out_base] = out[out_base].wrapping_add(vol_l.wrapping_mul(st_l.interp(x)));
        out[out_base + 1] = out[out_base + 1].wrapping_add(vol_r.wrapping_mul(st_r.interp(x)));
        frames_out += 1;

        let next_phase = (phase as u64).wrapping_add(phase_inc as u64);
        let mut index_inc = (next_phase >> NUM_PHASE_BITS) as usize;
        phase = (next_phase as u32) & PHASE_MASK;

        while index_inc > 0 {
            if in_idx >= in_frames {
                *phase_in_out = ((index_inc.min(3) as u32) << NUM_PHASE_BITS) | phase;
                return (frames_out, in_idx);
            }
            let in_base = in_idx * 2;
            st_l.advance(inp[in_base]);
            st_r.advance(inp[in_base + 1]);
            in_idx += 1;
            index_inc -= 1;
        }
    }

    *phase_in_out = phase;
    (frames_out, in_idx)
}

/// Initializes an [`ApCubicChannelState`] to zero.
///
/// # Safety
/// `st` must be either null (no-op) or a valid, writable pointer to `ApCubicChannelState`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_cubic_init_state(st: *mut ApCubicChannelState) {
    if !st.is_null() {
        (*st).init();
    }
}

/// C FFI entry point for mono `i16` -> stereo-interleaved `i32` cubic resampling.
///
/// Accumulates into `out` (`out_frames * 2` `i32` samples), updates `*phase_in_out`
/// and `*consumed_in`, and returns the number of output frames written.
///
/// # Safety
/// - `st` and `phase_in_out` must be valid, non-null pointers.
/// - `out` must point to at least `out_frames * 2` writable `i32` elements.
/// - `inp` must point to at least `in_frames` readable `i16` elements when `in_frames > 0`.
/// - `consumed_in`, if non-null, must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_cubic_resample_mono16(
    st: *mut ApCubicChannelState,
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
    if !consumed_in.is_null() {
        *consumed_in = 0;
    }
    if st.is_null() || out.is_null() || phase_in_out.is_null() || out_frames == 0 {
        return 0;
    }
    if in_frames > 0 && inp.is_null() {
        return 0;
    }
    let Some(out_samples) = out_frames.checked_mul(2) else {
        return 0;
    };

    let out_slice = core::slice::from_raw_parts_mut(out, out_samples);
    let in_slice = if in_frames == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(inp, in_frames)
    };

    let (produced, consumed) = resample_mono16(
        &mut *st,
        out_slice,
        out_frames,
        in_slice,
        &mut *phase_in_out,
        phase_inc,
        vol_l,
        vol_r,
    );
    if !consumed_in.is_null() {
        *consumed_in = consumed;
    }
    produced
}

/// C FFI entry point for stereo-interleaved `i16` -> stereo-interleaved `i32` cubic resampling.
///
/// Accumulates into `out` (`out_frames * 2` `i32` samples), updates `*phase_in_out`
/// and `*consumed_in`, and returns the number of output frames written.
///
/// # Safety
/// - `st_l`, `st_r`, and `phase_in_out` must be valid, non-null pointers.
/// - `out` must point to at least `out_frames * 2` writable `i32` elements.
/// - `inp` must point to at least `in_frames * 2` readable `i16` elements when `in_frames > 0`.
/// - `consumed_in`, if non-null, must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_cubic_resample_stereo16(
    st_l: *mut ApCubicChannelState,
    st_r: *mut ApCubicChannelState,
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
    if !consumed_in.is_null() {
        *consumed_in = 0;
    }
    if st_l.is_null() || st_r.is_null() || out.is_null() || phase_in_out.is_null() || out_frames == 0
    {
        return 0;
    }
    if in_frames > 0 && inp.is_null() {
        return 0;
    }
    let Some(out_samples) = out_frames.checked_mul(2) else {
        return 0;
    };
    let Some(in_samples) = in_frames.checked_mul(2) else {
        return 0;
    };

    let out_slice = core::slice::from_raw_parts_mut(out, out_samples);
    let in_slice = if in_frames == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(inp, in_samples)
    };

    let (produced, consumed) = resample_stereo16(
        &mut *st_l,
        &mut *st_r,
        out_slice,
        out_frames,
        in_slice,
        &mut *phase_in_out,
        phase_inc,
        vol_l,
        vol_r,
    );
    if !consumed_in.is_null() {
        *consumed_in = consumed;
    }
    produced
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference AOSP Catmull-Rom fixed-point `interp` formula from `AudioResamplerCubic.h`.
    fn ref_aosp_interp(p: &State, x: i32) -> i32 {
        (((((p.a * x >> 14) + p.b) * x >> 14) + p.c) * x >> 14) + p.y1
    }

    #[test]
    fn test_init_state() {
        let mut st = ApCubicChannelState {
            a: 1,
            b: 2,
            c: 3,
            y0: 4,
            y1: 5,
            y2: 6,
            y3: 7,
        };
        unsafe {
            ap_rs_cubic_init_state(&mut st);
        }
        assert_eq!(st, ApCubicChannelState::new());
    }

    #[test]
    fn test_exact_cubic_polynomial_interpolation() {
        // Test exact AOSP Catmull-Rom polynomial coefficients and Horner evaluation
        // on a cubic sequence: f(t) = 8*t^3 - 12*t^2 + 6*t + 100
        // Samples at t = -1, 0, 1, 2:
        //   y0 = f(-1) = -8 - 12 - 6 + 100 = 74
        //   y1 = f(0)  = 100
        //   y2 = f(1)  = 8 - 12 + 6 + 100 = 102
        //   y3 = f(2)  = 64 - 48 + 12 + 100 = 128
        let mut st = State::new();
        for &s in &[74i16, 100, 102, 128] {
            st.advance(s);
        }

        // Exact Catmull-Rom coefficients:
        // a = (3*(100 - 102) - 74 + 128) >> 1 = (-6 - 74 + 128) >> 1 = 48 >> 1 = 24
        // b = (102 << 1) + 74 - ((5*100 + 128) >> 1) = 204 + 74 - 314 = -36
        // c = (102 - 74) >> 1 = 14
        assert_eq!(st.y0, 74);
        assert_eq!(st.y1, 100);
        assert_eq!(st.y2, 102);
        assert_eq!(st.y3, 128);
        assert_eq!(st.a, 24);
        assert_eq!(st.b, -36);
        assert_eq!(st.c, 14);

        // Verify exact match with AOSP formula and floating-point Catmull-Rom at key fractions
        for &x in &[0i32, 2048, 4096, 8192, 12288, 14336, 16383] {
            let got = st.interp(x);
            let expected_aosp = ref_aosp_interp(&st, x);
            assert_eq!(got, expected_aosp, "mismatch at x={x}");

            let t = x as f64 / 16384.0;
            let ideal = (st.a as f64) * t * t * t
                + (st.b as f64) * t * t
                + (st.c as f64) * t
                + (st.y1 as f64);
            assert!(
                (got as f64 - ideal).abs() <= 2.0,
                "fixed-point {got} diverged from ideal {ideal} at x={x}"
            );
        }

        // Endpoint check: at x = 0, interp == y1
        assert_eq!(st.interp(0), 100);

        // Linear ramp check: a == 0, b == 0, c == step
        let mut ramp = State::new();
        for &s in &[-1000i16, 0, 1000, 2000] {
            ramp.advance(s);
        }
        assert_eq!(ramp.a, 0);
        assert_eq!(ramp.b, 0);
        assert_eq!(ramp.c, 1000);
        assert_eq!(ramp.interp(0), 0);
        assert_eq!(ramp.interp(8192), 500);
        assert_eq!(ramp.interp(12288), 750);
    }

    #[test]
    fn test_dc_invariance() {
        for &dc in &[0i16, 1, -1, 1024, -4096, 16384, 32767, -32768] {
            let mut st = State::new();
            for _ in 0..4 {
                st.advance(dc);
            }
            assert_eq!(st.a, 0, "a != 0 for DC={dc}");
            assert_eq!(st.b, 0, "b != 0 for DC={dc}");
            assert_eq!(st.c, 0, "c != 0 for DC={dc}");

            for step in 0..=16 {
                let x = if step == 16 { 16383 } else { step * 1024 };
                assert_eq!(st.interp(x), dc as i32, "DC={dc} not preserved at x={x}");
            }
        }

        // Verify full mono resample loop preserves DC across arbitrary fractional phase_inc
        let dc: i16 = 5432;
        let mut st = State::new();
        for _ in 0..4 {
            st.advance(dc);
        }
        let inp = [dc; 64];
        let mut out = [100i32; 32 * 2]; // non-zero initial buffer to verify accumulation
        let mut phase: u32 = 0x1234_5678 & PHASE_MASK;
        // 44.1 kHz -> 48 kHz phase increment
        let phase_inc: u32 = ((44100u64 << NUM_PHASE_BITS) / 48000u64) as u32;
        let vol_l = 4096;
        let vol_r = 2048;
        let mut consumed: usize = 0;

        let produced = unsafe {
            ap_rs_cubic_resample_mono16(
                &mut st,
                out.as_mut_ptr(),
                32,
                inp.as_ptr(),
                inp.len(),
                &mut phase,
                phase_inc,
                vol_l,
                vol_r,
                &mut consumed,
            )
        };

        assert_eq!(produced, 32);
        assert!(consumed > 0 && consumed <= inp.len());
        for i in 0..32 {
            assert_eq!(out[i * 2], 100 + vol_l * (dc as i32));
            assert_eq!(out[i * 2 + 1], 100 + vol_r * (dc as i32));
        }
    }

    #[test]
    fn test_phase_wraparound_and_chunked_stereo_equivalence() {
        // Build a varied stereo waveform (24 frames)
        let mut stereo_in = [0i16; 24 * 2];
        for i in 0..24 {
            let t = i as i32;
            stereo_in[i * 2] = ((t * t * 17 - t * 130 + 500) % 20000) as i16;
            stereo_in[i * 2 + 1] = ((-t * t * 11 + t * 210 - 300) % 20000) as i16;
        }

        // Test upsampling, unity, and >2x downsampling phase wraparound
        let phase_increments: [u32; 3] = [
            ((44100u64 << NUM_PHASE_BITS) / 48000u64) as u32, // ~0.91875x (upsample)
            1u32 << NUM_PHASE_BITS,                           // 1.0x (unity)
            ((96000u64 << NUM_PHASE_BITS) / 44100u64) as u32, // ~2.1769x (multi-step wrap)
        ];

        for &phase_inc in &phase_increments {
            let out_frames = 12usize;
            let vol_l = 3000;
            let vol_r = 1500;

            // 1. Single contiguous call
            let mut st_l_full = State::new();
            let mut st_r_full = State::new();
            let mut out_full = vec![0i32; out_frames * 2];
            let mut phase_full: u32 = PHASE_MASK - 1024; // starts right near wraparound
            let mut consumed_full: usize = 0;

            let produced_full = unsafe {
                ap_rs_cubic_resample_stereo16(
                    &mut st_l_full,
                    &mut st_r_full,
                    out_full.as_mut_ptr(),
                    out_frames,
                    stereo_in.as_ptr(),
                    24,
                    &mut phase_full,
                    phase_inc,
                    vol_l,
                    vol_r,
                    &mut consumed_full,
                )
            };

            // 2. Chunked calls (5 input frames per chunk)
            let mut st_l_chunk = State::new();
            let mut st_r_chunk = State::new();
            let mut out_chunk = vec![0i32; out_frames * 2];
            let mut phase_chunk: u32 = PHASE_MASK - 1024;
            let mut produced_total = 0usize;
            let mut in_offset = 0usize;

            while produced_total < out_frames && in_offset < 24 {
                let chunk_in_frames = (24 - in_offset).min(5);
                let mut consumed = 0usize;
                let p = unsafe {
                    ap_rs_cubic_resample_stereo16(
                        &mut st_l_chunk,
                        &mut st_r_chunk,
                        out_chunk[produced_total * 2..].as_mut_ptr(),
                        out_frames - produced_total,
                        stereo_in[in_offset * 2..].as_ptr(),
                        chunk_in_frames,
                        &mut phase_chunk,
                        phase_inc,
                        vol_l,
                        vol_r,
                        &mut consumed,
                    )
                };
                produced_total += p;
                in_offset += consumed;
                if p == 0 && consumed == 0 {
                    break;
                }
            }

            assert_eq!(produced_total, produced_full, "phase_inc={phase_inc}");
            assert_eq!(in_offset, consumed_full, "phase_inc={phase_inc}");
            assert_eq!(out_chunk, out_full, "output mismatch for phase_inc={phase_inc}");
            assert_eq!(phase_chunk, phase_full, "phase mismatch for phase_inc={phase_inc}");
            assert_eq!(st_l_chunk, st_l_full);
            assert_eq!(st_r_chunk, st_r_full);
            assert!(
                (phase_full & !PHASE_MASK) == 0 || consumed_full == 24,
                "phase fraction must stay masked within NUM_PHASE_BITS unless input was exhausted mid-advance"
            );
        }
    }

    #[test]
    fn test_ffi_null_and_zero_guards() {
        let mut st = State::new();
        let mut out = [7i32; 4];
        let mut phase = 0u32;
        let mut consumed = 99usize;

        unsafe {
            ap_rs_cubic_init_state(core::ptr::null_mut());
            assert_eq!(
                ap_rs_cubic_resample_mono16(
                    core::ptr::null_mut(),
                    out.as_mut_ptr(),
                    2,
                    core::ptr::null(),
                    0,
                    &mut phase,
                    1 << NUM_PHASE_BITS,
                    1,
                    1,
                    &mut consumed,
                ),
                0
            );
            assert_eq!(consumed, 0);

            assert_eq!(
                ap_rs_cubic_resample_stereo16(
                    &mut st,
                    core::ptr::null_mut(),
                    out.as_mut_ptr(),
                    2,
                    core::ptr::null(),
                    0,
                    &mut phase,
                    1 << NUM_PHASE_BITS,
                    1,
                    1,
                    &mut consumed,
                ),
                0
            );
            assert_eq!(consumed, 0);
        }
        assert_eq!(out, [7, 7, 7, 7]);
    }
}
