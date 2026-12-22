/*
 * Copyright (C) 2026 Yasvara OS
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Kaiser-windowed polyphase FIR filter generator matching AOSP
//! `AudioResamplerFirGen.h` (`firKaiserGen<T>`) and `AudioResamplerDyn.cpp`.
//!
//! Layout:
//! - The overall windowed-sinc prototype is an odd-length symmetric FIR kernel
//!   of `2 * N + 1` taps where `N = num_phases * half_num_coefs`.
//! - Only the non-negative half (`ix = 0..=N`) is stored, striped into
//!   `num_phases + 1` polyphase banks of `half_num_coefs` taps each:
//!   `coefs[phase * half_num_coefs + j]` holds tap `ix = phase + j * num_phases`
//!   for `phase in 0..=num_phases` and `j in 0..half_num_coefs`.
//! - The extra guard bank (`phase == num_phases`) equals `phase == 0` shifted
//!   by one sample (`ix = L, 2L, ..., N`) for linear phase interpolation and
//!   half-length symmetric convolution in `AudioResamplerDyn`.

use core::f64::consts::PI;

/// Error code returned on invalid arguments (matches POSIX `-EINVAL`).
const ERR_INVALID_ARG: i32 = -22;

/// Modified Bessel function of the first kind, order 0: `I_0(x)`.
///
/// Even function (`i0(-x) == i0(x)`). Uses the strictly positive power series
/// for `|x| <= 35.0` (zero catastrophic cancellation, full `f64` precision) and
/// the Abramowitz & Stegun 9.7.1 asymptotic expansion for `|x| > 35.0`.
#[inline]
pub fn i0(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { f64::NAN } else { f64::INFINITY };
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 1.0;
    }
    if ax <= 35.0 {
        let half_x_sq = 0.25 * ax * ax;
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        let mut k = 1.0_f64;
        loop {
            term *= half_x_sq / (k * k);
            sum += term;
            if term <= sum * f64::EPSILON {
                break;
            }
            k += 1.0;
        }
        sum
    } else {
        let inv_8x = 1.0 / (8.0 * ax);
        let mut poly = 1.0_f64;
        let mut term = 1.0_f64;
        for k in 1..=12 {
            let odd = (2 * k - 1) as f64;
            term *= (odd * odd * inv_8x) / (k as f64);
            poly += term;
            if term <= poly * f64::EPSILON {
                break;
            }
        }
        ax.exp() * poly / (2.0 * PI * ax).sqrt()
    }
}

/// Kaiser window shape parameter `beta` from desired stopband attenuation in dB.
///
/// Matches AOSP `computeBeta` (Oppenheim & Schafer eq. 7.75 / Vaidyanathan 3.2.7):
/// - `A > 50`:      `0.1102 * (A - 8.7)`
/// - `21 < A <= 50`: `0.5842 * (A - 21)^0.4 + 0.07886 * (A - 21)`
/// - `A <= 21`:     `0.0`
#[inline]
pub fn kaiser_beta(stop_band_attenuation_db: f64) -> f64 {
    if stop_band_attenuation_db > 50.0 {
        0.1102 * (stop_band_attenuation_db - 8.7)
    } else {
        let offset = stop_band_attenuation_db - 21.0;
        if offset > 0.0 {
            0.5842 * offset.powf(0.4) + 0.07886 * offset
        } else {
            0.0
        }
    }
}

/// Normalized cardinal sine function: `sinc(x) = sin(pi * x) / (pi * x)`,
/// with `sinc(0) = 1.0`.
#[inline]
pub fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let px = PI * x;
    if px.abs() < 1e-8 {
        // 1 - (pi*x)^2 / 6 avoids 0/0 precision loss near zero.
        1.0 - (px * px) / 6.0
    } else {
        px.sin() / px
    }
}

/// Validated parameters for polyphase Kaiser FIR generation.
struct FirParams {
    num_phases: usize,
    half_num_coefs: usize,
    total_coefs: usize,
    half_total_taps: usize,
    stop_band_attenuation_db: f64,
    cut_off_freq: f64,
    gain: f64,
    use_unity_gain: bool,
}

impl FirParams {
    fn validate(
        num_phases: i32,
        half_num_coefs: i32,
        stop_band_attenuation_db: f64,
        cut_off_freq: f64,
        gain: f64,
        use_unity_gain: bool,
    ) -> Result<Self, i32> {
        if num_phases <= 0 || half_num_coefs <= 0 {
            return Err(ERR_INVALID_ARG);
        }
        if !stop_band_attenuation_db.is_finite() || stop_band_attenuation_db < 0.0 {
            return Err(ERR_INVALID_ARG);
        }
        if !cut_off_freq.is_finite() || cut_off_freq <= 0.0 || cut_off_freq > 0.5 {
            return Err(ERR_INVALID_ARG);
        }
        if !gain.is_finite() || gain < 0.0 {
            return Err(ERR_INVALID_ARG);
        }

        let num_phases_u = num_phases as usize;
        let half_num_coefs_u = half_num_coefs as usize;

        let half_total_taps = num_phases_u
            .checked_mul(half_num_coefs_u)
            .ok_or(ERR_INVALID_ARG)?;
        let total_phases = num_phases_u.checked_add(1).ok_or(ERR_INVALID_ARG)?;
        let total_coefs = total_phases
            .checked_mul(half_num_coefs_u)
            .ok_or(ERR_INVALID_ARG)?;

        // Ensure total byte size fits in isize for slice safety.
        if total_coefs > (isize::MAX as usize) / core::mem::size_of::<f32>() {
            return Err(ERR_INVALID_ARG);
        }

        Ok(Self {
            num_phases: num_phases_u,
            half_num_coefs: half_num_coefs_u,
            total_coefs,
            half_total_taps,
            stop_band_attenuation_db,
            cut_off_freq,
            gain,
            use_unity_gain,
        })
    }
}

/// Computes the non-negative half of the Kaiser-windowed sinc prototype
/// (`ix = 0..=N`, where `N = num_phases * half_num_coefs`), scaled by either
/// `gain` directly (matching AOSP `firKaiserGen`) or normalized so the overall
/// polyphase DC gain `H(0) / num_phases` equals `gain` when `use_unity_gain` is
/// `true`.
fn generate_half_prototype(params: &FirParams) -> Result<Vec<f64>, i32> {
    let l = params.num_phases;
    let n = params.half_total_taps;
    let l_f = l as f64;
    let inv_n = 1.0 / (n as f64);

    let beta = kaiser_beta(params.stop_band_attenuation_db);
    let i0_beta = i0(beta);
    if !i0_beta.is_finite() || i0_beta <= 0.0 {
        return Err(ERR_INVALID_ARG);
    }
    let inv_i0_beta = 1.0 / i0_beta;
    let two_fcr = 2.0 * params.cut_off_freq;

    let mut raw = Vec::with_capacity(n + 1);
    for ix in 0..=n {
        let x = ix as f64;
        let ratio = x * inv_n;
        let rad = (1.0 - ratio * ratio).max(0.0);
        let window = i0(beta * rad.sqrt()) * inv_i0_beta;
        let val = two_fcr * sinc((two_fcr * x) / l_f) * window;
        raw.push(val);
    }

    let scale = if params.use_unity_gain {
        // Overall symmetric kernel DC response: H(0) = h[0] + 2 * sum_{ix=1..=N} h[ix].
        // Per-phase DC gain is H(0) / L.
        let side_sum: f64 = raw[1..=n].iter().copied().sum();
        let dc_gain = (raw[0] + 2.0 * side_sum) / l_f;
        if !dc_gain.is_finite() || dc_gain.abs() < 1e-15 {
            return Err(ERR_INVALID_ARG);
        }
        params.gain / dc_gain
    } else {
        params.gain
    };

    for tap in &mut raw {
        *tap *= scale;
    }

    Ok(raw)
}

/// Safe Rust polyphase `f32` Kaiser FIR generator.
///
/// `coefs` must have length at least `(num_phases + 1) * half_num_coefs`.
pub fn fir_gen_f32(
    coefs: &mut [f32],
    num_phases: i32,
    half_num_coefs: i32,
    stop_band_attenuation_db: f64,
    cut_off_freq: f64,
    gain: f64,
    use_unity_gain: bool,
) -> i32 {
    let params = match FirParams::validate(
        num_phases,
        half_num_coefs,
        stop_band_attenuation_db,
        cut_off_freq,
        gain,
        use_unity_gain,
    ) {
        Ok(p) => p,
        Err(e) => return e,
    };

    if coefs.len() < params.total_coefs {
        return ERR_INVALID_ARG;
    }

    let prototype = match generate_half_prototype(&params) {
        Ok(p) => p,
        Err(e) => return e,
    };

    let l = params.num_phases;
    let h = params.half_num_coefs;
    for phase in 0..=l {
        let base = phase * h;
        for j in 0..h {
            let ix = phase + j * l;
            coefs[base + j] = prototype[ix] as f32;
        }
    }

    0
}

/// Rounds a double-precision FIR coefficient to Q15 `i16` with first-order
/// error-feedback noise shaping (`err * 0.2`, matching AOSP `toint`) and
/// strict saturation to `[i16::MIN, i16::MAX]`.
#[inline]
fn quantize_q15_saturated(x: f64, err: &mut f64) -> i16 {
    const Q15_SCALE: f64 = 32768.0; // 1 << 15
    let val = x * Q15_SCALE;
    let ival = (val + 0.5 + *err * 0.2).floor();
    let clamped = ival.clamp(i16::MIN as f64, i16::MAX as f64);
    if clamped == ival {
        *err = val - ival;
    } else {
        // Reset error accumulator on saturation to avoid windup into next tap.
        *err = 0.0;
    }
    clamped as i16
}

/// Safe Rust polyphase `i16` (Q15) Kaiser FIR generator.
///
/// `coefs` must have length at least `(num_phases + 1) * half_num_coefs`.
pub fn fir_gen_i16(
    coefs: &mut [i16],
    num_phases: i32,
    half_num_coefs: i32,
    stop_band_attenuation_db: f64,
    cut_off_freq: f64,
    gain: f64,
    use_unity_gain: bool,
) -> i32 {
    let params = match FirParams::validate(
        num_phases,
        half_num_coefs,
        stop_band_attenuation_db,
        cut_off_freq,
        gain,
        use_unity_gain,
    ) {
        Ok(p) => p,
        Err(e) => return e,
    };

    if coefs.len() < params.total_coefs {
        return ERR_INVALID_ARG;
    }

    let prototype = match generate_half_prototype(&params) {
        Ok(p) => p,
        Err(e) => return e,
    };

    let l = params.num_phases;
    let h = params.half_num_coefs;
    for phase in 0..=l {
        let base = phase * h;
        let mut err = 0.0_f64; // per-polyphase noise shaping state (matches AOSP)
        for j in 0..h {
            let ix = phase + j * l;
            coefs[base + j] = quantize_q15_saturated(prototype[ix], &mut err);
        }
    }

    0
}

/// C-ABI entry point for generating `f32` Kaiser-windowed polyphase FIR
/// coefficients into a caller-allocated buffer of `(num_phases + 1) * half_num_coefs`
/// elements.
///
/// Returns `0` on success, or `-22` (`-EINVAL`) on invalid/null/misaligned inputs.
///
/// # Safety
/// When `coefs` is non-null and properly aligned for `f32`, it must point to
/// writable memory for at least `(num_phases + 1) * half_num_coefs` `f32` elements.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_fir_gen_f32(
    coefs: *mut f32,
    num_phases: i32,
    half_num_coefs: i32,
    stop_band_attenuation_db: f64,
    cut_off_freq: f64,
    gain: f64,
    use_unity_gain: bool,
) -> i32 {
    if coefs.is_null() || (coefs as usize) % core::mem::align_of::<f32>() != 0 {
        return ERR_INVALID_ARG;
    }
    let params = match FirParams::validate(
        num_phases,
        half_num_coefs,
        stop_band_attenuation_db,
        cut_off_freq,
        gain,
        use_unity_gain,
    ) {
        Ok(p) => p,
        Err(e) => return e,
    };

    // SAFETY: `coefs` is non-null, properly aligned for `f32`, `params.total_coefs`
    // is validated to fit within `isize::MAX` bytes, and caller guarantees the
    // buffer has `(num_phases + 1) * half_num_coefs` writable elements.
    let slice = unsafe { core::slice::from_raw_parts_mut(coefs, params.total_coefs) };
    fir_gen_f32(
        slice,
        num_phases,
        half_num_coefs,
        stop_band_attenuation_db,
        cut_off_freq,
        gain,
        use_unity_gain,
    )
}

/// C-ABI entry point for generating `i16` (Q15) Kaiser-windowed polyphase FIR
/// coefficients into a caller-allocated buffer of `(num_phases + 1) * half_num_coefs`
/// elements.
///
/// Returns `0` on success, or `-22` (`-EINVAL`) on invalid/null/misaligned inputs.
///
/// # Safety
/// When `coefs` is non-null and properly aligned for `i16`, it must point to
/// writable memory for at least `(num_phases + 1) * half_num_coefs` `i16` elements.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_fir_gen_i16(
    coefs: *mut i16,
    num_phases: i32,
    half_num_coefs: i32,
    stop_band_attenuation_db: f64,
    cut_off_freq: f64,
    gain: f64,
    use_unity_gain: bool,
) -> i32 {
    if coefs.is_null() || (coefs as usize) % core::mem::align_of::<i16>() != 0 {
        return ERR_INVALID_ARG;
    }
    let params = match FirParams::validate(
        num_phases,
        half_num_coefs,
        stop_band_attenuation_db,
        cut_off_freq,
        gain,
        use_unity_gain,
    ) {
        Ok(p) => p,
        Err(e) => return e,
    };

    // SAFETY: `coefs` is non-null, properly aligned for `i16`, `params.total_coefs`
    // is validated to fit within `isize::MAX` bytes, and caller guarantees the
    // buffer has `(num_phases + 1) * half_num_coefs` writable elements.
    let slice = unsafe { core::slice::from_raw_parts_mut(coefs, params.total_coefs) };
    fir_gen_i16(
        slice,
        num_phases,
        half_num_coefs,
        stop_band_attenuation_db,
        cut_off_freq,
        gain,
        use_unity_gain,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct DTFT magnitude evaluator matching AOSP `firTransfer<T>` (scaled by
    /// `1 / L` for floating-point or `1 / (L * 32768)` for Q15).
    fn polyphase_transfer_f32(coefs: &[f32], num_phases: usize, half_num_coefs: usize, f: f64) -> f64 {
        let w = 2.0 * PI * f;
        let mut accum = (coefs[0] as f64) * 0.5;
        for phase in 1..=num_phases {
            let base = phase * half_num_coefs;
            for j in 0..half_num_coefs {
                let ix = phase + j * num_phases;
                accum += (ix as f64 * w).cos() * (coefs[base + j] as f64);
            }
        }
        (accum * 2.0) / (num_phases as f64)
    }

    fn polyphase_transfer_i16(coefs: &[i16], num_phases: usize, half_num_coefs: usize, f: f64) -> f64 {
        let w = 2.0 * PI * f;
        let mut accum = (coefs[0] as f64) * 0.5;
        for phase in 1..=num_phases {
            let base = phase * half_num_coefs;
            for j in 0..half_num_coefs {
                let ix = phase + j * num_phases;
                accum += (ix as f64 * w).cos() * (coefs[base + j] as f64);
            }
        }
        (accum * 2.0) / ((num_phases as f64) * 32768.0)
    }

    fn fir_kaiser_tbw(half_num_coefs: usize, stop_band_atten_db: f64) -> f64 {
        (stop_band_atten_db - 7.95) / ((2.0 * 14.36) * (half_num_coefs as f64))
    }

    #[test]
    fn test_bessel_i0_accuracy_and_symmetry() {
        assert_eq!(i0(0.0), 1.0);
        // Reference values from Abramowitz & Stegun / mpmath.
        assert!((i0(1.0) - 1.2660658777520084e0).abs() < 1e-13);
        assert!((i0(3.75) - 9.1189458608445673e0).abs() < 1e-12);
        assert!((i0(10.0) - 2.8157166284662544e3).abs() < 1e-9);
        assert!((i0(15.0) - 3.3964937329791387e5).abs() < 1e-7);
        assert!((i0(35.0) - 1.0733881849451406e14).abs() / 1.0733881849451406e14 < 1e-12);
        assert!((i0(40.0) - 1.4894774793419900e16).abs() / 1.4894774793419900e16 < 1e-11);
        // Even symmetry.
        assert_eq!(i0(-5.25), i0(5.25));
        assert_eq!(i0(-40.0), i0(40.0));
    }

    #[test]
    fn test_kaiser_beta_and_sinc() {
        assert_eq!(kaiser_beta(0.0), 0.0);
        assert_eq!(kaiser_beta(21.0), 0.0);
        assert!((kaiser_beta(40.0) - (0.5842 * 19.0_f64.powf(0.4) + 0.07886 * 19.0)).abs() < 1e-12);
        assert!((kaiser_beta(50.0) - (0.5842 * 29.0_f64.powf(0.4) + 0.07886 * 29.0)).abs() < 1e-12);
        assert!((kaiser_beta(90.0) - 0.1102 * (90.0 - 8.7)).abs() < 1e-12);

        assert_eq!(sinc(0.0), 1.0);
        assert!((sinc(1e-12) - 1.0).abs() < 1e-15);
        assert!(sinc(1.0).abs() < 1e-15);
        assert!(sinc(-2.0).abs() < 1e-15);
        assert!((sinc(0.5) - (2.0 / PI)).abs() < 1e-15);
        assert_eq!(sinc(-0.37), sinc(0.37));
    }

    #[test]
    fn test_dc_unity_gain_f32_and_i16() {
        let num_phases = 32;
        let half_num_coefs = 16;
        let len = (num_phases + 1) * half_num_coefs;

        let mut coefs_f32 = vec![0.0_f32; len];
        let rc = ap_rs_fir_gen_f32(
            coefs_f32.as_mut_ptr(),
            num_phases as i32,
            half_num_coefs as i32,
            90.0,
            0.42,
            1.0,
            true,
        );
        assert_eq!(rc, 0);

        let dc_f32 = polyphase_transfer_f32(&coefs_f32, num_phases, half_num_coefs, 0.0);
        assert!(
            (dc_f32 - 1.0).abs() < 1e-6,
            "f32 overall DC gain expected 1.0, got {dc_f32}"
        );

        // Each individual polyphase pair (phase p + complementary phase L - p)
        // represents a full symmetric filter bank and should also sum near 1.0.
        for p in 0..=num_phases {
            let comp = num_phases - p;
            let sum_p: f64 = coefs_f32[p * half_num_coefs..(p + 1) * half_num_coefs]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let sum_c: f64 = coefs_f32[comp * half_num_coefs..(comp + 1) * half_num_coefs]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let phase_dc = sum_p + sum_c;
            assert!(
                (phase_dc - 1.0).abs() < 2e-4,
                "f32 phase {p} DC sum expected ~1.0, got {phase_dc}"
            );
        }

        let mut coefs_i16 = vec![0_i16; len];
        let rc = ap_rs_fir_gen_i16(
            coefs_i16.as_mut_ptr(),
            num_phases as i32,
            half_num_coefs as i32,
            90.0,
            0.42,
            1.0,
            true,
        );
        assert_eq!(rc, 0);

        let dc_i16 = polyphase_transfer_i16(&coefs_i16, num_phases, half_num_coefs, 0.0);
        assert!(
            (dc_i16 - 1.0).abs() < 1e-3,
            "i16 overall DC gain expected ~1.0, got {dc_i16}"
        );
    }

    #[test]
    fn test_guard_phase_and_half_length_symmetry() {
        let num_phases = 16;
        let half_num_coefs = 12;
        let len = (num_phases + 1) * half_num_coefs;

        let mut coefs_f32 = vec![0.0_f32; len];
        assert_eq!(
            ap_rs_fir_gen_f32(
                coefs_f32.as_mut_ptr(),
                num_phases as i32,
                half_num_coefs as i32,
                80.0,
                0.4,
                0.999,
                false,
            ),
            0
        );

        // Guard phase (phase == L) must match phase 0 shifted by 1 sample:
        // coefs[L * h + j] == coefs[0 * h + (j + 1)] for 0 <= j < h - 1.
        for j in 0..(half_num_coefs - 1) {
            let guard_val = coefs_f32[num_phases * half_num_coefs + j];
            let phase0_shifted = coefs_f32[j + 1];
            assert_eq!(
                guard_val, phase0_shifted,
                "guard phase mismatch at j={j}: {guard_val} vs {phase0_shifted}"
            );
        }

        // Center tap (phase 0, j = 0) equals 2 * gain * cut_off_freq when not renormalized.
        let expected_center = (2.0 * 0.999 * 0.4) as f32;
        assert!((coefs_f32[0] - expected_center).abs() < 1e-6);

        // For i16, guard phase matches phase 0 shifted by 1 within +-1 LSB (due to
        // independent per-phase noise-shaping error history starting at j=0).
        let mut coefs_i16 = vec![0_i16; len];
        assert_eq!(
            ap_rs_fir_gen_i16(
                coefs_i16.as_mut_ptr(),
                num_phases as i32,
                half_num_coefs as i32,
                80.0,
                0.4,
                0.999,
                false,
            ),
            0
        );
        for j in 0..(half_num_coefs - 1) {
            let diff = (coefs_i16[num_phases * half_num_coefs + j] as i32
                - coefs_i16[j + 1] as i32)
                .abs();
            assert!(
                diff <= 1,
                "i16 guard phase mismatch at j={j}: diff={diff}"
            );
        }
    }

    #[test]
    fn test_stopband_attenuation_f32_and_i16() {
        let num_phases = 16;
        let half_num_coefs = 24;
        let stop_atten_db = 90.0;
        let tbw = fir_kaiser_tbw(half_num_coefs, stop_atten_db);
        let half_bw = 0.5 * tbw;
        let fcr = 0.45 - half_bw;
        let len = (num_phases + 1) * half_num_coefs;

        let mut coefs_f32 = vec![0.0_f32; len];
        assert_eq!(
            ap_rs_fir_gen_f32(
                coefs_f32.as_mut_ptr(),
                num_phases as i32,
                half_num_coefs as i32,
                stop_atten_db,
                fcr,
                1.0,
                true,
            ),
            0
        );

        // Stopband starts at fs = (fcr + half_bw) / L in overall polyphase frequency.
        let fs = (fcr + half_bw) / (num_phases as f64);
        let steps = 400;
        let mut stop_max_f32 = 0.0_f64;
        for s in 0..=steps {
            let f = fs + (0.5 - fs) * (s as f64) / (steps as f64);
            let mag = polyphase_transfer_f32(&coefs_f32, num_phases, half_num_coefs, f).abs();
            if mag > stop_max_f32 {
                stop_max_f32 = mag;
            }
        }
        let atten_f32_db = -20.0 * stop_max_f32.log10();
        assert!(
            atten_f32_db >= 85.0,
            "f32 stopband attenuation too low: {atten_f32_db:.2} dB (target ~90 dB)"
        );

        // Q15 quantization noise floor limits realistic stopband to ~80-86 dB.
        let mut coefs_i16 = vec![0_i16; len];
        assert_eq!(
            ap_rs_fir_gen_i16(
                coefs_i16.as_mut_ptr(),
                num_phases as i32,
                half_num_coefs as i32,
                stop_atten_db,
                fcr,
                0.999,
                false,
            ),
            0
        );
        let mut stop_max_i16 = 0.0_f64;
        for s in 0..=steps {
            let f = fs + (0.5 - fs) * (s as f64) / (steps as f64);
            let mag = polyphase_transfer_i16(&coefs_i16, num_phases, half_num_coefs, f).abs();
            if mag > stop_max_i16 {
                stop_max_i16 = mag;
            }
        }
        let atten_i16_db = -20.0 * stop_max_i16.log10();
        assert!(
            atten_i16_db >= 75.0,
            "i16 stopband attenuation too low: {atten_i16_db:.2} dB"
        );
    }

    #[test]
    fn test_i16_saturation_safety() {
        let num_phases = 8;
        let half_num_coefs = 8;
        let len = (num_phases + 1) * half_num_coefs;

        // 1) Boundary case: cut_off_freq = 0.5, gain = 1.0 -> center tap = 1.0
        //    which in AOSP's unchecked Q15 cast (32768 -> int16_t) overflows to -32768!
        let mut coefs_boundary = vec![0_i16; len];
        assert_eq!(
            ap_rs_fir_gen_i16(
                coefs_boundary.as_mut_ptr(),
                num_phases as i32,
                half_num_coefs as i32,
                80.0,
                0.5,
                1.0,
                false,
            ),
            0
        );
        assert_eq!(
            coefs_boundary[0],
            i16::MAX,
            "center tap at y=1.0 must saturate to i16::MAX, not wrap negative"
        );

        // 2) Extreme overdrive gain (10.0) must saturate both positive and negative
        //    lobes cleanly without wraparound.
        let mut coefs_overdrive = vec![0_i16; len];
        assert_eq!(
            ap_rs_fir_gen_i16(
                coefs_overdrive.as_mut_ptr(),
                num_phases as i32,
                half_num_coefs as i32,
                60.0,
                0.45,
                10.0,
                false,
            ),
            0
        );
        assert_eq!(coefs_overdrive[0], i16::MAX);

        // Verify direct quantize_q15_saturated handles extreme +/- values.
        let mut err = 0.0;
        assert_eq!(quantize_q15_saturated(2.5, &mut err), i16::MAX);
        assert_eq!(err, 0.0);
        assert_eq!(quantize_q15_saturated(-2.5, &mut err), i16::MIN);
        assert_eq!(err, 0.0);
    }

    #[test]
    fn test_invalid_arguments_rejected() {
        let mut buf_f32 = [0.0_f32; 16];
        let mut buf_i16 = [0_i16; 16];

        assert_eq!(
            ap_rs_fir_gen_f32(core::ptr::null_mut(), 4, 4, 80.0, 0.4, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_i16(core::ptr::null_mut(), 4, 4, 80.0, 0.4, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_f32(buf_f32.as_mut_ptr(), 0, 4, 80.0, 0.4, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_i16(buf_i16.as_mut_ptr(), 4, 0, 80.0, 0.4, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_f32(buf_f32.as_mut_ptr(), 4, 4, -1.0, 0.4, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_f32(buf_f32.as_mut_ptr(), 4, 4, 80.0, 0.0, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_f32(buf_f32.as_mut_ptr(), 4, 4, 80.0, 0.51, 1.0, true),
            ERR_INVALID_ARG
        );
        assert_eq!(
            ap_rs_fir_gen_f32(buf_f32.as_mut_ptr(), 4, 4, 80.0, 0.4, f64::NAN, true),
            ERR_INVALID_ARG
        );
    }
}
