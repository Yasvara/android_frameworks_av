/*
 * Copyright (C) 2026 Yasvara OS Project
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

//! Float32 audio mixing, volume scaling, volume ramping, clamping, and aux-send
//! accumulation kernels for `libaudioprocessing`.
//!
//! Designed for AArch64 ARMv9.2 (Cortex-A720 / Cortex-X4) using 4x-unrolled
//! NEON FMA (`vfmaq_f32` / `vmulq_f32`) with a portable scalar fallback for
//! host testing (`x86_64`) and non-AArch64 targets.

/// Converts a normalized `f32` audio sample in `[-1.0, 1.0)` to `i16`, matching
/// AOSP `audio_utils/primitives.h::clamp16_from_float` (scale by 32768.0, clamp
/// to `[-32768, 32767]`, round half away from zero) and AArch64 `FCVTAS` +
/// `SQXTN` (`vcvtaq_s32_f32` + `vqmovn_s32`). NaN maps to `0`.
#[inline(always)]
fn clamp16_from_float(sample: f32) -> i16 {
    if sample.is_nan() {
        return 0;
    }
    const SCALE: f32 = 32768.0;
    const MIN: f32 = -32768.0;
    const MAX: f32 = 32767.0;
    let scaled = sample * SCALE;
    if scaled >= MAX {
        return i16::MAX;
    }
    if scaled <= MIN {
        return i16::MIN;
    }
    // Exact half-away-from-zero rounding without std::f32::round dependency.
    // Since |scaled| < 32768.0, `trunc as f32` and `scaled - trunc as f32` are
    // both exact in IEEE 754 single precision.
    let trunc = scaled as i32;
    let frac = scaled - (trunc as f32);
    let rounded = if frac >= 0.5 {
        trunc + 1
    } else if frac <= -0.5 {
        trunc - 1
    } else {
        trunc
    };
    rounded.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

#[cfg(any(not(target_arch = "aarch64"), test))]
mod scalar {
    use super::clamp16_from_float;

    #[inline]
    pub(crate) unsafe fn mix_f32_vol_stereo(
        out: *mut f32,
        inp: *const f32,
        frame_count: usize,
        vol_l: f32,
        vol_r: f32,
        accumulate: bool,
    ) {
        unsafe {
            if accumulate {
                for i in 0..frame_count {
                    let idx = i * 2;
                    let l = *inp.add(idx);
                    let r = *inp.add(idx + 1);
                    *out.add(idx) += l * vol_l;
                    *out.add(idx + 1) += r * vol_r;
                }
            } else {
                for i in 0..frame_count {
                    let idx = i * 2;
                    let l = *inp.add(idx);
                    let r = *inp.add(idx + 1);
                    *out.add(idx) = l * vol_l;
                    *out.add(idx + 1) = r * vol_r;
                }
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn mix_f32_vol_ramp_stereo(
        out: *mut f32,
        inp: *const f32,
        frame_count: usize,
        vol_l: f32,
        vol_r: f32,
        inc_l: f32,
        inc_r: f32,
        accumulate: bool,
    ) {
        let mut vl = vol_l;
        let mut vr = vol_r;
        unsafe {
            if accumulate {
                for i in 0..frame_count {
                    let idx = i * 2;
                    *out.add(idx) += *inp.add(idx) * vl;
                    *out.add(idx + 1) += *inp.add(idx + 1) * vr;
                    vl += inc_l;
                    vr += inc_r;
                }
            } else {
                for i in 0..frame_count {
                    let idx = i * 2;
                    *out.add(idx) = *inp.add(idx) * vl;
                    *out.add(idx + 1) = *inp.add(idx + 1) * vr;
                    vl += inc_l;
                    vr += inc_r;
                }
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn mix_f32_vol_multi(
        out: *mut f32,
        inp: *const f32,
        frame_count: usize,
        channels: usize,
        vols: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            if accumulate {
                for f in 0..frame_count {
                    let base = f * channels;
                    for c in 0..channels {
                        *out.add(base + c) += *inp.add(base + c) * *vols.add(c);
                    }
                }
            } else {
                for f in 0..frame_count {
                    let base = f * channels;
                    for c in 0..channels {
                        *out.add(base + c) = *inp.add(base + c) * *vols.add(c);
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn mix_f32_vol_ramp_multi(
        out: *mut f32,
        inp: *const f32,
        frame_count: usize,
        channels: usize,
        vols: *const f32,
        incs: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            if channels <= 32 {
                let mut cur = [0.0f32; 32];
                for c in 0..channels {
                    cur[c] = *vols.add(c);
                }
                if accumulate {
                    for f in 0..frame_count {
                        let base = f * channels;
                        for c in 0..channels {
                            *out.add(base + c) += *inp.add(base + c) * cur[c];
                            cur[c] += *incs.add(c);
                        }
                    }
                } else {
                    for f in 0..frame_count {
                        let base = f * channels;
                        for c in 0..channels {
                            *out.add(base + c) = *inp.add(base + c) * cur[c];
                            cur[c] += *incs.add(c);
                        }
                    }
                }
            } else if accumulate {
                for f in 0..frame_count {
                    let base = f * channels;
                    let ff = f as f32;
                    for c in 0..channels {
                        let v = *vols.add(c) + ff * *incs.add(c);
                        *out.add(base + c) += *inp.add(base + c) * v;
                    }
                }
            } else {
                for f in 0..frame_count {
                    let base = f * channels;
                    let ff = f as f32;
                    for c in 0..channels {
                        let v = *vols.add(c) + ff * *incs.add(c);
                        *out.add(base + c) = *inp.add(base + c) * v;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn mix_f32_aux(
        aux: *mut f32,
        inp: *const f32,
        frame_count: usize,
        channels: usize,
        aux_vol: f32,
        aux_inc: f32,
    ) {
        let inv_ch = 1.0f32 / (channels as f32);
        let mut vol = aux_vol;
        unsafe {
            for f in 0..frame_count {
                let base = f * channels;
                let mut sum = 0.0f32;
                for c in 0..channels {
                    sum += *inp.add(base + c);
                }
                *aux.add(f) += (sum * inv_ch) * vol;
                vol += aux_inc;
            }
        }
    }

    #[inline]
    pub(crate) unsafe fn mix_f32_vol_clamp_stereo(
        out: *mut i16,
        inp: *const f32,
        frame_count: usize,
        vol_l: f32,
        vol_r: f32,
        accumulate: bool,
    ) {
        unsafe {
            if accumulate {
                for i in 0..frame_count {
                    let idx = i * 2;
                    let ql = clamp16_from_float(*inp.add(idx) * vol_l);
                    let qr = clamp16_from_float(*inp.add(idx + 1) * vol_r);
                    let ol = *out.add(idx);
                    let or = *out.add(idx + 1);
                    *out.add(idx) = ol.saturating_add(ql);
                    *out.add(idx + 1) = or.saturating_add(qr);
                }
            } else {
                for i in 0..frame_count {
                    let idx = i * 2;
                    *out.add(idx) = clamp16_from_float(*inp.add(idx) * vol_l);
                    *out.add(idx + 1) = clamp16_from_float(*inp.add(idx + 1) * vol_r);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::clamp16_from_float;

    /// 4x-unrolled stereo float32 volume scaling/accumulation (8 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mix_f32_vol_stereo(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vol_l: f32,
        vol_r: f32,
        accumulate: bool,
    ) {
        unsafe {
            let vol_arr = [vol_l, vol_r, vol_l, vol_r];
            let v_vol = vld1q_f32(vol_arr.as_ptr());
            let mut rem = frame_count;

            if accumulate {
                while rem >= 8 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v_vol));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v_vol));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v_vol));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v_vol));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 8;
                }
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, v_vol));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 2;
                }
                if rem == 1 {
                    *out += *inp * vol_l;
                    *out.add(1) += *inp.add(1) * vol_r;
                }
            } else {
                while rem >= 8 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v_vol));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v_vol));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v_vol));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v_vol));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 8;
                }
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, v_vol));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 2;
                }
                if rem == 1 {
                    *out = *inp * vol_l;
                    *out.add(1) = *inp.add(1) * vol_r;
                }
            }
        }
    }

    /// 4x-unrolled stereo float32 volume ramp (8 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mix_f32_vol_ramp_stereo(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vol_l: f32,
        vol_r: f32,
        inc_l: f32,
        inc_r: f32,
        accumulate: bool,
    ) {
        unsafe {
            let v0_init = [vol_l, vol_r, vol_l + inc_l, vol_r + inc_r];
            let inc2_arr = [2.0 * inc_l, 2.0 * inc_r, 2.0 * inc_l, 2.0 * inc_r];
            let inc8_arr = [8.0 * inc_l, 8.0 * inc_r, 8.0 * inc_l, 8.0 * inc_r];

            let mut v0 = vld1q_f32(v0_init.as_ptr());
            let v_inc2 = vld1q_f32(inc2_arr.as_ptr());
            let v_inc8 = vld1q_f32(inc8_arr.as_ptr());
            let mut v1 = vaddq_f32(v0, v_inc2);
            let mut v2 = vaddq_f32(v1, v_inc2);
            let mut v3 = vaddq_f32(v2, v_inc2);

            let mut rem = frame_count;

            if accumulate {
                while rem >= 8 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v0));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v1));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v2));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v3));

                    v0 = vaddq_f32(v0, v_inc8);
                    v1 = vaddq_f32(v1, v_inc8);
                    v2 = vaddq_f32(v2, v_inc8);
                    v3 = vaddq_f32(v3, v_inc8);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 8;
                }
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, v0));
                    v0 = vaddq_f32(v0, v_inc2);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 2;
                }
                if rem == 1 {
                    let vl = vgetq_lane_f32::<0>(v0);
                    let vr = vgetq_lane_f32::<1>(v0);
                    *out += *inp * vl;
                    *out.add(1) += *inp.add(1) * vr;
                }
            } else {
                while rem >= 8 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v0));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v1));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v2));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v3));

                    v0 = vaddq_f32(v0, v_inc8);
                    v1 = vaddq_f32(v1, v_inc8);
                    v2 = vaddq_f32(v2, v_inc8);
                    v3 = vaddq_f32(v3, v_inc8);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 8;
                }
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, v0));
                    v0 = vaddq_f32(v0, v_inc2);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 2;
                }
                if rem == 1 {
                    let vl = vgetq_lane_f32::<0>(v0);
                    let vr = vgetq_lane_f32::<1>(v0);
                    *out = *inp * vl;
                    *out.add(1) = *inp.add(1) * vr;
                }
            }
        }
    }

    /// 4x-unrolled mono float32 volume scaling/accumulation (16 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_mono(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vol: f32,
        accumulate: bool,
    ) {
        unsafe {
            let v_vol = vdupq_n_f32(vol);
            let mut rem = frame_count;

            if accumulate {
                while rem >= 16 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v_vol));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v_vol));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v_vol));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v_vol));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 16;
                }
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, v_vol));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 4;
                }
                while rem > 0 {
                    *out += *inp * vol;
                    inp = inp.add(1);
                    out = out.add(1);
                    rem -= 1;
                }
            } else {
                while rem >= 16 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v_vol));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v_vol));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v_vol));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v_vol));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 16;
                }
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, v_vol));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 4;
                }
                while rem > 0 {
                    *out = *inp * vol;
                    inp = inp.add(1);
                    out = out.add(1);
                    rem -= 1;
                }
            }
        }
    }

    /// 4x-unrolled quad (4-channel) float32 volume scaling (4 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_quad(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vols: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            let v_vol = vld1q_f32(vols);
            let mut rem = frame_count;

            if accumulate {
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v_vol));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v_vol));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v_vol));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v_vol));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 4;
                }
                while rem > 0 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, v_vol));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 1;
                }
            } else {
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v_vol));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v_vol));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v_vol));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v_vol));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 4;
                }
                while rem > 0 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, v_vol));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 1;
                }
            }
        }
    }

    /// Unrolled 5.1 (6-channel) float32 volume scaling (4 frames / 24 floats per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_6ch(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vols: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            let v0 = *vols;
            let v1 = *vols.add(1);
            let v2 = *vols.add(2);
            let v3 = *vols.add(3);
            let v4 = *vols.add(4);
            let v5 = *vols.add(5);

            // 2 frames = 12 floats = 3 x float32x4_t
            let va_arr = [v0, v1, v2, v3];
            let vb_arr = [v4, v5, v0, v1];
            let vc_arr = [v2, v3, v4, v5];
            let va = vld1q_f32(va_arr.as_ptr());
            let vb = vld1q_f32(vb_arr.as_ptr());
            let vc = vld1q_f32(vc_arr.as_ptr());

            let mut rem = frame_count;

            if accumulate {
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));
                    let i4 = vld1q_f32(inp.add(16));
                    let i5 = vld1q_f32(inp.add(20));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));
                    let o4 = vld1q_f32(out.add(16));
                    let o5 = vld1q_f32(out.add(20));

                    vst1q_f32(out, vfmaq_f32(o0, i0, va));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, vb));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, vc));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, va));
                    vst1q_f32(out.add(16), vfmaq_f32(o4, i4, vb));
                    vst1q_f32(out.add(20), vfmaq_f32(o5, i5, vc));

                    inp = inp.add(24);
                    out = out.add(24);
                    rem -= 4;
                }
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));

                    vst1q_f32(out, vfmaq_f32(o0, i0, va));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, vb));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, vc));

                    inp = inp.add(12);
                    out = out.add(12);
                    rem -= 2;
                }
                if rem == 1 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, va));
                    *out.add(4) += *inp.add(4) * v4;
                    *out.add(5) += *inp.add(5) * v5;
                }
            } else {
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));
                    let i4 = vld1q_f32(inp.add(16));
                    let i5 = vld1q_f32(inp.add(20));

                    vst1q_f32(out, vmulq_f32(i0, va));
                    vst1q_f32(out.add(4), vmulq_f32(i1, vb));
                    vst1q_f32(out.add(8), vmulq_f32(i2, vc));
                    vst1q_f32(out.add(12), vmulq_f32(i3, va));
                    vst1q_f32(out.add(16), vmulq_f32(i4, vb));
                    vst1q_f32(out.add(20), vmulq_f32(i5, vc));

                    inp = inp.add(24);
                    out = out.add(24);
                    rem -= 4;
                }
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));

                    vst1q_f32(out, vmulq_f32(i0, va));
                    vst1q_f32(out.add(4), vmulq_f32(i1, vb));
                    vst1q_f32(out.add(8), vmulq_f32(i2, vc));

                    inp = inp.add(12);
                    out = out.add(12);
                    rem -= 2;
                }
                if rem == 1 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, va));
                    *out.add(4) = *inp.add(4) * v4;
                    *out.add(5) = *inp.add(5) * v5;
                }
            }
        }
    }

    /// 4x-vector-unrolled 7.1 (8-channel) float32 volume scaling (2 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_8ch(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vols: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            let v_lo = vld1q_f32(vols);
            let v_hi = vld1q_f32(vols.add(4));
            let mut rem = frame_count;

            if accumulate {
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v_lo));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v_hi));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v_lo));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v_hi));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 2;
                }
                if rem == 1 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    vst1q_f32(out, vfmaq_f32(o0, i0, v_lo));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v_hi));
                }
            } else {
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v_lo));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v_hi));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v_lo));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v_hi));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 2;
                }
                if rem == 1 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    vst1q_f32(out, vmulq_f32(i0, v_lo));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v_hi));
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mix_f32_vol_multi(
        out: *mut f32,
        inp: *const f32,
        frame_count: usize,
        channels: usize,
        vols: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            match channels {
                1 => mix_f32_vol_mono(out, inp, frame_count, *vols, accumulate),
                2 => mix_f32_vol_stereo(out, inp, frame_count, *vols, *vols.add(1), accumulate),
                4 => mix_f32_vol_quad(out, inp, frame_count, vols, accumulate),
                6 => mix_f32_vol_6ch(out, inp, frame_count, vols, accumulate),
                8 => mix_f32_vol_8ch(out, inp, frame_count, vols, accumulate),
                _ => {
                    let mut out_p = out;
                    let mut inp_p = inp;
                    if accumulate {
                        for _ in 0..frame_count {
                            let mut c = 0usize;
                            while c + 16 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let i1 = vld1q_f32(inp_p.add(c + 4));
                                let i2 = vld1q_f32(inp_p.add(c + 8));
                                let i3 = vld1q_f32(inp_p.add(c + 12));

                                let v0 = vld1q_f32(vols.add(c));
                                let v1 = vld1q_f32(vols.add(c + 4));
                                let v2 = vld1q_f32(vols.add(c + 8));
                                let v3 = vld1q_f32(vols.add(c + 12));

                                let o0 = vld1q_f32(out_p.add(c));
                                let o1 = vld1q_f32(out_p.add(c + 4));
                                let o2 = vld1q_f32(out_p.add(c + 8));
                                let o3 = vld1q_f32(out_p.add(c + 12));

                                vst1q_f32(out_p.add(c), vfmaq_f32(o0, i0, v0));
                                vst1q_f32(out_p.add(c + 4), vfmaq_f32(o1, i1, v1));
                                vst1q_f32(out_p.add(c + 8), vfmaq_f32(o2, i2, v2));
                                vst1q_f32(out_p.add(c + 12), vfmaq_f32(o3, i3, v3));
                                c += 16;
                            }
                            while c + 4 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let v0 = vld1q_f32(vols.add(c));
                                let o0 = vld1q_f32(out_p.add(c));
                                vst1q_f32(out_p.add(c), vfmaq_f32(o0, i0, v0));
                                c += 4;
                            }
                            while c < channels {
                                *out_p.add(c) += *inp_p.add(c) * *vols.add(c);
                                c += 1;
                            }
                            inp_p = inp_p.add(channels);
                            out_p = out_p.add(channels);
                        }
                    } else {
                        for _ in 0..frame_count {
                            let mut c = 0usize;
                            while c + 16 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let i1 = vld1q_f32(inp_p.add(c + 4));
                                let i2 = vld1q_f32(inp_p.add(c + 8));
                                let i3 = vld1q_f32(inp_p.add(c + 12));

                                let v0 = vld1q_f32(vols.add(c));
                                let v1 = vld1q_f32(vols.add(c + 4));
                                let v2 = vld1q_f32(vols.add(c + 8));
                                let v3 = vld1q_f32(vols.add(c + 12));

                                vst1q_f32(out_p.add(c), vmulq_f32(i0, v0));
                                vst1q_f32(out_p.add(c + 4), vmulq_f32(i1, v1));
                                vst1q_f32(out_p.add(c + 8), vmulq_f32(i2, v2));
                                vst1q_f32(out_p.add(c + 12), vmulq_f32(i3, v3));
                                c += 16;
                            }
                            while c + 4 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let v0 = vld1q_f32(vols.add(c));
                                vst1q_f32(out_p.add(c), vmulq_f32(i0, v0));
                                c += 4;
                            }
                            while c < channels {
                                *out_p.add(c) = *inp_p.add(c) * *vols.add(c);
                                c += 1;
                            }
                            inp_p = inp_p.add(channels);
                            out_p = out_p.add(channels);
                        }
                    }
                }
            }
        }
    }

    /// 4x-unrolled mono float32 volume ramp (16 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_ramp_mono(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vol: f32,
        inc: f32,
        accumulate: bool,
    ) {
        unsafe {
            let v0_arr = [vol, vol + inc, vol + 2.0 * inc, vol + 3.0 * inc];
            let mut v0 = vld1q_f32(v0_arr.as_ptr());
            let v_inc4 = vdupq_n_f32(4.0 * inc);
            let v_inc16 = vdupq_n_f32(16.0 * inc);
            let mut v1 = vaddq_f32(v0, v_inc4);
            let mut v2 = vaddq_f32(v1, v_inc4);
            let mut v3 = vaddq_f32(v2, v_inc4);

            let mut rem = frame_count;

            if accumulate {
                while rem >= 16 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v0));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v1));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v2));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v3));

                    v0 = vaddq_f32(v0, v_inc16);
                    v1 = vaddq_f32(v1, v_inc16);
                    v2 = vaddq_f32(v2, v_inc16);
                    v3 = vaddq_f32(v3, v_inc16);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 16;
                }
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, v0));
                    v0 = vaddq_f32(v0, v_inc4);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 4;
                }
                let mut cur = vgetq_lane_f32::<0>(v0);
                while rem > 0 {
                    *out += *inp * cur;
                    cur += inc;
                    inp = inp.add(1);
                    out = out.add(1);
                    rem -= 1;
                }
            } else {
                while rem >= 16 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v0));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v1));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v2));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v3));

                    v0 = vaddq_f32(v0, v_inc16);
                    v1 = vaddq_f32(v1, v_inc16);
                    v2 = vaddq_f32(v2, v_inc16);
                    v3 = vaddq_f32(v3, v_inc16);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 16;
                }
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, v0));
                    v0 = vaddq_f32(v0, v_inc4);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 4;
                }
                let mut cur = vgetq_lane_f32::<0>(v0);
                while rem > 0 {
                    *out = *inp * cur;
                    cur += inc;
                    inp = inp.add(1);
                    out = out.add(1);
                    rem -= 1;
                }
            }
        }
    }

    /// 4x-unrolled quad (4-channel) float32 volume ramp (4 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_ramp_quad(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vols: *const f32,
        incs: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            let mut v0 = vld1q_f32(vols);
            let v_inc = vld1q_f32(incs);
            let v_inc4 = vmulq_n_f32(v_inc, 4.0);
            let mut v1 = vaddq_f32(v0, v_inc);
            let mut v2 = vaddq_f32(v1, v_inc);
            let mut v3 = vaddq_f32(v2, v_inc);

            let mut rem = frame_count;

            if accumulate {
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v0));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v1));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v2));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v3));

                    v0 = vaddq_f32(v0, v_inc4);
                    v1 = vaddq_f32(v1, v_inc4);
                    v2 = vaddq_f32(v2, v_inc4);
                    v3 = vaddq_f32(v3, v_inc4);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 4;
                }
                while rem > 0 {
                    let i0 = vld1q_f32(inp);
                    let o0 = vld1q_f32(out);
                    vst1q_f32(out, vfmaq_f32(o0, i0, v0));
                    v0 = vaddq_f32(v0, v_inc);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 1;
                }
            } else {
                while rem >= 4 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v0));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v1));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v2));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v3));

                    v0 = vaddq_f32(v0, v_inc4);
                    v1 = vaddq_f32(v1, v_inc4);
                    v2 = vaddq_f32(v2, v_inc4);
                    v3 = vaddq_f32(v3, v_inc4);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 4;
                }
                while rem > 0 {
                    let i0 = vld1q_f32(inp);
                    vst1q_f32(out, vmulq_f32(i0, v0));
                    v0 = vaddq_f32(v0, v_inc);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 1;
                }
            }
        }
    }

    /// 4x-vector-unrolled 7.1 (8-channel) float32 volume ramp (2 frames / 64 B per iter).
    #[target_feature(enable = "neon")]
    unsafe fn mix_f32_vol_ramp_8ch(
        mut out: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        vols: *const f32,
        incs: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            let mut v0_lo = vld1q_f32(vols);
            let mut v0_hi = vld1q_f32(vols.add(4));
            let inc_lo = vld1q_f32(incs);
            let inc_hi = vld1q_f32(incs.add(4));
            let inc2_lo = vmulq_n_f32(inc_lo, 2.0);
            let inc2_hi = vmulq_n_f32(inc_hi, 2.0);
            let mut v1_lo = vaddq_f32(v0_lo, inc_lo);
            let mut v1_hi = vaddq_f32(v0_hi, inc_hi);

            let mut rem = frame_count;

            if accumulate {
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    let o2 = vld1q_f32(out.add(8));
                    let o3 = vld1q_f32(out.add(12));

                    vst1q_f32(out, vfmaq_f32(o0, i0, v0_lo));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v0_hi));
                    vst1q_f32(out.add(8), vfmaq_f32(o2, i2, v1_lo));
                    vst1q_f32(out.add(12), vfmaq_f32(o3, i3, v1_hi));

                    v0_lo = vaddq_f32(v0_lo, inc2_lo);
                    v0_hi = vaddq_f32(v0_hi, inc2_hi);
                    v1_lo = vaddq_f32(v1_lo, inc2_lo);
                    v1_hi = vaddq_f32(v1_hi, inc2_hi);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 2;
                }
                if rem == 1 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let o0 = vld1q_f32(out);
                    let o1 = vld1q_f32(out.add(4));
                    vst1q_f32(out, vfmaq_f32(o0, i0, v0_lo));
                    vst1q_f32(out.add(4), vfmaq_f32(o1, i1, v0_hi));
                }
            } else {
                while rem >= 2 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    let i2 = vld1q_f32(inp.add(8));
                    let i3 = vld1q_f32(inp.add(12));

                    vst1q_f32(out, vmulq_f32(i0, v0_lo));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v0_hi));
                    vst1q_f32(out.add(8), vmulq_f32(i2, v1_lo));
                    vst1q_f32(out.add(12), vmulq_f32(i3, v1_hi));

                    v0_lo = vaddq_f32(v0_lo, inc2_lo);
                    v0_hi = vaddq_f32(v0_hi, inc2_hi);
                    v1_lo = vaddq_f32(v1_lo, inc2_lo);
                    v1_hi = vaddq_f32(v1_hi, inc2_hi);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 2;
                }
                if rem == 1 {
                    let i0 = vld1q_f32(inp);
                    let i1 = vld1q_f32(inp.add(4));
                    vst1q_f32(out, vmulq_f32(i0, v0_lo));
                    vst1q_f32(out.add(4), vmulq_f32(i1, v0_hi));
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mix_f32_vol_ramp_multi(
        out: *mut f32,
        inp: *const f32,
        frame_count: usize,
        channels: usize,
        vols: *const f32,
        incs: *const f32,
        accumulate: bool,
    ) {
        unsafe {
            match channels {
                1 => mix_f32_vol_ramp_mono(out, inp, frame_count, *vols, *incs, accumulate),
                2 => mix_f32_vol_ramp_stereo(
                    out,
                    inp,
                    frame_count,
                    *vols,
                    *vols.add(1),
                    *incs,
                    *incs.add(1),
                    accumulate,
                ),
                4 => mix_f32_vol_ramp_quad(out, inp, frame_count, vols, incs, accumulate),
                8 => mix_f32_vol_ramp_8ch(out, inp, frame_count, vols, incs, accumulate),
                _ if channels <= 32 => {
                    let mut cur = [0.0f32; 32];
                    for c in 0..channels {
                        cur[c] = *vols.add(c);
                    }
                    let cur_ptr = cur.as_mut_ptr();
                    let mut out_p = out;
                    let mut inp_p = inp;

                    if accumulate {
                        for _ in 0..frame_count {
                            let mut c = 0usize;
                            while c + 4 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let v0 = vld1q_f32(cur_ptr.add(c));
                                let inc0 = vld1q_f32(incs.add(c));
                                let o0 = vld1q_f32(out_p.add(c));
                                vst1q_f32(out_p.add(c), vfmaq_f32(o0, i0, v0));
                                vst1q_f32(cur_ptr.add(c), vaddq_f32(v0, inc0));
                                c += 4;
                            }
                            while c < channels {
                                let v = *cur_ptr.add(c);
                                *out_p.add(c) += *inp_p.add(c) * v;
                                *cur_ptr.add(c) = v + *incs.add(c);
                                c += 1;
                            }
                            inp_p = inp_p.add(channels);
                            out_p = out_p.add(channels);
                        }
                    } else {
                        for _ in 0..frame_count {
                            let mut c = 0usize;
                            while c + 4 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let v0 = vld1q_f32(cur_ptr.add(c));
                                let inc0 = vld1q_f32(incs.add(c));
                                vst1q_f32(out_p.add(c), vmulq_f32(i0, v0));
                                vst1q_f32(cur_ptr.add(c), vaddq_f32(v0, inc0));
                                c += 4;
                            }
                            while c < channels {
                                let v = *cur_ptr.add(c);
                                *out_p.add(c) = *inp_p.add(c) * v;
                                *cur_ptr.add(c) = v + *incs.add(c);
                                c += 1;
                            }
                            inp_p = inp_p.add(channels);
                            out_p = out_p.add(channels);
                        }
                    }
                }
                _ => {
                    let mut out_p = out;
                    let mut inp_p = inp;
                    if accumulate {
                        for f in 0..frame_count {
                            let vf = vdupq_n_f32(f as f32);
                            let mut c = 0usize;
                            while c + 4 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let v0 = vfmaq_f32(vld1q_f32(vols.add(c)), vf, vld1q_f32(incs.add(c)));
                                let o0 = vld1q_f32(out_p.add(c));
                                vst1q_f32(out_p.add(c), vfmaq_f32(o0, i0, v0));
                                c += 4;
                            }
                            while c < channels {
                                let v = *vols.add(c) + (f as f32) * *incs.add(c);
                                *out_p.add(c) += *inp_p.add(c) * v;
                                c += 1;
                            }
                            inp_p = inp_p.add(channels);
                            out_p = out_p.add(channels);
                        }
                    } else {
                        for f in 0..frame_count {
                            let vf = vdupq_n_f32(f as f32);
                            let mut c = 0usize;
                            while c + 4 <= channels {
                                let i0 = vld1q_f32(inp_p.add(c));
                                let v0 = vfmaq_f32(vld1q_f32(vols.add(c)), vf, vld1q_f32(incs.add(c)));
                                vst1q_f32(out_p.add(c), vmulq_f32(i0, v0));
                                c += 4;
                            }
                            while c < channels {
                                let v = *vols.add(c) + (f as f32) * *incs.add(c);
                                *out_p.add(c) = *inp_p.add(c) * v;
                                c += 1;
                            }
                            inp_p = inp_p.add(channels);
                            out_p = out_p.add(channels);
                        }
                    }
                }
            }
        }
    }

    /// Aux-send mono downmix & ramped accumulation into `aux[0..frame_count]`.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mix_f32_aux(
        mut aux: *mut f32,
        mut inp: *const f32,
        frame_count: usize,
        channels: usize,
        aux_vol: f32,
        aux_inc: f32,
    ) {
        unsafe {
            match channels {
                1 => {
                    mix_f32_vol_ramp_mono(aux, inp, frame_count, aux_vol, aux_inc, true);
                }
                2 => {
                    // 4x unrolled stereo-to-mono aux send (16 frames / iter).
                    let v0_arr = [
                        aux_vol,
                        aux_vol + aux_inc,
                        aux_vol + 2.0 * aux_inc,
                        aux_vol + 3.0 * aux_inc,
                    ];
                    let mut v0 = vld1q_f32(v0_arr.as_ptr());
                    let v_inc4 = vdupq_n_f32(4.0 * aux_inc);
                    let v_inc16 = vdupq_n_f32(16.0 * aux_inc);
                    let mut v1 = vaddq_f32(v0, v_inc4);
                    let mut v2 = vaddq_f32(v1, v_inc4);
                    let mut v3 = vaddq_f32(v2, v_inc4);
                    let half = vdupq_n_f32(0.5);

                    let mut rem = frame_count;
                    while rem >= 16 {
                        let lr0 = vld2q_f32(inp);
                        let lr1 = vld2q_f32(inp.add(8));
                        let lr2 = vld2q_f32(inp.add(16));
                        let lr3 = vld2q_f32(inp.add(24));

                        let avg0 = vmulq_f32(vaddq_f32(lr0.0, lr0.1), half);
                        let avg1 = vmulq_f32(vaddq_f32(lr1.0, lr1.1), half);
                        let avg2 = vmulq_f32(vaddq_f32(lr2.0, lr2.1), half);
                        let avg3 = vmulq_f32(vaddq_f32(lr3.0, lr3.1), half);

                        let a0 = vld1q_f32(aux);
                        let a1 = vld1q_f32(aux.add(4));
                        let a2 = vld1q_f32(aux.add(8));
                        let a3 = vld1q_f32(aux.add(12));

                        vst1q_f32(aux, vfmaq_f32(a0, avg0, v0));
                        vst1q_f32(aux.add(4), vfmaq_f32(a1, avg1, v1));
                        vst1q_f32(aux.add(8), vfmaq_f32(a2, avg2, v2));
                        vst1q_f32(aux.add(12), vfmaq_f32(a3, avg3, v3));

                        v0 = vaddq_f32(v0, v_inc16);
                        v1 = vaddq_f32(v1, v_inc16);
                        v2 = vaddq_f32(v2, v_inc16);
                        v3 = vaddq_f32(v3, v_inc16);

                        inp = inp.add(32);
                        aux = aux.add(16);
                        rem -= 16;
                    }
                    while rem >= 4 {
                        let lr0 = vld2q_f32(inp);
                        let avg0 = vmulq_f32(vaddq_f32(lr0.0, lr0.1), half);
                        let a0 = vld1q_f32(aux);
                        vst1q_f32(aux, vfmaq_f32(a0, avg0, v0));
                        v0 = vaddq_f32(v0, v_inc4);
                        inp = inp.add(8);
                        aux = aux.add(4);
                        rem -= 4;
                    }
                    let mut cur = vgetq_lane_f32::<0>(v0);
                    while rem > 0 {
                        let avg = (*inp + *inp.add(1)) * 0.5;
                        *aux += avg * cur;
                        cur += aux_inc;
                        inp = inp.add(2);
                        aux = aux.add(1);
                        rem -= 1;
                    }
                }
                4 => {
                    // 4x unrolled quad-to-mono aux send (16 frames / iter).
                    let v0_arr = [
                        aux_vol,
                        aux_vol + aux_inc,
                        aux_vol + 2.0 * aux_inc,
                        aux_vol + 3.0 * aux_inc,
                    ];
                    let mut v0 = vld1q_f32(v0_arr.as_ptr());
                    let v_inc4 = vdupq_n_f32(4.0 * aux_inc);
                    let v_inc16 = vdupq_n_f32(16.0 * aux_inc);
                    let mut v1 = vaddq_f32(v0, v_inc4);
                    let mut v2 = vaddq_f32(v1, v_inc4);
                    let mut v3 = vaddq_f32(v2, v_inc4);
                    let quarter = vdupq_n_f32(0.25);

                    let mut rem = frame_count;
                    while rem >= 16 {
                        let q0 = vld4q_f32(inp);
                        let q1 = vld4q_f32(inp.add(16));
                        let q2 = vld4q_f32(inp.add(32));
                        let q3 = vld4q_f32(inp.add(48));

                        let avg0 = vmulq_f32(
                            vaddq_f32(vaddq_f32(q0.0, q0.1), vaddq_f32(q0.2, q0.3)),
                            quarter,
                        );
                        let avg1 = vmulq_f32(
                            vaddq_f32(vaddq_f32(q1.0, q1.1), vaddq_f32(q1.2, q1.3)),
                            quarter,
                        );
                        let avg2 = vmulq_f32(
                            vaddq_f32(vaddq_f32(q2.0, q2.1), vaddq_f32(q2.2, q2.3)),
                            quarter,
                        );
                        let avg3 = vmulq_f32(
                            vaddq_f32(vaddq_f32(q3.0, q3.1), vaddq_f32(q3.2, q3.3)),
                            quarter,
                        );

                        let a0 = vld1q_f32(aux);
                        let a1 = vld1q_f32(aux.add(4));
                        let a2 = vld1q_f32(aux.add(8));
                        let a3 = vld1q_f32(aux.add(12));

                        vst1q_f32(aux, vfmaq_f32(a0, avg0, v0));
                        vst1q_f32(aux.add(4), vfmaq_f32(a1, avg1, v1));
                        vst1q_f32(aux.add(8), vfmaq_f32(a2, avg2, v2));
                        vst1q_f32(aux.add(12), vfmaq_f32(a3, avg3, v3));

                        v0 = vaddq_f32(v0, v_inc16);
                        v1 = vaddq_f32(v1, v_inc16);
                        v2 = vaddq_f32(v2, v_inc16);
                        v3 = vaddq_f32(v3, v_inc16);

                        inp = inp.add(64);
                        aux = aux.add(16);
                        rem -= 16;
                    }
                    while rem >= 4 {
                        let q0 = vld4q_f32(inp);
                        let avg0 = vmulq_f32(
                            vaddq_f32(vaddq_f32(q0.0, q0.1), vaddq_f32(q0.2, q0.3)),
                            quarter,
                        );
                        let a0 = vld1q_f32(aux);
                        vst1q_f32(aux, vfmaq_f32(a0, avg0, v0));
                        v0 = vaddq_f32(v0, v_inc4);
                        inp = inp.add(16);
                        aux = aux.add(4);
                        rem -= 4;
                    }
                    let mut cur = vgetq_lane_f32::<0>(v0);
                    while rem > 0 {
                        let sum = vaddvq_f32(vld1q_f32(inp));
                        *aux += (sum * 0.25) * cur;
                        cur += aux_inc;
                        inp = inp.add(4);
                        aux = aux.add(1);
                        rem -= 1;
                    }
                }
                _ => {
                    let inv_ch = 1.0f32 / (channels as f32);
                    let mut vol = aux_vol;
                    for _ in 0..frame_count {
                        let mut acc = vdupq_n_f32(0.0);
                        let mut c = 0usize;
                        while c + 4 <= channels {
                            acc = vaddq_f32(acc, vld1q_f32(inp.add(c)));
                            c += 4;
                        }
                        let mut sum = vaddvq_f32(acc);
                        while c < channels {
                            sum += *inp.add(c);
                            c += 1;
                        }
                        *aux += (sum * inv_ch) * vol;
                        vol += aux_inc;
                        inp = inp.add(channels);
                        aux = aux.add(1);
                    }
                }
            }
        }
    }

    /// 4x-unrolled stereo float32 -> i16 volume scale + clamp + round-ties-away
    /// (8 stereo frames / 16 samples per iter).
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn mix_f32_vol_clamp_stereo(
        mut out: *mut i16,
        mut inp: *const f32,
        frame_count: usize,
        vol_l: f32,
        vol_r: f32,
        accumulate: bool,
    ) {
        unsafe {
            let vol_arr = [vol_l, vol_r, vol_l, vol_r];
            let v_vol = vld1q_f32(vol_arr.as_ptr());
            let v_scale = vdupq_n_f32(32768.0);
            let mut rem = frame_count;

            if accumulate {
                while rem >= 8 {
                    let s0 = vmulq_f32(vmulq_f32(vld1q_f32(inp), v_vol), v_scale);
                    let s1 = vmulq_f32(vmulq_f32(vld1q_f32(inp.add(4)), v_vol), v_scale);
                    let s2 = vmulq_f32(vmulq_f32(vld1q_f32(inp.add(8)), v_vol), v_scale);
                    let s3 = vmulq_f32(vmulq_f32(vld1q_f32(inp.add(12)), v_vol), v_scale);

                    let q01 = vqmovn_high_s32(vqmovn_s32(vcvtaq_s32_f32(s0)), vcvtaq_s32_f32(s1));
                    let q23 = vqmovn_high_s32(vqmovn_s32(vcvtaq_s32_f32(s2)), vcvtaq_s32_f32(s3));

                    let o01 = vld1q_s16(out);
                    let o23 = vld1q_s16(out.add(8));

                    vst1q_s16(out, vqaddq_s16(o01, q01));
                    vst1q_s16(out.add(8), vqaddq_s16(o23, q23));

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 8;
                }
                while rem >= 2 {
                    let s0 = vmulq_f32(vmulq_f32(vld1q_f32(inp), v_vol), v_scale);
                    let q0 = vqmovn_s32(vcvtaq_s32_f32(s0));
                    let o0 = vld1_s16(out);
                    vst1_s16(out, vqadd_s16(o0, q0));
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 2;
                }
                if rem == 1 {
                    let ql = clamp16_from_float(*inp * vol_l);
                    let qr = clamp16_from_float(*inp.add(1) * vol_r);
                    *out = (*out).saturating_add(ql);
                    *out.add(1) = (*out.add(1)).saturating_add(qr);
                }
            } else {
                while rem >= 8 {
                    let s0 = vmulq_f32(vmulq_f32(vld1q_f32(inp), v_vol), v_scale);
                    let s1 = vmulq_f32(vmulq_f32(vld1q_f32(inp.add(4)), v_vol), v_scale);
                    let s2 = vmulq_f32(vmulq_f32(vld1q_f32(inp.add(8)), v_vol), v_scale);
                    let s3 = vmulq_f32(vmulq_f32(vld1q_f32(inp.add(12)), v_vol), v_scale);

                    let q01 = vqmovn_high_s32(vqmovn_s32(vcvtaq_s32_f32(s0)), vcvtaq_s32_f32(s1));
                    let q23 = vqmovn_high_s32(vqmovn_s32(vcvtaq_s32_f32(s2)), vcvtaq_s32_f32(s3));

                    vst1q_s16(out, q01);
                    vst1q_s16(out.add(8), q23);

                    inp = inp.add(16);
                    out = out.add(16);
                    rem -= 8;
                }
                while rem >= 2 {
                    let s0 = vmulq_f32(vmulq_f32(vld1q_f32(inp), v_vol), v_scale);
                    let q0 = vqmovn_s32(vcvtaq_s32_f32(s0));
                    vst1_s16(out, q0);
                    inp = inp.add(4);
                    out = out.add(4);
                    rem -= 2;
                }
                if rem == 1 {
                    *out = clamp16_from_float(*inp * vol_l);
                    *out.add(1) = clamp16_from_float(*inp.add(1) * vol_r);
                }
            }
        }
    }
}

/// Scales interleaved stereo `f32` audio by constant `(vol_l, vol_r)` and either
/// accumulates into (`accumulate == true`) or overwrites `out`.
///
/// # Safety
/// If `frame_count > 0`, `out` and `inp` must be valid for `2 * frame_count`
/// `f32` elements and must not overlap unless `out == inp`.
#[unsafe(no_mangle)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn ap_rs_mix_f32_vol_stereo(
    out: *mut f32,
    inp: *const f32,
    frame_count: usize,
    vol_l: f32,
    vol_r: f32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_f32_vol_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar::mix_f32_vol_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
}

/// Scales interleaved stereo `f32` audio by linearly ramping per-frame volumes
/// `(vol_l + i * inc_l, vol_r + i * inc_r)` and accumulates into or overwrites `out`.
///
/// # Safety
/// If `frame_count > 0`, `out` and `inp` must be valid for `2 * frame_count`
/// `f32` elements and must not overlap unless `out == inp`.
#[unsafe(no_mangle)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn ap_rs_mix_f32_vol_ramp_stereo(
    out: *mut f32,
    inp: *const f32,
    frame_count: usize,
    vol_l: f32,
    vol_r: f32,
    inc_l: f32,
    inc_r: f32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_f32_vol_ramp_stereo(
            out,
            inp,
            frame_count,
            vol_l,
            vol_r,
            inc_l,
            inc_r,
            accumulate,
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar::mix_f32_vol_ramp_stereo(
            out,
            inp,
            frame_count,
            vol_l,
            vol_r,
            inc_l,
            inc_r,
            accumulate,
        );
    }
}

/// Scales interleaved multi-channel `f32` audio by constant per-channel volumes
/// `vols[0..channels]` and accumulates into or overwrites `out`.
///
/// # Safety
/// If `frame_count > 0 && channels > 0`, `out` and `inp` must be valid for
/// `frame_count * channels` `f32` elements, and `vols` must be valid for
/// `channels` `f32` elements.
#[unsafe(no_mangle)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn ap_rs_mix_f32_vol_multi(
    out: *mut f32,
    inp: *const f32,
    frame_count: usize,
    channels: usize,
    vols: *const f32,
    accumulate: bool,
) {
    if frame_count == 0 || channels == 0 || out.is_null() || inp.is_null() || vols.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_f32_vol_multi(out, inp, frame_count, channels, vols, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar::mix_f32_vol_multi(out, inp, frame_count, channels, vols, accumulate);
    }
}

/// Scales interleaved multi-channel `f32` audio by linearly ramping per-channel
/// volumes `vols[c] + f * incs[c]` and accumulates into or overwrites `out`.
/// Does not mutate `vols`.
///
/// # Safety
/// If `frame_count > 0 && channels > 0`, `out` and `inp` must be valid for
/// `frame_count * channels` `f32` elements, and `vols`/`incs` must be valid for
/// `channels` `f32` elements.
#[unsafe(no_mangle)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn ap_rs_mix_f32_vol_ramp_multi(
    out: *mut f32,
    inp: *const f32,
    frame_count: usize,
    channels: usize,
    vols: *const f32,
    incs: *const f32,
    accumulate: bool,
) {
    if frame_count == 0
        || channels == 0
        || out.is_null()
        || inp.is_null()
        || vols.is_null()
        || incs.is_null()
    {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_f32_vol_ramp_multi(out, inp, frame_count, channels, vols, incs, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar::mix_f32_vol_ramp_multi(out, inp, frame_count, channels, vols, incs, accumulate);
    }
}

/// Averages all `channels` of each input frame and accumulates the result scaled
/// by ramping `aux_vol + f * aux_inc` into the mono auxiliary buffer `aux`.
///
/// # Safety
/// If `frame_count > 0 && channels > 0`, `aux` must be valid for `frame_count`
/// `f32` elements and `inp` must be valid for `frame_count * channels` `f32` elements.
#[unsafe(no_mangle)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn ap_rs_mix_f32_aux(
    aux: *mut f32,
    inp: *const f32,
    frame_count: usize,
    channels: usize,
    aux_vol: f32,
    aux_inc: f32,
) {
    if frame_count == 0 || channels == 0 || aux.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_f32_aux(aux, inp, frame_count, channels, aux_vol, aux_inc);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar::mix_f32_aux(aux, inp, frame_count, channels, aux_vol, aux_inc);
    }
}

/// Scales interleaved stereo `f32` audio by `(vol_l, vol_r)`, converts to clamped
/// `i16` (matching `clamp16_from_float`, rounding ties away from zero), and either
/// saturating-accumulates into (`accumulate == true`) or overwrites `out`.
///
/// # Safety
/// If `frame_count > 0`, `out` must be valid for `2 * frame_count` `i16` elements
/// and `inp` must be valid for `2 * frame_count` `f32` elements.
#[unsafe(no_mangle)]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn ap_rs_mix_f32_vol_clamp_stereo(
    out: *mut i16,
    inp: *const f32,
    frame_count: usize,
    vol_l: f32,
    vol_r: f32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_f32_vol_clamp_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar::mix_f32_vol_clamp_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen_signal(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                // Deterministic values in [-1.5, 1.5]
                ((s as f32) / (u32::MAX as f32)) * 3.0 - 1.5
            })
            .collect()
    }

    fn assert_f32_slice_near(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= tol,
                "{ctx} idx {i}: actual={a} expected={e} diff={diff} > tol={tol}"
            );
        }
    }

    #[test]
    fn test_zero_frames_and_null_guards() {
        let mut out_f = [1.25f32, -2.5];
        let mut out_i = [123i16, -456];
        let inp = [0.5f32, -0.5];
        let vols = [0.8f32, 0.4];
        let incs = [0.01f32, -0.01];

        ap_rs_mix_f32_vol_stereo(out_f.as_mut_ptr(), inp.as_ptr(), 0, 0.5, 0.5, false);
        ap_rs_mix_f32_vol_ramp_stereo(
            out_f.as_mut_ptr(),
            inp.as_ptr(),
            0,
            0.5,
            0.5,
            0.1,
            0.1,
            true,
        );
        ap_rs_mix_f32_vol_multi(out_f.as_mut_ptr(), inp.as_ptr(), 0, 2, vols.as_ptr(), false);
        ap_rs_mix_f32_vol_multi(out_f.as_mut_ptr(), inp.as_ptr(), 1, 0, vols.as_ptr(), false);
        ap_rs_mix_f32_vol_ramp_multi(
            out_f.as_mut_ptr(),
            inp.as_ptr(),
            0,
            2,
            vols.as_ptr(),
            incs.as_ptr(),
            true,
        );
        ap_rs_mix_f32_aux(out_f.as_mut_ptr(), inp.as_ptr(), 0, 2, 0.5, 0.01);
        ap_rs_mix_f32_aux(out_f.as_mut_ptr(), inp.as_ptr(), 1, 0, 0.5, 0.01);
        ap_rs_mix_f32_vol_clamp_stereo(out_i.as_mut_ptr(), inp.as_ptr(), 0, 0.5, 0.5, false);

        // Null pointer guards
        ap_rs_mix_f32_vol_stereo(core::ptr::null_mut(), inp.as_ptr(), 4, 1.0, 1.0, false);
        ap_rs_mix_f32_vol_stereo(out_f.as_mut_ptr(), core::ptr::null(), 4, 1.0, 1.0, false);
        ap_rs_mix_f32_vol_multi(
            out_f.as_mut_ptr(),
            inp.as_ptr(),
            4,
            2,
            core::ptr::null(),
            false,
        );
        ap_rs_mix_f32_vol_ramp_multi(
            out_f.as_mut_ptr(),
            inp.as_ptr(),
            4,
            2,
            vols.as_ptr(),
            core::ptr::null(),
            false,
        );
        ap_rs_mix_f32_aux(core::ptr::null_mut(), inp.as_ptr(), 4, 2, 0.5, 0.0);
        ap_rs_mix_f32_vol_clamp_stereo(core::ptr::null_mut(), inp.as_ptr(), 4, 1.0, 1.0, false);

        assert_eq!(out_f, [1.25, -2.5]);
        assert_eq!(out_i, [123, -456]);
    }

    #[test]
    fn test_vol_stereo_overwrite_and_accumulate() {
        for &frames in &[1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17, 63, 129] {
            let inp = gen_signal(frames * 2, 10 + frames as u32);
            let init = gen_signal(frames * 2, 200 + frames as u32);
            let (vl, vr) = (0.75f32, 0.35f32);

            for &accum in &[false, true] {
                let mut actual = init.clone();
                let mut expected = init.clone();
                ap_rs_mix_f32_vol_stereo(
                    actual.as_mut_ptr(),
                    inp.as_ptr(),
                    frames,
                    vl,
                    vr,
                    accum,
                );
                unsafe {
                    scalar::mix_f32_vol_stereo(
                        expected.as_mut_ptr(),
                        inp.as_ptr(),
                        frames,
                        vl,
                        vr,
                        accum,
                    );
                }
                assert_f32_slice_near(
                    &actual,
                    &expected,
                    1e-6,
                    &format!("vol_stereo frames={frames} accum={accum}"),
                );
            }
        }
    }

    #[test]
    fn test_vol_ramp_stereo_equivalence_and_convergence() {
        for &frames in &[1usize, 2, 3, 7, 8, 9, 15, 17, 64, 257] {
            let inp = gen_signal(frames * 2, 300 + frames as u32);
            let init = gen_signal(frames * 2, 400 + frames as u32);
            let (vol_l, vol_r) = (0.1f32, 0.9f32);
            let inc_l = (0.9 - 0.1) / (frames as f32);
            let inc_r = (0.1 - 0.9) / (frames as f32);

            for &accum in &[false, true] {
                let mut actual = init.clone();
                let mut expected = init.clone();
                ap_rs_mix_f32_vol_ramp_stereo(
                    actual.as_mut_ptr(),
                    inp.as_ptr(),
                    frames,
                    vol_l,
                    vol_r,
                    inc_l,
                    inc_r,
                    accum,
                );
                unsafe {
                    scalar::mix_f32_vol_ramp_stereo(
                        expected.as_mut_ptr(),
                        inp.as_ptr(),
                        frames,
                        vol_l,
                        vol_r,
                        inc_l,
                        inc_r,
                        accum,
                    );
                }
                assert_f32_slice_near(
                    &actual,
                    &expected,
                    1e-5,
                    &format!("vol_ramp_stereo frames={frames} accum={accum}"),
                );
            }
        }

        // Explicit ramp convergence check on unit impulse stream [1.0, 1.0, ...]
        let frames = 100usize;
        let inp = vec![1.0f32; frames * 2];
        let mut out = vec![0.0f32; frames * 2];
        let inc_l = 1.0f32 / (frames as f32);
        let inc_r = -1.0f32 / (frames as f32);
        ap_rs_mix_f32_vol_ramp_stereo(
            out.as_mut_ptr(),
            inp.as_ptr(),
            frames,
            0.0,
            1.0,
            inc_l,
            inc_r,
            false,
        );
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[(frames - 1) * 2] - 0.99).abs() < 1e-4);
        assert!((out[(frames - 1) * 2 + 1] - 0.01).abs() < 1e-4);
    }

    #[test]
    fn test_vol_multi_channels_and_frames() {
        for &ch in &[1usize, 2, 3, 4, 5, 6, 7, 8, 12, 16, 36] {
            let vols: Vec<f32> = (0..ch).map(|c| 0.15 + 0.07 * (c as f32)).collect();
            for &frames in &[1usize, 2, 3, 4, 5, 7, 8, 15, 17, 33] {
                let inp = gen_signal(frames * ch, (ch * 100 + frames) as u32);
                let init = gen_signal(frames * ch, (ch * 200 + frames) as u32);
                for &accum in &[false, true] {
                    let mut actual = init.clone();
                    let mut expected = init.clone();
                    ap_rs_mix_f32_vol_multi(
                        actual.as_mut_ptr(),
                        inp.as_ptr(),
                        frames,
                        ch,
                        vols.as_ptr(),
                        accum,
                    );
                    unsafe {
                        scalar::mix_f32_vol_multi(
                            expected.as_mut_ptr(),
                            inp.as_ptr(),
                            frames,
                            ch,
                            vols.as_ptr(),
                            accum,
                        );
                    }
                    assert_f32_slice_near(
                        &actual,
                        &expected,
                        1e-5,
                        &format!("vol_multi ch={ch} frames={frames} accum={accum}"),
                    );
                }
            }
        }
    }

    #[test]
    fn test_vol_ramp_multi_channels_and_convergence() {
        for &ch in &[1usize, 2, 3, 4, 6, 8, 12, 36] {
            let vols: Vec<f32> = (0..ch).map(|c| 0.1 * ((c % 5) as f32)).collect();
            let vols_snapshot = vols.clone();
            for &frames in &[1usize, 2, 3, 5, 8, 17, 65] {
                let incs: Vec<f32> = (0..ch)
                    .map(|c| (0.8 - vols[c]) / (frames as f32))
                    .collect();
                let inp = gen_signal(frames * ch, (ch * 300 + frames) as u32);
                let init = gen_signal(frames * ch, (ch * 400 + frames) as u32);
                for &accum in &[false, true] {
                    let mut actual = init.clone();
                    let mut expected = init.clone();
                    ap_rs_mix_f32_vol_ramp_multi(
                        actual.as_mut_ptr(),
                        inp.as_ptr(),
                        frames,
                        ch,
                        vols.as_ptr(),
                        incs.as_ptr(),
                        accum,
                    );
                    unsafe {
                        scalar::mix_f32_vol_ramp_multi(
                            expected.as_mut_ptr(),
                            inp.as_ptr(),
                            frames,
                            ch,
                            vols.as_ptr(),
                            incs.as_ptr(),
                            accum,
                        );
                    }
                    assert_eq!(vols, vols_snapshot, "vols must not be mutated");
                    assert_f32_slice_near(
                        &actual,
                        &expected,
                        1e-4,
                        &format!("vol_ramp_multi ch={ch} frames={frames} accum={accum}"),
                    );
                }
            }
        }
    }

    #[test]
    fn test_aux_send_constant_and_ramp() {
        for &ch in &[1usize, 2, 3, 4, 6, 8, 12] {
            for &frames in &[1usize, 2, 3, 4, 5, 15, 16, 17, 65] {
                let inp = gen_signal(frames * ch, (ch * 500 + frames) as u32);
                let init_aux = gen_signal(frames, (ch * 600 + frames) as u32);

                for &(aux_vol, aux_inc) in &[(0.5f32, 0.0f32), (0.1f32, 0.8 / (frames as f32))] {
                    let mut actual = init_aux.clone();
                    let mut expected = init_aux.clone();
                    ap_rs_mix_f32_aux(
                        actual.as_mut_ptr(),
                        inp.as_ptr(),
                        frames,
                        ch,
                        aux_vol,
                        aux_inc,
                    );
                    unsafe {
                        scalar::mix_f32_aux(
                            expected.as_mut_ptr(),
                            inp.as_ptr(),
                            frames,
                            ch,
                            aux_vol,
                            aux_inc,
                        );
                    }
                    assert_f32_slice_near(
                        &actual,
                        &expected,
                        1e-4,
                        &format!("aux ch={ch} frames={frames} inc={aux_inc}"),
                    );
                }
            }
        }
    }

    #[test]
    fn test_vol_clamp_stereo_boundaries_and_saturation() {
        // Boundary & rounding cases:
        //  -1.0 -> -32768, 1.0 -> 32767, 0.0 -> 0
        //  +2.5 -> 32767, -2.5 -> -32768
        //  0.5 / 32768 -> +1 (ties away from zero), -0.5 / 32768 -> -1
        //  0.49999997 / 32768 -> 0, NaN -> 0, +inf -> 32767, -inf -> -32768
        let inp = [
            -1.0f32,
            1.0,
            0.0,
            -0.0,
            2.5,
            -2.5,
            0.5 / 32768.0,
            -0.5 / 32768.0,
            0.49999997 / 32768.0,
            -0.49999997 / 32768.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5,
        ];
        let frames = inp.len() / 2;
        let mut out = vec![0i16; inp.len()];
        ap_rs_mix_f32_vol_clamp_stereo(out.as_mut_ptr(), inp.as_ptr(), frames, 1.0, 1.0, false);
        assert_eq!(
            out,
            vec![
                -32768, 32767, 0, 0, 32767, -32768, 1, -1, 0, 0, 0, 32767, -32768, 16384
            ]
        );

        // Saturating accumulation check
        let inp_sat = [0.75f32, -0.75, 0.5, -0.5, 0.25, -0.25, 1.0, -1.0, 0.1, -0.1];
        let init_sat = [
            30000i16, -30000, 1000, -1000, 32760, -32760, 100, -100, 0, 0,
        ];
        let mut actual = init_sat;
        let mut expected = init_sat;
        ap_rs_mix_f32_vol_clamp_stereo(
            actual.as_mut_ptr(),
            inp_sat.as_ptr(),
            inp_sat.len() / 2,
            1.0,
            1.0,
            true,
        );
        unsafe {
            scalar::mix_f32_vol_clamp_stereo(
                expected.as_mut_ptr(),
                inp_sat.as_ptr(),
                inp_sat.len() / 2,
                1.0,
                1.0,
                true,
            );
        }
        assert_eq!(actual, expected);
        assert_eq!(actual[0], i16::MAX);
        assert_eq!(actual[1], i16::MIN);
        assert_eq!(actual[4], i16::MAX);
        assert_eq!(actual[5], i16::MIN);

        // Equivalence across odd/even lengths with random signals
        for &frames in &[1usize, 2, 3, 7, 8, 9, 15, 16, 17, 65] {
            let sig = gen_signal(frames * 2, 700 + frames as u32);
            let base: Vec<i16> = gen_signal(frames * 2, 800 + frames as u32)
                .into_iter()
                .map(|x| clamp16_from_float(x * 0.5))
                .collect();
            for &accum in &[false, true] {
                let mut act = base.clone();
                let mut exp = base.clone();
                ap_rs_mix_f32_vol_clamp_stereo(
                    act.as_mut_ptr(),
                    sig.as_ptr(),
                    frames,
                    0.85,
                    0.65,
                    accum,
                );
                unsafe {
                    scalar::mix_f32_vol_clamp_stereo(
                        exp.as_mut_ptr(),
                        sig.as_ptr(),
                        frames,
                        0.85,
                        0.65,
                        accum,
                    );
                }
                assert_eq!(act, exp, "vol_clamp_stereo frames={frames} accum={accum}");
            }
        }
    }
}
