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

//! Fixed-point `i16` / Q4.12 / Q4.27 audio mixing primitives for `libaudioprocessing`.
//!
//! Matches AOSP `AudioMixerOps.h` (`MixMul`, `MixAccum`, `MIXTYPE_*`), `AudioMixerBase.cpp`
//! (`track__16BitsStereo`, `track__16BitsMono`, `process__oneTrack16BitsStereoNoResampling`),
//! and `audio_utils/primitives.h` (`mulAddRL`, `clamp16`, `memcpy_to_i16_from_q4_27`).
//!
//! # Fixed-Point Formats
//! - Input `i16` samples: **Q0.15** signed (`[-32768, 32767]`).
//! - Output `i32` mix / aux accumulators: **Q4.27** signed (4 integer guard bits + 27 fractional).
//! - Constant volumes (`*_vol_*`): **U4.12** stored in `i32` (`UNITY_GAIN_INT = 0x1000 = 4096`).
//! - Ramped volumes & increments (`*_ramp_*`, `*_aux`): **U4.28** stored in `i32`
//!   (`0x1000_0000` = 1.0); shifted arithmetically right by 16 (`vol >> 16`) per frame to U4.12.
//! - `Q4.27 -> Q0.15` conversion: arithmetic right shift by 12 (`sample >> 12`, truncation toward
//!   `-inf`, matching `memcpy_to_i16_from_q4_27`) followed by saturation to `[-32768, 32767]`.

/// Unity gain in U4.12 fixed-point (`AudioMixerBase::UNITY_GAIN_INT`).
pub const UNITY_GAIN_U4_12: i32 = 0x1000;

/// Unity gain in U4.28 fixed-point (`UNITY_GAIN_INT << 16`).
pub const UNITY_GAIN_U4_28: i32 = 0x1000_0000;

/// Saturate a signed 32-bit sample to `i16` range `[-32768, 32767]`.
/// Matches `clamp16(int32_t)` in `audio_utils/primitives.h`.
#[inline(always)]
pub fn clamp16(sample: i32) -> i16 {
    if sample > i16::MAX as i32 {
        i16::MAX
    } else if sample < i16::MIN as i32 {
        i16::MIN
    } else {
        sample as i16
    }
}

/// Convert a signed Q4.27 `i32` sample to Q0.15 `i16` with truncation and saturation.
/// Matches `clamp16(sample >> 12)` in `memcpy_to_i16_from_q4_27`.
#[inline(always)]
pub fn clamp16_from_q4_27(sample: i32) -> i16 {
    clamp16(sample >> 12)
}

/// Multiply Q0.15 `i16` sample by U4.12 volume into Q4.27 `i32`.
/// Matches `MixMul<int32_t, int16_t, int16_t>` / `mulRL`.
#[inline(always)]
fn mix_mul_i32_from_i16_u4_12(sample: i16, vol_u4_12: i32) -> i32 {
    (sample as i32).wrapping_mul(vol_u4_12)
}

/// Multiply Q0.15 `i16` sample by U4.28 volume into Q4.27 `i32`.
/// Matches `MixMul<int32_t, int16_t, int32_t>`.
#[inline(always)]
fn mix_mul_i32_from_i16_u4_28(sample: i16, vol_u4_28: i32) -> i32 {
    (sample as i32).wrapping_mul(vol_u4_28 >> 16)
}

/// Multiply Q0.15 `i16` sample by U4.12 volume into saturated Q0.15 `i16`.
/// Matches `MixMul<int16_t, int16_t, int16_t>`.
#[inline(always)]
fn mix_mul_i16_from_i16_u4_12(sample: i16, vol_u4_12: i32) -> i16 {
    clamp16_from_q4_27(mix_mul_i32_from_i16_u4_12(sample, vol_u4_12))
}

/// Multiply Q0.15 `i16` sample by U4.28 volume into saturated Q0.15 `i16`.
/// Matches `MixMul<int16_t, int16_t, int32_t>`.
#[inline(always)]
fn mix_mul_i16_from_i16_u4_28(sample: i16, vol_u4_28: i32) -> i16 {
    clamp16_from_q4_27(mix_mul_i32_from_i16_u4_28(sample, vol_u4_28))
}

// ============================================================================
// Portable Scalar Implementations (also used as tails for NEON loops)
// ============================================================================

#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_vol_stereo(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                let l = *inp.add(idx);
                let r = *inp.add(idx + 1);
                let ol = out.add(idx);
                let or = out.add(idx + 1);
                *ol = (*ol).wrapping_add(mix_mul_i32_from_i16_u4_12(l, vol_l));
                *or = (*or).wrapping_add(mix_mul_i32_from_i16_u4_12(r, vol_r));
            }
        }
    } else {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                let l = *inp.add(idx);
                let r = *inp.add(idx + 1);
                *out.add(idx) = mix_mul_i32_from_i16_u4_12(l, vol_l);
                *out.add(idx + 1) = mix_mul_i32_from_i16_u4_12(r, vol_r);
            }
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_ramp_stereo(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    mut vol_l: i32,
    mut vol_r: i32,
    inc_l: i32,
    inc_r: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                let l = *inp.add(idx);
                let r = *inp.add(idx + 1);
                let ol = out.add(idx);
                let or = out.add(idx + 1);
                *ol = (*ol).wrapping_add(mix_mul_i32_from_i16_u4_28(l, vol_l));
                *or = (*or).wrapping_add(mix_mul_i32_from_i16_u4_28(r, vol_r));
            }
            vol_l = vol_l.wrapping_add(inc_l);
            vol_r = vol_r.wrapping_add(inc_r);
        }
    } else {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                let l = *inp.add(idx);
                let r = *inp.add(idx + 1);
                *out.add(idx) = mix_mul_i32_from_i16_u4_28(l, vol_l);
                *out.add(idx + 1) = mix_mul_i32_from_i16_u4_28(r, vol_r);
            }
            vol_l = vol_l.wrapping_add(inc_l);
            vol_r = vol_r.wrapping_add(inc_r);
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i16_vol_stereo(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                let l = mix_mul_i16_from_i16_u4_12(*inp.add(idx), vol_l);
                let r = mix_mul_i16_from_i16_u4_12(*inp.add(idx + 1), vol_r);
                let ol = out.add(idx);
                let or = out.add(idx + 1);
                *ol = (*ol).saturating_add(l);
                *or = (*or).saturating_add(r);
            }
        }
    } else {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                *out.add(idx) = mix_mul_i16_from_i16_u4_12(*inp.add(idx), vol_l);
                *out.add(idx + 1) = mix_mul_i16_from_i16_u4_12(*inp.add(idx + 1), vol_r);
            }
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i16_ramp_stereo(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    mut vol_l: i32,
    mut vol_r: i32,
    inc_l: i32,
    inc_r: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                let l = mix_mul_i16_from_i16_u4_28(*inp.add(idx), vol_l);
                let r = mix_mul_i16_from_i16_u4_28(*inp.add(idx + 1), vol_r);
                let ol = out.add(idx);
                let or = out.add(idx + 1);
                *ol = (*ol).saturating_add(l);
                *or = (*or).saturating_add(r);
            }
            vol_l = vol_l.wrapping_add(inc_l);
            vol_r = vol_r.wrapping_add(inc_r);
        }
    } else {
        for i in 0..frame_count {
            let idx = i * 2;
            unsafe {
                *out.add(idx) = mix_mul_i16_from_i16_u4_28(*inp.add(idx), vol_l);
                *out.add(idx + 1) = mix_mul_i16_from_i16_u4_28(*inp.add(idx + 1), vol_r);
            }
            vol_l = vol_l.wrapping_add(inc_l);
            vol_r = vol_r.wrapping_add(inc_r);
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_vol_mono_expand(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..frame_count {
            unsafe {
                let s = *inp.add(i);
                let ol = out.add(i * 2);
                let or = out.add(i * 2 + 1);
                *ol = (*ol).wrapping_add(mix_mul_i32_from_i16_u4_12(s, vol_l));
                *or = (*or).wrapping_add(mix_mul_i32_from_i16_u4_12(s, vol_r));
            }
        }
    } else {
        for i in 0..frame_count {
            unsafe {
                let s = *inp.add(i);
                *out.add(i * 2) = mix_mul_i32_from_i16_u4_12(s, vol_l);
                *out.add(i * 2 + 1) = mix_mul_i32_from_i16_u4_12(s, vol_r);
            }
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_ramp_mono_expand(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    mut vol_l: i32,
    mut vol_r: i32,
    inc_l: i32,
    inc_r: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..frame_count {
            unsafe {
                let s = *inp.add(i);
                let ol = out.add(i * 2);
                let or = out.add(i * 2 + 1);
                *ol = (*ol).wrapping_add(mix_mul_i32_from_i16_u4_28(s, vol_l));
                *or = (*or).wrapping_add(mix_mul_i32_from_i16_u4_28(s, vol_r));
            }
            vol_l = vol_l.wrapping_add(inc_l);
            vol_r = vol_r.wrapping_add(inc_r);
        }
    } else {
        for i in 0..frame_count {
            unsafe {
                let s = *inp.add(i);
                *out.add(i * 2) = mix_mul_i32_from_i16_u4_28(s, vol_l);
                *out.add(i * 2 + 1) = mix_mul_i32_from_i16_u4_28(s, vol_r);
            }
            vol_l = vol_l.wrapping_add(inc_l);
            vol_r = vol_r.wrapping_add(inc_r);
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_vol_multi(
    out: *mut i32,
    inp: *const i16,
    sample_count: usize,
    vol: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..sample_count {
            unsafe {
                let o = out.add(i);
                *o = (*o).wrapping_add(mix_mul_i32_from_i16_u4_12(*inp.add(i), vol));
            }
        }
    } else {
        for i in 0..sample_count {
            unsafe {
                *out.add(i) = mix_mul_i32_from_i16_u4_12(*inp.add(i), vol);
            }
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_ramp_multi(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    mut vol: i32,
    inc: i32,
    accumulate: bool,
) {
    if accumulate {
        for f in 0..frame_count {
            let g = vol >> 16;
            let base = f * channels;
            for c in 0..channels {
                unsafe {
                    let o = out.add(base + c);
                    *o = (*o).wrapping_add((*inp.add(base + c) as i32).wrapping_mul(g));
                }
            }
            vol = vol.wrapping_add(inc);
        }
    } else {
        for f in 0..frame_count {
            let g = vol >> 16;
            let base = f * channels;
            for c in 0..channels {
                unsafe {
                    *out.add(base + c) = (*inp.add(base + c) as i32).wrapping_mul(g);
                }
            }
            vol = vol.wrapping_add(inc);
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i16_vol_multi(
    out: *mut i16,
    inp: *const i16,
    sample_count: usize,
    vol: i32,
    accumulate: bool,
) {
    if accumulate {
        for i in 0..sample_count {
            unsafe {
                let o = out.add(i);
                *o = (*o).saturating_add(mix_mul_i16_from_i16_u4_12(*inp.add(i), vol));
            }
        }
    } else {
        for i in 0..sample_count {
            unsafe {
                *out.add(i) = mix_mul_i16_from_i16_u4_12(*inp.add(i), vol);
            }
        }
    }
}

#[inline(always)]
unsafe fn scalar_mix_i16_to_i16_ramp_multi(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    mut vol: i32,
    inc: i32,
    accumulate: bool,
) {
    if accumulate {
        for f in 0..frame_count {
            let g = vol >> 16;
            let base = f * channels;
            for c in 0..channels {
                unsafe {
                    let scaled = clamp16_from_q4_27((*inp.add(base + c) as i32).wrapping_mul(g));
                    let o = out.add(base + c);
                    *o = (*o).saturating_add(scaled);
                }
            }
            vol = vol.wrapping_add(inc);
        }
    } else {
        for f in 0..frame_count {
            let g = vol >> 16;
            let base = f * channels;
            for c in 0..channels {
                unsafe {
                    *out.add(base + c) =
                        clamp16_from_q4_27((*inp.add(base + c) as i32).wrapping_mul(g));
                }
            }
            vol = vol.wrapping_add(inc);
        }
    }
}

/// Scalar aux accumulation matching `AudioMixerOps.h`:
/// `auxaccum = sum_c(in[c] << 12); auxaccum /= channels; *aux += (auxaccum >> 12) * (va >> 16);`
#[inline(always)]
unsafe fn scalar_mix_i16_to_i32_aux(
    aux: *mut i32,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    mut aux_vol: i32,
    aux_inc: i32,
) {
    match channels {
        1 => {
            for f in 0..frame_count {
                unsafe {
                    let s = *inp.add(f) as i32;
                    let a = aux.add(f);
                    *a = (*a).wrapping_add(s.wrapping_mul(aux_vol >> 16));
                }
                aux_vol = aux_vol.wrapping_add(aux_inc);
            }
        }
        2 => {
            for f in 0..frame_count {
                unsafe {
                    let l = *inp.add(f * 2) as i32;
                    let r = *inp.add(f * 2 + 1) as i32;
                    let avg = (l + r) >> 1;
                    let a = aux.add(f);
                    *a = (*a).wrapping_add(avg.wrapping_mul(aux_vol >> 16));
                }
                aux_vol = aux_vol.wrapping_add(aux_inc);
            }
        }
        4 => {
            for f in 0..frame_count {
                let base = f * 4;
                unsafe {
                    let sum = *inp.add(base) as i32
                        + *inp.add(base + 1) as i32
                        + *inp.add(base + 2) as i32
                        + *inp.add(base + 3) as i32;
                    let avg = sum >> 2;
                    let a = aux.add(f);
                    *a = (*a).wrapping_add(avg.wrapping_mul(aux_vol >> 16));
                }
                aux_vol = aux_vol.wrapping_add(aux_inc);
            }
        }
        _ => {
            let ch_i64 = channels as i64;
            for f in 0..frame_count {
                let base = f * channels;
                let mut sum: i64 = 0;
                for c in 0..channels {
                    unsafe {
                        sum += *inp.add(base + c) as i64;
                    }
                }
                // Matches `MixAccum<int32_t, int16_t>` (`value << 12`), `/ NCHAN`, then `>> 12`
                // without risking 32-bit intermediate overflow for channels >= 16.
                let avg = (((sum << 12) / ch_i64) >> 12) as i32;
                unsafe {
                    let a = aux.add(f);
                    *a = (*a).wrapping_add(avg.wrapping_mul(aux_vol >> 16));
                }
                aux_vol = aux_vol.wrapping_add(aux_inc);
            }
        }
    }
}

#[inline(always)]
unsafe fn scalar_clamp_i32_q4_27_to_i16(out: *mut i16, inp: *const i32, sample_count: usize) {
    for i in 0..sample_count {
        unsafe {
            *out.add(i) = clamp16_from_q4_27(*inp.add(i));
        }
    }
}

// ============================================================================
// AArch64 NEON Implementations (ARMv9.2 Cortex-A720 / Cortex-X4)
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use core::arch::aarch64::*;

    #[inline(always)]
    fn fits_i16(v: i32) -> bool {
        (v as i16) as i32 == v
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_vol_stereo(
        out: *mut i32,
        inp: *const i16,
        frame_count: usize,
        vol_l: i32,
        vol_r: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if fits_i16(vol_l) && fits_i16(vol_r) {
            let vl16 = vol_l as i16;
            let vr16 = vol_r as i16;
            let vol_arr: [i16; 8] = [vl16, vr16, vl16, vr16, vl16, vr16, vl16, vr16];
            unsafe {
                let v_vol = vld1q_s16(vol_arr.as_ptr());
                let v_vol_lo = vget_low_s16(v_vol);

                if accumulate {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let acc0 = vld1q_s32(out.add(off));
                        let acc1 = vld1q_s32(out.add(off + 4));
                        let res0 = vmlal_s16(acc0, vget_low_s16(vin), v_vol_lo);
                        let res1 = vmlal_high_s16(acc1, vin, v_vol);
                        vst1q_s32(out.add(off), res0);
                        vst1q_s32(out.add(off + 4), res1);
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let res0 = vmull_s16(vget_low_s16(vin), v_vol_lo);
                        let res1 = vmull_high_s16(vin, v_vol);
                        vst1q_s32(out.add(off), res0);
                        vst1q_s32(out.add(off + 4), res1);
                        i += 4;
                    }
                }
            }
        } else {
            let vol_arr: [i32; 4] = [vol_l, vol_r, vol_l, vol_r];
            unsafe {
                let v_vol = vld1q_s32(vol_arr.as_ptr());
                if accumulate {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let s0 = vmovl_s16(vget_low_s16(vin));
                        let s1 = vmovl_high_s16(vin);
                        let res0 = vmlaq_s32(vld1q_s32(out.add(off)), s0, v_vol);
                        let res1 = vmlaq_s32(vld1q_s32(out.add(off + 4)), s1, v_vol);
                        vst1q_s32(out.add(off), res0);
                        vst1q_s32(out.add(off + 4), res1);
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let s0 = vmovl_s16(vget_low_s16(vin));
                        let s1 = vmovl_high_s16(vin);
                        vst1q_s32(out.add(off), vmulq_s32(s0, v_vol));
                        vst1q_s32(out.add(off + 4), vmulq_s32(s1, v_vol));
                        i += 4;
                    }
                }
            }
        }

        if i < frame_count {
            unsafe {
                scalar_mix_i16_to_i32_vol_stereo(
                    out.add(i * 2),
                    inp.add(i * 2),
                    frame_count - i,
                    vol_l,
                    vol_r,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_ramp_stereo(
        out: *mut i32,
        inp: *const i16,
        frame_count: usize,
        vol_l: i32,
        vol_r: i32,
        inc_l: i32,
        inc_r: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if frame_count >= 4 {
            let v0_arr: [i32; 4] = [
                vol_l,
                vol_r,
                vol_l.wrapping_add(inc_l),
                vol_r.wrapping_add(inc_r),
            ];
            let v1_arr: [i32; 4] = [
                vol_l.wrapping_add(inc_l.wrapping_mul(2)),
                vol_r.wrapping_add(inc_r.wrapping_mul(2)),
                vol_l.wrapping_add(inc_l.wrapping_mul(3)),
                vol_r.wrapping_add(inc_r.wrapping_mul(3)),
            ];
            let step_arr: [i32; 4] = [
                inc_l.wrapping_mul(4),
                inc_r.wrapping_mul(4),
                inc_l.wrapping_mul(4),
                inc_r.wrapping_mul(4),
            ];

            unsafe {
                let mut v_vol0 = vld1q_s32(v0_arr.as_ptr());
                let mut v_vol1 = vld1q_s32(v1_arr.as_ptr());
                let v_step = vld1q_s32(step_arr.as_ptr());

                if accumulate {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let s0 = vmovl_s16(vget_low_s16(vin));
                        let s1 = vmovl_high_s16(vin);
                        let g0 = vshrq_n_s32::<16>(v_vol0);
                        let g1 = vshrq_n_s32::<16>(v_vol1);
                        let res0 = vmlaq_s32(vld1q_s32(out.add(off)), s0, g0);
                        let res1 = vmlaq_s32(vld1q_s32(out.add(off + 4)), s1, g1);
                        vst1q_s32(out.add(off), res0);
                        vst1q_s32(out.add(off + 4), res1);
                        v_vol0 = vaddq_s32(v_vol0, v_step);
                        v_vol1 = vaddq_s32(v_vol1, v_step);
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let s0 = vmovl_s16(vget_low_s16(vin));
                        let s1 = vmovl_high_s16(vin);
                        let g0 = vshrq_n_s32::<16>(v_vol0);
                        let g1 = vshrq_n_s32::<16>(v_vol1);
                        vst1q_s32(out.add(off), vmulq_s32(s0, g0));
                        vst1q_s32(out.add(off + 4), vmulq_s32(s1, g1));
                        v_vol0 = vaddq_s32(v_vol0, v_step);
                        v_vol1 = vaddq_s32(v_vol1, v_step);
                        i += 4;
                    }
                }
            }
        }

        if i < frame_count {
            let cur_vl = vol_l.wrapping_add(inc_l.wrapping_mul(i as i32));
            let cur_vr = vol_r.wrapping_add(inc_r.wrapping_mul(i as i32));
            unsafe {
                scalar_mix_i16_to_i32_ramp_stereo(
                    out.add(i * 2),
                    inp.add(i * 2),
                    frame_count - i,
                    cur_vl,
                    cur_vr,
                    inc_l,
                    inc_r,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i16_vol_stereo(
        out: *mut i16,
        inp: *const i16,
        frame_count: usize,
        vol_l: i32,
        vol_r: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if fits_i16(vol_l) && fits_i16(vol_r) {
            let vl16 = vol_l as i16;
            let vr16 = vol_r as i16;
            let vol_arr: [i16; 8] = [vl16, vr16, vl16, vr16, vl16, vr16, vl16, vr16];
            unsafe {
                let v_vol = vld1q_s16(vol_arr.as_ptr());
                let v_vol_lo = vget_low_s16(v_vol);

                if accumulate {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let p0 = vmull_s16(vget_low_s16(vin), v_vol_lo);
                        let p1 = vmull_high_s16(vin, v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        let prev = vld1q_s16(out.add(off));
                        vst1q_s16(out.add(off), vqaddq_s16(prev, scaled));
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let p0 = vmull_s16(vget_low_s16(vin), v_vol_lo);
                        let p1 = vmull_high_s16(vin, v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(off), scaled);
                        i += 4;
                    }
                }
            }
        } else {
            let vol_arr: [i32; 4] = [vol_l, vol_r, vol_l, vol_r];
            unsafe {
                let v_vol = vld1q_s32(vol_arr.as_ptr());
                if accumulate {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let p0 = vmulq_s32(vmovl_s16(vget_low_s16(vin)), v_vol);
                        let p1 = vmulq_s32(vmovl_high_s16(vin), v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        let prev = vld1q_s16(out.add(off));
                        vst1q_s16(out.add(off), vqaddq_s16(prev, scaled));
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let p0 = vmulq_s32(vmovl_s16(vget_low_s16(vin)), v_vol);
                        let p1 = vmulq_s32(vmovl_high_s16(vin), v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(off), scaled);
                        i += 4;
                    }
                }
            }
        }

        if i < frame_count {
            unsafe {
                scalar_mix_i16_to_i16_vol_stereo(
                    out.add(i * 2),
                    inp.add(i * 2),
                    frame_count - i,
                    vol_l,
                    vol_r,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i16_ramp_stereo(
        out: *mut i16,
        inp: *const i16,
        frame_count: usize,
        vol_l: i32,
        vol_r: i32,
        inc_l: i32,
        inc_r: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if frame_count >= 4 {
            let v0_arr: [i32; 4] = [
                vol_l,
                vol_r,
                vol_l.wrapping_add(inc_l),
                vol_r.wrapping_add(inc_r),
            ];
            let v1_arr: [i32; 4] = [
                vol_l.wrapping_add(inc_l.wrapping_mul(2)),
                vol_r.wrapping_add(inc_r.wrapping_mul(2)),
                vol_l.wrapping_add(inc_l.wrapping_mul(3)),
                vol_r.wrapping_add(inc_r.wrapping_mul(3)),
            ];
            let step_arr: [i32; 4] = [
                inc_l.wrapping_mul(4),
                inc_r.wrapping_mul(4),
                inc_l.wrapping_mul(4),
                inc_r.wrapping_mul(4),
            ];

            unsafe {
                let mut v_vol0 = vld1q_s32(v0_arr.as_ptr());
                let mut v_vol1 = vld1q_s32(v1_arr.as_ptr());
                let v_step = vld1q_s32(step_arr.as_ptr());

                if accumulate {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let p0 = vmulq_s32(vmovl_s16(vget_low_s16(vin)), vshrq_n_s32::<16>(v_vol0));
                        let p1 = vmulq_s32(vmovl_high_s16(vin), vshrq_n_s32::<16>(v_vol1));
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        let prev = vld1q_s16(out.add(off));
                        vst1q_s16(out.add(off), vqaddq_s16(prev, scaled));
                        v_vol0 = vaddq_s32(v_vol0, v_step);
                        v_vol1 = vaddq_s32(v_vol1, v_step);
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let off = i * 2;
                        let vin = vld1q_s16(inp.add(off));
                        let p0 = vmulq_s32(vmovl_s16(vget_low_s16(vin)), vshrq_n_s32::<16>(v_vol0));
                        let p1 = vmulq_s32(vmovl_high_s16(vin), vshrq_n_s32::<16>(v_vol1));
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(off), scaled);
                        v_vol0 = vaddq_s32(v_vol0, v_step);
                        v_vol1 = vaddq_s32(v_vol1, v_step);
                        i += 4;
                    }
                }
            }
        }

        if i < frame_count {
            let cur_vl = vol_l.wrapping_add(inc_l.wrapping_mul(i as i32));
            let cur_vr = vol_r.wrapping_add(inc_r.wrapping_mul(i as i32));
            unsafe {
                scalar_mix_i16_to_i16_ramp_stereo(
                    out.add(i * 2),
                    inp.add(i * 2),
                    frame_count - i,
                    cur_vl,
                    cur_vr,
                    inc_l,
                    inc_r,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_vol_mono_expand(
        out: *mut i32,
        inp: *const i16,
        frame_count: usize,
        vol_l: i32,
        vol_r: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        unsafe {
            let v_vl = vdupq_n_s32(vol_l);
            let v_vr = vdupq_n_s32(vol_r);

            if accumulate {
                while i + 4 <= frame_count {
                    let s = vmovl_s16(vld1_s16(inp.add(i)));
                    let l = vmulq_s32(s, v_vl);
                    let r = vmulq_s32(s, v_vr);
                    let p0 = vzip1q_s32(l, r);
                    let p1 = vzip2q_s32(l, r);
                    let off = i * 2;
                    vst1q_s32(out.add(off), vaddq_s32(vld1q_s32(out.add(off)), p0));
                    vst1q_s32(out.add(off + 4), vaddq_s32(vld1q_s32(out.add(off + 4)), p1));
                    i += 4;
                }
            } else {
                while i + 4 <= frame_count {
                    let s = vmovl_s16(vld1_s16(inp.add(i)));
                    let l = vmulq_s32(s, v_vl);
                    let r = vmulq_s32(s, v_vr);
                    let off = i * 2;
                    vst1q_s32(out.add(off), vzip1q_s32(l, r));
                    vst1q_s32(out.add(off + 4), vzip2q_s32(l, r));
                    i += 4;
                }
            }
        }

        if i < frame_count {
            unsafe {
                scalar_mix_i16_to_i32_vol_mono_expand(
                    out.add(i * 2),
                    inp.add(i),
                    frame_count - i,
                    vol_l,
                    vol_r,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_ramp_mono_expand(
        out: *mut i32,
        inp: *const i16,
        frame_count: usize,
        vol_l: i32,
        vol_r: i32,
        inc_l: i32,
        inc_r: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if frame_count >= 4 {
            let vl_arr: [i32; 4] = [
                vol_l,
                vol_l.wrapping_add(inc_l),
                vol_l.wrapping_add(inc_l.wrapping_mul(2)),
                vol_l.wrapping_add(inc_l.wrapping_mul(3)),
            ];
            let vr_arr: [i32; 4] = [
                vol_r,
                vol_r.wrapping_add(inc_r),
                vol_r.wrapping_add(inc_r.wrapping_mul(2)),
                vol_r.wrapping_add(inc_r.wrapping_mul(3)),
            ];
            unsafe {
                let mut v_vl = vld1q_s32(vl_arr.as_ptr());
                let mut v_vr = vld1q_s32(vr_arr.as_ptr());
                let step_l = vdupq_n_s32(inc_l.wrapping_mul(4));
                let step_r = vdupq_n_s32(inc_r.wrapping_mul(4));

                if accumulate {
                    while i + 4 <= frame_count {
                        let s = vmovl_s16(vld1_s16(inp.add(i)));
                        let l = vmulq_s32(s, vshrq_n_s32::<16>(v_vl));
                        let r = vmulq_s32(s, vshrq_n_s32::<16>(v_vr));
                        let p0 = vzip1q_s32(l, r);
                        let p1 = vzip2q_s32(l, r);
                        let off = i * 2;
                        vst1q_s32(out.add(off), vaddq_s32(vld1q_s32(out.add(off)), p0));
                        vst1q_s32(out.add(off + 4), vaddq_s32(vld1q_s32(out.add(off + 4)), p1));
                        v_vl = vaddq_s32(v_vl, step_l);
                        v_vr = vaddq_s32(v_vr, step_r);
                        i += 4;
                    }
                } else {
                    while i + 4 <= frame_count {
                        let s = vmovl_s16(vld1_s16(inp.add(i)));
                        let l = vmulq_s32(s, vshrq_n_s32::<16>(v_vl));
                        let r = vmulq_s32(s, vshrq_n_s32::<16>(v_vr));
                        let off = i * 2;
                        vst1q_s32(out.add(off), vzip1q_s32(l, r));
                        vst1q_s32(out.add(off + 4), vzip2q_s32(l, r));
                        v_vl = vaddq_s32(v_vl, step_l);
                        v_vr = vaddq_s32(v_vr, step_r);
                        i += 4;
                    }
                }
            }
        }

        if i < frame_count {
            let cur_vl = vol_l.wrapping_add(inc_l.wrapping_mul(i as i32));
            let cur_vr = vol_r.wrapping_add(inc_r.wrapping_mul(i as i32));
            unsafe {
                scalar_mix_i16_to_i32_ramp_mono_expand(
                    out.add(i * 2),
                    inp.add(i),
                    frame_count - i,
                    cur_vl,
                    cur_vr,
                    inc_l,
                    inc_r,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_vol_multi(
        out: *mut i32,
        inp: *const i16,
        sample_count: usize,
        vol: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if fits_i16(vol) {
            unsafe {
                let v_vol = vdupq_n_s16(vol as i16);
                let v_vol_lo = vget_low_s16(v_vol);
                if accumulate {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        let r0 = vmlal_s16(vld1q_s32(out.add(i)), vget_low_s16(vin), v_vol_lo);
                        let r1 = vmlal_high_s16(vld1q_s32(out.add(i + 4)), vin, v_vol);
                        vst1q_s32(out.add(i), r0);
                        vst1q_s32(out.add(i + 4), r1);
                        i += 8;
                    }
                } else {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        vst1q_s32(out.add(i), vmull_s16(vget_low_s16(vin), v_vol_lo));
                        vst1q_s32(out.add(i + 4), vmull_high_s16(vin, v_vol));
                        i += 8;
                    }
                }
            }
        } else {
            unsafe {
                let v_vol = vdupq_n_s32(vol);
                if accumulate {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        let r0 = vmlaq_s32(vld1q_s32(out.add(i)), vmovl_s16(vget_low_s16(vin)), v_vol);
                        let r1 = vmlaq_s32(vld1q_s32(out.add(i + 4)), vmovl_high_s16(vin), v_vol);
                        vst1q_s32(out.add(i), r0);
                        vst1q_s32(out.add(i + 4), r1);
                        i += 8;
                    }
                } else {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        vst1q_s32(out.add(i), vmulq_s32(vmovl_s16(vget_low_s16(vin)), v_vol));
                        vst1q_s32(out.add(i + 4), vmulq_s32(vmovl_high_s16(vin), v_vol));
                        i += 8;
                    }
                }
            }
        }

        if i < sample_count {
            unsafe {
                scalar_mix_i16_to_i32_vol_multi(
                    out.add(i),
                    inp.add(i),
                    sample_count - i,
                    vol,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_ramp_multi(
        out: *mut i32,
        inp: *const i16,
        frame_count: usize,
        channels: usize,
        mut vol: i32,
        inc: i32,
        accumulate: bool,
    ) {
        if channels == 1 {
            let mut i = 0usize;
            if frame_count >= 4 {
                let v_arr: [i32; 4] = [
                    vol,
                    vol.wrapping_add(inc),
                    vol.wrapping_add(inc.wrapping_mul(2)),
                    vol.wrapping_add(inc.wrapping_mul(3)),
                ];
                unsafe {
                    let mut v_vol = vld1q_s32(v_arr.as_ptr());
                    let v_step = vdupq_n_s32(inc.wrapping_mul(4));
                    if accumulate {
                        while i + 4 <= frame_count {
                            let s = vmovl_s16(vld1_s16(inp.add(i)));
                            let g = vshrq_n_s32::<16>(v_vol);
                            vst1q_s32(out.add(i), vmlaq_s32(vld1q_s32(out.add(i)), s, g));
                            v_vol = vaddq_s32(v_vol, v_step);
                            i += 4;
                        }
                    } else {
                        while i + 4 <= frame_count {
                            let s = vmovl_s16(vld1_s16(inp.add(i)));
                            let g = vshrq_n_s32::<16>(v_vol);
                            vst1q_s32(out.add(i), vmulq_s32(s, g));
                            v_vol = vaddq_s32(v_vol, v_step);
                            i += 4;
                        }
                    }
                }
            }
            if i < frame_count {
                let cur_v = vol.wrapping_add(inc.wrapping_mul(i as i32));
                unsafe {
                    scalar_mix_i16_to_i32_ramp_multi(
                        out.add(i),
                        inp.add(i),
                        frame_count - i,
                        1,
                        cur_v,
                        inc,
                        accumulate,
                    );
                }
            }
            return;
        }

        if channels == 2 {
            unsafe {
                mix_i16_to_i32_ramp_stereo(out, inp, frame_count, vol, vol, inc, inc, accumulate);
            }
            return;
        }

        // For multichannel >= 4, vectorize across channels per frame.
        if channels >= 4 {
            for f in 0..frame_count {
                let g = vol >> 16;
                let base = f * channels;
                let mut c = 0usize;
                unsafe {
                    let vg = vdupq_n_s32(g);
                    if accumulate {
                        while c + 4 <= channels {
                            let s = vmovl_s16(vld1_s16(inp.add(base + c)));
                            let cur = vld1q_s32(out.add(base + c));
                            vst1q_s32(out.add(base + c), vmlaq_s32(cur, s, vg));
                            c += 4;
                        }
                    } else {
                        while c + 4 <= channels {
                            let s = vmovl_s16(vld1_s16(inp.add(base + c)));
                            vst1q_s32(out.add(base + c), vmulq_s32(s, vg));
                            c += 4;
                        }
                    }
                    while c < channels {
                        let prod = (*inp.add(base + c) as i32).wrapping_mul(g);
                        let o = out.add(base + c);
                        *o = if accumulate { (*o).wrapping_add(prod) } else { prod };
                        c += 1;
                    }
                }
                vol = vol.wrapping_add(inc);
            }
            return;
        }

        unsafe {
            scalar_mix_i16_to_i32_ramp_multi(out, inp, frame_count, channels, vol, inc, accumulate);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i16_vol_multi(
        out: *mut i16,
        inp: *const i16,
        sample_count: usize,
        vol: i32,
        accumulate: bool,
    ) {
        let mut i = 0usize;
        if fits_i16(vol) {
            unsafe {
                let v_vol = vdupq_n_s16(vol as i16);
                let v_vol_lo = vget_low_s16(v_vol);
                if accumulate {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        let p0 = vmull_s16(vget_low_s16(vin), v_vol_lo);
                        let p1 = vmull_high_s16(vin, v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(i), vqaddq_s16(vld1q_s16(out.add(i)), scaled));
                        i += 8;
                    }
                } else {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        let p0 = vmull_s16(vget_low_s16(vin), v_vol_lo);
                        let p1 = vmull_high_s16(vin, v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(i), scaled);
                        i += 8;
                    }
                }
            }
        } else {
            unsafe {
                let v_vol = vdupq_n_s32(vol);
                if accumulate {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        let p0 = vmulq_s32(vmovl_s16(vget_low_s16(vin)), v_vol);
                        let p1 = vmulq_s32(vmovl_high_s16(vin), v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(i), vqaddq_s16(vld1q_s16(out.add(i)), scaled));
                        i += 8;
                    }
                } else {
                    while i + 8 <= sample_count {
                        let vin = vld1q_s16(inp.add(i));
                        let p0 = vmulq_s32(vmovl_s16(vget_low_s16(vin)), v_vol);
                        let p1 = vmulq_s32(vmovl_high_s16(vin), v_vol);
                        let scaled = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(p0), p1);
                        vst1q_s16(out.add(i), scaled);
                        i += 8;
                    }
                }
            }
        }

        if i < sample_count {
            unsafe {
                scalar_mix_i16_to_i16_vol_multi(
                    out.add(i),
                    inp.add(i),
                    sample_count - i,
                    vol,
                    accumulate,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i16_ramp_multi(
        out: *mut i16,
        inp: *const i16,
        frame_count: usize,
        channels: usize,
        mut vol: i32,
        inc: i32,
        accumulate: bool,
    ) {
        if channels == 2 {
            unsafe {
                mix_i16_to_i16_ramp_stereo(out, inp, frame_count, vol, vol, inc, inc, accumulate);
            }
            return;
        }

        if channels == 1 {
            let mut i = 0usize;
            if frame_count >= 4 {
                let v_arr: [i32; 4] = [
                    vol,
                    vol.wrapping_add(inc),
                    vol.wrapping_add(inc.wrapping_mul(2)),
                    vol.wrapping_add(inc.wrapping_mul(3)),
                ];
                unsafe {
                    let mut v_vol = vld1q_s32(v_arr.as_ptr());
                    let v_step = vdupq_n_s32(inc.wrapping_mul(4));
                    if accumulate {
                        while i + 4 <= frame_count {
                            let s = vmovl_s16(vld1_s16(inp.add(i)));
                            let p = vmulq_s32(s, vshrq_n_s32::<16>(v_vol));
                            let scaled = vqshrn_n_s32::<12>(p);
                            vst1_s16(out.add(i), vqadd_s16(vld1_s16(out.add(i)), scaled));
                            v_vol = vaddq_s32(v_vol, v_step);
                            i += 4;
                        }
                    } else {
                        while i + 4 <= frame_count {
                            let s = vmovl_s16(vld1_s16(inp.add(i)));
                            let p = vmulq_s32(s, vshrq_n_s32::<16>(v_vol));
                            vst1_s16(out.add(i), vqshrn_n_s32::<12>(p));
                            v_vol = vaddq_s32(v_vol, v_step);
                            i += 4;
                        }
                    }
                }
            }
            if i < frame_count {
                let cur_v = vol.wrapping_add(inc.wrapping_mul(i as i32));
                unsafe {
                    scalar_mix_i16_to_i16_ramp_multi(
                        out.add(i),
                        inp.add(i),
                        frame_count - i,
                        1,
                        cur_v,
                        inc,
                        accumulate,
                    );
                }
            }
            return;
        }

        if channels >= 4 {
            for f in 0..frame_count {
                let g = vol >> 16;
                let base = f * channels;
                let mut c = 0usize;
                unsafe {
                    let vg = vdupq_n_s32(g);
                    if accumulate {
                        while c + 4 <= channels {
                            let s = vmovl_s16(vld1_s16(inp.add(base + c)));
                            let scaled = vqshrn_n_s32::<12>(vmulq_s32(s, vg));
                            vst1_s16(
                                out.add(base + c),
                                vqadd_s16(vld1_s16(out.add(base + c)), scaled),
                            );
                            c += 4;
                        }
                    } else {
                        while c + 4 <= channels {
                            let s = vmovl_s16(vld1_s16(inp.add(base + c)));
                            vst1_s16(out.add(base + c), vqshrn_n_s32::<12>(vmulq_s32(s, vg)));
                            c += 4;
                        }
                    }
                    while c < channels {
                        let scaled =
                            clamp16_from_q4_27((*inp.add(base + c) as i32).wrapping_mul(g));
                        let o = out.add(base + c);
                        *o = if accumulate { (*o).saturating_add(scaled) } else { scaled };
                        c += 1;
                    }
                }
                vol = vol.wrapping_add(inc);
            }
            return;
        }

        unsafe {
            scalar_mix_i16_to_i16_ramp_multi(out, inp, frame_count, channels, vol, inc, accumulate);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_i16_to_i32_aux(
        aux: *mut i32,
        inp: *const i16,
        frame_count: usize,
        channels: usize,
        aux_vol: i32,
        aux_inc: i32,
    ) {
        let mut i = 0usize;
        if frame_count >= 4 && (channels == 1 || channels == 2 || channels == 4) {
            let va_arr: [i32; 4] = [
                aux_vol,
                aux_vol.wrapping_add(aux_inc),
                aux_vol.wrapping_add(aux_inc.wrapping_mul(2)),
                aux_vol.wrapping_add(aux_inc.wrapping_mul(3)),
            ];
            unsafe {
                let mut v_va = vld1q_s32(va_arr.as_ptr());
                let v_step = vdupq_n_s32(aux_inc.wrapping_mul(4));

                match channels {
                    1 => {
                        while i + 4 <= frame_count {
                            let s = vmovl_s16(vld1_s16(inp.add(i)));
                            let g = vshrq_n_s32::<16>(v_va);
                            let cur = vld1q_s32(aux.add(i));
                            vst1q_s32(aux.add(i), vmlaq_s32(cur, s, g));
                            v_va = vaddq_s32(v_va, v_step);
                            i += 4;
                        }
                    }
                    2 => {
                        while i + 4 <= frame_count {
                            let lr = vld2_s16(inp.add(i * 2));
                            let avg = vshrq_n_s32::<1>(vaddl_s16(lr.0, lr.1));
                            let g = vshrq_n_s32::<16>(v_va);
                            let cur = vld1q_s32(aux.add(i));
                            vst1q_s32(aux.add(i), vmlaq_s32(cur, avg, g));
                            v_va = vaddq_s32(v_va, v_step);
                            i += 4;
                        }
                    }
                    4 => {
                        while i + 4 <= frame_count {
                            let q = vld4_s16(inp.add(i * 4));
                            let s01 = vaddl_s16(q.0, q.1);
                            let s23 = vaddl_s16(q.2, q.3);
                            let avg = vshrq_n_s32::<2>(vaddq_s32(s01, s23));
                            let g = vshrq_n_s32::<16>(v_va);
                            let cur = vld1q_s32(aux.add(i));
                            vst1q_s32(aux.add(i), vmlaq_s32(cur, avg, g));
                            v_va = vaddq_s32(v_va, v_step);
                            i += 4;
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }

        if i < frame_count {
            let cur_va = aux_vol.wrapping_add(aux_inc.wrapping_mul(i as i32));
            unsafe {
                scalar_mix_i16_to_i32_aux(
                    aux.add(i),
                    inp.add(i * channels),
                    frame_count - i,
                    channels,
                    cur_va,
                    aux_inc,
                );
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn clamp_i32_q4_27_to_i16(out: *mut i16, inp: *const i32, sample_count: usize) {
        let mut i = 0usize;
        unsafe {
            // 16 samples per iteration (2x unrolled for dual-issue Cortex-A720/X4 pipes).
            while i + 16 <= sample_count {
                let v0 = vld1q_s32(inp.add(i));
                let v1 = vld1q_s32(inp.add(i + 4));
                let v2 = vld1q_s32(inp.add(i + 8));
                let v3 = vld1q_s32(inp.add(i + 12));
                let o0 = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(v0), v1);
                let o1 = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(v2), v3);
                vst1q_s16(out.add(i), o0);
                vst1q_s16(out.add(i + 8), o1);
                i += 16;
            }
            while i + 8 <= sample_count {
                let v0 = vld1q_s32(inp.add(i));
                let v1 = vld1q_s32(inp.add(i + 4));
                let o0 = vqshrn_high_n_s32::<12>(vqshrn_n_s32::<12>(v0), v1);
                vst1q_s16(out.add(i), o0);
                i += 8;
            }
            if i + 4 <= sample_count {
                let v0 = vld1q_s32(inp.add(i));
                vst1_s16(out.add(i), vqshrn_n_s32::<12>(v0));
                i += 4;
            }
            if i < sample_count {
                scalar_clamp_i32_q4_27_to_i16(out.add(i), inp.add(i), sample_count - i);
            }
        }
    }
}

// ============================================================================
// C ABI Exports (`ap_rs_mix_i16_*` & `ap_rs_clamp_i32_q4_27_to_i16`)
// ============================================================================

/// Mix interleaved stereo `i16` (Q0.15) into stereo `i32` (Q4.27) with constant U4.12 volumes.
///
/// - When `accumulate == true`, adds into `out` (`mulAddRL` / `MIXTYPE_MULTI`).
/// - When `accumulate == false`, overwrites `out` (`mulRL` / `MIXTYPE_MULTI_SAVEONLY`).
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_vol_stereo(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_vol_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i32_vol_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
}

/// Mix interleaved stereo `i16` (Q0.15) into stereo `i32` (Q4.27) with U4.28 volume ramping.
///
/// Per frame: `gain = vol >> 16`, `out += sample * gain` (or `=` if `!accumulate`), `vol += inc`.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_ramp_stereo(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    inc_l: i32,
    inc_r: i32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_ramp_stereo(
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
        scalar_mix_i16_to_i32_ramp_stereo(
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

/// Mix interleaved stereo `i16` (Q0.15) into stereo `i16` (Q0.15) with constant U4.12 volumes.
///
/// Each channel computes `clamp16((sample * vol) >> 12)` (`MixMul<int16_t, int16_t, int16_t>`).
/// When `accumulate == true`, performs saturating `i16` addition into `out`.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i16_vol_stereo(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i16_vol_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i16_vol_stereo(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
}

/// Mix interleaved stereo `i16` (Q0.15) into stereo `i16` (Q0.15) with U4.28 volume ramping.
///
/// Each channel computes `clamp16((sample * (vol >> 16)) >> 12)` (`MixMul<int16_t, int16_t, int32_t>`).
/// When `accumulate == true`, performs saturating `i16` addition into `out`.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i16_ramp_stereo(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    inc_l: i32,
    inc_r: i32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i16_ramp_stereo(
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
        scalar_mix_i16_to_i16_ramp_stereo(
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

/// Expand mono `i16` (Q0.15) into stereo `i32` (Q4.27) with constant U4.12 L/R volumes.
/// Matches `track__16BitsMono` / `MIXTYPE_MONOEXPAND`.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_vol_mono_expand(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_vol_mono_expand(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i32_vol_mono_expand(out, inp, frame_count, vol_l, vol_r, accumulate);
    }
}

/// Expand mono `i16` (Q0.15) into stereo `i32` (Q4.27) with U4.28 L/R volume ramping.
/// Matches `track__16BitsMono` / `MIXTYPE_MONOEXPAND` with ramp.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_ramp_mono_expand(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    vol_l: i32,
    vol_r: i32,
    inc_l: i32,
    inc_r: i32,
    accumulate: bool,
) {
    if frame_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_ramp_mono_expand(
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
        scalar_mix_i16_to_i32_ramp_mono_expand(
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

/// Mix multichannel `i16` (Q0.15) into multichannel `i32` (Q4.27) with uniform U4.12 volume.
/// Matches `MIXTYPE_MULTI_MONOVOL` (`accumulate == true`) and `MIXTYPE_MULTI_SAVEONLY_MONOVOL`.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_vol_multi(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    vol: i32,
    accumulate: bool,
) {
    let Some(sample_count) = frame_count.checked_mul(channels) else {
        return;
    };
    if sample_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_vol_multi(out, inp, sample_count, vol, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i32_vol_multi(out, inp, sample_count, vol, accumulate);
    }
}

/// Mix multichannel `i16` (Q0.15) into multichannel `i32` (Q4.27) with uniform U4.28 ramp.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_ramp_multi(
    out: *mut i32,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    vol: i32,
    inc: i32,
    accumulate: bool,
) {
    if frame_count == 0 || channels == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_ramp_multi(out, inp, frame_count, channels, vol, inc, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i32_ramp_multi(out, inp, frame_count, channels, vol, inc, accumulate);
    }
}

/// Mix multichannel `i16` (Q0.15) into multichannel `i16` (Q0.15) with uniform U4.12 volume.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i16_vol_multi(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    vol: i32,
    accumulate: bool,
) {
    let Some(sample_count) = frame_count.checked_mul(channels) else {
        return;
    };
    if sample_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i16_vol_multi(out, inp, sample_count, vol, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i16_vol_multi(out, inp, sample_count, vol, accumulate);
    }
}

/// Mix multichannel `i16` (Q0.15) into multichannel `i16` (Q0.15) with uniform U4.28 ramp.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i16_ramp_multi(
    out: *mut i16,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    vol: i32,
    inc: i32,
    accumulate: bool,
) {
    if frame_count == 0 || channels == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i16_ramp_multi(out, inp, frame_count, channels, vol, inc, accumulate);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i16_ramp_multi(out, inp, frame_count, channels, vol, inc, accumulate);
    }
}

/// Accumulate mono downmix of `channels`-channel `i16` input into `i32` (Q4.27) aux buffer.
///
/// `aux_vol` and `aux_inc` are U4.28 fixed-point (`aux_inc == 0` for constant aux send).
/// Matches `AudioMixerOps.h`:
/// `auxaccum = sum_c(in[c] << 12) / channels; *aux++ += (auxaccum >> 12) * (aux_vol >> 16);`
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_mix_i16_to_i32_aux(
    aux: *mut i32,
    inp: *const i16,
    frame_count: usize,
    channels: usize,
    aux_vol: i32,
    aux_inc: i32,
) {
    if frame_count == 0 || channels == 0 || aux.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::mix_i16_to_i32_aux(aux, inp, frame_count, channels, aux_vol, aux_inc);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_mix_i16_to_i32_aux(aux, inp, frame_count, channels, aux_vol, aux_inc);
    }
}

/// Saturating conversion from Q4.27 `i32` to Q0.15 `i16` (`clamp16(sample >> 12)`).
///
/// Supports both non-overlapping buffers and in-place (`out as *const u8 == inp as *const u8`),
/// matching `memcpy_to_i16_from_q4_27` in `audio_utils/primitives.c`.
#[unsafe(no_mangle)]
pub extern "C" fn ap_rs_clamp_i32_q4_27_to_i16(
    out: *mut i16,
    inp: *const i32,
    sample_count: usize,
) {
    if sample_count == 0 || out.is_null() || inp.is_null() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::clamp_i32_q4_27_to_i16(out, inp, sample_count);
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        scalar_clamp_i32_q4_27_to_i16(out, inp, sample_count);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference AOSP `clamp16(int32_t)` bit-trick from `audio_utils/primitives.h`.
    fn aosp_clamp16(mut sample: i32) -> i16 {
        if ((sample >> 15) ^ (sample >> 31)) != 0 {
            sample = 0x7FFF ^ (sample >> 31);
        }
        sample as i16
    }

    #[test]
    fn test_clamp16_and_q4_27_exact_boundaries() {
        let cases: &[(i32, i16)] = &[
            (0, 0),
            (4095, 0),            // +0.99975 LSB truncates toward -inf -> 0
            (4096, 1),            // +1.0 LSB
            (-1, -1),             // -1 >> 12 == -1 (arithmetic shift toward -inf)
            (-4096, -1),          // -1.0 LSB
            (-4097, -2),          // -1.00024 LSB -> -2
            (0x07FF_F000, 32767), // exact +i16::MAX
            (0x07FF_FFFF, 32767), // +i16::MAX + 4095/4096
            (0x0800_0000, 32767), // +32768 saturates to +32767
            (i32::MAX, 32767),
            (-0x0800_0000, -32768), // exact i16::MIN
            (-0x0800_0001, -32768), // -32768.00024 -> -32769 saturates to -32768
            (i32::MIN, -32768),
        ];

        for &(q4_27, expected) in cases {
            assert_eq!(clamp16_from_q4_27(q4_27), expected, "q4_27={q4_27:#x}");
            assert_eq!(aosp_clamp16(q4_27 >> 12), expected, "aosp q4_27={q4_27:#x}");
        }

        // Batch test covering 16x unroll + 8x + 4x + scalar tail (29 samples).
        let mut inp = Vec::with_capacity(29);
        for k in 0..29i32 {
            inp.push(match k {
                0 => i32::MIN,
                1 => -0x0800_0001,
                2 => -0x0800_0000,
                3 => -4097,
                4 => -4096,
                5 => -1,
                6 => 0,
                7 => 4095,
                8 => 4096,
                9 => 0x07FF_F000,
                10 => 0x07FF_FFFF,
                11 => 0x0800_0000,
                12 => i32::MAX,
                _ => (k - 20) * 10_000_000 + 1234,
            });
        }
        let mut out = vec![0i16; inp.len()];
        ap_rs_clamp_i32_q4_27_to_i16(out.as_mut_ptr(), inp.as_ptr(), inp.len());
        for (idx, (&s, &got)) in inp.iter().zip(out.iter()).enumerate() {
            assert_eq!(got, aosp_clamp16(s >> 12), "mismatch at idx {idx}");
        }
    }

    #[test]
    fn test_clamp_q4_27_in_place() {
        let mut buf: Vec<i32> = vec![
            i32::MIN,
            -0x0800_0000,
            -4097,
            -1,
            0,
            4095,
            4096,
            0x07FF_F000,
            0x0800_0000,
            i32::MAX,
            12345 << 12,
        ];
        let expected: Vec<i16> = buf.iter().map(|&x| aosp_clamp16(x >> 12)).collect();
        let out_ptr = buf.as_mut_ptr() as *mut i16;
        let in_ptr = buf.as_ptr();
        ap_rs_clamp_i32_q4_27_to_i16(out_ptr, in_ptr, expected.len());
        let got = unsafe { core::slice::from_raw_parts(out_ptr, expected.len()) };
        assert_eq!(got, expected.as_slice());
    }

    #[test]
    fn test_mix_i16_to_i32_vol_stereo_save_and_accumulate() {
        // 7 stereo frames (4 NEON + 3 scalar tail)
        let inp: [i16; 14] = [
            0, 0,
            1000, -1000,
            i16::MAX, i16::MIN,
            -1, 1,
            12345, -23456,
            32767, 32767,
            -32768, -32768,
        ];
        let vol_l = UNITY_GAIN_U4_12; // 1.0
        let vol_r = UNITY_GAIN_U4_12 / 2; // 0.5

        let mut out = vec![999_999i32; 14];
        ap_rs_mix_i16_to_i32_vol_stereo(out.as_mut_ptr(), inp.as_ptr(), 7, vol_l, vol_r, false);
        for f in 0..7 {
            assert_eq!(out[f * 2], (inp[f * 2] as i32) * vol_l);
            assert_eq!(out[f * 2 + 1], (inp[f * 2 + 1] as i32) * vol_r);
        }

        // Accumulate a second pass with boosted gain (> UNITY_GAIN_U4_12).
        let vol_l2 = 0x2800; // 2.5x
        let vol_r2 = 0x0400; // 0.25x
        let before = out.clone();
        ap_rs_mix_i16_to_i32_vol_stereo(out.as_mut_ptr(), inp.as_ptr(), 7, vol_l2, vol_r2, true);
        for f in 0..7 {
            assert_eq!(
                out[f * 2],
                before[f * 2].wrapping_add((inp[f * 2] as i32) * vol_l2)
            );
            assert_eq!(
                out[f * 2 + 1],
                before[f * 2 + 1].wrapping_add((inp[f * 2 + 1] as i32) * vol_r2)
            );
        }
    }

    #[test]
    fn test_mix_i16_to_i32_ramp_stereo() {
        let frames = 11usize;
        let inp: Vec<i16> = (0..frames * 2)
            .map(|k| ((k as i32 * 5311) % 65536 - 32768) as i16)
            .collect();
        let vol_l = 0x0000_0000i32;
        let vol_r = UNITY_GAIN_U4_28;
        let inc_l = UNITY_GAIN_U4_28 / (frames as i32); // ramp up
        let inc_r = -(UNITY_GAIN_U4_28 / (frames as i32)); // ramp down

        let mut out_save = vec![-1i32; frames * 2];
        ap_rs_mix_i16_to_i32_ramp_stereo(
            out_save.as_mut_ptr(),
            inp.as_ptr(),
            frames,
            vol_l,
            vol_r,
            inc_l,
            inc_r,
            false,
        );

        let mut vl = vol_l;
        let mut vr = vol_r;
        for f in 0..frames {
            let exp_l = (inp[f * 2] as i32).wrapping_mul(vl >> 16);
            let exp_r = (inp[f * 2 + 1] as i32).wrapping_mul(vr >> 16);
            assert_eq!(out_save[f * 2], exp_l, "L frame {f}");
            assert_eq!(out_save[f * 2 + 1], exp_r, "R frame {f}");
            vl = vl.wrapping_add(inc_l);
            vr = vr.wrapping_add(inc_r);
        }

        // Accumulate mode
        let mut out_acc = vec![1000i32; frames * 2];
        ap_rs_mix_i16_to_i32_ramp_stereo(
            out_acc.as_mut_ptr(),
            inp.as_ptr(),
            frames,
            vol_l,
            vol_r,
            inc_l,
            inc_r,
            true,
        );
        for k in 0..frames * 2 {
            assert_eq!(out_acc[k], 1000i32.wrapping_add(out_save[k]));
        }
    }

    #[test]
    fn test_mix_i16_to_i16_vol_stereo_clamping_and_accumulate() {
        let inp: [i16; 10] = [
            i16::MAX, i16::MIN,
            20000, -20000,
            1000, -1000,
            1, -1,
            0, 16384,
        ];
        // Boosted 2.0x on L, 0.5x on R
        let vol_l = UNITY_GAIN_U4_12 * 2;
        let vol_r = UNITY_GAIN_U4_12 / 2;

        let mut out = vec![0i16; 10];
        ap_rs_mix_i16_to_i16_vol_stereo(out.as_mut_ptr(), inp.as_ptr(), 5, vol_l, vol_r, false);
        assert_eq!(out[0], i16::MAX); // 32767 * 2 -> clamped to 32767
        assert_eq!(out[1], -16384);   // -32768 * 0.5 -> -16384
        assert_eq!(out[2], i16::MAX); // 20000 * 2 = 40000 -> clamped to 32767
        assert_eq!(out[3], -10000);
        assert_eq!(out[4], 2000);
        assert_eq!(out[5], -500);
        assert_eq!(out[6], 2);
        assert_eq!(out[7], -1);       // (-1 * 2048) >> 12 == -2048 >> 12 == -1
        assert_eq!(out[8], 0);
        assert_eq!(out[9], 8192);

        // Saturating accumulate
        let mut acc: [i16; 10] = [
            100, -30000,
            30000, -30000,
            32000, -32700,
            0, 0,
            100, 30000,
        ];
        let expected: Vec<i16> = acc
            .iter()
            .zip(out.iter())
            .map(|(&a, &b)| a.saturating_add(b))
            .collect();
        ap_rs_mix_i16_to_i16_vol_stereo(acc.as_mut_ptr(), inp.as_ptr(), 5, vol_l, vol_r, true);
        assert_eq!(acc.as_slice(), expected.as_slice());
    }

    #[test]
    fn test_mix_i16_to_i16_ramp_stereo() {
        let frames = 9usize;
        let inp: Vec<i16> = vec![
            30000, -30000,
            25000, -25000,
            i16::MAX, i16::MIN,
            -1, 1,
            16000, -16000,
            12000, -12000,
            8000, -8000,
            4000, -4000,
            2000, -2000,
        ];
        let vol_l = UNITY_GAIN_U4_28 / 2;
        let vol_r = UNITY_GAIN_U4_28 * 2; // starts boosted to trigger clamping
        let inc_l = UNITY_GAIN_U4_28 / 4;
        let inc_r = -(UNITY_GAIN_U4_28 / 4);

        let mut out = vec![0i16; frames * 2];
        ap_rs_mix_i16_to_i16_ramp_stereo(
            out.as_mut_ptr(),
            inp.as_ptr(),
            frames,
            vol_l,
            vol_r,
            inc_l,
            inc_r,
            false,
        );

        let mut vl = vol_l;
        let mut vr = vol_r;
        for f in 0..frames {
            let exp_l = aosp_clamp16(((inp[f * 2] as i32) * (vl >> 16)) >> 12);
            let exp_r = aosp_clamp16(((inp[f * 2 + 1] as i32) * (vr >> 16)) >> 12);
            assert_eq!(out[f * 2], exp_l, "L frame {f}");
            assert_eq!(out[f * 2 + 1], exp_r, "R frame {f}");
            vl = vl.wrapping_add(inc_l);
            vr = vr.wrapping_add(inc_r);
        }

        // Accumulate into existing buffer
        let mut acc = vec![10_000i16; frames * 2];
        ap_rs_mix_i16_to_i16_ramp_stereo(
            acc.as_mut_ptr(),
            inp.as_ptr(),
            frames,
            vol_l,
            vol_r,
            inc_l,
            inc_r,
            true,
        );
        for k in 0..frames * 2 {
            assert_eq!(acc[k], 10_000i16.saturating_add(out[k]));
        }
    }

    #[test]
    fn test_mix_i16_to_i32_aux_mono_stereo_quad_and_6ch() {
        // Test mono (ch=1), stereo (ch=2), quad (ch=4), and 5.1 (ch=6) with ramp.
        for &channels in &[1usize, 2, 4, 6] {
            let frames = 9usize;
            let inp: Vec<i16> = (0..frames * channels)
                .map(|k| match k % 5 {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => -1,
                    3 => 1,
                    _ => ((k as i32 * 1337) % 32767) as i16,
                })
                .collect();
            let aux_vol = UNITY_GAIN_U4_28 / 2;
            let aux_inc = UNITY_GAIN_U4_28 / 16;

            let mut aux = vec![500i32; frames];
            ap_rs_mix_i16_to_i32_aux(
                aux.as_mut_ptr(),
                inp.as_ptr(),
                frames,
                channels,
                aux_vol,
                aux_inc,
            );

            // Reference directly from AudioMixerOps.h:
            // auxaccum = sum_c(in[c] << 12); auxaccum /= NCHAN; *aux += (auxaccum >> 12) * (va >> 16);
            let mut va = aux_vol;
            for f in 0..frames {
                let mut auxaccum: i64 = 0;
                for c in 0..channels {
                    auxaccum += (inp[f * channels + c] as i64) << 12;
                }
                auxaccum /= channels as i64;
                let expected = 500i32.wrapping_add(((auxaccum >> 12) as i32).wrapping_mul(va >> 16));
                assert_eq!(aux[f], expected, "ch={channels} frame={f}");
                va = va.wrapping_add(aux_inc);
            }
        }
    }

    #[test]
    fn test_mono_expand_and_multichannel() {
        let mono: [i16; 7] = [0, 1000, -1000, i16::MAX, i16::MIN, -1, 42];
        let mut out = vec![0i32; 14];
        ap_rs_mix_i16_to_i32_vol_mono_expand(
            out.as_mut_ptr(),
            mono.as_ptr(),
            7,
            UNITY_GAIN_U4_12,
            UNITY_GAIN_U4_12 / 4,
            false,
        );
        for f in 0..7 {
            assert_eq!(out[f * 2], (mono[f] as i32) * UNITY_GAIN_U4_12);
            assert_eq!(out[f * 2 + 1], (mono[f] as i32) * (UNITY_GAIN_U4_12 / 4));
        }

        // Multichannel 6ch constant and ramp
        let ch = 6usize;
        let frames = 5usize;
        let multi: Vec<i16> = (0..frames * ch).map(|k| (k as i16) * 500 - 5000).collect();
        let mut out32 = vec![0i32; frames * ch];
        ap_rs_mix_i16_to_i32_vol_multi(
            out32.as_mut_ptr(),
            multi.as_ptr(),
            frames,
            ch,
            UNITY_GAIN_U4_12,
            false,
        );
        for (idx, (&s, &o)) in multi.iter().zip(out32.iter()).enumerate() {
            assert_eq!(o, (s as i32) * UNITY_GAIN_U4_12, "multi idx {idx}");
        }

        let mut out16 = vec![0i16; frames * ch];
        ap_rs_mix_i16_to_i16_ramp_multi(
            out16.as_mut_ptr(),
            multi.as_ptr(),
            frames,
            ch,
            UNITY_GAIN_U4_28,
            -(UNITY_GAIN_U4_28 / 8),
            false,
        );
        let mut v = UNITY_GAIN_U4_28;
        for f in 0..frames {
            for c in 0..ch {
                let exp = aosp_clamp16(((multi[f * ch + c] as i32) * (v >> 16)) >> 12);
                assert_eq!(out16[f * ch + c], exp, "multi ramp f={f} c={c}");
            }
            v = v.wrapping_add(-(UNITY_GAIN_U4_28 / 8));
        }
    }

    #[test]
    fn test_null_and_zero_length_guards() {
        ap_rs_mix_i16_to_i32_vol_stereo(core::ptr::null_mut(), core::ptr::null(), 0, 0, 0, false);
        ap_rs_mix_i16_to_i32_ramp_stereo(
            core::ptr::null_mut(),
            core::ptr::null(),
            0,
            0,
            0,
            0,
            0,
            true,
        );
        ap_rs_mix_i16_to_i16_vol_stereo(core::ptr::null_mut(), core::ptr::null(), 10, 0, 0, false);
        ap_rs_mix_i16_to_i16_ramp_stereo(
            core::ptr::null_mut(),
            core::ptr::null(),
            10,
            0,
            0,
            0,
            0,
            false,
        );
        ap_rs_mix_i16_to_i32_aux(core::ptr::null_mut(), core::ptr::null(), 4, 0, 0, 0);
        ap_rs_clamp_i32_q4_27_to_i16(core::ptr::null_mut(), core::ptr::null(), 0);
    }
}
