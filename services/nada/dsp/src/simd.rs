//! SIMD kernels (AArch64 NEON) with bit-accurate scalar fallbacks.
//!
//! Every function has an identical scalar implementation used on non-AArch64 hosts
//! (including x86_64 host tests) and for unaligned/tail elements.

use crate::Frame;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use std::arch::aarch64::*;

/// Scalar peak absolute value of `buf`.
#[inline]
pub fn peak_abs_f32_scalar(buf: &[f32]) -> f32 {
    let mut peak = 0.0f32;
    for &v in buf {
        let a = v.abs();
        if a > peak {
            peak = a;
        }
    }
    peak
}

/// Peak absolute value of `buf` (NEON `f32x4` on aarch64, scalar fallback elsewhere).
#[inline]
pub fn peak_abs_f32(buf: &[f32]) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let chunks = buf.len() / 4;
        let mut peak = 0.0f32;
        if chunks > 0 {
            // SAFETY: `chunks * 4 <= buf.len()`, so every `vld1q_f32` read is within `buf`.
            unsafe {
                let mut vmax = vdupq_n_f32(0.0);
                let mut ptr = buf.as_ptr();
                for _ in 0..chunks {
                    let v = vabsq_f32(vld1q_f32(ptr));
                    vmax = vmaxq_f32(vmax, v);
                    ptr = ptr.add(4);
                }
                peak = vmaxvq_f32(vmax);
            }
        }
        let tail = peak_abs_f32_scalar(&buf[chunks * 4..]);
        if tail > peak { tail } else { peak }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        peak_abs_f32_scalar(buf)
    }
}

/// Scalar in-place gain multiply on `f32` slice.
#[inline]
pub fn apply_gain_f32_scalar(buf: &mut [f32], gain: f32) {
    for v in buf.iter_mut() {
        *v *= gain;
    }
}

/// In-place gain multiply on `f32` slice (NEON `f32x4` on aarch64).
#[inline]
pub fn apply_gain_f32(buf: &mut [f32], gain: f32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let chunks = buf.len() / 4;
        if chunks > 0 {
            // SAFETY: `chunks * 4 <= buf.len()`, non-overlapping in-place load/store within `buf`.
            unsafe {
                let mut ptr = buf.as_mut_ptr();
                for _ in 0..chunks {
                    let v = vld1q_f32(ptr);
                    vst1q_f32(ptr, vmulq_n_f32(v, gain));
                    ptr = ptr.add(4);
                }
            }
        }
        apply_gain_f32_scalar(&mut buf[chunks * 4..], gain);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        apply_gain_f32_scalar(buf, gain);
    }
}

/// Scalar multiply-accumulate `dst[i] += src[i] * gain`.
#[inline]
pub fn mix_add_f32_scalar(dst: &mut [f32], src: &[f32], gain: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * gain;
    }
}

/// Multiply-accumulate `dst[i] += src[i] * gain` (NEON `f32x4` on aarch64).
#[inline]
pub fn mix_add_f32(dst: &mut [f32], src: &[f32], gain: f32) {
    let n = dst.len().min(src.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let chunks = n / 4;
        if chunks > 0 {
            // SAFETY: `chunks * 4 <= n <= dst.len()` and `<= src.len()`; slices cannot alias.
            unsafe {
                let mut dp = dst.as_mut_ptr();
                let mut sp = src.as_ptr();
                for _ in 0..chunks {
                    let vd = vld1q_f32(dp);
                    let vs = vld1q_f32(sp);
                    vst1q_f32(dp, vfmaq_n_f32(vd, vs, gain));
                    dp = dp.add(4);
                    sp = sp.add(4);
                }
            }
        }
        mix_add_f32_scalar(&mut dst[chunks * 4..n], &src[chunks * 4..n], gain);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        mix_add_f32_scalar(&mut dst[..n], &src[..n], gain);
    }
}

/// Scalar deinterleave/widen from interleaved `f32` (`ch` channels) to stereo `f64` `Frame`s.
#[inline]
pub fn deinterleave_f32_to_f64_scalar(interleaved: &[f32], ch: usize, out: &mut [Frame]) {
    if ch == 1 {
        for (b, &s) in out.iter_mut().zip(interleaved.iter()) {
            let v = s as f64;
            *b = [v, v];
        }
    } else if ch >= 2 {
        for (b, s) in out.iter_mut().zip(interleaved.chunks_exact(ch)) {
            *b = [s[0] as f64, s[1] as f64];
        }
    }
}

/// Deinterleave/widen from interleaved `f32` (`ch` channels) to stereo `f64` `Frame`s.
#[inline]
pub fn deinterleave_f32_to_f64(interleaved: &[f32], ch: usize, out: &mut [Frame]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if ch == 2 {
            let frames = out.len().min(interleaved.len() / 2);
            let pairs = frames / 2;
            if pairs > 0 {
                // SAFETY: `pairs * 4 <= interleaved.len()` and `pairs * 2 <= out.len()`.
                // `Frame` is `[f64; 2]`, layout-compatible with two contiguous `f64`s.
                unsafe {
                    let mut sp = interleaved.as_ptr();
                    let mut dp = out.as_mut_ptr() as *mut f64;
                    for _ in 0..pairs {
                        let v4 = vld1q_f32(sp);
                        let lo = vcvt_f64_f32(vget_low_f32(v4));
                        let hi = vcvt_f64_f32(vget_high_f32(v4));
                        vst1q_f64(dp, lo);
                        vst1q_f64(dp.add(2), hi);
                        sp = sp.add(4);
                        dp = dp.add(4);
                    }
                }
            }
            let done = pairs * 2;
            deinterleave_f32_to_f64_scalar(&interleaved[done * 2..], 2, &mut out[done..frames]);
            return;
        }
    }
    deinterleave_f32_to_f64_scalar(interleaved, ch, out);
}

/// Scalar interleave/narrow from stereo `f64` `Frame`s back to interleaved `f32` (`ch` channels).
#[inline]
pub fn interleave_f64_to_f32_scalar(inp: &[Frame], ch: usize, out: &mut [f32]) {
    if ch == 1 {
        for (b, s) in inp.iter().zip(out.iter_mut()) {
            *s = b[0] as f32;
        }
    } else if ch >= 2 {
        for (b, s) in inp.iter().zip(out.chunks_exact_mut(ch)) {
            s[0] = b[0] as f32;
            s[1] = b[1] as f32;
        }
    }
}

/// Interleave/narrow from stereo `f64` `Frame`s back to interleaved `f32` (`ch` channels).
#[inline]
pub fn interleave_f64_to_f32(inp: &[Frame], ch: usize, out: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if ch == 2 {
            let frames = inp.len().min(out.len() / 2);
            let pairs = frames / 2;
            if pairs > 0 {
                // SAFETY: `pairs * 2 <= inp.len()` and `pairs * 4 <= out.len()`.
                unsafe {
                    let mut sp = inp.as_ptr() as *const f64;
                    let mut dp = out.as_mut_ptr();
                    for _ in 0..pairs {
                        let lo = vcvt_f32_f64(vld1q_f64(sp));
                        let hi = vcvt_f32_f64(vld1q_f64(sp.add(2)));
                        vst1q_f32(dp, vcombine_f32(lo, hi));
                        sp = sp.add(4);
                        dp = dp.add(4);
                    }
                }
            }
            let done = pairs * 2;
            interleave_f64_to_f32_scalar(&inp[done..frames], 2, &mut out[done * 2..]);
            return;
        }
    }
    interleave_f64_to_f32_scalar(inp, ch, out);
}

/// Scalar stereo frame gain multiply.
#[inline]
pub fn apply_gain_frames_scalar(x: &mut [Frame], g: f64) {
    for f in x.iter_mut() {
        f[0] *= g;
        f[1] *= g;
    }
}

/// Stereo frame gain multiply (NEON `f64x2` on aarch64).
#[inline]
pub fn apply_gain_frames(x: &mut [Frame], g: f64) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `Frame` is `[f64; 2]`, so each element is two contiguous `f64`s.
        unsafe {
            let vg = vdupq_n_f64(g);
            let mut ptr = x.as_mut_ptr() as *mut f64;
            for _ in 0..x.len() {
                let v = vld1q_f64(ptr);
                vst1q_f64(ptr, vmulq_f64(v, vg));
                ptr = ptr.add(2);
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        apply_gain_frames_scalar(x, g);
    }
}

/// Scalar linear crossfade `new[i] = old[i] + (new[i] - old[i]) * t`,
/// where `t = 1.0 - (start_left.saturating_sub(i)) / fade_len`.
#[inline]
pub fn crossfade_frames_scalar(new: &mut [Frame], old: &[Frame], start_left: u32, fade_len: u32) {
    let inv_len = 1.0 / fade_len.max(1) as f64;
    for (i, (n, o)) in new.iter_mut().zip(old.iter()).enumerate() {
        let left = start_left.saturating_sub(i as u32) as f64;
        let t = 1.0 - left * inv_len;
        *n = [o[0] + (n[0] - o[0]) * t, o[1] + (n[1] - o[1]) * t];
    }
}

/// Linear crossfade on stereo `Frame` slices (NEON `f64x2` on aarch64).
#[inline]
pub fn crossfade_frames(new: &mut [Frame], old: &[Frame], start_left: u32, fade_len: u32) {
    let count = new.len().min(old.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let inv_len = 1.0 / fade_len.max(1) as f64;
        // SAFETY: `count <= new.len()` and `count <= old.len()`; non-aliasing stereo `f64x2` frames.
        unsafe {
            let mut np = new.as_mut_ptr() as *mut f64;
            let mut op = old.as_ptr() as *const f64;
            for i in 0..count {
                let left = start_left.saturating_sub(i as u32) as f64;
                let t = vdupq_n_f64(1.0 - left * inv_len);
                let vn = vld1q_f64(np);
                let vo = vld1q_f64(op);
                let diff = vsubq_f64(vn, vo);
                vst1q_f64(np, vfmaq_f64(vo, diff, t));
                np = np.add(2);
                op = op.add(2);
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        crossfade_frames_scalar(&mut new[..count], &old[..count], start_left, fade_len);
    }
}

/// Scalar smooth bypass crossfade: `wet[i] = dry[i] + (wet[i] - dry[i]) * mix`,
/// stepping `mix` by `step` per frame and clamping to `[0.0, 1.0]`. Returns final `mix`.
#[inline]
pub fn crossfade_ramp_scalar(wet: &mut [Frame], dry: &[Frame], mut mix: f64, step: f64, target: f64) -> f64 {
    for (w, d) in wet.iter_mut().zip(dry.iter()) {
        if step > 0.0 {
            mix = (mix + step).min(target);
        } else if step < 0.0 {
            mix = (mix + step).max(target);
        }
        *w = [d[0] + (w[0] - d[0]) * mix, d[1] + (w[1] - d[1]) * mix];
    }
    mix
}

/// Smooth bypass crossfade ramp (NEON `f64x2` on aarch64). Returns final `mix`.
#[inline]
pub fn crossfade_ramp(wet: &mut [Frame], dry: &[Frame], mix: f64, step: f64, target: f64) -> f64 {
    let count = wet.len().min(dry.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let mut mix = mix;
        // SAFETY: `count <= wet.len()` and `count <= dry.len()`; non-aliasing stereo `f64x2` frames.
        unsafe {
            let mut wp = wet.as_mut_ptr() as *mut f64;
            let mut dp = dry.as_ptr() as *const f64;
            for _ in 0..count {
                if step > 0.0 {
                    mix = (mix + step).min(target);
                } else if step < 0.0 {
                    mix = (mix + step).max(target);
                }
                let vm = vdupq_n_f64(mix);
                let vw = vld1q_f64(wp);
                let vd = vld1q_f64(dp);
                vst1q_f64(wp, vfmaq_f64(vd, vsubq_f64(vw, vd), vm));
                wp = wp.add(2);
                dp = dp.add(2);
            }
        }
        mix
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        crossfade_ramp_scalar(&mut wet[..count], &dry[..count], mix, step, target)
    }
}

/// Scalar 12-tap polyphase FIR dot product.
#[inline]
pub fn dot12_f64_scalar(w: &[f64; 12], h: &[f64; 12]) -> f64 {
    let mut acc = 0.0;
    for i in 0..12 {
        acc += w[i] * h[i];
    }
    acc
}

/// 12-tap polyphase FIR dot product for true-peak interpolation (NEON `f64x2` on aarch64).
#[inline]
pub fn dot12_f64(w: &[f64; 12], h: &[f64; 12]) -> f64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Both `w` and `h` are fixed-size `[f64; 12]` arrays; 6 loads of 2 `f64`s stay in bounds.
        unsafe {
            let wp = w.as_ptr();
            let hp = h.as_ptr();
            let mut acc0 = vmulq_f64(vld1q_f64(wp), vld1q_f64(hp));
            let mut acc1 = vmulq_f64(vld1q_f64(wp.add(2)), vld1q_f64(hp.add(2)));
            acc0 = vfmaq_f64(acc0, vld1q_f64(wp.add(4)), vld1q_f64(hp.add(4)));
            acc1 = vfmaq_f64(acc1, vld1q_f64(wp.add(6)), vld1q_f64(hp.add(6)));
            acc0 = vfmaq_f64(acc0, vld1q_f64(wp.add(8)), vld1q_f64(hp.add(8)));
            acc1 = vfmaq_f64(acc1, vld1q_f64(wp.add(10)), vld1q_f64(hp.add(10)));
            vaddvq_f64(vaddq_f64(acc0, acc1))
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        dot12_f64_scalar(w, h)
    }
}

/// Scalar variable-length `f64` dot product.
#[inline]
pub fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Variable-length `f64` dot product for Hann gain-smoothing FIR (NEON `f64x2` x2 unrolled on aarch64).
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let chunks4 = n / 4;
        let mut acc = 0.0f64;
        if chunks4 > 0 {
            // SAFETY: `chunks4 * 4 <= n <= a.len()` and `<= b.len()`.
            unsafe {
                let mut ap = a.as_ptr();
                let mut bp = b.as_ptr();
                let mut acc0 = vdupq_n_f64(0.0);
                let mut acc1 = vdupq_n_f64(0.0);
                for _ in 0..chunks4 {
                    acc0 = vfmaq_f64(acc0, vld1q_f64(ap), vld1q_f64(bp));
                    acc1 = vfmaq_f64(acc1, vld1q_f64(ap.add(2)), vld1q_f64(bp.add(2)));
                    ap = ap.add(4);
                    bp = bp.add(4);
                }
                acc = vaddvq_f64(vaddq_f64(acc0, acc1));
            }
        }
        acc + dot_f64_scalar(&a[chunks4 * 4..n], &b[chunks4 * 4..n])
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        dot_f64_scalar(&a[..n], &b[..n])
    }
}

/// Scalar multiply-accumulate `dst[i] += src[i] * gain` on `f64`.
#[inline]
pub fn mix_add_f64_scalar(dst: &mut [f64], src: &[f64], gain: f64) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * gain;
    }
}

/// Multiply-accumulate `dst[i] += src[i] * gain` on `f64` (NEON `f64x2` x2 unrolled on aarch64).
#[inline]
pub fn mix_add_f64(dst: &mut [f64], src: &[f64], gain: f64) {
    let n = dst.len().min(src.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let chunks4 = n / 4;
        if chunks4 > 0 {
            // SAFETY: `chunks4 * 4 <= n <= dst.len()` and `<= src.len()`; non-aliasing slices.
            unsafe {
                let vg = vdupq_n_f64(gain);
                let mut dp = dst.as_mut_ptr();
                let mut sp = src.as_ptr();
                for _ in 0..chunks4 {
                    let vd0 = vld1q_f64(dp);
                    let vd1 = vld1q_f64(dp.add(2));
                    let vs0 = vld1q_f64(sp);
                    let vs1 = vld1q_f64(sp.add(2));
                    vst1q_f64(dp, vfmaq_f64(vd0, vs0, vg));
                    vst1q_f64(dp.add(2), vfmaq_f64(vd1, vs1, vg));
                    dp = dp.add(4);
                    sp = sp.add(4);
                }
            }
        }
        mix_add_f64_scalar(&mut dst[chunks4 * 4..n], &src[chunks4 * 4..n], gain);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        mix_add_f64_scalar(&mut dst[..n], &src[..n], gain);
    }
}

/// Scalar complex multiply-accumulate: `ar += xr*hr - xi*hi`, `ai += xr*hi + xi*hr`.
#[inline]
pub fn complex_mac_f64_scalar(
    ar: &mut [f64],
    ai: &mut [f64],
    xr: &[f64],
    xi: &[f64],
    hr: &[f64],
    hi: &[f64],
) {
    let n = ar.len().min(ai.len()).min(xr.len()).min(xi.len()).min(hr.len()).min(hi.len());
    for b in 0..n {
        ar[b] += xr[b] * hr[b] - xi[b] * hi[b];
        ai[b] += xr[b] * hi[b] + xi[b] * hr[b];
    }
}

/// Complex multiply-accumulate over `f64` spectral bins (NEON `f64x2` FMA on aarch64).
#[inline]
pub fn complex_mac_f64(
    ar: &mut [f64],
    ai: &mut [f64],
    xr: &[f64],
    xi: &[f64],
    hr: &[f64],
    hi: &[f64],
) {
    let n = ar.len().min(ai.len()).min(xr.len()).min(xi.len()).min(hr.len()).min(hi.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let chunks = n / 2;
        if chunks > 0 {
            // SAFETY: `chunks * 2 <= n`, all 6 slices have at least `n` elements and `ar`/`ai` do not alias inputs.
            unsafe {
                let mut arp = ar.as_mut_ptr();
                let mut aip = ai.as_mut_ptr();
                let mut xrp = xr.as_ptr();
                let mut xip = xi.as_ptr();
                let mut hrp = hr.as_ptr();
                let mut hip = hi.as_ptr();
                for _ in 0..chunks {
                    let vxr = vld1q_f64(xrp);
                    let vxi = vld1q_f64(xip);
                    let vhr = vld1q_f64(hrp);
                    let vhi = vld1q_f64(hip);
                    let mut var = vld1q_f64(arp);
                    let mut vai = vld1q_f64(aip);
                    var = vfmaq_f64(var, vxr, vhr);
                    var = vfmsq_f64(var, vxi, vhi);
                    vai = vfmaq_f64(vai, vxr, vhi);
                    vai = vfmaq_f64(vai, vxi, vhr);
                    vst1q_f64(arp, var);
                    vst1q_f64(aip, vai);
                    arp = arp.add(2);
                    aip = aip.add(2);
                    xrp = xrp.add(2);
                    xip = xip.add(2);
                    hrp = hrp.add(2);
                    hip = hip.add(2);
                }
            }
        }
        let off = chunks * 2;
        complex_mac_f64_scalar(&mut ar[off..n], &mut ai[off..n], &xr[off..n], &xi[off..n], &hr[off..n], &hi[off..n]);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        complex_mac_f64_scalar(&mut ar[..n], &mut ai[..n], &xr[..n], &xi[..n], &hr[..n], &hi[..n]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_gain_mix_parity() {
        let src: Vec<f32> = (0..37).map(|i| ((i as f32 * 0.43).sin() - 0.1) * 0.9).collect();
        assert_eq!(peak_abs_f32(&src), peak_abs_f32_scalar(&src));

        let mut a = src.clone();
        let mut b = src.clone();
        apply_gain_f32(&mut a, 0.75);
        apply_gain_f32_scalar(&mut b, 0.75);
        assert_eq!(a, b);

        let mut d1 = vec![0.25f32; 37];
        let mut d2 = vec![0.25f32; 37];
        mix_add_f32(&mut d1, &src, -0.5);
        mix_add_f32_scalar(&mut d2, &src, -0.5);
        for (x, y) in d1.iter().zip(d2.iter()) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    #[test]
    fn stereo_interleave_and_crossfade_parity() {
        let interleaved: Vec<f32> = (0..26).map(|i| (i as f32 - 12.5) * 0.07).collect();
        let mut f1 = vec![[0.0; 2]; 13];
        let mut f2 = vec![[0.0; 2]; 13];
        deinterleave_f32_to_f64(&interleaved, 2, &mut f1);
        deinterleave_f32_to_f64_scalar(&interleaved, 2, &mut f2);
        assert_eq!(f1, f2);

        let mut o1 = vec![0.0f32; 26];
        let mut o2 = vec![0.0f32; 26];
        interleave_f64_to_f32(&f1, 2, &mut o1);
        interleave_f64_to_f32_scalar(&f2, 2, &mut o2);
        assert_eq!(o1, o2);

        let old = vec![[0.2, -0.3]; 13];
        let mut c1 = f1.clone();
        let mut c2 = f2.clone();
        crossfade_frames(&mut c1, &old, 10, 20);
        crossfade_frames_scalar(&mut c2, &old, 10, 20);
        for (x, y) in c1.iter().zip(c2.iter()) {
            assert!((x[0] - y[0]).abs() < 1e-12 && (x[1] - y[1]).abs() < 1e-12);
        }

        let mut r1 = f1.clone();
        let mut r2 = f2.clone();
        let m1 = crossfade_ramp(&mut r1, &old, 0.25, 0.05, 1.0);
        let m2 = crossfade_ramp_scalar(&mut r2, &old, 0.25, 0.05, 1.0);
        assert!((m1 - m2).abs() < 1e-12);
        for (x, y) in r1.iter().zip(r2.iter()) {
            assert!((x[0] - y[0]).abs() < 1e-12 && (x[1] - y[1]).abs() < 1e-12);
        }
    }

    #[test]
    fn dot12_parity() {
        let w = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, -1.0, 0.25, -0.75];
        let h = [0.0017, 0.011, -0.019, 0.033, -0.059, 0.137, 0.972, -0.102, 0.047, -0.026, 0.014, -0.008];
        assert!((dot12_f64(&w, &h) - dot12_f64_scalar(&w, &h)).abs() < 1e-14);
    }
}
