// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Rust Edition 2024 + baseline AArch64 NEON128 hotpaths for libstagefright_color_conversion.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_abgr2101010_scalar(
    y_val: i32,
    u_val: i32,
    v_val: i32,
    c_y: i32,
    c_b_u: i32,
    c_neg_g_u: i32,
    c_neg_g_v: i32,
    c_r_v: i32,
    c_64: i32,
) -> u32 {
    let y1 = y_val - c_64;
    let tmp = y1 * c_y + 128;
    let b = ((tmp + u_val * c_b_u) >> 8).clamp(0, 1023) as u32;
    let g = ((tmp + v_val * c_neg_g_v + u_val * c_neg_g_u) >> 8).clamp(0, 1023) as u32;
    let r = ((tmp + v_val * c_r_v) >> 8).clamp(0, 1023) as u32;
    r | (g << 10) | (b << 20) | 0xC000_0000
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_rgb565_scalar(
    y_val: i32,
    u_val: i32,
    v_val: i32,
    c_y: i32,
    c_b_u: i32,
    c_neg_g_u: i32,
    c_neg_g_v: i32,
    c_r_v: i32,
    c_16: i32,
) -> u16 {
    let y1 = y_val - c_16;
    let tmp = y1 * c_y + 128;
    let b = ((tmp + u_val * c_b_u) >> 8).clamp(0, 255) as u16;
    let g = ((tmp + v_val * c_neg_g_v + u_val * c_neg_g_u) >> 8).clamp(0, 255) as u16;
    let r = ((tmp + v_val * c_r_v) >> 8).clamp(0, 255) as u16;
    ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn pack_4px_abgr2101010_neon(
    y4: int32x4_t,
    u4: int32x4_t,
    v4: int32x4_t,
    vc_y: int32x4_t,
    vc_b_u: int32x4_t,
    vc_neg_g_u: int32x4_t,
    vc_neg_g_v: int32x4_t,
    vc_r_v: int32x4_t,
    v128: int32x4_t,
    vzero: int32x4_t,
    v1023: int32x4_t,
    valpha: uint32x4_t,
) -> uint32x4_t {
    // SAFETY: Pure AArch64 NEON128 register arithmetic with no memory accesses.
    unsafe {
        let tmp = vmlaq_s32(v128, y4, vc_y);
        let b = vminq_s32(vmaxq_s32(vshrq_n_s32(vmlaq_s32(tmp, u4, vc_b_u), 8), vzero), v1023);
        let g_sum = vmlaq_s32(vmlaq_s32(tmp, v4, vc_neg_g_v), u4, vc_neg_g_u);
        let g = vminq_s32(vmaxq_s32(vshrq_n_s32(g_sum, 8), vzero), v1023);
        let r = vminq_s32(vmaxq_s32(vshrq_n_s32(vmlaq_s32(tmp, v4, vc_r_v), 8), vzero), v1023);

        let ru = vreinterpretq_u32_s32(r);
        let gu = vshlq_n_u32(vreinterpretq_u32_s32(g), 10);
        let bu = vshlq_n_u32(vreinterpretq_u32_s32(b), 20);
        vorrq_u32(vorrq_u32(ru, gu), vorrq_u32(bu, valpha))
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn pack_4px_rgb565_neon(
    y4: int32x4_t,
    u4: int32x4_t,
    v4: int32x4_t,
    vc_y: int32x4_t,
    vc_b_u: int32x4_t,
    vc_neg_g_u: int32x4_t,
    vc_neg_g_v: int32x4_t,
    vc_r_v: int32x4_t,
    v128: int32x4_t,
    vzero: int32x4_t,
    v255: int32x4_t,
) -> uint16x4_t {
    // SAFETY: Pure AArch64 NEON128 register arithmetic with no memory accesses.
    unsafe {
        let tmp = vmlaq_s32(v128, y4, vc_y);
        let b = vminq_s32(vmaxq_s32(vshrq_n_s32(vmlaq_s32(tmp, u4, vc_b_u), 8), vzero), v255);
        let g_sum = vmlaq_s32(vmlaq_s32(tmp, v4, vc_neg_g_v), u4, vc_neg_g_u);
        let g = vminq_s32(vmaxq_s32(vshrq_n_s32(g_sum, 8), vzero), v255);
        let r = vminq_s32(vmaxq_s32(vshrq_n_s32(vmlaq_s32(tmp, v4, vc_r_v), 8), vzero), v255);

        let ru = vshlq_n_u32(vshrq_n_u32(vreinterpretq_u32_s32(r), 3), 11);
        let gu = vshlq_n_u32(vshrq_n_u32(vreinterpretq_u32_s32(g), 2), 5);
        let bu = vshrq_n_u32(vreinterpretq_u32_s32(b), 3);
        vmovn_u32(vorrq_u32(vorrq_u32(ru, gu), bu))
    }
}

/// NEON128-accelerated 10-bit HDR P010 -> packed ABGR2101010 conversion.
///
/// # Safety
/// - `src_y`, `src_uv`, and `dst` must be valid for the requested crop dimensions and strides.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cc_rs_p010_to_abgr2101010(
    mut src_y: *const u16,
    mut src_uv: *const u16,
    mut dst: *mut u8,
    crop_width: usize,
    crop_height: usize,
    src_stride_u16: usize,
    dst_stride_bytes: usize,
    c_y: i32,
    c_b_u: i32,
    c_neg_g_u: i32,
    c_neg_g_v: i32,
    c_r_v: i32,
    c_64: i32,
) {
    if src_y.is_null() || src_uv.is_null() || dst.is_null() || crop_width == 0 || crop_height == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: Pure NEON128 register constant initialization.
    let (vc_y, vc_b_u, vc_neg_g_u, vc_neg_g_v, vc_r_v, vc_64, v512, v128, vzero, v1023, valpha) =
        unsafe {
            (
                vdupq_n_s32(c_y),
                vdupq_n_s32(c_b_u),
                vdupq_n_s32(c_neg_g_u),
                vdupq_n_s32(c_neg_g_v),
                vdupq_n_s32(c_r_v),
                vdupq_n_s32(c_64),
                vdupq_n_s32(512),
                vdupq_n_s32(128),
                vdupq_n_s32(0),
                vdupq_n_s32(1023),
                vdupq_n_u32(0xC000_0000),
            )
        };

    for row in 0..crop_height {
        let mut x = 0usize;

        #[cfg(target_arch = "aarch64")]
        {
            while x + 8 <= crop_width {
                // SAFETY: `x + 8 <= crop_width` ensures 8 `u16` Y samples, 8 `u16` UV samples
                // (4 U + 4 V), and 32 bytes (8 `u32`) of output are in bounds.
                unsafe {
                    let vy_raw = vshrq_n_u16(vld1q_u16(src_y.add(x)), 6);
                    let y_lo =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vy_raw))), vc_64);
                    let y_hi =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(vy_raw))), vc_64);

                    let uv_pair = vld2_u16(src_uv.add(x));
                    let u4 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vshr_n_u16(uv_pair.0, 6))), v512);
                    let v4 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vshr_n_u16(uv_pair.1, 6))), v512);

                    let u_lo = vzip1q_s32(u4, u4);
                    let u_hi = vzip2q_s32(u4, u4);
                    let v_lo = vzip1q_s32(v4, v4);
                    let v_hi = vzip2q_s32(v4, v4);

                    let out_lo = pack_4px_abgr2101010_neon(
                        y_lo, u_lo, v_lo, vc_y, vc_b_u, vc_neg_g_u, vc_neg_g_v, vc_r_v, v128,
                        vzero, v1023, valpha,
                    );
                    let out_hi = pack_4px_abgr2101010_neon(
                        y_hi, u_hi, v_hi, vc_y, vc_b_u, vc_neg_g_u, vc_neg_g_v, vc_r_v, v128,
                        vzero, v1023, valpha,
                    );

                    let dst_u32 = dst.add(x * 4) as *mut u32;
                    vst1q_u32(dst_u32, out_lo);
                    vst1q_u32(dst_u32.add(4), out_hi);
                }
                x += 8;
            }
        }

        while x < crop_width {
            // SAFETY: `x < crop_width`; chroma pair is at `(x & !1)` and `(x & !1) + 1`.
            unsafe {
                let u = ((*src_uv.add(x) >> 6) as i32) - 512;
                let v = ((*src_uv.add(x + 1) >> 6) as i32) - 512;
                let y1 = (*src_y.add(x) >> 6) as i32;
                let p1 = pack_abgr2101010_scalar(
                    y1, u, v, c_y, c_b_u, c_neg_g_u, c_neg_g_v, c_r_v, c_64,
                );
                (dst.add(x * 4) as *mut u32).write_unaligned(p1);
                if x + 1 < crop_width {
                    let y2 = (*src_y.add(x + 1) >> 6) as i32;
                    let p2 = pack_abgr2101010_scalar(
                        y2, u, v, c_y, c_b_u, c_neg_g_u, c_neg_g_v, c_r_v, c_64,
                    );
                    (dst.add((x + 1) * 4) as *mut u32).write_unaligned(p2);
                }
            }
            x += 2;
        }

        // SAFETY: Caller guarantees row strides cover `crop_height` rows.
        unsafe {
            src_y = src_y.add(src_stride_u16);
            if (row & 1) != 0 {
                src_uv = src_uv.add(src_stride_u16);
            }
            dst = dst.add(dst_stride_bytes);
        }
    }
}

/// NEON128-accelerated 8-bit NV21 (semi-planar VU interleaved) -> RGB565 conversion.
///
/// # Safety
/// - `src_y`, `src_vu`, and `dst` must be valid for the requested crop dimensions and strides.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cc_rs_nv21_to_rgb565(
    mut src_y: *const u8,
    mut src_vu: *const u8,
    mut dst: *mut u8,
    crop_width: usize,
    crop_height: usize,
    src_stride_y: usize,
    src_stride_vu: usize,
    dst_stride_bytes: usize,
    c_y: i32,
    c_b_u: i32,
    c_neg_g_u: i32,
    c_neg_g_v: i32,
    c_r_v: i32,
    c_16: i32,
) {
    if src_y.is_null() || src_vu.is_null() || dst.is_null() || crop_width == 0 || crop_height == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: Pure NEON128 register constant initialization.
    let (vc_y, vc_b_u, vc_neg_g_u, vc_neg_g_v, vc_r_v, vc_16, v128, vzero, v255) = unsafe {
        (
            vdupq_n_s32(c_y),
            vdupq_n_s32(c_b_u),
            vdupq_n_s32(c_neg_g_u),
            vdupq_n_s32(c_neg_g_v),
            vdupq_n_s32(c_r_v),
            vdupq_n_s32(c_16),
            vdupq_n_s32(128),
            vdupq_n_s32(0),
            vdupq_n_s32(255),
        )
    };

    for row in 0..crop_height {
        let mut x = 0usize;

        #[cfg(target_arch = "aarch64")]
        {
            while x + 16 <= crop_width {
                // SAFETY: `x + 16 <= crop_width` ensures 16 Y bytes, 16 VU bytes (8 V + 8 U),
                // and 32 bytes (16 RGB565 `u16`) of output are in bounds.
                unsafe {
                    let vy = vld1q_u8(src_y.add(x));
                    let y16_lo = vmovl_u8(vget_low_u8(vy));
                    let y16_hi = vmovl_u8(vget_high_u8(vy));

                    let y0 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y16_lo))), vc_16);
                    let y1 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(y16_lo))), vc_16);
                    let y2 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(y16_hi))), vc_16);
                    let y3 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(y16_hi))), vc_16);

                    // NV21: interleaved [V0, U0, V1, U1, ...].
                    let vu_pair = vld2_u8(src_vu.add(x));
                    let v16 = vmovl_u8(vu_pair.0);
                    let u16 = vmovl_u8(vu_pair.1);

                    let v_lo4 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16))), v128);
                    let v_hi4 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v16))), v128);
                    let u_lo4 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16))), v128);
                    let u_hi4 =
                        vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16))), v128);

                    let p0 = pack_4px_rgb565_neon(
                        y0,
                        vzip1q_s32(u_lo4, u_lo4),
                        vzip1q_s32(v_lo4, v_lo4),
                        vc_y,
                        vc_b_u,
                        vc_neg_g_u,
                        vc_neg_g_v,
                        vc_r_v,
                        v128,
                        vzero,
                        v255,
                    );
                    let p1 = pack_4px_rgb565_neon(
                        y1,
                        vzip2q_s32(u_lo4, u_lo4),
                        vzip2q_s32(v_lo4, v_lo4),
                        vc_y,
                        vc_b_u,
                        vc_neg_g_u,
                        vc_neg_g_v,
                        vc_r_v,
                        v128,
                        vzero,
                        v255,
                    );
                    let p2 = pack_4px_rgb565_neon(
                        y2,
                        vzip1q_s32(u_hi4, u_hi4),
                        vzip1q_s32(v_hi4, v_hi4),
                        vc_y,
                        vc_b_u,
                        vc_neg_g_u,
                        vc_neg_g_v,
                        vc_r_v,
                        v128,
                        vzero,
                        v255,
                    );
                    let p3 = pack_4px_rgb565_neon(
                        y3,
                        vzip2q_s32(u_hi4, u_hi4),
                        vzip2q_s32(v_hi4, v_hi4),
                        vc_y,
                        vc_b_u,
                        vc_neg_g_u,
                        vc_neg_g_v,
                        vc_r_v,
                        v128,
                        vzero,
                        v255,
                    );

                    let dst_u16 = dst.add(x * 2) as *mut u16;
                    vst1q_u16(dst_u16, vcombine_u16(p0, p1));
                    vst1q_u16(dst_u16.add(8), vcombine_u16(p2, p3));
                }
                x += 16;
            }
        }

        while x < crop_width {
            // SAFETY: `x < crop_width`; chroma pair is at `x` (V) and `x + 1` (U).
            unsafe {
                let v = (*src_vu.add(x) as i32) - 128;
                let u = (*src_vu.add(x + 1) as i32) - 128;
                let y1 = *src_y.add(x) as i32;
                let p1 = pack_rgb565_scalar(y1, u, v, c_y, c_b_u, c_neg_g_u, c_neg_g_v, c_r_v, c_16);
                (dst.add(x * 2) as *mut u16).write_unaligned(p1);
                if x + 1 < crop_width {
                    let y2 = *src_y.add(x + 1) as i32;
                    let p2 =
                        pack_rgb565_scalar(y2, u, v, c_y, c_b_u, c_neg_g_u, c_neg_g_v, c_r_v, c_16);
                    (dst.add((x + 1) * 2) as *mut u16).write_unaligned(p2);
                }
            }
            x += 2;
        }

        // SAFETY: Caller guarantees row strides cover `crop_height` rows.
        unsafe {
            src_y = src_y.add(src_stride_y);
            if (row & 1) != 0 {
                src_vu = src_vu.add(src_stride_vu);
            }
            dst = dst.add(dst_stride_bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p010_to_abgr2101010_bit_exact() {
        // BT.2020 limited range coefficients
        let (c_y, c_b_u, c_neg_g_u, c_neg_g_v, c_r_v, c_64) = (298, 559, -49, -170, 439, 64);
        let w = 10usize;
        let h = 2usize;
        let src_y: Vec<u16> = (0..(w * h)).map(|i| (((100 + i * 37) % 1024) as u16) << 6).collect();
        let src_uv: Vec<u16> = (0..w).map(|i| (((256 + i * 53) % 1024) as u16) << 6).collect();
        let mut dst = vec![0u8; w * 4 * h];

        // SAFETY: Buffers sized for 10x2 frame.
        unsafe {
            cc_rs_p010_to_abgr2101010(
                src_y.as_ptr(),
                src_uv.as_ptr(),
                dst.as_mut_ptr(),
                w,
                h,
                w,
                w * 4,
                c_y,
                c_b_u,
                c_neg_g_u,
                c_neg_g_v,
                c_r_v,
                c_64,
            );
        }

        // Verify every pixel against reference C++ integer formula using `/ 256`.
        for y in 0..h {
            for x in 0..w {
                let yv = (src_y[y * w + x] >> 6) as i32 - c_64;
                let u = (src_uv[x & !1] >> 6) as i32 - 512;
                let v = (src_uv[(x & !1) + 1] >> 6) as i32 - 512;
                let tmp = yv * c_y + 128;
                let b = ((tmp + u * c_b_u) / 256).clamp(0, 1023) as u32;
                let g = ((tmp + v * c_neg_g_v + u * c_neg_g_u) / 256).clamp(0, 1023) as u32;
                let r = ((tmp + v * c_r_v) / 256).clamp(0, 1023) as u32;
                let expected = r | (g << 10) | (b << 20) | (3u32 << 30);
                let off = (y * w + x) * 4;
                let got = u32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
                assert_eq!(got, expected, "mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn test_nv21_to_rgb565_bit_exact() {
        let (c_y, c_b_u, c_neg_g_u, c_neg_g_v, c_r_v, c_16) = (298, 516, -100, -208, 409, 16);
        let w = 18usize;
        let h = 2usize;
        let src_y: Vec<u8> = (0..(w * h)).map(|i| ((20 + i * 7) % 240) as u8).collect();
        let src_vu: Vec<u8> = (0..w).map(|i| ((64 + i * 11) % 240) as u8).collect();
        let mut dst = vec![0u8; w * 2 * h];

        // SAFETY: Buffers sized for 18x2 frame.
        unsafe {
            cc_rs_nv21_to_rgb565(
                src_y.as_ptr(),
                src_vu.as_ptr(),
                dst.as_mut_ptr(),
                w,
                h,
                w,
                w,
                w * 2,
                c_y,
                c_b_u,
                c_neg_g_u,
                c_neg_g_v,
                c_r_v,
                c_16,
            );
        }

        for y in 0..h {
            for x in 0..w {
                let yv = src_y[y * w + x] as i32 - c_16;
                let v = src_vu[x & !1] as i32 - 128;
                let u = src_vu[(x & !1) + 1] as i32 - 128;
                let tmp = yv * c_y + 128;
                let b = ((tmp + u * c_b_u) / 256).clamp(0, 255) as u16;
                let g = ((tmp + v * c_neg_g_v + u * c_neg_g_u) / 256).clamp(0, 255) as u16;
                let r = ((tmp + v * c_r_v) / 256).clamp(0, 255) as u16;
                let expected = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
                let off = (y * w + x) * 2;
                let got = u16::from_le_bytes([dst[off], dst[off + 1]]);
                assert_eq!(got, expected, "mismatch at ({x}, {y})");
            }
        }
    }
}
