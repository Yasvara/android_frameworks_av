/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * NEON128-accelerated 10-bit HDR P010 -> packed ABGR2101010 conversion.
 * Processes 8 pixels/iter via AArch64 NEON128 widening arithmetic + scalar tail.
 */
void cc_rs_p010_to_abgr2101010(const uint16_t* src_y, const uint16_t* src_uv, uint8_t* dst,
                              size_t crop_width, size_t crop_height, size_t src_stride_u16,
                              size_t dst_stride_bytes, int32_t c_y, int32_t c_b_u,
                              int32_t c_neg_g_u, int32_t c_neg_g_v, int32_t c_r_v, int32_t c_64);

/**
 * NEON128-accelerated 8-bit NV21 (semi-planar VU interleaved) -> RGB565 conversion.
 * Processes 16 pixels/iter via AArch64 NEON128 + scalar tail.
 */
void cc_rs_nv21_to_rgb565(const uint8_t* src_y, const uint8_t* src_vu, uint8_t* dst,
                          size_t crop_width, size_t crop_height, size_t src_stride_y,
                          size_t src_stride_vu, size_t dst_stride_bytes, int32_t c_y,
                          int32_t c_b_u, int32_t c_neg_g_u, int32_t c_neg_g_v, int32_t c_r_v,
                          int32_t c_16);

#ifdef __cplusplus
}
#endif
