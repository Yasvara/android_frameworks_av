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

/** dst[i] += src[i] for i in 0..count (NEON128). */
void fx_rs_accumulate_f32(float* dst, const float* src, size_t count);

/** LoudnessEnhancer adaptive DRC in-place frame compressor. */
void fx_rs_drc_compress_f32(float* buffer, size_t frame_count, size_t channel_count,
                            float input_amp, float inverse_scale, float knee_threshold,
                            float alpha_attack, float alpha_release, float slope, float* state,
                            float* compressor_gain);

/** HapticGenerator Ramp::process (max(in[i], 0.0f)), aliasing-safe NEON128. */
void fx_rs_hg_ramp_f32(float* out, const float* in, size_t sample_count);

/** HapticGenerator SlowEnvelope abs stage (fabsf(in[i])), aliasing-safe NEON128. */
void fx_rs_hg_abs_f32(float* out, const float* in, size_t sample_count);

/** HapticGenerator Distortion coring: x = input_gain * in[i]; out[i] = x^3 / (thresh + x^2). */
void fx_rs_hg_distortion_coring_f32(float* out, const float* in, size_t sample_count,
                                    float input_gain, float cube_threshold);

/** HapticGenerator Distortion soft limiter in-place: buf[i] = output_gain * x / (1 + |x|). */
void fx_rs_hg_distortion_limiter_f32(float* buf, size_t sample_count, float output_gain);

/** Visualizer fused peak (max |x|) and sum of squares (sum x^2) in one NEON128 pass. */
void fx_rs_vis_peak_rms_sq_f32(const float* input, size_t sample_len, float* out_max_abs,
                               float* out_rms_sq_acc);

/** DynamicsProcessing EqPre/EqPost: complex[k] *= factors[k] (interleaved [re, im]). */
void fx_rs_dp_complex_scale_vec_f32(float* complex_interleaved, const float* factors,
                                    size_t bin_count);

/** DynamicsProcessing MBC/Limiter: complex[k] *= factor (interleaved [re, im]). */
void fx_rs_dp_complex_scale_scalar_f32(float* complex_interleaved, size_t bin_count, float factor);

/** DynamicsProcessing MBC/Limiter: sum(re^2 + im^2) over bin_count complex bins. */
float fx_rs_dp_complex_energy_sum_f32(const float* complex_interleaved, size_t bin_count);

#ifdef __cplusplus
}
#endif
