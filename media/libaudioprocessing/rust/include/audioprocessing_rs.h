#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Float32 Mixer Kernels (mixer_ops_f32.rs) ----
void ap_rs_mix_f32_vol_stereo(float* out, const float* inp, size_t frame_count,
                              float vol_l, float vol_r, bool accumulate);
void ap_rs_mix_f32_vol_ramp_stereo(float* out, const float* inp, size_t frame_count,
                                   float vol_l, float vol_r, float inc_l, float inc_r,
                                   bool accumulate);
void ap_rs_mix_f32_vol_multi(float* out, const float* inp, size_t frame_count,
                             size_t channels, const float* vols, bool accumulate);
void ap_rs_mix_f32_vol_ramp_multi(float* out, const float* inp, size_t frame_count,
                                  size_t channels, const float* vols, const float* incs,
                                  bool accumulate);
void ap_rs_mix_f32_aux(float* aux, const float* inp, size_t frame_count,
                       size_t channels, float aux_vol, float aux_inc);
void ap_rs_mix_f32_vol_clamp_stereo(int16_t* out, const float* inp, size_t frame_count,
                                    float vol_l, float vol_r, bool accumulate);

// ---- Int16 / Q4.12 / Q4.27 Fixed-Point Mixer Kernels (mixer_ops_i16.rs) ----
void ap_rs_mix_i16_to_i32_vol_stereo(int32_t* out, const int16_t* inp, size_t frame_count,
                                     int32_t vol_l, int32_t vol_r, bool accumulate);
void ap_rs_mix_i16_to_i32_ramp_stereo(int32_t* out, const int16_t* inp, size_t frame_count,
                                      int32_t vol_l, int32_t vol_r, int32_t inc_l, int32_t inc_r,
                                      bool accumulate);
void ap_rs_mix_i16_to_i16_vol_stereo(int16_t* out, const int16_t* inp, size_t frame_count,
                                     int32_t vol_l, int32_t vol_r, bool accumulate);
void ap_rs_mix_i16_to_i16_ramp_stereo(int16_t* out, const int16_t* inp, size_t frame_count,
                                      int32_t vol_l, int32_t vol_r, int32_t inc_l, int32_t inc_r,
                                      bool accumulate);
void ap_rs_mix_i16_to_i32_vol_mono_expand(int32_t* out, const int16_t* inp, size_t frame_count,
                                          int32_t vol_l, int32_t vol_r, bool accumulate);
void ap_rs_mix_i16_to_i32_ramp_mono_expand(int32_t* out, const int16_t* inp, size_t frame_count,
                                           int32_t vol_l, int32_t vol_r,
                                           int32_t inc_l, int32_t inc_r, bool accumulate);
void ap_rs_mix_i16_to_i32_vol_multi(int32_t* out, const int16_t* inp, size_t frame_count,
                                    size_t channels, int32_t vol, bool accumulate);
void ap_rs_mix_i16_to_i32_ramp_multi(int32_t* out, const int16_t* inp, size_t frame_count,
                                     size_t channels, int32_t vol, int32_t inc, bool accumulate);
void ap_rs_mix_i16_to_i16_vol_multi(int16_t* out, const int16_t* inp, size_t frame_count,
                                    size_t channels, int32_t vol, bool accumulate);
void ap_rs_mix_i16_to_i16_ramp_multi(int16_t* out, const int16_t* inp, size_t frame_count,
                                     size_t channels, int32_t vol, int32_t inc, bool accumulate);
void ap_rs_mix_i16_to_i32_aux(int32_t* aux, const int16_t* inp, size_t frame_count,
                              size_t channels, int32_t aux_vol, int32_t aux_inc);
void ap_rs_clamp_i32_q4_27_to_i16(int16_t* out, const int32_t* inp, size_t sample_count);

// ---- Track-level & Haptic Mixer Kernels (mixer_track_ops.rs) ----
void ap_rs_one_track_i16_stereo_no_resample(int16_t* out, const int16_t* inp, size_t frame_count,
                                            int32_t vol_l, int32_t vol_r,
                                            int32_t inc_l, int32_t inc_r);
void ap_rs_scale_haptic_f32(float* dst, const float* src, size_t sample_count,
                            float scale, float max_amplitude);
void ap_rs_zero_f32(float* buf, size_t sample_count);
void ap_rs_zero_i32(int32_t* buf, size_t sample_count);
void ap_rs_interleave_stereo_f32(float* dst, const float* left, const float* right,
                                 size_t frame_count);
void ap_rs_deinterleave_stereo_f32(float* left, float* right, const float* src,
                                   size_t frame_count);

// ---- Kaiser Polyphase FIR Generator (fir_gen.rs) ----
int32_t ap_rs_fir_gen_f32(float* coefs, int32_t num_phases, int32_t half_num_coefs,
                          double stop_band_attenuation_db, double cut_off_freq,
                          double gain, bool use_unity_gain);
int32_t ap_rs_fir_gen_i16(int16_t* coefs, int32_t num_phases, int32_t half_num_coefs,
                          double stop_band_attenuation_db, double cut_off_freq,
                          double gain, bool use_unity_gain);

// ---- Polyphase FIR Resampler Float32 (fir_process_f32.rs) ----
size_t fir_process_f32_block(const float* impulse, size_t half_num_coefs, uint32_t phase_wrap,
                             uint32_t phase_frac, uint32_t phase_inc, uint32_t phase_shift,
                             const float* coefs, float* out, size_t out_frames,
                             float vol_l, float vol_r, size_t channels, bool interpolate,
                             uint32_t* out_phase_frac, size_t* out_consumed_frames);
void fir_process_f32_frame(const float* impulse, size_t half_num_coefs, uint32_t phase_wrap,
                           uint32_t phase_frac, uint32_t phase_shift, const float* coefs,
                           float* out, float vol_l, float vol_r, size_t channels,
                           bool interpolate);
void fir_process_l_f32(float* out, size_t half_num_coefs, const float* coefs_p,
                       const float* coefs_n, const float* s_p, const float* s_n,
                       float vol_l, float vol_r, size_t channels);
void fir_process_f32(float* out, size_t half_num_coefs, const float* coefs_p,
                     const float* coefs_n, const float* coefs_p1, const float* coefs_n1,
                     const float* s_p, const float* s_n, float lerp_p,
                     float vol_l, float vol_r, size_t channels);

// ---- Polyphase FIR Resampler Int16 (fir_process_i16.rs) ----
size_t ap_rs_fir_process_i16(int32_t* out, size_t out_frames, const int16_t* inp,
                             size_t in_frames, const int16_t* coefs, size_t half_num_coefs,
                             uint32_t shift, uint32_t phase_wrap, uint32_t phase_inc,
                             uint32_t* phase_in_out, size_t channels,
                             int32_t vol_l, int32_t vol_r, bool interpolate);
size_t ap_rs_fir_process_i16_ex(int32_t* out, size_t out_frames, const int16_t* inp,
                                size_t in_frames, const int16_t* coefs, size_t half_num_coefs,
                                uint32_t shift, uint32_t phase_wrap, uint32_t phase_inc,
                                uint32_t* phase_in_out, size_t* in_consumed_out, size_t channels,
                                int32_t vol_l, int32_t vol_r, bool interpolate);
void ap_rs_fir_frame_i16(int32_t* out, const int16_t* impulse, const int16_t* coefs,
                         size_t half_num_coefs, uint32_t phase, uint32_t phase_wrap,
                         uint32_t shift, size_t channels, int32_t vol_l, int32_t vol_r,
                         bool interpolate);

// ---- Cubic Resampler (resampler_cubic.rs) ----
typedef struct ApCubicChannelState {
    int32_t a;
    int32_t b;
    int32_t c;
    int32_t y0;
    int32_t y1;
    int32_t y2;
    int32_t y3;
} ApCubicChannelState;

void ap_rs_cubic_init_state(ApCubicChannelState* st);
size_t ap_rs_cubic_resample_mono16(ApCubicChannelState* st, int32_t* out, size_t out_frames,
                                   const int16_t* inp, size_t in_frames, uint32_t* phase_in_out,
                                   uint32_t phase_inc, int32_t vol_l, int32_t vol_r,
                                   size_t* consumed_in);
size_t ap_rs_cubic_resample_stereo16(ApCubicChannelState* st_l, ApCubicChannelState* st_r,
                                     int32_t* out, size_t out_frames, const int16_t* inp,
                                     size_t in_frames, uint32_t* phase_in_out, uint32_t phase_inc,
                                     int32_t vol_l, int32_t vol_r, size_t* consumed_in);

// ---- Linear Order1 Resampler (resampler_linear.rs) ----
typedef struct ApLinearState {
    int32_t x0_l;
    int32_t x0_r;
} ApLinearState;

size_t ap_rs_linear_resample_mono16(ApLinearState* st, int32_t* out, size_t out_frames,
                                    const int16_t* inp, size_t in_frames, uint32_t* phase_in_out,
                                    uint32_t phase_inc, int32_t vol_l, int32_t vol_r,
                                    size_t* consumed_in);
size_t ap_rs_linear_resample_stereo16(ApLinearState* st, int32_t* out, size_t out_frames,
                                      const int16_t* inp, size_t in_frames, uint32_t* phase_in_out,
                                      uint32_t phase_inc, int32_t vol_l, int32_t vol_r,
                                      size_t* consumed_in);

// ---- Sinc Resampler (resampler_sinc.rs) ----
size_t ap_rs_sinc_resample_stereo16(int16_t* state, int16_t** impulse, bool use_down,
                                    uint32_t* phase_in_out, uint32_t phase_inc,
                                    int32_t vol_l, int32_t vol_r, int32_t* out, size_t out_frames,
                                    const int16_t* inp, size_t in_frames, size_t* consumed_in);
size_t ap_rs_sinc_resample_mono16(int16_t* state, int16_t** impulse, bool use_down,
                                  uint32_t* phase_in_out, uint32_t phase_inc,
                                  int32_t vol_l, int32_t vol_r, int32_t* out, size_t out_frames,
                                  const int16_t* inp, size_t in_frames, size_t* consumed_in);

// ---- Format Conversion, Clamping & Channel Remix (format_remix.rs) ----
void ap_rs_clamp_f32_inplace(float* buf, size_t sample_count, float limit);
void ap_rs_adjust_channels_f32(float* dst, size_t dst_ch, const float* src, size_t src_ch,
                               size_t frame_count);
void ap_rs_adjust_channels_i16(int16_t* dst, size_t dst_ch, const int16_t* src, size_t src_ch,
                               size_t frame_count);
void ap_rs_convert_i16_to_f32(float* dst, const int16_t* src, size_t sample_count);
void ap_rs_convert_f32_to_i16(int16_t* dst, const float* src, size_t sample_count);
void ap_rs_convert_i32_to_f32(float* dst, const int32_t* src, size_t sample_count);
void ap_rs_convert_f32_to_i32(int32_t* dst, const float* src, size_t sample_count);
void ap_rs_remix_matrix_f32(float* dst, size_t dst_ch, const float* src, size_t src_ch,
                            const float* matrix, size_t frame_count);

#ifdef __cplusplus
}
#endif
