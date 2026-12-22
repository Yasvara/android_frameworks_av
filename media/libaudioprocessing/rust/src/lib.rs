//! Yasvara OS 17 `libaudioprocessing_rs` — Hardware-optimized Rust DSP kernels
//! for `libaudioprocessing` (AudioMixer, AudioResampler, BufferProviders, RecordBufferConverter).
//!
//! Optimized for SM8735 (Cortex-A720 + Cortex-X4, ARMv9.2 NEON/FMA/FP16) with
//! portable scalar fallbacks for host testing.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]
#![allow(unsafe_op_in_unsafe_fn)]

pub mod fir_gen;
pub mod fir_process_f32;
pub mod fir_process_i16;
pub mod format_remix;
pub mod mixer_ops_f32;
pub mod mixer_ops_i16;
pub mod mixer_track_ops;
pub mod resampler_cubic;
pub mod resampler_linear;
pub mod resampler_sinc;
