// Copyright (C) 2007 The Android Open Source Project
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

//! High-quality 16-tap polyphase windowed-sinc audio resampler DSP engine
//! ported from AOSP `AudioResamplerSinc` with AArch64 NEON acceleration
//! and a bit-exact portable scalar fallback.

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    int16x4_t, int16x4x2_t, int32x4_t, vadd_s32, vaddq_s32, vaddvq_s32, vdup_n_s32, vdupq_n_s32,
    vld1_s32, vld1q_s32, vld2_s16, vqdmulh_s32, vqdmulhq_s32, vrev64_s16, vset_lane_s32,
    vshll_n_s16, vst1_s32, vsubq_s32,
};

/// Number of fractional phase bits (Q2.30), allowing up to ~2x downsampling.
pub const K_NUM_PHASE_BITS: u32 = 30;
/// Bitmask for the fractional part of phase (`(1 << 30) - 1`).
pub const K_PHASE_MASK: u32 = (1u32 << K_NUM_PHASE_BITS) - 1;

/// Half the number of FIR taps (8 positive-side + 8 negative-side = 16 taps).
pub const RESAMPLE_FIR_NUM_COEF: usize = 8;
/// Number of polyphase table index bits (128 intervals, 129 rows).
pub const RESAMPLE_FIR_LERP_INT_BITS: u32 = 7;
/// Number of linear interpolation bits between adjacent polyphase rows.
pub const P_LERP_BITS: u32 = 15;

const C_SHIFT: u32 = K_NUM_PHASE_BITS - RESAMPLE_FIR_LERP_INT_BITS; // 23
const C_MASK: u32 = ((1u32 << RESAMPLE_FIR_LERP_INT_BITS) - 1) << C_SHIFT; // 0x3F80_0000
const P_SHIFT: u32 = K_NUM_PHASE_BITS - RESAMPLE_FIR_LERP_INT_BITS - P_LERP_BITS; // 8
const P_MASK: u32 = ((1u32 << P_LERP_BITS) - 1) << P_SHIFT; // 0x007F_FF00
const ONE: u32 = C_MASK | P_MASK; // 0x3FFF_FF00

/// Number of polyphase rows (`(1 << 7) + 1 = 129`).
pub const FIR_COEF_ROWS: usize = (1usize << RESAMPLE_FIR_LERP_INT_BITS) + 1;
/// Total number of `i32` entries per coefficient table (`129 * 8 = 1032`).
pub const FIR_COEF_LEN: usize = FIR_COEF_ROWS * RESAMPLE_FIR_NUM_COEF;

/// Total number of frames in the double-buffered ring state (`2 * 16 = 32`).
pub const RING_STATE_FRAMES: usize = RESAMPLE_FIR_NUM_COEF * 4;
/// Initial `impulse` offset in frames from `state` (`8 - 1 = 7`).
pub const RING_IMPULSE_INIT_FRAMES: usize = RESAMPLE_FIR_NUM_COEF - 1;
/// `ring_full` threshold in frames from `state` (`7 + 16 + 1 = 24`).
pub const RING_FULL_FRAMES: usize = RING_IMPULSE_INIT_FRAMES + (2 * RESAMPLE_FIR_NUM_COEF + 1);
/// Number of frames copied on ring wrap (`2 * 8 = 16`).
const RING_WRAP_FRAMES: usize = 2 * RESAMPLE_FIR_NUM_COEF;

/// Unity gain in U4.28 fixed-point (`1.0 == 0x1000_0000`).
pub const UNITY_GAIN_U4_28: i32 = 1 << 28;

#[repr(C, align(32))]
struct AlignedFirCoefs([i32; FIR_COEF_LEN]);

// cmd-line: fir -l 7 -s48000 -c 20478
static FIR_COEF_UP_ALIGNED: AlignedFirCoefs = AlignedFirCoefs([
    0x6d374bc7u32 as i32, 0x111c6ba0u32 as i32, 0xf3240e61u32 as i32, 0x07d14a38u32 as i32, 0xfc509e64u32 as i32, 0x0139cee9u32 as i32, 0xffc8c866u32 as i32, 0xfffcc300u32 as i32,
    0x6d35278au32 as i32, 0x103e8192u32 as i32, 0xf36b9dfdu32 as i32, 0x07bdfaa5u32 as i32, 0xfc5102d0u32 as i32, 0x013d618du32 as i32, 0xffc663b9u32 as i32, 0xfffd9592u32 as i32,
    0x6d2ebafeu32 as i32, 0x0f62811au32 as i32, 0xf3b3d8acu32 as i32, 0x07a9f399u32 as i32, 0xfc51d9a6u32 as i32, 0x0140bea5u32 as i32, 0xffc41212u32 as i32, 0xfffe631eu32 as i32,
    0x6d24069du32 as i32, 0x0e8875adu32 as i32, 0xf3fcb43eu32 as i32, 0x07953976u32 as i32, 0xfc53216fu32 as i32, 0x0143e67cu32 as i32, 0xffc1d373u32 as i32, 0xffff2b9fu32 as i32,
    0x6d150b35u32 as i32, 0x0db06a89u32 as i32, 0xf4462690u32 as i32, 0x077fd0acu32 as i32, 0xfc54d8aeu32 as i32, 0x0146d965u32 as i32, 0xffbfa7d9u32 as i32, 0xffffef10u32 as i32,
    0x6d01c9e3u32 as i32, 0x0cda6ab5u32 as i32, 0xf4902587u32 as i32, 0x0769bdafu32 as i32, 0xfc56fddau32 as i32, 0x014997bbu32 as i32, 0xffbd8f40u32 as i32, 0x0000ad6eu32 as i32,
    0x6cea4418u32 as i32, 0x0c0680feu32 as i32, 0xf4daa718u32 as i32, 0x07530501u32 as i32, 0xfc598f60u32 as i32, 0x014c21dbu32 as i32, 0xffbb89a1u32 as i32, 0x000166b6u32 as i32,
    0x6cce7b97u32 as i32, 0x0b34b7f5u32 as i32, 0xf525a143u32 as i32, 0x073bab28u32 as i32, 0xfc5c8ba5u32 as i32, 0x014e782au32 as i32, 0xffb996f3u32 as i32, 0x00021ae5u32 as i32,
    0x6cae7272u32 as i32, 0x0a6519f4u32 as i32, 0xf5710a17u32 as i32, 0x0723b4b4u32 as i32, 0xfc5ff105u32 as i32, 0x01509b14u32 as i32, 0xffb7b728u32 as i32, 0x0002c9fdu32 as i32,
    0x6c8a2b0fu32 as i32, 0x0997b116u32 as i32, 0xf5bcd7b1u32 as i32, 0x070b2639u32 as i32, 0xfc63bdd3u32 as i32, 0x01528b08u32 as i32, 0xffb5ea31u32 as i32, 0x000373fbu32 as i32,
    0x6c61a823u32 as i32, 0x08cc873cu32 as i32, 0xf609003fu32 as i32, 0x06f20453u32 as i32, 0xfc67f05au32 as i32, 0x0154487bu32 as i32, 0xffb42ffcu32 as i32, 0x000418e2u32 as i32,
    0x6c34ecb5u32 as i32, 0x0803a60au32 as i32, 0xf6557a00u32 as i32, 0x06d853a2u32 as i32, 0xfc6c86ddu32 as i32, 0x0155d3e8u32 as i32, 0xffb28876u32 as i32, 0x0004b8b3u32 as i32,
    0x6c03fc1cu32 as i32, 0x073d16e7u32 as i32, 0xf6a23b44u32 as i32, 0x06be18cdu32 as i32, 0xfc717f97u32 as i32, 0x01572dcfu32 as i32, 0xffb0f388u32 as i32, 0x00055371u32 as i32,
    0x6bced9ffu32 as i32, 0x0678e2fcu32 as i32, 0xf6ef3a6eu32 as i32, 0x06a3587eu32 as i32, 0xfc76d8bcu32 as i32, 0x015856b6u32 as i32, 0xffaf7118u32 as i32, 0x0005e921u32 as i32,
    0x6b958a54u32 as i32, 0x05b71332u32 as i32, 0xf73c6df4u32 as i32, 0x06881761u32 as i32, 0xfc7c9079u32 as i32, 0x01594f25u32 as i32, 0xffae010bu32 as i32, 0x000679c5u32 as i32,
    0x6b581163u32 as i32, 0x04f7b037u32 as i32, 0xf789cc61u32 as i32, 0x066c5a27u32 as i32, 0xfc82a4f4u32 as i32, 0x015a17abu32 as i32, 0xffaca344u32 as i32, 0x00070564u32 as i32,
    0x6b1673c1u32 as i32, 0x043ac276u32 as i32, 0xf7d74c53u32 as i32, 0x06502583u32 as i32, 0xfc89144du32 as i32, 0x015ab0dbu32 as i32, 0xffab57a1u32 as i32, 0x00078c04u32 as i32,
    0x6ad0b652u32 as i32, 0x0380521cu32 as i32, 0xf824e480u32 as i32, 0x06337e2au32 as i32, 0xfc8fdc9fu32 as i32, 0x015b1b4eu32 as i32, 0xffaa1e02u32 as i32, 0x00080dabu32 as i32,
    0x6a86de48u32 as i32, 0x02c86715u32 as i32, 0xf8728bb3u32 as i32, 0x061668d2u32 as i32, 0xfc96fbfcu32 as i32, 0x015b579eu32 as i32, 0xffa8f641u32 as i32, 0x00088a62u32 as i32,
    0x6a38f123u32 as i32, 0x0213090cu32 as i32, 0xf8c038d0u32 as i32, 0x05f8ea30u32 as i32, 0xfc9e7074u32 as i32, 0x015b666cu32 as i32, 0xffa7e039u32 as i32, 0x00090230u32 as i32,
    0x69e6f4b1u32 as i32, 0x01603f6eu32 as i32, 0xf90de2d1u32 as i32, 0x05db06fcu32 as i32, 0xfca63810u32 as i32, 0x015b485bu32 as i32, 0xffa6dbc0u32 as i32, 0x0009751eu32 as i32,
    0x6990ef0bu32 as i32, 0x00b01162u32 as i32, 0xf95b80cbu32 as i32, 0x05bcc3edu32 as i32, 0xfcae50d6u32 as i32, 0x015afe14u32 as i32, 0xffa5e8adu32 as i32, 0x0009e337u32 as i32,
    0x6936e697u32 as i32, 0x000285d0u32 as i32, 0xf9a909eau32 as i32, 0x059e25b5u32 as i32, 0xfcb6b8c4u32 as i32, 0x015a8843u32 as i32, 0xffa506d2u32 as i32, 0x000a4c85u32 as i32,
    0x68d8e206u32 as i32, 0xff57a35eu32 as i32, 0xf9f67577u32 as i32, 0x057f310au32 as i32, 0xfcbf6dd8u32 as i32, 0x0159e796u32 as i32, 0xffa43603u32 as i32, 0x000ab112u32 as i32,
    0x6876e855u32 as i32, 0xfeaf706fu32 as i32, 0xfa43bad2u32 as i32, 0x055fea9du32 as i32, 0xfcc86e09u32 as i32, 0x01591cc0u32 as i32, 0xffa3760eu32 as i32, 0x000b10ecu32 as i32,
    0x681100c9u32 as i32, 0xfe09f323u32 as i32, 0xfa90d17bu32 as i32, 0x0540571au32 as i32, 0xfcd1b74cu32 as i32, 0x01582878u32 as i32, 0xffa2c6c2u32 as i32, 0x000b6c1du32 as i32,
    0x67a732f4u32 as i32, 0xfd673159u32 as i32, 0xfaddb10cu32 as i32, 0x05207b2fu32 as i32, 0xfcdb4793u32 as i32, 0x01570b77u32 as i32, 0xffa227ecu32 as i32, 0x000bc2b3u32 as i32,
    0x673986acu32 as i32, 0xfcc730aau32 as i32, 0xfb2a513bu32 as i32, 0x05005b82u32 as i32, 0xfce51ccbu32 as i32, 0x0155c678u32 as i32, 0xffa19957u32 as i32, 0x000c14bbu32 as i32,
    0x66c80413u32 as i32, 0xfc29f670u32 as i32, 0xfb76a9ddu32 as i32, 0x04dffcb6u32 as i32, 0xfcef34e1u32 as i32, 0x01545a3cu32 as i32, 0xffa11acbu32 as i32, 0x000c6244u32 as i32,
    0x6652b392u32 as i32, 0xfb8f87bdu32 as i32, 0xfbc2b2e4u32 as i32, 0x04bf6369u32 as i32, 0xfcf98dbeu32 as i32, 0x0152c783u32 as i32, 0xffa0ac11u32 as i32, 0x000cab5cu32 as i32,
    0x65d99dd5u32 as i32, 0xfaf7e963u32 as i32, 0xfc0e6461u32 as i32, 0x049e9433u32 as i32, 0xfd04254au32 as i32, 0x01510f13u32 as i32, 0xffa04cf0u32 as i32, 0x000cf012u32 as i32,
    0x655ccbd3u32 as i32, 0xfa631fefu32 as i32, 0xfc59b685u32 as i32, 0x047d93a8u32 as i32, 0xfd0ef969u32 as i32, 0x014f31b2u32 as i32, 0xff9ffd2cu32 as i32, 0x000d3075u32 as i32,
    0x64dc46c3u32 as i32, 0xf9d12fabu32 as i32, 0xfca4a19fu32 as i32, 0x045c6654u32 as i32, 0xfd1a0801u32 as i32, 0x014d3029u32 as i32, 0xff9fbc89u32 as i32, 0x000d6c97u32 as i32,
    0x64581823u32 as i32, 0xf9421c9du32 as i32, 0xfcef1e20u32 as i32, 0x043b10bdu32 as i32, 0xfd254ef4u32 as i32, 0x014b0b45u32 as i32, 0xff9f8ac9u32 as i32, 0x000da486u32 as i32,
    0x63d049b4u32 as i32, 0xf8b5ea87u32 as i32, 0xfd392498u32 as i32, 0x04199760u32 as i32, 0xfd30cc24u32 as i32, 0x0148c3d2u32 as i32, 0xff9f67aeu32 as i32, 0x000dd854u32 as i32,
    0x6344e578u32 as i32, 0xf82c9ce7u32 as i32, 0xfd82adbau32 as i32, 0x03f7feb4u32 as i32, 0xfd3c7d73u32 as i32, 0x01465a9fu32 as i32, 0xff9f52f7u32 as i32, 0x000e0812u32 as i32,
    0x62b5f5b2u32 as i32, 0xf7a636fau32 as i32, 0xfdcbb25au32 as i32, 0x03d64b27u32 as i32, 0xfd4860c2u32 as i32, 0x0143d07fu32 as i32, 0xff9f4c65u32 as i32, 0x000e33d3u32 as i32,
    0x622384e8u32 as i32, 0xf722bbb5u32 as i32, 0xfe142b6eu32 as i32, 0x03b4811du32 as i32, 0xfd5473f3u32 as i32, 0x01412643u32 as i32, 0xff9f53b4u32 as i32, 0x000e5ba7u32 as i32,
    0x618d9ddcu32 as i32, 0xf6a22dcfu32 as i32, 0xfe5c120fu32 as i32, 0x0392a4f4u32 as i32, 0xfd60b4e7u32 as i32, 0x013e5cc0u32 as i32, 0xff9f68a1u32 as i32, 0x000e7fa1u32 as i32,
    0x60f44b91u32 as i32, 0xf6248fb6u32 as i32, 0xfea35f79u32 as i32, 0x0370bafcu32 as i32, 0xfd6d2180u32 as i32, 0x013b74cau32 as i32, 0xff9f8ae9u32 as i32, 0x000e9fd5u32 as i32,
    0x60579947u32 as i32, 0xf5a9e398u32 as i32, 0xfeea0d0cu32 as i32, 0x034ec77fu32 as i32, 0xfd79b7a1u32 as i32, 0x01386f3au32 as i32, 0xff9fba47u32 as i32, 0x000ebc54u32 as i32,
    0x5fb79278u32 as i32, 0xf5322b61u32 as i32, 0xff30144au32 as i32, 0x032ccebbu32 as i32, 0xfd86752eu32 as i32, 0x01354ce7u32 as i32, 0xff9ff674u32 as i32, 0x000ed533u32 as i32,
    0x5f1442dcu32 as i32, 0xf4bd68b6u32 as i32, 0xff756edcu32 as i32, 0x030ad4e1u32 as i32, 0xfd93580du32 as i32, 0x01320ea9u32 as i32, 0xffa03f2bu32 as i32, 0x000eea84u32 as i32,
    0x5e6db665u32 as i32, 0xf44b9cfeu32 as i32, 0xffba168du32 as i32, 0x02e8de19u32 as i32, 0xfda05e23u32 as i32, 0x012eb55au32 as i32, 0xffa09425u32 as i32, 0x000efc5cu32 as i32,
    0x5dc3f93cu32 as i32, 0xf3dcc959u32 as i32, 0xfffe054eu32 as i32, 0x02c6ee7fu32 as i32, 0xfdad855bu32 as i32, 0x012b41d3u32 as i32, 0xffa0f519u32 as i32, 0x000f0aceu32 as i32,
    0x5d1717c4u32 as i32, 0xf370eea9u32 as i32, 0x00413536u32 as i32, 0x02a50a22u32 as i32, 0xfdbacb9eu32 as i32, 0x0127b4f1u32 as i32, 0xffa161bfu32 as i32, 0x000f15efu32 as i32,
    0x5c671e96u32 as i32, 0xf3080d8cu32 as i32, 0x0083a081u32 as i32, 0x02833506u32 as i32, 0xfdc82edbu32 as i32, 0x01240f8eu32 as i32, 0xffa1d9cfu32 as i32, 0x000f1dd2u32 as i32,
    0x5bb41a80u32 as i32, 0xf2a2265eu32 as i32, 0x00c54190u32 as i32, 0x02617321u32 as i32, 0xfdd5ad01u32 as i32, 0x01205285u32 as i32, 0xffa25cfeu32 as i32, 0x000f228du32 as i32,
    0x5afe1886u32 as i32, 0xf23f393bu32 as i32, 0x010612ebu32 as i32, 0x023fc85cu32 as i32, 0xfde34403u32 as i32, 0x011c7eb2u32 as i32, 0xffa2eb04u32 as i32, 0x000f2434u32 as i32,
    0x5a4525dfu32 as i32, 0xf1df45fdu32 as i32, 0x01460f41u32 as i32, 0x021e3891u32 as i32, 0xfdf0f1d6u32 as i32, 0x011894f0u32 as i32, 0xffa38395u32 as i32, 0x000f22dcu32 as i32,
    0x59894ff3u32 as i32, 0xf1824c3eu32 as i32, 0x01853165u32 as i32, 0x01fcc78fu32 as i32, 0xfdfeb475u32 as i32, 0x0114961bu32 as i32, 0xffa42668u32 as i32, 0x000f1e99u32 as i32,
    0x58caa45bu32 as i32, 0xf1284b58u32 as i32, 0x01c37452u32 as i32, 0x01db7914u32 as i32, 0xfe0c89dbu32 as i32, 0x0110830fu32 as i32, 0xffa4d332u32 as i32, 0x000f1781u32 as i32,
    0x580930e1u32 as i32, 0xf0d14267u32 as i32, 0x0200d32cu32 as i32, 0x01ba50d2u32 as i32, 0xfe1a7009u32 as i32, 0x010c5ca6u32 as i32, 0xffa589a6u32 as i32, 0x000f0da8u32 as i32,
    0x5745037cu32 as i32, 0xf07d3043u32 as i32, 0x023d493cu32 as i32, 0x0199526bu32 as i32, 0xfe286505u32 as i32, 0x010823bau32 as i32, 0xffa6497cu32 as i32, 0x000f0125u32 as i32,
    0x567e2a51u32 as i32, 0xf02c138au32 as i32, 0x0278d1f2u32 as i32, 0x01788170u32 as i32, 0xfe3666d5u32 as i32, 0x0103d927u32 as i32, 0xffa71266u32 as i32, 0x000ef20bu32 as i32,
    0x55b4b3afu32 as i32, 0xefddea9au32 as i32, 0x02b368e6u32 as i32, 0x0157e166u32 as i32, 0xfe447389u32 as i32, 0x00ff7dc4u32 as i32, 0xffa7e41au32 as i32, 0x000ee070u32 as i32,
    0x54e8ae13u32 as i32, 0xef92b393u32 as i32, 0x02ed09d7u32 as i32, 0x013775bfu32 as i32, 0xfe528931u32 as i32, 0x00fb126bu32 as i32, 0xffa8be4cu32 as i32, 0x000ecc69u32 as i32,
    0x541a281eu32 as i32, 0xef4a6c58u32 as i32, 0x0325b0adu32 as i32, 0x011741dfu32 as i32, 0xfe60a5e5u32 as i32, 0x00f697f3u32 as i32, 0xffa9a0b1u32 as i32, 0x000eb60bu32 as i32,
    0x5349309eu32 as i32, 0xef051290u32 as i32, 0x035d5977u32 as i32, 0x00f7491au32 as i32, 0xfe6ec7c0u32 as i32, 0x00f20f32u32 as i32, 0xffaa8afeu32 as i32, 0x000e9d6bu32 as i32,
    0x5275d684u32 as i32, 0xeec2a3a3u32 as i32, 0x0394006au32 as i32, 0x00d78eb3u32 as i32, 0xfe7cece2u32 as i32, 0x00ed78ffu32 as i32, 0xffab7ce7u32 as i32, 0x000e829eu32 as i32,
    0x51a028e8u32 as i32, 0xee831cc3u32 as i32, 0x03c9a1e5u32 as i32, 0x00b815dau32 as i32, 0xfe8b1373u32 as i32, 0x00e8d62du32 as i32, 0xffac7621u32 as i32, 0x000e65bau32 as i32,
    0x50c83704u32 as i32, 0xee467ae1u32 as i32, 0x03fe3a6fu32 as i32, 0x0098e1b3u32 as i32, 0xfe99399fu32 as i32, 0x00e4278fu32 as i32, 0xffad7662u32 as i32, 0x000e46d3u32 as i32,
    0x4fee1037u32 as i32, 0xee0cbab9u32 as i32, 0x0431c6b5u32 as i32, 0x0079f54cu32 as i32, 0xfea75d97u32 as i32, 0x00df6df7u32 as i32, 0xffae7d5fu32 as i32, 0x000e25fdu32 as i32,
    0x4f11c3feu32 as i32, 0xedd5d8cau32 as i32, 0x0464438cu32 as i32, 0x005b53a4u32 as i32, 0xfeb57d92u32 as i32, 0x00daaa34u32 as i32, 0xffaf8acdu32 as i32, 0x000e034fu32 as i32,
    0x4e3361f7u32 as i32, 0xeda1d15cu32 as i32, 0x0495adf2u32 as i32, 0x003cffa9u32 as i32, 0xfec397cfu32 as i32, 0x00d5dd16u32 as i32, 0xffb09e63u32 as i32, 0x000ddedbu32 as i32,
    0x4d52f9dfu32 as i32, 0xed70a07du32 as i32, 0x04c6030du32 as i32, 0x001efc35u32 as i32, 0xfed1aa92u32 as i32, 0x00d10769u32 as i32, 0xffb1b7d8u32 as i32, 0x000db8b7u32 as i32,
    0x4c709b8eu32 as i32, 0xed424205u32 as i32, 0x04f54029u32 as i32, 0x00014c12u32 as i32, 0xfedfb425u32 as i32, 0x00cc29f7u32 as i32, 0xffb2d6e1u32 as i32, 0x000d90f6u32 as i32,
    0x4b8c56f8u32 as i32, 0xed16b196u32 as i32, 0x052362bau32 as i32, 0xffe3f1f7u32 as i32, 0xfeedb2dau32 as i32, 0x00c7458au32 as i32, 0xffb3fb37u32 as i32, 0x000d67aeu32 as i32,
    0x4aa63c2cu32 as i32, 0xecedea99u32 as i32, 0x0550685du32 as i32, 0xffc6f08au32 as i32, 0xfefba508u32 as i32, 0x00c25ae8u32 as i32, 0xffb52490u32 as i32, 0x000d3cf1u32 as i32,
    0x49be5b50u32 as i32, 0xecc7e845u32 as i32, 0x057c4ed4u32 as i32, 0xffaa4a5du32 as i32, 0xff09890fu32 as i32, 0x00bd6ad7u32 as i32, 0xffb652a7u32 as i32, 0x000d10d5u32 as i32,
    0x48d4c4a2u32 as i32, 0xeca4a59bu32 as i32, 0x05a7140bu32 as i32, 0xff8e01f1u32 as i32, 0xff175d53u32 as i32, 0x00b87619u32 as i32, 0xffb78533u32 as i32, 0x000ce36bu32 as i32,
    0x47e98874u32 as i32, 0xec841d68u32 as i32, 0x05d0b612u32 as i32, 0xff7219b3u32 as i32, 0xff252042u32 as i32, 0x00b37d70u32 as i32, 0xffb8bbedu32 as i32, 0x000cb4c8u32 as i32,
    0x46fcb72du32 as i32, 0xec664a48u32 as i32, 0x05f93324u32 as i32, 0xff5693feu32 as i32, 0xff32d04fu32 as i32, 0x00ae8198u32 as i32, 0xffb9f691u32 as i32, 0x000c84ffu32 as i32,
    0x460e6148u32 as i32, 0xec4b26a2u32 as i32, 0x0620899eu32 as i32, 0xff3b731bu32 as i32, 0xff406bf8u32 as i32, 0x00a9834eu32 as i32, 0xffbb34d8u32 as i32, 0x000c5422u32 as i32,
    0x451e9750u32 as i32, 0xec32acb0u32 as i32, 0x0646b808u32 as i32, 0xff20b93eu32 as i32, 0xff4df1beu32 as i32, 0x00a4834cu32 as i32, 0xffbc767fu32 as i32, 0x000c2245u32 as i32,
    0x442d69deu32 as i32, 0xec1cd677u32 as i32, 0x066bbd0du32 as i32, 0xff066889u32 as i32, 0xff5b602cu32 as i32, 0x009f8249u32 as i32, 0xffbdbb42u32 as i32, 0x000bef79u32 as i32,
    0x433ae99cu32 as i32, 0xec099dcfu32 as i32, 0x068f9781u32 as i32, 0xfeec830du32 as i32, 0xff68b5d5u32 as i32, 0x009a80f8u32 as i32, 0xffbf02ddu32 as i32, 0x000bbbd2u32 as i32,
    0x4247273fu32 as i32, 0xebf8fc64u32 as i32, 0x06b2465bu32 as i32, 0xfed30ac5u32 as i32, 0xff75f153u32 as i32, 0x0095800cu32 as i32, 0xffc04d0fu32 as i32, 0x000b8760u32 as i32,
    0x41523389u32 as i32, 0xebeaebafu32 as i32, 0x06d3c8bbu32 as i32, 0xfeba0199u32 as i32, 0xff831148u32 as i32, 0x00908034u32 as i32, 0xffc19996u32 as i32, 0x000b5235u32 as i32,
    0x405c1f43u32 as i32, 0xebdf6500u32 as i32, 0x06f41de3u32 as i32, 0xfea16960u32 as i32, 0xff90145eu32 as i32, 0x008b821bu32 as i32, 0xffc2e832u32 as i32, 0x000b1c64u32 as i32,
    0x3f64fb40u32 as i32, 0xebd6617bu32 as i32, 0x0713453du32 as i32, 0xfe8943dcu32 as i32, 0xff9cf947u32 as i32, 0x0086866bu32 as i32, 0xffc438a3u32 as i32, 0x000ae5fcu32 as i32,
    0x3e6cd85bu32 as i32, 0xebcfda19u32 as i32, 0x07313e56u32 as i32, 0xfe7192bdu32 as i32, 0xffa9bebeu32 as i32, 0x00818dcbu32 as i32, 0xffc58aaau32 as i32, 0x000aaf0fu32 as i32,
    0x3d73c772u32 as i32, 0xebcbc7a7u32 as i32, 0x074e08e0u32 as i32, 0xfe5a579du32 as i32, 0xffb66386u32 as i32, 0x007c98deu32 as i32, 0xffc6de09u32 as i32, 0x000a77acu32 as i32,
    0x3c79d968u32 as i32, 0xebca22ccu32 as i32, 0x0769a4b2u32 as i32, 0xfe439407u32 as i32, 0xffc2e669u32 as i32, 0x0077a845u32 as i32, 0xffc83285u32 as i32, 0x000a3fe5u32 as i32,
    0x3b7f1f23u32 as i32, 0xebcae405u32 as i32, 0x078411c7u32 as i32, 0xfe2d496fu32 as i32, 0xffcf463au32 as i32, 0x0072bc9du32 as i32, 0xffc987e0u32 as i32, 0x000a07c9u32 as i32,
    0x3a83a989u32 as i32, 0xebce03aau32 as i32, 0x079d503bu32 as i32, 0xfe177937u32 as i32, 0xffdb81d6u32 as i32, 0x006dd680u32 as i32, 0xffcadde1u32 as i32, 0x0009cf67u32 as i32,
    0x3987897fu32 as i32, 0xebd379ebu32 as i32, 0x07b56051u32 as i32, 0xfe0224b0u32 as i32, 0xffe79820u32 as i32, 0x0068f687u32 as i32, 0xffcc344cu32 as i32, 0x000996ceu32 as i32,
    0x388acfe9u32 as i32, 0xebdb3ed5u32 as i32, 0x07cc426cu32 as i32, 0xfded4d13u32 as i32, 0xfff38806u32 as i32, 0x00641d44u32 as i32, 0xffcd8aebu32 as i32, 0x00095e0eu32 as i32,
    0x378d8da8u32 as i32, 0xebe54a4fu32 as i32, 0x07e1f712u32 as i32, 0xfdd8f38bu32 as i32, 0xffff507bu32 as i32, 0x005f4b4au32 as i32, 0xffcee183u32 as i32, 0x00092535u32 as i32,
    0x368fd397u32 as i32, 0xebf1941fu32 as i32, 0x07f67eecu32 as i32, 0xfdc5192du32 as i32, 0x000af07fu32 as i32, 0x005a8125u32 as i32, 0xffd037e0u32 as i32, 0x0008ec50u32 as i32,
    0x3591b28bu32 as i32, 0xec0013e8u32 as i32, 0x0809dac3u32 as i32, 0xfdb1befcu32 as i32, 0x00166718u32 as i32, 0x0055bf60u32 as i32, 0xffd18dccu32 as i32, 0x0008b36eu32 as i32,
    0x34933b50u32 as i32, 0xec10c12cu32 as i32, 0x081c0b84u32 as i32, 0xfd9ee5e7u32 as i32, 0x0021b355u32 as i32, 0x00510682u32 as i32, 0xffd2e311u32 as i32, 0x00087a9cu32 as i32,
    0x33947eabu32 as i32, 0xec23934fu32 as i32, 0x082d1239u32 as i32, 0xfd8c8eccu32 as i32, 0x002cd44du32 as i32, 0x004c570fu32 as i32, 0xffd4377du32 as i32, 0x000841e8u32 as i32,
    0x32958d55u32 as i32, 0xec388194u32 as i32, 0x083cf010u32 as i32, 0xfd7aba74u32 as i32, 0x0037c922u32 as i32, 0x0047b186u32 as i32, 0xffd58adeu32 as i32, 0x0008095du32 as i32,
    0x319677fau32 as i32, 0xec4f8322u32 as i32, 0x084ba654u32 as i32, 0xfd696998u32 as i32, 0x004290fcu32 as i32, 0x00431666u32 as i32, 0xffd6dd02u32 as i32, 0x0007d108u32 as i32,
    0x30974f3bu32 as i32, 0xec688f02u32 as i32, 0x08593671u32 as i32, 0xfd589cdcu32 as i32, 0x004d2b0eu32 as i32, 0x003e8628u32 as i32, 0xffd82dbau32 as i32, 0x000798f5u32 as i32,
    0x2f9823a8u32 as i32, 0xec839c22u32 as i32, 0x0865a1f1u32 as i32, 0xfd4854d3u32 as i32, 0x00579691u32 as i32, 0x003a0141u32 as i32, 0xffd97cd6u32 as i32, 0x00076130u32 as i32,
    0x2e9905c1u32 as i32, 0xeca0a156u32 as i32, 0x0870ea7eu32 as i32, 0xfd3891fdu32 as i32, 0x0061d2cau32 as i32, 0x00358824u32 as i32, 0xffdaca2au32 as i32, 0x000729c4u32 as i32,
    0x2d9a05f4u32 as i32, 0xecbf9558u32 as i32, 0x087b11deu32 as i32, 0xfd2954c8u32 as i32, 0x006bdf05u32 as i32, 0x00311b41u32 as i32, 0xffdc1588u32 as i32, 0x0006f2bbu32 as i32,
    0x2c9b349eu32 as i32, 0xece06ecbu32 as i32, 0x088419f6u32 as i32, 0xfd1a9d91u32 as i32, 0x0075ba95u32 as i32, 0x002cbb03u32 as i32, 0xffdd5ec6u32 as i32, 0x0006bc21u32 as i32,
    0x2b9ca203u32 as i32, 0xed032439u32 as i32, 0x088c04c8u32 as i32, 0xfd0c6ca2u32 as i32, 0x007f64dau32 as i32, 0x002867d2u32 as i32, 0xffdea5bbu32 as i32, 0x000685ffu32 as i32,
    0x2a9e5e57u32 as i32, 0xed27ac16u32 as i32, 0x0892d470u32 as i32, 0xfcfec233u32 as i32, 0x0088dd38u32 as i32, 0x00242213u32 as i32, 0xffdfea3cu32 as i32, 0x0006505fu32 as i32,
    0x29a079b2u32 as i32, 0xed4dfcc2u32 as i32, 0x08988b2au32 as i32, 0xfcf19e6bu32 as i32, 0x0092231eu32 as i32, 0x001fea27u32 as i32, 0xffe12c22u32 as i32, 0x00061b4bu32 as i32,
    0x28a30416u32 as i32, 0xed760c88u32 as i32, 0x089d2b4au32 as i32, 0xfce50161u32 as i32, 0x009b3605u32 as i32, 0x001bc06bu32 as i32, 0xffe26b48u32 as i32, 0x0005e6cbu32 as i32,
    0x27a60d6au32 as i32, 0xed9fd1a2u32 as i32, 0x08a0b740u32 as i32, 0xfcd8eb17u32 as i32, 0x00a4156bu32 as i32, 0x0017a53bu32 as i32, 0xffe3a788u32 as i32, 0x0005b2e8u32 as i32,
    0x26a9a57bu32 as i32, 0xedcb4237u32 as i32, 0x08a33196u32 as i32, 0xfccd5b82u32 as i32, 0x00acc0dau32 as i32, 0x001398ecu32 as i32, 0xffe4e0bfu32 as i32, 0x00057faau32 as i32,
    0x25addbf9u32 as i32, 0xedf8545bu32 as i32, 0x08a49cf0u32 as i32, 0xfcc25285u32 as i32, 0x00b537e1u32 as i32, 0x000f9bd2u32 as i32, 0xffe616c8u32 as i32, 0x00054d1au32 as i32,
    0x24b2c075u32 as i32, 0xee26fe17u32 as i32, 0x08a4fc0du32 as i32, 0xfcb7cff0u32 as i32, 0x00bd7a1cu32 as i32, 0x000bae3cu32 as i32, 0xffe74984u32 as i32, 0x00051b3eu32 as i32,
    0x23b86263u32 as i32, 0xee573562u32 as i32, 0x08a451c0u32 as i32, 0xfcadd386u32 as i32, 0x00c5872au32 as i32, 0x0007d075u32 as i32, 0xffe878d3u32 as i32, 0x0004ea1du32 as i32,
    0x22bed116u32 as i32, 0xee88f026u32 as i32, 0x08a2a0f8u32 as i32, 0xfca45cf7u32 as i32, 0x00cd5eb7u32 as i32, 0x000402c8u32 as i32, 0xffe9a494u32 as i32, 0x0004b9c0u32 as i32,
    0x21c61bc0u32 as i32, 0xeebc2444u32 as i32, 0x089fecbbu32 as i32, 0xfc9b6be5u32 as i32, 0x00d50075u32 as i32, 0x00004579u32 as i32, 0xffeaccaau32 as i32, 0x00048a2bu32 as i32,
    0x20ce516fu32 as i32, 0xeef0c78du32 as i32, 0x089c3824u32 as i32, 0xfc92ffe1u32 as i32, 0x00dc6c1eu32 as i32, 0xfffc98c9u32 as i32, 0xffebf0fau32 as i32, 0x00045b65u32 as i32,
    0x1fd7810fu32 as i32, 0xef26cfcau32 as i32, 0x08978666u32 as i32, 0xfc8b186du32 as i32, 0x00e3a175u32 as i32, 0xfff8fcf7u32 as i32, 0xffed1166u32 as i32, 0x00042d74u32 as i32,
    0x1ee1b965u32 as i32, 0xef5e32bdu32 as i32, 0x0891dac8u32 as i32, 0xfc83b4fcu32 as i32, 0x00eaa045u32 as i32, 0xfff5723du32 as i32, 0xffee2dd7u32 as i32, 0x0004005eu32 as i32,
    0x1ded0911u32 as i32, 0xef96e61cu32 as i32, 0x088b38a9u32 as i32, 0xfc7cd4f0u32 as i32, 0x00f16861u32 as i32, 0xfff1f8d2u32 as i32, 0xffef4632u32 as i32, 0x0003d426u32 as i32,
    0x1cf97e8bu32 as i32, 0xefd0df9au32 as i32, 0x0883a378u32 as i32, 0xfc76779eu32 as i32, 0x00f7f9a3u32 as i32, 0xffee90ebu32 as i32, 0xfff05a60u32 as i32, 0x0003a8d2u32 as i32,
    0x1c072823u32 as i32, 0xf00c14e1u32 as i32, 0x087b1ebcu32 as i32, 0xfc709c4du32 as i32, 0x00fe53efu32 as i32, 0xffeb3ab8u32 as i32, 0xfff16a4au32 as i32, 0x00037e65u32 as i32,
    0x1b1613ffu32 as i32, 0xf0487b98u32 as i32, 0x0871ae0du32 as i32, 0xfc6b4233u32 as i32, 0x0104772eu32 as i32, 0xffe7f666u32 as i32, 0xfff275dbu32 as i32, 0x000354e5u32 as i32,
    0x1a26501bu32 as i32, 0xf0860962u32 as i32, 0x08675516u32 as i32, 0xfc66687au32 as i32, 0x010a6353u32 as i32, 0xffe4c41eu32 as i32, 0xfff37d00u32 as i32, 0x00032c54u32 as i32,
    0x1937ea47u32 as i32, 0xf0c4b3e0u32 as i32, 0x085c1794u32 as i32, 0xfc620e3du32 as i32, 0x01101858u32 as i32, 0xffe1a408u32 as i32, 0xfff47fa5u32 as i32, 0x000304b7u32 as i32,
    0x184af025u32 as i32, 0xf10470b0u32 as i32, 0x084ff957u32 as i32, 0xfc5e328cu32 as i32, 0x0115963du32 as i32, 0xffde9646u32 as i32, 0xfff57db8u32 as i32, 0x0002de0eu32 as i32,
    0x175f6f2bu32 as i32, 0xf1453571u32 as i32, 0x0842fe3du32 as i32, 0xfc5ad465u32 as i32, 0x011add0bu32 as i32, 0xffdb9af8u32 as i32, 0xfff67729u32 as i32, 0x0002b85fu32 as i32,
    0x1675749eu32 as i32, 0xf186f7c0u32 as i32, 0x08352a35u32 as i32, 0xfc57f2beu32 as i32, 0x011fecd3u32 as i32, 0xffd8b23bu32 as i32, 0xfff76be9u32 as i32, 0x000293aau32 as i32,
    0x158d0d95u32 as i32, 0xf1c9ad40u32 as i32, 0x0826813eu32 as i32, 0xfc558c7cu32 as i32, 0x0124c5abu32 as i32, 0xffd5dc28u32 as i32, 0xfff85be8u32 as i32, 0x00026ff2u32 as i32,
    0x14a646f6u32 as i32, 0xf20d4b92u32 as i32, 0x08170767u32 as i32, 0xfc53a07bu32 as i32, 0x012967b1u32 as i32, 0xffd318d6u32 as i32, 0xfff9471bu32 as i32, 0x00024d39u32 as i32,
    0x13c12d73u32 as i32, 0xf251c85du32 as i32, 0x0806c0cbu32 as i32, 0xfc522d88u32 as i32, 0x012dd30au32 as i32, 0xffd06858u32 as i32, 0xfffa2d74u32 as i32, 0x00022b7fu32 as i32,
    0x12ddcd8fu32 as i32, 0xf297194du32 as i32, 0x07f5b193u32 as i32, 0xfc513266u32 as i32, 0x013207e4u32 as i32, 0xffcdcabeu32 as i32, 0xfffb0ee9u32 as i32, 0x00020ac7u32 as i32,
    0x11fc3395u32 as i32, 0xf2dd3411u32 as i32, 0x07e3ddf7u32 as i32, 0xfc50adccu32 as i32, 0x01360670u32 as i32, 0xffcb4014u32 as i32, 0xfffbeb70u32 as i32, 0x0001eb10u32 as i32,
    0x111c6ba0u32 as i32, 0xf3240e61u32 as i32, 0x07d14a38u32 as i32, 0xfc509e64u32 as i32, 0x0139cee9u32 as i32, 0xffc8c866u32 as i32, 0xfffcc300u32 as i32, 0x0001cc5cu32 as i32,
]);

// cmd-line: fir -l 7 -s48000 -c 17189
static FIR_COEF_DOWN_ALIGNED: AlignedFirCoefs = AlignedFirCoefs([
    0x5bacb6f4u32 as i32, 0x1ded1a1du32 as i32, 0xf0398d56u32 as i32, 0x0394f674u32 as i32, 0x0193a5f9u32 as i32, 0xfe66dbebu32 as i32, 0x00791043u32 as i32, 0xfffe6631u32 as i32,
    0x5bab6c81u32 as i32, 0x1d3ddccdu32 as i32, 0xf0421d2cu32 as i32, 0x03af9995u32 as i32, 0x01818dc9u32 as i32, 0xfe6bb63eu32 as i32, 0x0079812au32 as i32, 0xfffdc37du32 as i32,
    0x5ba78d37u32 as i32, 0x1c8f2cf9u32 as i32, 0xf04beb1du32 as i32, 0x03c9a04au32 as i32, 0x016f8acau32 as i32, 0xfe70a511u32 as i32, 0x0079e34du32 as i32, 0xfffd2545u32 as i32,
    0x5ba1194fu32 as i32, 0x1be11231u32 as i32, 0xf056f2c7u32 as i32, 0x03e309feu32 as i32, 0x015d9e64u32 as i32, 0xfe75a79fu32 as i32, 0x007a36e2u32 as i32, 0xfffc8b86u32 as i32,
    0x5b981122u32 as i32, 0x1b3393f8u32 as i32, 0xf0632fb7u32 as i32, 0x03fbd625u32 as i32, 0x014bc9fau32 as i32, 0xfe7abd23u32 as i32, 0x007a7c20u32 as i32, 0xfffbf639u32 as i32,
    0x5b8c7530u32 as i32, 0x1a86b9bfu32 as i32, 0xf0709d74u32 as i32, 0x04140449u32 as i32, 0x013a0ee9u32 as i32, 0xfe7fe4dbu32 as i32, 0x007ab33du32 as i32, 0xfffb655bu32 as i32,
    0x5b7e461au32 as i32, 0x19da8ae5u32 as i32, 0xf07f3776u32 as i32, 0x042b93fdu32 as i32, 0x01286e86u32 as i32, 0xfe851e05u32 as i32, 0x007adc72u32 as i32, 0xfffad8e4u32 as i32,
    0x5b6d84a8u32 as i32, 0x192f0eb7u32 as i32, 0xf08ef92du32 as i32, 0x044284e6u32 as i32, 0x0116ea22u32 as i32, 0xfe8a67ddu32 as i32, 0x007af7f6u32 as i32, 0xfffa50ceu32 as i32,
    0x5b5a31c6u32 as i32, 0x18844c70u32 as i32, 0xf09fddfeu32 as i32, 0x0458d6b7u32 as i32, 0x01058306u32 as i32, 0xfe8fc1a5u32 as i32, 0x007b0603u32 as i32, 0xfff9cd12u32 as i32,
    0x5b444e81u32 as i32, 0x17da4b37u32 as i32, 0xf0b1e143u32 as i32, 0x046e8933u32 as i32, 0x00f43a74u32 as i32, 0xfe952a9bu32 as i32, 0x007b06d4u32 as i32, 0xfff94da9u32 as i32,
    0x5b2bdc0eu32 as i32, 0x17311222u32 as i32, 0xf0c4fe50u32 as i32, 0x04839c29u32 as i32, 0x00e311a9u32 as i32, 0xfe9aa201u32 as i32, 0x007afaa1u32 as i32, 0xfff8d28cu32 as i32,
    0x5b10dbc2u32 as i32, 0x1688a832u32 as i32, 0xf0d9306du32 as i32, 0x04980f79u32 as i32, 0x00d209dbu32 as i32, 0xfea02719u32 as i32, 0x007ae1a7u32 as i32, 0xfff85bb1u32 as i32,
    0x5af34f18u32 as i32, 0x15e11453u32 as i32, 0xf0ee72dbu32 as i32, 0x04abe310u32 as i32, 0x00c12439u32 as i32, 0xfea5b926u32 as i32, 0x007abc20u32 as i32, 0xfff7e910u32 as i32,
    0x5ad337afu32 as i32, 0x153a5d5eu32 as i32, 0xf104c0d2u32 as i32, 0x04bf16e9u32 as i32, 0x00b061ebu32 as i32, 0xfeab576du32 as i32, 0x007a8a49u32 as i32, 0xfff77a9fu32 as i32,
    0x5ab09748u32 as i32, 0x14948a16u32 as i32, 0xf11c1583u32 as i32, 0x04d1ab0du32 as i32, 0x009fc413u32 as i32, 0xfeb10134u32 as i32, 0x007a4c5du32 as i32, 0xfff71057u32 as i32,
    0x5a8b6fc7u32 as i32, 0x13efa12cu32 as i32, 0xf1346c17u32 as i32, 0x04e39f93u32 as i32, 0x008f4bcbu32 as i32, 0xfeb6b5c0u32 as i32, 0x007a029au32 as i32, 0xfff6aa2bu32 as i32,
    0x5a63c336u32 as i32, 0x134ba937u32 as i32, 0xf14dbfb1u32 as i32, 0x04f4f4a2u32 as i32, 0x007efa29u32 as i32, 0xfebc745cu32 as i32, 0x0079ad3du32 as i32, 0xfff64812u32 as i32,
    0x5a3993c0u32 as i32, 0x12a8a8bbu32 as i32, 0xf1680b6eu32 as i32, 0x0505aa6au32 as i32, 0x006ed038u32 as i32, 0xfec23c50u32 as i32, 0x00794c82u32 as i32, 0xfff5ea02u32 as i32,
    0x5a0ce3b2u32 as i32, 0x1206a625u32 as i32, 0xf1834a63u32 as i32, 0x0515c12du32 as i32, 0x005ecf01u32 as i32, 0xfec80ce8u32 as i32, 0x0078e0a9u32 as i32, 0xfff58ff0u32 as i32,
    0x59ddb57fu32 as i32, 0x1165a7ccu32 as i32, 0xf19f77a0u32 as i32, 0x05253938u32 as i32, 0x004ef782u32 as i32, 0xfecde571u32 as i32, 0x007869eeu32 as i32, 0xfff539cfu32 as i32,
    0x59ac0bbau32 as i32, 0x10c5b3efu32 as i32, 0xf1bc8e31u32 as i32, 0x053412e4u32 as i32, 0x003f4ab4u32 as i32, 0xfed3c538u32 as i32, 0x0077e891u32 as i32, 0xfff4e794u32 as i32,
    0x5977e919u32 as i32, 0x1026d0b8u32 as i32, 0xf1da891bu32 as i32, 0x05424e9bu32 as i32, 0x002fc98au32 as i32, 0xfed9ab8fu32 as i32, 0x00775ccfu32 as i32, 0xfff49934u32 as i32,
    0x59415075u32 as i32, 0x0f890437u32 as i32, 0xf1f96360u32 as i32, 0x054feccfu32 as i32, 0x002074edu32 as i32, 0xfedf97c6u32 as i32, 0x0076c6e8u32 as i32, 0xfff44ea3u32 as i32,
    0x590844c9u32 as i32, 0x0eec5465u32 as i32, 0xf21917ffu32 as i32, 0x055cee03u32 as i32, 0x00114dc3u32 as i32, 0xfee58932u32 as i32, 0x00762719u32 as i32, 0xfff407d2u32 as i32,
    0x58ccc930u32 as i32, 0x0e50c723u32 as i32, 0xf239a1efu32 as i32, 0x056952c3u32 as i32, 0x000254e8u32 as i32, 0xfeeb7f27u32 as i32, 0x00757da3u32 as i32, 0xfff3c4b7u32 as i32,
    0x588ee0eau32 as i32, 0x0db6623bu32 as i32, 0xf25afc29u32 as i32, 0x05751baau32 as i32, 0xfff38b32u32 as i32, 0xfef178fcu32 as i32, 0x0074cac4u32 as i32, 0xfff38542u32 as i32,
    0x584e8f56u32 as i32, 0x0d1d2b5du32 as i32, 0xf27d219fu32 as i32, 0x0580495cu32 as i32, 0xffe4f171u32 as i32, 0xfef7760cu32 as i32, 0x00740ebbu32 as i32, 0xfff34968u32 as i32,
    0x580bd7f4u32 as i32, 0x0c85281fu32 as i32, 0xf2a00d43u32 as i32, 0x058adc8du32 as i32, 0xffd6886du32 as i32, 0xfefd75afu32 as i32, 0x007349c7u32 as i32, 0xfff3111bu32 as i32,
    0x57c6be67u32 as i32, 0x0bee5dffu32 as i32, 0xf2c3ba04u32 as i32, 0x0594d5fau32 as i32, 0xffc850e6u32 as i32, 0xff037744u32 as i32, 0x00727c27u32 as i32, 0xfff2dc4cu32 as i32,
    0x577f4670u32 as i32, 0x0b58d262u32 as i32, 0xf2e822ceu32 as i32, 0x059e366cu32 as i32, 0xffba4b98u32 as i32, 0xff097a29u32 as i32, 0x0071a61bu32 as i32, 0xfff2aaefu32 as i32,
    0x573573f2u32 as i32, 0x0ac48a92u32 as i32, 0xf30d428eu32 as i32, 0x05a6feb9u32 as i32, 0xffac7936u32 as i32, 0xff0f7dbfu32 as i32, 0x0070c7e1u32 as i32, 0xfff27cf3u32 as i32,
    0x56e94af1u32 as i32, 0x0a318bc1u32 as i32, 0xf333142fu32 as i32, 0x05af2fbfu32 as i32, 0xff9eda6du32 as i32, 0xff15816au32 as i32, 0x006fe1b8u32 as i32, 0xfff2524cu32 as i32,
    0x569acf90u32 as i32, 0x099fdb04u32 as i32, 0xf359929au32 as i32, 0x05b6ca6bu32 as i32, 0xff916fe1u32 as i32, 0xff1b848eu32 as i32, 0x006ef3dfu32 as i32, 0xfff22aeau32 as i32,
    0x564a0610u32 as i32, 0x090f7d57u32 as i32, 0xf380b8bau32 as i32, 0x05bdcfb2u32 as i32, 0xff843a32u32 as i32, 0xff218692u32 as i32, 0x006dfe94u32 as i32, 0xfff206bfu32 as i32,
    0x55f6f2d3u32 as i32, 0x0880779du32 as i32, 0xf3a88179u32 as i32, 0x05c44095u32 as i32, 0xff7739f7u32 as i32, 0xff2786e1u32 as i32, 0x006d0217u32 as i32, 0xfff1e5bbu32 as i32,
    0x55a19a5cu32 as i32, 0x07f2ce9bu32 as i32, 0xf3d0e7c2u32 as i32, 0x05ca1e1fu32 as i32, 0xff6a6fc1u32 as i32, 0xff2d84e5u32 as i32, 0x006bfea4u32 as i32, 0xfff1c7d0u32 as i32,
    0x554a0148u32 as i32, 0x076686fcu32 as i32, 0xf3f9e680u32 as i32, 0x05cf6965u32 as i32, 0xff5ddc1au32 as i32, 0xff33800eu32 as i32, 0x006af47bu32 as i32, 0xfff1acefu32 as i32,
    0x54f02c56u32 as i32, 0x06dba551u32 as i32, 0xf42378a0u32 as i32, 0x05d42387u32 as i32, 0xff517f86u32 as i32, 0xff3977cbu32 as i32, 0x0069e3d9u32 as i32, 0xfff19508u32 as i32,
    0x54942061u32 as i32, 0x06522e0fu32 as i32, 0xf44d9912u32 as i32, 0x05d84dafu32 as i32, 0xff455a80u32 as i32, 0xff3f6b8fu32 as i32, 0x0068ccfau32 as i32, 0xfff1800bu32 as i32,
    0x5435e263u32 as i32, 0x05ca258fu32 as i32, 0xf47842c5u32 as i32, 0x05dbe90fu32 as i32, 0xff396d7fu32 as i32, 0xff455acfu32 as i32, 0x0067b01eu32 as i32, 0xfff16de9u32 as i32,
    0x53d57774u32 as i32, 0x0543900du32 as i32, 0xf4a370adu32 as i32, 0x05def6e4u32 as i32, 0xff2db8f2u32 as i32, 0xff4b4503u32 as i32, 0x00668d80u32 as i32, 0xfff15e93u32 as i32,
    0x5372e4c6u32 as i32, 0x04be71abu32 as i32, 0xf4cf1dbfu32 as i32, 0x05e17873u32 as i32, 0xff223d40u32 as i32, 0xff5129a3u32 as i32, 0x0065655du32 as i32, 0xfff151f9u32 as i32,
    0x530e2facu32 as i32, 0x043ace6eu32 as i32, 0xf4fb44f4u32 as i32, 0x05e36f0du32 as i32, 0xff16facau32 as i32, 0xff57082eu32 as i32, 0x006437f1u32 as i32, 0xfff1480bu32 as i32,
    0x52a75d90u32 as i32, 0x03b8aa40u32 as i32, 0xf527e149u32 as i32, 0x05e4dc08u32 as i32, 0xff0bf1edu32 as i32, 0xff5ce021u32 as i32, 0x00630577u32 as i32, 0xfff140b9u32 as i32,
    0x523e73fdu32 as i32, 0x033808ebu32 as i32, 0xf554edbdu32 as i32, 0x05e5c0c6u32 as i32, 0xff0122fcu32 as i32, 0xff62b0fdu32 as i32, 0x0061ce2cu32 as i32, 0xfff13bf3u32 as i32,
    0x51d37897u32 as i32, 0x02b8ee22u32 as i32, 0xf5826555u32 as i32, 0x05e61eaeu32 as i32, 0xfef68e45u32 as i32, 0xff687a47u32 as i32, 0x00609249u32 as i32, 0xfff139aau32 as i32,
    0x5166711cu32 as i32, 0x023b5d76u32 as i32, 0xf5b0431au32 as i32, 0x05e5f733u32 as i32, 0xfeec340fu32 as i32, 0xff6e3b84u32 as i32, 0x005f520au32 as i32, 0xfff139cdu32 as i32,
    0x50f76368u32 as i32, 0x01bf5a5eu32 as i32, 0xf5de8218u32 as i32, 0x05e54bcdu32 as i32, 0xfee2149bu32 as i32, 0xff73f43du32 as i32, 0x005e0da8u32 as i32, 0xfff13c4cu32 as i32,
    0x5086556fu32 as i32, 0x0144e834u32 as i32, 0xf60d1d63u32 as i32, 0x05e41dfeu32 as i32, 0xfed83023u32 as i32, 0xff79a3feu32 as i32, 0x005cc55cu32 as i32, 0xfff14119u32 as i32,
    0x50134d3eu32 as i32, 0x00cc0a36u32 as i32, 0xf63c1012u32 as i32, 0x05e26f4eu32 as i32, 0xfece86dbu32 as i32, 0xff7f4a54u32 as i32, 0x005b7961u32 as i32, 0xfff14821u32 as i32,
    0x4f9e50ffu32 as i32, 0x0054c382u32 as i32, 0xf66b5544u32 as i32, 0x05e0414du32 as i32, 0xfec518f1u32 as i32, 0xff84e6d0u32 as i32, 0x005a29edu32 as i32, 0xfff15156u32 as i32,
    0x4f2766f2u32 as i32, 0xffdf171bu32 as i32, 0xf69ae81du32 as i32, 0x05dd9593u32 as i32, 0xfebbe68cu32 as i32, 0xff8a7905u32 as i32, 0x0058d738u32 as i32, 0xfff15ca8u32 as i32,
    0x4eae9571u32 as i32, 0xff6b07e7u32 as i32, 0xf6cac3c7u32 as i32, 0x05da6dbeu32 as i32, 0xfeb2efcdu32 as i32, 0xff900089u32 as i32, 0x0057817bu32 as i32, 0xfff16a07u32 as i32,
    0x4e33e2eeu32 as i32, 0xfef898aeu32 as i32, 0xf6fae373u32 as i32, 0x05d6cb72u32 as i32, 0xfeaa34d0u32 as i32, 0xff957cf4u32 as i32, 0x005628ecu32 as i32, 0xfff17962u32 as i32,
    0x4db755f3u32 as i32, 0xfe87cc1bu32 as i32, 0xf72b425bu32 as i32, 0x05d2b05cu32 as i32, 0xfea1b5a9u32 as i32, 0xff9aede0u32 as i32, 0x0054cdc0u32 as i32, 0xfff18aabu32 as i32,
    0x4d38f520u32 as i32, 0xfe18a4bcu32 as i32, 0xf75bdbbdu32 as i32, 0x05ce1e2du32 as i32, 0xfe997268u32 as i32, 0xffa052ecu32 as i32, 0x0053702du32 as i32, 0xfff19dd1u32 as i32,
    0x4cb8c72eu32 as i32, 0xfdab2501u32 as i32, 0xf78caae0u32 as i32, 0x05c9169du32 as i32, 0xfe916b15u32 as i32, 0xffa5abb8u32 as i32, 0x00521068u32 as i32, 0xfff1b2c5u32 as i32,
    0x4c36d2ebu32 as i32, 0xfd3f4f3du32 as i32, 0xf7bdab16u32 as i32, 0x05c39b6au32 as i32, 0xfe899fb2u32 as i32, 0xffaaf7e6u32 as i32, 0x0050aea5u32 as i32, 0xfff1c976u32 as i32,
    0x4bb31f3cu32 as i32, 0xfcd525a5u32 as i32, 0xf7eed7b4u32 as i32, 0x05bdae57u32 as i32, 0xfe82103fu32 as i32, 0xffb0371cu32 as i32, 0x004f4b17u32 as i32, 0xfff1e1d6u32 as i32,
    0x4b2db31au32 as i32, 0xfc6caa53u32 as i32, 0xf8202c1cu32 as i32, 0x05b7512eu32 as i32, 0xfe7abcb1u32 as i32, 0xffb56902u32 as i32, 0x004de5f1u32 as i32, 0xfff1fbd5u32 as i32,
    0x4aa69594u32 as i32, 0xfc05df40u32 as i32, 0xf851a3b6u32 as i32, 0x05b085bcu32 as i32, 0xfe73a4fbu32 as i32, 0xffba8d44u32 as i32, 0x004c7f66u32 as i32, 0xfff21764u32 as i32,
    0x4a1dcdceu32 as i32, 0xfba0c64bu32 as i32, 0xf88339f5u32 as i32, 0x05a94dd5u32 as i32, 0xfe6cc909u32 as i32, 0xffbfa38du32 as i32, 0x004b17a6u32 as i32, 0xfff23473u32 as i32,
    0x499362ffu32 as i32, 0xfb3d6133u32 as i32, 0xf8b4ea55u32 as i32, 0x05a1ab52u32 as i32, 0xfe6628c1u32 as i32, 0xffc4ab8fu32 as i32, 0x0049aee3u32 as i32, 0xfff252f3u32 as i32,
    0x49075c72u32 as i32, 0xfadbb19au32 as i32, 0xf8e6b059u32 as i32, 0x0599a00eu32 as i32, 0xfe5fc405u32 as i32, 0xffc9a4fcu32 as i32, 0x0048454bu32 as i32, 0xfff272d6u32 as i32,
    0x4879c185u32 as i32, 0xfa7bb908u32 as i32, 0xf9188793u32 as i32, 0x05912deau32 as i32, 0xfe599aafu32 as i32, 0xffce8f8au32 as i32, 0x0046db0fu32 as i32, 0xfff2940bu32 as i32,
    0x47ea99a9u32 as i32, 0xfa1d78e3u32 as i32, 0xf94a6b9bu32 as i32, 0x058856cdu32 as i32, 0xfe53ac97u32 as i32, 0xffd36af1u32 as i32, 0x0045705cu32 as i32, 0xfff2b686u32 as i32,
    0x4759ec60u32 as i32, 0xf9c0f276u32 as i32, 0xf97c5815u32 as i32, 0x057f1c9eu32 as i32, 0xfe4df98eu32 as i32, 0xffd836ebu32 as i32, 0x00440561u32 as i32, 0xfff2da36u32 as i32,
    0x46c7c140u32 as i32, 0xf96626f0u32 as i32, 0xf9ae48afu32 as i32, 0x0575814cu32 as i32, 0xfe48815eu32 as i32, 0xffdcf336u32 as i32, 0x00429a4au32 as i32, 0xfff2ff0du32 as i32,
    0x46341fedu32 as i32, 0xf90d1761u32 as i32, 0xf9e03924u32 as i32, 0x056b86c6u32 as i32, 0xfe4343d0u32 as i32, 0xffe19f91u32 as i32, 0x00412f43u32 as i32, 0xfff324fdu32 as i32,
    0x459f101du32 as i32, 0xf8b5c4beu32 as i32, 0xfa122537u32 as i32, 0x05612f00u32 as i32, 0xfe3e40a6u32 as i32, 0xffe63bc0u32 as i32, 0x003fc478u32 as i32, 0xfff34bf9u32 as i32,
    0x45089996u32 as i32, 0xf8602fdcu32 as i32, 0xfa4408bau32 as i32, 0x05567bf1u32 as i32, 0xfe39779au32 as i32, 0xffeac787u32 as i32, 0x003e5a12u32 as i32, 0xfff373f0u32 as i32,
    0x4470c42du32 as i32, 0xf80c5977u32 as i32, 0xfa75df87u32 as i32, 0x054b6f92u32 as i32, 0xfe34e867u32 as i32, 0xffef42afu32 as i32, 0x003cf03du32 as i32, 0xfff39cd7u32 as i32,
    0x43d797c7u32 as i32, 0xf7ba422bu32 as i32, 0xfaa7a586u32 as i32, 0x05400be1u32 as i32, 0xfe3092bfu32 as i32, 0xfff3ad01u32 as i32, 0x003b871fu32 as i32, 0xfff3c69fu32 as i32,
    0x433d1c56u32 as i32, 0xf769ea78u32 as i32, 0xfad956abu32 as i32, 0x053452dcu32 as i32, 0xfe2c7650u32 as i32, 0xfff8064bu32 as i32, 0x003a1ee3u32 as i32, 0xfff3f13au32 as i32,
    0x42a159dcu32 as i32, 0xf71b52c4u32 as i32, 0xfb0aeef6u32 as i32, 0x05284685u32 as i32, 0xfe2892c5u32 as i32, 0xfffc4e5cu32 as i32, 0x0038b7aeu32 as i32, 0xfff41c9cu32 as i32,
    0x42045865u32 as i32, 0xf6ce7b57u32 as i32, 0xfb3c6a73u32 as i32, 0x051be8ddu32 as i32, 0xfe24e7c3u32 as i32, 0x00008507u32 as i32, 0x003751a7u32 as i32, 0xfff448b7u32 as i32,
    0x4166200eu32 as i32, 0xf683645au32 as i32, 0xfb6dc53cu32 as i32, 0x050f3becu32 as i32, 0xfe2174ecu32 as i32, 0x0004aa1fu32 as i32, 0x0035ecf4u32 as i32, 0xfff4757eu32 as i32,
    0x40c6b8fdu32 as i32, 0xf63a0ddfu32 as i32, 0xfb9efb77u32 as i32, 0x050241b6u32 as i32, 0xfe1e39dau32 as i32, 0x0008bd7cu32 as i32, 0x003489b9u32 as i32, 0xfff4a2e5u32 as i32,
    0x40262b65u32 as i32, 0xf5f277d9u32 as i32, 0xfbd00956u32 as i32, 0x04f4fc46u32 as i32, 0xfe1b3628u32 as i32, 0x000cbef7u32 as i32, 0x0033281au32 as i32, 0xfff4d0deu32 as i32,
    0x3f847f83u32 as i32, 0xf5aca21fu32 as i32, 0xfc00eb1bu32 as i32, 0x04e76da3u32 as i32, 0xfe18696au32 as i32, 0x0010ae6eu32 as i32, 0x0031c83au32 as i32, 0xfff4ff5du32 as i32,
    0x3ee1bda2u32 as i32, 0xf5688c6du32 as i32, 0xfc319d13u32 as i32, 0x04d997d8u32 as i32, 0xfe15d32fu32 as i32, 0x00148bbdu32 as i32, 0x00306a3bu32 as i32, 0xfff52e57u32 as i32,
    0x3e3dee13u32 as i32, 0xf5263665u32 as i32, 0xfc621b9au32 as i32, 0x04cb7cf2u32 as i32, 0xfe137304u32 as i32, 0x001856c7u32 as i32, 0x002f0e3fu32 as i32, 0xfff55dbfu32 as i32,
    0x3d991932u32 as i32, 0xf4e59f8au32 as i32, 0xfc926319u32 as i32, 0x04bd1efbu32 as i32, 0xfe114872u32 as i32, 0x001c0f6eu32 as i32, 0x002db466u32 as i32, 0xfff58d89u32 as i32,
    0x3cf34766u32 as i32, 0xf4a6c748u32 as i32, 0xfcc27008u32 as i32, 0x04ae8000u32 as i32, 0xfe0f52fcu32 as i32, 0x001fb599u32 as i32, 0x002c5cd0u32 as i32, 0xfff5bdaau32 as i32,
    0x3c4c811cu32 as i32, 0xf469acedu32 as i32, 0xfcf23eecu32 as i32, 0x049fa20fu32 as i32, 0xfe0d9224u32 as i32, 0x0023492fu32 as i32, 0x002b079au32 as i32, 0xfff5ee17u32 as i32,
    0x3ba4cec9u32 as i32, 0xf42e4fafu32 as i32, 0xfd21cc59u32 as i32, 0x04908733u32 as i32, 0xfe0c0567u32 as i32, 0x0026ca1cu32 as i32, 0x0029b4e4u32 as i32, 0xfff61ec5u32 as i32,
    0x3afc38ebu32 as i32, 0xf3f4aea6u32 as i32, 0xfd5114f0u32 as i32, 0x0481317au32 as i32, 0xfe0aac3fu32 as i32, 0x002a384cu32 as i32, 0x002864c9u32 as i32, 0xfff64fa8u32 as i32,
    0x3a52c805u32 as i32, 0xf3bcc8d3u32 as i32, 0xfd801564u32 as i32, 0x0471a2efu32 as i32, 0xfe098622u32 as i32, 0x002d93aeu32 as i32, 0x00271766u32 as i32, 0xfff680b5u32 as i32,
    0x39a884a1u32 as i32, 0xf3869d1au32 as i32, 0xfdaeca73u32 as i32, 0x0461dda0u32 as i32, 0xfe089283u32 as i32, 0x0030dc34u32 as i32, 0x0025ccd7u32 as i32, 0xfff6b1e4u32 as i32,
    0x38fd774eu32 as i32, 0xf3522a49u32 as i32, 0xfddd30ebu32 as i32, 0x0451e396u32 as i32, 0xfe07d0d3u32 as i32, 0x003411d2u32 as i32, 0x00248535u32 as i32, 0xfff6e329u32 as i32,
    0x3851a8a2u32 as i32, 0xf31f6f0fu32 as i32, 0xfe0b45aau32 as i32, 0x0441b6ddu32 as i32, 0xfe07407du32 as i32, 0x0037347du32 as i32, 0x0023409au32 as i32, 0xfff7147au32 as i32,
    0x37a52135u32 as i32, 0xf2ee6a07u32 as i32, 0xfe39059bu32 as i32, 0x0431597du32 as i32, 0xfe06e0ebu32 as i32, 0x003a442eu32 as i32, 0x0021ff1fu32 as i32, 0xfff745cdu32 as i32,
    0x36f7e9a4u32 as i32, 0xf2bf19aeu32 as i32, 0xfe666dbcu32 as i32, 0x0420cd80u32 as i32, 0xfe06b184u32 as i32, 0x003d40e0u32 as i32, 0x0020c0dcu32 as i32, 0xfff7771au32 as i32,
    0x364a0a90u32 as i32, 0xf2917c6du32 as i32, 0xfe937b15u32 as i32, 0x041014ebu32 as i32, 0xfe06b1acu32 as i32, 0x00402a8eu32 as i32, 0x001f85e6u32 as i32, 0xfff7a857u32 as i32,
    0x359b8c9du32 as i32, 0xf265908fu32 as i32, 0xfec02ac2u32 as i32, 0x03ff31c3u32 as i32, 0xfe06e0c4u32 as i32, 0x00430137u32 as i32, 0x001e4e56u32 as i32, 0xfff7d97au32 as i32,
    0x34ec786fu32 as i32, 0xf23b544bu32 as i32, 0xfeec79ecu32 as i32, 0x03ee260du32 as i32, 0xfe073e2au32 as i32, 0x0045c4ddu32 as i32, 0x001d1a3fu32 as i32, 0xfff80a7cu32 as i32,
    0x343cd6afu32 as i32, 0xf212c5beu32 as i32, 0xff1865cdu32 as i32, 0x03dcf3cau32 as i32, 0xfe07c93au32 as i32, 0x00487582u32 as i32, 0x001be9b7u32 as i32, 0xfff83b52u32 as i32,
    0x338cb004u32 as i32, 0xf1ebe2ecu32 as i32, 0xff43ebacu32 as i32, 0x03cb9cf9u32 as i32, 0xfe08814eu32 as i32, 0x004b132bu32 as i32, 0x001abcd0u32 as i32, 0xfff86bf6u32 as i32,
    0x32dc0d17u32 as i32, 0xf1c6a9c3u32 as i32, 0xff6f08e4u32 as i32, 0x03ba2398u32 as i32, 0xfe0965bcu32 as i32, 0x004d9ddeu32 as i32, 0x0019939du32 as i32, 0xfff89c60u32 as i32,
    0x322af693u32 as i32, 0xf1a3181au32 as i32, 0xff99badbu32 as i32, 0x03a889a1u32 as i32, 0xfe0a75dau32 as i32, 0x005015a5u32 as i32, 0x00186e31u32 as i32, 0xfff8cc86u32 as i32,
    0x3179751fu32 as i32, 0xf1812bb0u32 as i32, 0xffc3ff0cu32 as i32, 0x0396d10cu32 as i32, 0xfe0bb0f9u32 as i32, 0x00527a8au32 as i32, 0x00174c9cu32 as i32, 0xfff8fc62u32 as i32,
    0x30c79163u32 as i32, 0xf160e22du32 as i32, 0xffedd2fdu32 as i32, 0x0384fbd1u32 as i32, 0xfe0d166bu32 as i32, 0x0054cc9au32 as i32, 0x00162eefu32 as i32, 0xfff92becu32 as i32,
    0x30155404u32 as i32, 0xf1423924u32 as i32, 0x00173447u32 as i32, 0x03730be0u32 as i32, 0xfe0ea57eu32 as i32, 0x00570be4u32 as i32, 0x00151538u32 as i32, 0xfff95b1eu32 as i32,
    0x2f62c5a7u32 as i32, 0xf1252e0fu32 as i32, 0x00402092u32 as i32, 0x0361032au32 as i32, 0xfe105d7eu32 as i32, 0x00593877u32 as i32, 0x0013ff88u32 as i32, 0xfff989efu32 as i32,
    0x2eafeeedu32 as i32, 0xf109be56u32 as i32, 0x00689598u32 as i32, 0x034ee39bu32 as i32, 0xfe123db6u32 as i32, 0x005b5267u32 as i32, 0x0012edeau32 as i32, 0xfff9b85bu32 as i32,
    0x2dfcd873u32 as i32, 0xf0efe748u32 as i32, 0x0090911fu32 as i32, 0x033caf1du32 as i32, 0xfe144570u32 as i32, 0x005d59c6u32 as i32, 0x0011e06du32 as i32, 0xfff9e65au32 as i32,
    0x2d498ad3u32 as i32, 0xf0d7a622u32 as i32, 0x00b81102u32 as i32, 0x032a6796u32 as i32, 0xfe1673f2u32 as i32, 0x005f4eacu32 as i32, 0x0010d71du32 as i32, 0xfffa13e5u32 as i32,
    0x2c960ea3u32 as i32, 0xf0c0f808u32 as i32, 0x00df1328u32 as i32, 0x03180ee7u32 as i32, 0xfe18c884u32 as i32, 0x0061312eu32 as i32, 0x000fd205u32 as i32, 0xfffa40f8u32 as i32,
    0x2be26c73u32 as i32, 0xf0abda0eu32 as i32, 0x0105958cu32 as i32, 0x0305a6f0u32 as i32, 0xfe1b4268u32 as i32, 0x00630167u32 as i32, 0x000ed130u32 as i32, 0xfffa6d8du32 as i32,
    0x2b2eaccfu32 as i32, 0xf0984931u32 as i32, 0x012b9635u32 as i32, 0x02f3318au32 as i32, 0xfe1de0e2u32 as i32, 0x0064bf71u32 as i32, 0x000dd4a7u32 as i32, 0xfffa999du32 as i32,
    0x2a7ad83cu32 as i32, 0xf086425au32 as i32, 0x0151133eu32 as i32, 0x02e0b08du32 as i32, 0xfe20a335u32 as i32, 0x00666b68u32 as i32, 0x000cdc74u32 as i32, 0xfffac525u32 as i32,
    0x29c6f738u32 as i32, 0xf075c260u32 as i32, 0x01760ad1u32 as i32, 0x02ce25cau32 as i32, 0xfe2388a1u32 as i32, 0x0068056bu32 as i32, 0x000be89fu32 as i32, 0xfffaf01eu32 as i32,
    0x2913123cu32 as i32, 0xf066c606u32 as i32, 0x019a7b27u32 as i32, 0x02bb9310u32 as i32, 0xfe269065u32 as i32, 0x00698d98u32 as i32, 0x000af931u32 as i32, 0xfffb1a84u32 as i32,
    0x285f31b7u32 as i32, 0xf05949fbu32 as i32, 0x01be628cu32 as i32, 0x02a8fa2au32 as i32, 0xfe29b9c1u32 as i32, 0x006b0411u32 as i32, 0x000a0e2fu32 as i32, 0xfffb4453u32 as i32,
    0x27ab5e12u32 as i32, 0xf04d4adeu32 as i32, 0x01e1bf58u32 as i32, 0x02965cdbu32 as i32, 0xfe2d03f2u32 as i32, 0x006c68f8u32 as i32, 0x000927a0u32 as i32, 0xfffb6d86u32 as i32,
    0x26f79fabu32 as i32, 0xf042c539u32 as i32, 0x02048ff8u32 as i32, 0x0283bce6u32 as i32, 0xfe306e35u32 as i32, 0x006dbc71u32 as i32, 0x00084589u32 as i32, 0xfffb961au32 as i32,
    0x2643fedau32 as i32, 0xf039b587u32 as i32, 0x0226d2e6u32 as i32, 0x02711c05u32 as i32, 0xfe33f7c7u32 as i32, 0x006efea0u32 as i32, 0x000767f0u32 as i32, 0xfffbbe09u32 as i32,
    0x259083ebu32 as i32, 0xf032182fu32 as i32, 0x024886adu32 as i32, 0x025e7bf0u32 as i32, 0xfe379fe3u32 as i32, 0x00702faeu32 as i32, 0x00068ed8u32 as i32, 0xfffbe552u32 as i32,
    0x24dd3721u32 as i32, 0xf02be98au32 as i32, 0x0269a9e9u32 as i32, 0x024bde5au32 as i32, 0xfe3b65c4u32 as i32, 0x00714fc0u32 as i32, 0x0005ba46u32 as i32, 0xfffc0befu32 as i32,
    0x242a20b3u32 as i32, 0xf02725dcu32 as i32, 0x028a3b44u32 as i32, 0x023944eeu32 as i32, 0xfe3f48a5u32 as i32, 0x00725f02u32 as i32, 0x0004ea3au32 as i32, 0xfffc31dfu32 as i32,
    0x237748cfu32 as i32, 0xf023c95du32 as i32, 0x02aa397bu32 as i32, 0x0226b156u32 as i32, 0xfe4347c0u32 as i32, 0x00735d9cu32 as i32, 0x00041eb9u32 as i32, 0xfffc571eu32 as i32,
    0x22c4b795u32 as i32, 0xf021d031u32 as i32, 0x02c9a359u32 as i32, 0x02142533u32 as i32, 0xfe476250u32 as i32, 0x00744bbau32 as i32, 0x000357c2u32 as i32, 0xfffc7ba9u32 as i32,
    0x2212751au32 as i32, 0xf0213671u32 as i32, 0x02e877b9u32 as i32, 0x0201a223u32 as i32, 0xfe4b978eu32 as i32, 0x0075298au32 as i32, 0x00029558u32 as i32, 0xfffc9f7eu32 as i32,
    0x21608968u32 as i32, 0xf021f823u32 as i32, 0x0306b586u32 as i32, 0x01ef29beu32 as i32, 0xfe4fe6b3u32 as i32, 0x0075f739u32 as i32, 0x0001d779u32 as i32, 0xfffcc29au32 as i32,
    0x20aefc79u32 as i32, 0xf0241140u32 as i32, 0x03245bbcu32 as i32, 0x01dcbd96u32 as i32, 0xfe544efbu32 as i32, 0x0076b4f5u32 as i32, 0x00011e26u32 as i32, 0xfffce4fcu32 as i32,
    0x1ffdd63bu32 as i32, 0xf0277db1u32 as i32, 0x03416966u32 as i32, 0x01ca5f37u32 as i32, 0xfe58cf9du32 as i32, 0x007762f0u32 as i32, 0x0000695eu32 as i32, 0xfffd06a1u32 as i32,
    0x1f4d1e8eu32 as i32, 0xf02c3953u32 as i32, 0x035ddd9eu32 as i32, 0x01b81028u32 as i32, 0xfe5d67d4u32 as i32, 0x0078015au32 as i32, 0xffffb91fu32 as i32, 0xfffd2787u32 as i32,
    0x1e9cdd43u32 as i32, 0xf0323ff5u32 as i32, 0x0379b790u32 as i32, 0x01a5d1eau32 as i32, 0xfe6216dbu32 as i32, 0x00789065u32 as i32, 0xffff0d66u32 as i32, 0xfffd47aeu32 as i32,
    0x1ded1a1du32 as i32, 0xf0398d56u32 as i32, 0x0394f674u32 as i32, 0x0193a5f9u32 as i32, 0xfe66dbebu32 as i32, 0x00791043u32 as i32, 0xfffe6631u32 as i32, 0xfffd6713u32 as i32,
]);

/// Exact upsampling sinc coefficient table matching `AudioResamplerSincUp.h` (Q1.31, 32-byte aligned).
pub static FIR_COEF_UP: &[i32] = &FIR_COEF_UP_ALIGNED.0;

/// Exact downsampling sinc coefficient table matching `AudioResamplerSincDown.h` (Q1.31, 32-byte aligned).
pub static FIR_COEF_DOWN: &[i32] = &FIR_COEF_DOWN_ALIGNED.0;

/// Bit-exact scalar model of ARM NEON `SQDMULH` (`vqdmulhq_s32`):
/// returns `sat_i32((2 * (a as i64) * (b as i64)) >> 32)`.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn qmul31(a: i32, b: i32) -> i32 {
    if a == i32::MIN && b == i32::MIN {
        i32::MAX
    } else {
        (((a as i64) * (b as i64)) >> 31) as i32
    }
}

// ----------------------------------------------------------------------------
// Portable scalar positive / negative side interpolation
// ----------------------------------------------------------------------------

/// Scalar positive-side (`sP` walking backward: `samples[0], samples[-CH], ...`)
/// 8-tap polyphase FIR interpolation + MAC.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) unsafe fn interpolate_p_scalar<const CHANNELS: usize>(
    coefs: *const i32,
    lerp: u32,
    samples: *const i16,
) -> (i32, i32) {
    let lerp_q31 = (lerp as i32) << 16;
    let mut l: i32 = 0;
    let mut r: i32 = 0;
    let mut s_p = samples;

    for i in 0..RESAMPLE_FIR_NUM_COEF {
        let c0 = *coefs.add(i);
        let c1 = *coefs.add(i + RESAMPLE_FIR_NUM_COEF);
        let sinc = c0.wrapping_add(qmul31(c1.wrapping_sub(c0), lerp_q31));
        if CHANNELS == 2 {
            let sl = (*s_p as i32) << 15;
            let sr = (*s_p.add(1) as i32) << 15;
            l = l.wrapping_add(qmul31(sl, sinc));
            r = r.wrapping_add(qmul31(sr, sinc));
        } else {
            let s = (*s_p as i32) << 15;
            l = l.wrapping_add(qmul31(s, sinc));
        }
        s_p = s_p.sub(CHANNELS);
    }

    if CHANNELS == 1 {
        r = l;
    }
    (l, r)
}

/// Scalar negative-side (`sN` walking forward: `samples[0], samples[+CH], ...`)
/// 8-tap polyphase FIR interpolation + MAC.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) unsafe fn interpolate_n_scalar<const CHANNELS: usize>(
    coefs: *const i32,
    lerp: u32,
    samples: *const i16,
) -> (i32, i32) {
    let lerp_q31 = (lerp as i32) << 16;
    let mut l: i32 = 0;
    let mut r: i32 = 0;
    let mut s_n = samples;

    for i in 0..RESAMPLE_FIR_NUM_COEF {
        let c0 = *coefs.add(i);
        let c1 = *coefs.add(i + RESAMPLE_FIR_NUM_COEF);
        let sinc = c0.wrapping_add(qmul31(c1.wrapping_sub(c0), lerp_q31));
        if CHANNELS == 2 {
            let sl = (*s_n as i32) << 15;
            let sr = (*s_n.add(1) as i32) << 15;
            l = l.wrapping_add(qmul31(sl, sinc));
            r = r.wrapping_add(qmul31(sr, sinc));
        } else {
            let s = (*s_n as i32) << 15;
            l = l.wrapping_add(qmul31(s, sinc));
        }
        s_n = s_n.add(CHANNELS);
    }

    if CHANNELS == 1 {
        r = l;
    }
    (l, r)
}

// ----------------------------------------------------------------------------
// AArch64 NEON positive / negative side interpolation
// ----------------------------------------------------------------------------

/// AArch64 NEON positive-side (`sP` walking backward) 8-tap polyphase FIR
/// interpolation + MAC using `vqdmulhq_s32` (exact parity with scalar).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn interpolate_p_neon<const CHANNELS: usize>(
    coefs: *const i32,
    lerp: u32,
    samples: *const i16,
) -> (i32, i32) {
    let lerp_v: int32x4_t = vdupq_n_s32((lerp as i32) << 16);
    let coefs1 = coefs.add(RESAMPLE_FIR_NUM_COEF);

    if CHANNELS == 1 {
        let mut sum: int32x4_t = vdupq_n_s32(0);
        // Load 4 past samples ending at `samples` (first chunk: samples-3..=samples,
        // second chunk: samples-7..=samples-4) and reverse each 4-lane vector.
        let mut s_p = samples.sub(3);
        let mut c0_ptr = coefs;
        let mut c1_ptr = coefs1;
        for _ in 0..2 {
            let s_raw: int16x4_t = core::arch::aarch64::vld1_s16(s_p);
            let s_rev: int16x4_t = vrev64_s16(s_raw);
            let c0: int32x4_t = vld1q_s32(c0_ptr);
            let c1: int32x4_t = vld1q_s32(c1_ptr);

            let diff = vsubq_s32(c1, c0);
            let sinc = vaddq_s32(c0, vqdmulhq_s32(diff, lerp_v));
            let s_ext = vshll_n_s16::<15>(s_rev);
            sum = vaddq_s32(sum, vqdmulhq_s32(s_ext, sinc));

            s_p = s_p.sub(4);
            c0_ptr = c0_ptr.add(4);
            c1_ptr = c1_ptr.add(4);
        }
        let v = vaddvq_s32(sum);
        (v, v)
    } else {
        let mut sum_l: int32x4_t = vdupq_n_s32(0);
        let mut sum_r: int32x4_t = vdupq_n_s32(0);
        let mut s_p = samples.sub(3 * 2);
        let mut c0_ptr = coefs;
        let mut c1_ptr = coefs1;
        for _ in 0..2 {
            let s_raw: int16x4x2_t = vld2_s16(s_p);
            let sl_rev = vrev64_s16(s_raw.0);
            let sr_rev = vrev64_s16(s_raw.1);
            let c0: int32x4_t = vld1q_s32(c0_ptr);
            let c1: int32x4_t = vld1q_s32(c1_ptr);

            let diff = vsubq_s32(c1, c0);
            let sinc = vaddq_s32(c0, vqdmulhq_s32(diff, lerp_v));
            let sl_ext = vshll_n_s16::<15>(sl_rev);
            let sr_ext = vshll_n_s16::<15>(sr_rev);
            sum_l = vaddq_s32(sum_l, vqdmulhq_s32(sl_ext, sinc));
            sum_r = vaddq_s32(sum_r, vqdmulhq_s32(sr_ext, sinc));

            s_p = s_p.sub(8);
            c0_ptr = c0_ptr.add(4);
            c1_ptr = c1_ptr.add(4);
        }
        (vaddvq_s32(sum_l), vaddvq_s32(sum_r))
    }
}

/// AArch64 NEON negative-side (`sN` walking forward) 8-tap polyphase FIR
/// interpolation + MAC using `vqdmulhq_s32` (exact parity with scalar).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn interpolate_n_neon<const CHANNELS: usize>(
    coefs: *const i32,
    lerp: u32,
    samples: *const i16,
) -> (i32, i32) {
    let lerp_v: int32x4_t = vdupq_n_s32((lerp as i32) << 16);
    let coefs1 = coefs.add(RESAMPLE_FIR_NUM_COEF);

    if CHANNELS == 1 {
        let mut sum: int32x4_t = vdupq_n_s32(0);
        let mut s_n = samples;
        let mut c0_ptr = coefs;
        let mut c1_ptr = coefs1;
        for _ in 0..2 {
            let s_raw: int16x4_t = core::arch::aarch64::vld1_s16(s_n);
            let c0: int32x4_t = vld1q_s32(c0_ptr);
            let c1: int32x4_t = vld1q_s32(c1_ptr);

            let diff = vsubq_s32(c1, c0);
            let sinc = vaddq_s32(c0, vqdmulhq_s32(diff, lerp_v));
            let s_ext = vshll_n_s16::<15>(s_raw);
            sum = vaddq_s32(sum, vqdmulhq_s32(s_ext, sinc));

            s_n = s_n.add(4);
            c0_ptr = c0_ptr.add(4);
            c1_ptr = c1_ptr.add(4);
        }
        let v = vaddvq_s32(sum);
        (v, v)
    } else {
        let mut sum_l: int32x4_t = vdupq_n_s32(0);
        let mut sum_r: int32x4_t = vdupq_n_s32(0);
        let mut s_n = samples;
        let mut c0_ptr = coefs;
        let mut c1_ptr = coefs1;
        for _ in 0..2 {
            let s_raw: int16x4x2_t = vld2_s16(s_n);
            let c0: int32x4_t = vld1q_s32(c0_ptr);
            let c1: int32x4_t = vld1q_s32(c1_ptr);

            let diff = vsubq_s32(c1, c0);
            let sinc = vaddq_s32(c0, vqdmulhq_s32(diff, lerp_v));
            let sl_ext = vshll_n_s16::<15>(s_raw.0);
            let sr_ext = vshll_n_s16::<15>(s_raw.1);
            sum_l = vaddq_s32(sum_l, vqdmulhq_s32(sl_ext, sinc));
            sum_r = vaddq_s32(sum_r, vqdmulhq_s32(sr_ext, sinc));

            s_n = s_n.add(8);
            c0_ptr = c0_ptr.add(4);
            c1_ptr = c1_ptr.add(4);
        }
        (vaddvq_s32(sum_l), vaddvq_s32(sum_r))
    }
}

/// Dispatches positive-side 8-tap polyphase FIR interpolation to NEON on AArch64
/// or portable scalar elsewhere.
#[inline(always)]
pub(crate) unsafe fn interpolate_p<const CHANNELS: usize>(
    coefs: *const i32,
    lerp: u32,
    samples: *const i16,
) -> (i32, i32) {
    #[cfg(target_arch = "aarch64")]
    {
        interpolate_p_neon::<CHANNELS>(coefs, lerp, samples)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        interpolate_p_scalar::<CHANNELS>(coefs, lerp, samples)
    }
}

/// Dispatches negative-side 8-tap polyphase FIR interpolation to NEON on AArch64
/// or portable scalar elsewhere.
#[inline(always)]
pub(crate) unsafe fn interpolate_n<const CHANNELS: usize>(
    coefs: *const i32,
    lerp: u32,
    samples: *const i16,
) -> (i32, i32) {
    #[cfg(target_arch = "aarch64")]
    {
        interpolate_n_neon::<CHANNELS>(coefs, lerp, samples)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        interpolate_n_scalar::<CHANNELS>(coefs, lerp, samples)
    }
}

// ----------------------------------------------------------------------------
// Filter evaluation & ring-buffer frame ingestion
// ----------------------------------------------------------------------------

#[inline(always)]
unsafe fn filter_coefficient<const CHANNELS: usize>(
    out: *mut i32,
    phase: u32,
    samples: *const i16,
    coefs: *const i32,
    vol_l: i32,
    vol_r: i32,
) {
    let index_p = ((phase & C_MASK) >> C_SHIFT) as usize * RESAMPLE_FIR_NUM_COEF;
    let lerp_p = (phase & P_MASK) >> P_SHIFT;
    let inv_phase = ONE - (phase & ONE);
    let index_n = ((inv_phase & C_MASK) >> C_SHIFT) as usize * RESAMPLE_FIR_NUM_COEF;
    let lerp_n = (inv_phase & P_MASK) >> P_SHIFT;

    let coefs_p = coefs.add(index_p);
    let coefs_n = coefs.add(index_n);
    let s_p = samples;
    let s_n = samples.add(CHANNELS);

    let (lp, rp) = interpolate_p::<CHANNELS>(coefs_p, lerp_p, s_p);
    let (ln, rn) = interpolate_n::<CHANNELS>(coefs_n, lerp_n, s_n);

    let l = lp.wrapping_add(ln);
    let r = rp.wrapping_add(rn);

    #[cfg(target_arch = "aarch64")]
    {
        let mut lr = vdup_n_s32(l);
        lr = vset_lane_s32::<1>(r, lr);
        let mut vol = vdup_n_s32(vol_l);
        vol = vset_lane_s32::<1>(vol_r, vol);
        let scaled = vqdmulh_s32(lr, vol);
        let cur = vld1_s32(out);
        vst1_s32(out, vadd_s32(cur, scaled));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        *out = (*out).wrapping_add(qmul31(l, vol_l));
        *out.add(1) = (*out.add(1)).wrapping_add(qmul31(r, vol_r));
    }
}

/// Advances the ring-buffer `impulse` pointer by one input frame, decrements
/// `phase` by `1 << K_NUM_PHASE_BITS`, wraps the ring buffer if `impulse >= ring_full`,
/// and copies `inp[input_index]` into `impulse + RESAMPLE_FIR_NUM_COEF * CHANNELS`.
#[inline(always)]
unsafe fn read_frame<const CHANNELS: usize>(
    state: *mut i16,
    impulse: &mut *mut i16,
    ring_full: *mut i16,
    phase: &mut u32,
    inp: *const i16,
    input_index: usize,
) {
    *impulse = (*impulse).add(CHANNELS);
    *phase = (*phase).wrapping_sub(1u32 << K_NUM_PHASE_BITS);

    if *impulse >= ring_full {
        let half_samples = RING_WRAP_FRAMES * CHANNELS;
        core::ptr::copy_nonoverlapping(state.add(half_samples), state, half_samples);
        *impulse = (*impulse).sub(half_samples);
    }

    let head = (*impulse).add(RESAMPLE_FIR_NUM_COEF * CHANNELS);
    let src = inp.add(input_index * CHANNELS);
    for ch in 0..CHANNELS {
        *head.add(ch) = *src.add(ch);
    }
}

/// Core resampling loop shared by stereo (`CHANNELS = 2`) and mono (`CHANNELS = 1`).
#[inline(always)]
unsafe fn resample_impl<const CHANNELS: usize>(
    state: *mut i16,
    impulse_ptr: *mut *mut i16,
    use_down: bool,
    phase_in_out: *mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    consumed_in: *mut usize,
) -> usize {
    if state.is_null()
        || impulse_ptr.is_null()
        || phase_in_out.is_null()
        || out.is_null()
        || inp.is_null()
        || out_frames == 0
        || in_frames == 0
    {
        if !consumed_in.is_null() {
            *consumed_in = 0;
        }
        return 0;
    }

    let mut impulse = *impulse_ptr;
    if impulse.is_null() {
        if !consumed_in.is_null() {
            *consumed_in = 0;
        }
        return 0;
    }

    let ring_full = state.add(RING_FULL_FRAMES * CHANNELS);
    let coefs = if use_down {
        FIR_COEF_DOWN.as_ptr()
    } else {
        FIR_COEF_UP.as_ptr()
    };

    let mut phase = *phase_in_out;
    let mut input_index: usize = 0;

    // Drain any pending integer phase carry from a previous buffer boundary.
    let mut carry = (phase >> K_NUM_PHASE_BITS) as usize;
    while carry > 0 {
        read_frame::<CHANNELS>(state, &mut impulse, ring_full, &mut phase, inp, input_index);
        carry -= 1;
        if carry > 0 {
            input_index += 1;
            if input_index >= in_frames {
                *impulse_ptr = impulse;
                *phase_in_out = phase;
                if !consumed_in.is_null() {
                    *consumed_in = in_frames;
                }
                return 0;
            }
        }
    }

    // Always prime the head slot with the current input frame.
    let head = impulse.add(RESAMPLE_FIR_NUM_COEF * CHANNELS);
    let src = inp.add(input_index * CHANNELS);
    for ch in 0..CHANNELS {
        *head.add(ch) = *src.add(ch);
    }

    let mut out_idx: usize = 0;
    'outer: while out_idx < out_frames {
        filter_coefficient::<CHANNELS>(
            out.add(out_idx * 2),
            phase,
            impulse,
            coefs,
            vol_l,
            vol_r,
        );
        out_idx += 1;

        phase = phase.wrapping_add(phase_inc);
        let step = (phase >> K_NUM_PHASE_BITS) as usize;
        for _ in 0..step {
            input_index += 1;
            if input_index >= in_frames {
                break 'outer;
            }
            read_frame::<CHANNELS>(state, &mut impulse, ring_full, &mut phase, inp, input_index);
        }
    }

    *impulse_ptr = impulse;
    *phase_in_out = phase;
    if !consumed_in.is_null() {
        *consumed_in = input_index.min(in_frames);
    }
    out_idx
}

// ----------------------------------------------------------------------------
// C FFI exports
// ----------------------------------------------------------------------------

/// Resamples interleaved stereo 16-bit PCM (`inp`, `in_frames` stereo frames)
/// using the 16-tap polyphase windowed-sinc filter and accumulates Q4.27 stereo
/// output frames into `out`.
///
/// # Safety
/// - `state` must point to a valid buffer of at least `RING_STATE_FRAMES * 2` (64) `i16` elements.
/// - `*impulse` must point within `state + 14 .. state + 48`.
/// - `out` must point to at least `out_frames * 2` writable `i32` elements.
/// - `inp` must point to at least `in_frames * 2` readable `i16` elements.
/// - `phase_in_out` and (if non-null) `consumed_in` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_sinc_resample_stereo16(
    state: *mut i16,
    impulse: *mut *mut i16,
    use_down: bool,
    phase_in_out: *mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    consumed_in: *mut usize,
) -> usize {
    resample_impl::<2>(
        state,
        impulse,
        use_down,
        phase_in_out,
        phase_inc,
        vol_l,
        vol_r,
        out,
        out_frames,
        inp,
        in_frames,
        consumed_in,
    )
}

/// Resamples mono 16-bit PCM (`inp`, `in_frames` mono samples) using the 16-tap
/// polyphase windowed-sinc filter, implicitly up-channeling with `vol_l`/`vol_r`
/// and accumulating Q4.27 stereo output frames into `out`.
///
/// # Safety
/// - `state` must point to a valid buffer of at least `RING_STATE_FRAMES` (32) `i16` elements.
/// - `*impulse` must point within `state + 7 .. state + 24`.
/// - `out` must point to at least `out_frames * 2` writable `i32` elements.
/// - `inp` must point to at least `in_frames` readable `i16` elements.
/// - `phase_in_out` and (if non-null) `consumed_in` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ap_rs_sinc_resample_mono16(
    state: *mut i16,
    impulse: *mut *mut i16,
    use_down: bool,
    phase_in_out: *mut u32,
    phase_inc: u32,
    vol_l: i32,
    vol_r: i32,
    out: *mut i32,
    out_frames: usize,
    inp: *const i16,
    in_frames: usize,
    consumed_in: *mut usize,
) -> usize {
    resample_impl::<1>(
        state,
        impulse,
        use_down,
        phase_in_out,
        phase_inc,
        vol_l,
        vol_r,
        out,
        out_frames,
        inp,
        in_frames,
        consumed_in,
    )
}

// ----------------------------------------------------------------------------
// Unit tests
// ----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn run_stream_stereo(
        inp: &[i16],
        use_down: bool,
        phase_inc: u32,
        vol_l: i32,
        vol_r: i32,
        out_frames: usize,
        chunk_in_frames: usize,
    ) -> Vec<i32> {
        let mut state = [0i16; RING_STATE_FRAMES * 2];
        let mut impulse = unsafe { state.as_mut_ptr().add(RING_IMPULSE_INIT_FRAMES * 2) };
        let mut phase: u32 = 0;
        let mut out = vec![0i32; out_frames * 2];

        let total_in_frames = inp.len() / 2;
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;

        while out_pos < out_frames && in_pos < total_in_frames {
            let avail_in = (total_in_frames - in_pos).min(chunk_in_frames);
            let mut consumed = 0usize;
            let produced = unsafe {
                ap_rs_sinc_resample_stereo16(
                    state.as_mut_ptr(),
                    &mut impulse,
                    use_down,
                    &mut phase,
                    phase_inc,
                    vol_l,
                    vol_r,
                    out.as_mut_ptr().add(out_pos * 2),
                    out_frames - out_pos,
                    inp.as_ptr().add(in_pos * 2),
                    avail_in,
                    &mut consumed,
                )
            };
            out_pos += produced;
            in_pos += consumed;
            if produced == 0 && consumed == 0 {
                break;
            }
        }
        out.truncate(out_pos * 2);
        out
    }

    fn run_stream_mono(
        inp: &[i16],
        use_down: bool,
        phase_inc: u32,
        vol_l: i32,
        vol_r: i32,
        out_frames: usize,
        chunk_in_frames: usize,
    ) -> Vec<i32> {
        let mut state = [0i16; RING_STATE_FRAMES];
        let mut impulse = unsafe { state.as_mut_ptr().add(RING_IMPULSE_INIT_FRAMES) };
        let mut phase: u32 = 0;
        let mut out = vec![0i32; out_frames * 2];

        let total_in_frames = inp.len();
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;

        while out_pos < out_frames && in_pos < total_in_frames {
            let avail_in = (total_in_frames - in_pos).min(chunk_in_frames);
            let mut consumed = 0usize;
            let produced = unsafe {
                ap_rs_sinc_resample_mono16(
                    state.as_mut_ptr(),
                    &mut impulse,
                    use_down,
                    &mut phase,
                    phase_inc,
                    vol_l,
                    vol_r,
                    out.as_mut_ptr().add(out_pos * 2),
                    out_frames - out_pos,
                    inp.as_ptr().add(in_pos),
                    avail_in,
                    &mut consumed,
                )
            };
            out_pos += produced;
            in_pos += consumed;
            if produced == 0 && consumed == 0 {
                break;
            }
        }
        out.truncate(out_pos * 2);
        out
    }

    #[test]
    fn test_table_lengths_alignment_and_sentinels() {
        assert_eq!(FIR_COEF_UP.len(), 1032);
        assert_eq!(FIR_COEF_DOWN.len(), 1032);
        assert_eq!(FIR_COEF_UP.as_ptr() as usize % 32, 0);
        assert_eq!(FIR_COEF_DOWN.as_ptr() as usize % 32, 0);

        // Spot-check first and last entries against AudioResamplerSincUp.h / Down.h
        assert_eq!(FIR_COEF_UP[0], 0x6d37_4bc7u32 as i32);
        assert_eq!(FIR_COEF_UP[1031], 0x0001_cc5cu32 as i32);
        assert_eq!(FIR_COEF_DOWN[0], 0x5bac_b6f4u32 as i32);
        assert_eq!(FIR_COEF_DOWN[1031], 0xfffd_6713u32 as i32);
    }

    #[test]
    fn test_dc_unity_tables_and_resampler() {
        // 1) Coefficient table DC sum across all 128 phases should be ~1.0 in Q1.31 (2^31).
        for (name, table) in [("UP", FIR_COEF_UP), ("DOWN", FIR_COEF_DOWN)] {
            for row in 0..128usize {
                let inv_row = 128 - row;
                let sum_p: i64 = table[row * 8..(row + 1) * 8]
                    .iter()
                    .map(|&c| c as i64)
                    .sum();
                let sum_n: i64 = table[inv_row * 8..(inv_row + 1) * 8]
                    .iter()
                    .map(|&c| c as i64)
                    .sum();
                let gain = (sum_p + sum_n) as f64 / (1i64 << 31) as f64;
                assert!(
                    (gain - 1.0).abs() < 5e-4,
                    "{name} table row {row} DC gain out of range: {gain}"
                );
            }
        }

        // 2) Full resampler DC steady-state check (stereo & mono, UP & DOWN).
        let dc_val: i16 = 10_000;
        let expected_q4_27 = (dc_val as i32) << 12; // 40_960_000

        let stereo_in = vec![dc_val; 256 * 2];
        let mono_in = vec![dc_val; 256];

        let phase_up = ((44_100u64 << K_NUM_PHASE_BITS) / 48_000) as u32;
        let phase_down = ((48_000u64 << K_NUM_PHASE_BITS) / 44_100) as u32;

        for (use_down, phase_inc) in [(false, phase_up), (true, phase_down)] {
            let out_s = run_stream_stereo(
                &stereo_in,
                use_down,
                phase_inc,
                UNITY_GAIN_U4_28,
                UNITY_GAIN_U4_28,
                160,
                64,
            );
            assert!(out_s.len() >= 120 * 2);
            for frame in 32..100 {
                let l = out_s[frame * 2];
                let r = out_s[frame * 2 + 1];
                assert_eq!(l, r);
                let rel_err = (l - expected_q4_27).abs() as f64 / expected_q4_27 as f64;
                assert!(
                    rel_err < 1e-3,
                    "stereo DC error too large (use_down={use_down}, frame={frame}): got {l}, expected {expected_q4_27}"
                );
            }

            let out_m = run_stream_mono(
                &mono_in,
                use_down,
                phase_inc,
                UNITY_GAIN_U4_28,
                UNITY_GAIN_U4_28 / 2,
                160,
                64,
            );
            assert!(out_m.len() >= 120 * 2);
            for frame in 32..100 {
                let l = out_m[frame * 2];
                let r = out_m[frame * 2 + 1];
                let rel_err_l = (l - expected_q4_27).abs() as f64 / expected_q4_27 as f64;
                let rel_err_r =
                    (r - expected_q4_27 / 2).abs() as f64 / (expected_q4_27 / 2) as f64;
                assert!(rel_err_l < 1e-3, "mono L DC error: {l} vs {expected_q4_27}");
                assert!(
                    rel_err_r < 1e-3,
                    "mono R half-gain DC error: {r} vs {}",
                    expected_q4_27 / 2
                );
            }
        }
    }

    fn compute_sine_snr_db(
        out_q4_27: &[i32],
        channel: usize,
        freq_hz: f64,
        in_rate: f64,
        phase_inc: u32,
        amp: f64,
        skip_frames: usize,
    ) -> f64 {
        // Account for the causal 8-frame lookahead (`head = impulse + 8`) of the ring buffer:
        // at output frame `n`, the filter center `impulse` corresponds to input sample
        // index `n * (phase_inc / 2^30) - 8.0`.
        let step = phase_inc as f64 / (1u64 << K_NUM_PHASE_BITS) as f64;
        let total_frames = out_q4_27.len() / 2;
        let mut sig_pow = 0.0f64;
        let mut err_pow = 0.0f64;

        for n in skip_frames..(total_frames - 16) {
            let t_in = (n as f64) * step - (RESAMPLE_FIR_NUM_COEF as f64);
            let expected = amp * (2.0 * core::f64::consts::PI * freq_hz * t_in / in_rate).sin();
            let actual = out_q4_27[n * 2 + channel] as f64 / 4096.0;
            sig_pow += expected * expected;
            let diff = actual - expected;
            err_pow += diff * diff;
        }
        10.0 * (sig_pow / err_pow.max(1e-12)).log10()
    }

    #[test]
    fn test_upsampling_and_downsampling_sine_accuracy_and_chunking() {
        let freq = 1000.0f64;
        let amp = 16_000.0f64;

        // Upsample: 44.1 kHz -> 48 kHz
        let in_rate_up = 44_100.0f64;
        let phase_inc_up = ((44_100u64 << K_NUM_PHASE_BITS) / 48_000) as u32;
        let mut stereo_up = Vec::with_capacity(1024 * 2);
        let mut mono_up = Vec::with_capacity(1024);
        for i in 0..1024usize {
            let s = (amp * (2.0 * core::f64::consts::PI * freq * i as f64 / in_rate_up).sin())
                .round() as i16;
            stereo_up.push(s);
            stereo_up.push(-s);
            mono_up.push(s);
        }

        let out_up_single = run_stream_stereo(
            &stereo_up,
            false,
            phase_inc_up,
            UNITY_GAIN_U4_28,
            UNITY_GAIN_U4_28,
            900,
            1024,
        );
        let out_up_chunked = run_stream_stereo(
            &stereo_up,
            false,
            phase_inc_up,
            UNITY_GAIN_U4_28,
            UNITY_GAIN_U4_28,
            900,
            37,
        );
        assert_eq!(
            out_up_single, out_up_chunked,
            "chunked stereo upsampling must be bit-identical to single-buffer"
        );
        let snr_up_l = compute_sine_snr_db(&out_up_single, 0, freq, in_rate_up, phase_inc_up, amp, 32);
        let snr_up_r = compute_sine_snr_db(&out_up_single, 1, freq, in_rate_up, phase_inc_up, -amp, 32);
        assert!(snr_up_l > 65.0, "stereo up L SNR too low: {snr_up_l:.2} dB");
        assert!(snr_up_r > 65.0, "stereo up R SNR too low: {snr_up_r:.2} dB");

        let out_up_mono = run_stream_mono(
            &mono_up,
            false,
            phase_inc_up,
            UNITY_GAIN_U4_28,
            UNITY_GAIN_U4_28,
            900,
            41,
        );
        let snr_up_m = compute_sine_snr_db(&out_up_mono, 0, freq, in_rate_up, phase_inc_up, amp, 32);
        assert!(snr_up_m > 65.0, "mono up SNR too low: {snr_up_m:.2} dB");

        // Downsample: 48 kHz -> 44.1 kHz
        let in_rate_dn = 48_000.0f64;
        let phase_inc_dn = ((48_000u64 << K_NUM_PHASE_BITS) / 44_100) as u32;
        let mut stereo_dn = Vec::with_capacity(1024 * 2);
        let mut mono_dn = Vec::with_capacity(1024);
        for i in 0..1024usize {
            let s = (amp * (2.0 * core::f64::consts::PI * freq * i as f64 / in_rate_dn).sin())
                .round() as i16;
            stereo_dn.push(s);
            stereo_dn.push(s / 2);
            mono_dn.push(s);
        }

        let out_dn_single = run_stream_stereo(
            &stereo_dn,
            true,
            phase_inc_dn,
            UNITY_GAIN_U4_28,
            UNITY_GAIN_U4_28,
            800,
            1024,
        );
        let out_dn_chunked = run_stream_stereo(
            &stereo_dn,
            true,
            phase_inc_dn,
            UNITY_GAIN_U4_28,
            UNITY_GAIN_U4_28,
            800,
            29,
        );
        assert_eq!(
            out_dn_single, out_dn_chunked,
            "chunked stereo downsampling must be bit-identical to single-buffer"
        );
        let snr_dn_l = compute_sine_snr_db(&out_dn_single, 0, freq, in_rate_dn, phase_inc_dn, amp, 32);
        let snr_dn_r =
            compute_sine_snr_db(&out_dn_single, 1, freq, in_rate_dn, phase_inc_dn, amp / 2.0, 32);
        assert!(snr_dn_l > 65.0, "stereo down L SNR too low: {snr_dn_l:.2} dB");
        assert!(snr_dn_r > 60.0, "stereo down R SNR too low: {snr_dn_r:.2} dB");

        let out_dn_mono = run_stream_mono(
            &mono_dn,
            true,
            phase_inc_dn,
            UNITY_GAIN_U4_28,
            UNITY_GAIN_U4_28,
            800,
            31,
        );
        let snr_dn_m = compute_sine_snr_db(&out_dn_mono, 0, freq, in_rate_dn, phase_inc_dn, amp, 32);
        assert!(snr_dn_m > 65.0, "mono down SNR too low: {snr_dn_m:.2} dB");
    }

    #[test]
    fn test_neon_scalar_parity() {
        // Deterministic pseudo-random ring buffer including i16::MIN / i16::MAX extremes.
        let mut ring_stereo = [0i16; RING_STATE_FRAMES * 2];
        let mut ring_mono = [0i16; RING_STATE_FRAMES];
        let mut seed: u32 = 0x1234_5678;
        for s in ring_stereo.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *s = (seed >> 16) as i16;
        }
        ring_stereo[0] = i16::MIN;
        ring_stereo[1] = i16::MAX;
        ring_stereo[14] = i16::MAX;
        ring_stereo[15] = i16::MIN;

        for (i, s) in ring_mono.iter_mut().enumerate() {
            *s = ring_stereo[i * 2];
        }

        // Reference 4-lane vector model matching the exact NEON lane grouping and reduction.
        unsafe fn neon_lane_model<const CHANNELS: usize>(
            coefs: *const i32,
            lerp: u32,
            samples: *const i16,
            is_pos: bool,
        ) -> (i32, i32) {
            let lerp_q31 = (lerp as i32) << 16;
            let mut sum_l = [0i32; 4];
            let mut sum_r = [0i32; 4];
            for chunk in 0..2usize {
                for lane in 0..4usize {
                    let idx = chunk * 4 + lane;
                    let c0 = *coefs.add(idx);
                    let c1 = *coefs.add(idx + RESAMPLE_FIR_NUM_COEF);
                    let sinc = c0.wrapping_add(qmul31(c1.wrapping_sub(c0), lerp_q31));
                    let s_ptr = if is_pos {
                        samples.sub(idx * CHANNELS)
                    } else {
                        samples.add(idx * CHANNELS)
                    };
                    let sl = (*s_ptr as i32) << 15;
                    sum_l[lane] = sum_l[lane].wrapping_add(qmul31(sl, sinc));
                    if CHANNELS == 2 {
                        let sr = (*s_ptr.add(1) as i32) << 15;
                        sum_r[lane] = sum_r[lane].wrapping_add(qmul31(sr, sinc));
                    }
                }
            }
            let l = sum_l.iter().fold(0i32, |acc, &x| acc.wrapping_add(x));
            let r = if CHANNELS == 2 {
                sum_r.iter().fold(0i32, |acc, &x| acc.wrapping_add(x))
            } else {
                l
            };
            (l, r)
        }

        for table in [FIR_COEF_UP, FIR_COEF_DOWN] {
            for row in (0..128usize).step_by(7) {
                let coefs = unsafe { table.as_ptr().add(row * RESAMPLE_FIR_NUM_COEF) };
                for &lerp in &[0u32, 1, 0x3FFF, 0x7FFF] {
                    unsafe {
                        let sp_s = ring_stereo.as_ptr().add(RING_IMPULSE_INIT_FRAMES * 2);
                        let sn_s = sp_s.add(2);
                        let sp_m = ring_mono.as_ptr().add(RING_IMPULSE_INIT_FRAMES);
                        let sn_m = sp_m.add(1);

                        // Active dispatch (NEON on aarch64, scalar elsewhere) vs explicit scalar
                        assert_eq!(
                            interpolate_p::<2>(coefs, lerp, sp_s),
                            interpolate_p_scalar::<2>(coefs, lerp, sp_s)
                        );
                        assert_eq!(
                            interpolate_n::<2>(coefs, lerp, sn_s),
                            interpolate_n_scalar::<2>(coefs, lerp, sn_s)
                        );
                        assert_eq!(
                            interpolate_p::<1>(coefs, lerp, sp_m),
                            interpolate_p_scalar::<1>(coefs, lerp, sp_m)
                        );
                        assert_eq!(
                            interpolate_n::<1>(coefs, lerp, sn_m),
                            interpolate_n_scalar::<1>(coefs, lerp, sn_m)
                        );

                        // Explicit 4-lane vector model parity check on all hosts
                        assert_eq!(
                            interpolate_p_scalar::<2>(coefs, lerp, sp_s),
                            neon_lane_model::<2>(coefs, lerp, sp_s, true)
                        );
                        assert_eq!(
                            interpolate_n_scalar::<2>(coefs, lerp, sn_s),
                            neon_lane_model::<2>(coefs, lerp, sn_s, false)
                        );
                        assert_eq!(
                            interpolate_p_scalar::<1>(coefs, lerp, sp_m),
                            neon_lane_model::<1>(coefs, lerp, sp_m, true)
                        );
                        assert_eq!(
                            interpolate_n_scalar::<1>(coefs, lerp, sn_m),
                            neon_lane_model::<1>(coefs, lerp, sn_m, false)
                        );
                    }
                }
            }
        }
    }
}
