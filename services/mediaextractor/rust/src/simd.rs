//! AArch64 NEON SIMD kernels for `mediaextractor`.
//! Pure user-space register operations — 100% seccomp-safe under `mediaextractor-arm64.policy`
//! and strictly 0 SVE/SVE2 on SM8735 (ARMv9.2-A Cortex-A720).

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerHint {
    Unknown = 0,
    Isobmff = 1, // MP4 / MOV / HEIF / 3GP
    EbmlMkv = 2, // MKV / WebM
    Ogg = 3,
    Flac = 4,
    RiffWav = 5,
    Mp3Id3 = 6,
    AacAdts = 7,
    Amr = 8,
    Midi = 9,
    MpegTs = 10,
}

impl ContainerHint {
    pub const COUNT: usize = 11;

    pub const fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Isobmff => "mp4/isobmff",
            Self::EbmlMkv => "mkv/webm",
            Self::Ogg => "ogg",
            Self::Flac => "flac",
            Self::RiffWav => "wav/riff",
            Self::Mp3Id3 => "mp3/id3",
            Self::AacAdts => "aac/adts",
            Self::Amr => "amr",
            Self::Midi => "midi",
            Self::MpegTs => "mpeg-ts",
        }
    }
}

/// 16-byte UUID equality in a single NEON compare (`vld1q_u8` + `vceqq_u8` + `vminvq_u8`).
#[inline(always)]
pub fn neon_uuid_eq(a: &[u8; 16], b: &[u8; 16]) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Both pointers reference valid 16-byte arrays.
        unsafe {
            use core::arch::aarch64::*;
            let va = vld1q_u8(a.as_ptr());
            let vb = vld1q_u8(b.as_ptr());
            vminvq_u8(vceqq_u8(va, vb)) != 0
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        a == b
    }
}

/// NEON ASCII lowercase normalization (16B/iter + scalar tail) for MIME strings.
#[inline]
pub fn neon_ascii_to_lower(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `n <= src.len()` and `n <= dst.len()`.
        unsafe {
            use core::arch::aarch64::*;
            let ps = src.as_ptr();
            let pd = dst.as_mut_ptr();
            let v_a = vdupq_n_u8(b'A');
            let v_z = vdupq_n_u8(b'Z');
            let v_diff = vdupq_n_u8(0x20);
            let mut i = 0usize;
            while i + 16 <= n {
                let v = vld1q_u8(ps.add(i));
                let ge_a = vcgeq_u8(v, v_a);
                let le_z = vcleq_u8(v, v_z);
                let is_upper = vandq_u8(ge_a, le_z);
                let lowered = vaddq_u8(v, vandq_u8(is_upper, v_diff));
                vst1q_u8(pd.add(i), lowered);
                i += 16;
            }
            while i < n {
                let b = *ps.add(i);
                *pd.add(i) = if b.is_ascii_uppercase() { b + 0x20 } else { b };
                i += 1;
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        for i in 0..n {
            dst[i] = src[i].to_ascii_lowercase();
        }
    }
    n
}

/// NEON 4-lane ISOBMFF FourCC check against `{ftyp, moov, mdat, wide}` (or `free`).
#[inline(always)]
fn is_isobmff_fourcc(fourcc_le: u32) -> bool {
    const BOXES: [u32; 4] = [
        u32::from_le_bytes(*b"ftyp"),
        u32::from_le_bytes(*b"moov"),
        u32::from_le_bytes(*b"mdat"),
        u32::from_le_bytes(*b"wide"),
    ];
    const FREE_BOX: u32 = u32::from_le_bytes(*b"free");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `BOXES` is a 4-element `u32` array (16 bytes).
        unsafe {
            use core::arch::aarch64::*;
            let vboxes = vld1q_u32(BOXES.as_ptr());
            let vcur = vdupq_n_u32(fourcc_le);
            let cmp = vceqq_u32(vboxes, vcur);
            if vmaxvq_u32(cmp) != 0 {
                return true;
            }
        }
        fourcc_le == FREE_BOX
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        BOXES.contains(&fourcc_le) || fourcc_le == FREE_BOX
    }
}

/// Fast single-pass container magic-byte classifier for the first `<= 16` bytes of a media stream.
#[inline]
pub fn neon_classify_container_header(header: &[u8]) -> ContainerHint {
    if header.len() < 4 {
        return ContainerHint::Unknown;
    }
    let b0 = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);

    // 4-byte magic signatures at offset 0
    if b0 == u32::from_le_bytes([0x1A, 0x45, 0xDF, 0xA3]) {
        return ContainerHint::EbmlMkv;
    }
    if b0 == u32::from_le_bytes(*b"OggS") {
        return ContainerHint::Ogg;
    }
    if b0 == u32::from_le_bytes(*b"fLaC") {
        return ContainerHint::Flac;
    }
    if b0 == u32::from_le_bytes(*b"MThd") {
        return ContainerHint::Midi;
    }
    if header.len() >= 12
        && b0 == u32::from_le_bytes(*b"RIFF")
        && u32::from_le_bytes([header[8], header[9], header[10], header[11]])
            == u32::from_le_bytes(*b"WAVE")
    {
        return ContainerHint::RiffWav;
    }
    if header.len() >= 8 {
        let b4 = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        if is_isobmff_fourcc(b4) {
            return ContainerHint::Isobmff;
        }
    }
    if header.len() >= 5 && &header[0..5] == b"#!AMR" {
        return ContainerHint::Amr;
    }
    if &header[0..3] == b"ID3" {
        return ContainerHint::Mp3Id3;
    }
    if header[0] == 0xFF {
        let sync = header[1] & 0xF6;
        if sync == 0xF0 {
            return ContainerHint::AacAdts;
        }
        if (header[1] & 0xE0) == 0xE0 {
            return ContainerHint::Mp3Id3;
        }
    }
    if header[0] == 0x47 {
        return ContainerHint::MpegTs;
    }
    ContainerHint::Unknown
}
