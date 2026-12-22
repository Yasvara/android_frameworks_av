//! Yasvara Rust core for `mediaextractor` (`libmediaextractorservice` + `/system/bin/mediaextractor`).
//!
//! Designed strictly for `mediaextractor-arm64.policy` seccomp compliance:
//! - Zero `std::fs`, zero `available_parallelism`, zero `writev`/`eprintln!` post-minijail.
//! - Lock-free atomic telemetry & pure user-space AArch64 NEON container classification.

pub mod simd;

use core::fmt::Write as _;
use simd::ContainerHint;
use std::sync::atomic::{AtomicU64, Ordering};

static MAKE_EXTRACTOR_TOTAL: AtomicU64 = AtomicU64::new(0);
static MAKE_EXTRACTOR_OK: AtomicU64 = AtomicU64::new(0);
static MAKE_DATASOURCE_TOTAL: AtomicU64 = AtomicU64::new(0);
static SUPPORTED_TYPES_TOTAL: AtomicU64 = AtomicU64::new(0);
static HINT_COUNTS: [AtomicU64; ContainerHint::COUNT] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

struct StackBuf<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> core::fmt::Write for StackBuf<'a> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.pos);
        let n = bytes.len().min(avail);
        self.buf[self.pos..self.pos + n].copy_from_slice(&bytes[..n]);
        self.pos += n;
        Ok(())
    }
}

// ============================================================================
// C ABI Exports
// ============================================================================

/// Classifies a media header buffer into a `ContainerHint` discriminant.
///
/// # Safety
/// If `buf_ptr` is non-null, it must be valid for `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn mediaextractor_rs_classify_header(
    buf_ptr: *const u8,
    len: usize,
) -> u32 {
    if buf_ptr.is_null() || len == 0 {
        return ContainerHint::Unknown as u32;
    }
    // SAFETY: Caller guarantees `buf_ptr` is valid for `len` readable bytes.
    let slice = unsafe { core::slice::from_raw_parts(buf_ptr, len) };
    simd::neon_classify_container_header(slice) as u32
}

/// Compares two 16-byte UUID buffers using NEON.
///
/// # Safety
/// Both `a_ptr` and `b_ptr` must be valid for 16 readable bytes when non-null.
#[no_mangle]
pub unsafe extern "C" fn mediaextractor_rs_uuid_eq(a_ptr: *const u8, b_ptr: *const u8) -> bool {
    if a_ptr.is_null() || b_ptr.is_null() {
        return false;
    }
    // SAFETY: Both pointers reference 16 readable bytes per caller contract.
    let a = unsafe { &*(a_ptr as *const [u8; 16]) };
    // SAFETY: Both pointers reference 16 readable bytes per caller contract.
    let b = unsafe { &*(b_ptr as *const [u8; 16]) };
    simd::neon_uuid_eq(a, b)
}

#[no_mangle]
pub extern "C" fn mediaextractor_rs_record_make_extractor(hint: u32, ok: bool) {
    MAKE_EXTRACTOR_TOTAL.fetch_add(1, Ordering::Relaxed);
    if ok {
        MAKE_EXTRACTOR_OK.fetch_add(1, Ordering::Relaxed);
    }
    let idx = (hint as usize).min(ContainerHint::COUNT - 1);
    HINT_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn mediaextractor_rs_record_make_datasource() {
    MAKE_DATASOURCE_TOTAL.fetch_add(1, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn mediaextractor_rs_record_get_supported_types() {
    SUPPORTED_TYPES_TOTAL.fetch_add(1, Ordering::Relaxed);
}

/// Formats lock-free Yasvara Rust telemetry into caller's stack buffer (zero heap alloc, seccomp-safe).
///
/// # Safety
/// If `out_ptr` is non-null, it must be valid for `max_len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn mediaextractor_rs_format_stats(
    out_ptr: *mut u8,
    max_len: usize,
) -> usize {
    if out_ptr.is_null() || max_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `out_ptr` is valid for `max_len` writable bytes.
    let slice = unsafe { core::slice::from_raw_parts_mut(out_ptr, max_len) };
    let mut w = StackBuf { buf: slice, pos: 0 };
    let total = MAKE_EXTRACTOR_TOTAL.load(Ordering::Relaxed);
    let ok = MAKE_EXTRACTOR_OK.load(Ordering::Relaxed);
    let ds = MAKE_DATASOURCE_TOTAL.load(Ordering::Relaxed);
    let st = SUPPORTED_TYPES_TOTAL.load(Ordering::Relaxed);
    let _ = writeln!(
        w,
        "\nYasvara Rust MediaExtractor Telemetry:\n  makeExtractor: {ok}/{total} ok | makeIDataSource: {ds} | getSupportedTypes: {st}"
    );
    let hints = [
        ContainerHint::Isobmff,
        ContainerHint::EbmlMkv,
        ContainerHint::Ogg,
        ContainerHint::Flac,
        ContainerHint::RiffWav,
        ContainerHint::Mp3Id3,
        ContainerHint::AacAdts,
        ContainerHint::Amr,
        ContainerHint::Midi,
        ContainerHint::MpegTs,
    ];
    let _ = write!(w, "  NEON container hits:");
    for h in hints {
        let c = HINT_COUNTS[h as usize].load(Ordering::Relaxed);
        if c > 0 {
            let _ = write!(w, " {}={}", h.name(), c);
        }
    }
    let _ = writeln!(w);
    w.pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_container_magic_classification() {
        assert_eq!(
            simd::neon_classify_container_header(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00"),
            ContainerHint::Isobmff
        );
        assert_eq!(
            simd::neon_classify_container_header(b"\x00\x00\x00\x08moov\x00\x00\x00\x00"),
            ContainerHint::Isobmff
        );
        assert_eq!(
            simd::neon_classify_container_header(&[0x1A, 0x45, 0xDF, 0xA3, 0x9F, 0x42, 0x86, 0x81]),
            ContainerHint::EbmlMkv
        );
        assert_eq!(simd::neon_classify_container_header(b"OggS\x00\x02"), ContainerHint::Ogg);
        assert_eq!(simd::neon_classify_container_header(b"fLaC\x00\x00"), ContainerHint::Flac);
        assert_eq!(
            simd::neon_classify_container_header(b"RIFF\x24\x00\x00\x00WAVEfmt "),
            ContainerHint::RiffWav
        );
        assert_eq!(simd::neon_classify_container_header(b"ID3\x04\x00\x00"), ContainerHint::Mp3Id3);
        assert_eq!(
            simd::neon_classify_container_header(&[0xFF, 0xF1, 0x50, 0x80]),
            ContainerHint::AacAdts
        );
        assert_eq!(simd::neon_classify_container_header(b"#!AMR\n"), ContainerHint::Amr);
        assert_eq!(simd::neon_classify_container_header(b"MThd\x00\x00\x00\x06"), ContainerHint::Midi);
        assert_eq!(
            simd::neon_classify_container_header(&[0x47, 0x40, 0x00, 0x10]),
            ContainerHint::MpegTs
        );
        assert_eq!(simd::neon_classify_container_header(b"XXXX"), ContainerHint::Unknown);
    }

    #[test]
    fn test_neon_uuid_and_ascii_lower() {
        let u1 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut u2 = u1;
        assert!(simd::neon_uuid_eq(&u1, &u2));
        u2[15] = 99;
        assert!(!simd::neon_uuid_eq(&u1, &u2));

        let src = b"VIDEO/MP4; CODECS=\"AVC1.640028\"";
        let mut dst = [0u8; 64];
        let n = simd::neon_ascii_to_lower(src, &mut dst);
        assert_eq!(&dst[..n], b"video/mp4; codecs=\"avc1.640028\"");
    }

    #[test]
    fn test_telemetry_format() {
        mediaextractor_rs_record_make_extractor(ContainerHint::Isobmff as u32, true);
        mediaextractor_rs_record_make_datasource();
        mediaextractor_rs_record_get_supported_types();
        let mut buf = [0u8; 512];
        // SAFETY: `buf` is a valid stack buffer of length `buf.len()`.
        let n = unsafe { mediaextractor_rs_format_stats(buf.as_mut_ptr(), buf.len()) };
        let s = core::str::from_utf8(&buf[..n]).unwrap();
        assert!(s.contains("Yasvara Rust MediaExtractor Telemetry"));
        assert!(s.contains("mp4/isobmff="));
    }
}
