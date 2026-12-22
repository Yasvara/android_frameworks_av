//! Yasvara Rust core for `libresourcemanagerservice` (`media.resource_manager` in `mediaserver`).
//!
//! Provides NEON-accelerated reclaim selection, client ID deduplication, resource aggregation,
//! and a thread-safe Rust `ServiceLog` ring buffer (SM8735 ARMv9.2-A NEON, strictly 0 SVE/SVE2).

pub mod service_log;
pub mod simd;

use service_log::MrmServiceLog;

/// Exact tie-breaking logic for `ResourceTracker::getLeastImportantBiggestClient`.
/// Filters `importances[i] > calling_importance`, picks strictly largest `values[i] > 0`,
/// and breaks equal-value ties by strictly greater `importances[i]`.
pub fn find_least_important_biggest(
    values: &[u64],
    importances: &[i32],
    calling_importance: i32,
) -> Option<usize> {
    let n = values.len().min(importances.len());
    let mut best_idx: Option<usize> = None;
    let mut largest_value: u64 = 0;
    let mut selected_importance: i32 = calling_importance;

    for i in 0..n {
        let imp = importances[i];
        if imp <= calling_importance {
            continue;
        }
        let val = values[i];
        if val > largest_value {
            largest_value = val;
            selected_importance = imp;
            best_idx = Some(i);
        } else if val == largest_value && val > 0 && imp > selected_importance {
            selected_importance = imp;
            best_idx = Some(i);
        }
    }
    best_idx
}

// ============================================================================
// C ABI Exports — ServiceLog
// ============================================================================

#[no_mangle]
pub extern "C" fn mrm_rs_service_log_new(max_num: usize) -> *mut MrmServiceLog {
    Box::into_raw(Box::new(MrmServiceLog::new(max_num)))
}

/// Frees a `MrmServiceLog` created by `mrm_rs_service_log_new`.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by `mrm_rs_service_log_new` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_service_log_free(ptr: *mut MrmServiceLog) {
    if !ptr.is_null() {
        // SAFETY: `ptr` was allocated via `Box::into_raw` and is freed once.
        unsafe { drop(Box::from_raw(ptr)) };
    }
}

/// Appends a UTF-8 log message to `MrmServiceLog`.
///
/// # Safety
/// `ptr` must be a valid `MrmServiceLog` pointer; if `msg_ptr` is non-null, it must be valid
/// for `msg_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_service_log_add(
    ptr: *mut MrmServiceLog,
    msg_ptr: *const u8,
    msg_len: usize,
) {
    if ptr.is_null() {
        return;
    }
    let msg = if msg_ptr.is_null() || msg_len == 0 {
        ""
    } else {
        // SAFETY: Caller guarantees `msg_ptr` is valid for `msg_len` readable bytes.
        let bytes = unsafe { core::slice::from_raw_parts(msg_ptr, msg_len) };
        core::str::from_utf8(bytes).unwrap_or("")
    };
    // SAFETY: `ptr` is non-null and valid per caller contract.
    unsafe { (*ptr).add(msg) };
}

/// Formats `MrmServiceLog` entries into a heap-allocated UTF-8 byte buffer freed via `mrm_rs_string_free`.
///
/// # Safety
/// `ptr`, `out_ptr`, and `out_len` must be valid pointers; if `prefix_ptr` is non-null, it must
/// be valid for `prefix_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_service_log_to_string(
    ptr: *const MrmServiceLog,
    prefix_ptr: *const u8,
    prefix_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) {
    if ptr.is_null() || out_ptr.is_null() || out_len.is_null() {
        return;
    }
    let prefix = if prefix_ptr.is_null() || prefix_len == 0 {
        None
    } else {
        // SAFETY: Caller guarantees `prefix_ptr` is valid for `prefix_len` readable bytes.
        let bytes = unsafe { core::slice::from_raw_parts(prefix_ptr, prefix_len) };
        core::str::from_utf8(bytes).ok()
    };
    // SAFETY: `ptr` is non-null and valid per caller contract.
    let s = unsafe { (*ptr).to_formatted_string(prefix) };
    let mut bytes = s.into_bytes().into_boxed_slice();
    // SAFETY: `out_len` and `out_ptr` are non-null writable pointers per caller contract.
    unsafe {
        *out_len = bytes.len();
        *out_ptr = bytes.as_mut_ptr();
    }
    core::mem::forget(bytes);
}

/// Frees a byte buffer returned by `mrm_rs_service_log_to_string`.
///
/// # Safety
/// `ptr` and `len` must match a buffer returned by `mrm_rs_service_log_to_string` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_string_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        // SAFETY: Reconstructs the boxed slice forgotten in `mrm_rs_service_log_to_string`.
        unsafe {
            let slice = core::slice::from_raw_parts_mut(ptr, len);
            drop(Box::from_raw(slice));
        }
    }
}

// ============================================================================
// C ABI Exports — NEON Reclaim & Dedup Hotpaths
// ============================================================================

/// NEON-accelerated membership test for `target_id` in `ids_ptr[..len]`.
///
/// # Safety
/// If `len > 0`, `ids_ptr` must be valid for `len` readable `i64` elements.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_contains_client_id(
    ids_ptr: *const i64,
    len: usize,
    target_id: i64,
) -> bool {
    if ids_ptr.is_null() || len == 0 {
        return false;
    }
    // SAFETY: Caller guarantees `ids_ptr` is valid for `len` reads.
    let ids = unsafe { core::slice::from_raw_parts(ids_ptr, len) };
    simd::neon_contains_i64(ids, target_id)
}

/// NEON-accelerated lowest-priority (highest OOM score) slot finder.
///
/// # Safety
/// If `len > 0`, `priorities_ptr` and `eligible_ptr` must be valid for `len` reads.
/// Any non-null output pointer must be writable.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_find_lowest_priority_idx(
    priorities_ptr: *const i32,
    eligible_ptr: *const u8,
    len: usize,
    out_idx: *mut usize,
    out_prio: *mut i32,
) -> bool {
    if priorities_ptr.is_null() || eligible_ptr.is_null() || len == 0 {
        return false;
    }
    // SAFETY: Caller guarantees both input slices are valid for `len` reads.
    let priorities = unsafe { core::slice::from_raw_parts(priorities_ptr, len) };
    // SAFETY: Caller guarantees `eligible_ptr` is valid for `len` reads.
    let eligible = unsafe { core::slice::from_raw_parts(eligible_ptr, len) };
    match simd::neon_find_lowest_priority_slot(priorities, eligible) {
        Some((idx, prio)) => {
            if !out_idx.is_null() {
                // SAFETY: `out_idx` is non-null and writable per caller contract.
                unsafe { *out_idx = idx };
            }
            if !out_prio.is_null() {
                // SAFETY: `out_prio` is non-null and writable per caller contract.
                unsafe { *out_prio = prio };
            }
            true
        }
        None => false,
    }
}

/// NEON-accelerated biggest client (`u64`) finder among eligible slots.
///
/// # Safety
/// If `len > 0`, `values_ptr` and `eligible_ptr` must be valid for `len` reads.
/// Any non-null output pointer must be writable.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_find_biggest_client_idx(
    values_ptr: *const u64,
    eligible_ptr: *const u8,
    len: usize,
    out_idx: *mut usize,
    out_val: *mut u64,
) -> bool {
    if values_ptr.is_null() || eligible_ptr.is_null() || len == 0 {
        return false;
    }
    // SAFETY: Caller guarantees `values_ptr` is valid for `len` reads.
    let values = unsafe { core::slice::from_raw_parts(values_ptr, len) };
    // SAFETY: Caller guarantees `eligible_ptr` is valid for `len` reads.
    let eligible = unsafe { core::slice::from_raw_parts(eligible_ptr, len) };
    match simd::neon_find_biggest_u64(values, eligible) {
        Some((idx, val)) => {
            if !out_idx.is_null() {
                // SAFETY: `out_idx` is non-null and writable per caller contract.
                unsafe { *out_idx = idx };
            }
            if !out_val.is_null() {
                // SAFETY: `out_val` is non-null and writable per caller contract.
                unsafe { *out_val = val };
            }
            true
        }
        None => false,
    }
}

/// Finds the least-important biggest client matching `ResourceTracker` tie-break rules.
///
/// # Safety
/// If `len > 0`, `values_ptr` and `importances_ptr` must be valid for `len` reads.
/// Any non-null `out_idx` must be writable.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_find_least_important_biggest_idx(
    values_ptr: *const u64,
    importances_ptr: *const i32,
    len: usize,
    calling_importance: i32,
    out_idx: *mut usize,
) -> bool {
    if values_ptr.is_null() || importances_ptr.is_null() || len == 0 {
        return false;
    }
    // SAFETY: Caller guarantees `values_ptr` is valid for `len` reads.
    let values = unsafe { core::slice::from_raw_parts(values_ptr, len) };
    // SAFETY: Caller guarantees `importances_ptr` is valid for `len` reads.
    let importances = unsafe { core::slice::from_raw_parts(importances_ptr, len) };
    match find_least_important_biggest(values, importances, calling_importance) {
        Some(idx) => {
            if !out_idx.is_null() {
                // SAFETY: `out_idx` is non-null and writable per caller contract.
                unsafe { *out_idx = idx };
            }
            true
        }
        None => false,
    }
}

/// NEON-accelerated saturating `u64` summation.
///
/// # Safety
/// If `len > 0`, `values_ptr` must be valid for `len` readable `u64` elements.
#[no_mangle]
pub unsafe extern "C" fn mrm_rs_sum_u64(values_ptr: *const u64, len: usize) -> u64 {
    if values_ptr.is_null() || len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `values_ptr` is valid for `len` reads.
    let values = unsafe { core::slice::from_raw_parts(values_ptr, len) };
    simd::neon_sum_u64(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_service_log_ring_buffer() {
        let log = MrmServiceLog::new(3);
        assert_eq!(log.to_formatted_string(Some("  ")), "  [no events yet]\n");
        log.add("first");
        log.add("second");
        let s2 = log.to_formatted_string(Some("  "));
        let lines2: Vec<&str> = s2.lines().collect();
        assert_eq!(lines2.len(), 2);
        assert!(lines2[0].ends_with(" second"));
        assert!(lines2[1].ends_with(" first"));

        log.add("third");
        log.add("fourth");
        let s4 = log.to_formatted_string(Some("  "));
        let lines4: Vec<&str> = s4.lines().collect();
        assert_eq!(lines4.len(), 4);
        assert!(lines4[0].ends_with(" fourth"));
        assert!(lines4[1].ends_with(" third"));
        assert!(lines4[2].ends_with(" second"));
        assert_eq!(lines4[3], "  ...");
    }

    #[test]
    fn test_neon_lowest_priority_parity() {
        for len in [0usize, 1, 3, 4, 7, 15, 64, 257] {
            let mut prios = Vec::with_capacity(len);
            let mut elig = Vec::with_capacity(len);
            for i in 0..len {
                prios.push(((i as i32 * 37) % 1000) - 500);
                elig.push(if i % 3 == 0 { 1 } else { 0 });
            }
            assert_eq!(
                simd::neon_find_lowest_priority_slot(&prios, &elig),
                simd::scalar_find_lowest_priority_slot(&prios, &elig, len)
            );
        }
        let prios = [i32::MIN, 200, 900, 900, 100];
        let elig = [1u8, 1, 1, 1, 1];
        assert_eq!(simd::neon_find_lowest_priority_slot(&prios, &elig), Some((2, 900)));
    }

    #[test]
    fn test_neon_biggest_u64_parity() {
        for len in [0usize, 1, 2, 3, 5, 16, 65] {
            let values: Vec<u64> = (0..len).map(|i| ((i as u64 * 17) % 50) * 1024).collect();
            let elig: Vec<u8> = (0..len).map(|i| if i % 2 == 1 { 1 } else { 0 }).collect();
            assert_eq!(
                simd::neon_find_biggest_u64(&values, &elig),
                simd::scalar_find_biggest_u64(&values, &elig, len)
            );
        }
    }

    #[test]
    fn test_least_important_biggest_tiebreak() {
        let values = [100u64, 500, 500, 200];
        let importances = [50i32, 20, 80, 90];
        assert_eq!(find_least_important_biggest(&values, &importances, 10), Some(2));
        assert_eq!(find_least_important_biggest(&values, &importances, 85), Some(3));
        assert_eq!(find_least_important_biggest(&values, &importances, 100), None);
    }

    #[test]
    fn test_neon_contains_and_sum() {
        let ids: Vec<i64> = (0..37).map(|x| x * 1000 + 7).collect();
        assert!(simd::neon_contains_i64(&ids, 7));
        assert!(simd::neon_contains_i64(&ids, 36 * 1000 + 7));
        assert!(!simd::neon_contains_i64(&ids, 999999));

        let vals: Vec<u64> = (1..=35).collect();
        assert_eq!(simd::neon_sum_u64(&vals), 35 * 36 / 2);
    }
}
