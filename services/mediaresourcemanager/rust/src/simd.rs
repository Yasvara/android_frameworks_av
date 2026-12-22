//! AArch64 NEON + HW CRC32C SIMD kernels for `mediaresourcemanager`.
//! Optimized for SM8735 (ARMv9.2-A Cortex-A720, baseline NEON + CRC32C, strictly 0 SVE/SVE2).

/// NEON-accelerated search for `target` in a slice of `i64` client IDs.
/// Replaces C++ `std::find_if` scalar linear scan in `ResourceTracker::contains()`.
#[inline]
pub fn neon_contains_i64(ids: &[i64], target: i64) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: slice bounds checked before every 2x i64 load.
        unsafe { neon_contains_i64_aarch64(ids, target) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        ids.contains(&target)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn neon_contains_i64_aarch64(ids: &[i64], target: i64) -> bool {
    use core::arch::aarch64::*;
    let n = ids.len();
    let ptr = ids.as_ptr();
    let vtarget = vdupq_n_s64(target);
    let mut i = 0usize;
    while i + 4 <= n {
        let a = vceqq_s64(vld1q_s64(ptr.add(i)), vtarget);
        let b = vceqq_s64(vld1q_s64(ptr.add(i + 2)), vtarget);
        let combined = vorrq_u64(a, b);
        if vmaxvq_u32(vreinterpretq_u32_u64(combined)) != 0 {
            return true;
        }
        i += 4;
    }
    while i + 2 <= n {
        let a = vceqq_s64(vld1q_s64(ptr.add(i)), vtarget);
        if vmaxvq_u32(vreinterpretq_u32_u64(a)) != 0 {
            return true;
        }
        i += 2;
    }
    while i < n {
        if *ptr.add(i) == target {
            return true;
        }
        i += 1;
    }
    false
}

/// Finds the slot with the highest numeric OOM score (lowest priority) among eligible slots.
/// Ties keep the earliest index, matching C++ `tempPriority > priority` strict inequality.
#[inline]
pub fn neon_find_lowest_priority_slot(
    priorities: &[i32],
    eligible: &[u8],
) -> Option<(usize, i32)> {
    let n = priorities.len().min(eligible.len());
    if n == 0 {
        return None;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `n <= priorities.len()` and `n <= eligible.len()`.
        unsafe { neon_find_lowest_priority_aarch64(priorities, eligible, n) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_find_lowest_priority_slot(priorities, eligible, n)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn neon_find_lowest_priority_aarch64(
    priorities: &[i32],
    eligible: &[u8],
    n: usize,
) -> Option<(usize, i32)> {
    use core::arch::aarch64::*;
    let pp = priorities.as_ptr();
    let pe = eligible.as_ptr();

    let mut best_val = vdupq_n_s32(i32::MIN);
    let mut best_idx = vdupq_n_s32(-1);
    let neg_inf = vdupq_n_s32(i32::MIN);
    let lane_offsets: [i32; 4] = [0, 1, 2, 3];
    let v_offsets = vld1q_s32(lane_offsets.as_ptr());
    let zero_u32 = vdupq_n_u32(0);

    let mut i = 0usize;
    while i + 4 <= n {
        let p = vld1q_s32(pp.add(i));
        let e_arr: [u32; 4] = [
            *pe.add(i) as u32,
            *pe.add(i + 1) as u32,
            *pe.add(i + 2) as u32,
            *pe.add(i + 3) as u32,
        ];
        let e_vec = vld1q_u32(e_arr.as_ptr());
        let is_elig = vcgtq_u32(e_vec, zero_u32);
        let masked_p = vbslq_s32(is_elig, p, neg_inf);

        // Strictly greater than best_val, OR best_idx < 0 (uninitialized lane) when eligible.
        let gt = vcgtq_s32(masked_p, best_val);
        let uninit = vcltzq_s32(best_idx);
        let take = vandq_u32(is_elig, vorrq_u32(gt, uninit));

        let cur_idx = vaddq_s32(vdupq_n_s32(i as i32), v_offsets);
        best_val = vbslq_s32(take, masked_p, best_val);
        best_idx = vbslq_s32(take, cur_idx, best_idx);

        i += 4;
    }

    // Reduce 4 lanes deterministically (preferring earlier index on tie).
    let mut vals = [0i32; 4];
    let mut idxs = [0i32; 4];
    vst1q_s32(vals.as_mut_ptr(), best_val);
    vst1q_s32(idxs.as_mut_ptr(), best_idx);

    let mut out: Option<(usize, i32)> = None;
    for lane in 0..4 {
        let idx = idxs[lane];
        if idx >= 0 {
            let v = vals[lane];
            match out {
                None => out = Some((idx as usize, v)),
                Some((bi, bv)) => {
                    if v > bv || (v == bv && (idx as usize) < bi) {
                        out = Some((idx as usize, v));
                    }
                }
            }
        }
    }

    while i < n {
        if *pe.add(i) != 0 {
            let v = *pp.add(i);
            match out {
                None => out = Some((i, v)),
                Some((_, bv)) if v > bv => out = Some((i, v)),
                _ => {}
            }
        }
        i += 1;
    }
    out
}

#[allow(dead_code)]
pub fn scalar_find_lowest_priority_slot(
    priorities: &[i32],
    eligible: &[u8],
    n: usize,
) -> Option<(usize, i32)> {
    let mut out: Option<(usize, i32)> = None;
    for i in 0..n {
        if eligible[i] != 0 {
            let v = priorities[i];
            match out {
                None => out = Some((i, v)),
                Some((_, bv)) if v > bv => out = Some((i, v)),
                _ => {}
            }
        }
    }
    out
}

/// Finds the eligible slot with the strictly largest `u64` value (`> 0`).
/// Ties keep the earliest index, matching `ResourceTracker::getBiggestClient`.
#[inline]
pub fn neon_find_biggest_u64(values: &[u64], eligible: &[u8]) -> Option<(usize, u64)> {
    let n = values.len().min(eligible.len());
    if n == 0 {
        return None;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `n <= values.len()` and `n <= eligible.len()`.
        unsafe { neon_find_biggest_u64_aarch64(values, eligible, n) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scalar_find_biggest_u64(values, eligible, n)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn neon_find_biggest_u64_aarch64(
    values: &[u64],
    eligible: &[u8],
    n: usize,
) -> Option<(usize, u64)> {
    use core::arch::aarch64::*;
    let pv = values.as_ptr();
    let pe = eligible.as_ptr();

    let mut best_val = vdupq_n_u64(0);
    let mut best_idx = vdupq_n_u64(u64::MAX);
    let zero_u64 = vdupq_n_u64(0);
    let offsets: [u64; 2] = [0, 1];
    let v_offsets = vld1q_u64(offsets.as_ptr());

    let mut i = 0usize;
    while i + 2 <= n {
        let v = vld1q_u64(pv.add(i));
        let e_arr: [u64; 2] = [*pe.add(i) as u64, *pe.add(i + 1) as u64];
        let is_elig = vcgtq_u64(vld1q_u64(e_arr.as_ptr()), zero_u64);
        let masked_v = vbslq_u64(is_elig, v, zero_u64);

        let gt = vcgtq_u64(masked_v, best_val);
        let cur_idx = vaddq_u64(vdupq_n_u64(i as u64), v_offsets);
        best_val = vbslq_u64(gt, masked_v, best_val);
        best_idx = vbslq_u64(gt, cur_idx, best_idx);
        i += 2;
    }

    let mut vals = [0u64; 2];
    let mut idxs = [0u64; 2];
    vst1q_u64(vals.as_mut_ptr(), best_val);
    vst1q_u64(idxs.as_mut_ptr(), best_idx);

    let mut best: Option<(usize, u64)> = None;
    for lane in 0..2 {
        if idxs[lane] != u64::MAX && vals[lane] > 0 {
            let idx = idxs[lane] as usize;
            let v = vals[lane];
            match best {
                None => best = Some((idx, v)),
                Some((bi, bv)) => {
                    if v > bv || (v == bv && idx < bi) {
                        best = Some((idx, v));
                    }
                }
            }
        }
    }

    while i < n {
        if *pe.add(i) != 0 {
            let v = *pv.add(i);
            let bv = best.map_or(0, |(_, x)| x);
            if v > bv {
                best = Some((i, v));
            }
        }
        i += 1;
    }
    best
}

#[allow(dead_code)]
pub fn scalar_find_biggest_u64(values: &[u64], eligible: &[u8], n: usize) -> Option<(usize, u64)> {
    let mut best: Option<(usize, u64)> = None;
    for i in 0..n {
        if eligible[i] != 0 {
            let v = values[i];
            let bv = best.map_or(0, |(_, x)| x);
            if v > bv {
                best = Some((i, v));
            }
        }
    }
    best
}

/// 2-accumulator unrolled NEON `u64` sum (4x u64/iter) for resource usage aggregation.
#[inline]
pub fn neon_sum_u64(values: &[u64]) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: slice bounds checked before every load.
        unsafe { neon_sum_u64_aarch64(values) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        values.iter().copied().fold(0u64, u64::saturating_add)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn neon_sum_u64_aarch64(values: &[u64]) -> u64 {
    use core::arch::aarch64::*;
    let n = values.len();
    let ptr = values.as_ptr();
    let mut acc0 = vdupq_n_u64(0);
    let mut acc1 = vdupq_n_u64(0);
    let mut i = 0usize;
    while i + 4 <= n {
        acc0 = vaddq_u64(acc0, vld1q_u64(ptr.add(i)));
        acc1 = vaddq_u64(acc1, vld1q_u64(ptr.add(i + 2)));
        i += 4;
    }
    let acc = vaddq_u64(acc0, acc1);
    let mut total = vgetq_lane_u64::<0>(acc).saturating_add(vgetq_lane_u64::<1>(acc));
    while i < n {
        total = total.saturating_add(*ptr.add(i));
        i += 1;
    }
    total
}

/// Hardware CRC32C hash helper for client ID indexing.
#[inline(always)]
pub fn hw_hash_client_id(client_id: i64) -> u32 {
    let bytes = client_id.to_le_bytes();
    #[cfg(feature = "yasvara_hw")]
    {
        yasvara_hw::simd::crc32c_hw(0, &bytes)
    }
    #[cfg(not(feature = "yasvara_hw"))]
    {
        let mut h: u32 = 0x811c_9dc5;
        for &b in &bytes {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    }
}
